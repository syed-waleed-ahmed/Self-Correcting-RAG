"""The LLM client: retries, time limits, empty and cut-off replies, JSON schemas."""

from __future__ import annotations

import threading
import time
import types
from typing import Any

import pytest

from scrag.agents._parsing import parse_json_object
from scrag.errors import (
    LLMEmptyReplyError,
    LLMError,
    LLMRateLimitError,
    RunCancelledError,
    RunTimeoutError,
)
from scrag.llm.client import OpenAICompatibleClient, strip_reasoning
from scrag.run_control import control_run, current_run

SCHEMA = {"type": "object", "properties": {"a": {"type": "number"}}}


class ProviderError(Exception):
    def __init__(self, status: int, message: str = "error", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = types.SimpleNamespace(headers=headers)


def reply(text: str | None, finish: str = "stop") -> Any:
    message = types.SimpleNamespace(content=text)
    choice = types.SimpleNamespace(message=message, finish_reason=finish)
    return types.SimpleNamespace(choices=[choice], usage=None)


class Provider:
    """Answers each request with the next item of its script; an exception is raised."""

    def __init__(self, *script: Any, **options: Any) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self.waits: list[float] = []
        self.client = OpenAICompatibleClient(api_key="k", sleep=self.waits.append, **options)
        self.client._client.chat.completions.create = self._create

    def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        item = self.script.pop(0)
        if callable(item):
            item = item()
        if isinstance(item, Exception):
            raise item
        return item

    def ask(self, **options: Any) -> Any:
        return self.client.complete(model="main", system="s", user="u", **options)

    @property
    def models(self) -> list[str]:
        return [request["model"] for request in self.requests]


# --- retries ---------------------------------------------------------------------------------


def test_outages_are_retried_with_growing_waits():
    provider = Provider(ProviderError(500), ProviderError(503), reply("ok"))
    assert provider.ask() == "ok"
    assert len(provider.waits) == 2 and 0 < provider.waits[0] < provider.waits[1]


def test_a_bad_request_is_not_retried():
    provider = Provider(ProviderError(400), reply("ok"))
    with pytest.raises(LLMError):
        provider.ask()
    assert len(provider.requests) == 1


def test_a_rate_limit_is_waited_for_only_if_no_other_model_can_answer():
    alone = Provider(ProviderError(429, retry_after="7"), reply("ok"))
    assert alone.ask() == "ok" and alone.waits == [7.0]
    spare = Provider(ProviderError(429, retry_after="7"), reply("ok"), fallback_models=["spare"])
    answer = spare.ask()
    assert (answer, answer.model) == ("ok", "spare") and spare.waits == []


def test_a_long_rate_limit_is_reported_instead_of_waited_for():
    provider = Provider(ProviderError(429, retry_after="3600"))
    with pytest.raises(LLMRateLimitError):
        provider.ask()
    assert provider.waits == []


# --- the time of the run --------------------------------------------------------------------


def test_a_call_gets_no_more_than_the_time_the_run_has_left():
    provider = Provider(reply("ok"), reply("ok"), timeout=30.0)
    with control_run(10):
        provider.ask()
    provider.ask()
    assert 9 < provider.requests[0]["timeout"] <= 10 and provider.requests[1]["timeout"] == 30.0


def test_no_wait_or_retry_goes_past_the_end_of_the_run():
    provider = Provider(ProviderError(429, retry_after="15"), reply("ok"))
    with control_run(10), pytest.raises(LLMRateLimitError):
        provider.ask()
    assert provider.waits == []


def test_a_call_that_uses_up_the_time_is_a_timeout_of_the_run():
    def slow() -> Exception:
        time.sleep(0.03)
        return ProviderError(500)

    provider = Provider(slow, reply("too late"), fallback_models=["spare"])
    with control_run(0.02), pytest.raises(RunTimeoutError):
        provider.ask()
    assert len(provider.requests) == 1


def test_limits_nest_and_a_cancelled_run_makes_no_more_calls():
    provider = Provider(reply("ok"))
    with control_run(5) as outer, control_run(60):
        assert current_run().remaining() <= 5
        threading.Thread(target=outer.cancel).start()
        while not current_run().cancelled:
            time.sleep(0.001)
        with pytest.raises(RunCancelledError):
            provider.ask()
    assert provider.requests == [] and current_run() is None


# --- replies ------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [None, "", "<think>all the tokens went here", "why</think>"])
def test_an_empty_reply_goes_to_the_next_model(text):
    provider = Provider(reply(text, "length"), reply("ok"), fallback_models=["spare"])
    assert provider.ask() == "ok" and provider.models == ["main", "spare"]
    with pytest.raises(LLMEmptyReplyError):
        Provider(reply(text)).ask()


def test_a_reply_that_was_cut_off_says_so():
    assert Provider(reply("The fee is", "length")).ask().truncated
    assert not Provider(reply("The fee is 5.")).ask().truncated


def test_half_a_character_from_a_model_does_not_break_the_response():
    answer = Provider(reply("Good \ud83d news\x00.")).ask()
    assert answer == "Good ? news." and answer.encode("utf-8")
    # In JSON it can hide behind an escape.
    parsed = parse_json_object(r'{"claims": [{"claim": "Good \ud83d news"}], "ok \udc00": 1}')
    assert parsed == {"claims": [{"claim": "Good ? news"}], "ok ?": 1}


# --- JSON schemas --------------------------------------------------------------------------


def _formats(provider: Provider) -> list[str]:
    return [request["response_format"]["type"] for request in provider.requests]


def test_a_model_without_schema_support_is_asked_for_plain_json_from_then_on():
    provider = Provider(
        ProviderError(400, "This model does not support response_format json_schema"),
        reply("{}"),
        reply("{}"),
    )
    provider.ask(json_schema=SCHEMA)
    provider.ask(json_schema=SCHEMA)
    assert _formats(provider) == ["json_schema", "json_object", "json_object"]
    sent = provider.requests[0]["response_format"]["json_schema"]
    assert sent["strict"] is True and sent["schema"] == SCHEMA


def test_one_reply_that_missed_the_schema_does_not_turn_schemas_off():
    provider = Provider(
        ProviderError(400, "Failed to validate JSON. See 'failed_generation'"),
        reply("{}"),
        reply("{}"),
    )
    provider.ask(json_schema=SCHEMA)
    provider.ask(json_schema=SCHEMA)
    assert _formats(provider) == ["json_schema", "json_object", "json_schema"]


def test_reasoning_effort_is_sent_to_the_models_it_is_set_for():
    options = {"fallback_models": ["spare"], "reasoning_effort": {"spare": "low"}}
    provider = Provider(ProviderError(429), reply("ok"), **options)
    provider.ask()
    assert "extra_body" not in provider.requests[0]
    assert provider.requests[1]["extra_body"] == {"reasoning_effort": "low"}


def test_a_bad_request_does_not_turn_schemas_off():
    too_long = ProviderError(400, "context_length_exceeded")
    provider = Provider(too_long, too_long, reply("{}"))
    with pytest.raises(LLMError):
        provider.ask(json_schema=SCHEMA)
    provider.ask(json_schema=SCHEMA)
    assert _formats(provider) == ["json_schema", "json_object", "json_schema"]


def test_a_retired_model_is_not_asked_a_second_time_without_a_schema():
    gone = ProviderError(400, "The model has been decommissioned")
    gone.code = "model_decommissioned"
    provider = Provider(gone, reply("{}"), fallback_models=["spare"])
    provider.ask(json_schema=SCHEMA)
    assert provider.models == ["main", "spare"]
    assert _formats(provider) == ["json_schema", "json_schema"]


# --- unusual replies -----------------------------------------------------------------------


def test_a_reply_without_choices_is_an_empty_one():
    nothing = types.SimpleNamespace(choices=[], usage=None)
    assert Provider(nothing, reply("ok"), fallback_models=["spare"]).ask() == "ok"
    with pytest.raises(LLMEmptyReplyError):
        Provider(nothing).ask()


def test_a_long_run_of_white_space_takes_no_time():
    # In JSON mode some models write spaces or line breaks up to the token limit.
    start = time.perf_counter()
    assert strip_reasoning(" \n" * 50_000 + "<think>hm</think> ok") == "ok"
    assert strip_reasoning(" \n" * 50_000) == ""
    assert time.perf_counter() - start < 1
