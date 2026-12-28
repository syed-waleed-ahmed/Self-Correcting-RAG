"""Provider-agnostic chat client over any OpenAI-compatible endpoint.

Works with Groq (default), OpenAI, or a local vLLM/Ollama-compatible server by
changing ``base_url`` and ``model``. Provider errors become :class:`LLMError` (or
:class:`LLMRateLimitError` for quota/rate limits), so callers don't depend on the
SDK's exception types.

Outages, timeouts and rate limits are retried with exponential backoff, always
within the time the current run has left (:mod:`scrag.run_control`). The SDK's own
retries are off: they can wait minutes for a rate limit without knowing of that time.

Optional ``fallback_models``: when a model is rate limited, no longer served or
returns nothing, the same call goes to each fallback in order. Free-tier quotas
are per model, so a fallback also adds headroom; providers retire free models with
little notice (Groq did twice in 2026).
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from ..errors import LLMEmptyReplyError, LLMError, LLMModelUnavailableError, LLMRateLimitError
from ..loaders import storable_text
from ..logging_config import get_logger
from ..observability import metrics, set_attributes, span
from ..run_control import current_run
from ..usage import current_ledger

__all__ = [
    "ChatClient",
    "Completion",
    "LLMError",
    "LLMModelUnavailableError",
    "LLMRateLimitError",
    "OpenAICompatibleClient",
]

# Provider error codes that mean "this model can't be used", not "this request is bad".
_MODEL_GONE_CODES = {"model_not_found", "model_decommissioned", "model_not_active"}


def _model_unavailable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    code = getattr(exc, "code", None)
    return status == 404 or (status == 400 and code in _MODEL_GONE_CODES)


logger = get_logger(__name__)

# Some reasoning models (e.g. Qwen3 in "raw" mode) write their reasoning before the
# answer, as <think>...</think>; it must never reach parsers or users. The opening tag
# may be missing (some chat templates put it into the prompt), and so may the closing
# one, when the reasoning used up the token limit. Only the start counts: further on,
# "<think>" is something the answer talks about.
_REASONING_RE = re.compile(
    r"\A(?:<think>.*?(?:</think>|\Z)|(?:(?!<think>).)*?</think>[ \t]*(?=\n|\Z))",
    re.DOTALL | re.IGNORECASE,
)

_RETRY_STATUSES = frozenset({408, 409, 429})
_MAX_RETRY_WAIT_S = 20.0


def strip_reasoning(content: str) -> str:
    """``content`` without the reasoning in front of the answer."""
    # Space first: as part of the pattern, a long run of it would take quadratic time.
    return _REASONING_RE.sub("", content.lstrip()).strip()


class Completion(str):
    """The text of a reply, with the model that wrote it (a fallback may have)."""

    model: str | None = None
    truncated: bool = False  # cut off at the token limit

    @classmethod
    def of(cls, text: str, *, model: str | None, truncated: bool = False) -> Completion:
        completion = cls(text)
        completion.model = model
        completion.truncated = truncated
        return completion


@runtime_checkable
class ChatClient(Protocol):
    """Minimal chat interface the agents depend on (easily faked in tests)."""

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return the assistant message content for a single-turn prompt.

        ``json_schema`` asks for JSON in that shape, where the provider can enforce it,
        and otherwise for any JSON object, like ``json_mode``: the prompt has to describe
        the shape as well, and the reply still has to be checked.
        """


class OpenAICompatibleClient:
    """Concrete :class:`ChatClient` backed by the ``openai`` SDK."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout: float = 30.0,
        max_retries: int = 3,
        fallback_models: Sequence[str] = (),
        reasoning_effort: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError("No LLM API key configured. Set GROQ_API_KEY (or SCRAG_LLM_API_KEY).")
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.timeout = timeout
        self.max_retries = max_retries
        self.fallback_models = [m for m in fallback_models if m]
        self.reasoning_effort = dict(reasoning_effort or {})
        self._sleep = sleep
        self._no_schema: set[str] = set()  # models that turned out not to support schemas

    def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        """Return the assistant message, falling back to other models if this one is
        rate limited, no longer served or silent (other errors are raised)."""
        request: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        candidates = [model, *(m for m in self.fallback_models if m != model)]
        for i, candidate in enumerate(candidates):
            last = i + 1 == len(candidates)
            try:
                return self._complete_with_retries(
                    candidate, request, json_mode, json_schema, wait_for_rate_limit=last
                )
            except (LLMRateLimitError, LLMModelUnavailableError, LLMEmptyReplyError) as exc:
                if last:
                    raise
                logger.warning(
                    "LLM model %s: %s; falling back to %s", candidate, exc.code, candidates[i + 1]
                )
        raise AssertionError("unreachable: the last candidate either returns or raises")

    def _complete_with_retries(
        self,
        model: str,
        request: dict[str, Any],
        json_mode: bool,
        json_schema: dict[str, Any] | None,
        *,
        wait_for_rate_limit: bool,
    ) -> Completion:
        schema = None if model in self._no_schema else json_schema
        schema_refused = False
        retries = 0
        while True:
            try:
                reply = self._complete_once(model, request, json_mode, json_schema, schema)
            except LLMError as exc:
                if (run := current_run()) is not None:
                    run.check()  # a call that used up the time is a timeout of the run
                cause = exc.__cause__
                if (
                    schema is not None
                    and getattr(cause, "status_code", None) == 400
                    and not isinstance(exc, LLMModelUnavailableError)
                ):
                    # The model has no schema support, or its reply didn't fit the schema, or
                    # the request itself is bad: then it fails without a schema, too.
                    schema_refused = "failed_generation" not in str(cause)
                    schema = None
                    continue
                if isinstance(exc, LLMRateLimitError) and not wait_for_rate_limit:
                    raise  # another model can answer now
                delay = _retry_delay(cause, retries)
                if delay is None or retries >= self.max_retries or not _time_for(delay):
                    raise
                logger.warning("LLM model %s: retrying in %.1fs", model, delay)
                self._sleep(delay)
                retries += 1
            else:
                if schema_refused:
                    self._no_schema.add(model)
                return reply

    def _complete_once(
        self,
        model: str,
        request: dict[str, Any],
        json_mode: bool,
        json_schema: dict[str, Any] | None,
        schema: dict[str, Any] | None,
    ) -> Completion:
        kwargs: dict[str, Any] = {"model": model, **request, "timeout": self.timeout}
        if schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            }
        elif json_mode or json_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        if effort := self.reasoning_effort.get(model):
            kwargs["extra_body"] = {"reasoning_effort": effort}
        run = current_run()
        if run is not None:
            run.check()
            remaining = run.remaining()
            if remaining is not None:
                kwargs["timeout"] = min(self.timeout, remaining)

        start = time.perf_counter()
        with span(
            "llm.chat",
            gen_ai__system="openai_compatible",
            gen_ai__operation__name="chat",
            gen_ai__request__model=model,
        ) as current:
            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - normalize all provider errors
                rate_limited = getattr(exc, "status_code", None) == 429
                metrics.LLM_CALLS.labels(model, "rate_limited" if rate_limited else "error").inc()
                metrics.LLM_DURATION.labels(model).observe(time.perf_counter() - start)
                # Full provider detail goes to server logs only; the API layer
                # returns a generic, client-safe message.
                logger.error("LLM request failed for model %s: %s", model, exc)
                if rate_limited:
                    raise LLMRateLimitError(f"LLM rate limited: {exc}") from exc
                if _model_unavailable(exc):
                    raise LLMModelUnavailableError(f"LLM model unavailable: {exc}") from exc
                raise LLMError(f"LLM request failed: {exc}") from exc

            metrics.LLM_DURATION.labels(model).observe(time.perf_counter() - start)
            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion = int(getattr(usage, "completion_tokens", 0) or 0)
                metrics.LLM_TOKENS.labels(model, "prompt").inc(prompt)
                metrics.LLM_TOKENS.labels(model, "completion").inc(completion)
                set_attributes(
                    current,
                    gen_ai__usage__input_tokens=prompt,
                    gen_ai__usage__output_tokens=completion,
                )
                ledger = current_ledger()
                if ledger is not None:
                    ledger.record(model, prompt, completion)
        choice = response.choices[0] if response.choices else None
        content = None if choice is None else choice.message.content
        text = strip_reasoning(storable_text(content or ""))
        truncated = getattr(choice, "finish_reason", None) == "length"
        metrics.LLM_CALLS.labels(model, "ok" if text else "empty").inc()
        if not text:
            raise LLMEmptyReplyError(f"model {model} returned no text (truncated: {truncated})")
        if truncated:
            logger.warning("The reply of LLM model %s was cut off at the token limit", model)
        return Completion.of(text, model=model, truncated=truncated)


def _retry_delay(exc: BaseException | None, retries: int) -> float | None:
    """How long to wait before trying again after ``exc``, or None if that won't help."""
    status = getattr(exc, "status_code", None)
    if status is None:
        from openai import APIConnectionError  # timeouts included

        if not isinstance(exc, APIConnectionError):
            return None
    elif status not in _RETRY_STATUSES and status < 500:
        return None
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        wait = float(headers.get("retry-after", ""))
    except ValueError:
        wait = min(8.0, 0.5 * 2**retries) * random.uniform(0.75, 1.0)
    return wait if 0 <= wait <= _MAX_RETRY_WAIT_S else None


def _time_for(delay: float) -> bool:
    run = current_run()
    remaining = None if run is None else run.remaining()
    return remaining is None or delay < remaining
