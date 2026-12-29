"""SCRAG as it was in release 0.7.7, for a comparison with today's pipeline.

    mkdir DIR && git archive v0.7.7 src | tar -x -C DIR
    python scripts/hard_questions.py multihop --earlier DIR --configs self_correcting,0.7.7 ...

It is the whole release and not only its prompts: its chunks, index, search, agents, client
and default models. It is loaded beside today's package under another name. Only the limits
and the count of the requests are today's, because both use the same quota.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from eval_common import adapted, open_container

from scrag import errors
from scrag.config import Settings
from scrag.evaluation_compare import Answered
from scrag.evaluation_runs import PacedClient, ReplyStore
from scrag.usage import current_ledger

RELEASE = "0.7.7"
_SOURCE = "de8baea3d9e0ed36"  # fingerprint() of its src/scrag, commit 244442a


def fingerprint(source: Path) -> str:
    """Of all modules in ``source``, whatever their line endings are."""
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py"), key=lambda path: path.relative_to(source).as_posix()):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()[:16]


def load(checkout: Path, expected: str = _SOURCE, name: str = "scrag_earlier") -> ModuleType:
    """The package in ``checkout``/src/scrag. It imports itself by relative names only, so
    it can have another name than today's."""
    source = checkout / "src" / "scrag"
    if not source.is_dir() or fingerprint(source) != expected:
        sys.exit(f"{source} is not the unchanged source of release {RELEASE}")
    spec = importlib.util.spec_from_file_location(
        name, source / "__init__.py", submodule_search_locations=[str(source)]
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return package


class _Provider:
    """The release's own client, with today's errors and usage: PacedClient reads both."""

    def __init__(self, package: Any, client: Any) -> None:
        self._package, self._client = package, client

    def complete(self, **request: Any) -> str:
        spent = self._package.usage.UsageLedger()
        try:
            with self._package.usage.track_usage(spent):
                return str(self._client.complete(**request))
        except self._package.errors.LLMError as exc:
            today = getattr(errors, type(exc).__name__, errors.LLMError)
            raise today(str(exc)) from exc.__cause__
        finally:
            if spent.calls and (ledger := current_ledger()) is not None:
                ledger.record(request["model"], spent.prompt_tokens, spent.completion_tokens)


class _ForAgents:
    """The paced client, with the errors that the release's agents know."""

    def __init__(self, package: Any, client: PacedClient) -> None:
        self._package, self._client = package, client

    def complete(self, **request: Any) -> str:
        try:
            return self._client.complete(**request)
        except errors.LLMError as exc:
            raise self._package.errors.LLMError(str(exc)) from exc


class _Recording:
    """A retriever that keeps what it found: the release's result has only what was used."""

    def __init__(self, retriever: Any) -> None:
        self._retriever = retriever
        self.mode = retriever.mode
        self.found: list[Any] = []

    def retrieve(self, query: str, top_k: int | None = None) -> list[Any]:
        found: list[Any] = self._retriever.retrieve(query, top_k)
        self.found.extend(found)
        return found


class EarlierRelease:
    def __init__(self, package: ModuleType, index_dir: Path, today: Settings) -> None:
        self.package: Any = package
        # Its own defaults, and from today's settings only where the models are asked.
        self.settings = self.package.Settings(
            _env_file=None,
            llm_api_key=today.llm_api_key,
            llm_base_url=today.llm_base_url,
            llm_max_retries=0,
            index_dir=index_dir,
        )
        self.models = {
            self.settings.generator_model,
            self.settings.guardrail_model,
            self.settings.evaluator_model,
        }
        self.container: Any = None

    def open(
        self,
        documents: list[tuple[str, str]],
        paced: PacedClient,
        replies: Path | None,
        client: Any = None,
    ) -> None:
        """``paced`` is today's client: its limits and its count of requests hold for both."""
        client = client or adapted(
            self.package.llm.client.OpenAICompatibleClient(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout,
                max_retries=0,
            ),
            self.settings.llm_base_url,
        )
        own = PacedClient(
            _Provider(self.package, client),
            paced.limits,
            usage=paced.usage,
            replies=ReplyStore(replies),
        )
        self.container = open_container(
            self.settings, _ForAgents(self.package, own), documents, self.package
        )

    def answer(self, question: str, top_k: int) -> Answered:
        retriever = _Recording(self.container.retriever)
        try:
            result = self.container.pipeline.run(question, top_k=top_k, retriever=retriever)
        except self.package.errors.ScragError as exc:
            raise errors.LLMError(str(exc)) from exc
        return Answered(
            result.answer,
            result.used_chunks,
            retriever.found,
            retriever.found,
            attempts=result.attempts,
            status=result.evaluation_status,
        )

    def about(self) -> dict[str, Any]:
        """For the reports."""
        return {
            "release": self.package.__version__,
            "generator": self.settings.generator_model,
            "guardrail": self.settings.guardrail_model,
            "evaluator": self.settings.evaluator_model,
            "eval_threshold": self.settings.eval_threshold,
            "chunks": len(self.container.store),
        }
