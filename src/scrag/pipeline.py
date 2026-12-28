"""The self-correcting RAG orchestrator.

Stages:
    1. Retrieve   - fetch the top-k chunks for the question.
    2. Guardrail  - drop off-topic chunks and say whether the rest is enough. If not,
                    search once more for each thing that is missing, with other words,
                    and add what that finds.
    3. Generate   - answer from the numbered chunks, citing them as ``[n]``.
    4. Evaluate   - check the answer claim by claim against the same chunks.
    5. Correct    - rewrite an answer with unsupported claims, up to
                    ``max_self_correct_steps`` attempts in all. If the evaluator misses
                    something in the answer, search for that first.

Most wrong answers come from a chunk that was not retrieved, and rewriting can't add it
(docs/evaluation.md). So a correction looks for new evidence before it asks for new words,
and a run does so at most ``max_corrective_searches`` times. When no chunk is relevant,
the run says so instead of answering from irrelevant text.

Selection rule: an answer that passes; else one with most of its claims supported; else one
that declines; else the best-scoring one, and an unscored one only if there is no other.
Of equally well supported answers a complete one wins, then one that had more evidence, then
the first, so self-correction never returns a worse answer than one it already produced.

Failure rules:
    * Guardrail failure is not a rejection: unscored chunks are used.
    * Evaluator failure (``status != "ok"``) is not a low grade. The loop stops,
      because regenerating without a quality signal would be blind.
    * A failed corrective search changes nothing: the run goes on with what it has.
    * Generator failure on the first attempt propagates as ``LLMError``. On a
      retry it stops the loop and the best earlier attempt is returned.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any

from .agents.citations import check_citations
from .agents.evaluator import EvaluatorAgent, rank
from .agents.generator import GeneratorAgent
from .agents.guardrail import GuardrailAgent
from .errors import InvalidQueryError, LLMError, RunCancelledError, ScragError
from .logging_config import get_logger
from .models import Attempt, PipelineResult, ResultStatus, RetrievedChunk, Search, SearchReason
from .observability import metrics, set_attributes, span
from .retriever import SupportsRetrieve
from .run_control import control_run
from .usage import UsageLedger, track_usage

logger = get_logger(__name__)

NO_CONTEXT_ANSWER = "I could not find any relevant context to answer this question."
NOT_COVERED_ANSWER = "The documents do not answer this question."

# Receives one JSON-serializable progress event per pipeline stage.
ProgressListener = Callable[[dict[str, Any]], None]

# New chunks that each of several searches at once may add to the guardrail's prompt.
_SHARE = 3


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _safe(listener: ProgressListener | None) -> ProgressListener:
    """Wrap a listener so it can never break the pipeline."""
    if listener is None:
        return lambda event: None

    def emit(event: dict[str, Any]) -> None:
        try:
            listener(event)
        except Exception:  # noqa: BLE001 - progress reporting is best effort
            logger.warning("Progress listener failed", exc_info=True)

    return emit


@dataclass
class _Evidence:
    """The chunks of one run. It only grows, so ``[2]`` means the same in every attempt."""

    query: str
    top_k: int
    retriever: SupportsRetrieve
    kept: list[RetrievedChunk] = field(default_factory=list)
    rejected: list[RetrievedChunk] = field(default_factory=list)
    searches: list[Search] = field(default_factory=list)
    corrections: int = 0  # how often it was searched again
    guardrail_failed: bool = False
    available: list[int] = field(default_factory=list)  # chunks that each attempt could use

    @property
    def seen(self) -> set[str]:
        return {rc.chunk.id for rc in (*self.kept, *self.rejected)}


class SelfCorrectingRAGPipeline:
    def __init__(
        self,
        retriever: SupportsRetrieve,
        guardrail: GuardrailAgent,
        generator: GeneratorAgent,
        evaluator: EvaluatorAgent,
        *,
        top_k: int = 5,
        eval_threshold: float = 1.0,
        max_self_correct_steps: int = 2,
        max_corrective_searches: int = 1,
        timeout_s: float | None = None,
    ) -> None:
        if max_self_correct_steps < 1:
            raise ValueError("max_self_correct_steps must be at least 1")
        self.retriever = retriever
        self.guardrail = guardrail
        self.generator = generator
        self.evaluator = evaluator
        self.top_k = top_k
        self.eval_threshold = eval_threshold
        self.max_self_correct_steps = max_self_correct_steps
        self.max_corrective_searches = max_corrective_searches
        self.timeout_s = timeout_s

    def run(
        self,
        query: str,
        top_k: int | None = None,
        *,
        retriever: SupportsRetrieve | None = None,
        on_event: ProgressListener | None = None,
    ) -> PipelineResult:
        """Answer ``query``.

        ``retriever`` overrides the default one for this run only (e.g. a
        session-scoped retriever over a visitor's uploads). ``on_event``
        receives one progress event per stage (used for streaming responses);
        a failing listener never breaks the run.
        """
        if not query or not query.strip():
            raise InvalidQueryError("query must not be empty")
        notify = _safe(on_event)
        timings: dict[str, float] = {}

        def emit(event: dict[str, Any]) -> None:
            # Stage timings feed the response, the metrics and the listener.
            ms = event.get("ms")
            if ms is not None and event.get("status") != "started":
                stage = str(event["stage"])
                timings[stage] = round(timings.get(stage, 0.0) + ms, 1)
                metrics.STAGE_DURATION.labels(stage).observe(ms / 1000)
            notify(event)

        active = retriever or self.retriever
        ledger = UsageLedger()
        start = time.perf_counter()
        with (
            span("pipeline.run", scrag__retrieval_mode=getattr(active, "mode", None)) as current,
            track_usage(ledger),
            control_run(self.timeout_s),
        ):
            try:
                result = self._run(_Evidence(query, top_k or self.top_k, active), emit)
            except Exception:
                metrics.PIPELINE_RUNS.labels("error").inc()
                raise
            set_attributes(
                current,
                scrag__status=result.evaluation_status,
                scrag__attempts=result.attempts,
                scrag__best_attempt=result.best_attempt,
                scrag__searches=len(result.searches),
            )
        timings["total"] = _ms(start)
        metrics.PIPELINE_RUNS.labels(result.evaluation_status).inc()
        metrics.PIPELINE_ATTEMPTS.observe(result.attempts)
        return result.model_copy(update={"usage": ledger.summary(), "timings_ms": timings})

    def _run(self, evidence: _Evidence, emit: ProgressListener) -> PipelineResult:
        sufficient, queries = self._search(evidence, [evidence.query], "question", emit)
        if not evidence.seen:
            return self._without_attempt(
                evidence,
                NO_CONTEXT_ANSWER,
                "skipped",
                "No context was retrieved, so no answer was evaluated.",
            )
        if sufficient is False or not evidence.kept:
            self._correct_search(evidence, queries, "insufficient", emit)
        if not evidence.kept:
            return self._without_attempt(
                evidence,
                NOT_COVERED_ANSWER,
                "abstained",
                "None of the passages found was relevant to the question.",
            )

        history = self._self_correct(evidence, emit)
        best = self._select_best(history, evidence)
        return PipelineResult(
            query=evidence.query,
            answer=best.answer,
            evaluation_score=best.score,
            evaluation_explanation=best.explanation,
            evaluation_status=self._status(best),
            attempts=len(history),
            best_attempt=best.number,
            attempt_history=history,
            used_chunks=evidence.kept,
            rejected_chunks=evidence.rejected,
            searches=evidence.searches,
            guardrail_failed=evidence.guardrail_failed,
        )

    @staticmethod
    def _without_attempt(
        evidence: _Evidence, answer: str, status: ResultStatus, explanation: str
    ) -> PipelineResult:
        return PipelineResult(
            query=evidence.query,
            answer=answer,
            evaluation_score=None,
            evaluation_explanation=explanation,
            evaluation_status=status,
            attempts=0,
            best_attempt=0,
            used_chunks=[],
            rejected_chunks=evidence.rejected,
            searches=evidence.searches,
        )

    def _search(
        self,
        evidence: _Evidence,
        queries: list[str],
        reason: SearchReason,
        emit: ProgressListener,
    ) -> tuple[bool | None, list[str]]:
        """Retrieve chunks for ``queries``, filter them together, and add the new ones to the
        evidence.

        Returns whether they are enough to answer the question (None: unknown), and what
        to search for otherwise.
        """
        found: list[list[RetrievedChunk]] = []
        seen = evidence.seen
        failure: ScragError | None = None
        number = len(evidence.searches)
        limit = _SHARE if len(queries) > 1 else evidence.top_k
        for query in queries:
            number += 1
            try:
                new = self._retrieve(evidence, query, reason, number, seen, limit, emit)
            except RunCancelledError:
                raise
            except ScragError as exc:
                if not evidence.searches:
                    raise
                # What was found, and maybe written and checked, before is still good.
                logger.warning("A corrective search failed (%s); going on without it", exc.code)
                event = {"stage": "retrieve", "status": "error", "search": number}
                emit({**event, "reason": reason, "query": query, "count": 0})
                failure = exc
                break
            seen |= {rc.chunk.id for rc in new}
            found.append(new)

        # The best result of each search first.
        retrieved = [rc for row in zip_longest(*found) for rc in row if rc is not None]
        start = time.perf_counter()
        with span("pipeline.guardrail", scrag__candidates=len(retrieved)) as current:
            # A search for what the answer lacks has to find just that: most chunks on the
            # topic are relevant to the question, and would only cost another draft.
            wanted = queries[0] if reason == "incomplete" else evidence.query
            assessment = self.guardrail.assess(wanted, retrieved)
            set_attributes(current, scrag__kept=len(assessment.kept))
        kept = {rc.chunk.id for rc in assessment.kept}
        evidence.kept += sorted(assessment.kept, key=lambda rc: rc.rank_key, reverse=True)
        evidence.rejected += assessment.rejected
        evidence.guardrail_failed = evidence.guardrail_failed or assessment.failed
        evidence.searches += [
            Search(
                query=query,
                reason=reason,
                found=len(new),
                kept=sum(rc.chunk.id in kept for rc in new),
            )
            for query, new in zip(queries, found, strict=False)
        ]
        if retrieved:
            emit(
                {
                    "stage": "guardrail",
                    "status": "error" if assessment.failed else "done",
                    "search": len(evidence.searches),
                    "kept": len(assessment.kept),
                    "of": len(retrieved),
                    "sufficient": assessment.sufficient,
                    "ms": _ms(start),
                }
            )
        if failure is not None and not evidence.kept:
            raise failure  # whether the documents cover the question is not known
        return assessment.sufficient, assessment.search_queries

    @staticmethod
    def _retrieve(
        evidence: _Evidence,
        query: str,
        reason: SearchReason,
        number: int,
        seen: set[str],
        limit: int,
        emit: ProgressListener,
    ) -> list[RetrievedChunk]:
        """The best chunks for one query that the run has not seen yet."""
        start = time.perf_counter()
        with span(
            "pipeline.retrieve", scrag__top_k=evidence.top_k, scrag__reason=reason
        ) as current:
            retrieved = evidence.retriever.retrieve(query, evidence.top_k)
            retrieved = [rc for rc in retrieved if rc.chunk.id not in seen][:limit]
            set_attributes(current, scrag__chunks=len(retrieved))
        emit(
            {
                "stage": "retrieve",
                "status": "done",
                "search": number,
                "reason": reason,
                "query": query,
                "count": len(retrieved),
                "ms": _ms(start),
            }
        )
        return retrieved

    def _correct_search(
        self,
        evidence: _Evidence,
        queries: list[str],
        reason: SearchReason,
        emit: ProgressListener,
    ) -> bool:
        """Search again with ``queries``, if that is allowed and they are not repetitions.
        Returns whether it added anything to the evidence."""
        done = {" ".join(search.query.lower().split()) for search in evidence.searches}
        queries = [q for q in queries if q and " ".join(q.lower().split()) not in done]
        if evidence.corrections >= self.max_corrective_searches or not queries:
            return False
        evidence.corrections += 1
        before = len(evidence.kept)
        self._search(evidence, queries, reason, emit)
        return len(evidence.kept) > before

    def _self_correct(self, evidence: _Evidence, emit: ProgressListener) -> list[Attempt]:
        history: list[Attempt] = []
        previous_answer: str | None = None
        feedback: str | None = None
        for step in range(1, self.max_self_correct_steps + 1):
            emit({"stage": "generate", "status": "started", "attempt": step})
            start = time.perf_counter()
            try:
                with span("pipeline.generate", scrag__attempt=step):
                    reply = self.generator.generate(
                        evidence.query, evidence.kept, previous_answer, feedback
                    )
            except LLMError:
                emit({"stage": "generate", "status": "error", "attempt": step, "ms": _ms(start)})
                if not history:
                    raise
                logger.warning("Generation failed on attempt %d; keeping earlier attempts", step)
                break
            emit({"stage": "generate", "status": "done", "attempt": step, "ms": _ms(start)})
            answer, citations = check_citations(reply, len(evidence.kept))

            start = time.perf_counter()
            with span("pipeline.evaluate", scrag__attempt=step) as current:
                evaluation = self.evaluator.evaluate(evidence.query, answer, evidence.kept)
                set_attributes(current, scrag__score=evaluation.score)
            passed = evaluation.passes(self.eval_threshold)
            emit(
                {
                    "stage": "evaluate",
                    "status": evaluation.status,
                    "attempt": step,
                    "score": evaluation.score,
                    "passed": passed,
                    "abstained": evaluation.abstained,
                    "claims": len(evaluation.claims),
                    "supported": sum(claim.supported for claim in evaluation.claims),
                    "ms": _ms(start),
                }
            )
            evidence.available.append(len(evidence.kept))
            history.append(
                Attempt(
                    number=step,
                    answer=answer,
                    score=evaluation.score,
                    explanation=evaluation.explanation,
                    evaluation_status=evaluation.status,
                    abstained=evaluation.abstained,
                    claims=evaluation.claims,
                    missing=evaluation.missing,
                    citations=citations,
                    judge_model=evaluation.model,
                    truncated=getattr(reply, "truncated", False),
                )
            )
            logger.info("Attempt %d: %s, score %s", step, evaluation.status, evaluation.score)
            if not evaluation.ok or step == self.max_self_correct_steps:
                break
            # Something new to say, or something wrong to take back; otherwise the next
            # attempt would only say the same again.
            found_more = self._correct_search(evidence, [evaluation.missing], "incomplete", emit)
            unsupported = any(not claim.supported for claim in evaluation.claims)
            if not found_more and not unsupported:
                break
            previous_answer, feedback = answer, evaluation.explanation
        return history

    def _select_best(self, history: list[Attempt], evidence: _Evidence) -> Attempt:
        def key(attempt: Attempt) -> tuple[tuple[int, float, bool], int]:
            quality = rank(
                score=attempt.score,
                abstained=attempt.abstained,
                missing=attempt.missing,
                threshold=self.eval_threshold,
            )
            # Otherwise equal: the one written with more to go by, then the first.
            return quality, evidence.available[attempt.number - 1]

        return max(history, key=key)

    def _status(self, attempt: Attempt) -> ResultStatus:
        if attempt.abstained:
            return "abstained"
        if attempt.score is None:
            return "unavailable"
        return "passed" if attempt.score >= self.eval_threshold else "below_threshold"
