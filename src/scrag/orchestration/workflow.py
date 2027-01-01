"""Bounded plan -> execute -> synthesize -> verify agent workflow.

Stages (each recorded in the run's ``trace``):

1. **Plan** - a planner LLM call turns the task into at most ``max_steps`` tool
   calls, choosing only from the enabled tools' catalog. Unparseable or empty
   plans fall back to a single ``document_search`` on the task.
2. **Approve** - if any planned tool is ``sensitive`` and not approved for this
   run, nothing executes: the run returns ``awaiting_approval`` with the plan,
   so a human can re-submit with ``approved_tools``, and with ``approved_steps`` to
   approve nothing but the steps that were shown.
3. **Execute** - steps are independent, so they run concurrently through the
   tool registry (schema validation, permissions, timeouts, audit records).
4. **Synthesize** - a writer LLM answers from the tool results only, citing
   them as ``[1]``.
5. **Verify** - the evaluator checks the answer's claims against the evidence; below
   the threshold the writer gets one corrective attempt (feedback included) and the
   best-scoring answer is kept, also when the second attempt cannot be finished.

Hard limits: steps, LLM calls and wall-clock time. There is no open-ended loop.

Prompt-injection posture: the planner never sees retrieved text (so documents
can't choose tools), evidence reaches the writer and the evaluator inside delimiters
marked as untrusted data, and neither has tool access.
"""

from __future__ import annotations

import contextvars
import json
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from ..agents._parsing import parse_json_object
from ..agents._prompting import UNTRUSTED_NOTICE, documents_block, tagged, without_copies
from ..agents.citations import check_citations
from ..agents.evaluator import Evaluation, EvaluatorAgent, rank
from ..errors import LLMError, RunTimeoutError
from ..llm.client import ChatClient
from ..logging_config import get_logger
from ..models import ApprovedStep, Chunk, Claim, RetrievedChunk
from ..observability import metrics, set_attributes, span
from ..run_control import RunControl, control_run
from ..usage import UsageLedger, track_usage
from .tools import Tool, ToolCall, ToolRegistry

logger = get_logger(__name__)

RunStatus = Literal["completed", "awaiting_approval", "failed"]


class PlanStep(BaseModel):
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    purpose: str = ""


class StepResult(BaseModel):
    index: int
    purpose: str
    call: ToolCall


class TraceEvent(BaseModel):
    seq: int
    stage: Literal["plan", "approval", "tool", "synthesize", "verify", "limit"]
    name: str
    status: str
    latency_ms: float = 0.0
    detail: str = ""


class Verification(BaseModel):
    score: float | None
    explanation: str
    status: str
    passed: bool
    abstained: bool = False
    claims: list[Claim] = Field(default_factory=list)
    missing: str = ""
    judge_model: str | None = None


class Evidence(BaseModel):
    """What one ``[n]`` in the answer refers to: ``evidence[n - 1]``."""

    source: str
    text: str


class AgentRunResult(BaseModel):
    task: str
    status: RunStatus
    answer: str | None = None
    plan: list[PlanStep]
    plan_source: Literal["planner", "fallback"]
    steps: list[StepResult] = Field(default_factory=list)
    pending_approval: list[PlanStep] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    citations: list[int] = Field(default_factory=list)
    verification: Verification | None = None
    attempts: int = 0
    best_attempt: int = Field(default=0, description="Whose answer was returned (0: none).")
    trace: list[TraceEvent] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    limits: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class WorkflowLimits:
    max_steps: int = 4
    max_llm_calls: int = 6
    timeout_s: float = 90.0
    max_parallel: int = 4


_PLANNER_SYSTEM = (
    "You are a planning agent. Break the user's task into at most {max_steps} tool "
    "calls chosen ONLY from the tool catalog below. Use document_search for anything "
    "that needs knowledge-base facts (one focused query per call), calculator for "
    "arithmetic, and any other tool only for what its description says. Do not call "
    "a tool that the task does not need. Reply with JSON only: "
    '{{"steps": [{{"tool": "<name>", "input": {{...}}, "purpose": "<why>"}}]}}\n\n'
    "Tool catalog:\n{catalog}"
)

_WRITER_SYSTEM = f"""You are a careful writer. Carry out the user's task using ONLY the numbered \
documents, which are the results of the tools that were run for it.

- After each statement, put the number of the document that supports it in brackets: [1], \
or [1][3] for two documents.
- If they cover only part of the task, do that part and say what they do not cover. If they \
cover none of it, say so in one sentence. Never guess.
- Write in the language of the task. Start with the answer itself.

{UNTRUSTED_NOTICE}"""


class BudgetExceeded(Exception):
    """Internal: a hard limit stopped the run."""


@dataclass(frozen=True)
class _Written:
    """The answer of a run, and what is known about it."""

    answer: str
    citations: list[int]
    verification: Verification
    attempt: int


class AgentWorkflow:
    def __init__(
        self,
        client: ChatClient,
        model: str,
        registry: ToolRegistry,
        evaluator: EvaluatorAgent,
        *,
        limits: WorkflowLimits | None = None,
        eval_threshold: float = 1.0,
        max_tokens: int | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.registry = registry
        self.evaluator = evaluator
        self.limits = limits or WorkflowLimits()
        self.eval_threshold = eval_threshold
        self.max_tokens = max_tokens

    # --- public ------------------------------------------------------------------
    def run(
        self,
        task: str,
        *,
        approved: frozenset[str] = frozenset(),
        approved_steps: list[ApprovedStep] | None = None,
        registry: ToolRegistry | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult:
        """Run the bounded workflow for ``task``.

        ``approved`` names the sensitive tools that may run. ``approved_steps`` limits
        that to these steps: the plan is made again, and can differ from the one shown.
        ``registry`` replaces the default tools for this run only (e.g. a
        document search over a visitor's own uploads). ``on_event`` receives
        each trace event as it is recorded (used for streaming responses).
        """
        ledger = UsageLedger()
        with (
            span("agent.run") as current,
            track_usage(ledger),
            control_run(self.limits.timeout_s) as control,
        ):
            run = _Run(self.limits, control, on_event)
            result = self._run(
                task.strip(), approved, approved_steps, run, registry or self.registry
            )
            set_attributes(
                current,
                scrag__status=result.status,
                scrag__plan_source=result.plan_source,
                scrag__steps=len(result.steps),
            )
        metrics.AGENT_RUNS.labels(result.status).inc()
        result.usage = {**ledger.summary(), "llm_calls_made": run.llm_calls}
        result.limits = {
            "max_steps": self.limits.max_steps,
            "max_llm_calls": self.limits.max_llm_calls,
            "timeout_s": self.limits.timeout_s,
        }
        result.trace = run.trace
        return result

    # --- stages ------------------------------------------------------------------
    def _run(
        self,
        task: str,
        approved: frozenset[str],
        approved_steps: list[ApprovedStep] | None,
        run: _Run,
        registry: ToolRegistry,
    ) -> AgentRunResult:
        plan, source = self._plan(task, run, registry)
        pending = [
            step
            for step in plan
            if (tool := registry.tools.get(step.tool)) is not None
            and tool.permission == "sensitive"
            and not (step.tool in approved and _was_shown(step, approved_steps, tool))
        ]
        if pending:
            run.event("approval", ",".join(s.tool for s in pending), "awaiting_approval")
            return AgentRunResult(
                task=task,
                status="awaiting_approval",
                plan=plan,
                plan_source=source,
                pending_approval=pending,
            )

        steps: list[StepResult] = []
        try:
            steps = self._execute(plan, approved, run, registry)
            evidence = collect_evidence(steps)
            if not evidence:
                return AgentRunResult(
                    task=task,
                    status="completed",
                    answer="The tools returned no usable evidence, so no answer was written.",
                    plan=plan,
                    plan_source=source,
                    steps=steps,
                )
            best, attempts = self._write_and_verify(task, evidence, run)
        except (BudgetExceeded, LLMError) as exc:
            reason = run.stopped(exc, "writer" if steps else "tools")
            return AgentRunResult(
                task=task,
                status="failed",
                plan=plan,
                plan_source=source,
                steps=steps,
                error=reason,
            )
        return AgentRunResult(
            task=task,
            status="completed",
            answer=best.answer,
            plan=plan,
            plan_source=source,
            steps=steps,
            evidence=[Evidence(source=chunk.source, text=chunk.text) for chunk in evidence],
            citations=best.citations,
            verification=best.verification,
            attempts=attempts,
            best_attempt=best.attempt,
        )

    def _plan(
        self, task: str, run: _Run, registry: ToolRegistry
    ) -> tuple[list[PlanStep], Literal["planner", "fallback"]]:
        catalog = [
            {
                "name": spec["name"],
                "description": spec["description"],
                "permission": spec["permission"],
                "input": {
                    key: prop.get("description", prop.get("type", ""))
                    for key, prop in spec["input_schema"].get("properties", {}).items()
                },
            }
            for spec in registry.specs()
            if spec["enabled"]
        ]
        offered = {spec["name"] for spec in catalog}
        system = _PLANNER_SYSTEM.format(
            max_steps=self.limits.max_steps, catalog=json.dumps(catalog, indent=1)
        )
        start = time.perf_counter()
        try:
            content = run.llm(
                lambda: self.client.complete(
                    model=self.model,
                    system=system,
                    user=f"Task:\n{task}",
                    max_tokens=512,
                    temperature=0.0,
                    json_mode=True,
                )
            )
            obj = parse_json_object(content)
            raw_steps = obj.get("steps") if obj else None
            steps = [
                PlanStep.model_validate(s)
                for s in (raw_steps if isinstance(raw_steps, list) else [])
                if isinstance(s, dict) and isinstance(s.get("tool"), str) and s["tool"] in offered
            ][: self.limits.max_steps]
        except (LLMError, BudgetExceeded, ValueError) as exc:
            logger.warning("Planner failed (%s); using fallback plan", type(exc).__name__)
            steps = []
        latency = (time.perf_counter() - start) * 1000
        if not steps:
            run.event("plan", "planner", "fallback", latency, "no usable plan")
            return [
                PlanStep(
                    tool="document_search",
                    input={"query": task[:500]},
                    purpose="Fallback: search the knowledge base for the task.",
                )
            ], "fallback"
        run.event("plan", "planner", "ok", latency, f"{len(steps)} step(s)")
        return steps, "planner"

    def _execute(
        self, plan: list[PlanStep], approved: frozenset[str], run: _Run, registry: ToolRegistry
    ) -> list[StepResult]:
        run.control.check()

        def call(step: PlanStep) -> ToolCall:
            return registry.invoke(step.tool, step.input, approved=approved)

        workers = max(1, min(self.limits.max_parallel, len(plan)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, call, step) for step in plan]
            calls = [f.result() for f in futures]
        results = []
        for i, (step, tool_call) in enumerate(zip(plan, calls, strict=True), start=1):
            run.event(
                "tool", step.tool, tool_call.status, tool_call.latency_ms, tool_call.error or ""
            )
            results.append(StepResult(index=i, purpose=step.purpose, call=tool_call))
        return results

    def _write_and_verify(
        self, task: str, evidence: list[Chunk], run: _Run
    ) -> tuple[_Written, int]:
        """The best answer of at most two attempts, and how many were made."""
        prompt = f"{documents_block(evidence)}\n\nTask:\n{task}"
        chunks = [RetrievedChunk(chunk=chunk, score=1.0) for chunk in evidence]
        best: _Written | None = None
        attempts = 0
        user = prompt
        for attempt in (1, 2):
            try:
                start = time.perf_counter()
                reply = run.llm(
                    lambda u=user: self.client.complete(
                        model=self.model,
                        system=_WRITER_SYSTEM,
                        user=u,
                        temperature=0.2,
                        max_tokens=self.max_tokens,
                    )
                )
                run.event("synthesize", "writer", "ok", (time.perf_counter() - start) * 1000)
            except (BudgetExceeded, LLMError) as exc:
                if best is None:
                    raise
                run.stopped(exc, "writer")  # the first answer and its verdict still stand
                break
            answer, citations = check_citations(without_copies(reply), len(evidence))
            start = time.perf_counter()
            try:
                evaluation = run.llm(lambda a=answer: self.evaluator.evaluate(task, a, chunks))
            except (BudgetExceeded, RunTimeoutError) as exc:
                run.stopped(exc, "evaluator")
                evaluation = Evaluation(
                    score=None,
                    explanation="The run was out of time before the answer could be checked.",
                    status="error",
                )
            attempts = attempt
            verification = Verification(
                score=evaluation.score,
                explanation=evaluation.explanation,
                status=evaluation.status,
                passed=evaluation.passes(self.eval_threshold),
                abstained=evaluation.abstained,
                claims=evaluation.claims,
                missing=evaluation.missing,
                judge_model=evaluation.model,
            )
            run.event(
                "verify",
                "evaluator",
                evaluation.status,
                (time.perf_counter() - start) * 1000,
                "" if evaluation.score is None else f"score {evaluation.score:.2f}",
            )
            written = _Written(answer, citations, verification, attempt)
            if best is None or self._rank(verification) > self._rank(best.verification):
                best = written
            unsupported = any(not claim.supported for claim in evaluation.claims)
            if not evaluation.ok or not unsupported or not run.can_call(2):
                break
            user = (
                f"{prompt}\n\nYour previous answer:\n{tagged('answer', answer)}\n\n"
                "What a reviewer found when checking it:\n"
                f"{tagged('review', evaluation.explanation)}\n\n"
                "Write the answer again. Remove or correct each statement that the documents "
                "do not support. Do not mention the review."
            )
        assert best is not None
        return best, attempts

    def _rank(self, verification: Verification) -> tuple[int, float, bool]:
        return rank(
            score=verification.score,
            abstained=verification.abstained,
            missing=verification.missing,
            threshold=self.eval_threshold,
        )


class _Run:
    """Per-run budget and trace bookkeeping."""

    def __init__(
        self,
        limits: WorkflowLimits,
        control: RunControl,
        listener: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.limits = limits
        self.control = control
        self.llm_calls = 0
        self.trace: list[TraceEvent] = []
        self.listener = listener

    def event(
        self, stage: Any, name: str, status: str, latency_ms: float = 0.0, detail: str = ""
    ) -> None:
        event = TraceEvent(
            seq=len(self.trace) + 1,
            stage=stage,
            name=name,
            status=status,
            latency_ms=round(latency_ms, 1),
            detail=detail[:300],
        )
        self.trace.append(event)
        if self.listener is not None:
            try:
                self.listener(event.model_dump())
            except Exception:  # noqa: BLE001 - progress reporting is best effort
                logger.warning("Agent progress listener failed", exc_info=True)

    def stopped(self, exc: Exception, name: str) -> str:
        """Record why ``name`` could not go on; returns the reason."""
        limit = isinstance(exc, BudgetExceeded | RunTimeoutError)
        reason = "limit reached" if limit else "LLM unavailable"
        self.event("limit" if limit else "synthesize", name, reason)
        return reason

    def can_call(self, n: int = 1) -> bool:
        return self.llm_calls + n <= self.limits.max_llm_calls

    def llm(self, fn: Any) -> Any:
        self.control.check()
        if not self.can_call():
            raise BudgetExceeded("llm call budget")
        self.llm_calls += 1
        return fn()


def _was_shown(step: PlanStep, approved_steps: list[ApprovedStep] | None, tool: Tool) -> bool:
    if approved_steps is None:
        return True

    def filled(raw: dict[str, Any]) -> dict[str, Any]:  # so that {} equals its defaults
        try:
            return tool.input_model.model_validate(raw).model_dump()
        except ValidationError:
            return raw

    return any(
        shown.tool == step.tool and filled(shown.input) == filled(step.input)
        for shown in approved_steps
    )


def collect_evidence(steps: list[StepResult]) -> list[Chunk]:
    """The successful tool outputs as documents to write from, each text only once
    (searches with similar queries find the same chunks)."""
    unique: dict[tuple[str, str], Chunk] = {}
    for source, text in _outputs(steps):
        unique.setdefault((source, text), Chunk(id=f"e{len(unique) + 1}", source=source, text=text))
    return list(unique.values())


def _outputs(steps: list[StepResult]) -> Iterator[tuple[str, str]]:
    for step in steps:
        call = step.call
        if call.status != "ok":
            continue
        if call.tool == "document_search" and isinstance(call.output, list):
            for hit in call.output:
                yield str(hit.get("source", "")), str(hit.get("text", ""))
        else:
            yield f"tool:{call.tool}", json.dumps(call.output, default=str)[:4000]
