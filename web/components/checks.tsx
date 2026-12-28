"use client";

import { Fragment, type ReactNode } from "react";
import { answerOf, claimsText, passageFromChunk, verdictText, type Passage } from "@/lib/answers";
import { diffWords } from "@/lib/diff";
import { formatDateTime, formatMs, modelName, plural } from "@/lib/format";
import { toolName } from "@/lib/progress";
import { isRunning, type Turn } from "@/lib/threads";
import type { AgentRunResult, Attempt, Claim, PipelineEvent, PlanStep, QueryResponse, ToolCall, UsageSummary } from "@/lib/types";
import { CheckIcon, CrossIcon } from "./icons";
import { PassageText } from "./passage-text";
import { RunLog } from "./run-log";
import { ClaimMarks } from "./verdict";
import { useWorkspace } from "./workspace-state";

/** How an answer came about and what was checked on the way. */
export function Checks({ turn }: { turn: Turn }) {
  if (isRunning(turn)) {
    return (
      <Part title="Running">
        <RunLog turn={turn} />
      </Part>
    );
  }
  if (turn.query) return <QueryChecks turn={turn} run={turn.query} />;
  if (turn.agent) return <AgentChecks turn={turn} run={turn.agent} />;
  if (turn.search) {
    return (
      <p className="px-4 py-5 leading-relaxed text-muted">
        A search only lists passages. Nothing was written, so there is nothing to check.
      </p>
    );
  }
  return turn.events.length > 0 ? (
    <Part title={turn.state === "stopped" ? "Until it was stopped" : "Until it failed"}>
      <RunLog turn={turn} />
    </Part>
  ) : (
    <p className="px-4 py-5 leading-relaxed text-muted">This run did not get far enough to be checked.</p>
  );
}

function Part({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="border-b border-rule px-4 py-4">
      <div className="mb-2 flex items-baseline justify-between gap-3">
        <h3 className="font-semibold">{title}</h3>
        {aside && <span className="shrink-0 text-note text-muted">{aside}</span>}
      </div>
      {children}
    </section>
  );
}

// --- the pipeline -------------------------------------------------------------------------------
function QueryChecks({ turn, run }: { turn: Turn; run: QueryResponse }) {
  const answer = answerOf(turn)!;
  return (
    <>
      <ClaimsPart turn={turn} claims={answer.claims} missing={answer.missing} judge={answer.judge} fallback={answer.explanation} />
      {run.attempt_history.length > 1 && <Drafts run={run} />}
      {run.searches.length > 0 && <Searches run={run} failed={failedSearch(turn)} />}
      <Relevance turn={turn} run={run} />
      <Part title="Run">
        <Facts
          rows={[
            ["Answer", run.cached ? `Stored, from a run on ${formatDateTime(run.cached_at)}` : "New run"],
            ["Time", timing(run.timings_ms)],
            ...usageRows(run.usage),
            ["Judge", answer.judge && modelName(answer.judge)],
            ["Saved", saved(run.history_saved)],
          ]}
        />
      </Part>
    </>
  );
}

function ClaimsPart({
  turn,
  claims,
  missing,
  judge,
  fallback,
}: {
  turn: Turn;
  claims: Claim[];
  missing: string;
  judge: string | null;
  /** What the evaluator said, for an answer without a list of claims. */
  fallback: string;
}) {
  const answer = answerOf(turn);
  return (
    <Part title="Claims" aside={answer && (claimsText(claims) ?? verdictText(answer.verdict))}>
      {claims.length > 0 ? (
        <ul className="space-y-2">
          {claims.map((claim, i) => (
            <li key={i} className={`grid grid-cols-[1rem_minmax(0,1fr)] gap-x-2 ${claim.supported ? "" : "text-pencil"}`}>
              <span className="flex h-5 items-center">
                {claim.supported ? (
                  <CheckIcon className="h-3.5 w-3.5 text-muted" />
                ) : (
                  <CrossIcon className="h-3.5 w-3.5 text-mark" />
                )}
              </span>
              <span className="min-w-0 wrap-anywhere">
                <span className="sr-only">{claim.supported ? "Supported: " : "Not supported: "}</span>
                {claim.text.replace(/\s*\[\d+\]/g, "")}{" "}
                {claim.documents.map((n) => (
                  <PassageLink key={n} turn={turn} number={n} />
                ))}
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="leading-relaxed text-muted">{fallback || "The claims of this answer were not checked."}</p>
      )}
      {missing && (
        <p className="mt-3 text-muted">
          Left out: <span className="text-ink">{missing}</span>
        </p>
      )}
      {(judge || claims.length > 0) && (
        <p className="mt-3 text-note leading-relaxed text-muted">
          Judged by a language model, which can be wrong. Open the passages to see for yourself.
        </p>
      )}
    </Part>
  );
}

function PassageLink({ turn, number }: { turn: Turn; number: number }) {
  const { inspector } = useWorkspace();
  return (
    <button
      type="button"
      aria-label={`Open source ${number}`}
      onClick={() => inspector.showPassage(turn.id, number)}
      className="relative mr-1 text-note font-semibold tabular-nums text-muted underline decoration-line underline-offset-[3px] before:absolute before:-inset-x-1 before:-inset-y-2 before:content-[''] hover:text-ink"
    >
      [{number}]
    </button>
  );
}

const REASON = {
  question: "for the question",
  insufficient: "because the first passages were not enough",
  incomplete: "for what the draft left out",
} as const;

/** A second search that failed is not in the result; only the run's own events tell of it. */
function failedSearch(turn: Turn): PipelineEvent | null {
  for (const event of turn.events) {
    if (!("seq" in event) && event.stage === "retrieve" && event.status === "error") return event;
  }
  return null;
}

function Searches({ run, failed }: { run: QueryResponse; failed: PipelineEvent | null }) {
  return (
    <Part title={run.searches.length === 1 && !failed ? "Search" : "Searches"}>
      <ol className="space-y-2.5">
        {run.searches.map((search, i) => (
          <li key={i} className="grid grid-cols-[1rem_minmax(0,1fr)] gap-x-2">
            <span className="tabular-nums text-muted">{i + 1}</span>
            <div className="min-w-0">
              <p className="wrap-anywhere">“{search.query}”</p>
              <p className={i > 0 ? "text-pencil" : "text-muted"}>
                {i > 0 ? "Repeated " : "Made "}
                {REASON[search.reason]}
              </p>
              <p className="text-muted">
                {plural(search.found, i > 0 ? "new passage" : "passage")}, {search.kept} relevant
              </p>
            </div>
          </li>
        ))}
        {failed && (
          <li className="grid grid-cols-[1rem_minmax(0,1fr)] gap-x-2">
            <span className="tabular-nums text-muted">{run.searches.length + 1}</span>
            <div className="min-w-0">
              <p className="wrap-anywhere">“{failed.query}”</p>
              <p className="text-error">This search failed. The answer rests on the passages found before.</p>
            </div>
          </li>
        )}
      </ol>
    </Part>
  );
}

/** The guardrail: which passages went to the writer, and which it was not given. */
function Relevance({ turn, run }: { turn: Turn; run: QueryResponse }) {
  const { inspector } = useWorkspace();
  const kept = run.used_chunks.map(passageFromChunk);
  const rejected = run.rejected_chunks.map(passageFromChunk);
  if (kept.length + rejected.length === 0) return null;
  const score = (passage: Passage) => passage.scores.find((s) => s.name === "relevance")?.value ?? "–";
  return (
    <Part title="Relevance check" aside={`${kept.length} kept, ${rejected.length} left out`}>
      {run.guardrail_failed && (
        <p className="mb-2 leading-relaxed text-notice">
          The check was not available for some passages, so they were used unchecked.
        </p>
      )}
      <ul>
        {kept.map((passage) => (
          <li key={passage.number} className="border-t border-rule first:border-t-0">
            <button
              type="button"
              onClick={() => inspector.showPassage(turn.id, passage.number)}
              className="group flex w-full items-baseline gap-2 py-1.5 text-left max-md:min-h-11"
            >
              <span className="w-4 shrink-0 tabular-nums text-muted">{passage.number}</span>
              <span className="min-w-0 flex-1 truncate underline-offset-[3px] group-hover:underline">{passage.source}</span>
              <span className="tabular-nums">{score(passage)}</span>
            </button>
          </li>
        ))}
        {rejected.map((passage, i) => (
          <li key={`r${i}`} className="border-t border-rule">
            <details className="group">
              <summary className="flex items-baseline gap-2 py-1.5 text-muted max-md:min-h-11">
                <span className="w-4 shrink-0">
                  <CrossIcon className="inline h-3 w-3" />
                </span>
                <span className="min-w-0 flex-1 truncate underline-offset-[3px] group-hover:underline">
                  {passage.source}
                  <span className="sr-only"> (left out)</span>
                </span>
                <span className="tabular-nums">{score(passage)}</span>
              </summary>
              <PassageText text={passage.text} filename={passage.source} className="pb-3 pl-6 text-[0.9375rem]" />
            </details>
          </li>
        ))}
      </ul>
    </Part>
  );
}

/** Each draft with its verdict, and what changed from the one before. */
function Drafts({ run }: { run: QueryResponse }) {
  return (
    <Part title="Drafts" aside={`draft ${run.best_attempt} is the answer`}>
      <ol className="space-y-4">
        {run.attempt_history.map((attempt, i) => {
          const before = run.attempt_history[i - 1];
          return (
            <li key={attempt.number}>
              <p className="flex flex-wrap items-center gap-x-2">
                <span className="font-medium">Draft {attempt.number}</span>
                <ClaimMarks claims={attempt.claims} />
                <span className={attempt.number === run.best_attempt ? "text-muted" : "text-pencil"}>
                  {draftOutcome(attempt, run)}
                </span>
              </p>
              <div className="mt-1.5 max-h-72 overflow-y-auto font-serif text-[0.9375rem] leading-normal wrap-anywhere" tabIndex={0} role="region" aria-label={`Text of draft ${attempt.number}`}>
                {before ? <Diff before={before.answer} after={attempt.answer} /> : <p className="whitespace-pre-line">{attempt.answer}</p>}
              </div>
            </li>
          );
        })}
      </ol>
    </Part>
  );
}

function draftOutcome(attempt: Attempt, run: QueryResponse): string {
  if (attempt.number === run.best_attempt) return "used";
  if (attempt.number < run.best_attempt || attempt.number < run.attempt_history.length) return "sent back";
  return "no better, not used";
}

function Diff({ before, after }: { before: string; after: string }) {
  return (
    <p className="whitespace-pre-line">
      {diffWords(before, after).map((change, i) =>
        change.kind === "same" ? (
          <Fragment key={i}>{change.text}</Fragment>
        ) : change.kind === "removed" ? (
          <Fragment key={i}>
            <del className="text-pencil decoration-mark">{change.text.trim()}</del>{" "}
          </Fragment>
        ) : (
          <ins key={i} className="bg-notice-tint no-underline">
            {change.text}
          </ins>
        ),
      )}
    </p>
  );
}

// --- the agent --------------------------------------------------------------------------------
function AgentChecks({ turn, run }: { turn: Turn; run: AgentRunResult }) {
  const v = run.verification;
  const pending = new Set(run.pending_approval.map((step) => step.tool));
  return (
    <>
      {pending.size > 0 && (
        <Part title="Waiting for approval">
          <p className="leading-relaxed">
            {[...pending].map((tool) => toolName(tool, true)).join(", ")} {pending.size === 1 ? "changes" : "change"}{" "}
            something on the server, so a person has to approve it first. None of the steps below has run.
          </p>
        </Part>
      )}
      {v && <ClaimsPart turn={turn} claims={v.claims} missing={v.missing} judge={v.judge_model} fallback={v.explanation} />}
      <Part title="Plan" aside={run.plan_source === "fallback" ? "no usable plan, so one search" : plural(run.plan.length, "step")}>
        <ol className="space-y-3">
          {run.plan.map((step, i) => (
            <PlanItem key={i} number={i + 1} step={step} call={run.steps[i]?.call ?? null} waiting={pending.has(step.tool)} />
          ))}
        </ol>
      </Part>
      {run.trace.length > 0 && (
        <Part title="Steps of the run">
          <RunLog turn={{ ...turn, events: run.trace }} />
        </Part>
      )}
      <Part title="Run">
        <Facts
          rows={[
            ["Drafts", run.attempts > 1 ? `${run.attempts}, draft ${run.best_attempt || run.attempts} used` : null],
            ["Time", run.trace.length ? formatMs(run.trace.reduce((sum, event) => sum + event.latency_ms, 0)) : null],
            [
              "Model calls",
              run.usage.llm_calls_made === undefined
                ? null
                : `${run.usage.llm_calls_made}${run.limits.max_llm_calls ? ` of at most ${run.limits.max_llm_calls}` : ""}`,
            ],
            ...usageRows(run.usage).filter(([name]) => name !== "Model calls"),
            ["Judge", v?.judge_model ? modelName(v.judge_model) : null],
            ["Time limit", run.limits.timeout_s ? `${run.limits.timeout_s} s` : null],
            ["Saved", saved(run.history_saved)],
          ]}
        />
      </Part>
    </>
  );
}

const CALL_STATUS: Record<ToolCall["status"], string> = {
  ok: "done",
  denied: "refused",
  needs_approval: "needs approval",
  invalid_input: "bad input",
  timeout: "too slow",
  error: "failed",
};

function PlanItem({
  number,
  step,
  call,
  waiting,
}: {
  number: number;
  step: PlanStep;
  call: ToolCall | null;
  waiting: boolean;
}) {
  const failed = call && call.status !== "ok";
  return (
    <li className="grid grid-cols-[1rem_minmax(0,1fr)] gap-x-2">
      <span className="tabular-nums text-muted">{number}</span>
      <div className="min-w-0">
        <p className="flex items-baseline justify-between gap-3">
          <span className="font-medium">{toolName(step.tool, true)}</span>
          <span className={`shrink-0 text-note ${failed ? "text-error" : waiting ? "text-notice" : "text-muted"}`}>
            {call ? `${CALL_STATUS[call.status]}, ${formatMs(call.latency_ms)}` : waiting ? "needs approval" : "not run"}
          </span>
        </p>
        <dl className="text-note wrap-anywhere">
          {Object.entries(step.input).map(([name, value]) => (
            <div key={name} className="flex gap-1.5">
              <dt className="shrink-0 text-muted">{name}</dt>
              <dd className="min-w-0 font-mono">{typeof value === "string" ? value : JSON.stringify(value)}</dd>
            </div>
          ))}
        </dl>
        {step.purpose && <p className="mt-0.5 text-muted">{step.purpose}</p>}
        {call?.status === "ok" && <p className="mt-0.5 text-muted">{outcome(call)}</p>}
        {call?.error && <p className="mt-0.5 text-error wrap-anywhere">{call.error}</p>}
      </div>
    </li>
  );
}

function outcome(call: ToolCall): string {
  if (Array.isArray(call.output)) return `Returned ${plural(call.output.length, "passage")}`;
  const output = call.output as { result?: unknown; error?: unknown } | null;
  if (output && typeof output === "object" && "result" in output) return `Returned ${JSON.stringify(output.result)}`;
  if (output && typeof output === "object" && typeof output.error === "string") return `Returned an error: ${output.error}`;
  return "Returned data, see Sources";
}

// --- facts of a run -------------------------------------------------------------------------------
type Row = [name: string, value: ReactNode];

function Facts({ rows }: { rows: Row[] }) {
  return (
    <dl className="grid grid-cols-[5.5rem_minmax(0,1fr)] gap-x-3 gap-y-1">
      {rows
        .filter(([, value]) => value !== null && value !== undefined && value !== "")
        .map(([name, value]) => (
          <Fragment key={name}>
            <dt className="text-muted">{name}</dt>
            <dd className="min-w-0 tabular-nums wrap-anywhere">{value}</dd>
          </Fragment>
        ))}
    </dl>
  );
}

const STAGE: Record<string, string> = {
  rewrite: "understanding the follow-up",
  retrieve: "searching",
  guardrail: "relevance check",
  generate: "writing",
  evaluate: "checking claims",
};

function timing(timings: QueryResponse["timings_ms"]): ReactNode {
  if (!timings || timings.total === undefined) return null;
  const stages = Object.entries(timings).filter(([stage]) => STAGE[stage]);
  return (
    <>
      {formatMs(timings.total)}
      {stages.length > 0 && (
        <span className="block text-muted">
          {stages.map(([stage, ms]) => `${STAGE[stage]} ${formatMs(ms)}`).join(", ")}
        </span>
      )}
    </>
  );
}

function usageRows(usage: Partial<UsageSummary> | null): Row[] {
  if (!usage) return [];
  const models = Object.entries(usage.by_model ?? {});
  return [
    ["Model calls", usage.llm_calls || null],
    [
      "Tokens",
      usage.total_tokens ? (
        <>
          {usage.total_tokens.toLocaleString()}
          <span className="block text-muted">
            {models
              .map(([model, use]) => `${modelName(model)} ${(use.prompt_tokens + use.completion_tokens).toLocaleString()}`)
              .join(", ")}
          </span>
        </>
      ) : null,
    ],
    ["Cost", typeof usage.estimated_cost_usd === "number" ? `about $${usage.estimated_cost_usd.toFixed(5)}` : null],
  ];
}

function saved(history: boolean | null): string | null {
  if (history === null) return null;
  return history ? "In your conversations, for as long as the session lasts" : "No: the storage is full or not available";
}
