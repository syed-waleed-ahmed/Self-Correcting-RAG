"use client";

import { useState } from "react";
import { useApp } from "@/app/providers";
import { evidenceFromSteps } from "@/lib/agent";
import { api, describeError, type AgentRunResult, type Scope, type TraceEvent } from "@/lib/api";
import { Markdown } from "./markdown";
import { ScopeSelector } from "./scope";
import {
  CheckGlyph,
  ErrorNote,
  LogRow,
  MarginRow,
  ScoreMark,
  Section,
  Sheet,
  Spinner,
  Tag,
  buttonClass,
} from "./ui";

const EXAMPLES = [
  "What RRF constant does hybrid retrieval use, and what is that constant multiplied by 3?",
  "What does the guardrail agent check, and what does the evaluator agent check?",
  "How is a sanitized API error response structured, and why is the request ID included?",
  "Which three sample documents have the most chunks, and how many chunks does each have?",
];

const STAGE_LABEL: Record<TraceEvent["stage"], string> = {
  plan: "Plan",
  approval: "Approval",
  tool: "Tool",
  synthesize: "Write",
  verify: "Verify",
  limit: "Limit",
};

const FAILED = new Set(["error", "timeout", "denied", "invalid_input", "limit reached", "LLM unavailable"]);

export function AgentView() {
  const { connection, demo, refreshDemo, session, handleSessionError } = useApp();
  const [task, setTask] = useState("");
  const [scope, setScope] = useState<Scope>("samples");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [result, setResult] = useState<AgentRunResult | null>(null);
  const token = session?.token ?? null;
  const available = demo?.features?.agent ?? true;

  const run = async (text: string) => {
    const value = text.trim();
    if (!value || busy) return;
    setTask(value);
    setBusy(true);
    setError(null);
    setTrace([]);
    setResult(null);
    try {
      setResult(
        await api.agentStream(
          { task: value, scope },
          { token, onProgress: (event) => setTrace((prev) => [...prev, event]) },
        ),
      );
    } catch (err) {
      handleSessionError(err);
      setError(describeError(err));
    } finally {
      setBusy(false);
      void refreshDemo();
    }
  };

  const online = connection === "online";
  return (
    <div className="space-y-10">
      <section aria-labelledby="agent-heading">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h1 id="agent-heading" className="text-[1.375rem] font-bold tracking-[-0.015em]">
            Agent workspace
          </h1>
          <span className="text-sm text-muted">Uses 2 of today&apos;s live runs</span>
        </div>
        <p className="mt-2 max-w-[44rem] leading-relaxed text-muted">
          A bounded agent: a planner picks tools (document search, a safe calculator, read-only SQL over a catalog of
          the knowledge base), the tools run in parallel, a writer answers only from the tools&apos; evidence with
          citations, and the evaluator verifies the answer, allowing one correction. Hard limits apply to steps, LLM
          calls and time, and retrieved text is treated as data, never as instructions.
        </p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void run(task);
          }}
          className="mt-5 flex flex-col gap-3 sm:flex-row"
        >
          <label htmlFor="task" className="sr-only">
            Task
          </label>
          <input
            id="task"
            value={task}
            onChange={(e) => setTask(e.target.value)}
            maxLength={demo?.limits?.max_query_chars ?? 1000}
            placeholder="Give the agent a task that needs looking things up (and maybe some arithmetic)"
            className={buttonClass.input}
          />
          <button type="submit" disabled={busy || !task.trim() || !online || !available} className={buttonClass.primary}>
            {busy ? "Running…" : "Run agent"}
          </button>
        </form>
        <div className="mt-4">
          <ScopeSelector
            value={scope}
            onChange={setScope}
            hasSession={token !== null}
            sessionsAvailable={demo?.features?.sessions ?? false}
            disabled={busy}
          />
        </div>
        <div className="mt-8">
          <h2 className="mb-2 text-[0.9375rem] font-semibold">Try an example task</h2>
          <ul className="grid border-b border-rule sm:grid-cols-2 sm:gap-x-8">
            {EXAMPLES.map((example) => (
              <li key={example} className="flex">
                <button type="button" disabled={busy || !online} onClick={() => void run(example)} className={buttonClass.pick}>
                  {example}
                </button>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {error && <ErrorNote>{error}</ErrorNote>}

      {(busy || trace.length > 0) && <TraceLog trace={trace} busy={busy} />}
      {result && <AgentResult result={result} />}
    </div>
  );
}

/** The agent's trace as a run log. A verification that sends the answer back, and the rewrite it causes, are marked in pencil. */
function TraceLog({ trace, busy }: { trace: TraceEvent[]; busy: boolean }) {
  return (
    <Section
      title="Trace"
      aside={
        busy ? (
          <span className="inline-flex items-center gap-2 text-sm text-muted">
            <Spinner label="Running" /> Running
          </span>
        ) : (
          <span className="text-sm text-muted">
            {trace.length} event{trace.length === 1 ? "" : "s"}
          </span>
        )
      }
    >
      <ol className="border-b border-rule" aria-live="polite">
        {trace.map((event, i) => {
          const writes = trace.slice(0, i).filter((e) => e.stage === "synthesize").length;
          const sentBack = event.stage === "verify" && trace.slice(i + 1).some((e) => e.stage === "synthesize");
          const correction = event.stage === "synthesize" && writes > 0;
          const fallback = event.status === "fallback";
          const pencil = sentBack || correction || fallback;
          const details = [
            event.detail,
            event.status !== "ok" && event.status !== "fallback" ? event.status.replace("_", " ") : "",
            sentBack ? "sent back for one correction" : "",
            correction ? "the correction" : "",
          ].filter(Boolean);
          return (
            <LogRow
              key={event.seq}
              state={FAILED.has(event.status) ? "error" : "done"}
              tone={pencil ? "pencil" : "plain"}
              label={
                <>
                  <span className="font-medium">{STAGE_LABEL[event.stage]}</span>{" "}
                  <span className="font-mono text-sm">{event.name}</span>
                </>
              }
              detail={details.length > 0 ? details.join(", ") : undefined}
              time={`${Math.round(event.latency_ms)} ms`}
            />
          );
        })}
        {busy && <LogRow state="running" label={trace.length === 0 ? "Planning" : "Working"} />}
      </ol>
    </Section>
  );
}

const RESULT_LABEL: Record<AgentRunResult["status"], string> = {
  completed: "Completed",
  awaiting_approval: "Awaiting approval",
  failed: "Failed",
};

function AgentResult({ result }: { result: AgentRunResult }) {
  const evidence = evidenceFromSteps(result.steps);
  const v = result.verification;
  return (
    <>
      <Sheet label="Agent answer">
        <MarginRow
          margin={
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 sm:flex-col sm:items-end sm:gap-y-1.5">
              {v ? <ScoreMark value={v.score} /> : <span>Not verified</span>}
              {v &&
                (v.passed ? (
                  <span className="inline-flex items-center gap-1.5 font-medium text-ink">
                    <CheckGlyph /> Passed verification
                  </span>
                ) : (
                  <span className={`font-medium ${v.status === "ok" ? "text-pencil" : "text-muted"}`}>
                    {v.status === "ok" ? "Below threshold" : `Evaluator ${v.status}`}
                  </span>
                ))}
              {result.attempts > 1 && <span className="text-pencil">Corrected once</span>}
            </div>
          }
        >
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
            <h2 className="text-lg font-semibold tracking-[-0.01em]">Answer</h2>
            <Tag tone={result.status === "completed" ? "plain" : "notice"}>{RESULT_LABEL[result.status]}</Tag>
          </div>
          {result.answer ? (
            <Markdown text={result.answer} />
          ) : (
            <p className="max-w-[42rem] leading-relaxed">
              {result.status === "awaiting_approval"
                ? `The plan needs a sensitive tool (${result.pending_approval.map((s) => s.tool).join(", ")}), which only the operator can approve. Nothing ran.`
                : (result.error ?? "No answer was produced.")}
            </p>
          )}
          {v?.explanation && (
            <p className="mt-5 max-w-[42rem] text-[0.9375rem] leading-relaxed text-muted">
              <span className="font-semibold text-ink">Evaluator:</span> {v.explanation}
            </p>
          )}
        </MarginRow>
        <MarginRow margin={<span className="font-medium text-ink">Usage and limits</span>}>
          <dl className="grid max-w-[42rem] grid-cols-[auto_minmax(0,1fr)] gap-x-5 gap-y-1.5 text-[0.9375rem]">
            <dt className="text-muted">Tokens</dt>
            <dd>{result.usage.total_tokens?.toLocaleString() ?? "n/a"}</dd>
            <dt className="text-muted">LLM calls</dt>
            <dd>
              {result.usage.llm_calls_made ?? "?"} of {result.limits.max_llm_calls ?? "?"}
            </dd>
            <dt className="text-muted">Plan steps</dt>
            <dd>
              {result.plan.length} of {result.limits.max_steps ?? "?"}
            </dd>
            {typeof result.usage.estimated_cost_usd === "number" && (
              <>
                <dt className="text-muted">Estimated cost</dt>
                <dd>${result.usage.estimated_cost_usd.toFixed(5)}</dd>
              </>
            )}
            <dt className="text-muted">Time limit</dt>
            <dd>{result.limits.timeout_s ?? "?"} s</dd>
          </dl>
          <p className="mt-4 max-w-[42rem] text-sm leading-relaxed text-muted">
            Scored by an LLM judge against the evidence: a heuristic, not proof.
          </p>
        </MarginRow>
      </Sheet>

      <Section
        title="Plan and tool calls"
        aside={
          <span className="text-sm text-muted">
            {result.plan_source === "planner" ? "Planned by the LLM" : "Fallback plan"}
          </span>
        }
      >
        <ol className="border-b border-rule">
          {result.plan.map((step, i) => {
            const executed = result.steps[i];
            const failed = executed && executed.call.status !== "ok";
            return (
              <li key={i} className="grid grid-cols-[1.75rem_minmax(0,1fr)] gap-x-2 border-t border-rule py-4">
                <span className="pt-px text-[0.9375rem] font-semibold text-muted">{i + 1}</span>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
                    <span className="font-mono text-[0.9375rem] font-semibold">{step.tool}</span>
                    {executed && (
                      <>
                        <span className={`text-sm ${failed ? "font-medium text-error" : "text-muted"}`}>
                          {executed.call.status.replace("_", " ")}
                        </span>
                        <span className="ml-auto text-sm text-muted">
                          {Math.round(executed.call.latency_ms)} ms
                        </span>
                      </>
                    )}
                  </div>
                  {step.purpose && <p className="mt-1 text-[0.9375rem] text-muted">{step.purpose}</p>}
                  <pre className="mt-2 overflow-x-auto rounded-[4px] border border-rule bg-sheet px-3 py-2 font-mono text-sm">
                    {JSON.stringify(step.input)}
                  </pre>
                  {executed?.call.error && <p className="mt-1.5 text-sm text-error">{executed.call.error}</p>}
                </div>
              </li>
            );
          })}
        </ol>
      </Section>

      {evidence.length > 0 && (
        <Section title="Evidence" aside={<span className="text-sm text-muted">Cited as S1, S2 and so on</span>}>
          <ul className="border-b border-rule">
            {evidence.map((item) => (
              <li key={item.id} className="grid grid-cols-[2.5rem_minmax(0,1fr)] gap-x-2 border-t border-rule py-3.5">
                <span className="self-start justify-self-start rounded-[3px] border border-rule px-1.5 text-sm font-semibold text-muted">
                  {item.id}
                </span>
                <div className="min-w-0">
                  <span className="break-all font-semibold">{item.source}</span>
                  <p className="mt-1 line-clamp-3 max-w-[42rem] font-serif text-base leading-relaxed text-ink">
                    {item.text}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </Section>
      )}
    </>
  );
}
