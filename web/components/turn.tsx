"use client";

import { useRef, useState, type ReactNode } from "react";
import { useApp } from "@/app/providers";
import { answerOf, claimsText, isUncovered, passageFromChunk, type Answer, type Passage } from "@/lib/answers";
import { answerForClipboard, markdownFilename, turnToMarkdown } from "@/lib/exporting";
import { SCOPE_NAME, formatDate, listed, plural } from "@/lib/format";
import { excerpt } from "@/lib/passages";
import { toolName } from "@/lib/progress";
import { isRunning, type Turn } from "@/lib/threads";
import { Citation, sourceName } from "./citation";
import { downloadText } from "./download";
import { LoopIcon } from "./icons";
import { Markdown } from "./markdown";
import { RunLog } from "./run-log";
import { ErrorNote, ErrorText, buttonClass } from "./ui";
import { VerdictLine } from "./verdict";
import { useWorkspace } from "./workspace-state";

/** What the pipeline answers when it found no relevant passage; the heading says it already. */
const DECLINED = new Set(["The documents do not answer this question."]);

/** One question and everything that came of it. */
export function TurnView({ turn, last }: { turn: Turn; last: boolean }) {
  const answer = answerOf(turn);
  const standalone = turn.query?.standalone_question ?? turn.agent?.standalone_question ?? turn.sentAs;
  return (
    <article aria-labelledby={`q-${turn.id}`} data-turn={turn.id}>
      <h2
        id={`q-${turn.id}`}
        className="whitespace-pre-wrap text-[1.0625rem] font-semibold leading-snug tracking-[-0.005em] text-pretty wrap-anywhere"
      >
        {turn.question}
      </h2>
      <p className="mt-1 text-note text-muted wrap-anywhere">
        {facts(turn)}
        {standalone && standalone !== turn.question && !isRunning(turn) && (
          <>
            . Understood as <span className="text-ink">“{standalone}”</span>
          </>
        )}
      </p>

      <div className="mt-4">
        {isRunning(turn) ? (
          <RunLog turn={turn} />
        ) : turn.state === "failed" ? (
          <Failed turn={turn} />
        ) : turn.state === "stopped" ? (
          <Stopped turn={turn} />
        ) : turn.search ? (
          <SearchResults turn={turn} />
        ) : answer ? (
          <AnswerView turn={turn} answer={answer} last={last} />
        ) : turn.agent ? (
          <AgentWithoutAnswer turn={turn} />
        ) : (
          <p className="text-muted">The answer to this question was not saved.</p>
        )}
      </div>
    </article>
  );
}

function facts(turn: Turn): string {
  const query = turn.query;
  const parts = [SCOPE_NAME[turn.scope]];
  if (turn.mode === "agent") parts.push("agent run");
  if (turn.mode === "search") parts.push("search only");
  if (query?.cached) {
    parts.push(
      query.cache_source === "sample"
        ? `recorded answer of ${formatDate(query.cached_at)}`
        : "answer of an earlier visitor's run",
    );
  }
  return parts.join(", ");
}

// --- answers ---------------------------------------------------------------------------------
function AnswerView({ turn, answer, last }: { turn: Turn; answer: Answer; last: boolean }) {
  const { inspector } = useWorkspace();
  const declined = answer.verdict.kind === "abstained" || answer.verdict.kind === "nothing_found";
  const unsupported = answer.claims.filter((claim) => !claim.supported).map((claim) => claim.text);
  const openPassage = (n: number) => inspector.showPassage(turn.id, n);
  const cite = (n: number): ReactNode => {
    const passage = answer.passages[n - 1];
    return passage ? <Citation passage={passage} onOpen={() => openPassage(n)} /> : null;
  };

  return (
    <div className="space-y-4">
      {declined && <Declined turn={turn} answer={answer} />}
      {!(declined && DECLINED.has(answer.text)) && (
        <Markdown text={answer.text} unsupported={unsupported} cite={cite} size={declined ? "small" : "base"} />
      )}
      {answer.truncated && <p className="text-notice">The answer reached the length limit and is cut off here.</p>}

      {(!declined || claimsText(answer.claims)) && (
        <div className="space-y-2 border-t border-rule pt-3">
          <p>
            <button
              type="button"
              onClick={() => inspector.showTab(turn.id, "checks")}
              className="relative text-left decoration-line underline-offset-[3px] before:absolute before:-inset-x-2 before:-inset-y-3 before:content-[''] hover:underline"
            >
              <VerdictLine answer={answer} />
              <span className="sr-only">. Show the checks</span>
            </button>
          </p>
          {unsupported.length > 0 && (
            <div className="text-pencil">
              <p>{unsupported.length === 1 ? "The documents do not state this:" : "The documents do not state these:"}</p>
              <ul className="mt-1 list-disc space-y-0.5 pl-5">
                {unsupported.map((claim, i) => (
                  <li key={i} className="wrap-anywhere">
                    {claim.replace(/\s*\[\d+\]/g, "")}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {answer.verdict.kind === "unchecked" && (
            <p className="text-muted">{answer.verdict.reason || "The claims of this answer were not checked."}</p>
          )}
          <Corrections turn={turn} answer={answer} />
          {answer.missing && (
            <p className="text-muted">
              The answer leaves out: <span className="text-ink">{answer.missing}</span>
            </p>
          )}
          <SourceLine answer={answer} names={turn.sourceNames} onOpen={openPassage} />
        </div>
      )}

      {last && turn.mode === "auto" && isUncovered(answer) && <AgentOffer turn={turn} />}
      <Actions turn={turn} answer={answer} />
    </div>
  );
}

/** What the self-check changed on the way to this answer. */
function Corrections({ turn, answer }: { turn: Turn; answer: Answer }) {
  const lines: string[] = [];
  const again = turn.query?.searches.slice(1).map((search) => `“${search.query}”`) ?? [];
  if (again.length) lines.push(`Searched again for ${listed(again)}.`);
  if (answer.drafts > 1) {
    lines.push(
      answer.returned === answer.drafts
        ? `Draft ${answer.drafts - 1} was sent back; this is draft ${answer.returned}.`
        : `Draft ${answer.returned} was sent back, but the next one was no better, so it is kept.`,
    );
  }
  if (lines.length === 0) return null;
  return (
    <p className="flex gap-1.5 text-pencil">
      <LoopIcon className="mt-0.5 h-3.5 w-3.5" />
      <span className="min-w-0 wrap-anywhere">{lines.join(" ")}</span>
    </p>
  );
}

/** The documents that the answer cites, each with its numbers. */
function SourceLine({ answer, names, onOpen }: { answer: Answer; names: string[]; onOpen: (n: number) => void }) {
  const documents = new Map<string, Passage[]>();
  for (const passage of answer.passages) {
    if (!answer.cited.includes(passage.number)) continue;
    const name = sourceName(passage);
    documents.set(name, [...(documents.get(name) ?? []), passage]);
  }
  if (documents.size === 0) {
    return names.length ? <p className="text-muted">Based on {names.join(", ")}</p> : null;
  }
  return (
    <ul aria-label="Cited documents" className="flex flex-wrap gap-x-4 gap-y-1 text-muted">
      {[...documents].map(([name, passages]) => (
        <li key={name} className="max-w-full">
          <button
            type="button"
            onClick={() => onOpen(passages[0]!.number)}
            className="inline-flex max-w-full items-baseline gap-1.5 hover:text-ink max-md:min-h-11 max-md:items-center pointer-coarse:min-h-11 pointer-coarse:items-center"
          >
            <span className="text-note font-semibold tabular-nums">{passages.map((p) => `[${p.number}]`).join("")}</span>
            <span className="truncate underline decoration-line underline-offset-[3px]">{name}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Declined({ turn, answer }: { turn: Turn; answer: Answer }) {
  const { inspector } = useWorkspace();
  const whose = { samples: "The sample documents don't", session: "Your documents don't", all: "The documents don't" }[
    turn.scope
  ];
  const searches = turn.query?.searches ?? [];
  const found = searches.reduce((sum, search) => sum + search.found, 0);
  const kept = searches.reduce((sum, search) => sum + search.kept, 0);
  return (
    <div>
      <p className="text-base font-semibold">{whose} answer this</p>
      {searches.length > 0 ? (
        <p className="mt-1 max-w-[60ch] text-muted">
          {searches.length === 1 ? "One search" : `${searches.length} searches`} found {plural(found, "passage")};{" "}
          {kept === 0 ? "none is about the question" : `${kept} of them ${kept === 1 ? "is" : "are"} related, but ${kept === 1 ? "does" : "do"} not answer it`}
          .{" "}
          <button type="button" onClick={() => inspector.showTab(turn.id, "checks")} className={buttonClass.link}>
            See what was searched
          </button>
        </p>
      ) : (
        answer.verdict.kind === "nothing_found" && <p className="mt-1 text-muted">No passage matched the question.</p>
      )}
    </div>
  );
}

/** The agent searches several times and can calculate, but costs more: so it is only offered. */
function AgentOffer({ turn }: { turn: Turn }) {
  const { demo } = useApp();
  const { ask } = useWorkspace();
  if (demo && demo.features?.agent === false) return null;
  const cost = demo?.demo_mode ? (demo.limits.agent_budget_cost ?? 2) : null;
  const left = demo?.budget ? Math.min(demo.budget.remaining, demo.budget.client_remaining ?? Infinity) : Infinity;
  const affordable = cost === null || left >= cost;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
      <button
        type="button"
        disabled={!affordable}
        onClick={() =>
          ask({
            question: turn.question,
            mode: "agent",
            scope: turn.scope,
            sentAs: turn.query?.standalone_question ?? null,
          })
        }
        className={buttonClass.secondary}
      >
        Run as agent{cost !== null && ` (${plural(cost, "run")})`}
      </button>
      <p className="min-w-0 flex-1 basis-56 text-note text-muted">
        {affordable
          ? "The agent plans several searches and can calculate."
          : `It needs ${plural(cost!, "live run")}; ${left === 0 ? "none is" : `${left} ${left === 1 ? "is" : "are"}`} left today.`}
      </p>
    </div>
  );
}

function Actions({ turn, answer }: { turn: Turn; answer: Answer | null }) {
  const { retry, inspector, active } = useWorkspace();
  const [copied, setCopied] = useState<"yes" | "no" | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const copy = async () => {
    clearTimeout(timer.current);
    try {
      await navigator.clipboard.writeText(answerForClipboard(answer!));
      setCopied("yes");
    } catch {
      setCopied("no"); // the browser refused; the text can still be selected
    }
    timer.current = setTimeout(() => setCopied(null), 2_500);
  };
  const busy = isRunning(active?.turns.at(-1));
  return (
    <div className="-ml-2 flex flex-wrap items-center gap-x-1">
      {answer && (
        <button type="button" onClick={() => void copy()} className={buttonClass.quiet}>
          <span aria-live="polite">{copied === "yes" ? "Copied" : copied === "no" ? "Copying is blocked" : "Copy"}</span>
        </button>
      )}
      <RetryButton turn={turn} disabled={busy} onClick={() => retry(turn)} />
      <button
        type="button"
        onClick={() => downloadText(markdownFilename(turn.question), `${turnToMarkdown(turn)}\n`)}
        title="Save the answer with its sources as a Markdown file"
        className={buttonClass.quiet}
      >
        Export
      </button>
      {answer && answer.passages.length > 0 && (
        <button type="button" onClick={() => inspector.showTab(turn.id, "sources")} className={buttonClass.quiet}>
          Sources
        </button>
      )}
      {(turn.query || turn.agent) && (
        <button type="button" onClick={() => inspector.showTab(turn.id, "checks")} className={buttonClass.quiet}>
          Checks
        </button>
      )}
    </div>
  );
}

function RetryButton({ turn, disabled, onClick }: { turn: Turn; disabled: boolean; onClick: () => void }) {
  const { demo } = useApp();
  const cost = turn.mode === "search" ? 0 : turn.mode === "agent" ? (demo?.limits.agent_budget_cost ?? 2) : 1;
  const price = demo?.demo_mode && cost > 0 ? `, which uses ${plural(cost, "live run")}` : "";
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={`Ask this again with the same mode and documents${price}`}
      className={buttonClass.quiet}
    >
      {turn.query?.cached ? "Run live" : "Retry"}
    </button>
  );
}

// --- searches --------------------------------------------------------------------------------
function SearchResults({ turn }: { turn: Turn }) {
  const { inspector } = useWorkspace();
  const passages = turn.search!.chunks.map(passageFromChunk);
  if (passages.length === 0) {
    return <p className="text-muted">No passage matched. Try other words, or search other documents.</p>;
  }
  return (
    <div className="space-y-3">
      <p className="text-muted">{plural(passages.length, "passage")}, best match first. No language model was used.</p>
      <ol className="border-b border-rule">
        {passages.map((passage) => (
          <li key={passage.number} className="border-t border-rule">
            <button
              type="button"
              onClick={() => inspector.showPassage(turn.id, passage.number)}
              className="group grid w-full grid-cols-[1.5rem_minmax(0,1fr)] py-3 text-left"
            >
              <span className="font-semibold tabular-nums text-muted">{passage.number}</span>
              <span className="min-w-0">
                <span className="block truncate font-semibold underline-offset-[3px] group-hover:underline">
                  {passage.source}
                </span>
                <span className="mt-0.5 line-clamp-3 font-serif text-base leading-normal wrap-anywhere">
                  {excerpt(passage.text, 320)}
                </span>
              </span>
            </button>
          </li>
        ))}
      </ol>
      <Actions turn={turn} answer={null} />
    </div>
  );
}

// --- runs without an answer ----------------------------------------------------------------------
function AgentWithoutAnswer({ turn }: { turn: Turn }) {
  const { demo } = useApp();
  const { ask, active, inspector } = useWorkspace();
  const run = turn.agent!;
  if (run.status !== "awaiting_approval") {
    return (
      <div className="space-y-3">
        <ErrorNote>
          {run.error === "limit reached"
            ? "The agent reached its limit of steps, calls or time before it had an answer. Try a narrower task."
            : "The agent could not finish, because the language model did not answer. Try again in a minute."}
        </ErrorNote>
        <Actions turn={turn} answer={null} />
      </div>
    );
  }
  const tools = [...new Set(run.pending_approval.map((step) => step.tool))];
  const busy = isRunning(active?.turns.at(-1));
  return (
    <div className="space-y-3">
      <p className="text-base font-semibold">The agent needs approval</p>
      <p className="max-w-[60ch] text-muted">
        Its plan uses {tools.map((tool) => toolName(tool)).join(" and ")}, which changes something on the server. Nothing
        has run yet.
        {demo?.demo_mode && " On this demo only its operator can approve that; ask for something that only reads."}
      </p>
      <div className="flex flex-wrap gap-2">
        {!demo?.demo_mode && (
          <button
            type="button"
            disabled={busy}
            onClick={() =>
              ask({
                question: turn.question,
                mode: "agent",
                scope: turn.scope,
                sentAs: turn.sentAs,
                approvedTools: tools,
                approvedSteps: run.pending_approval.map(({ tool, input }) => ({ tool, input })),
              })
            }
            className={buttonClass.secondary}
          >
            Approve and run
          </button>
        )}
        <button type="button" onClick={() => inspector.showTab(turn.id, "checks")} className={buttonClass.secondary}>
          Show the plan
        </button>
      </div>
    </div>
  );
}

function Failed({ turn }: { turn: Turn }) {
  const { demo } = useApp();
  const { retry, ask, setDraft } = useWorkspace();
  const error = turn.error!;
  const spent = error.code === "demo_budget_exhausted" || error.code === "client_quota_exceeded";
  const samples = demo?.sample_questions.slice(0, 3) ?? [];
  const again = (
    <button type="button" onClick={() => retry(turn)} className={buttonClass.small}>
      Retry
    </button>
  );
  // Not a failure: the line above the composer says when there are new runs.
  if (spent && samples.length > 0) {
    return (
      <div className="space-y-3">
        <p>This needs a live run, and today&apos;s are used up. These questions have a recorded answer:</p>
        <ul className="border-b border-rule">
          {samples.map((question) => (
            <li key={question} className="border-t border-rule">
              <button
                type="button"
                onClick={() => ask({ question, mode: "auto", scope: "samples" })}
                className="w-full py-2 text-left underline-offset-[3px] hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
              >
                {question}
              </button>
            </li>
          ))}
        </ul>
        {again}
      </div>
    );
  }
  return (
    <ErrorNote
      action={
        <span className="flex gap-2">
          <button
            type="button"
            className={buttonClass.small}
            onClick={() => {
              setDraft(turn.question);
              document.getElementById("question")?.focus();
            }}
          >
            Edit
          </button>
          {again}
        </span>
      }
    >
      <ErrorText>{error.message}</ErrorText>
    </ErrorNote>
  );
}

function Stopped({ turn }: { turn: Turn }) {
  const { demo } = useApp();
  const { retry } = useWorkspace();
  const charged = demo?.demo_mode && turn.mode !== "search" && turn.events.length > 0;
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <p className="text-muted">
        Stopped before there was an answer.{charged && " The run still counts towards today's live runs."}
      </p>
      <button type="button" onClick={() => retry(turn)} className={buttonClass.small}>
        Retry
      </button>
    </div>
  );
}
