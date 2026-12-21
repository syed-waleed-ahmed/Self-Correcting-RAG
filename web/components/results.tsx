"use client";

import { useState, type ReactNode } from "react";
import type { Attempt, ChunkView, QueryResponse } from "@/lib/api";
import { Markdown } from "./markdown";
import { LoopGlyph, MarginRow, ScoreMark, Section, Sheet, StatusBadge, Tag, buttonClass, formatDate } from "./ui";

const SCOPE_LABEL = { samples: "sample docs", session: "your documents", all: "your documents and sample docs" } as const;

/**
 * The returned answer on its proof sheet. The margin carries the evaluator's grade; every
 * attempt it did not return follows as a struck draft with the critique that sent it back.
 */
export function AnswerSheet({ result, action }: { result: QueryResponse; action?: ReactNode }) {
  const drafts = result.attempt_history.filter((a) => a.number !== result.best_attempt);
  return (
    <Sheet label="Answer">
      <MarginRow
        margin={
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 sm:flex-col sm:items-end sm:gap-y-1.5">
            <ScoreMark value={result.evaluation_score} />
            <StatusBadge status={result.evaluation_status} />
            {result.attempts > 1 && (
              <span className="text-pencil">
                Attempt {result.best_attempt} of {result.attempts}
              </span>
            )}
          </div>
        }
      >
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
          <h2 className="text-lg font-semibold tracking-[-0.01em]">Answer</h2>
          {result.cached ? (
            <Tag>
              {result.cache_source === "sample" ? "Recorded run" : "Cached run"}, {formatDate(result.cached_at)}
            </Tag>
          ) : (
            <Tag>Live run</Tag>
          )}
        </div>
        <Markdown text={result.answer} />
        {result.evaluation_explanation && (
          <p className="mt-5 max-w-[42rem] text-[0.9375rem] leading-relaxed text-muted">
            <span className="font-semibold text-ink">Evaluator:</span> {result.evaluation_explanation}
          </p>
        )}
      </MarginRow>

      {drafts.map((attempt) => (
        <DraftRow key={attempt.number} attempt={attempt} returned={result.best_attempt} />
      ))}

      <MarginRow margin={<span className="font-medium text-ink">About this run</span>}>
        <RunFacts result={result} />
        {result.cached && (
          <p className="mt-4 max-w-[42rem] text-[0.9375rem] leading-relaxed text-muted">
            This is the stored result of a real earlier execution, shown to save the free-tier AI quota. Use{" "}
            <span className="font-medium text-ink">Run live</span> to execute it again.
          </p>
        )}
        {action && <div className="mt-4">{action}</div>}
        <p className="mt-4 max-w-[42rem] text-sm leading-relaxed text-muted">
          Scored by an LLM judge against the retrieved context. It is a heuristic signal, not verification.
        </p>
      </MarginRow>
    </Sheet>
  );
}

/** An attempt the pipeline did not return: struck through, with the evaluator's reason. */
function DraftRow({ attempt, returned }: { attempt: Attempt; returned: number }) {
  const replaced = attempt.number < returned;
  return (
    <MarginRow
      margin={
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-pencil sm:flex-col sm:items-end sm:gap-y-1">
          <span className="font-medium">Attempt {attempt.number}</span>
          <ScoreMark value={attempt.score} small />
          <span>{replaced ? "Sent back" : "Scored lower, not used"}</span>
        </div>
      }
    >
      <p className="flex max-w-[42rem] gap-2 text-[0.9375rem] leading-relaxed text-pencil">
        <LoopGlyph className="mt-[3px]" />
        <span>
          {attempt.evaluation_status === "ok" ? (
            <>
              <span className="font-semibold">Evaluator:</span> {attempt.explanation || "no explanation given"}
            </>
          ) : (
            <>The evaluator returned {attempt.evaluation_status === "error" ? "an error" : "an invalid grade"}.</>
          )}
        </span>
      </p>
      <details className="group mt-3">
        <summary className={`${buttonClass.quiet} inline-block`}>
          <span className="group-open:hidden">Show the draft</span>
          <span className="hidden group-open:inline">Hide the draft</span>
        </summary>
        <del className="mt-3 block text-muted decoration-mark decoration-1">
          <Markdown text={attempt.answer} size="small" />
        </del>
      </details>
    </MarginRow>
  );
}

const STAGES = ["retrieve", "guardrail", "generate", "evaluate"] as const;

/** What producing this answer cost: LLM calls, tokens and time (for a recorded run: the original run). */
function RunFacts({ result }: { result: QueryResponse }) {
  const usage = result.usage;
  const timings = result.timings_ms;
  const cost: string[] = [];
  if (usage) {
    cost.push(`${usage.llm_calls} LLM call${usage.llm_calls === 1 ? "" : "s"}`);
    cost.push(`${usage.total_tokens.toLocaleString()} tokens`);
    if (usage.estimated_cost_usd !== null) cost.push(`about $${usage.estimated_cost_usd.toFixed(5)}`);
  }
  if (timings?.total !== undefined) cost.push(`${(timings.total / 1000).toFixed(1)} s`);
  const stages = timings
    ? STAGES.filter((s) => timings[s] !== undefined)
        .map((s) => `${s} ${Math.round(timings[s]!)} ms`)
        .join(", ")
    : "";
  return (
    <dl className="grid max-w-[42rem] grid-cols-[auto_minmax(0,1fr)] gap-x-5 gap-y-1.5 text-[0.9375rem]">
      <dt className="text-muted">Searched</dt>
      <dd>{SCOPE_LABEL[result.scope ?? "samples"]}</dd>
      {cost.length > 0 && (
        <>
          <dt className="text-muted">{result.cached ? "Original run" : "This run"}</dt>
          <dd>{cost.join(", ")}</dd>
        </>
      )}
      {stages && (
        <>
          <dt className="text-muted">Stages</dt>
          <dd>{stages}</dd>
        </>
      )}
      {result.history_saved !== undefined && result.history_saved !== null && (
        <>
          <dt className="text-muted">History</dt>
          <dd>{result.history_saved ? "Saved to your history" : "Not saved (storage unavailable or full)"}</dd>
        </>
      )}
    </dl>
  );
}

export function SourcesList({ chunks, title = "Sources" }: { chunks: ChunkView[]; title?: string }) {
  return (
    <Section
      title={title}
      aside={
        <span className="text-sm text-muted">
          {chunks.length} chunk{chunks.length === 1 ? "" : "s"}
        </span>
      }
    >
      {chunks.length === 0 ? (
        <p className="text-[0.9375rem] text-muted">No chunks were retrieved.</p>
      ) : (
        <ol className="border-b border-rule">
          {chunks.map((chunk, i) => (
            <SourceItem key={`${chunk.source}-${i}`} chunk={chunk} rank={i + 1} />
          ))}
        </ol>
      )}
    </Section>
  );
}

function SourceItem({ chunk, rank }: { chunk: ChunkView; rank: number }) {
  const [open, setOpen] = useState(false);
  // Source files hard-wrap lines; keep paragraph breaks but join wrapped lines.
  const text = chunk.text.replace(/([^\n])\n(?!\n)/g, "$1 ");
  const preview = text.length > 220 && !open ? `${text.slice(0, 220)}…` : text;
  const scores: [string, string][] = [["cosine", chunk.score.toFixed(2)]];
  if (chunk.keyword_score !== null) scores.push(["BM25", chunk.keyword_score.toFixed(2)]);
  if (chunk.fusion_score !== null) scores.push(["RRF", chunk.fusion_score.toFixed(4)]);
  scores.push(["guardrail", chunk.guardrail_score === null ? "n/a" : chunk.guardrail_score.toFixed(2)]);
  return (
    <li className="grid grid-cols-[1.75rem_minmax(0,1fr)] gap-x-2 border-t border-rule py-4">
      <span className="pt-px text-[0.9375rem] font-semibold text-muted">{rank}</span>
      <div className="min-w-0">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
          <span className="break-all font-semibold">{chunk.source}</span>
          <dl className="flex flex-wrap gap-x-4 gap-y-0.5 text-sm text-muted">
            {scores.map(([name, value]) => (
              <div key={name} className="flex gap-1.5">
                <dt>{name}</dt>
                <dd className="text-ink">{value}</dd>
              </div>
            ))}
          </dl>
        </div>
        <p className="mt-2 max-w-[42rem] whitespace-pre-line font-serif text-base leading-relaxed">{preview}</p>
        {text.length > 220 && (
          <button type="button" onClick={() => setOpen((v) => !v)} className={`mt-1.5 ${buttonClass.quiet}`} aria-expanded={open}>
            {open ? "Show less" : "Show full chunk"}
          </button>
        )}
      </div>
    </li>
  );
}
