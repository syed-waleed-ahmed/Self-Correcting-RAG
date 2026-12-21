"use client";

import type { PipelineEvent } from "@/lib/api";
import { LogRow, Section, Spinner } from "./ui";

interface Row {
  key: string;
  label: string;
  detail?: string;
  time?: string;
  state: "running" | "done" | "error";
  /** "pencil": the self-check intervened (a draft sent back, a guardrail fallback). */
  tone: "plain" | "pencil";
}

/** Turn the pipeline's progress events into one row per stage/attempt. */
export function progressRows(events: PipelineEvent[]): Row[] {
  const rows: Row[] = [];
  const ms = (e: PipelineEvent) => (e.ms !== undefined ? `${Math.round(e.ms)} ms` : undefined);
  for (const e of events) {
    switch (e.stage) {
      case "cache":
        rows.push({ key: "cache", label: "Served a stored result of an earlier real run", state: "done", tone: "plain" });
        break;
      case "retrieve":
        rows.push({
          key: "retrieve",
          label: `Retrieved ${e.count ?? 0} chunk${e.count === 1 ? "" : "s"}`,
          time: ms(e),
          state: "done",
          tone: "plain",
        });
        break;
      case "guardrail":
        rows.push({
          key: "guardrail",
          label: e.fallback ? `Guardrail kept none of ${e.of}` : `Guardrail kept ${e.kept} of ${e.of} chunks`,
          detail: e.fallback ? "so the answer uses raw retrieval" : undefined,
          time: ms(e),
          state: "done",
          tone: e.fallback ? "pencil" : "plain",
        });
        break;
      case "generate": {
        const key = `generate-${e.attempt}`;
        const row: Row = {
          key,
          label: `Attempt ${e.attempt}: ${e.status === "started" ? "writing an answer" : e.status === "error" ? "generation failed" : "answer written"}`,
          time: ms(e),
          state: e.status === "started" ? "running" : e.status === "error" ? "error" : "done",
          tone: "plain",
        };
        const at = rows.findIndex((r) => r.key === key);
        if (at === -1) rows.push(row);
        else rows[at] = row;
        break;
      }
      case "evaluate": {
        const score = e.score === null || e.score === undefined ? "no score" : e.score.toFixed(2);
        const retried = events.some((x) => x.stage === "generate" && x.attempt === (e.attempt ?? 0) + 1);
        rows.push({
          key: `evaluate-${e.attempt}`,
          label: e.status === "ok" ? `Attempt ${e.attempt} graded ${score}` : `Attempt ${e.attempt}: evaluator ${e.status}`,
          detail:
            e.status !== "ok"
              ? undefined
              : e.passed
                ? "passed"
                : retried
                  ? "below threshold, sent back with the evaluator's critique"
                  : "below threshold",
          time: ms(e),
          state: e.status === "ok" ? "done" : "error",
          tone: e.status === "ok" && !e.passed ? "pencil" : "plain",
        });
        break;
      }
    }
  }
  return rows;
}

/** The pipeline's stages as they stream in: a run log, one line per stage. */
export function PipelineLog({ events, busy }: { events: PipelineEvent[]; busy: boolean }) {
  const rows = progressRows(events);
  const waiting = busy && (rows.length === 0 || rows.every((r) => r.state !== "running"));
  return (
    <Section
      title="Pipeline"
      aside={
        busy ? (
          <span className="inline-flex items-center gap-2 text-sm text-muted">
            <Spinner label="Running" /> Running
          </span>
        ) : (
          <span className="text-sm text-muted">Done</span>
        )
      }
    >
      <ol className="border-b border-rule" aria-live="polite">
        {rows.map((row) => (
          <LogRow key={row.key} state={row.state} tone={row.tone} label={row.label} detail={row.detail} time={row.time} />
        ))}
        {waiting && <LogRow state="running" label={rows.length === 0 ? "Starting" : "Working"} />}
      </ol>
    </Section>
  );
}
