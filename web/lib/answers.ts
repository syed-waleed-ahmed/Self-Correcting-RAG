// One view of an answer, whether the pipeline or the agent gave it: its text, what its [n]
// refer to, and what the self-check found.
import type { Turn } from "./threads.ts";
import type { Attempt, ChunkView, Claim } from "./types.ts";

export interface Passage {
  /** The [n] of the answer. */
  number: number;
  source: string;
  text: string;
  /** Set when a tool other than the document search returned it. */
  tool: string | null;
  scores: { name: string; value: string; meaning: string }[];
}

export type Verdict =
  | { kind: "checked"; supported: number; total: number }
  | { kind: "graded"; score: number; passed: boolean } // before 0.8.0: a grade, no claims
  | { kind: "abstained" }
  | { kind: "nothing_found" }
  | { kind: "unchecked"; reason: string };

export interface Answer {
  text: string;
  passages: Passage[];
  cited: number[];
  verdict: Verdict;
  claims: Claim[];
  missing: string;
  explanation: string;
  judge: string | null;
  truncated: boolean;
  drafts: number;
  returned: number;
}

const fixed = (value: number, digits: number) => value.toFixed(digits);

export function passageFromChunk(chunk: ChunkView, index: number): Passage {
  const scores = [{ name: "similarity", value: fixed(chunk.score, 2), meaning: "Cosine similarity of the embeddings" }];
  if (chunk.keyword_score !== null) {
    scores.push({ name: "keywords", value: fixed(chunk.keyword_score, 1), meaning: "BM25 score of the question's words" });
  }
  if (typeof chunk.rerank_score === "number") {
    scores.push({ name: "reranker", value: fixed(chunk.rerank_score, 2), meaning: "Score of the reranking model" });
  }
  if (chunk.guardrail_score !== null) {
    scores.push({
      name: "relevance",
      value: fixed(chunk.guardrail_score, 2),
      meaning: "How relevant the relevance check found it, 0 to 1",
    });
  }
  return { number: index + 1, source: chunk.source, text: chunk.text, tool: null, scores };
}

export function claimsVerdict(claims: Claim[]): Verdict {
  return { kind: "checked", supported: claims.filter((claim) => claim.supported).length, total: claims.length };
}

/** Null for a turn without an answer: a search, or a run that did not get that far. */
export function answerOf(turn: Turn): Answer | null {
  if (turn.query) {
    const r = turn.query;
    const best = r.attempt_history.find((attempt) => attempt.number === r.best_attempt);
    return {
      text: r.answer,
      passages: r.used_chunks.map(passageFromChunk),
      cited: best?.citations.length ? best.citations : citationsIn(r.answer, r.used_chunks.length),
      verdict: queryVerdict(turn, best),
      claims: best?.claims ?? [],
      missing: best?.missing ?? "",
      explanation: r.evaluation_explanation,
      judge: best?.judge_model ?? null,
      truncated: best?.truncated ?? false,
      drafts: r.attempts,
      returned: r.best_attempt,
    };
  }
  const run = turn.agent;
  if (!run?.answer) return null;
  const v = run.verification;
  return {
    text: run.answer,
    passages: run.evidence.map((item, i) => ({
      number: i + 1,
      source: item.source,
      text: item.text,
      tool: item.source.startsWith("tool:") ? item.source.slice("tool:".length) : null,
      scores: [],
    })),
    cited: run.citations.length ? run.citations : citationsIn(run.answer, run.evidence.length),
    verdict: !v
      ? run.evidence.length === 0
        ? { kind: "nothing_found" }
        : { kind: "unchecked", reason: "" }
      : v.abstained
        ? { kind: "abstained" }
        : v.claims.length > 0
          ? claimsVerdict(v.claims)
          : v.score !== null
            ? { kind: "graded", score: v.score, passed: v.passed }
            : { kind: "unchecked", reason: v.explanation },
    claims: v?.claims ?? [],
    missing: v?.missing ?? "",
    explanation: v?.explanation ?? "",
    judge: v?.judge_model ?? null,
    truncated: false,
    drafts: run.attempts,
    returned: run.best_attempt,
  };
}

function queryVerdict(turn: Turn, best: Attempt | undefined): Verdict {
  const r = turn.query!;
  if (r.evaluation_status === "abstained") return { kind: "abstained" };
  if (r.evaluation_status === "skipped") return { kind: "nothing_found" };
  if (r.evaluation_status === "unavailable") return { kind: "unchecked", reason: r.evaluation_explanation };
  if (best?.claims.length) return claimsVerdict(best.claims);
  if (r.evaluation_score !== null) {
    return { kind: "graded", score: r.evaluation_score, passed: r.evaluation_status === "passed" };
  }
  return { kind: "unchecked", reason: r.evaluation_explanation };
}

function citationsIn(text: string, passages: number): number[] {
  const numbers = [...text.matchAll(/\[(\d{1,3})\](?!\()/g)].map((match) => Number(match[1]));
  return [...new Set(numbers)].filter((n) => n >= 1 && n <= passages).sort((a, b) => a - b);
}

/** "3 of 4 claims supported", or the same for an answer that was not checked claim by claim. */
export function verdictText(verdict: Verdict): string {
  switch (verdict.kind) {
    case "checked":
      return `${verdict.supported} of ${verdict.total} ${verdict.total === 1 ? "claim" : "claims"} supported`;
    case "graded":
      return `Graded ${verdict.score.toFixed(2)} of 1.00`;
    case "abstained":
      return "Not answered by the documents";
    case "nothing_found":
      return "Nothing found";
    case "unchecked":
      return "Not checked";
  }
}

/** "3 of 4 claims supported", or null if there are none: also a declining answer can make some. */
export function claimsText(claims: Claim[]): string | null {
  return claims.length > 0 ? verdictText(claimsVerdict(claims)) : null;
}

/** What the self-check found, in full: that it declines, and how its claims did. */
export function checkText(answer: Answer): string {
  const claims = answer.verdict.kind === "abstained" ? claimsText(answer.claims) : null;
  return `${verdictText(answer.verdict)}${claims ? `; ${claims}` : ""}`;
}

/**
 * Whether the documents left the question open, so that the agent's several searches may help.
 * An answer with a claim or two without support is not that: it is there, and says which.
 */
export function isUncovered(answer: Answer): boolean {
  const { verdict } = answer;
  return (
    verdict.kind === "abstained" ||
    verdict.kind === "nothing_found" ||
    answer.missing !== "" ||
    (verdict.kind === "checked" && verdict.supported === 0) ||
    (verdict.kind === "graded" && !verdict.passed)
  );
}
