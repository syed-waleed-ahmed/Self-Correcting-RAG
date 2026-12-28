import type { ReactNode } from "react";
import { verdictText, type Answer, type Verdict } from "@/lib/answers";
import type { Claim } from "@/lib/types";
import { CheckIcon, CrossIcon } from "./icons";

const MAX_MARKS = 12;

/** One mark for each claim, as an evaluator ticks them off in a margin. */
export function ClaimMarks({ claims }: { claims: Claim[] }) {
  if (claims.length === 0) return null;
  return (
    <span className="inline-flex items-center gap-px" aria-hidden="true">
      {claims.slice(0, MAX_MARKS).map((claim, i) =>
        claim.supported ? (
          <CheckIcon key={i} className="h-3.5 w-3.5 text-muted" />
        ) : (
          <CrossIcon key={i} className="h-3.5 w-3.5 text-mark" />
        ),
      )}
      {claims.length > MAX_MARKS && <span className="text-note text-muted">+{claims.length - MAX_MARKS}</span>}
    </span>
  );
}

/** Whether the self-check found something wrong: only then is the verdict in its pencil. */
export function hasFindings(verdict: Verdict): boolean {
  return (
    (verdict.kind === "checked" && verdict.supported < verdict.total) || (verdict.kind === "graded" && !verdict.passed)
  );
}

export function VerdictLine({ answer, children }: { answer: Answer; children?: ReactNode }) {
  const { verdict } = answer;
  return (
    <span className={`inline-flex flex-wrap items-center gap-x-2 ${hasFindings(verdict) ? "text-pencil" : "text-ink"}`}>
      <ClaimMarks claims={answer.claims} />
      <span className="font-medium">{verdictText(verdict)}</span>
      {children}
    </span>
  );
}
