"use client";

import { useEffect, useRef } from "react";
import { useApp } from "@/app/providers";
import type { Thread } from "@/lib/threads";
import { TurnView } from "./turn";
import { ErrorNote, ErrorText, Spinner, buttonClass } from "./ui";
import { useWorkspace } from "./workspace-state";

const TASKS = [
  "What RRF constant does hybrid retrieval use, and what is that constant multiplied by 3?",
  "What does the guardrail agent check, and what does the evaluator agent check?",
  "How is a sanitized API error response structured, and why is the request ID included?",
  "Which sample document has the most passages, and how many passages are there in total?",
];

/** The questions and answers of a conversation, or the start of a new one. */
export function ThreadView() {
  const { active, opening, openThread } = useWorkspace();
  if (!active) return <Start />;
  if (opening?.id === active.id) {
    return (
      <Column>
        {opening.error ? (
          <ErrorNote
            action={
              <button type="button" onClick={() => openThread(active.id)} className={buttonClass.small}>
                Try again
              </button>
            }
          >
            <ErrorText>{opening.error}</ErrorText>
          </ErrorNote>
        ) : (
          <p className="flex items-center gap-2 text-muted">
            <Spinner /> Loading the conversation
          </p>
        )}
      </Column>
    );
  }
  return <Turns key={active.id} thread={active} />;
}

function Column({ children }: { children: React.ReactNode }) {
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-[46rem] px-4 py-6 sm:px-6">{children}</div>
    </div>
  );
}

/**
 * A new question moves to the top and its answer grows below it, so that the text someone is
 * reading never moves. The last turn is as tall as the view to leave room for that.
 */
function Turns({ thread }: { thread: Thread }) {
  const end = useRef<HTMLDivElement>(null);
  const last = thread.turns.at(-1);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "start" });
  }, [last?.id]);
  return (
    <div className="@container-size h-full overflow-y-auto overscroll-contain" tabIndex={0} role="region" aria-label="Questions and answers">
      <div className="mx-auto max-w-[46rem] px-4 sm:px-6">
        {thread.turns.map((turn) =>
          turn === last ? (
            <div key={turn.id} ref={end} className="min-h-[100cqh] py-6">
              <TurnView turn={turn} last />
            </div>
          ) : (
            <div key={turn.id} className="border-b border-rule py-6">
              <TurnView turn={turn} last={false} />
            </div>
          ),
        )}
      </div>
    </div>
  );
}

function Start() {
  const { demo } = useApp();
  const { ask, mode, scope, documents } = useWorkspace();
  const own = scope !== "samples";
  const suggestions = own ? [] : mode === "agent" ? TASKS : (demo?.sample_questions ?? []);
  const ready = documents?.filter((doc) => doc.status === "ready").length ?? 0;
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex min-h-full max-w-[46rem] flex-col justify-center px-4 py-6 sm:px-6">
        <h2 className="text-[1.375rem] font-bold leading-tight tracking-[-0.015em]">
          {mode === "agent" ? "Give the agent a task" : mode === "search" ? "Search the documents" : "Ask the documents"}
        </h2>
        <p className="mt-2 max-w-[60ch] text-[0.9375rem] leading-relaxed text-muted">
          {mode === "agent"
            ? "The agent plans up to four look-ups and calculations, writes an answer from what they return, and checks it."
            : mode === "search"
              ? "Lists the passages that match best, without a language model. It uses no live run."
              : "Answers come only from the documents, with a number at each statement that opens its passage. Every claim is then checked against those passages."}
        </p>
        {own && documents && (
          <p className="mt-4 text-[0.9375rem] leading-relaxed">
            {ready > 0
              ? `Questions search ${ready === 1 ? "your document" : `your ${ready} documents`}${scope === "all" ? " and the samples" : ""}.`
              : "Your documents are not ready yet. They can be searched as soon as they are processed."}
          </p>
        )}
        {suggestions.length > 0 && (
          <>
            <h3 className="mb-1.5 mt-7 font-semibold">
              {mode === "agent" ? "Example tasks" : "Sample questions"}
              {mode === "auto" && <span className="font-normal text-muted">, with recorded answers that use no live run</span>}
            </h3>
            <ul className="border-b border-rule">
              {suggestions.map((question) => (
                <li key={question} className="border-t border-rule">
                  <button
                    type="button"
                    onClick={() => ask({ question, mode, scope })}
                    className="w-full py-2 text-left text-[0.9375rem] leading-snug underline-offset-[3px] hover:underline max-md:min-h-11 pointer-coarse:min-h-11"
                  >
                    {question}
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
}
