"use client";

import { useLayoutEffect, useRef } from "react";
import { useApp } from "@/app/providers";
import { wait } from "@/lib/errors";
import { SCOPE_NAME } from "@/lib/format";
import { isRunning, type Mode } from "@/lib/threads";
import type { Scope } from "@/lib/types";
import { StopIcon } from "./icons";
import { Choice, Spinner, buttonClass, useNow } from "./ui";
import { connection as monitor } from "@/lib/api";
import { useWorkspace } from "./workspace-state";

const AGENT_MAX_CHARS = 1000; // of a task, whatever the server's own limit for questions is
const MAX_HEIGHT = 200;

// Only as wide as what is chosen, where the browser can do that.
const SELECT =
  "h-7.5 rounded-[5px] border border-line bg-sheet px-1.5 font-medium text-ink [field-sizing:content] max-md:h-11.5 pointer-coarse:h-11.5";

export function Composer() {
  const { demo } = useApp();
  const { draft, setDraft, mode, setMode, scope, setScope, documentsGone, hasDocuments, ask, stop, active } =
    useWorkspace();
  const box = useRef<HTMLTextAreaElement>(null);
  const running = active?.turns.at(-1);
  const busy = isRunning(running);
  const limit = Math.min(demo?.limits.max_query_chars ?? 4000, mode === "agent" ? AGENT_MAX_CHARS : 4000);
  const length = draft.trim().length;
  const none = hasDocuments === false;
  const sendable = length > 0 && length <= limit && !busy && !(active && !active.loaded);

  const cost = demo?.demo_mode ? `; uses ${demo.limits.agent_budget_cost ?? 2} live runs` : "";
  const modes = [
    { value: "auto" as const, label: "Auto", hint: "An answer whose claims are checked against the documents" },
    { value: "search" as const, label: "Search only", hint: "The passages themselves, without a language model" },
    {
      value: "agent" as const,
      label: "Agent",
      hint: `Plans several searches and can calculate${cost}`,
      disabled: demo?.features?.agent === false,
    },
  ];

  useLayoutEffect(() => {
    const area = box.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, MAX_HEIGHT)}px`;
  }, [draft]);

  const send = () => {
    if (!sendable) return;
    ask({ question: draft, mode, scope });
    setDraft("");
  };

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        send();
      }}
      className="@container mx-auto w-full max-w-[46rem] px-4 pb-3 pt-3 sm:px-6"
    >
      <div className="@container rounded-[8px] border border-line bg-sheet has-[textarea:focus-visible]:border-ink has-[textarea:focus-visible]:outline-1 has-[textarea:focus-visible]:outline-ink">
        <label htmlFor="question" className="sr-only">
          {mode === "agent" ? "Task for the agent" : mode === "search" ? "What to search for" : "Question"}
        </label>
        <textarea
          id="question"
          ref={box}
          rows={1}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            // 229: in Safari the Enter that accepts what an input method suggests comes after the
            // composition has ended, and only its key code tells it apart.
            if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing || event.keyCode === 229) return;
            event.preventDefault();
            send();
          }}
          enterKeyHint="send"
          aria-describedby="composer-note"
          aria-invalid={length > limit || undefined}
          placeholder={
            mode === "agent"
              ? "Describe a task that needs several look-ups"
              : mode === "search"
                ? "Words or a question to search for"
                : active?.turns.length
                  ? "Ask a follow-up or something else"
                  : `Ask about ${scope === "samples" ? "the sample documents" : "your documents"}`
          }
          className="block w-full resize-none bg-transparent px-3.5 py-3 text-base leading-6 outline-none placeholder:text-muted"
        />
        <div className="flex items-center gap-2 px-2 pb-2">
          <div className="hidden shrink-0 @lg:block">
            <Choice<Mode> label="Mode" name="mode" value={mode} onChange={setMode} options={modes} />
          </div>
          {/* In a narrow column the same choice has to fit beside the others. */}
          <select
            aria-label="Mode"
            value={mode}
            onChange={(event) => setMode(event.target.value as Mode)}
            className={`${SELECT} shrink-0 @lg:hidden`}
          >
            {modes.map(({ value, label, disabled }) => (
              <option key={value} value={value} disabled={disabled}>
                {label}
              </option>
            ))}
          </select>
          <label className="sr-only" htmlFor="scope">
            Documents to search
          </label>
          <select
            id="scope"
            value={scope}
            onChange={(event) => setScope(event.target.value as Scope)}
            title={none ? "Add your own documents to search them" : undefined}
            className={`${SELECT} min-w-0 truncate`}
          >
            <option value="samples">{SCOPE_NAME.samples}</option>
            <option value="session" disabled={none}>
              {SCOPE_NAME.session}
              {none && " (none added)"}
            </option>
            <option value="all" disabled={none}>
              {SCOPE_NAME.all}
            </option>
          </select>
          {length > limit * 0.8 && (
            <span className={`shrink-0 text-note tabular-nums ${length > limit ? "font-medium text-error" : "text-muted"}`}>
              {length} of {limit}
            </span>
          )}
          <span className="flex-1" />
          {busy ? (
            <button type="button" onClick={() => stop(running!.id)} className={`${buttonClass.secondary} h-7.5!`}>
              <StopIcon className="h-3.5 w-3.5" />
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!sendable} className={`${buttonClass.primary} h-7.5!`}>
              {mode === "agent" ? "Run" : mode === "search" ? "Search" : "Ask"}
            </button>
          )}
        </div>
      </div>
      <div role="status">
        {documentsGone && (
          <p className="mt-2 font-medium">Your documents are gone, so questions now search the sample documents.</p>
        )}
      </div>
      <p id="composer-note" className="mt-2 text-note text-muted">
        <span className="@max-lg:hidden">Questions and passages are processed by the model provider</span>
        <span className="@lg:hidden">Processed by</span> Groq. Leave out personal data.
      </p>
    </form>
  );
}

/** What stands between a question and its answer right now: the server, the network, the quota. */
export function ServerStatus() {
  const { connection, demo } = useApp();
  const { active } = useWorkspace();
  const waiting = active?.turns.at(-1)?.state === "waiting";
  const now = useNow(60_000);
  const budget = demo?.budget;
  const spent = budget && (budget.remaining === 0 ? "demo" : budget.client_remaining === 0 ? "own" : null);

  let content = null;
  if (connection === "waking") {
    content = (
      <>
        <span className="mt-1">
          <Spinner />
        </span>
        <span className="min-w-0 flex-1">
          The server is waking up, which takes about a minute after a quiet time.{" "}
          {waiting ? "Your question runs" : "Send your question now and it runs"} as soon as the server is ready.
        </span>
      </>
    );
  } else if (connection === "unreachable") {
    content = (
      <>
        <span className="min-w-0 flex-1">The server does not answer. This page keeps trying every 20 seconds.</span>
        <button type="button" onClick={monitor.check} className={buttonClass.small}>
          Try now
        </button>
      </>
    );
  } else if (connection === "offline") {
    content = <span>You are offline. What is on this page stays; questions run when you are connected again.</span>;
  } else if (spent && budget) {
    const left = (new Date(budget.resets_at).getTime() - now.getTime()) / 1000;
    content = (
      <span>
        {spent === "demo" ? "The demo's live runs" : "Your live runs"} for today are used up
        {left > 0 && <>; new ones come in {wait(left)}</>}. Sample questions and Search only still work.
      </span>
    );
  }
  return (
    <div role="status">
      {content && (
        <div className="border-t border-rule bg-notice-tint text-notice">
          <div className="mx-auto flex max-w-[46rem] items-start gap-2.5 px-4 py-2.5 sm:px-6">{content}</div>
        </div>
      )}
    </div>
  );
}
