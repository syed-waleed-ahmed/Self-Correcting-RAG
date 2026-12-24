"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useApp } from "@/app/providers";
import { HistoryPanel, TurnList } from "@/components/history";
import { PipelineLog } from "@/components/progress";
import { AnswerSheet, SourcesList } from "@/components/results";
import { ScopeSelector } from "@/components/scope";
import { Choice, ErrorNote, buttonClass } from "@/components/ui";
import {
  api,
  describeError,
  type ConversationDetail,
  type PipelineEvent,
  type QueryResponse,
  type Scope,
  type SearchResponse,
} from "@/lib/api";
import { latestOnly } from "@/lib/tasks";
import { turnFromResponse, turnsFromMessages, type Turn } from "@/lib/turns";

type Mode = "answer" | "search";

export default function AskPage() {
  const { connection, demo, refreshDemo, session, sessionLoaded, handleSessionError } = useApp();
  const sessionsAvailable = demo?.features?.sessions ?? false;
  const streaming = demo?.features?.streaming ?? false;
  const token = session?.token ?? null;

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("answer");
  const [scope, setScope] = useState<Scope>("samples");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [events, setEvents] = useState<PipelineEvent[]>([]);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [historyVersion, setHistoryVersion] = useState(0);
  const runs = useRef(latestOnly()).current;

  // Deep link from the documents page: /?scope=session
  useEffect(() => {
    const requested = new URLSearchParams(window.location.search).get("scope");
    if (requested === "session" || requested === "all") setScope(requested);
  }, []);

  // No session (never started, deleted or expired): back to the sample docs.
  useEffect(() => {
    if (sessionLoaded && !session) {
      setScope("samples");
      setConversationId(null);
    }
  }, [session, sessionLoaded]);

  // Show another conversation. A question that is still being answered belongs to the one
  // shown before: its answer is saved there and must not appear in this one.
  const show = useCallback(
    (id: string | null, shown: Turn[]) => {
      runs.cancel();
      setBusy(false);
      setConversationId(id);
      setTurns(shown);
      setResult(null);
      setSearch(null);
      setEvents([]);
      setError(null);
    },
    [runs],
  );

  const run = async (text: string, { useCache = true, replace = false } = {}) => {
    const query = text.trim();
    if (!query || busy) return;
    const current = runs.start();
    setQuestion(query);
    setBusy(true);
    setError(null);
    setEvents([]);
    try {
      if (mode === "search") {
        setResult(null);
        const found = await api.search({ query, scope }, token);
        if (current()) setSearch(found);
        return;
      }
      setSearch(null);
      const body = { query, use_cache: useCache, scope, conversation_id: token ? conversationId : null };
      const response = streaming
        ? await api.queryStream(body, { token, onProgress: (e) => current() && setEvents((prev) => [...prev, e]) })
        : await api.query(body, token);
      if (response.conversation_id) setHistoryVersion((v) => v + 1);
      if (!current()) return;
      if (result && !replace) setTurns((prev) => [...prev, turnFromResponse(result)]);
      setResult(response);
      if (response.conversation_id) setConversationId(response.conversation_id);
    } catch (err) {
      handleSessionError(err);
      if (current()) setError(describeError(err));
    } finally {
      if (current()) setBusy(false);
      void refreshDemo();
    }
  };

  const openConversation = useCallback(
    (detail: ConversationDetail) => show(detail.id, turnsFromMessages(detail.messages)),
    [show],
  );

  const onConversationDeleted = useCallback(
    (id: string) => {
      if (id === conversationId) show(null, []);
    },
    [conversationId, show],
  );

  const maxChars = demo?.limits?.max_query_chars ?? 4000;
  const online = connection === "online";
  const showHistory = sessionsAvailable && token !== null;

  return (
    <div className={showHistory ? "grid gap-x-12 gap-y-10 lg:grid-cols-[minmax(0,1fr)_16rem]" : ""}>
      <div className="min-w-0 space-y-10">
        <section aria-labelledby="ask-heading">
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
            <h1 id="ask-heading" className="text-[1.375rem] font-bold tracking-[-0.015em]">
              Ask the knowledge base
            </h1>
            {(turns.length > 0 || result) && (
              <button type="button" onClick={() => show(null, [])} className={buttonClass.quiet}>
                New conversation
              </button>
            )}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void run(question);
            }}
            className="mt-4 flex flex-col gap-3 sm:flex-row"
          >
            <label htmlFor="question" className="sr-only">
              Question
            </label>
            <input
              id="question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              maxLength={maxChars}
              placeholder={
                scope === "samples"
                  ? "e.g. How does hybrid search combine keyword and vector results?"
                  : "Ask about your uploaded documents"
              }
              className={buttonClass.input}
            />
            <button type="submit" disabled={busy || !question.trim() || !online} className={buttonClass.primary}>
              {busy ? (mode === "search" ? "Searching…" : "Thinking…") : mode === "search" ? "Search" : "Ask"}
            </button>
          </form>

          <div className="mt-4 space-y-2.5">
            <Choice
              label="Mode"
              value={mode}
              onChange={setMode}
              options={[
                { value: "answer", label: "Answer with self-check" },
                { value: "search", label: "Retrieval only (no AI)" },
              ]}
            />
            <ScopeSelector
              value={scope}
              onChange={setScope}
              hasSession={token !== null}
              sessionsAvailable={sessionsAvailable}
              disabled={busy}
            />
          </div>

          {scope === "samples" && demo && demo.sample_questions.length > 0 && (
            <div className="mt-8">
              <h2 className="mb-2 text-[0.9375rem] font-semibold">Try a sample question</h2>
              <ul className="grid border-b border-rule sm:grid-cols-2 sm:gap-x-8">
                {demo.sample_questions.map((q) => (
                  <li key={q} className="flex">
                    <button type="button" disabled={busy || !online} onClick={() => void run(q)} className={buttonClass.pick}>
                      {q}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>

        {error && <ErrorNote>{error}</ErrorNote>}

        <TurnList turns={turns} saved={conversationId !== null} />

        {(busy || events.length > 0) && mode === "answer" && <PipelineLog events={events} busy={busy} />}

        {result && (
          <>
            <AnswerSheet
              result={result}
              action={
                result.cached && (
                  <button
                    type="button"
                    onClick={() => void run(result.query, { useCache: false, replace: true })}
                    disabled={busy}
                    className={buttonClass.secondary}
                  >
                    Run live (uses 1 of today&apos;s queries)
                  </button>
                )
              }
            />
            <SourcesList chunks={result.used_chunks} />
          </>
        )}

        {search && <SourcesList chunks={search.chunks} title={`Retrieved (${search.retrieval_mode})`} />}
      </div>

      {showHistory && token && (
        <aside className="min-w-0" aria-label="Conversation history">
          <HistoryPanel
            token={token}
            version={historyVersion}
            activeId={conversationId}
            onOpen={openConversation}
            onDeleted={onConversationDeleted}
            onSessionError={handleSessionError}
          />
        </aside>
      )}
    </div>
  );
}
