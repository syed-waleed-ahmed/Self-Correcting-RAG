"use client";

import { useEffect, useState } from "react";
import { api, describeError, type ConversationDetail, type ConversationRecord } from "@/lib/api";
import { Markdown } from "./markdown";
import type { Turn } from "@/lib/turns";
import { CrossGlyph, Section, StatusBadge, Tag, formatDate } from "./ui";

/** The session's saved conversations. Refreshes whenever `version` changes. */
export function HistoryPanel({
  token,
  version,
  activeId,
  onOpen,
  onDeleted,
  onSessionError,
}: {
  token: string;
  version: number;
  activeId: string | null;
  onOpen: (detail: ConversationDetail) => void;
  onDeleted: (id: string) => void;
  onSessionError: (err: unknown) => void;
}) {
  const [items, setItems] = useState<ConversationRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .conversations(token)
      .then((list) => {
        if (!cancelled) {
          setItems(list);
          setError(null);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        onSessionError(err);
        setError(describeError(err));
      });
    return () => {
      cancelled = true;
    };
  }, [token, version, onSessionError]);

  const open = async (id: string) => {
    setBusyId(id);
    try {
      onOpen(await api.conversation(token, id));
    } catch (err) {
      onSessionError(err);
      setError(describeError(err));
    } finally {
      setBusyId(null);
    }
  };

  const remove = async (id: string) => {
    setBusyId(id);
    try {
      await api.deleteConversation(token, id);
      setItems((prev) => prev?.filter((c) => c.id !== id) ?? null);
      onDeleted(id);
    } catch (err) {
      onSessionError(err);
      setError(describeError(err));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <Section title="History">
      {error && <p className="mb-2 text-sm text-error">{error}</p>}
      {items === null ? (
        <p className="text-[0.9375rem] text-muted">Loading…</p>
      ) : items.length === 0 ? (
        <p className="text-[0.9375rem] leading-relaxed text-muted">
          Your conversations appear here. They are kept for 24 hours with your session.
        </p>
      ) : (
        <ul className="border-b border-rule">
          {items.map((c) => {
            const active = c.id === activeId;
            const questions = Math.floor(c.message_count / 2);
            return (
              <li key={c.id} className="flex items-start gap-1 border-t border-rule">
                <button
                  type="button"
                  onClick={() => void open(c.id)}
                  disabled={busyId !== null}
                  aria-current={active ? "true" : undefined}
                  className={`min-w-0 flex-1 border-l-2 py-2.5 pl-3 pr-1 text-left hover:bg-sheet disabled:cursor-wait ${
                    active ? "border-ink" : "border-transparent"
                  }`}
                  title={`${c.title}, ${formatDate(c.updated_at)}`}
                >
                  <span className={`line-clamp-2 text-[0.9375rem] leading-snug ${active ? "font-semibold" : ""}`}>
                    {c.title}
                  </span>
                  <span className="mt-0.5 block text-sm text-muted">
                    {questions} question{questions === 1 ? "" : "s"}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => void remove(c.id)}
                  disabled={busyId !== null}
                  aria-label={`Delete conversation: ${c.title}`}
                  title="Delete conversation"
                  className="mt-2 rounded-[4px] p-1.5 text-muted hover:bg-error-tint hover:text-error"
                >
                  <CrossGlyph />
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </Section>
  );
}

/** Earlier turns of the current conversation, compact. */
export function TurnList({ turns, saved }: { turns: Turn[]; saved: boolean }) {
  if (turns.length === 0) return null;
  return (
    <Section
      title={saved ? "This conversation" : "Earlier on this page"}
      aside={<span className="text-sm text-muted">{turns.length} earlier</span>}
    >
      <ol className="border-b border-rule">
        {turns.map((turn, i) => (
          <li key={i} className="border-t border-rule py-4">
            <p className="font-semibold">{turn.question}</p>
            <div className="mt-2">
              {turn.answer ? (
                <Markdown text={turn.answer} size="small" />
              ) : (
                <p className="text-[0.9375rem] text-muted">(no answer saved)</p>
              )}
            </div>
            <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-sm text-muted">
              {turn.status && <StatusBadge status={turn.status} />}
              {turn.cached && <Tag>Recorded run</Tag>}
              {turn.sources.length > 0 && <span>Sources: {turn.sources.join(", ")}</span>}
            </div>
          </li>
        ))}
      </ol>
    </Section>
  );
}
