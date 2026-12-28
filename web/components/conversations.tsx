"use client";

import { useRef, useState } from "react";
import { useApp } from "@/app/providers";
import { describeError } from "@/lib/errors";
import { timeSince } from "@/lib/format";
import { isRunning, keptWhere, listed, type Thread } from "@/lib/threads";
import { PencilIcon, SearchIcon, TrashIcon } from "./icons";
import { ErrorText, IconButton, Spinner, buttonClass, useNow } from "./ui";
import { useWorkspace } from "./workspace-state";

const TITLE_CHARS = 120; // the server's limit
// The list never gets lower than its first three rows.
const ROOM = ["min-h-13", "min-h-26", "min-h-40"];

export function Conversations({ onPick }: { onPick: () => void }) {
  const { threads } = useWorkspace();
  const { session, demo } = useApp();
  const [search, setSearch] = useState("");
  const now = useNow(60_000);
  const all = listed(threads, "");
  const found = listed(threads, search);
  const unsaved = !session && all.length > 0;

  return (
    <section aria-labelledby="conversations-heading" className="flex flex-[1_0_auto] flex-col">
      <h2 id="conversations-heading" className="px-4 pb-1 pt-3 font-semibold">
        Conversations
      </h2>
      {unsaved && <KeepOffer available={demo?.features?.sessions === true} />}
      {(all.length > 1 || search) && (
        <div className="relative mx-4 mb-1 mt-1">
          <SearchIcon className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
          <label htmlFor="thread-search" className="sr-only">
            Search conversations
          </label>
          <input
            id="thread-search"
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search titles"
            className="h-8 w-full rounded-[5px] border border-line bg-sheet pl-7 pr-2 placeholder:text-muted max-md:h-11 max-md:text-base"
          />
        </div>
      )}
      {all.length === 0 ? (
        <p className="px-4 pb-3 pt-1 leading-relaxed text-muted">Your questions are listed here.</p>
      ) : (
        // No height of its own: it asks for no more than its rows need, and grows into what is left.
        <div className={`h-0 flex-auto overflow-y-auto overscroll-contain ${ROOM[Math.min(all.length, ROOM.length) - 1]}`}>
          {found.length === 0 ? (
            <p className="px-4 py-1 text-muted">No title contains “{search.trim()}”.</p>
          ) : (
            <ul className="px-2 pb-1">
              {found.map((thread) => (
                <ConversationItem key={thread.id} thread={thread} now={now} onPick={onPick} />
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}

function ConversationItem({ thread, now, onPick }: { thread: Thread; now: Date; onPick: () => void }) {
  const { session } = useApp();
  const { active, openThread, renameThread, deleteThread } = useWorkspace();
  const [editing, setEditing] = useState(false);
  const rename = useRef<HTMLButtonElement>(null);
  const current = active?.id === thread.id;
  const running = isRunning(thread.turns.at(-1));
  const kept = session ? keptWhere(thread) : "server"; // without a session the note above says it for all

  const finish = (title: string | null) => {
    setEditing(false);
    if (title !== null) renameThread(thread.id, title.trim());
    requestAnimationFrame(() => rename.current?.focus());
  };

  if (editing) {
    return (
      <li>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            finish(String(new FormData(event.currentTarget).get("title") ?? ""));
          }}
        >
          <input
            name="title"
            aria-label="New title"
            defaultValue={thread.title}
            maxLength={TITLE_CHARS}
            autoFocus
            onFocus={(event) => event.target.select()}
            onKeyDown={(event) => {
              if (event.key !== "Escape") return;
              event.preventDefault();
              event.stopPropagation(); // it would close the drawer as well
              finish(null);
            }}
            onBlur={(event) => {
              renameThread(thread.id, event.target.value.trim());
              setEditing(false);
            }}
            className="my-0.5 h-9 w-full rounded-[5px] border border-ink bg-sheet px-2 max-md:h-11 max-md:text-base"
          />
        </form>
      </li>
    );
  }
  return (
    <li
      className={`group relative flex items-center rounded-[5px] hover:bg-rule/50 focus-within:bg-rule/50 ${
        current ? "bg-rule/70" : ""
      }`}
    >
      <button
        type="button"
        onClick={() => {
          openThread(thread.id);
          onPick();
        }}
        aria-current={current ? "true" : undefined}
        title={thread.title}
        className="min-w-0 flex-1 rounded-[5px] px-2 py-1.5 text-left max-md:min-h-11 pointer-coarse:min-h-11"
      >
        <span className={`block truncate ${current ? "font-semibold" : ""}`}>{thread.title}</span>
        <span className="flex items-center gap-1.5 text-note text-muted">
          {running ? (
            <>
              <Spinner /> Running
            </>
          ) : (
            <span className="truncate">
              {timeSince(thread.updatedAt, now)}
              {kept === "page" ? ", only in this page" : kept === "both" ? ", partly saved" : ""}
            </span>
          )}
        </span>
      </button>
      {/* With a mouse they appear on the row that is pointed at; touch screens always show them. */}
      <span className="hidden shrink-0 pr-1 group-hover:flex group-focus-within:flex max-md:flex pointer-coarse:flex">
        <IconButton label={`Rename “${thread.title}”`} ref={rename} onClick={() => setEditing(true)}>
          <PencilIcon className="h-3.5 w-3.5" />
        </IconButton>
        <IconButton
          label={`Delete “${thread.title}”`}
          onClick={(event) => {
            const next = event.currentTarget.closest("li")?.nextElementSibling?.querySelector("button");
            deleteThread(thread.id);
            (next ?? document.getElementById("new-question"))?.focus();
          }}
        >
          <TrashIcon className="h-3.5 w-3.5" />
        </IconButton>
      </span>
    </li>
  );
}

/** Without a session the conversations live in this page. Saving them is the visitor's choice. */
function KeepOffer({ available }: { available: boolean }) {
  const { startSession, connection } = useApp();
  const { announce } = useWorkspace();
  const [state, setState] = useState<"idle" | "busy" | { error: string }>("idle");
  const start = async () => {
    setState("busy");
    try {
      await startSession();
      announce("New conversations are saved for 24 hours.");
    } catch (err) {
      setState({ error: describeError(err) });
    }
  };
  return (
    <div className="px-4 pb-1 text-note text-muted">
      <p>Kept until you close this page.</p>
      {available && (
        <button
          type="button"
          onClick={() => void start()}
          disabled={state === "busy" || connection !== "online"}
          className={`${buttonClass.link} max-md:min-h-11 pointer-coarse:min-h-11`}
        >
          {state === "busy" ? "Starting…" : "Save new ones for 24 hours"}
        </button>
      )}
      {typeof state === "object" && (
        <p role="alert" className="mt-1 text-error">
          <ErrorText>{state.error}</ErrorText>
        </p>
      )}
    </div>
  );
}
