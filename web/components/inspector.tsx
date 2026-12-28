"use client";

import { useEffect, useRef, type KeyboardEvent } from "react";
import { answerOf, passageFromChunk, type Passage } from "@/lib/answers";
import { isRunning, type Turn } from "@/lib/threads";
import { Checks } from "./checks";
import { Modal } from "./dialogs";
import { DocumentView } from "./document-view";
import { CrossIcon } from "./icons";
import type { InspectorTab } from "./inspector-state";
import { Sources } from "./sources";
import { IconButton, useMedia } from "./ui";
import { useWorkspace } from "./workspace-state";

/** The right panel: what an answer rests on. A column beside the conversation, a sheet on phones. */
export function InspectorPanel() {
  const { inspector } = useWorkspace();
  const docked = useMedia("(min-width: 768px)");
  if (!docked) {
    return inspector.open ? (
      <Modal kind="sheet" label="Sources and checks" onClose={() => inspector.close()}>
        <Panel />
      </Modal>
    ) : null;
  }
  // Until someone opens or closes it, there is a third column only where the window has room for it.
  const visible = inspector.open === null ? "hidden xl:block" : inspector.open ? "block" : "hidden";
  return (
    <aside
      aria-label="Sources and checks"
      className={`min-h-0 w-[21rem] shrink-0 border-l border-rule bg-desk xl:w-[26rem] ${visible}`}
      onKeyDown={(event) => event.key === "Escape" && inspector.close()}
    >
      <Panel />
    </aside>
  );
}

const TABS: { id: InspectorTab; label: string }[] = [
  { id: "sources", label: "Sources" },
  { id: "checks", label: "Checks" },
];

function Panel() {
  const { inspector, active } = useWorkspace();
  const { tab, document: opened, request } = inspector;
  const body = useRef<HTMLDivElement>(null);
  const turns = active?.turns ?? [];
  const turn = turns.find((t) => t.id === inspector.turnId) ?? turns.at(-1) ?? null;
  const passages = turn ? passagesOf(turn) : [];

  // Whatever was asked for gets the focus, so that it is also read out and the keyboard goes on
  // from there. The start of the page asks for nothing.
  const seen = useRef(request);
  useEffect(() => {
    if (request === seen.current && !body.current?.closest("dialog")) return;
    seen.current = request;
    if (opened) return; // DocumentView does this once the text is there
    const target =
      tab === "sources" && inspector.passage
        ? body.current?.querySelector<HTMLElement>(`[data-passage="${inspector.passage}"]`)
        : body.current;
    target?.focus({ preventScroll: true });
    // Asked for by name, a smooth scroll ignores the style sheet, also its rule for reduced motion.
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (target !== body.current) target?.scrollIntoView({ block: "start", behavior: still ? "auto" : "smooth" });
    else body.current?.scrollTo({ top: 0 });
  }, [request, tab, inspector.passage, opened]);

  const onTabKey = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const next = tab === "sources" ? "checks" : "sources";
    inspector.setTab(next);
    event.currentTarget.querySelector<HTMLElement>(`#tab-${next}`)?.focus();
  };

  return (
    <div data-inspector="" className="flex h-full flex-col">
      <div className="flex h-12 shrink-0 items-stretch justify-between border-b border-rule pl-4 pr-2 max-md:h-14">
        <div role="tablist" aria-label="Sources and checks" onKeyDown={onTabKey} className="flex gap-5">
          {TABS.map(({ id, label }) => (
            <button
              key={id}
              id={`tab-${id}`}
              type="button"
              role="tab"
              aria-selected={tab === id}
              aria-controls="inspector-body"
              tabIndex={tab === id ? 0 : -1}
              onClick={() => inspector.setTab(id)}
              className={`-mb-px border-b-2 font-medium max-md:min-w-11 ${
                tab === id ? "border-ink text-ink" : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {label}
              {id === "sources" && passages.length > 0 && (
                <span className="ml-1.5 tabular-nums text-muted">{passages.length}</span>
              )}
            </button>
          ))}
        </div>
        <div className="flex items-center">
          <IconButton label="Close panel" onClick={() => inspector.close(true)}>
            <CrossIcon />
          </IconButton>
        </div>
      </div>
      <div
        ref={body}
        id="inspector-body"
        role="tabpanel"
        aria-labelledby={`tab-${tab}`}
        tabIndex={-1}
        className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
      >
        {opened ? (
          <DocumentView key={request} document={opened} hasList={passages.length > 0} />
        ) : !turn ? (
          <Introduction />
        ) : (
          <>
            {turns.length > 1 && (
              <p className="truncate border-b border-rule px-4 py-2 text-note text-muted" title={turn.question}>
                For “{turn.question}”
              </p>
            )}
            {tab === "sources" ? (
              <Sources turn={turn} passages={passages} selected={inspector.passage} />
            ) : (
              <Checks turn={turn} />
            )}
          </>
        )}
      </div>
    </div>
  );
}

function passagesOf(turn: Turn): Passage[] {
  if (isRunning(turn)) return [];
  if (turn.search) return turn.search.chunks.map(passageFromChunk);
  return answerOf(turn)?.passages ?? [];
}

/** Before the first question: what will be here. */
function Introduction() {
  return (
    <dl className="space-y-4 px-4 py-5 leading-relaxed">
      <div>
        <dt className="font-semibold">Sources</dt>
        <dd className="text-muted">
          The passages an answer was written from. Each number in the answer opens its passage, and each passage opens
          its place in the whole document.
        </dd>
      </div>
      <div>
        <dt className="font-semibold">Checks</dt>
        <dd className="text-muted">
          What was searched, which passages were left out as irrelevant, which claims the documents support, and what
          changed between drafts.
        </dd>
      </div>
    </dl>
  );
}
