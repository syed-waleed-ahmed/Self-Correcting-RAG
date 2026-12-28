"use client";

import { useEffect, useRef, useState } from "react";
import { markdownFilename, threadToMarkdown } from "@/lib/exporting";
import { readPreference, writePreference } from "@/lib/preferences";
import { Composer, ServerStatus } from "./composer";
import { Modal } from "./dialogs";
import { downloadText } from "./download";
import { DownloadIcon, LeftPanelIcon, MenuIcon, RightPanelIcon } from "./icons";
import { InspectorPanel } from "./inspector";
import { LeftPanel } from "./left-panel";
import { ThreadView } from "./thread";
import { IconButton, buttonClass, useMedia } from "./ui";
import { UndoNotice } from "./undo";
import { useWorkspace } from "./workspace-state";

const LEFT_KEY = "scrag.left";

/** Three panels: conversations and documents, the conversation, and what its answers rest on. */
export function Workspace() {
  const { active, inspector, undo, announcement } = useWorkspace();
  const wide = useMedia("(min-width: 1024px)");
  const roomy = useMedia("(min-width: 1280px)");
  const [left, setLeft] = useState(true);
  const [drawer, setDrawer] = useState(false);
  const menu = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (readPreference(LEFT_KEY) === "closed") setLeft(false);
  }, []);
  useEffect(() => {
    if (wide) setDrawer(false);
  }, [wide]);

  const showLeft = (visible: boolean) => {
    writePreference(LEFT_KEY, visible ? null : "closed");
    setLeft(visible);
    if (!visible) requestAnimationFrame(() => menu.current?.focus());
    else requestAnimationFrame(() => document.getElementById("new-question")?.focus());
  };
  const panelOpen = inspector.open ?? roomy;
  const drawerOpen = drawer && !wide;

  return (
    <DropZone>
      <a
        href="#question"
        className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-30 focus:rounded-[5px] focus:bg-ink focus:px-3 focus:py-2 focus:text-on-ink"
      >
        Skip to the question box
      </a>
      {left && (
        <aside aria-label="Conversations and documents" className="hidden w-[16.5rem] shrink-0 border-r border-rule bg-desk lg:block">
          {wide && <LeftPanel drawer={false} onClose={() => showLeft(false)} />}
        </aside>
      )}
      {drawerOpen && (
        <Modal kind="drawer" label="Conversations and documents" onClose={() => setDrawer(false)}>
          <LeftPanel drawer onClose={() => setDrawer(false)} />
        </Modal>
      )}

      <main className="flex min-w-0 flex-1 flex-col bg-sheet">
        <header className="@container flex h-12 shrink-0 items-center gap-1 border-b border-rule pl-2 pr-2 max-md:h-14 lg:pl-4">
          <IconButton
            ref={menu}
            label={wide ? "Show conversations and documents" : "Open menu"}
            aria-expanded={wide ? false : drawer}
            onClick={() => (wide ? showLeft(true) : setDrawer(true))}
            className={left ? "lg:hidden" : "lg:-ml-2"}
          >
            {wide ? <LeftPanelIcon /> : <MenuIcon />}
          </IconButton>
          <h1 className="min-w-0 flex-1 truncate font-semibold" title={active?.title}>
            {active?.title ?? "New question"}
          </h1>
          {active && active.turns.length > 0 && (
            <button
              type="button"
              onClick={() => downloadText(markdownFilename(active.title), threadToMarkdown(active))}
              title="Save the whole conversation as a Markdown file"
              aria-label="Export conversation"
              className={`${buttonClass.quiet} max-md:min-w-11 max-md:justify-center`}
            >
              <DownloadIcon className="@xl:hidden" />
              <span className="hidden @xl:inline">Export conversation</span>
            </button>
          )}
          {!(inspector.open === null && roomy) && !(inspector.open && roomy) && (
            <IconButton label="Sources and checks" aria-expanded={panelOpen} onClick={() => inspector.toggle(!panelOpen)}>
              <RightPanelIcon />
            </IconButton>
          )}
        </header>
        <div className="min-h-0 flex-1">
          <ThreadView />
        </div>
        {!drawerOpen && <UndoNotice undo={undo} />}
        <ServerStatus />
        <div className="shrink-0 border-t border-rule">
          <Composer />
        </div>
      </main>

      <InspectorPanel />
      <p role="status" className="sr-only">
        {announcement}
      </p>
    </DropZone>
  );
}

/**
 * Safari doesn't move the focus to a button that is clicked, as the others do. Closing a panel or
 * dialog gives the focus back to what opened it, so here a clicked button always gets it.
 */
function focusClicked(event: React.MouseEvent) {
  const button = event.target instanceof Element ? event.target.closest("button") : null;
  if (button && button !== document.activeElement) button.focus({ preventScroll: true, focusVisible: false });
}

/** Files can be dropped anywhere on the page. */
function DropZone({ children }: { children: React.ReactNode }) {
  const { addFiles } = useWorkspace();
  const [dragging, setDragging] = useState(false);
  const depth = useRef(0); // enter and leave also fire for every element inside
  const hasFiles = (event: React.DragEvent) => event.dataTransfer.types.includes("Files");
  return (
    <div
      className="relative flex h-dvh overflow-hidden"
      onClickCapture={focusClicked}
      onDragEnter={(event) => {
        if (!hasFiles(event)) return;
        depth.current += 1;
        setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!hasFiles(event)) return;
        depth.current = Math.max(0, depth.current - 1);
        if (depth.current === 0) setDragging(false);
      }}
      onDragOver={(event) => hasFiles(event) && event.preventDefault()}
      onDrop={(event) => {
        if (!hasFiles(event)) return;
        event.preventDefault();
        depth.current = 0;
        setDragging(false);
        addFiles(Array.from(event.dataTransfer.files));
      }}
    >
      {children}
      {dragging && (
        <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center bg-desk/90">
          <p className="rounded-[8px] border-2 border-dashed border-line px-10 py-8 text-base font-semibold">
            Drop the files to add them to your documents
          </p>
        </div>
      )}
    </div>
  );
}
