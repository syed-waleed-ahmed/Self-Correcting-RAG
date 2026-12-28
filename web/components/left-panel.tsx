"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { useApp } from "@/app/providers";
import { modelName } from "@/lib/format";
import { THEME_KEY, readPreference, writePreference, type Theme } from "@/lib/preferences";
import { Conversations } from "./conversations";
import { Documents } from "./documents";
import { CrossIcon, LeftPanelIcon, PlusIcon } from "./icons";
import { Choice, IconButton, buttonClass } from "./ui";
import { UndoNotice } from "./undo";
import { useWorkspace } from "./workspace-state";

/** Conversations, documents and settings. `drawer`: shown over the page on a small screen. */
export function LeftPanel({ drawer, onClose }: { drawer: boolean; onClose: () => void }) {
  const { openThread, undo } = useWorkspace();
  // In the drawer, choosing something is the end of the visit.
  const onPick = () => drawer && onClose();
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-12 shrink-0 items-center justify-between pl-4 pr-2 max-md:h-14">
        <span className="text-lg font-extrabold tracking-[-0.03em]">SCRAG</span>
        <IconButton label={drawer ? "Close menu" : "Hide this panel"} onClick={onClose}>
          {drawer ? <CrossIcon /> : <LeftPanelIcon />}
        </IconButton>
      </div>
      <div className="px-4 pb-1 pt-1">
        <button
          id="new-question"
          type="button"
          onClick={() => {
            openThread(null);
            onPick();
            requestAnimationFrame(() => document.getElementById("question")?.focus());
          }}
          className={`${buttonClass.secondary} w-full`}
        >
          <PlusIcon className="h-3.5 w-3.5" />
          New question
        </button>
      </div>
      {/* The documents give way first, down to a few rows; in a very low window all of it scrolls. */}
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">
        <Conversations onPick={onPick} />
        <Documents onPick={onPick} />
      </div>
      {/* Over the page, the drawer covers the line that the workspace has for this. */}
      {drawer && <UndoNotice undo={undo} />}
      <Footer />
    </div>
  );
}

function Footer() {
  const { connection, demo } = useApp();
  const budget = demo?.budget;
  const state = {
    connecting: "Connecting",
    waking: "Server is waking up",
    online: "Connected",
    unreachable: "Server not reachable",
    offline: "Offline",
  }[connection];
  const dot = connection === "online" ? "bg-ink" : connection === "unreachable" || connection === "offline" ? "bg-error" : "border border-line";
  return (
    <footer className="shrink-0 space-y-2.5 border-t border-rule px-4 py-3 text-note text-muted">
      <div>
        <p className="flex items-center gap-2">
          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dot}`} aria-hidden="true" />
          <span className="min-w-0 truncate">
            {state}
            {connection === "online" && demo?.llm_configured && `, ${modelName(demo.model)}`}
          </span>
        </p>
        {budget && connection === "online" && (
          <p className="mt-0.5 pl-3.5 tabular-nums">
            {budget.client_remaining === undefined
              ? `${budget.remaining} of ${budget.limit} live runs left today`
              : `${Math.min(budget.client_remaining, budget.remaining)} live runs left for you today`}
          </p>
        )}
      </div>
      <div className="flex items-center justify-between gap-2">
        <ThemeChoice />
        <Link href="/about/" className={`${buttonClass.link} inline-flex items-center max-md:min-h-11 pointer-coarse:min-h-11`}>
          About
        </Link>
      </div>
    </footer>
  );
}

const PAPER = { light: "#edf0f3", dark: "#162030" };

function ThemeChoice() {
  const [theme, setTheme] = useState<Theme>("system");
  useEffect(() => {
    const stored = readPreference(THEME_KEY);
    if (stored === "light" || stored === "dark") setTheme(stored);
  }, []);
  const change = (next: Theme) => {
    setTheme(next);
    writePreference(THEME_KEY, next === "system" ? null : next);
    if (next === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = next;
    // The browser's own frame on phones.
    for (const meta of document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')) {
      meta.content = PAPER[next === "system" ? (meta.media.includes("dark") ? "dark" : "light") : next];
    }
  };
  return (
    <Choice<Theme>
      label="Theme"
      name="theme"
      value={theme}
      onChange={change}
      options={[
        { value: "system", label: "System" },
        { value: "light", label: "Light" },
        { value: "dark", label: "Dark" },
      ]}
    />
  );
}
