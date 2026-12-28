"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { readPreference, writePreference } from "@/lib/preferences";

export type InspectorTab = "sources" | "checks";

/** A whole document to read, with a passage of it marked. */
export interface OpenDocument {
  name: string;
  /** Where it may be: names are not unique, so the first that holds the passage is shown. */
  candidates: { origin: "upload" | "sample"; id: string }[];
  passage: string | null;
}

export interface Inspector {
  /** null: as the screen allows, i.e. open only where there is room for three panels. */
  open: boolean | null;
  tab: InspectorTab;
  /** The turn it shows; null: the last one. */
  turnId: string | null;
  /** The passage that was clicked. `request` changes with every click, also on the same one. */
  passage: number | null;
  request: number;
  document: OpenDocument | null;
  setTab: (tab: InspectorTab) => void;
  showPassage: (turnId: string, passage: number) => void;
  showTab: (turnId: string, tab: InspectorTab) => void;
  showDocument: (document: OpenDocument) => void;
  closeDocument: () => void;
  showLatest: () => void;
  toggle: (visible: boolean) => void;
  /** Closes it, and gives the focus back to what opened it. `keep`: also on the next visit. */
  close: (keep?: boolean) => void;
}

const PANEL_KEY = "scrag.panel";

interface View {
  open: boolean | null;
  tab: InspectorTab;
  turnId: string | null;
  passage: number | null;
  request: number;
  document: OpenDocument | null;
}

export function useInspector(): Inspector {
  const [view, setView] = useState<View>({
    open: null,
    tab: "sources",
    turnId: null,
    passage: null,
    request: 0,
    document: null,
  });
  const opener = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (readPreference(PANEL_KEY) === "closed") setView((now) => ({ ...now, open: false }));
  }, []);

  /** Inside the panel (e.g. "[2]" in a claim), what opened the panel stays the way back. */
  const rememberOpener = () => {
    const focused = document.activeElement;
    if (focused instanceof HTMLElement && !focused.closest("[data-inspector]")) opener.current = focused;
  };
  const show = useCallback((change: Partial<View>) => {
    rememberOpener();
    setView((now) => ({ ...now, document: null, ...change, open: true, request: now.request + 1 }));
  }, []);

  const actions = useMemo(
    () => ({
      setTab: (tab: InspectorTab) => setView((now) => ({ ...now, tab, document: null })),
      showPassage: (turnId: string, passage: number) => show({ turnId, passage, tab: "sources" }),
      showTab: (turnId: string, tab: InspectorTab) => show({ turnId, tab, passage: null }),
      showDocument: (document: OpenDocument) => show({ document }),
      closeDocument: () => setView((now) => ({ ...now, document: null, request: now.request + 1 })),
      showLatest: () =>
        setView((now) => ({ ...now, turnId: null, passage: null, document: null })),
      toggle: (visible: boolean) => {
        writePreference(PANEL_KEY, visible ? null : "closed");
        if (visible) rememberOpener();
        // Opened, it gets the focus: beside the conversation, the button for it goes away.
        setView((now) => ({ ...now, open: visible, request: now.request + (visible ? 1 : 0) }));
      },
      close: (keep = false) => {
        // On a smaller screen it is only open while someone looks something up.
        if (keep && window.matchMedia("(min-width: 1280px)").matches) writePreference(PANEL_KEY, "closed");
        setView((now) => ({ ...now, open: false, document: null }));
        const back = opener.current;
        opener.current = null;
        // After the panel is gone: a modal sheet would take the focus back.
        requestAnimationFrame(() => {
          if (back?.isConnected) back.focus();
          // Only where nothing has it: a sheet gives it back by itself, and the question box
          // would open the keyboard of a phone.
          else if (document.activeElement === document.body) document.getElementById("question")?.focus();
        });
      },
    }),
    [show],
  );

  return useMemo(() => ({ ...view, ...actions }), [view, actions]);
}
