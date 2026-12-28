"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CrossIcon } from "./icons";
import { IconButton, buttonClass } from "./ui";

const UNDO_MS = 8_000;

interface Offer {
  text: string;
  restore: () => void;
  /** Does it for good. `closing`: the page is being left, so the request must outlive it. */
  commit: (closing: boolean) => void;
}

export interface Undo {
  notice: { text: string; undoable: boolean } | null;
  /** Announce a deletion that is carried out only when the time to undo it has passed. */
  offer: (offer: Offer) => void;
  notify: (text: string) => void;
  restore: () => void;
  dismiss: () => void;
  /** Drop it without doing it: a larger deletion takes its place. */
  forget: () => void;
  /** Don't let the time run out while someone is reading or on the button. */
  hold: (held: boolean) => void;
}

export function useUndo(): Undo {
  const [notice, setNotice] = useState<Undo["notice"]>(null);
  const pending = useRef<Offer | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const settle = useCallback((closing = false) => {
    clearTimeout(timer.current);
    const offer = pending.current;
    pending.current = null;
    setNotice(null);
    offer?.commit(closing);
  }, []);

  useEffect(() => {
    const leave = () => pending.current && settle(true);
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, [settle]);

  return useMemo(
    () => ({
      notice,
      offer: (offer) => {
        settle();
        pending.current = offer;
        setNotice({ text: offer.text, undoable: true });
        timer.current = setTimeout(settle, UNDO_MS);
      },
      notify: (text) => {
        settle();
        setNotice({ text, undoable: false });
        timer.current = setTimeout(settle, UNDO_MS);
      },
      restore: () => {
        const offer = pending.current;
        pending.current = null;
        settle();
        offer?.restore();
      },
      dismiss: () => settle(),
      forget: () => {
        pending.current = null;
        settle();
      },
      hold: (held) => {
        clearTimeout(timer.current);
        if (!held) timer.current = setTimeout(settle, UNDO_MS);
      },
    }),
    [notice, settle],
  );
}

/** The line above the composer that says what was deleted, with the way back. */
export function UndoNotice({ undo }: { undo: Undo }) {
  const { notice } = undo;
  return (
    <div role="status">
      {notice && (
        <div
          className="flex items-center gap-2 border-t border-rule bg-desk py-1.5 pl-4 pr-2 sm:pl-6"
          onMouseEnter={() => undo.hold(true)}
          onMouseLeave={() => undo.hold(false)}
          onFocus={() => undo.hold(true)}
          onBlur={() => undo.hold(false)}
        >
          <p className="min-w-0 flex-1 truncate">{notice.text}</p>
          {notice.undoable && (
            <button type="button" onClick={undo.restore} className={buttonClass.small}>
              Undo
            </button>
          )}
          <IconButton label="Dismiss" onClick={undo.dismiss}>
            <CrossIcon />
          </IconButton>
        </div>
      )}
    </div>
  );
}
