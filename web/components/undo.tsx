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
  const later = useRef<string | null>(null); // a message that came while a deletion could be undone
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  const settle = useCallback((closing = false) => {
    clearTimeout(timer.current);
    const offer = pending.current;
    pending.current = null;
    const text = later.current;
    later.current = null;
    setNotice(text === null ? null : { text, undoable: false });
    if (text !== null) timer.current = setTimeout(settle, UNDO_MS);
    offer?.commit(closing);
  }, []);

  useEffect(() => {
    const leave = () => pending.current && settle(true);
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, [settle]);

  const hold = useCallback(
    (held: boolean) => {
      clearTimeout(timer.current);
      if (!held) timer.current = setTimeout(settle, UNDO_MS);
    },
    [settle],
  );

  return useMemo(
    () => ({
      notice,
      offer: (offer) => {
        const text = later.current;
        later.current = null;
        settle();
        later.current ??= text;
        pending.current = offer;
        setNotice({ text: offer.text, undoable: true });
        timer.current = setTimeout(settle, UNDO_MS);
      },
      notify: (text) => {
        later.current = text;
        if (!pending.current) settle(); // else it shows when that deletion is settled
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
        later.current = null;
        settle();
      },
      hold,
    }),
    [notice, settle, hold],
  );
}

/** The line above the composer that says what was deleted, with the way back. */
export function UndoNotice({ undo }: { undo: Undo }) {
  const { notice, hold } = undo;
  const button = useRef<HTMLButtonElement>(null);
  const known = useRef(notice);

  // With the keyboard it is a long way from the deleted row to this line, and its time is short.
  // So the focus comes here, which stops the clock, and goes back when the line is gone.
  useEffect(() => {
    if (notice === known.current) return;
    known.current = notice;
    const from = document.activeElement;
    if (!notice?.undoable || !(from instanceof HTMLElement) || !from.matches(":focus-visible")) return;
    button.current?.focus();
    return () => {
      if (document.activeElement === document.body && from.isConnected) from.focus();
    };
  }, [notice]);
  // The drawer can close over it while it is held.
  useEffect(() => () => hold(false), [hold]);

  return (
    <div role="status">
      {notice && (
        <div
          className="flex items-center gap-2 border-t border-rule bg-desk py-1.5 pl-4 pr-2 sm:pl-6"
          onMouseEnter={() => hold(true)}
          onMouseLeave={() => hold(false)}
          onFocus={() => hold(true)}
          onBlur={() => hold(false)}
        >
          <p className="min-w-0 flex-1 truncate">{notice.text}</p>
          {notice.undoable && (
            <button ref={button} type="button" onClick={undo.restore} className={buttonClass.small}>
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
