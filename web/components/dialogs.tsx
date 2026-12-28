"use client";

import { useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ErrorText, buttonClass } from "./ui";
import { useWorkspace } from "./workspace-state";

const SHAPE = {
  drawer: "m-0 h-dvh w-[min(20rem,calc(100vw-3rem))] border-r border-rule bg-desk",
  sheet: "m-0 mt-auto h-[85dvh] w-full rounded-t-[10px] border-t border-rule bg-desk",
  question: "m-auto w-[min(26rem,calc(100vw-2rem))] rounded-[8px] border border-rule bg-sheet",
};

/**
 * The browser's own modal dialog: it keeps the focus inside, closes with Escape, and gives the
 * focus back to what opened it.
 */
export function Modal({
  kind,
  label,
  describedBy,
  onClose,
  children,
}: {
  kind: keyof typeof SHAPE;
  label: string;
  describedBy?: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  // A layout effect, because its cleanup runs while the dialog is still in the page: only then
  // does closing it give the focus back.
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
    return () => dialog?.close();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-label={label}
      aria-describedby={describedBy}
      className={`overflow-hidden p-0 text-ink ${SHAPE[kind]}`}
      onCancel={(event) => {
        event.preventDefault(); // the parent takes it away
        onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose(); // the backdrop
      }}
    >
      {children}
      <Announcement />
    </dialog>
  );
}

/**
 * What happens while a dialog is open, for screen readers: everything outside it is silent, also
 * the page's own announcements. What was said before it opened is not repeated.
 */
function Announcement() {
  const { announcement } = useWorkspace();
  const [before] = useState(announcement);
  const [news, setNews] = useState(false);
  if (!news && announcement !== before) setNews(true);
  return (
    <p role="status" className="sr-only">
      {news && announcement}
    </p>
  );
}

/** Asks before something that can't be undone. */
export function Confirm({
  title,
  children,
  confirm,
  busy = false,
  error,
  onConfirm,
  onClose,
}: {
  title: string;
  children: ReactNode;
  confirm: string;
  busy?: boolean;
  error?: string | null;
  onConfirm: () => void;
  onClose: () => void;
}) {
  const id = useId();
  return (
    <Modal kind="question" label={title} describedBy={id} onClose={onClose}>
      <div className="p-5">
        <h2 className="text-base font-semibold">{title}</h2>
        <div id={id} className="mt-2 leading-relaxed text-muted">
          {children}
        </div>
        {error && (
          <p role="alert" className="mt-3 text-error">
            <ErrorText>{error}</ErrorText>
          </p>
        )}
        <div className="mt-5 flex flex-wrap justify-end gap-2">
          <button type="button" onClick={onClose} disabled={busy} className={buttonClass.secondary}>
            Keep them
          </button>
          <button type="button" onClick={onConfirm} disabled={busy} className={buttonClass.danger}>
            {busy ? "Deleting…" : confirm}
          </button>
        </div>
      </div>
    </Modal>
  );
}
