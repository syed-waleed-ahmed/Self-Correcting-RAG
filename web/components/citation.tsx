"use client";

import { useEffect, useId, useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import { createPortal } from "react-dom";
import type { Passage } from "@/lib/answers";
import { excerpt } from "@/lib/passages";
import { toolName } from "@/lib/progress";

const WIDTH = 336;
const GAP = 8;

/**
 * A "[2]" in an answer. Pointing at it or focusing it shows the start of the passage, a click
 * opens the passage in the right panel.
 */
export function Citation({ passage, onOpen }: { passage: Passage; onOpen: () => void }) {
  const [shown, setShown] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const id = useId();

  // The short delays let the pointer cross to the preview, and pass over a citation without it.
  const plan = (visible: boolean) => (event: PointerEvent) => {
    if (event.pointerType === "touch") return; // a tap opens the passage itself
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setShown(visible), visible ? 120 : 160);
  };
  const set = (visible: boolean) => {
    clearTimeout(timer.current);
    setShown(visible);
  };
  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => {
    if (!shown) return;
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && setShown(false);
    const onScroll = () => setShown(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("scroll", onScroll, true);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [shown]);

  return (
    <>
      <button
        ref={button}
        type="button"
        aria-label={`Source ${passage.number}: ${sourceName(passage)}`}
        aria-describedby={shown ? id : undefined}
        onClick={() => {
          set(false);
          onOpen();
        }}
        onPointerEnter={plan(true)}
        onPointerLeave={plan(false)}
        onFocus={(event) => event.target.matches(":focus-visible") && set(true)}
        onBlur={() => set(false)}
        className="relative mx-px px-0.5 font-sans text-[0.75em] font-semibold tabular-nums text-muted underline decoration-line decoration-1 underline-offset-[3px] before:absolute before:-inset-x-1 before:-inset-y-1.5 before:content-[''] hover:text-ink hover:decoration-ink"
      >
        [{passage.number}]
      </button>
      {shown &&
        createPortal(
          <Preview id={id} passage={passage} anchor={button.current} onEnter={plan(true)} onLeave={plan(false)} />,
          document.body,
        )}
    </>
  );
}

export function sourceName(passage: Passage): string {
  return passage.tool ? toolName(passage.tool, true) : passage.source;
}

function Preview({
  id,
  passage,
  anchor,
  onEnter,
  onLeave,
}: {
  id: string;
  passage: Passage;
  anchor: HTMLElement | null;
  onEnter: (event: PointerEvent) => void;
  onLeave: (event: PointerEvent) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<{ left: number; top: number } | null>(null);
  useLayoutEffect(() => {
    if (!anchor || !box.current) return;
    const at = anchor.getBoundingClientRect();
    const height = box.current.offsetHeight;
    const width = Math.min(WIDTH, window.innerWidth - 2 * GAP);
    const below = at.bottom + GAP;
    setPlace({
      left: Math.min(Math.max(at.left - 24, GAP), window.innerWidth - width - GAP),
      top: below + height > window.innerHeight - GAP ? Math.max(GAP, at.top - height - GAP) : below,
    });
  }, [anchor]);
  return (
    <div
      ref={box}
      id={id}
      role="tooltip"
      onPointerEnter={onEnter}
      onPointerLeave={onLeave}
      style={{ width: WIDTH, maxWidth: `calc(100vw - ${2 * GAP}px)`, ...place, visibility: place ? "visible" : "hidden" }}
      className="fixed z-20 rounded-[5px] border border-line bg-sheet px-3.5 py-3 text-ink shadow-[0_4px_16px_rgb(10_16_26/0.14)]"
    >
      <p className="truncate text-note font-semibold">{sourceName(passage)}</p>
      <p className={`mt-1 text-[0.9375rem] leading-normal wrap-anywhere ${passage.tool ? "font-mono text-note" : "font-serif"}`}>
        {excerpt(passage.text, 240)}
      </p>
    </div>
  );
}
