"use client";

import { useEffect, useRef, useState } from "react";
import { useApp } from "@/app/providers";
import { api } from "@/lib/api";
import { describeError, hasCode } from "@/lib/errors";
import { findPassage } from "@/lib/passages";
import { BackIcon } from "./icons";
import type { OpenDocument } from "./inspector-state";
import { PassageText } from "./passage-text";
import { ErrorNote, ErrorText, Spinner, buttonClass } from "./ui";
import { useWorkspace } from "./workspace-state";

// Documents don't change while the page is open: read each one once.
const cache = new Map<string, Promise<string>>();

function read(candidate: OpenDocument["candidates"][number], token: string | null): Promise<string> {
  const key = `${candidate.origin}:${candidate.id}`;
  const known = cache.get(key);
  if (known) return known;
  const loading =
    candidate.origin === "sample"
      ? api.sample(candidate.id).then((sample) => sample.content)
      : api.documentContent(token ?? "", candidate.id).then((doc) => doc.content);
  cache.set(key, loading);
  loading.catch(() => cache.delete(key));
  return loading;
}

/** A whole document in the right panel, opened at the passage it was opened for. */
export function DocumentView({ document: opened, hasList }: { document: OpenDocument; hasList: boolean }) {
  const { session } = useApp();
  const { inspector } = useWorkspace();
  const token = session?.token ?? null;
  const [state, setState] = useState<{ text: string; range: [number, number] | null } | { error: string } | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const body = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let current = true;
    void (async () => {
      let first: { text: string; range: null } | null = null;
      let failure: unknown = null;
      for (const candidate of opened.candidates) {
        try {
          const text = await read(candidate, token);
          const range = opened.passage ? findPassage(text, opened.passage) : null;
          if (range) return current && setState({ text, range });
          first ??= { text, range: null };
        } catch (err) {
          failure = err;
        }
      }
      if (!current) return;
      setState(
        first ?? {
          error: hasCode(failure, "http_error")
            ? "This server can't show whole documents."
            : hasCode(failure, "not_found")
              ? "The document is no longer on the server."
              : describeError(failure),
        },
      );
    })();
    return () => {
      current = false;
    };
  }, [opened, token]);

  useEffect(() => {
    heading.current?.focus({ preventScroll: true });
  }, []);

  const loaded = state && "text" in state ? state : null;
  useEffect(() => {
    if (loaded?.range) body.current?.querySelector('[data-mark="first"]')?.scrollIntoView({ block: "center" });
  }, [loaded]);

  return (
    <div>
      <div className="sticky top-0 z-10 flex items-center gap-1 border-b border-rule bg-desk py-1.5 pl-2 pr-4">
        <button type="button" onClick={inspector.closeDocument} className={buttonClass.quiet}>
          <BackIcon className="h-3.5 w-3.5" />
          {hasList ? "Passages" : "Back"}
        </button>
        <h3 ref={heading} tabIndex={-1} className="min-w-0 flex-1 truncate font-semibold" title={opened.name}>
          {opened.name}
        </h3>
      </div>
      <div ref={body} className="px-4 py-4">
        {!state ? (
          <p className="flex items-center gap-2 text-muted">
            <Spinner /> Loading the document
          </p>
        ) : "error" in state ? (
          <ErrorNote>
            <ErrorText>{state.error}</ErrorText>
          </ErrorNote>
        ) : (
          <>
            {opened.passage && !state.range && (
              <p className="mb-3 text-muted">The passage could not be found in this text; the document may have changed.</p>
            )}
            <PassageText text={state.text} filename={opened.name} range={state.range} />
          </>
        )}
      </div>
    </div>
  );
}
