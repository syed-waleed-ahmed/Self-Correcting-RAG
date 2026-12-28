"use client";

import { useState } from "react";
import { answerOf, type Passage } from "@/lib/answers";
import { isRunning, type Turn } from "@/lib/threads";
import type { DocumentRecord, Scope } from "@/lib/types";
import { sourceName } from "./citation";
import type { OpenDocument } from "./inspector-state";
import { PassageText } from "./passage-text";
import { buttonClass } from "./ui";
import { useWorkspace } from "./workspace-state";

const LONG = 420; // characters, about nine lines of the panel

/** The passages of a turn, numbered as its answer cites them. */
export function Sources({ turn, passages, selected }: { turn: Turn; passages: Passage[]; selected: number | null }) {
  const { inspector, documents } = useWorkspace();
  if (passages.length === 0) {
    return (
      <p className="px-4 py-5 leading-relaxed text-muted">
        {isRunning(turn)
          ? "The passages appear here when the run ends."
          : turn.sourceNames.length
            ? `This answer was saved without its passages. They came from ${turn.sourceNames.join(", ")}.`
            : turn.query?.evaluation_status === "abstained"
              ? "The answer uses no passage: none was relevant enough. Checks lists the ones that were left out."
              : "This turn has no passages."}
      </p>
    );
  }
  const cited = answerOf(turn)?.cited ?? null;
  return (
    <ol>
      {passages.map((passage) => (
        <PassageItem
          // A click on a citation also opens a passage that was cut short.
          key={`${passage.number}-${selected === passage.number ? inspector.request : ""}`}
          passage={passage}
          selected={selected === passage.number}
          cited={cited?.includes(passage.number) ?? null}
          document={passage.tool ? null : locate(passage, turn.scope, documents)}
        />
      ))}
    </ol>
  );
}

function PassageItem({
  passage,
  selected,
  cited,
  document,
}: {
  passage: Passage;
  selected: boolean;
  cited: boolean | null;
  document: OpenDocument | null;
}) {
  const { inspector } = useWorkspace();
  const long = passage.text.length > LONG;
  const [open, setOpen] = useState(selected || !long);
  return (
    <li
      data-passage={passage.number}
      tabIndex={-1}
      aria-current={selected || undefined}
      className={`scroll-mt-0 border-b border-rule px-4 py-3.5 ${selected ? "bg-sheet" : ""}`}
    >
      <div className="flex items-baseline gap-2">
        <span
          className={`shrink-0 text-note font-semibold tabular-nums ${selected ? "rounded-[3px] bg-ink px-1 text-on-ink" : "text-muted"}`}
        >
          {passage.number}
        </span>
        <h3 className="min-w-0 flex-1 font-semibold wrap-anywhere">{sourceName(passage)}</h3>
        {cited === false && <span className="shrink-0 text-note text-muted">not cited</span>}
      </div>
      {passage.tool ? (
        <pre className="mt-1.5 overflow-x-auto whitespace-pre-wrap font-mono text-note wrap-anywhere">
          {pretty(passage.text)}
        </pre>
      ) : (
        <PassageText
          text={passage.text}
          filename={passage.source}
          range={selected ? [0, passage.text.length] : null}
          className={`mt-1.5 ${open ? "" : "line-clamp-9"}`}
        />
      )}
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1">
        {document && (
          <button type="button" onClick={() => inspector.showDocument(document)} className={`${buttonClass.link} max-md:min-h-11 pointer-coarse:min-h-11`}>
            Open document
          </button>
        )}
        {long && !passage.tool && !open && (
          <button type="button" onClick={() => setOpen(true)} className={`${buttonClass.link} max-md:min-h-11 pointer-coarse:min-h-11`}>
            Show all of it
          </button>
        )}
      </div>
      {passage.scores.length > 0 && (
        <dl className="mt-1.5 flex flex-wrap gap-x-3.5 text-note text-muted">
          {passage.scores.map((score) => (
            <div key={score.name} title={score.meaning} className="flex gap-1">
              <dt>{score.name}</dt>
              <dd className="text-ink">{score.value}</dd>
            </div>
          ))}
        </dl>
      )}
    </li>
  );
}

function pretty(json: string): string {
  try {
    return JSON.stringify(JSON.parse(json), null, 2);
  } catch {
    return json;
  }
}

/** Where a passage's whole document may be. Uploads come first: a sample can have the same name. */
export function locate(
  passage: Pick<Passage, "source" | "text">,
  scope: Scope,
  documents: DocumentRecord[] | null,
): OpenDocument | null {
  const uploads =
    scope === "samples"
      ? []
      : (documents ?? [])
          .filter((doc) => doc.filename === passage.source)
          .map((doc) => ({ origin: "upload" as const, id: doc.id }));
  const samples = scope === "session" ? [] : [{ origin: "sample" as const, id: passage.source }];
  const candidates = [...uploads, ...samples];
  return candidates.length ? { name: passage.source, candidates, passage: passage.text } : null;
}
