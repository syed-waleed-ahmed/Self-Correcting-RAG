"use client";

import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { useApp } from "@/app/providers";
import { formatBytes, plural, timeUntil } from "@/lib/format";
import { describeError } from "@/lib/errors";
import type { DocumentRecord } from "@/lib/types";
import { ACCEPTED, type UploadItem } from "@/lib/uploads";
import { Confirm } from "./dialogs";
import { ChevronIcon, CrossIcon, PlusIcon, TrashIcon } from "./icons";
import { ErrorText, IconButton, Spinner, buttonClass, useNow } from "./ui";
import { useWorkspace } from "./workspace-state";

const FAILURE: Record<string, string> = {
  empty_document: "No text could be found in it.",
  document_too_long: "It has more text than an upload may have.",
  processing_failed: "It could not be processed. Delete it and add it again.",
  lease_expired: "Processing was interrupted. Delete it and add it again.",
};

/** The visitor's own documents and the built-in ones. */
export function Documents({ onPick }: { onPick: () => void }) {
  const { demo, session, sessionLimits, connection } = useApp();
  const { documents, documentsError, uploads, addFiles, samples } = useWorkspace();
  const queue = useSyncExternalStore(uploads.subscribe, uploads.get, uploads.get);
  const input = useRef<HTMLInputElement>(null);
  const maxDocuments = sessionLimits?.max_documents ?? 5;
  const maxBytes = sessionLimits?.upload_max_bytes ?? 1_000_000;
  const available = demo?.features?.sessions !== false;
  const count = documents?.length ?? 0;

  return (
    <section
      aria-labelledby="documents-heading"
      className="flex min-h-36 flex-col border-t border-rule"
    >
      <div className="flex items-center justify-between gap-2 px-4 pb-1 pt-2.5">
        <h2 id="documents-heading" className="font-semibold">
          My documents{" "}
          {count > 0 && (
            <span className="font-normal tabular-nums text-muted">
              {count} of {maxDocuments}
            </span>
          )}
        </h2>
        {available && (
          <button
            type="button"
            onClick={() => input.current?.click()}
            disabled={count >= maxDocuments}
            title={count >= maxDocuments ? "Delete a document to add another" : undefined}
            className={buttonClass.small}
          >
            <PlusIcon className="h-3.5 w-3.5" />
            Add
          </button>
        )}
        <input
          ref={input}
          type="file"
          multiple
          accept={ACCEPTED.join(",")}
          tabIndex={-1}
          aria-label="Files to add"
          className="hidden"
          onChange={(event) => {
            addFiles(Array.from(event.target.files ?? []));
            event.target.value = "";
          }}
        />
      </div>
      <div className="min-h-0 overflow-y-auto overscroll-contain pb-3">
        {!available ? (
          <p className="px-4 leading-relaxed text-muted">
            This server has no database, so it can&apos;t take uploads. The sample documents work.
          </p>
        ) : (
          <>
            {documentsError && (
              <p role="alert" className="px-4 py-1 text-error">
                <ErrorText>{documentsError}</ErrorText>
              </p>
            )}
            {session && !documents && !documentsError && connection === "online" && (
              <p className="flex items-center gap-2 px-4 py-1 text-muted">
                <Spinner /> Loading
              </p>
            )}
            {(count > 0 || queue.length > 0) && (
              <ul className="px-2">
                {documents?.map((doc) => (
                  <DocumentItem key={doc.id} doc={doc} onPick={onPick} />
                ))}
                {queue.map((item) => (
                  <QueueItem key={item.id} item={item} />
                ))}
              </ul>
            )}
            {count === 0 && queue.length === 0 && !(session && !documents) && (
              <p className="px-4 leading-relaxed text-muted">
                Text, Markdown, HTML, CSV, JSON, PDF or Word, up to {formatBytes(maxBytes)} each. Private to this
                browser, deleted after 24 hours.
              </p>
            )}
          </>
        )}
        {samples && <SampleList names={samples} onPick={onPick} />}
        {session && <SessionNote />}
      </div>
    </section>
  );
}

function Row({
  name,
  note,
  onOpen,
  children,
}: {
  name: string;
  note: ReactNode;
  onOpen?: () => void;
  children?: ReactNode;
}) {
  const text = (
    <>
      <span className={`block truncate ${onOpen ? "underline-offset-[3px] group-hover:underline" : ""}`}>{name}</span>
      <span className="block text-note text-muted">{note}</span>
    </>
  );
  return (
    <li className="group flex items-start rounded-[5px] focus-within:bg-rule/50 hover:bg-rule/50">
      {onOpen ? (
        <button type="button" onClick={onOpen} title={`Read ${name}`} className="min-w-0 flex-1 rounded-[5px] px-2 py-1.5 text-left">
          {text}
        </button>
      ) : (
        <div className="min-w-0 flex-1 px-2 py-1.5" title={name}>
          {text}
        </div>
      )}
      <span className="flex shrink-0 items-center pr-1 pt-1">{children}</span>
    </li>
  );
}

function DocumentItem({ doc, onPick }: { doc: DocumentRecord; onPick: () => void }) {
  const { deleteDocument, inspector } = useWorkspace();
  const waiting = doc.status === "queued" || doc.status === "processing";
  return (
    <Row
      name={doc.filename}
      onOpen={
        doc.status === "ready"
          ? () => {
              inspector.showDocument({ name: doc.filename, candidates: [{ origin: "upload", id: doc.id }], passage: null });
              onPick();
            }
          : undefined
      }
      note={
        waiting ? (
          <span className="flex items-center gap-1.5">
            <Spinner /> {doc.status === "queued" ? "Waiting to be processed" : "Processing"}
          </span>
        ) : doc.status === "failed" ? (
          <span className="text-error">{FAILURE[doc.error ?? ""] ?? "It could not be processed."}</span>
        ) : (
          `${formatBytes(doc.size_bytes)}, ${plural(doc.chunk_count, "passage")}`
        )
      }
    >
      <IconButton
        label={`Delete ${doc.filename}`}
        onClick={() => {
          deleteDocument(doc);
          document.getElementById("documents-heading")?.parentElement?.querySelector("button")?.focus();
        }}
      >
        <TrashIcon className="h-3.5 w-3.5" />
      </IconButton>
    </Row>
  );
}

function QueueItem({ item }: { item: UploadItem }) {
  const { uploads } = useWorkspace();
  return (
    <Row
      name={item.name}
      note={
        item.state === "failed" ? (
          <span className="text-error" role="alert">
            <ErrorText>{item.message ?? ""}</ErrorText>
          </span>
        ) : item.state === "uploading" ? (
          <span className="flex items-center gap-1.5">
            <Spinner /> Uploading {formatBytes(item.size)}
          </span>
        ) : (
          (item.message ?? "Waiting")
        )
      }
    >
      {item.state === "failed" && item.retryable && (
        <button type="button" onClick={() => uploads.retry(item.id)} className={buttonClass.quiet}>
          Retry
        </button>
      )}
      {item.state !== "uploading" && (
        <IconButton label={`Remove ${item.name} from the list`} onClick={() => uploads.dismiss(item.id)}>
          <CrossIcon className="h-3.5 w-3.5" />
        </IconButton>
      )}
    </Row>
  );
}

function SampleList({ names, onPick }: { names: string[]; onPick: () => void }) {
  const { inspector } = useWorkspace();
  return (
    <details className="group/samples mt-2 px-2">
      <summary className="flex items-center gap-1 rounded-[5px] px-2 py-1.5 text-muted hover:bg-rule/50 hover:text-ink max-md:min-h-11 pointer-coarse:min-h-11">
        <ChevronIcon className="h-3.5 w-3.5 -rotate-90 group-open/samples:rotate-0" />
        {plural(names.length, "sample document")}
      </summary>
      <ul>
        {names.map((name) => (
          <li key={name}>
            <button
              type="button"
              onClick={() => {
                inspector.showDocument({ name, candidates: [{ origin: "sample", id: name }], passage: null });
                onPick();
              }}
              className="w-full truncate rounded-[5px] py-1 pl-6.5 pr-2 text-left hover:bg-rule/50 max-md:min-h-11 pointer-coarse:min-h-11"
            >
              {name}
            </button>
          </li>
        ))}
      </ul>
    </details>
  );
}

/** When the session ends, and how to end it now. */
function SessionNote() {
  const { session } = useApp();
  const { deleteEverything } = useWorkspace();
  const now = useNow(30_000);
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const wiped = useRef(false);
  const left = timeUntil(session!.expiresAt, now);

  // Deleting everything removes this note, and with it the button that opened the dialog. The
  // focus can go elsewhere only after that: nothing outside an open dialog accepts it.
  useEffect(
    () => () => {
      if (wiped.current) (document.getElementById("new-question") ?? document.getElementById("question"))?.focus();
    },
    [],
  );

  const wipe = async () => {
    setBusy(true);
    setError(null);
    wiped.current = true;
    try {
      await deleteEverything();
    } catch (err) {
      wiped.current = false;
      setError(describeError(err));
      setBusy(false);
    }
  };

  return (
    <div className="mt-2 px-4 text-note leading-relaxed text-muted">
      <p>Documents and saved conversations are deleted {left ?? "now"}.</p>
      <button type="button" onClick={() => setAsking(true)} className={`${buttonClass.link} max-md:min-h-11 pointer-coarse:min-h-11`}>
        Delete all my data
      </button>
      {asking && (
        <Confirm
          title="Delete all your data?"
          confirm="Delete everything"
          busy={busy}
          error={error}
          onConfirm={() => void wipe()}
          onClose={() => setAsking(false)}
        >
          Your documents and conversations are removed from the server and from this page now. This can&apos;t be undone.
        </Confirm>
      )}
    </div>
  );
}
