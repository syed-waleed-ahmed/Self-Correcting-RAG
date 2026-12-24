"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { useApp } from "@/app/providers";
import { api, describeError, type DocumentRecord } from "@/lib/api";
import { repeat } from "@/lib/tasks";
import { Banner } from "./shell";
import { CheckGlyph, ErrorNote, Section, Spinner, buttonClass, formatBytes, timeUntil } from "./ui";

const ACCEPT = [".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".json", ".pdf", ".docx"];

const FAILURE_TEXT: Record<string, string> = {
  empty_document: "no text could be extracted",
  document_too_long: "longer than an upload may be",
  processing_failed: "processing failed",
  lease_expired: "processing was interrupted",
};

function DocumentStatus({ doc }: { doc: DocumentRecord }) {
  switch (doc.status) {
    case "ready":
      return (
        <span className="inline-flex items-center gap-1.5 text-ink">
          <CheckGlyph className="text-muted" />
          Ready, {doc.chunk_count} chunk{doc.chunk_count === 1 ? "" : "s"}
        </span>
      );
    case "failed":
      return (
        <span className="font-medium text-error">
          Failed: {FAILURE_TEXT[doc.error ?? ""] ?? doc.error ?? "unknown"}
        </span>
      );
    case "processing":
      return (
        <span className="inline-flex items-center gap-2 text-muted">
          <Spinner label="Processing" /> Processing
        </span>
      );
    default:
      return <span className="text-muted">Queued</span>;
  }
}

export function DocumentsView() {
  const { connection, demo, session, sessionLoaded, sessionLimits, startSession, deleteSession, handleSessionError } =
    useApp();
  const [docs, setDocs] = useState<DocumentRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [uploading, setUploading] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  const token = session?.token ?? null;
  const maxDocs = sessionLimits?.max_documents ?? 5;
  const maxBytes = sessionLimits?.upload_max_bytes ?? 1_000_000;

  const load = useCallback(async () => {
    if (!token) return;
    try {
      setDocs(await api.documents(token));
      setLoadError(null);
    } catch (err) {
      handleSessionError(err);
      setLoadError(describeError(err));
    }
  }, [token, handleSessionError]);

  useEffect(() => {
    setDocs(null);
    void load();
  }, [load]);

  // Refresh while anything is still being ingested, also after a refresh that failed.
  const pending = docs?.some((d) => d.status === "queued" || d.status === "processing") ?? false;
  useEffect(() => (pending ? repeat(load, 1500) : undefined), [pending, load]);

  const heading = (
    <h1 id="documents-heading" className="text-[1.375rem] font-bold tracking-[-0.015em]">
      Your documents
    </h1>
  );

  if (demo && !demo.features?.sessions) {
    return (
      <section aria-labelledby="documents-heading" className="space-y-4">
        {heading}
        <Banner tone="plain">
          Uploads and history need a database, and this server runs without one. Questions about the sample documents
          still work on the{" "}
          <Link href="/" className={buttonClass.link}>
            Ask
          </Link>{" "}
          page.
        </Banner>
      </section>
    );
  }

  const begin = async () => {
    setStarting(true);
    setError(null);
    try {
      await startSession();
    } catch (err) {
      setError(describeError(err));
    } finally {
      setStarting(false);
    }
  };

  const upload = async (files: File[]) => {
    if (!token || files.length === 0) return;
    setError(null);
    setNotice(null);
    const stored = new Set(docs?.map((d) => d.id));
    for (const file of files) {
      const suffix = file.name.includes(".") ? `.${file.name.split(".").pop()!.toLowerCase()}` : "";
      if (!ACCEPT.includes(suffix)) {
        setError(`${file.name}: unsupported type. Use ${ACCEPT.join(", ")}.`);
        continue;
      }
      if (file.size > maxBytes) {
        setError(`${file.name} is ${formatBytes(file.size)}; the limit is ${formatBytes(maxBytes)}.`);
        continue;
      }
      if (stored.size >= maxDocs) {
        setError(`This session holds at most ${maxDocs} documents. Delete one to add more.`);
        break;
      }
      setUploading(file.name);
      try {
        const result = await api.upload(token, file);
        if (result.duplicate) setNotice(`${file.name} has the same content as ${result.document.filename}; kept the existing one.`);
        stored.add(result.document.id);
      } catch (err) {
        handleSessionError(err);
        setError(`${file.name}: ${describeError(err)}`);
      }
    }
    setUploading(null);
    await load();
  };

  const remove = async (doc: DocumentRecord) => {
    if (!token) return;
    try {
      await api.deleteDocument(token, doc.id);
      setDocs((prev) => prev?.filter((d) => d.id !== doc.id) ?? null);
    } catch (err) {
      handleSessionError(err);
      setError(describeError(err));
    }
  };

  const wipe = async () => {
    setDeleting(true);
    try {
      await deleteSession();
      setDocs(null);
      setConfirmDelete(false);
      setNotice("Your session and everything in it were deleted.");
    } catch (err) {
      setError(describeError(err));
    } finally {
      setDeleting(false);
    }
  };

  const online = connection === "online";
  const ready = docs?.filter((d) => d.status === "ready").length ?? 0;
  const full = (docs?.length ?? 0) >= maxDocs;

  return (
    <div className="space-y-10">
      <section aria-labelledby="documents-heading">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          {heading}
          {session && <span className="text-sm text-muted">Session expires {timeUntil(session.expiresAt)}</span>}
        </div>

        <div className="mt-4 space-y-4">
          {(error ?? loadError) && <ErrorNote>{error ?? loadError}</ErrorNote>}
          {notice && <Banner tone="plain">{notice}</Banner>}
        </div>

        {!sessionLoaded ? null : !session ? (
          <div className="mt-2">
            <p className="max-w-[44rem] leading-relaxed text-muted">
              Start a private session to upload your own documents (TXT, Markdown, HTML, CSV, JSON, PDF or DOCX) and ask
              questions about them. Your session, uploads and history are deleted automatically after 24 hours, or
              immediately when you choose. Only the extracted text is stored. Please don&apos;t upload personal or
              confidential data: this is a public demo, and text is sent to the LLM provider to answer questions.
            </p>
            <button type="button" onClick={() => void begin()} disabled={starting || !online} className={`mt-5 ${buttonClass.primary}`}>
              {starting ? "Starting…" : "Start a private session"}
            </button>
          </div>
        ) : (
          <div className="mt-2 flex flex-wrap items-center gap-x-6 gap-y-3">
            <p className="text-[0.9375rem]">
              <span className="font-semibold">
                {docs?.length ?? 0} of {maxDocs}
              </span>{" "}
              documents, up to {formatBytes(maxBytes)} each
            </p>
            <div className="flex flex-wrap items-center gap-3 sm:ml-auto">
              {ready > 0 && (
                <Link href="/?scope=session" className={buttonClass.secondary}>
                  Ask about my documents
                </Link>
              )}
              {confirmDelete ? (
                <>
                  <button type="button" onClick={() => void wipe()} disabled={deleting} className={buttonClass.danger}>
                    {deleting ? "Deleting…" : "Confirm: delete everything"}
                  </button>
                  <button type="button" onClick={() => setConfirmDelete(false)} disabled={deleting} className={buttonClass.quiet}>
                    Cancel
                  </button>
                </>
              ) : (
                <button type="button" onClick={() => setConfirmDelete(true)} className={buttonClass.danger}>
                  Delete all my data
                </button>
              )}
            </div>
          </div>
        )}
      </section>

      {session && (
        <>
          <Section title="Upload">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                void upload(Array.from(e.dataTransfer.files));
              }}
              className={`flex flex-col items-center justify-center gap-3 rounded-[4px] border-2 border-dashed bg-sheet px-5 py-9 text-center ${
                dragging ? "border-ink" : "border-line"
              }`}
            >
              {uploading ? (
                <p className="flex items-center gap-2 text-[0.9375rem]">
                  <Spinner label="Uploading" /> Uploading {uploading}…
                </p>
              ) : (
                <>
                  <p className="text-[0.9375rem]">Drop files here, or</p>
                  <button
                    type="button"
                    onClick={() => fileInput.current?.click()}
                    disabled={!online || full}
                    className={buttonClass.secondary}
                  >
                    Choose files
                  </button>
                  <p className="max-w-[40rem] text-sm leading-relaxed text-muted">
                    {ACCEPT.join(" ")}, up to {formatBytes(maxBytes)} each; PDFs up to 50 pages
                  </p>
                </>
              )}
              <input
                ref={fileInput}
                type="file"
                multiple
                accept={ACCEPT.join(",")}
                className="sr-only"
                aria-label="Choose files to upload"
                onChange={(e) => {
                  void upload(Array.from(e.target.files ?? []));
                  e.target.value = "";
                }}
              />
            </div>
          </Section>

          <Section title="Documents" aside={pending ? <Spinner label="Processing" /> : null}>
            {docs === null ? (
              <p className="text-[0.9375rem] text-muted">Loading…</p>
            ) : docs.length === 0 ? (
              <p className="text-[0.9375rem] text-muted">No documents yet.</p>
            ) : (
              <ul className="border-b border-rule">
                {docs.map((doc) => (
                  <li
                    key={doc.id}
                    className="flex flex-wrap items-baseline gap-x-4 gap-y-1 border-t border-rule py-3 sm:grid sm:grid-cols-[minmax(0,1fr)_5rem_minmax(0,15rem)_auto]"
                  >
                    <span className="min-w-0 basis-full truncate font-medium sm:basis-auto" title={doc.filename}>
                      {doc.filename}
                    </span>
                    <span className="text-sm text-muted sm:text-right">{formatBytes(doc.size_bytes)}</span>
                    <span className="min-w-0 flex-1 text-[0.9375rem]">
                      <DocumentStatus doc={doc} />
                    </span>
                    <button
                      type="button"
                      onClick={() => void remove(doc)}
                      aria-label={`Delete ${doc.filename}`}
                      className="text-[0.9375rem] text-muted underline decoration-line underline-offset-[3px] hover:text-error"
                    >
                      Delete
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Section>
        </>
      )}
    </div>
  );
}
