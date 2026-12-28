// Uploads one file after another. The demo server accepts a few requests per minute, so a
// batch of files would run into its limit: the queue then waits as long as it says, instead of
// losing the rest. Every file keeps its own result.
import { ApiError, hasCode } from "./errors.ts";
import { formatBytes } from "./format.ts";
import type { DocumentUpload } from "./types.ts";

export const ACCEPTED = [".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".json", ".pdf", ".docx"];

export interface UploadItem {
  id: string;
  name: string;
  size: number;
  state: "queued" | "uploading" | "paused" | "failed" | "duplicate";
  /** Why it failed, or what it duplicates. */
  message: string | null;
  /** Whether trying the same file again can help. */
  retryable: boolean;
}

export interface UploadDependencies {
  /** `signal` is aborted when the queue is cleared: the file must not be sent any more. */
  send: (file: File, signal: AbortSignal) => Promise<DocumentUpload>;
  /** Called after each file that the server accepted. */
  onStored: (upload: DocumentUpload) => void;
  describe: (err: unknown) => string;
  /** Seconds to wait if the server is refusing requests for now, else null. */
  waitFor: (err: unknown) => number | null;
  sleep?: (seconds: number) => Promise<void>;
}

/** Limits that last until midnight UTC: neither waiting nor another try helps today. */
const DAILY_LIMITS = ["client_session_quota_exceeded", "client_upload_quota_exceeded"];

/** Errors that the rest of the queue would run into as well. */
const FINAL = [
  ...DAILY_LIMITS,
  "unauthorized",
  "session_quota_exceeded",
  "storage_full",
  "session_capacity",
  "session_required",
  "persistence_disabled",
  "network_error",
];

/** Whether the same file can succeed later. What the server says about the file itself is final. */
function worthRetrying(err: unknown): boolean {
  if (err instanceof ApiError && [400, 413, 415, 422].includes(err.status)) return false;
  return !hasCode(err, "unauthorized", ...DAILY_LIMITS); // a private server refuses this page every time
}

export interface FileLimits {
  maxBytes: number;
}

/** Why a file can't be uploaded, or null: found here, it costs no request. */
export function fileProblem(file: { name: string; size: number }, { maxBytes }: FileLimits): string | null {
  const suffix = /\.[^.]+$/.exec(file.name)?.[0].toLowerCase() ?? "";
  if (!ACCEPTED.includes(suffix)) return "This type of file is not supported.";
  if (file.size === 0) return "The file is empty.";
  if (file.size > maxBytes) return `It is ${formatBytes(file.size)}; the limit is ${formatBytes(maxBytes)}.`;
  return null;
}

const MAX_WAITS = 6;

export class UploadQueue {
  private items: { item: UploadItem; file: File }[] = [];
  private readonly listeners = new Set<() => void>();
  private snapshot: UploadItem[] = [];
  private running = false;
  private nextId = 1;
  private stop = new AbortController();
  private readonly deps: UploadDependencies;

  constructor(deps: UploadDependencies) {
    this.deps = deps;
  }

  get = (): UploadItem[] => this.snapshot;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  add(files: File[], limits: FileLimits): void {
    for (const file of files) {
      const problem = fileProblem(file, limits);
      this.items.push({
        file,
        item: {
          id: String(this.nextId++),
          name: file.name,
          size: file.size,
          state: problem ? "failed" : "queued",
          message: problem,
          retryable: false,
        },
      });
    }
    this.changed();
    void this.run();
  }

  retry(id: string): void {
    this.change(id, { state: "queued", message: null, retryable: false });
    void this.run();
  }

  dismiss(id: string): void {
    this.items = this.items.filter(({ item }) => item.id !== id || item.state === "uploading");
    this.changed();
  }

  /**
   * The session that these files were added to is gone, perhaps because everything was deleted in
   * another tab. None of them goes to a new session unless the person asks for it.
   */
  interrupt(message: string): void {
    this.halt();
    for (const { item } of this.items) {
      if (["queued", "uploading", "paused"].includes(item.state)) {
        this.change(item.id, { state: "failed", message, retryable: true });
      }
    }
  }

  /** Drops everything and stops the upload that is running, because the session is being deleted. */
  clear(): void {
    this.halt();
    this.items = [];
    this.changed();
  }

  private halt(): void {
    this.stop.abort();
    this.stop = new AbortController();
  }

  private async run(): Promise<void> {
    if (this.running) return;
    this.running = true;
    for (;;) {
      const next = this.items.find(({ item }) => item.state === "queued");
      if (!next) break;
      await this.upload(next.item.id, next.file);
    }
    this.running = false;
  }

  private async upload(id: string, file: File): Promise<void> {
    const { signal } = this.stop;
    const sleep = this.deps.sleep ?? ((seconds) => new Promise((resolve) => setTimeout(resolve, seconds * 1000)));
    for (let waits = 0; ; waits++) {
      this.change(id, { state: "uploading", message: null });
      try {
        const upload = await this.deps.send(file, signal);
        if (upload.duplicate) {
          this.change(id, { state: "duplicate", message: `Same text as ${upload.document.filename}, which is kept.` });
        } else {
          this.items = this.items.filter(({ item }) => item.id !== id); // the list of documents shows it now
          this.changed();
        }
        this.deps.onStored(upload);
        return;
      } catch (err) {
        if (signal.aborted) return;
        const seconds = this.deps.waitFor(err);
        if (seconds !== null && waits < MAX_WAITS) {
          this.change(id, { state: "paused", message: `The server takes a few files a minute. This one follows in about ${seconds} s.` });
          await sleep(seconds);
          if (signal.aborted || !this.items.some(({ item }) => item.id === id)) return; // or dismissed while it waited
          continue;
        }
        const message = this.deps.describe(err);
        const failed = { state: "failed", message, retryable: worthRetrying(err) } as const;
        this.change(id, failed);
        if (hasCode(err, ...FINAL)) {
          for (const { item } of this.items) {
            if (item.state === "queued") this.change(item.id, failed);
          }
        }
        return;
      }
    }
  }

  private change(id: string, change: Partial<UploadItem>): void {
    this.items = this.items.map((entry) =>
      entry.item.id === id ? { ...entry, item: { ...entry.item, ...change } } : entry,
    );
    this.changed();
  }

  private changed(): void {
    this.snapshot = this.items.map(({ item }) => item);
    for (const listener of [...this.listeners]) listener();
  }
}
