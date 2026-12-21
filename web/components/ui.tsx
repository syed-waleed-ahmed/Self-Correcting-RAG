import type { ReactNode } from "react";
import type { ResultStatus } from "@/lib/api";

/** A titled part of a page. Flat on the desk: only an answer gets a sheet of its own. */
export function Section({
  title,
  aside,
  level = 2,
  children,
}: {
  title: string;
  aside?: ReactNode;
  level?: 1 | 2;
  children: ReactNode;
}) {
  const Heading = level === 1 ? "h1" : "h2";
  return (
    <section>
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <Heading
          className={
            level === 1
              ? "text-[1.375rem] font-bold tracking-[-0.015em]"
              : "text-lg font-semibold tracking-[-0.01em]"
          }
        >
          {title}
        </Heading>
        {aside}
      </div>
      {children}
    </section>
  );
}

/** The proof sheet an answer is set on; its rows are `MarginRow`s. */
export function Sheet({ label, children }: { label: string; children: ReactNode }) {
  return (
    <article aria-label={label} className="min-w-0 rounded-[4px] border border-rule bg-sheet py-2 sm:py-3">
      {children}
    </article>
  );
}

/**
 * One row of a sheet: the self-check's notes in the margin, the text beside them. The
 * vermilion margin rule runs unbroken down the sheet because rows have no gap between them.
 * Below `sm` the note sits above its text, inside the rule.
 */
export function MarginRow({ margin, children }: { margin?: ReactNode; children: ReactNode }) {
  return (
    <div className="ml-4 grid border-l-[1.5px] border-mark sm:ml-0 sm:grid-cols-[11rem_minmax(0,1fr)] sm:border-l-0">
      <div className="px-4 pt-4 text-sm text-muted sm:pb-5 sm:pl-2 sm:pr-5 sm:pt-5 sm:text-right">{margin}</div>
      <div className="min-w-0 px-4 pb-4 pt-2 sm:border-l-[1.5px] sm:border-mark sm:px-7 sm:py-5">{children}</div>
    </div>
  );
}

/** A grade circled in pencil, the way an editor marks a margin. */
export function ScoreMark({ value, small = false }: { value: number | null; small?: boolean }) {
  if (value === null) return <span className="text-sm text-muted">not graded</span>;
  return (
    <span className={`relative inline-flex items-center justify-center ${small ? "h-10 w-14" : "h-12 w-[4.25rem]"}`}>
      <svg viewBox="0 0 64 46" className="absolute inset-0 h-full w-full text-mark" aria-hidden="true">
        <path
          d="M46 6.5C32 1.5 10 5 5.5 19.5 2 32 16 41.5 33 40.5 50 39.5 61 31 59 18.5 57.5 9.5 47 4.5 34 5.5"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <span className={`relative font-semibold text-pencil ${small ? "text-[0.9375rem]" : "text-lg"}`}>
        {value.toFixed(2)}
      </span>
    </span>
  );
}

const STATUS: Record<ResultStatus, { label: string; className: string }> = {
  passed: { label: "Passed evaluation", className: "text-ink" },
  below_threshold: { label: "Below threshold", className: "text-pencil" },
  unavailable: { label: "Not evaluated", className: "text-muted" },
  skipped: { label: "No context found", className: "text-muted" },
};

export function StatusBadge({ status }: { status: ResultStatus }) {
  const style = STATUS[status];
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap text-sm font-medium ${style.className}`}>
      {status === "passed" && <CheckGlyph />}
      {style.label}
    </span>
  );
}

export function CheckGlyph({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" className={`h-3.5 w-3.5 shrink-0 ${className}`} aria-hidden="true">
      <path d="M3 8.5l3.2 3L13 4.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** The self-correction loop: an answer sent back to be written again. */
export function LoopGlyph({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" className={`h-4 w-4 shrink-0 ${className}`} aria-hidden="true">
      <path
        d="M12.5 9.5A4.75 4.75 0 1 1 11 4.2M11.4 1.6l-.2 2.9 2.9.3"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function CrossGlyph({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 16 16" className={`h-3.5 w-3.5 shrink-0 ${className}`} aria-hidden="true">
      <path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
    </svg>
  );
}

/** A score as a plain figure, for logs and lists. */
export function Score({ value }: { value: number | null | undefined }) {
  return <span>{value === null || value === undefined ? "n/a" : value.toFixed(2)}</span>;
}

export function Tag({ children, tone = "plain" }: { children: ReactNode; tone?: "plain" | "pencil" | "notice" }) {
  const tones = {
    plain: "border-rule text-muted",
    pencil: "border-mark text-pencil",
    notice: "border-transparent bg-notice-tint text-notice",
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-[3px] border px-2 py-0.5 text-sm ${tones[tone]}`}>
      {children}
    </span>
  );
}

/** A request or upload that failed. Filled and crimson, so it never reads as a correction. */
export function ErrorNote({ children }: { children: ReactNode }) {
  return (
    <div role="alert" className="flex gap-3 rounded-[4px] border-l-4 border-error bg-error-tint px-4 py-3.5 text-[0.9375rem] text-ink">
      <svg viewBox="0 0 20 20" className="mt-0.5 h-5 w-5 shrink-0 text-error" aria-hidden="true">
        <path d="M10 1.5l8.5 15H1.5z" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinejoin="round" />
        <path d="M10 7.5v4.25" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
        <circle cx="10" cy="14.25" r="1.1" fill="currentColor" />
      </svg>
      <p className="min-w-0">{children}</p>
    </div>
  );
}

/**
 * One line of a run log (the pipeline's stages, the agent's trace). `tone` "pencil" marks
 * the self-check sending work back; "error" a stage that failed.
 */
export function LogRow({
  state,
  tone = "plain",
  label,
  detail,
  time,
}: {
  state: "running" | "done" | "error";
  tone?: "plain" | "pencil";
  label: ReactNode;
  detail?: ReactNode;
  time?: string;
}) {
  const color = state === "error" ? "text-error" : tone === "pencil" ? "text-pencil" : "text-ink";
  return (
    <li className={`grid grid-cols-[1.25rem_minmax(0,1fr)_auto] items-baseline gap-x-2.5 border-t border-rule py-2 ${color}`}>
      <span className="flex h-4 translate-y-[3px] items-center justify-center">
        {state === "running" ? (
          <span className="caret h-4 w-[7px] bg-ink" aria-hidden="true" />
        ) : state === "error" ? (
          <CrossGlyph />
        ) : tone === "pencil" ? (
          <LoopGlyph />
        ) : (
          <CheckGlyph className="text-muted" />
        )}
      </span>
      <span className="min-w-0 text-[0.9375rem]">
        {label}
        {detail && <span className={tone === "pencil" ? "" : "text-muted"}>, {detail}</span>}
      </span>
      <span className="text-sm text-muted">{time}</span>
    </li>
  );
}

export function formatDate(iso: string | null): string {
  if (!iso) return "";
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function Spinner({ label = "Working" }: { label?: string }) {
  return (
    <span
      role="status"
      aria-label={label}
      className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-rule border-t-ink"
    />
  );
}

/** Decimal units, matching how the limits are configured (1 MB = 1,000,000 bytes). */
export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`;
  if (bytes < 1_000_000) return `${(bytes / 1000).toFixed(1)} KB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

/** "in 23 h", "in 12 min", or "expired". */
export function timeUntil(iso: string, now: Date = new Date()): string {
  const ms = new Date(iso).getTime() - now.getTime();
  if (!Number.isFinite(ms) || ms <= 0) return "expired";
  const minutes = Math.round(ms / 60_000);
  return minutes >= 90 ? `in ${Math.round(minutes / 60)} h` : `in ${Math.max(1, minutes)} min`;
}

export const buttonClass = {
  primary:
    "inline-flex shrink-0 items-center justify-center rounded-md bg-ink px-6 py-3 text-base font-semibold text-on-ink hover:opacity-85 disabled:cursor-not-allowed disabled:opacity-40",
  secondary:
    "inline-flex items-center justify-center rounded-md border border-line bg-sheet px-4 py-2 text-[0.9375rem] font-medium text-ink hover:border-ink disabled:cursor-not-allowed disabled:opacity-45",
  danger:
    "inline-flex items-center justify-center rounded-md border border-error px-4 py-2 text-[0.9375rem] font-medium text-error hover:bg-error-tint disabled:opacity-45",
  // A sample question or example task: a line of text to pick, not a pill.
  pick: "w-full border-t border-rule px-1 py-2.5 text-left text-[0.9375rem] leading-snug text-ink hover:bg-sheet disabled:cursor-not-allowed disabled:text-muted disabled:hover:bg-transparent",
  input:
    "min-w-0 flex-1 rounded-md border border-line bg-sheet px-4 py-3 text-base text-ink placeholder:text-muted focus-visible:border-ink",
  link: "text-ink underline decoration-line decoration-1 underline-offset-[3px] hover:decoration-ink hover:decoration-2",
  // A small action inside a section: reads as text, acts as a button.
  quiet:
    "text-[0.9375rem] font-medium text-ink underline decoration-line decoration-1 underline-offset-[3px] hover:decoration-ink disabled:cursor-not-allowed disabled:text-muted",
};

/** A labelled set of mutually exclusive options (aria-pressed buttons). */
export function Choice<T extends string>({
  label,
  value,
  options,
  onChange,
  disabled = false,
  after,
}: {
  label: string;
  value: T;
  options: { value: T; label: string; unavailable?: boolean; hint?: string }[];
  onChange: (value: T) => void;
  disabled?: boolean;
  after?: ReactNode;
}) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-sm">
      <span className="w-14 text-muted">{label}</span>
      <span className="inline-flex flex-wrap rounded-md border border-line bg-sheet p-0.5">
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            onClick={() => onChange(option.value)}
            aria-pressed={value === option.value}
            disabled={disabled || option.unavailable}
            title={option.hint}
            className={`rounded-[4px] px-3 py-1.5 font-medium disabled:cursor-not-allowed ${
              value === option.value
                ? "bg-ink text-on-ink"
                : "text-ink hover:bg-desk disabled:text-muted disabled:opacity-70 disabled:hover:bg-transparent"
            }`}
          >
            {option.label}
          </button>
        ))}
      </span>
      {after}
    </div>
  );
}
