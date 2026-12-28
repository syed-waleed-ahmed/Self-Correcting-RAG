"use client";

import { useEffect, useState, useSyncExternalStore, type ButtonHTMLAttributes, type ReactNode } from "react";
import { WarningIcon } from "./icons";

// Fingers need 44 px, a mouse does not: the larger size is for phones and touch screens.
const TOUCH = "max-md:min-h-11 pointer-coarse:min-h-11";

export const buttonClass = {
  primary: `inline-flex h-9 shrink-0 items-center justify-center gap-1.5 rounded-[5px] bg-ink px-4 font-semibold text-on-ink hover:opacity-85 disabled:cursor-not-allowed disabled:opacity-40 ${TOUCH}`,
  secondary: `inline-flex h-9 shrink-0 items-center justify-center gap-1.5 rounded-[5px] border border-line bg-sheet px-3 font-medium text-ink hover:border-ink disabled:cursor-not-allowed disabled:opacity-45 ${TOUCH}`,
  small: `inline-flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-[5px] border border-line bg-sheet px-2.5 font-medium text-ink hover:border-ink disabled:cursor-not-allowed disabled:opacity-45 ${TOUCH}`,
  danger: `inline-flex h-9 shrink-0 items-center justify-center rounded-[5px] border border-error px-3 font-medium text-error hover:bg-error-tint disabled:opacity-45 ${TOUCH}`,
  /** An action among others in a row: text that fills in when it is pointed at. */
  quiet: `inline-flex h-7 shrink-0 items-center gap-1.5 rounded-[5px] px-2 font-medium text-muted hover:bg-desk hover:text-ink disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:bg-transparent ${TOUCH}`,
  link: "text-ink underline decoration-line decoration-1 underline-offset-[3px] hover:decoration-ink disabled:cursor-not-allowed disabled:text-muted",
};

export function IconButton({
  label,
  className = "",
  children,
  ...props
}: { label: string } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-[5px] text-muted hover:bg-rule/60 hover:text-ink disabled:cursor-not-allowed disabled:opacity-45 max-md:h-11 max-md:w-11 pointer-coarse:h-11 pointer-coarse:w-11 ${className}`}
      {...props}
    >
      {children}
    </button>
  );
}

/** One of a few options, all visible. Native radio buttons, so the arrow keys work. */
export function Choice<T extends string>({
  label,
  name,
  value,
  options,
  onChange,
}: {
  label: string;
  name: string;
  value: T;
  options: { value: T; label: string; hint?: string; disabled?: boolean }[];
  onChange: (value: T) => void;
}) {
  return (
    <fieldset className="min-w-0">
      <legend className="sr-only">{label}</legend>
      <div className="flex rounded-[5px] border border-line">
        {options.map((option, i) => (
          <label
            key={option.value}
            title={option.hint}
            className={`flex h-7 cursor-pointer items-center whitespace-nowrap px-2.5 font-medium has-checked:bg-ink has-checked:text-on-ink has-disabled:cursor-not-allowed has-disabled:text-muted has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink ${TOUCH} ${
              i > 0 ? "border-l border-line" : "rounded-l-[4px]"
            } ${i === options.length - 1 ? "rounded-r-[4px]" : ""} not-has-checked:text-muted not-has-checked:hover:text-ink`}
          >
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={value === option.value}
              disabled={option.disabled}
              onChange={() => onChange(option.value)}
              className="sr-only"
            />
            {option.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** Something that failed: what happened and what to do. Crimson, so it never reads as a correction. */
export function ErrorNote({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-[5px] bg-error-tint px-3 py-2.5">
      <p className="flex min-w-0 flex-1 basis-60 gap-2">
        <WarningIcon className="mt-0.5 text-error" />
        <span className="min-w-0">{children}</span>
      </p>
      {action}
    </div>
  );
}

export function Spinner() {
  return (
    <span
      className="inline-block h-3 w-3 shrink-0 animate-spin rounded-full border-[1.5px] border-line border-t-ink motion-reduce:border-t-line"
      aria-hidden="true"
    />
  );
}

export function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (listener) => {
      const list = window.matchMedia(query);
      list.addEventListener("change", listener);
      return () => list.removeEventListener("change", listener);
    },
    () => window.matchMedia(query).matches,
    () => true, // the exported HTML is the wide layout; CSS hides what a small screen lacks
  );
}

/** Renders again every `ms`, for times such as "in 12 min". */
export function useNow(ms: number): Date {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), ms);
    return () => clearInterval(timer);
  }, [ms]);
  return now;
}
