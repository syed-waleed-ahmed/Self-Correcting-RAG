// Not in ui.tsx: a server component such as the About page gets nothing but components from a
// "use client" module.

// Fingers need 44 px, a mouse does not: the larger size is for phones and touch screens.
export const TOUCH = "max-md:min-h-11 pointer-coarse:min-h-11";

export const buttonClass = {
  primary: `inline-flex h-9 shrink-0 items-center justify-center gap-1.5 rounded-[5px] bg-ink px-4 font-semibold text-on-ink hover:opacity-85 disabled:cursor-not-allowed disabled:opacity-40 ${TOUCH}`,
  secondary: `inline-flex h-9 shrink-0 items-center justify-center gap-1.5 rounded-[5px] border border-line bg-sheet px-3 font-medium text-ink hover:border-ink disabled:cursor-not-allowed disabled:opacity-45 ${TOUCH}`,
  small: `inline-flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-[5px] border border-line bg-sheet px-2.5 font-medium text-ink hover:border-ink disabled:cursor-not-allowed disabled:opacity-45 ${TOUCH}`,
  danger: `inline-flex h-9 shrink-0 items-center justify-center rounded-[5px] border border-error px-3 font-medium text-error hover:bg-error-tint disabled:opacity-45 ${TOUCH}`,
  /** An action among others in a row: text that fills in when it is pointed at. */
  quiet: `inline-flex h-7 shrink-0 items-center gap-1.5 rounded-[5px] px-2 font-medium text-muted hover:bg-desk hover:text-ink disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:bg-transparent ${TOUCH}`,
  link: "text-ink underline decoration-line decoration-1 underline-offset-[3px] hover:decoration-ink disabled:cursor-not-allowed disabled:text-muted",
};
