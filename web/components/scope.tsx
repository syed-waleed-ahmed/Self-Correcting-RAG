"use client";

import Link from "next/link";
import type { Scope } from "@/lib/api";
import { Choice, buttonClass } from "./ui";

const OPTIONS: { value: Scope; label: string; needsSession: boolean }[] = [
  { value: "samples", label: "Sample docs", needsSession: false },
  { value: "session", label: "My documents", needsSession: true },
  { value: "all", label: "Both", needsSession: true },
];

/** Which documents to search. Uploaded documents need a session (and a server with sessions). */
export function ScopeSelector({
  value,
  onChange,
  hasSession,
  sessionsAvailable,
  disabled = false,
}: {
  value: Scope;
  onChange: (scope: Scope) => void;
  hasSession: boolean;
  sessionsAvailable: boolean;
  disabled?: boolean;
}) {
  return (
    <Choice
      label="Search"
      value={value}
      onChange={onChange}
      disabled={disabled}
      options={OPTIONS.map((option) => {
        const unavailable = option.needsSession && (!sessionsAvailable || !hasSession);
        return {
          value: option.value,
          label: option.label,
          unavailable,
          hint: unavailable ? "Upload documents first (My documents tab)" : undefined,
        };
      })}
      after={
        sessionsAvailable &&
        !hasSession && (
          <Link href="/documents/" className={buttonClass.link}>
            Upload your own documents
          </Link>
        )
      }
    />
  );
}
