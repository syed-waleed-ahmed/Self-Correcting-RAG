"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { useApp, type Connection } from "@/app/providers";
import { API_BASE } from "@/lib/api";
import { ErrorNote, buttonClass } from "./ui";

const REPO_URL = "https://github.com/syed-waleed-ahmed/Self-Correcting-RAG";

const NAV = [
  { href: "/", label: "Ask" },
  { href: "/documents/", label: "My documents" },
  { href: "/agent/", label: "Agent" },
  { href: "/about/", label: "How it works" },
];

function normalize(path: string): string {
  return path.replace(/\/+$/, "") || "/";
}

export function Shell({ children }: { children: ReactNode }) {
  const { connection, demo } = useApp();
  const pathname = normalize(usePathname() ?? "/");
  const budget = demo?.budget;
  const exhausted = budget ? budget.remaining === 0 || budget.client_remaining === 0 : false;

  return (
    <div className="mx-auto flex min-h-screen max-w-[64rem] flex-col px-4 pb-8 pt-7 sm:px-6 sm:pt-10">
      <header className="flex flex-wrap items-end justify-between gap-x-10 gap-y-4">
        <div className="max-w-xl">
          <Link href="/" className="text-[2rem] font-extrabold leading-none tracking-[-0.035em]">
            SCRAG
          </Link>
          <p className="mt-2.5 text-[0.9375rem] leading-relaxed text-muted">
            Self-correcting retrieval-augmented generation: hybrid search, an LLM guardrail that filters
            context, and answers that are graded and corrected by an evaluator.
          </p>
        </div>
        <ul aria-label="Service status" className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-sm text-muted">
          <li>
            <ConnectionState connection={connection} />
          </li>
          {demo && <li className="text-ink">{demo.model}</li>}
          {budget && (
            <li
              className={exhausted ? "rounded-[3px] bg-notice-tint px-2 py-0.5 text-notice" : ""}
              title="Live AI runs left today across all visitors (free-tier budget), and your own share of them"
            >
              <span className="font-semibold text-ink">
                {budget.remaining} of {budget.limit}
              </span>{" "}
              live runs left today
              {budget.client_remaining !== undefined && (
                <>
                  , {budget.client_remaining} for you
                </>
              )}
            </li>
          )}
          <li>
            <a href={REPO_URL} className={buttonClass.link}>
              GitHub
            </a>
          </li>
        </ul>
      </header>

      <nav aria-label="Main" className="mt-7 flex gap-x-6 overflow-x-auto border-b border-rule">
        {NAV.map((item) => {
          const active = normalize(item.href) === pathname;
          return (
            <Link
              key={item.href}
              href={item.href}
              aria-current={active ? "page" : undefined}
              className={`-mb-px shrink-0 border-b-2 py-2.5 text-[0.9375rem] ${
                active ? "border-ink font-semibold text-ink" : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {item.label}
            </Link>
          );
        })}
      </nav>

      <div className="mt-7 space-y-7">
        {connection === "waking" && (
          <Banner tone="notice">
            Waking the server. The free hosting tier sleeps after 15 minutes without visitors; the first request
            takes up to a minute.
          </Banner>
        )}
        {connection === "offline" && (
          <Banner tone="error">
            The API at <span className="font-mono text-[0.875rem]">{API_BASE}</span> is not responding. Please try
            again later.
          </Banner>
        )}
        <main className="flex-1">{children}</main>
      </div>

      <footer className="mt-auto pt-14">
        <div className="border-t border-rule pt-5 text-sm leading-relaxed text-muted">
          <p className="max-w-4xl">
            Questions, uploads and answers are sent to the configured LLM provider (Groq). Do not enter personal
            data. Sessions and uploads are deleted after 24 hours. Live AI runs are limited per visitor and per day
            to stay within free tiers.
          </p>
          <p className="mt-2 flex flex-wrap gap-x-5">
            <a href={`${API_BASE}/docs`} className={buttonClass.link}>
              API docs
            </a>
            <a href={REPO_URL} className={buttonClass.link}>
              Source (MIT)
            </a>
          </p>
        </div>
      </footer>
    </div>
  );
}

export function Banner({ tone, children }: { tone: "notice" | "error" | "plain"; children: ReactNode }) {
  if (tone === "error") return <ErrorNote>{children}</ErrorNote>;
  const tones = {
    notice: "bg-notice-tint text-notice",
    plain: "border border-rule bg-sheet text-ink",
  };
  return (
    <div role="status" className={`rounded-[4px] px-4 py-3.5 text-[0.9375rem] ${tones[tone]}`}>
      {children}
    </div>
  );
}

function ConnectionState({ connection }: { connection: Connection }) {
  const label = { connecting: "Connecting…", waking: "Waking server…", online: "API online", offline: "API offline" }[
    connection
  ];
  const dot = {
    connecting: "border border-line",
    waking: "bg-notice animate-pulse",
    online: "bg-ink",
    offline: "bg-error",
  }[connection];
  return (
    <span className="inline-flex items-center gap-2">
      <span className={`h-2 w-2 rounded-full ${dot}`} aria-hidden="true" />
      {label}
    </span>
  );
}
