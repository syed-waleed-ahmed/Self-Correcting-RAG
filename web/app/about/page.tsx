import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";
import { buttonClass } from "@/components/classes";
import { API_BASE } from "@/lib/api";

export const metadata: Metadata = {
  title: "About",
  description: "How SCRAG answers and checks itself, its measured retrieval quality, limits and privacy.",
};

const REPO = "https://github.com/syed-waleed-ahmed/Self-Correcting-RAG";

const STEPS = [
  {
    name: "Search",
    text: "Documents are split into passages of at most 256 tokens, which is all that the embedding model (all-MiniLM-L6-v2) reads. Keyword search (BM25) and embeddings each rank them, and reciprocal rank fusion combines the two lists.",
  },
  {
    name: "Relevance check",
    text: "A language model scores each passage and says whether they are enough for an answer. Irrelevant ones are left out. What is missing is searched for once more, with other words and one search for each thing.",
  },
  {
    name: "Answer",
    text: "The answer is written from the kept passages only, with the number of a passage at each statement. If no passage is relevant, it says that the documents don't cover the question.",
  },
  {
    name: "Claims check",
    text: "Another model lists every claim of the answer and the passages that support it. If the answer leaves out something the question asks for, the documents are searched again for that. A single claim without support is enough to send the answer back for a second draft. The better draft is returned.",
  },
];

// docs/evaluation.md: 60 questions of data/eval/golden.jsonl, k = 5, 2026-12-28.
const RESULTS = [
  { mode: "Embeddings only", values: ["0.992", "1.000", "0.950", "0.954"] },
  { mode: "Combined (used here)", values: ["0.992", "1.000", "0.969", "0.967"] },
];

export default function AboutPage() {
  return (
    <div className="min-h-dvh bg-sheet">
      <header className="border-b border-rule bg-desk">
        <div className="mx-auto flex h-14 max-w-[46rem] items-center justify-between px-4 sm:px-6">
          <span className="text-lg font-extrabold tracking-[-0.03em]">SCRAG</span>
          <Link href="/" className={buttonClass.secondary}>
            Back to the workspace
          </Link>
        </div>
      </header>
      <main className="mx-auto max-w-[46rem] space-y-10 px-4 py-10 text-[0.9375rem] leading-relaxed sm:px-6">
        <div>
          <h1 className="text-[1.375rem] font-bold leading-tight tracking-[-0.015em]">About SCRAG</h1>
          <p className="mt-3">
            SCRAG (Self-Correcting Retrieval-Augmented Generation) answers questions from a set of documents and checks
            each answer against them. It is an open source project by{" "}
            <a href="https://github.com/syed-waleed-ahmed" className={buttonClass.link}>
              Syed Waleed Ahmed
            </a>
            .
          </p>
        </div>

        <Section title="How an answer is made">
          <ol>
            {STEPS.map((step, i) => (
              <li key={step.name} className="grid gap-x-4 border-t border-rule py-3 sm:grid-cols-[10rem_minmax(0,1fr)]">
                <p className="font-semibold">
                  <span className="mr-2 font-normal tabular-nums text-muted">{i + 1}</span>
                  {step.name}
                </p>
                <p>{step.text}</p>
              </li>
            ))}
          </ol>
          <p className="mt-3">
            An ordinary question takes three calls to a language model: one each for the relevance check, the answer and
            the claims check. A second search or draft adds to that.
          </p>
          <p className="mt-3">
            The agent works differently: it plans up to four steps with a few tools (document search, a calculator and
            read-only queries of the document catalog), runs them, and writes an answer that is checked in the same way.
          </p>
        </Section>

        <Section title="Measured search quality">
          <p>60 labelled questions about the 16 sample documents, five passages each, measured on 28 December 2026.</p>
          <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Search quality">
            <table className="w-full min-w-[26rem] border-b border-rule text-left">
              <thead>
                <tr className="border-b border-ink">
                  {["Search", "Recall@5", "Hit@5", "MRR", "nDCG@5"].map((name, i) => (
                    <th key={name} scope="col" className={`py-1.5 font-semibold ${i > 0 ? "pl-4 text-right" : ""}`}>
                      {name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {RESULTS.map((row) => (
                  <tr key={row.mode} className="border-t border-rule">
                    <th scope="row" className="py-1.5 font-normal">
                      {row.mode}
                    </th>
                    {row.values.map((value, i) => (
                      <td key={i} className="py-1.5 pl-4 text-right tabular-nums">
                        {value}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3">
            Both find a relevant document for every question. The combined search ranks it higher on two of them, which is
            too few to prove an advantage. The{" "}
            <a href={`${REPO}/blob/main/docs/evaluation.md`} className={buttonClass.link}>
              evaluation page
            </a>{" "}
            has the method, the answer quality and the known weak spots.
          </p>
        </Section>

        <Section title="What the check can't do">
          <p>
            The claims are judged by a language model, which can overlook a mistake or doubt a correct statement. A
            supported claim means that the model found it in a passage, not that it is true. The passages are one click
            away for that reason.
          </p>
        </Section>

        <Section title="Privacy and limits">
          <ul className="list-disc space-y-1.5 pl-5">
            <li>There are no accounts and no tracking cookies. A session is a random token kept in your browser.</li>
            <li>Uploads and conversations are deleted after 24 hours, or at once with “Delete all my data”.</li>
            <li>Only the text of an upload is stored. Other sessions can&apos;t read it.</li>
            <li>
              Questions and passages are sent to the model provider, Groq. Don&apos;t use personal or confidential data.
            </li>
            <li>
              The demo runs on free hosting, so live runs are limited per day. To share them fairly, a keyed hash of
              your IP address is stored with the day&apos;s count and deleted after a day.
            </li>
            <li>After 15 minutes without visitors the server sleeps. Waking it takes about a minute.</li>
          </ul>
        </Section>

        <p className="flex flex-wrap gap-x-5 border-t border-rule pt-4">
          <a href={REPO} className={buttonClass.link}>
            Source code (MIT)
          </a>
          <a href={`${API_BASE}/docs`} className={buttonClass.link}>
            API reference
          </a>
          <a href={`${REPO}/tree/main/docs/decisions`} className={buttonClass.link}>
            Design decisions
          </a>
        </p>
      </main>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="mb-2 text-base font-semibold">{title}</h2>
      {children}
    </section>
  );
}
