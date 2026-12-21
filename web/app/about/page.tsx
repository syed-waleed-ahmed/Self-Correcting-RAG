import type { Metadata } from "next";
import { LoopGlyph, Section, buttonClass } from "@/components/ui";

export const metadata: Metadata = {
  title: "How it works",
  description: "SCRAG's pipeline, measured retrieval quality, free-tier deployment and privacy.",
};

const REPO = "https://github.com/syed-waleed-ahmed/Self-Correcting-RAG";

const STAGES = [
  {
    name: "Hybrid retrieval",
    text: "BM25 keyword ranking and dense embeddings (all-MiniLM-L6-v2 via ONNX) are fused with Reciprocal Rank Fusion, so exact identifiers and paraphrases are both found.",
  },
  {
    name: "Guardrail",
    text: "An LLM scores every retrieved chunk for relevance and drops off-topic context before it can mislead the answer. If it rejects everything, raw retrieval is used.",
  },
  {
    name: "Generate",
    text: "The generator answers only from the kept context.",
  },
  {
    name: "Evaluate and self-correct",
    text: "An evaluator grades how well the answer is supported. Below the threshold, its critique goes back to the generator for another attempt; the best-scoring attempt is returned.",
  },
];

// Measured 2026-11-10 on the 60-question golden set (docs/evaluation.md).
const RESULTS = [
  { k: 5, mode: "dense", recall: "0.967", hit: "0.983", mrr: "0.943", ndcg: "0.939" },
  { k: 5, mode: "hybrid", recall: "0.992", hit: "1.000", mrr: "0.966", ndcg: "0.965" },
];

const prose = "max-w-[44rem] leading-relaxed";

export default function AboutPage() {
  return (
    <div className="space-y-12">
      <div className="space-y-5">
        <h1 className="text-[1.375rem] font-bold tracking-[-0.015em]">How it works</h1>

        <Section title="The pipeline">
          {/* The self-correction loop, drawn from the last stage back to the generator (wide screens only). */}
          <div className="hidden lg:grid lg:grid-cols-4 lg:gap-x-8" aria-hidden="true">
            <div className="col-span-2 col-start-3 mb-2">
              <p className="mb-1.5 text-center text-sm text-pencil">Below the threshold, the critique goes back</p>
              <div className="relative mx-[25%] h-5 rounded-t-[10px] border-x-[1.5px] border-t-[1.5px] border-mark">
                <svg viewBox="0 0 10 8" className="absolute -bottom-1.5 -left-[5.5px] h-2 w-2.5 text-mark">
                  <path d="M0 0h10L5 8z" fill="currentColor" />
                </svg>
              </div>
            </div>
          </div>
          <ol className="grid gap-x-8 gap-y-6 sm:grid-cols-2 lg:grid-cols-4">
            {STAGES.map((stage, i) => {
              const loop = i === STAGES.length - 1;
              return (
                <li key={stage.name} className={`border-t-2 pt-3 ${loop ? "border-mark" : "border-ink"}`}>
                  <p className={`flex gap-2 font-semibold ${loop ? "text-pencil" : ""}`}>
                    <span className="text-muted">{i + 1}</span>
                    <span>
                      {stage.name}
                      {loop && <LoopGlyph className="ml-1.5 inline-block align-[-2px] lg:hidden" />}
                    </span>
                  </p>
                  <p className="mt-1.5 text-[0.9375rem] leading-relaxed text-muted">{stage.text}</p>
                </li>
              );
            })}
          </ol>
          <p className={`mt-6 ${prose}`}>
            The <span className="font-semibold">Agent</span> tab adds a bounded planner: it picks tools (document search, a
            safe calculator, read-only SQL over a catalog of the knowledge base), runs them in parallel, writes an answer
            that cites its evidence, and verifies it, within hard limits on steps, LLM calls and time.
          </p>
        </Section>
      </div>

      <Section title="Measured retrieval quality">
        <p className={`mb-4 ${prose}`}>
          60 labelled questions over the 16 sample documents, at k = 5. Every number was measured (2026-11-10) and can
          be reproduced with <code className="rounded-[3px] bg-sheet px-1 py-0.5 font-mono text-[0.875rem]">scrag eval</code>.
        </p>
        <div className="max-w-[44rem] overflow-x-auto" tabIndex={0} role="region" aria-label="Retrieval quality table">
          <table className="w-full min-w-[20rem] border-b border-rule text-left text-sm sm:text-[0.9375rem]">
            <thead>
              <tr className="border-b border-ink">
                <th scope="col" className="py-2 pr-3 sm:pr-4 font-semibold">Retrieval</th>
                <th scope="col" className="py-2 pr-3 sm:pr-4 text-right font-semibold">Recall@5</th>
                <th scope="col" className="py-2 pr-3 sm:pr-4 text-right font-semibold">Hit@5</th>
                <th scope="col" className="py-2 pr-3 sm:pr-4 text-right font-semibold">MRR</th>
                <th scope="col" className="py-2 text-right font-semibold">nDCG@5</th>
              </tr>
            </thead>
            <tbody>
              {RESULTS.map((row) => (
                <tr key={row.mode} className={`border-t border-rule ${row.mode === "hybrid" ? "font-semibold" : "text-muted"}`}>
                  <th scope="row" className="py-2 pr-3 sm:pr-4 font-[inherit]">
                    {row.mode === "hybrid" ? "Hybrid (default)" : "Dense only"}
                  </th>
                  <td className="py-2 pr-3 sm:pr-4 text-right">{row.recall}</td>
                  <td className="py-2 pr-3 sm:pr-4 text-right">{row.hit}</td>
                  <td className="py-2 pr-3 sm:pr-4 text-right">{row.mrr}</td>
                  <td className="py-2 text-right">{row.ndcg}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 max-w-[44rem] text-[0.9375rem] leading-relaxed text-muted">
          Hybrid search helps most on questions with exact terms (lexical MRR from 0.883 to 0.938) at the same latency
          (under 3 ms). Two hard questions stay in the set as known weak spots.{" "}
          <a href={`${REPO}/blob/main/docs/evaluation.md`} className={buttonClass.link}>
            Methodology and full results
          </a>
        </p>
      </Section>

      <Section title="What the comparison showed">
        <ul className={`list-disc space-y-2 pl-5 ${prose}`}>
          <li>
            On 8 answerable questions, a single hybrid generation, the self-correcting pipeline and the agent all
            scored perfectly. Self-correction used about 2.6 times the tokens without changing an outcome on this clean
            corpus.
          </li>
          <li>
            Every wrong answer we measured came from a missed chunk, so retrieval depth mattered more: raising the
            demo&apos;s top-k from 3 to 5 let hybrid search answer the two hardest questions.
          </li>
          <li>
            Asked 4 questions the documents can&apos;t answer, including ones the model knows from training, the
            system declined every time instead of hallucinating.
          </li>
        </ul>
        <p className="mt-4 max-w-[44rem] text-[0.9375rem] leading-relaxed text-muted">
          Small samples (indicative), measured 2026-11-10 with one LLM judge plus keyword checks.{" "}
          <a href={`${REPO}/blob/main/docs/evaluation.md`} className={buttonClass.link}>
            Full results and caveats
          </a>
        </p>
      </Section>

      <div className="grid gap-x-12 gap-y-12 lg:grid-cols-2">
        <Section title="Runs on free tiers">
          <ul className="list-disc space-y-2 pl-5 leading-relaxed">
            <li>API: FastAPI in Docker on Render Free (512 MB, sleeps when idle; the first request wakes it).</li>
            <li>Database: Neon Free Postgres with pgvector, for sessions, uploads, history and jobs.</li>
            <li>Web UI: a static export on a CDN. No secrets in the browser.</li>
            <li>
              LLM: Groq&apos;s free tier, protected by per-visitor rate limits and a daily budget, with a second
              free model as a fallback if the first is rate limited or retired.
            </li>
          </ul>
        </Section>
        <Section title="Privacy and limits">
          <ul className="list-disc space-y-2 pl-5 leading-relaxed">
            <li>No accounts and no tracking cookies. A session is an anonymous token kept in your browser.</li>
            <li>
              To share the daily AI budget fairly, a keyed hash of your IP address (never the address itself) is
              kept with today&apos;s count and deleted after a day.
            </li>
            <li>Sessions, uploads and history are deleted after 24 hours, or at once with “Delete all my data”.</li>
            <li>Only extracted text is stored, and other sessions can never read it.</li>
            <li>Questions and document text are sent to the LLM provider: don&apos;t use personal data.</li>
          </ul>
        </Section>
      </div>

      <p className="leading-relaxed">
        Source code, architecture decisions and the roadmap are on{" "}
        <a href={REPO} className={buttonClass.link}>
          GitHub
        </a>{" "}
        (MIT licensed).
      </p>
    </div>
  );
}
