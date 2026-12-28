// What the fake API answers. The passages are cut from the real sample documents, so that they
// can be found in them as in a real index.
import { readFileSync, readdirSync } from "node:fs";
import type { AgentRunResult, Attempt, ChunkView, Claim, QueryResponse, TraceEvent } from "../lib/types.ts";

const DOCS = new URL("../../data/docs/", import.meta.url);
export const SAMPLE_NAMES = readdirSync(DOCS).sort();
export const sampleText = (name: string) => readFileSync(new URL(name, DOCS), "utf8").replaceAll("\r\n", "\n");

/** The piece of a document from `start` up to and including `end`. */
function chunk(source: string, start: string, end: string, scores: [number, number, number]): ChunkView {
  const text = sampleText(source);
  const from = text.indexOf(start);
  const to = text.indexOf(end, from);
  if (from === -1 || to === -1) throw new Error(`${source} has no passage from "${start}" to "${end}"`);
  const [score, keyword_score, guardrail_score] = scores;
  return { source, text: text.slice(from, to + end.length), score, keyword_score, guardrail_score, fusion_score: 0.031 };
}

const RRF = chunk("hybrid-search-rrf.md", "# Hybrid search", "it ranked well there.", [0.71, 12.4, 1]);
const SCRAG_RRF = chunk("hybrid-search-rrf.md", "RRF needs no training", "can be inspected.", [0.64, 8.1, 0.9]);
const BM25 = chunk("bm25-keyword-search.md", "# BM25", "document length is ignored.", [0.68, 14.2, 1]);
const BM25_LIMITS = chunk("bm25-keyword-search.md", "BM25 has no notion", "either one alone.", [0.52, 6.7, 0.8]);
const JUDGE = chunk("llm-as-judge.md", "Judges are cheap", "than large ones.", [0.66, 9.3, 1]);
const JUDGE_CARE = chunk("llm-as-judge.md", "Good practice is", "knows what to fix.", [0.58, 5.2, 0.9]);
const FREE = chunk("free-tier-deployment.md", "The API runs on", "database is available.", [0.49, 7.3, 0.7]);
const UNRELATED = [
  chunk("doc3.txt", "The evaluator agent", "already produced.", [0.12, 0, 0]),
  chunk("free-tier-deployment.md", "# Deploying", "unlimited resources.", [0.1, 1.1, 0]),
  chunk("llm-as-judge.md", "Judge output must be", "answer quality.", [0.08, 0, 0.1]),
];

const yes = (text: string, ...documents: number[]): Claim => ({ text, supported: true, documents });
const no = (text: string): Claim => ({ text, supported: false, documents: [] });

function draft(number: number, answer: string, claims: Claim[], more: Partial<Attempt> = {}): Attempt {
  const cited = [...answer.matchAll(/\[(\d+)\]/g)].map((match) => Number(match[1]));
  return {
    number,
    answer,
    score: claims.length ? claims.filter((claim) => claim.supported).length / claims.length : null,
    explanation: "",
    evaluation_status: "ok",
    abstained: false,
    claims,
    missing: "",
    citations: [...new Set(cited)].sort(),
    judge_model: "openai/gpt-oss-120b",
    truncated: false,
    ...more,
  };
}

interface Script extends Partial<QueryResponse> {
  attempt_history: Attempt[];
}

function respond(query: string, script: Script): QueryResponse {
  const best = script.best_attempt ?? script.attempt_history.length;
  const attempt = script.attempt_history[best - 1]!;
  const passed = attempt.claims.every((claim) => claim.supported);
  return {
    query,
    answer: attempt.answer,
    evaluation_score: attempt.score,
    evaluation_explanation: attempt.explanation,
    evaluation_status: attempt.abstained ? "abstained" : passed ? "passed" : "below_threshold",
    attempts: script.attempt_history.length,
    best_attempt: best,
    used_chunks: [],
    rejected_chunks: [],
    searches: [{ query, reason: "question", found: 5, kept: script.used_chunks?.length ?? 0 }],
    guardrail_failed: false,
    standalone_question: null,
    cached: false,
    cached_at: null,
    cache_source: null,
    scope: "samples",
    conversation_id: null,
    history_saved: null,
    usage: {
      llm_calls: 1 + 2 * script.attempt_history.length,
      prompt_tokens: 3120,
      completion_tokens: 412,
      total_tokens: 3532,
      by_model: {
        "qwen/qwen3.8-27b": { calls: 2, prompt_tokens: 1980, completion_tokens: 236 },
        "openai/gpt-oss-120b": { calls: 1, prompt_tokens: 1140, completion_tokens: 176 },
      },
      estimated_cost_usd: null,
    },
    timings_ms: { retrieve: 38, guardrail: 612, generate: 1240, evaluate: 1480, total: 3372 },
    ...script,
  };
}

export const HYBRID = "How does hybrid search combine keyword and vector results?";
export const WHICH_CONSTANT = "Which constant does it use?";
export const WHICH_CONSTANT_ALONE = "Which constant does Reciprocal Rank Fusion use in SCRAG's hybrid search?";
export const JUDGES = "How reliable are language models as judges?";
export const UNSUPPORTED = "They agree with human graders in 90% of cases.";
export const WORLD_CUP = "Who won the 2022 World Cup?";
export const PRICE = "What does the demo cost per month?";
export const COMPARE = "Compare BM25 and vector search in a table";
export const NOTICE = "How long is the notice period?";

export const SAMPLE_QUESTIONS = [
  HYBRID,
  "What triggers self-correction, and what does the pipeline return?",
  "Why is a high evaluator score not proof that an answer is correct?",
  "How can prompt injection reach a RAG system, and how is it mitigated?",
  "What does the BM25 parameter k1 control?",
  "What does an API error response contain?",
];

const HYBRID_ANSWER =
  "Hybrid search runs a dense vector search and a keyword search for the same query and merges the two ranked lists with **Reciprocal Rank Fusion** [1]. " +
  "Only the ranks count, because cosine similarities and BM25 scores are on unrelated scales [1].\n\n" +
  "Each result gets 1 / (k + rank) from every list that contains it, and the sums decide the order [1]. " +
  "In SCRAG, each retriever contributes more candidates than are needed in the end, and the best fused passages go on to the relevance check [2].";

const TABLE = `| | BM25 | Vector search |
| --- | --- | --- |
| Compares | words of the query [1] | meaning, as embeddings [3] |
| Strong at | identifiers, error codes and other exact terms [2] | synonyms and paraphrases |
| Tuned with | \`k1\` and \`b\` [1] | the embedding model |

Because they fail in different ways, combining them usually beats either one alone [2]:

\`\`\`python
score = sum(1 / (k + rank[doc]) for rank in (bm25, dense))
\`\`\``;

/** The answer to a question, as POST /query gives it. */
export function answerTo(question: string, options: { cached: boolean; upload: { name: string; text: string } | null }): QueryResponse {
  const recorded = { cached: true, cached_at: "2026-12-20T09:30:00+00:00", cache_source: "sample" } as const;
  if (question === HYBRID) {
    return respond(question, {
      attempt_history: [
        draft(1, HYBRID_ANSWER, [
          yes("Hybrid search merges the ranked lists of a vector search and a keyword search with RRF.", 1),
          yes("Only ranks are used, because the raw scores are on unrelated scales.", 1),
          yes("Each result gets 1 / (k + rank) from every list that contains it.", 1),
          yes("The best fused passages are passed on to the guardrail.", 2),
        ]),
      ],
      used_chunks: [RRF, SCRAG_RRF, BM25_LIMITS],
      rejected_chunks: [UNRELATED[1]!, UNRELATED[2]!],
      ...(options.cached ? recorded : {}),
    });
  }
  if (question === WHICH_CONSTANT_ALONE) {
    return respond(question, {
      attempt_history: [
        draft(1, "SCRAG uses k = 60, the value of the original paper [1]. It was found by a grid search over the sample documents.", [
          yes("SCRAG uses k = 60, the value of the original paper.", 1, 2),
          no("It was found by a grid search over the sample documents."),
        ]),
        draft(2, "SCRAG uses k = 60 [2]. That is the common value, taken from the original RRF paper by Cormack, Clarke and Buettcher [1].", [
          yes("SCRAG uses k = 60.", 2),
          yes("The value comes from the original RRF paper by Cormack, Clarke and Buettcher.", 1),
        ]),
      ],
      used_chunks: [RRF, SCRAG_RRF],
      rejected_chunks: [UNRELATED[0]!],
      searches: [
        { query: WHICH_CONSTANT_ALONE, reason: "question", found: 5, kept: 1 },
        { query: "RRF constant k value SCRAG", reason: "insufficient", found: 2, kept: 1 },
      ],
    });
  }
  if (question === JUDGES) {
    const answer = `Judges are cheap and scale well, but they favour long answers and confident wording, and small models are less reliable than large ones [1]. ${UNSUPPORTED} Narrow questions, such as whether each claim is supported, make them more dependable [2].`;
    const claims = [
      yes("Judges favour long answers and confident wording, and small models are less reliable.", 1),
      no(UNSUPPORTED),
      yes("Narrow questions make judges more dependable.", 2),
    ];
    return respond(question, {
      attempt_history: [draft(1, answer, claims), draft(2, answer, claims)],
      best_attempt: 1,
      used_chunks: [JUDGE, JUDGE_CARE],
      rejected_chunks: [UNRELATED[1]!],
    });
  }
  if (question === PRICE) {
    return respond(question, {
      attempt_history: [
        draft(1, "The documents do not state a monthly price. The API runs on a free web service with 512 MB of memory [1]. Its database costs 25 EUR.", [
          yes("The API runs on a free web service with 512 MB of memory.", 1),
          no("Its database costs 25 EUR."),
        ], { abstained: true, score: null }),
      ],
      used_chunks: [FREE],
      rejected_chunks: [UNRELATED[0]!],
    });
  }
  if (question === COMPARE) {
    return respond(question, {
      attempt_history: [draft(1, TABLE, [yes("BM25 compares words and is tuned with k1 and b.", 1), yes("Combining them usually beats either one alone.", 2)])],
      used_chunks: [BM25, BM25_LIMITS, RRF],
    });
  }
  if (question === NOTICE && options.upload) {
    const { name, text } = options.upload;
    return respond(question, {
      attempt_history: [draft(1, "The notice period is three months to the end of a calendar month [1].", [yes("The notice period is three months to the end of a calendar month.", 1)])],
      used_chunks: [{ source: name, text, score: 0.6, fusion_score: 0.03, keyword_score: 4.2, guardrail_score: 1 }],
      scope: "session",
    });
  }
  return respond(question, {
    attempt_history: [draft(1, "The documents do not answer this question.", [], { abstained: true, explanation: "No passage is relevant." })],
    rejected_chunks: UNRELATED,
    searches: [
      { query: question, reason: "question", found: 3, kept: 0 },
      { query: "football world champion 2022", reason: "insufficient", found: 0, kept: 0 },
    ],
  });
}

// --- the agent --------------------------------------------------------------------------------
export const CALCULATION = "What RRF constant does hybrid retrieval use, and what is that constant multiplied by 3?";
export const REINDEX = "Re-index the documents";

const trace = (seq: number, stage: TraceEvent["stage"], name: string, detail: string, latency_ms: number, status = "ok"): TraceEvent => ({
  seq,
  stage,
  name,
  status,
  latency_ms,
  detail,
});

export function agentRun(task: string, approved: string[]): AgentRunResult {
  const base = {
    task,
    plan_source: "planner" as const,
    citations: [],
    verification: null,
    attempts: 0,
    best_attempt: 0,
    usage: { llm_calls: 1, llm_calls_made: 1, total_tokens: 640, by_model: {} },
    limits: { max_steps: 4, max_llm_calls: 6, timeout_s: 60 },
    error: null,
    standalone_question: null,
    conversation_id: null,
    history_saved: null,
  };
  if (task === REINDEX && !approved.includes("reindex_documents")) {
    const plan = [{ tool: "reindex_documents", input: {}, purpose: "Build the index from the documents again" }];
    return {
      ...base,
      status: "awaiting_approval",
      answer: null,
      plan,
      steps: [],
      pending_approval: plan,
      evidence: [],
      trace: [trace(1, "plan", "planner", "1 step(s)", 840), trace(2, "approval", "reindex_documents", "", 0, "waiting")],
    };
  }
  const plan = [
    { tool: "document_search", input: { query: "RRF constant k hybrid retrieval" }, purpose: "Find the constant that is used" },
    { tool: "calculator", input: { expression: "60 * 3" }, purpose: "Multiply it by 3" },
  ];
  const claims = [yes("Hybrid retrieval uses the RRF constant k = 60.", 1), yes("60 multiplied by 3 is 180.", 2)];
  return {
    ...base,
    status: "completed",
    answer: "Hybrid retrieval uses the RRF constant k = 60 [1]. Multiplied by 3, that is **180** [2].",
    plan,
    steps: [
      { index: 0, purpose: plan[0]!.purpose, call: { tool: "document_search", input: plan[0]!.input, status: "ok", output: [{}, {}], error: null, latency_ms: 41 } },
      { index: 1, purpose: plan[1]!.purpose, call: { tool: "calculator", input: plan[1]!.input, status: "ok", output: { result: 180 }, error: null, latency_ms: 1 } },
    ],
    pending_approval: [],
    evidence: [
      { source: SCRAG_RRF.source, text: SCRAG_RRF.text },
      { source: "tool:calculator", text: '{"expression": "60 * 3", "result": 180}' },
    ],
    citations: [1, 2],
    verification: { score: 1, explanation: "", status: "ok", passed: true, abstained: false, claims, missing: "", judge_model: "openai/gpt-oss-120b" },
    attempts: 1,
    best_attempt: 1,
    trace: [
      trace(1, "plan", "planner", "2 step(s)", 910),
      trace(2, "tool", "document_search", "", 41),
      trace(3, "tool", "calculator", "", 1),
      trace(4, "synthesize", "writer", "", 1130),
      trace(5, "verify", "verifier", "", 1390),
    ],
    usage: { llm_calls: 3, llm_calls_made: 3, prompt_tokens: 2210, completion_tokens: 334, total_tokens: 2544, by_model: {}, estimated_cost_usd: null },
  };
}
