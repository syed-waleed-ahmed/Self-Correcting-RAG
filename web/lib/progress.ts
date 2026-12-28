// The steps of a run in words, while it streams and afterwards.
import { formatMs, plural } from "./format.ts";
import type { ProgressEvent } from "./threads.ts";
import type { PipelineEvent, TraceEvent } from "./types.ts";

export interface Step {
  key: string;
  text: string;
  time: string | null;
  state: "running" | "done" | "failed";
  /** The self-check stepped in: a second search, a draft sent back, passages rejected. */
  correction: boolean;
}

const isTrace = (event: ProgressEvent): event is TraceEvent => "seq" in event;

export function runSteps(events: ProgressEvent[]): Step[] {
  const steps: Step[] = [];
  const put = (step: Partial<Step> & Pick<Step, "key" | "text">, ms?: number) => {
    const full: Step = { state: "done", correction: false, time: ms === undefined ? null : formatMs(ms), ...step };
    const at = steps.findIndex((s) => s.key === step.key);
    if (at === -1) steps.push(full);
    else steps[at] = full;
  };
  events.forEach((event, i) => (isTrace(event) ? putTrace(event, i, events, put) : putPipeline(event, events, put)));
  return steps;
}

type Put = (step: Partial<Step> & Pick<Step, "key" | "text">, ms?: number) => void;

function putPipeline(e: PipelineEvent, events: ProgressEvent[], put: Put): void {
  switch (e.stage) {
    case "cache":
      return put({ key: "cache", text: "Found a recorded answer" });
    case "rewrite":
      return put({ key: "rewrite", text: `Understood as “${e.query}”` }, e.ms);
    case "retrieve": {
      const found = plural(e.count ?? 0, "passage");
      const again = (e.search ?? 1) > 1;
      if (e.status === "error") {
        return put({
          key: `retrieve-${e.search ?? 1}`,
          text: "Another search failed; going on with the passages found before",
          state: "failed",
        });
      }
      const why = e.reason === "incomplete" ? "for what the draft left out" : "because the first results were not enough";
      return put(
        {
          key: `retrieve-${e.search ?? 1}`,
          text: again ? `Searched again ${why}: ${e.count ? `${found} more` : "nothing new"}` : `Found ${found}`,
          correction: again,
        },
        e.ms,
      );
    }
    case "guardrail": {
      const failed = e.status === "error" || e.status === "fallback";
      const kept = `${e.kept} of ${e.of} ${e.of === 1 ? "passage is" : "passages are"} relevant`;
      return put(
        {
          key: `guardrail-${e.search ?? 1}`,
          text: failed
            ? "The relevance check failed, so all passages are used"
            : `${kept}${e.sufficient === false && e.kept ? ", but not enough for an answer" : ""}`,
          state: failed ? "failed" : "done",
          correction: !failed && (e.kept === 0 || e.sufficient === false),
        },
        e.ms,
      );
    }
    case "generate": {
      const draft = e.attempt === 1 ? "an answer" : `draft ${e.attempt}`;
      return put(
        {
          key: `generate-${e.attempt}`,
          text: e.status === "started" ? `Writing ${draft}` : e.status === "error" ? "Writing failed" : `Wrote ${draft}`,
          state: e.status === "started" ? "running" : e.status === "error" ? "failed" : "done",
        },
        e.ms,
      );
    }
    case "evaluate": {
      const again = events.some((x) => !isTrace(x) && x.stage === "generate" && x.attempt === (e.attempt ?? 0) + 1);
      const claims =
        e.claims === undefined
          ? `Graded ${e.score?.toFixed(2) ?? "without a score"}`
          : `${e.supported} of ${plural(e.claims, "claim")} supported`;
      const failed = e.status !== "ok";
      return put(
        {
          key: `evaluate-${e.attempt}`,
          text: failed
            ? "The check of the claims failed"
            : `${e.abstained ? "The documents do not cover the question" : claims}${again ? "; sent back to be rewritten" : ""}`,
          state: failed ? "failed" : "done",
          correction: !failed && !e.abstained && (again || e.passed === false),
        },
        e.ms,
      );
    }
  }
}

const TOOL_FAILURE: Record<string, string> = {
  denied: "refused",
  needs_approval: "needs approval",
  invalid_input: "got input it could not use",
  timeout: "took too long",
  error: "failed",
};

function putTrace(e: TraceEvent, i: number, events: ProgressEvent[], put: Put): void {
  const key = `trace-${e.seq}`;
  const before = events.slice(0, i).filter(isTrace);
  const after = events.slice(i + 1).filter(isTrace);
  switch (e.stage) {
    case "plan": {
      const count = /^\d+/.exec(e.detail)?.[0];
      return put(
        {
          key,
          text:
            e.status === "fallback"
              ? "No usable plan, so it searches the documents once"
              : `Planned ${count ? plural(Number(count), "step") : "the steps"}`,
        },
        e.latency_ms,
      );
    }
    case "approval":
      return put({ key, text: `Waiting for approval of ${e.name.replaceAll(",", ", ")}` });
    case "tool":
      return put(
        {
          key,
          text: e.status === "ok" ? `Used ${toolName(e.name)}` : `${toolName(e.name, true)} ${TOOL_FAILURE[e.status] ?? "failed"}`,
          state: e.status === "ok" ? "done" : "failed",
        },
        e.latency_ms,
      );
    case "synthesize": {
      if (e.status !== "ok") return put({ key, text: "The language model is unavailable", state: "failed" });
      const draft = before.filter((x) => x.stage === "synthesize").length + 1;
      return put({ key, text: draft === 1 ? "Wrote an answer" : `Wrote draft ${draft}` }, e.latency_ms);
    }
    case "verify": {
      const again = after.some((x) => x.stage === "synthesize" && x.status === "ok");
      const failed = e.status !== "ok";
      return put(
        {
          key,
          text: failed ? "The check of the claims failed" : again ? "Not all claims are supported; sent back to be rewritten" : "Checked the claims",
          state: failed ? "failed" : "done",
          correction: again,
        },
        e.latency_ms,
      );
    }
    case "limit":
      return put({ key, text: "Stopped at a limit of steps, calls or time", state: "failed" });
  }
}

const TOOLS: Record<string, string> = {
  document_search: "document search",
  calculator: "the calculator",
  sql_query: "the document catalog",
  web_fetch: "a web page",
  reindex_documents: "re-indexing",
};

export function toolName(name: string, capital = false): string {
  const known = TOOLS[name] ?? name.replaceAll("_", " ");
  return capital ? known.charAt(0).toUpperCase() + known.slice(1) : known;
}

/** What a run is doing between two events, i.e. while no step says that it is running. */
export function nextStep(events: ProgressEvent[], mode: "auto" | "search" | "agent"): string {
  const last = events[events.length - 1];
  if (!last) return mode === "agent" ? "Planning" : "Searching the documents";
  if (isTrace(last)) {
    return { plan: "Using the tools", approval: "Waiting", tool: "Writing an answer", synthesize: "Checking the claims", verify: "Finishing", limit: "Finishing" }[
      last.stage
    ];
  }
  switch (last.stage) {
    case "rewrite":
      return mode === "agent" ? "Planning" : "Searching the documents";
    case "retrieve":
      if (last.status === "error") return last.reason === "incomplete" ? "Finishing" : "Writing an answer";
      return "Checking which passages are relevant";
    case "guardrail":
      return last.sufficient === false || last.kept === 0 ? "Searching again" : "Writing an answer";
    case "generate":
      return "Checking the claims";
    default:
      return "Finishing";
  }
}
