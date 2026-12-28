// Answers and conversations as Markdown, to keep or to paste elsewhere.
import { answerOf, verdictText, type Answer } from "./answers.ts";
import { SCOPE_NAME, formatDateTime } from "./format.ts";
import type { Thread, Turn } from "./threads.ts";

/** What "Copy" copies: the answer, with the documents that its [n] stand for. */
export function answerForClipboard(answer: Answer): string {
  const cited = answer.passages.filter((passage) => answer.cited.includes(passage.number));
  if (cited.length === 0) return answer.text;
  return `${answer.text}\n\n${cited.map((passage) => `[${passage.number}] ${passage.source}`).join("\n")}`;
}

export function turnToMarkdown(turn: Turn): string {
  const parts = [`## ${turn.question.replace(/\s+/g, " ").trim()}`];
  const standalone = turn.query?.standalone_question ?? turn.agent?.standalone_question;
  const facts = [SCOPE_NAME[turn.scope], turn.mode === "agent" ? "agent run" : "", formatDateTime(turn.askedAt)];
  parts.push(`${facts.filter(Boolean).join(", ")}${standalone ? `. Understood as: ${standalone}` : ""}`);

  const answer = answerOf(turn);
  if (answer) {
    parts.push(answer.text);
    const unsupported = answer.claims.filter((claim) => !claim.supported);
    parts.push(
      `**Self-check:** ${verdictText(answer.verdict)}.` +
        (answer.judge ? ` Judged by ${answer.judge}; a language model can be wrong.` : ""),
    );
    if (unsupported.length) {
      parts.push(`Not supported by the documents:\n\n${unsupported.map((claim) => `- ${claim.text}`).join("\n")}`);
    }
    if (answer.passages.length) {
      parts.push(
        `**Sources**\n\n${answer.passages
          .map((p) => `[${p.number}] ${p.source}\n\n${quote(p.text)}`)
          .join("\n\n")}`,
      );
    }
  } else if (turn.search) {
    parts.push(
      turn.search.chunks.length
        ? turn.search.chunks.map((chunk, i) => `${i + 1}. ${chunk.source}\n\n${quote(chunk.text)}`).join("\n\n")
        : "No passage was found.",
    );
  } else {
    parts.push(turn.agent?.error ?? turn.error?.message ?? "No answer.");
  }
  return parts.join("\n\n");
}

export function threadToMarkdown(thread: Thread): string {
  return `# ${thread.title}\n\n${thread.turns.map(turnToMarkdown).join("\n\n")}\n`;
}

function quote(text: string): string {
  return text
    .trim()
    .split("\n")
    .map((line) => `> ${line}`.trimEnd())
    .join("\n");
}

/** A file name from a title: "What is BM25?" becomes "what-is-bm25.md". */
export function markdownFilename(title: string): string {
  const name = title
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
  return `${name || "answer"}.md`;
}
