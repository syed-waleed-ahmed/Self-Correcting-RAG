// Structure of a model answer, for components/markdown.tsx. Kept free of JSX so the tests can
// run it directly with Node. Unknown markup stays as text: nothing here ever becomes HTML.

export type Block =
  | { kind: "paragraph"; text: string }
  | { kind: "heading"; text: string }
  | { kind: "bullets"; items: string[] }
  | { kind: "numbers"; start: number; items: string[] }
  | { kind: "code"; text: string }
  | { kind: "table"; header: string[]; rows: string[][] };

const BULLET = /^[-*+•]\s+/;
const NUMBER = /^(\d+)[.)]\s+/;
const HEADING = /^#{1,6}\s+/;
const FENCE = /^(```|~~~)/;
const TABLE_RULE = /^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$/;

/**
 * Splits an answer into paragraphs, headings, lists, tables and code. A list may follow a
 * lead-in line with no blank line between them ("It returns:\n* the answer\n* the score"), as
 * models often write it, so lists are found line by line, not only as whole blocks. A numbered
 * list keeps its first number: bullets under an item split it, and it has to go on counting.
 */
export function markdownBlocks(text: string): Block[] {
  const blocks: Block[] = [];
  const lines = text.replace(/\r/g, "").split("\n");
  let prose: string[] = [];
  let gap = true; // a blank line since the last block
  const flush = () => {
    if (prose.length) blocks.push({ kind: "paragraph", text: prose.join("\n") });
    prose = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    if (!line) {
      flush();
      gap = true;
      continue;
    }
    if (FENCE.test(line)) {
      flush();
      const code: string[] = [];
      while (++i < lines.length && !FENCE.test(lines[i]!.trim())) code.push(lines[i]!);
      blocks.push({ kind: "code", text: code.join("\n") });
      continue;
    }
    if (line.includes("|") && TABLE_RULE.test(lines[i + 1]?.trim() ?? "")) {
      flush();
      const header = cells(line);
      const rows: string[][] = [];
      i += 1;
      while (lines[i + 1]?.trim().includes("|")) {
        const row = cells(lines[++i]!.trim());
        rows.push(header.map((_, column) => row[column] ?? ""));
      }
      blocks.push({ kind: "table", header, rows });
      continue;
    }
    const number = NUMBER.exec(line);
    const last = blocks[blocks.length - 1];
    if (BULLET.test(line) || number) {
      flush();
      const kind = number ? "numbers" : "bullets";
      const item = line.replace(number ? NUMBER : BULLET, "");
      const list = blocks[blocks.length - 1];
      if (list && (list.kind === "numbers" || list.kind === "bullets") && list.kind === kind) list.items.push(item);
      else if (number) blocks.push({ kind: "numbers", start: Number(number[1]), items: [item] });
      else blocks.push({ kind: "bullets", items: [item] });
    } else if (HEADING.test(line)) {
      flush();
      blocks.push({ kind: "heading", text: line.replace(HEADING, "") });
    } else if (/^\s{2,}/.test(lines[i]!) && !gap && !prose.length && (last?.kind === "bullets" || last?.kind === "numbers")) {
      last.items[last.items.length - 1] += ` ${line}`; // an item that goes on, indented
    } else {
      prose.push(line);
    }
    gap = false;
  }
  flush();
  return blocks;
}

function cells(row: string): string[] {
  return row
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((cell) => cell.trim());
}

// --- text inside a block ---------------------------------------------------------------------

export interface Token {
  kind: "text" | "strong" | "em" | "code" | "cite";
  text: string;
  /** For "cite": the document's number. */
  number?: number;
  /** Part of a sentence that the self-check could not support. */
  flagged: boolean;
}

const INLINE = /(\*\*[^*\n]+\*\*|(?<![*\w])\*[^*\s][^*\n]*\*(?![*\w])|`[^`\n]+`|\[\d{1,3}\](?!\())/g;

function tokens(text: string): Token[] {
  return text
    .split(INLINE)
    .filter(Boolean)
    .map((part): Token => {
      const base = { text: part, flagged: false };
      if (/^\*\*[^*]+\*\*$/.test(part)) return { ...base, kind: "strong", text: part.slice(2, -2) };
      if (/^\*[^*]+\*$/.test(part)) return { ...base, kind: "em", text: part.slice(1, -1) };
      if (/^`[^`]+`$/.test(part)) return { ...base, kind: "code", text: part.slice(1, -1) };
      const cite = /^\[(\d+)\]$/.exec(part);
      if (cite) return { ...base, kind: "cite", number: Number(cite[1]) };
      return { ...base, kind: "text" };
    });
}

/** A block with its text split into tokens, in the order in which it is read. */
export type RichBlock =
  | { kind: "paragraph" | "heading"; text: Token[] }
  | { kind: "bullets"; items: Token[][] }
  | { kind: "numbers"; start: number; items: Token[][] }
  | { kind: "code"; text: string }
  | { kind: "table"; header: Token[][]; rows: Token[][][] };

/**
 * An answer ready to be shown. `unsupported` are the claims that the self-check rejected; the
 * sentence that makes each one is flagged. A claim is worded by the judge and may not be found:
 * so the flags only add to the list of those claims, and never replace it.
 */
export function richBlocks(text: string, unsupported: string[] = []): RichBlock[] {
  const lines: Token[][] = [];
  const line = (source: string): Token[] => {
    const at = lines.push(tokens(source)) - 1;
    return lines[at]!;
  };
  const blocks = markdownBlocks(text).map((block): RichBlock => {
    switch (block.kind) {
      case "paragraph":
      case "heading":
        return { kind: block.kind, text: line(block.text) };
      case "bullets":
        return { kind: "bullets", items: block.items.map(line) };
      case "numbers":
        return { kind: "numbers", start: block.start, items: block.items.map(line) };
      case "table":
        return { kind: "table", header: block.header.map(line), rows: block.rows.map((row) => row.map(line)) };
      case "code":
        return block;
    }
  });
  flagSentences(lines, unsupported);
  return blocks;
}

const MIN_OVERLAP = 0.6;

function flagSentences(lines: Token[][], claims: string[]): void {
  if (claims.length === 0) return;
  const sentences = lines.flatMap((line, at) =>
    sentenceRanges(line.map((token) => token.text).join("")).map(([start, end]) => ({ at, start, end })),
  );
  const words = sentences.map(({ at, start, end }) =>
    wordsOf(lines[at]!.map((token) => token.text).join("").slice(start, end)),
  );
  const flagged = new Set<number>();
  for (const claim of claims) {
    const wanted = wordsOf(claim);
    if (wanted.size === 0) continue;
    let best = -1;
    let most = MIN_OVERLAP;
    words.forEach((found, i) => {
      const overlap = [...wanted].filter((word) => found.has(word)).length / wanted.size;
      if (overlap > most || (overlap === most && best === -1)) [best, most] = [i, overlap];
    });
    if (best !== -1) flagged.add(best);
  }
  for (const i of flagged) {
    const { at, start, end } = sentences[i]!;
    const line = lines[at]!;
    line.splice(0, line.length, ...flagRange(line, start, end));
  }
}

/**
 * The tokens of a line, each with the punctuation that has to stay on its line. A citation is
 * shown as a button, and a browser may break a line behind one: a full stop would start the next.
 */
export function withPunctuation(line: Token[]): { token: Token; after: string }[] {
  let taken = 0;
  return line.flatMap((token, i) => {
    const text = token.text.slice(taken);
    taken = 0;
    const next = line[i + 1];
    const after = token.kind === "cite" && next?.kind === "text" ? (/^[.,;:!?)\]]+/.exec(next.text)?.[0] ?? "") : "";
    taken = after.length;
    return text ? [{ token: { ...token, text }, after }] : [];
  });
}

/** The same tokens, cut at `start` and `end`, with those in between flagged. */
function flagRange(line: Token[], start: number, end: number): Token[] {
  let offset = 0;
  return line.flatMap((token) => {
    const from = offset;
    offset += token.text.length;
    const cuts = [0, start - from, end - from, token.text.length].map((n) => Math.min(Math.max(n, 0), token.text.length));
    return [0, 1, 2].flatMap((part) => {
      const text = token.text.slice(cuts[part], cuts[part + 1]);
      return text ? [{ ...token, text, flagged: token.flagged || part === 1 }] : [];
    });
  });
}

/** [start, end) of each sentence, without the space behind it. */
function sentenceRanges(text: string): [number, number][] {
  const starts =
    typeof Intl !== "undefined" && "Segmenter" in Intl
      ? [...new Intl.Segmenter(undefined, { granularity: "sentence" }).segment(text)].map((s) => s.index)
      : [0, ...[...text.matchAll(/[.!?]\s+/g)].map((match) => match.index + match[0].length)];
  return starts
    .map((start, i): [number, number] => [start, start + text.slice(start, starts[i + 1] ?? text.length).trimEnd().length])
    .filter(([start, end]) => end > start);
}

function wordsOf(text: string): Set<string> {
  return new Set(
    text
      .replace(/\[\d+\]/g, " ")
      .toLowerCase()
      .split(/[^\p{L}\p{N}]+/u)
      .filter((word) => word.length > 2 || /\p{N}/u.test(word)),
  );
}
