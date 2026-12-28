// Passages and whole documents as text to read: where a passage is in its document, and how
// their lines are laid out.

/** [start, end) of `passage` in `content`, or null. Differences in white space don't matter. */
export function findPassage(content: string, passage: string): [number, number] | null {
  const text = passage.trim();
  if (!text) return null;
  const exact = content.indexOf(text);
  if (exact !== -1) return [exact, exact + text.length];
  // Passages recorded before 0.8.0 have their paragraphs joined with single spaces.
  const [where, positions] = squeeze(content);
  const wanted = squeeze(text)[0];
  const at = where.indexOf(wanted);
  return at === -1 ? null : [positions[at]!, positions[at + wanted.length - 1]! + 1];
}

/** `text` without white space, and where each of its characters was. */
function squeeze(text: string): [string, number[]] {
  let squeezed = "";
  const positions: number[] = [];
  for (let i = 0; i < text.length; i++) {
    if (/\s/.test(text[i]!)) continue;
    squeezed += text[i];
    positions.push(i);
  }
  return [squeezed, positions];
}

export interface TextLine {
  kind: "text" | "heading" | "item" | "blank";
  parts: { text: string; marked: boolean }[];
}

const MARKER = /^\s*([-*+•|>]|\d+[.)]\s|#{1,6}\s|```)/;
const WRAPPED_AT = 45; // a line this long may continue on the next one

/**
 * The lines of a text file or passage, with the range [start, end) marked. Files that wrap
 * their lines at some width would be ragged in a narrow panel, so such lines are joined. A
 * passage can begin at the end of a line: the next one, in lower case, then continues it.
 * In CSV and JSON (`wrapped` false) each line is a row and stays one.
 */
export function layoutText(text: string, range: [number, number] | null = null, wrapped = true): TextLine[] {
  const [start, end] = range ?? [0, 0];
  const lines: TextLine[] = [];
  let offset = 0;
  let previous = "";
  for (const raw of text.split("\n")) {
    const parts = [
      { text: raw.slice(0, Math.max(0, start - offset)), marked: false },
      { text: raw.slice(Math.max(0, start - offset), Math.max(0, end - offset)), marked: true },
      { text: raw.slice(Math.max(0, start - offset, end - offset)), marked: false },
    ].filter((part) => part.text !== "");
    offset += raw.length + 1;
    const last = lines[lines.length - 1];
    if (!raw.trim()) {
      if (last && last.kind !== "blank") lines.push({ kind: "blank", parts: [] });
    } else if (
      wrapped &&
      last &&
      (last.kind === "text" || last.kind === "item") &&
      (previous.trimEnd().length >= WRAPPED_AT ||
        (lines.length === 1 && last.kind === "text" && /^\p{Ll}/u.test(raw))) &&
      !MARKER.test(raw)
    ) {
      // The space in place of the line break belongs to the mark if both sides do.
      const marked = Boolean(last.parts[last.parts.length - 1]?.marked && parts[0]?.marked);
      last.parts.push({ text: " ", marked }, ...parts);
    } else {
      const heading = /^#{1,6}\s+/.exec(raw);
      if (heading && parts[0]) parts[0].text = parts[0].text.slice(heading[0].length);
      lines.push({ kind: heading ? "heading" : MARKER.test(raw) ? "item" : "text", parts });
    }
    previous = raw;
  }
  if (lines[lines.length - 1]?.kind === "blank") lines.pop();
  return lines.map((line) => ({ ...line, parts: merge(line.parts) }));
}

function merge(parts: TextLine["parts"]): TextLine["parts"] {
  const merged: TextLine["parts"] = [];
  for (const part of parts) {
    const last = merged[merged.length - 1];
    if (last && last.marked === part.marked) last.text += part.text;
    else if (part.text) merged.push({ ...part });
  }
  return merged;
}

/** Whether a document of this name wraps its lines like prose. */
export function isProse(filename: string): boolean {
  return !/\.(csv|json)$/i.test(filename);
}

/** The start of a passage in one line, for a preview. */
export function excerpt(text: string, chars: number): string {
  const line = text.replace(/^#{1,6}\s+(.*?)[.:]?\s*$/gm, "$1.").split(/\s+/).filter(Boolean).join(" ");
  if (line.length <= chars) return line;
  const cut = line.slice(0, chars);
  return `${cut.slice(0, Math.max(cut.lastIndexOf(" "), chars - 20)).trimEnd()}…`;
}
