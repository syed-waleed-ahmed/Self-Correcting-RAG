// Block structure of a model answer, for components/markdown.tsx. Kept free of JSX so the
// tests can run it directly with Node.

export type Block =
  | { kind: "paragraph"; text: string }
  | { kind: "heading"; text: string }
  | { kind: "bullets"; items: string[] }
  | { kind: "numbers"; start: number; items: string[] };

const BULLET = /^[-*]\s+/;
const NUMBER = /^(\d+)[.)]\s+/;
const HEADING = /^#{1,6}\s+/;

/**
 * Splits an answer into paragraphs, headings and lists. A list may follow a lead-in line
 * with no blank line between them ("It returns:\n* the answer\n* the score"), as models
 * often write it, so lists are found line by line, not only as whole blocks. A numbered
 * list keeps its first number: bullets under an item split it, and it has to go on counting.
 */
export function markdownBlocks(text: string): Block[] {
  const blocks: Block[] = [];
  for (const chunk of text.split(/\n{2,}/)) {
    const lines = chunk
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean);
    let prose: string[] = [];
    const flush = () => {
      if (prose.length) blocks.push({ kind: "paragraph", text: prose.join("\n") });
      prose = [];
    };
    for (const line of lines) {
      const number = NUMBER.exec(line);
      const kind = BULLET.test(line) ? "bullets" : number ? "numbers" : null;
      if (kind) {
        flush();
        const item = line.replace(kind === "bullets" ? BULLET : NUMBER, "");
        const last = blocks[blocks.length - 1];
        if (last && last.kind === kind) last.items.push(item);
        else if (number) blocks.push({ kind: "numbers", start: Number(number[1]), items: [item] });
        else blocks.push({ kind: "bullets", items: [item] });
      } else if (HEADING.test(line)) {
        flush();
        blocks.push({ kind: "heading", text: line.replace(HEADING, "") });
      } else {
        prose.push(line);
      }
    }
    flush();
  }
  return blocks;
}
