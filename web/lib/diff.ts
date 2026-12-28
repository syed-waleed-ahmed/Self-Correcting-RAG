// What changed between two drafts of an answer, word by word.

export interface Change {
  kind: "same" | "removed" | "added";
  text: string;
}

const MAX_WORDS = 1_500; // the comparison takes words × words steps

/** Each word keeps the space behind it, so that the pieces join to the original text. */
function words(text: string): string[] {
  return text.match(/\s*\S+\s*/g) ?? [];
}

export function diffWords(before: string, after: string): Change[] {
  const a = words(before);
  const b = words(after);
  if (a.length > MAX_WORDS || b.length > MAX_WORDS) {
    return before === after ? [{ kind: "same", text: after }] : [{ kind: "removed", text: before }, { kind: "added", text: after }];
  }
  const same = (i: number, j: number) => a[i]!.trim() === b[j]!.trim();
  // longest[i][j]: words in common of a from i on and b from j on.
  const longest = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      longest[i]![j] = same(i, j) ? longest[i + 1]![j + 1]! + 1 : Math.max(longest[i + 1]![j]!, longest[i]![j + 1]!);
    }
  }
  const changes: Change[] = [];
  const add = (kind: Change["kind"], text: string) => {
    const last = changes[changes.length - 1];
    if (last?.kind === kind) last.text += text;
    else changes.push({ kind, text });
  };
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && same(i, j)) {
      add("same", b[j]!);
      i += 1;
      j += 1;
    } else if (i < a.length && (j === b.length || longest[i + 1]![j]! >= longest[i]![j + 1]!)) {
      add("removed", a[i++]!);
    } else {
      add("added", b[j++]!);
    }
  }
  return changes;
}
