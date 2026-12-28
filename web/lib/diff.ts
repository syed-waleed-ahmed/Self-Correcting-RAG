// What changed between two drafts of an answer.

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
  const steps: { before: string; after: string }[] = []; // both sides of a word in common, one of any other
  for (let i = 0, j = 0; i < a.length || j < b.length; ) {
    if (i < a.length && j < b.length && same(i, j)) steps.push({ before: a[i++]!, after: b[j++]! });
    else if (i < a.length && (j === b.length || longest[i + 1]![j]! >= longest[i]![j + 1]!)) {
      steps.push({ before: a[i++]!, after: "" });
    } else steps.push({ before: "", after: b[j++]! });
  }
  return inPhrases(steps);
}

const MIN_SAME = 3; // words

/**
 * A word or two in common between two changes, such as "the", say nothing: they count as
 * changed too, so that whole phrases go and come instead of single words.
 */
function inPhrases(steps: { before: string; after: string }[]): Change[] {
  const changes: Change[] = [];
  let removed = "";
  let added = "";
  const flush = () => {
    if (removed) changes.push({ kind: "removed", text: removed });
    if (added) changes.push({ kind: "added", text: added });
    removed = added = "";
  };
  for (let i = 0; i < steps.length; ) {
    let end = i;
    while (end < steps.length && steps[end]!.before && steps[end]!.after) end++;
    const atEdge = i === 0 || end === steps.length;
    if (end > i && (atEdge || end - i >= MIN_SAME)) {
      flush();
      changes.push({ kind: "same", text: steps.slice(i, end).map((step) => step.after).join("") });
      i = end;
    } else {
      const to = Math.max(end, i + 1);
      for (; i < to; i++) {
        removed += steps[i]!.before;
        added += steps[i]!.after;
      }
    }
  }
  flush();
  return changes;
}
