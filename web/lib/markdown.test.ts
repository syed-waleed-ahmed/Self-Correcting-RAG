import assert from "node:assert/strict";
import { test } from "node:test";
import { markdownBlocks, richBlocks, withPunctuation, type Token } from "./markdown.ts";

test("a list right after its lead-in line is still a list", () => {
  assert.deepEqual(markdownBlocks("It returns:\n* The answer\n* The evaluation score"), [
    { kind: "paragraph", text: "It returns:" },
    { kind: "bullets", items: ["The answer", "The evaluation score"] },
  ]);
});

test("paragraphs keep their line breaks and lists end where prose resumes", () => {
  assert.deepEqual(
    markdownBlocks("**Trigger:**\nA score below 0.7.\n\n1. Retrieve\n2) Grade\nThen it returns."),
    [
      { kind: "paragraph", text: "**Trigger:**\nA score below 0.7." },
      { kind: "numbers", start: 1, items: ["Retrieve", "Grade"] },
      { kind: "paragraph", text: "Then it returns." },
    ],
  );
});

test("headings stand alone and blank lines inside a list do not split it", () => {
  assert.deepEqual(markdownBlocks("## Result\nThree documents:\n\n- a.md\n\n- b.md"), [
    { kind: "heading", text: "Result" },
    { kind: "paragraph", text: "Three documents:" },
    { kind: "bullets", items: ["a.md", "b.md"] },
  ]);
});

test("a numbered list goes on counting after the bullets under an item", () => {
  assert.deepEqual(markdownBlocks("1. Retrieve\n   - dense\n   - BM25\n2. Grade\n3. Answer"), [
    { kind: "numbers", start: 1, items: ["Retrieve"] },
    { kind: "bullets", items: ["dense", "BM25"] },
    { kind: "numbers", start: 2, items: ["Grade", "Answer"] },
  ]);
});

test("an indented line belongs to the item above it", () => {
  assert.deepEqual(markdownBlocks("- one\n  goes on\n- two"), [{ kind: "bullets", items: ["one goes on", "two"] }]);
});

test("code keeps its lines and tables their cells", () => {
  assert.deepEqual(markdownBlocks("```py\na = 1\n\n  b\n```\n| k | v |\n|---|:-:|\n| k1 | 1.2 |\n| b |\n\nDone"), [
    { kind: "code", text: "a = 1\n\n  b" },
    { kind: "table", header: ["k", "v"], rows: [["k1", "1.2"], ["b", ""]] },
    { kind: "paragraph", text: "Done" },
  ]);
  assert.deepEqual(markdownBlocks("```\nnever closed"), [{ kind: "code", text: "never closed" }]);
});

test("empty input gives no blocks", () => {
  assert.deepEqual(markdownBlocks("  \n\n "), []);
});

const line = (text: string, claims: string[] = []): Token[] => {
  const [block] = richBlocks(text, claims);
  return block?.kind === "paragraph" ? block.text : [];
};
const flagged = (tokens: Token[]) => tokens.filter((token) => token.flagged).map((token) => token.text).join("");

test("citations, bold, italics and code are tokens; links and arithmetic are not citations", () => {
  assert.deepEqual(
    line("**k1** is *not* `x[1]` [2][3], see [4](u) and 2*3*4").map((t) => [t.kind, t.number ?? t.text]),
    [
      ["strong", "k1"],
      ["text", " is "],
      ["em", "not"],
      ["text", " "],
      ["code", "x[1]"],
      ["text", " "],
      ["cite", 2],
      ["cite", 3],
      ["text", ", see [4](u) and 2*3*4"],
    ],
  );
});

test("only the sentence that makes an unsupported claim is flagged, across bold and citations", () => {
  const tokens = line("The answer is based on the context [1]. The provider was **founded in 1850** [2]. It works.", [
    "provider was founded in 1850",
  ]);
  assert.equal(flagged(tokens), "The provider was founded in 1850 [2].");
  assert.equal(
    tokens.map((token) => token.text).join(""),
    "The answer is based on the context [1]. The provider was founded in 1850 [2]. It works.",
  );
});

test("the punctuation behind a citation stays with it, and no text is lost", () => {
  const text = "It is 60 [1]. Then (see [2]), or [3][4]: **done** [5]";
  const parts = withPunctuation(line(text));
  assert.deepEqual(
    parts.filter(({ token }) => token.kind === "cite").map(({ token, after }) => token.text + after),
    ["[1].", "[2]),", "[3]", "[4]:", "[5]"],
  );
  assert.equal(parts.map(({ token, after }) => token.text + after).join(""), text.replaceAll("*", ""));
});

test("a claim that no sentence makes flags nothing", () => {
  assert.equal(flagged(line("The fee is 500 EUR.", ["students travel for free on weekends"])), "");
});
