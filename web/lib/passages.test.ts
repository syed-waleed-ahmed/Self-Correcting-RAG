import assert from "node:assert/strict";
import { test } from "node:test";
import { excerpt, findPassage, layoutText } from "./passages.ts";

test("finds a passage by its exact text, and in spite of other white space", () => {
  const content = "# Title\n\nFirst paragraph\ngoes on.\n\nSecond.";
  const exact = findPassage(content, "First paragraph\ngoes on.")!;
  assert.equal(content.slice(...exact), "First paragraph\ngoes on.");
  const joined = findPassage(content, "# Title First paragraph goes on.")!;
  assert.equal(content.slice(...joined), "# Title\n\nFirst paragraph\ngoes on.");
  assert.equal(findPassage(content, "Third."), null);
  assert.equal(findPassage(content, "  "), null);
});

const long = "a line that is long enough to have been wrapped there";

test("joins wrapped lines and keeps headings, items and paragraphs apart", () => {
  const lines = layoutText(`# Head\n${long}\nand its end.\n\n- item\n- item\nshort\nshort`);
  assert.deepEqual(
    lines.map((line) => [line.kind, line.parts.map((part) => part.text).join("")]),
    [
      ["heading", "Head"],
      ["text", `${long} and its end.`],
      ["blank", ""],
      ["item", "- item"],
      ["item", "- item"],
      ["text", "short"],
      ["text", "short"],
    ],
  );
  assert.equal(layoutText(`${long}\n${long}`, null, false).length, 2);
  // A passage that begins with the last words of a line.
  assert.equal(layoutText("Instructions tell the model\nto answer only from the context.").length, 1);
});

test("marks exactly the passage, over line breaks", () => {
  const content = `before ${long}\nafter it`;
  const range = findPassage(content, `${long}\nafter`)!;
  assert.deepEqual(layoutText(content, range), [
    {
      kind: "text",
      parts: [
        { text: "before ", marked: false },
        { text: `${long} after`, marked: true },
        { text: " it", marked: false },
      ],
    },
  ]);
});

test("an excerpt is one line, cut at a word", () => {
  assert.equal(excerpt("# Head\n\nShort text", 40), "Head. Short text");
  assert.equal(excerpt("one two three four five six seven", 20), "one two three four…");
});
