import type { ReactNode } from "react";

import { markdownBlocks } from "@/lib/markdown";

// Minimal Markdown for model answers: paragraphs, bullet/numbered lists,
// headings, **bold**, `code` and [S1]-style citations. Builds React elements
// (never raw HTML), so model output cannot inject markup. Set in the serif,
// which on this site always means text a model wrote or a document it read.
function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`|\[S\d+\])/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={i} className="rounded-[3px] bg-desk px-1 py-0.5 font-mono text-[0.875em]">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (/^\[S\d+\]$/.test(part)) {
      return (
        <span
          key={i}
          className="ml-0.5 rounded-[3px] border border-rule px-1 font-sans text-[0.875em] font-semibold text-muted"
          title={`Evidence ${part.slice(1, -1)}`}
        >
          {part.slice(1, -1)}
        </span>
      );
    }
    return part;
  });
}

export function Markdown({ text, size = "base" }: { text: string; size?: "base" | "small" }) {
  return (
    <div
      className={`max-w-[42rem] space-y-3 font-serif text-ink ${
        size === "base" ? "text-[1.125rem] leading-[1.6]" : "text-base leading-relaxed"
      }`}
    >
      {markdownBlocks(text).map((block, i) => {
        if (block.kind === "bullets" || block.kind === "numbers") {
          const List = block.kind === "bullets" ? "ul" : "ol";
          return (
            <List
              key={i}
              start={block.kind === "numbers" ? block.start : undefined}
              className={`${block.kind === "bullets" ? "list-disc" : "list-decimal"} space-y-1 pl-5`}
            >
              {block.items.map((item, j) => (
                <li key={j}>{inline(item)}</li>
              ))}
            </List>
          );
        }
        if (block.kind === "heading") {
          return (
            <p key={i} className="font-semibold">
              {inline(block.text)}
            </p>
          );
        }
        return (
          <p key={i} className="whitespace-pre-line">
            {inline(block.text)}
          </p>
        );
      })}
    </div>
  );
}
