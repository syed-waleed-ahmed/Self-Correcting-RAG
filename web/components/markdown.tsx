import { Fragment, type ReactNode } from "react";
import { richBlocks, withPunctuation, type Token } from "@/lib/markdown";

/** How "[2]" is shown. Without it, or for a number it returns null for, the text stays as it is. */
export type CitationRenderer = (number: number) => ReactNode;

function inline(tokens: Token[], cite?: CitationRenderer): ReactNode[] {
  return withPunctuation(tokens).map(({ token, after }, i) => {
    const node = after ? (
      <span className="whitespace-nowrap">
        {render(token, cite)}
        {after}
      </span>
    ) : (
      render(token, cite)
    );
    // The sentence keeps its own words and gets the evaluator's underline.
    return token.flagged && token.kind !== "cite" ? (
      <span key={i} data-flagged="" className="underline decoration-mark decoration-2 underline-offset-4">
        {node}
      </span>
    ) : (
      <Fragment key={i}>{node}</Fragment>
    );
  });
}

function render(token: Token, cite?: CitationRenderer): ReactNode {
  switch (token.kind) {
    case "strong":
      return <strong className="font-semibold">{token.text}</strong>;
    case "em":
      return <em>{token.text}</em>;
    case "code":
      return <code className="rounded-[3px] bg-desk px-1 py-0.5 font-mono text-[0.85em] wrap-anywhere">{token.text}</code>;
    case "cite":
      return cite?.(token.number!) ?? token.text;
    default:
      return token.text;
  }
}

/**
 * A model's answer: paragraphs, lists, headings, tables, code, **bold**, *italics* and [1]
 * citations. It builds React elements and never raw HTML, so model output can't inject markup.
 * Set in the serif, which on this site always means text that a model wrote or a document it read.
 */
export function Markdown({
  text,
  unsupported,
  cite,
  size = "base",
}: {
  text: string;
  /** Claims whose sentences are underlined. */
  unsupported?: string[];
  cite?: CitationRenderer;
  size?: "base" | "small";
}) {
  return (
    <div
      className={`space-y-3 font-serif text-ink wrap-anywhere ${size === "base" ? "text-answer" : "text-base leading-relaxed"}`}
    >
      {richBlocks(text, unsupported).map((block, i) => {
        switch (block.kind) {
          case "bullets":
          case "numbers": {
            const List = block.kind === "bullets" ? "ul" : "ol";
            return (
              <List
                key={i}
                start={block.kind === "numbers" ? block.start : undefined}
                className={`${block.kind === "bullets" ? "list-disc" : "list-decimal"} space-y-1.5 pl-6 marker:text-muted`}
              >
                {block.items.map((item, j) => (
                  <li key={j}>{inline(item, cite)}</li>
                ))}
              </List>
            );
          }
          case "heading":
            return (
              <p key={i} className="pt-1 font-semibold">
                {inline(block.text, cite)}
              </p>
            );
          case "code":
            return (
              <pre key={i} tabIndex={0} className="overflow-x-auto rounded-[5px] bg-desk px-3 py-2.5 font-mono text-note">
                {block.text}
              </pre>
            );
          case "table":
            return (
              <div key={i} tabIndex={0} role="region" aria-label="Table in the answer" className="overflow-x-auto">
                <table className="wrap-normal border-b border-rule text-left text-base">
                  <thead>
                    <tr className="border-b border-ink">
                      {block.header.map((cell, j) =>
                        cell.length === 0 ? (
                          <td key={j} /> // the corner above the row names
                        ) : (
                          <th key={j} scope="col" className="py-1.5 pr-5 font-semibold">
                            {inline(cell, cite)}
                          </th>
                        ),
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {block.rows.map((row, j) => (
                      <tr key={j} className="border-t border-rule">
                        {row.map((cell, k) => (
                          <td key={k} className="py-1.5 pr-5 align-top">
                            {inline(cell, cite)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          default:
            return (
              <p key={i} className="whitespace-pre-line">
                {inline(block.text, cite)}
              </p>
            );
        }
      })}
    </div>
  );
}
