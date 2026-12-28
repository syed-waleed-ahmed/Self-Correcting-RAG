import { layoutText, isProse, type TextLine } from "@/lib/passages";

/** Text of a document, as its author laid it out, with one range of it marked. */
export function PassageText({
  text,
  filename,
  range = null,
  className = "",
}: {
  text: string;
  filename: string;
  range?: [number, number] | null;
  className?: string;
}) {
  let marks = 0;
  const parts = (line: TextLine) =>
    line.parts.map((part, i) =>
      part.marked ? (
        // The first mark is what the panel scrolls to.
        <mark key={i} data-mark={marks++ === 0 ? "first" : undefined} className="bg-notice-tint text-ink">
          {part.text}
        </mark>
      ) : (
        part.text
      ),
    );
  return (
    <div className={`font-serif text-base leading-normal wrap-anywhere ${className}`}>
      {layoutText(text, range, isProse(filename)).map((line, i) => {
        if (line.kind === "blank") return <div key={i} className="h-2.5" />;
        if (line.kind === "heading") {
          return (
            <p key={i} className="font-semibold">
              {parts(line)}
            </p>
          );
        }
        return (
          <p key={i} className={line.kind === "item" ? "pl-4 -indent-4" : undefined}>
            {parts(line)}
          </p>
        );
      })}
    </div>
  );
}
