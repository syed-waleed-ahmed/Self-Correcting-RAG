/** Hands a text to the browser as a file to save. */
export function downloadText(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  // Safari asks first whether this site may download, and reads the text only after the answer.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
