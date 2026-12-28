import { buttonClass } from "./classes";

/**
 * Takes an old address to the workspace. A static export has no server to redirect with, and
 * a meta refresh also works before any script has loaded. The address is relative, so that it
 * holds under a base path as well.
 */
export function Moved({ query = "" }: { query?: string }) {
  const target = `../${query}`;
  return (
    <main className="mx-auto max-w-[46rem] px-6 py-16">
      <meta httpEquiv="refresh" content={`0; url=${target}`} />
      <h1 className="text-lg font-semibold">This page is now part of the workspace</h1>
      <p className="mt-2">
        <a href={target} className={buttonClass.link}>
          Go to the workspace
        </a>
      </p>
    </main>
  );
}
