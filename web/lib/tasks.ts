/** Runs `task` again `ms` after each run has ended, until the returned function is called. */
export function repeat(task: () => Promise<void>, ms: number): () => void {
  let timer: ReturnType<typeof setTimeout>;
  let stopped = false;
  const wait = () => {
    timer = setTimeout(async () => {
      await task();
      if (!stopped) wait();
    }, ms);
  };
  wait();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}
