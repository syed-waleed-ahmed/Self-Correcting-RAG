// Two small rules for work that outlives the view that started it. Kept free of React so
// the tests can run them directly with Node.

/** Tells a task whether it is still the newest one, so that a late result is dropped. */
export function latestOnly() {
  let current = 0;
  return {
    start(): () => boolean {
      const id = ++current;
      return () => id === current;
    },
    cancel() {
      current += 1;
    },
  };
}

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
