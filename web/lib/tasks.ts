/**
 * For a list that is asked for again while an older request is still under way. Call the result
 * before each request; what it returns says, once, whether no newer answer has been used yet.
 */
export function inOrder(): () => () => boolean {
  let asked = 0;
  let used = 0;
  return () => {
    const mine = ++asked;
    return () => {
      if (mine < used) return false;
      used = mine;
      return true;
    };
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
