// Whether the API can be reached. The free host puts it to sleep after 15 minutes without
// visitors and needs up to a minute to wake it. So the page asks /health until it answers,
// and never when it is idle: that would keep the server awake for nobody.
import { StoppedError } from "./errors.ts";

export type Connection =
  | "connecting" // the first seconds
  | "waking" // no answer yet, which is normal for a sleeping server
  | "online"
  | "unreachable" // for minutes; it is still tried, but less often
  | "offline"; // this device has no network

export interface Timing {
  /** After this long without an answer it is not a slow connection but a sleeping server. */
  patienceMs: number;
  retryMs: number;
  giveUpMs: number;
  slowRetryMs: number;
  /** The host waits 15 minutes; after less than that, ask before relying on the server. */
  freshMs: number;
}

const TIMING: Timing = {
  patienceMs: 3_000,
  retryMs: 4_000,
  giveUpMs: 150_000,
  slowRetryMs: 20_000,
  freshMs: 10 * 60_000,
};

export class ConnectionMonitor {
  private state: Connection = "connecting";
  private readonly listeners = new Set<() => void>();
  private lastContact = 0;
  private probing = false;
  private probeStarted = 0;
  private wake: (() => void) | null = null;
  private readonly health: (signal?: AbortSignal) => Promise<unknown>;
  private readonly timing: Timing;
  private readonly hasNetwork: () => boolean;

  constructor(
    health: (signal?: AbortSignal) => Promise<unknown>,
    timing: Partial<Timing> = {},
    hasNetwork: () => boolean = () => typeof navigator === "undefined" || navigator.onLine !== false,
  ) {
    this.health = health;
    this.timing = { ...TIMING, ...timing };
    this.hasNetwork = hasNetwork;
  }

  get = (): Connection => this.state;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  /** The server has just answered something. */
  contact(): void {
    this.lastContact = Date.now();
    if (!this.probing) this.set("online");
  }

  /** A request did not get through, or the device's network came or went: find out. */
  check = (): void => {
    this.wake?.(); // don't wait for the next try
    if (!this.probing) void this.probe();
  };

  /** Resolves once the server answers. Rejects with StoppedError when `signal` aborts. */
  whenOnline(signal?: AbortSignal): Promise<void> {
    const fresh = Date.now() - this.lastContact < this.timing.freshMs;
    if (this.state === "online" && fresh && this.hasNetwork()) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const done = (finish: () => void) => {
        unsubscribe();
        signal?.removeEventListener("abort", stop);
        finish();
      };
      const stop = () => done(() => reject(new StoppedError()));
      const unsubscribe = this.subscribe(() => {
        if (this.state === "online") done(resolve);
      });
      if (signal?.aborted) return stop();
      signal?.addEventListener("abort", stop, { once: true });
      this.check();
    });
  }

  private set(state: Connection): void {
    if (state === this.state) return;
    this.state = state;
    for (const listener of [...this.listeners]) listener();
  }

  private async probe(): Promise<void> {
    this.probing = true;
    this.probeStarted = Date.now();
    if (this.state !== "waking") this.set("connecting");
    const patience = setTimeout(() => {
      if (this.state === "connecting") this.set("waking");
    }, this.timing.patienceMs);
    for (;;) {
      if (this.hasNetwork()) {
        if (this.state === "offline") this.set("connecting");
        try {
          await this.health();
          break;
        } catch {
          const long = Date.now() - this.probeStarted > this.timing.giveUpMs;
          this.set(!this.hasNetwork() ? "offline" : long ? "unreachable" : "waking");
        }
      } else {
        this.set("offline");
      }
      await this.pause(this.state === "waking" ? this.timing.retryMs : this.timing.slowRetryMs);
    }
    clearTimeout(patience);
    this.probing = false;
    this.lastContact = Date.now();
    this.set("online");
  }

  /** Waits, unless `check` is called first. */
  private pause(ms: number): Promise<void> {
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, ms);
      this.wake = () => {
        clearTimeout(timer);
        resolve();
      };
    });
  }
}
