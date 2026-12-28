"use client";

import { useNow } from "./ui";
import { CheckIcon, CrossIcon, LoopIcon } from "./icons";
import { nextStep, runSteps, type Step } from "@/lib/progress";
import { isRunning, type Turn } from "@/lib/threads";

/** The steps of a run, one line each, as they happen. */
export function RunLog({ turn }: { turn: Turn }) {
  const steps = runSteps(turn.events);
  const running = isRunning(turn);
  if (running && !steps.some((step) => step.state === "running")) {
    steps.push({
      key: "next",
      text: turn.state === "waiting" ? "Waiting for the server" : nextStep(turn.events, turn.mode),
      time: null,
      state: "running",
      correction: false,
    });
  }
  return (
    <ol className="space-y-1">
      {steps.map((step) => (
        <StepRow key={step.key} step={step} since={step.state === "running" ? turn.askedAt : null} />
      ))}
    </ol>
  );
}

function StepRow({ step, since }: { step: Step; since: string | null }) {
  const color = step.state === "failed" ? "text-error" : step.correction ? "text-pencil" : "text-ink";
  return (
    <li className={`grid grid-cols-[1rem_minmax(0,1fr)_auto] gap-x-2 ${color}`}>
      <span className="flex h-5 items-center justify-center">
        {step.state === "running" ? (
          <span className="caret h-3.5 w-1.5 bg-ink" />
        ) : step.state === "failed" ? (
          <CrossIcon className="h-3.5 w-3.5" />
        ) : step.correction ? (
          <LoopIcon className="h-3.5 w-3.5" />
        ) : (
          <CheckIcon className="h-3.5 w-3.5 text-muted" />
        )}
      </span>
      <span className="min-w-0 wrap-anywhere">{step.text}</span>
      <span className="text-note tabular-nums text-muted">{since ? <Elapsed since={since} /> : step.time}</span>
    </li>
  );
}

function Elapsed({ since }: { since: string }) {
  const now = useNow(1000);
  const seconds = Math.floor((now.getTime() - new Date(since).getTime()) / 1000);
  return seconds > 0 ? <>{seconds} s</> : null;
}
