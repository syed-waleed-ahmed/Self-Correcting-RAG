# 0012: Agents run in a bounded workflow of our own

- **Status:** accepted
- **Date:** 2026-11-10

## Context

An agent run has few states: plan, run the tools, write, verify. Anyone can start one on the demo, which has
512 MB of memory and a daily quota of model calls. LangGraph is the usual framework for such workflows.

## Decision

- The workflow is explicit code in `src/scrag/orchestration/`: plan, approve, execute, write and verify, with
  at most one correction.
- Steps, model calls and time have hard limits. There is no open loop.
- There are a planner, a writer, the evaluator as verifier and a fixed list of tools. Agents that run code are
  out of scope, because no sandbox fits the free host.

## Consequences

- No framework is needed, and tests run the whole workflow with a fake model.
- The steps of a plan are independent. A step can't use the result of another one.
- LangGraph would be worth another look if runs had to be paused, edited and continued.
