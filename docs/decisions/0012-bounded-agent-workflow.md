# 0012: Agents run in a bounded workflow of our own, not LangGraph

**Status:** Accepted (2026-11-10). Implemented in 0.3.0.

**Context.**
- An agent run needs few states: plan, execute the tools, write, verify.
- The demo has 512 MB of memory, 0.1 CPU and a daily quota of LLM calls, and
  anyone can start a run.

**Decision.**
- The workflow is explicit code (`src/scrag/orchestration/`): plan, approve,
  execute, synthesize, verify, with at most one correction.
- Steps, LLM calls and wall-clock time have hard limits. There is no open-ended
  loop.
- The roster is limited to what the demo can run safely: a planner, the tools,
  a writer and the evaluator as verifier. Agents that execute code are out of
  scope: no sandbox fits the free instance.

**Consequences.**
- No framework dependency, and the workflow runs in tests with a fake LLM.
- The steps of a plan are independent, so a step can't use the output of
  another one.
- LangGraph becomes worth another look if runs need checkpoints, for example to
  continue after a person has edited the plan.
