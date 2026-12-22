# Backlog

Ideas and known debt that nobody has started. Finished plans are in the git history.

## Deferred but credible backlog

- Fix benchmark warm-run semantics and enforce manifest-owned budgets
  (`tools/benchmark.py:35,170-176`).
- Add FastAPI request contracts, analyst-workflow UI smoke coverage, one CI
  workflow, full-tree ESLint/JavaScript checking, and a pinned Python static lane.
- Complete platform-specific ONNX/NVIDIA install validation; inheritance of the
  pinned baseline alone does not establish accelerator compatibility or quality.
- Mark the original implementation map as historical after the new Wayfinder
  tickets are appended; its baseline/current-code sections no longer describe
  the implemented branch.

## Direction options

These are product choices, not defects:

1. Coverage-first prep cockpit showing ready, weak, blocked, and missing maps.
2. Local evidence film room for sequential supporting/contradicting clips.
3. Veto what-if rehearsal conditioned on an analyst-pinned legal prefix.
4. Self-contained local Prep Pack export with allowlisted evidence only.
5. Two-reviewer promotion of accepted corrections into the Ground Truth corpus.
6. Fail-closed Official Map revision onboarding and calibration workbench.

## Considered and rejected

- Broadly split `backend/workflow.py`: credible architecture debt, but a high-risk
  rewrite has lower leverage than the concrete boundaries above. Extract a seam
  only when one of the selected fixes requires it.
- Optimize all dossier aggregation scans now: credible but high-risk and not
  justified until representative corpus profiling identifies the dominant stage.
- Treat the agent-tool notes in `.scratch/pro-team-scouting-analyzer/map.md` as a
  production vulnerability: they are not consumed by Wayfinder at runtime. Remove
  or relocate them during ticket-map cleanup, but do not create a security project.
