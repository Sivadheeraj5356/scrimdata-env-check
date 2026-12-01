# scrimdata-env-check

A deterministic quality checker for RL environment specs: it validates tasks,
rubrics, verifiers and reference trajectories, scores recorded agent
trajectories against rubric criteria, flags noisy reward signals, and gives a
pass/fail gate with a markdown report.

Built by Siva Dheeraj as a hands-on companion to his application to Scrimdata
(Forward Deployed Researcher). Scrimdata builds RL environments from real
company data and debugs reward signals, rubrics and verifiers in customer
pilots; this tool is that diagnostic instinct in miniature: deterministic,
replayable, and strict about what a passing environment looks like.

## Run it

```bash
python env_check.py fixtures/environment.json fixtures/trajectories.json
```

Prints a markdown report and exits 0 when the gate passes, 1 when it fails,
2 when the spec itself is invalid.

Gate knobs: `--min-pass-rate` (default 0.5), `--max-noisy-tasks` (default 0).

## Tests

```bash
python test_env_check.py   # or: pytest
```

16 tests cover spec validation, each verifier type, scoring math, noise
detection, gate logic and the CLI.

## Formats

Environment spec: a `tasks` list; each task has an `id`, an `instruction`, a
`rubric` of weighted criteria (weights must sum to 1.0), and a
`reference_trajectory`. Criterion verifier types:

- `evidence_match`: a string that must appear in some step output
- `step_count_max`: the trajectory must not exceed `max_steps`
- `tool_sequence`: the given tools must appear in order

Trajectories: a list of `{task_id, steps: [{tool, output}]}` records, plain
JSON so logs from any harness can be scored without an adapter. The bundled
fixtures are an invented refund-triage demo environment with three tasks and
six recorded runs.

## Notes

- No dependencies beyond the Python standard library.
- Deterministic: the same spec and trajectories always produce the same
  report, which is what makes an eval gate worth trusting.
- Reward noise here means one task scoring differently across runs; in a live
  pilot that is the first thing worth digging into.
