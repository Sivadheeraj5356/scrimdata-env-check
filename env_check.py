#!/usr/bin/env python3
"""Deterministic environment-spec checker and trajectory scorer.

Validates an RL environment spec (tasks, rubrics, verifiers, reference
trajectories), scores recorded agent trajectories against rubric criteria,
flags noisy reward signals, and produces a pass/fail quality gate with a
markdown report. Standard library only.
"""
import argparse
import json
import statistics
import sys

VERIFIER_TYPES = {"evidence_match", "step_count_max", "tool_sequence"}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_environment(env):
    """Return a list of spec problems; empty list means the spec is valid."""
    problems = []
    if not isinstance(env, dict):
        return ["environment spec must be a JSON object"]
    tasks = env.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return ["environment must define a non-empty 'tasks' list"]
    seen = set()
    for i, task in enumerate(tasks):
        label = task.get("id") if isinstance(task, dict) else None
        where = "task[%d] (%s)" % (i, label or "no id")
        if not isinstance(task, dict):
            problems.append(where + ": must be an object")
            continue
        tid = task.get("id")
        if not tid:
            problems.append(where + ": missing 'id'")
        elif tid in seen:
            problems.append(where + ": duplicate id " + str(tid))
        else:
            seen.add(tid)
        if not task.get("instruction"):
            problems.append(where + ": missing 'instruction'")
        rubric = task.get("rubric")
        if not isinstance(rubric, list) or not rubric:
            problems.append(where + ": rubric must be a non-empty list")
        else:
            total = 0.0
            for j, crit in enumerate(rubric):
                cwhere = where + " rubric[%d]" % j
                if not isinstance(crit, dict):
                    problems.append(cwhere + ": must be an object")
                    continue
                w = crit.get("weight")
                if not isinstance(w, (int, float)) or w <= 0:
                    problems.append(cwhere + ": weight must be a positive number")
                else:
                    total += w
                if crit.get("type") not in VERIFIER_TYPES:
                    problems.append(cwhere + ": unknown verifier type " + str(crit.get("type")))
                if crit.get("type") == "evidence_match" and not crit.get("evidence"):
                    problems.append(cwhere + ": evidence_match requires 'evidence'")
                if crit.get("type") == "tool_sequence" and not crit.get("tools"):
                    problems.append(cwhere + ": tool_sequence requires 'tools'")
            if rubric and abs(total - 1.0) > 1e-6:
                problems.append(where + ": rubric weights sum to %.4f, expected 1.0" % total)
        ref = task.get("reference_trajectory")
        if not isinstance(ref, list) or not ref:
            problems.append(where + ": reference_trajectory must be a non-empty list")
    return problems


def criterion_passed(crit, steps):
    """Deterministically evaluate one rubric criterion against trajectory steps."""
    ctype = crit.get("type")
    outputs = [str(s.get("output", "")) for s in steps if isinstance(s, dict)]
    tools = [str(s.get("tool", "")) for s in steps if isinstance(s, dict)]
    if ctype == "evidence_match":
        needle = str(crit.get("evidence", "")).lower()
        return any(needle in o.lower() for o in outputs)
    if ctype == "step_count_max":
        return len(steps) <= int(crit.get("max_steps", 0))
    if ctype == "tool_sequence":
        wanted = [str(t) for t in crit.get("tools", [])]
        pos = 0
        for t in tools:
            if pos < len(wanted) and t == wanted[pos]:
                pos += 1
        return pos == len(wanted)
    return False


def score_trajectory(task, trajectory):
    """Score one trajectory against a task rubric. Returns (score, failures)."""
    steps = trajectory.get("steps", []) if isinstance(trajectory, dict) else []
    score = 0.0
    failures = []
    for crit in task.get("rubric", []):
        if criterion_passed(crit, steps):
            score += float(crit.get("weight", 0.0))
        else:
            failures.append(crit.get("name", crit.get("type", "criterion")))
    return round(score, 6), failures


def analyze(env, trajectories):
    """Score all trajectories. Returns per-task stats and noise flags."""
    tasks = {t["id"]: t for t in env.get("tasks", []) if isinstance(t, dict) and t.get("id")}
    per_task = {}
    for tid, task in tasks.items():
        runs = [tr for tr in trajectories if isinstance(tr, dict) and tr.get("task_id") == tid]
        scores = []
        failure_counts = {}
        for tr in runs:
            s, failures = score_trajectory(task, tr)
            scores.append(s)
            for f in failures:
                failure_counts[f] = failure_counts.get(f, 0) + 1
        distinct = sorted(set(scores))
        per_task[tid] = {
            "runs": len(runs),
            "scores": scores,
            "pass_rate": (sum(1 for s in scores if s >= 0.999) / len(scores)) if scores else None,
            "mean_score": statistics.fmean(scores) if scores else None,
            "reward_noise": len(distinct) > 1,
            "score_spread": (max(scores) - min(scores)) if scores else None,
            "top_failures": sorted(failure_counts.items(), key=lambda kv: (-kv[1], kv[0])),
        }
    return per_task


def gate(per_task, min_pass_rate, max_noisy_tasks):
    """Return (passed, reasons)."""
    reasons = []
    unrated = [tid for tid, st in per_task.items() if st["runs"] == 0]
    if unrated:
        reasons.append("no trajectories for tasks: " + ", ".join(sorted(unrated)))
    low = [
        (tid, st["pass_rate"])
        for tid, st in per_task.items()
        if st["pass_rate"] is not None and st["pass_rate"] < min_pass_rate
    ]
    for tid, pr in low:
        reasons.append("task %s pass rate %.2f below minimum %.2f" % (tid, pr, min_pass_rate))
    noisy = [tid for tid, st in per_task.items() if st["reward_noise"]]
    if len(noisy) > max_noisy_tasks:
        reasons.append(
            "%d tasks show reward noise (max %d): %s" % (len(noisy), max_noisy_tasks, ", ".join(sorted(noisy)))
        )
    return (not reasons), reasons


def render_report(env, per_task, passed, reasons, min_pass_rate, max_noisy_tasks):
    lines = ["# Environment quality report", ""]
    lines.append("- Environment: %s" % env.get("name", "(unnamed)"))
    lines.append("- Tasks: %d" % len(per_task))
    lines.append("")
    lines.append("| Task | Runs | Pass rate | Mean score | Spread | Reward noise | Top failures |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for tid in sorted(per_task):
        st = per_task[tid]
        pr = "%.2f" % st["pass_rate"] if st["pass_rate"] is not None else "n/a"
        ms = "%.3f" % st["mean_score"] if st["mean_score"] is not None else "n/a"
        sp = "%.3f" % st["score_spread"] if st["score_spread"] is not None else "n/a"
        fails = ", ".join("%s x%d" % (n, c) for n, c in st["top_failures"][:3]) or "-"
        lines.append(
            "| %s | %d | %s | %s | %s | %s | %s |"
            % (tid, st["runs"], pr, ms, sp, "YES" if st["reward_noise"] else "no", fails)
        )
    lines.append("")
    lines.append("## Gate: %s" % ("PASS" if passed else "FAIL"))
    lines.append("- min pass rate %.2f, max noisy tasks %d" % (min_pass_rate, max_noisy_tasks))
    for r in reasons:
        lines.append("- " + r)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate an environment spec and score trajectories.")
    parser.add_argument("environment", help="environment spec JSON")
    parser.add_argument("trajectories", help="recorded trajectories JSON (list)")
    parser.add_argument("--min-pass-rate", type=float, default=0.5)
    parser.add_argument("--max-noisy-tasks", type=int, default=0)
    args = parser.parse_args(argv)

    env = load_json(args.environment)
    trajectories = load_json(args.trajectories)
    problems = validate_environment(env)
    if problems:
        print("# Environment spec INVALID\n")
        for p in problems:
            print("- " + p)
        return 2
    per_task = analyze(env, trajectories)
    passed, reasons = gate(per_task, args.min_pass_rate, args.max_noisy_tasks)
    print(render_report(env, per_task, passed, reasons, args.min_pass_rate, args.max_noisy_tasks))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
