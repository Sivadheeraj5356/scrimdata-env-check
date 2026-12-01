"""Tests for env_check. Runs with pytest or standalone: python3 test_env_check.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_check

HERE = os.path.dirname(os.path.abspath(__file__))


def make_task(tid="t1", rubric=None, ref=None):
    return {
        "id": tid,
        "instruction": "do the thing",
        "rubric": rubric
        if rubric is not None
        else [{"name": "hit", "type": "evidence_match", "evidence": "done", "weight": 1.0}],
        "reference_trajectory": ref if ref is not None else [{"tool": "a", "output": "done"}],
    }


def test_valid_environment_has_no_problems():
    env = {"name": "x", "tasks": [make_task()]}
    assert env_check.validate_environment(env) == []


def test_rejects_empty_tasks():
    assert env_check.validate_environment({"tasks": []})


def test_rejects_duplicate_ids():
    env = {"tasks": [make_task("dup"), make_task("dup")]}
    problems = env_check.validate_environment(env)
    assert any("duplicate" in p for p in problems)


def test_rejects_weight_sum_not_one():
    rubric = [
        {"name": "a", "type": "evidence_match", "evidence": "x", "weight": 0.5},
        {"name": "b", "type": "evidence_match", "evidence": "y", "weight": 0.2},
    ]
    problems = env_check.validate_environment({"tasks": [make_task(rubric=rubric)]})
    assert any("sum" in p for p in problems)


def test_rejects_unknown_verifier_type():
    rubric = [{"name": "a", "type": "magic", "weight": 1.0}]
    problems = env_check.validate_environment({"tasks": [make_task(rubric=rubric)]})
    assert any("unknown verifier" in p for p in problems)


def test_rejects_missing_reference_trajectory():
    t = make_task()
    del t["reference_trajectory"]
    problems = env_check.validate_environment({"tasks": [t]})
    assert any("reference_trajectory" in p for p in problems)


def test_evidence_match_case_insensitive():
    crit = {"name": "c", "type": "evidence_match", "evidence": "Done", "weight": 1.0}
    assert env_check.criterion_passed(crit, [{"output": "it is DONE now"}])
    assert not env_check.criterion_passed(crit, [{"output": "nothing"}])


def test_step_count_max():
    crit = {"name": "c", "type": "step_count_max", "max_steps": 2, "weight": 1.0}
    assert env_check.criterion_passed(crit, [{"output": "a"}, {"output": "b"}])
    assert not env_check.criterion_passed(crit, [{"output": "a"}, {"output": "b"}, {"output": "c"}])


def test_tool_sequence_subsequence_in_order():
    crit = {"name": "c", "type": "tool_sequence", "tools": ["a", "c"], "weight": 1.0}
    steps = [{"tool": "a"}, {"tool": "b"}, {"tool": "c"}]
    assert env_check.criterion_passed(crit, steps)
    assert not env_check.criterion_passed(crit, [{"tool": "c"}, {"tool": "a"}])


def test_score_full_and_partial():
    task = make_task(
        rubric=[
            {"name": "p", "type": "evidence_match", "evidence": "yes", "weight": 0.6},
            {"name": "q", "type": "evidence_match", "evidence": "no", "weight": 0.4},
        ]
    )
    s, f = env_check.score_trajectory(task, {"steps": [{"output": "yes and no"}]})
    assert s == 1.0 and f == []
    s, f = env_check.score_trajectory(task, {"steps": [{"output": "yes only"}]})
    assert abs(s - 0.6) < 1e-9 and f == ["q"]


def test_analyze_flags_reward_noise():
    env = {"tasks": [make_task("n")]}
    trajs = [
        {"task_id": "n", "steps": [{"output": "done"}]},
        {"task_id": "n", "steps": [{"output": "miss"}]},
    ]
    st = env_check.analyze(env, trajs)["n"]
    assert st["reward_noise"] is True
    assert st["pass_rate"] == 0.5
    assert abs(st["score_spread"] - 1.0) < 1e-9


def test_gate_fails_on_unrated_task():
    env = {"tasks": [make_task("u")]}
    per_task = env_check.analyze(env, [])
    passed, reasons = env_check.gate(per_task, 0.5, 0)
    assert not passed and any("no trajectories" in r for r in reasons)


def test_gate_fails_on_low_pass_rate():
    env = {"tasks": [make_task("l")]}
    trajs = [{"task_id": "l", "steps": [{"output": "miss"}]}]
    per_task = env_check.analyze(env, trajs)
    passed, reasons = env_check.gate(per_task, 0.5, 0)
    assert not passed and any("pass rate" in r for r in reasons)


def test_gate_passes_on_clean_run():
    env = {"tasks": [make_task("g")]}
    trajs = [{"task_id": "g", "steps": [{"output": "done"}]}]
    per_task = env_check.analyze(env, trajs)
    passed, reasons = env_check.gate(per_task, 0.5, 0)
    assert passed and reasons == []


def test_cli_end_to_end_on_fixtures(capsys=None):
    env_path = os.path.join(HERE, "fixtures", "environment.json")
    traj_path = os.path.join(HERE, "fixtures", "trajectories.json")
    rc = env_check.main([env_path, traj_path])
    assert rc == 0


def test_cli_rejects_invalid_spec():
    bad = os.path.join(HERE, "fixtures", "_bad_tmp.json")
    with open(bad, "w", encoding="utf-8") as fh:
        json.dump({"tasks": []}, fh)
    try:
        rc = env_check.main([bad, os.path.join(HERE, "fixtures", "trajectories.json")])
        assert rc == 2
    finally:
        os.remove(bad)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print("PASS " + fn.__name__)
        except AssertionError as exc:
            failed += 1
            print("FAIL %s: %s" % (fn.__name__, exc))
    print("%d/%d tests passed" % (len(fns) - failed, len(fns)))
    sys.exit(1 if failed else 0)
