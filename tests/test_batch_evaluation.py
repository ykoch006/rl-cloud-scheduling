import csv
import json

import numpy as np
import pytest

from agents import batch_evaluation as be
from agents import q_learning as ql

# The reserved test workloads stay untouched by the tests; these stand in for them.
STAND_IN_TEST_SEEDS = range(4_000_000_000, 4_000_000_010)
CONFIG = {"episodes": 30, "alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0,
          "epsilon_end": 0.05, "seed": 0, "eval_every": 30}


@pytest.fixture(autouse=True)
def stand_in_test_seeds(monkeypatch):
    monkeypatch.setattr(ql, "TEST_SEEDS", STAND_IN_TEST_SEEDS)


def make_run(root, name, seed, status="finished", **settings):
    """A saved run in the dashboard's format, trained briefly."""
    config = {**CONFIG, **settings, "seed": seed}
    q, _, _ = ql.train(config["episodes"], config["alpha"], config["gamma"], seed=seed)
    path = root / name
    path.mkdir(parents=True)
    ql.save_q_table(q, path / "q_table_best.json")
    (path / "training.json").write_text(json.dumps({
        "config": config, "status": status, "agent_seed": seed,
        "code": {"commit": "abc", "dirty": False}, "workload_seeds": be.seed_ranges(),
        "episodes_completed": config["episodes"], "best_episode": 30, "best_score": -5.0,
        "training_seconds": 1.0, "test": {}}))
    return path


def test_discovery_flags_unusable_runs_and_picks_the_latest_finished_run_per_seed(tmp_path):
    make_run(tmp_path, "q-learning_20260101-000000_seed0", 0)
    make_run(tmp_path, "q-learning_20260101-000100_seed0", 0)
    make_run(tmp_path, "q-learning_20260101-000200_seed1", 1)
    make_run(tmp_path, "q-learning_20260101-000300_seed1", 1, status="stopped")
    (make_run(tmp_path, "q-learning_20260101-000400_seed2", 2) / "q_table_best.json").unlink()
    legacy = make_run(tmp_path, "q-learning_20260101-000500_seed3", 3)
    saved = json.loads((legacy / "training.json").read_text())
    del saved["workload_seeds"]
    (legacy / "training.json").write_text(json.dumps(saved))

    runs = {run["name"]: run for run in be.discover_runs(tmp_path)}
    assert runs["q-learning_20260101-000400_seed2"]["problem"] == "no saved checkpoint"
    assert "seed ranges" in runs["q-learning_20260101-000500_seed3"]["problem"]
    assert [run["name"] for run in be.latest_per_seed(list(runs.values()))] == [
        "q-learning_20260101-000100_seed0", "q-learning_20260101-000200_seed1"]


def test_warnings_name_duplicate_seeds_different_settings_and_unfinished_runs(tmp_path):
    make_run(tmp_path, "a", 0)
    make_run(tmp_path, "b", 0, alpha=0.05)
    make_run(tmp_path, "c", 1, status="stopped")
    warnings = be.selection_warnings(be.discover_runs(tmp_path))
    assert any("Agent seed 0 is selected 2 times (a, b)" in w for w in warnings)
    assert any("different settings" in w for w in warnings)
    assert any(w.startswith("c is stopped") for w in warnings)
    assert be.selection_warnings(be.discover_runs(tmp_path)[2:]) == [
        "c is stopped after 30 episodes."]


def test_evaluation_is_greedy_and_saves_per_agent_aggregate_and_per_workload_results(tmp_path):
    paths = [make_run(tmp_path, f"run{seed}", seed) for seed in (0, 1, 2)]
    before = {p: (p / "training.json").read_bytes() + (p / "q_table_best.json").read_bytes()
              for p in paths}
    runs = be.discover_runs(tmp_path)
    result, out = be.run_evaluation(runs, tmp_path)

    workloads = [ql.generate_workload(s) for s in STAND_IN_TEST_SEEDS]
    agents = [-np.mean(ql.evaluate_greedy(ql.load_q_table(p / "q_table_best.json"), workloads))
              for p in paths]
    sjf = -np.mean(ql.baseline_returns(STAND_IN_TEST_SEEDS)["sjf"])
    assert [row["test_waiting"] for row in result["per_agent"]] == pytest.approx(agents)
    assert result["aggregate"]["mean_test_waiting"] == pytest.approx(np.mean(agents))
    assert result["aggregate"]["sample_sd"] == pytest.approx(np.std(agents, ddof=1))
    row = next(r for r in result["comparison"] if r["heuristic"] == "sjf")
    assert row["difference"] == pytest.approx(np.mean(agents) - sjf)
    assert row["pct_difference"] == pytest.approx(100 * (np.mean(agents) - sjf) / sjf)
    assert result["per_agent"][0]["pct_diff_vs_sjf"] == pytest.approx(100 * (agents[0] - sjf) / sjf)

    assert out.parent == tmp_path / "evaluations"
    saved = json.loads((out / "evaluation.json").read_text())
    assert saved["command"] == "python -m agents.batch_evaluation run0 run1 run2"
    with (out / "per_workload.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len(STAND_IN_TEST_SEEDS)
    assert set(rows[0]) == {"workload_seed", "run0", "run1", "run2", "random-valid",
                            "fcfs-backfill", "sjf", "best-fit"}
    assert (out / "per_agent.csv").exists() and (out / "comparison.csv").exists()
    # No training result or checkpoint is changed.
    assert before == {p: (p / "training.json").read_bytes() + (p / "q_table_best.json").read_bytes()
                      for p in paths}


def test_repeated_test_evaluations_need_allow_repeat_and_are_saved_separately(tmp_path):
    make_run(tmp_path, "run0", 0)
    tested = make_run(tmp_path, "run1", 1)
    saved = json.loads((tested / "training.json").read_text())
    saved["test"] = {"q-learning (best validated)": 5.0}     # the single-run button's result
    (tested / "training.json").write_text(json.dumps(saved))
    run0, run1 = be.discover_runs(tmp_path)

    with pytest.raises(ValueError, match=r"run1 \(training.json\)"):
        be.run_evaluation([run0, run1], tmp_path)
    _, first = be.run_evaluation([run0], tmp_path)
    with pytest.raises(ValueError, match="already evaluated"):
        be.run_evaluation([run0], tmp_path)
    result, second = be.run_evaluation([run0], tmp_path, allow_repeat=True)

    assert first != second and (first / "evaluation.json").exists()
    assert result["repeated"] == {"run0": [f"evaluations/{first.name}"]}
    assert result["command"].endswith("--allow-repeat")


def test_cli_evaluates_named_runs_and_refuses_repeats(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(be, "RESULTS", tmp_path)
    make_run(tmp_path, "run0", 0)
    make_run(tmp_path, "run1", 1)

    be.main(["--list"])
    assert "python -m agents.batch_evaluation run0 run1" in capsys.readouterr().out
    be.main(["run0", "run1"])
    assert "q-learning, 2 agents" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        be.main(["run0"])
    assert len(list((tmp_path / "evaluations").iterdir())) == 1
