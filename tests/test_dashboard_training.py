import json
import time
from pathlib import Path

import numpy as np
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
pytest.importorskip("plotly")

import dashboard_training  # noqa: E402
from agents import q_learning as ql  # noqa: E402
from dashboard_training import (  # noqa: E402
    _run_in_background, evaluate_on_test, new_batch, new_run, parse_seeds, run_batch,
    summary_table, validation_curves)
from evaluation.host import code_version  # noqa: E402

DASHBOARD = Path(__file__).parent.parent / "dashboard.py"
# The reserved test workloads stay untouched by the tests; these stand in for them.
STAND_IN_TEST_SEEDS = range(4_000_000_000, 4_000_000_020)
CONFIG = {"episodes": 60, "alpha": 0.1, "gamma": 0.99, "epsilon_start": 1.0,
          "epsilon_end": 0.05, "seed": 0, "eval_every": 20}


def test_training_saves_the_best_validated_q_table_and_results(tmp_path):
    run = new_run(CONFIG, tmp_path)
    _run_in_background(run)

    assert run["status"] == "finished" and run["episode"] == 60
    assert [episode for episode, _ in run["validation"]] == [20, 40, 60]
    assert run["best_score"] == max(score for _, score in run["validation"])
    q = ql.load_q_table(tmp_path / "q_table_best.json")
    validation = [ql.generate_workload(s) for s in ql.VALIDATION_SEEDS]
    assert np.mean(ql.evaluate_greedy(q, validation)) == pytest.approx(run["best_score"])

    saved = json.loads((tmp_path / "training.json").read_text())
    assert saved["status"] == "finished" and len(saved["returns"]) == 60
    assert saved["config"] == CONFIG and saved["agent_seed"] == 0
    assert saved["code"]["commit"] == code_version()["commit"]
    assert saved["episodes_completed"] == 60 and saved["training_seconds"] > 0
    assert saved["best_episode"] == run["best_episode"]
    assert saved["workload_seeds"]["validation"] == [ql.VALIDATION_SEEDS.start,
                                                     ql.VALIDATION_SEEDS.stop]
    assert saved["workload_seeds"]["test"] == [ql.TEST_SEEDS.start, ql.TEST_SEEDS.stop]
    assert saved["test"] == {}                  # test workloads only on request


def test_test_evaluation_compares_the_best_checkpoint_with_the_heuristics(tmp_path, monkeypatch):
    monkeypatch.setattr(ql, "TEST_SEEDS", STAND_IN_TEST_SEEDS)
    run = new_run(CONFIG, tmp_path)
    _run_in_background(run)
    evaluate_on_test(run)

    saved = json.loads((tmp_path / "training.json").read_text())
    test = [ql.generate_workload(s) for s in ql.TEST_SEEDS]
    assert saved["test"]["q-learning (best validated)"] == pytest.approx(
        -np.mean(ql.evaluate_greedy(run["best_q"], test)))
    assert set(saved["test"]) == {"q-learning (best validated)", *saved["validation_baselines"]}
    assert set(saved["validation_baselines"]) == {"random-valid", "fcfs-backfill", "sjf",
                                                  "best-fit"}


def test_stop_ends_training_after_the_current_episode(tmp_path):
    run = new_run(CONFIG, tmp_path)
    run["stop"].set()
    _run_in_background(run)

    assert run["status"] == "stopped" and run["episode"] == 1
    assert not (tmp_path / "q_table_best.json").exists() and run["test"] == {}
    assert json.loads((tmp_path / "training.json").read_text())["status"] == "stopped"


def test_a_failure_is_recorded_instead_of_raised(tmp_path):
    run = new_run({**CONFIG, "gamma": None}, tmp_path)
    _run_in_background(run)

    assert run["status"] == "failed" and "TypeError" in run["error"]
    assert json.loads((tmp_path / "training.json").read_text())["status"] == "failed"


def test_seed_lists_are_parsed_and_checked():
    assert parse_seeds("0, 1,2,") == [0, 1, 2]
    for text in ("", "0,0", "-1", "a,b"):
        with pytest.raises(ValueError):
            parse_seeds(text)


def test_a_batch_trains_each_seed_like_a_single_run(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_training, "RESULTS", tmp_path)
    config = {key: value for key, value in CONFIG.items() if key != "seed"}
    batch = new_batch(config, [3, 5])
    run_batch(batch)

    assert batch["status"] == "finished"
    assert [run["config"]["seed"] for run in batch["runs"]] == [3, 5]
    assert len({run["out"] for run in batch["runs"]}) == 2
    single = new_run({**config, "seed": 5}, tmp_path / "single")
    _run_in_background(single)
    assert batch["runs"][1]["returns"] == single["returns"]     # independent of seed 3
    assert batch["runs"][1]["best_score"] == single["best_score"]
    for run in batch["runs"]:
        saved = json.loads((run["out"] / "training.json").read_text())
        assert saved["batch"] == {"id": batch["id"], "seeds": [3, 5]}
        assert saved["agent_seed"] == run["config"]["seed"] and saved["test"] == {}
        assert (run["out"] / "q_table_best.json").exists()


def test_stopping_a_batch_keeps_finished_agents_and_starts_no_more(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_training, "RESULTS", tmp_path)
    train = dashboard_training.train_q_learning

    def train_then_press_stop(run):
        train(run)
        run["stop"].set()
    monkeypatch.setattr(dashboard_training, "train_q_learning", train_then_press_stop)
    batch = new_batch({key: value for key, value in CONFIG.items() if key != "seed"}, [0, 1, 2])
    run_batch(batch)

    assert batch["status"] == "stopped" and len(batch["runs"]) == 1
    assert batch["runs"][0]["status"] == "finished"
    assert [p.parent for p in tmp_path.glob("*/q_table_best.json")] == [batch["runs"][0]["out"]]


def test_summary_and_aggregate_curve_use_finished_agents_only():
    def run(seed, status, curve):
        return {"config": {"seed": seed}, "status": status, "best_score": max(s for _, s in curve),
                "best_episode": 10, "elapsed": 2.0, "validation": curve}
    runs = [run(0, "finished", [(10, -5.0), (20, -4.0)]),
            run(1, "finished", [(10, -6.0), (20, -5.0)]),
            run(2, "stopped", [(10, -9.0)])]

    table = summary_table(runs).set_index("agent seed")
    assert table.loc["mean", "best validation waiting time"] == pytest.approx(4.5)
    assert table.loc["sample std", "best validation waiting time"] == pytest.approx(
        np.std([4, 5], ddof=1))
    episodes, mean, std, count = validation_curves(runs)
    assert episodes == [10, 20] and count == 2
    assert mean == pytest.approx([5.5, 4.5]) and std == pytest.approx([np.std([5, 6], ddof=1)] * 2)


def evaluate_button(app):
    return next(b for b in app.button if b.label.startswith("Evaluate best"))


def wait_for(batch):
    deadline = time.monotonic() + 60
    while batch["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.1)


def test_dashboard_starts_training_and_shows_the_test_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_training, "RESULTS", tmp_path)
    monkeypatch.setattr(ql, "TEST_SEEDS", STAND_IN_TEST_SEEDS)
    dashboard_training._current().clear()
    app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    app.sidebar.radio[0].set_value("RL training").run()
    assert not app.exception and app.info
    start, stop = app.sidebar.button
    assert stop.disabled

    app.number_input(key="episodes").set_value(40)
    app.number_input(key="eval_every").set_value(20)
    start.click().run()
    batch = dashboard_training._current()["batch"]
    wait_for(batch)
    app.run()

    run, = batch["runs"]
    assert run["status"] == "finished" and not app.exception and not app.tabs[0].dataframe
    assert not evaluate_button(app).disabled
    evaluate_button(app).click().run()
    assert len(app.tabs[0].dataframe[0].value) == 5
    assert evaluate_button(app).disabled
    assert [p.parent for p in tmp_path.glob("*/q_table_best.json")] == [run["out"]]
    dashboard_training._current().clear()


def test_dashboard_trains_a_batch_and_evaluates_the_saved_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_training, "RESULTS", tmp_path)
    monkeypatch.setattr(ql, "TEST_SEEDS", STAND_IN_TEST_SEEDS)
    dashboard_training._current().clear()
    app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    app.sidebar.radio[0].set_value("RL training").run()
    app.number_input(key="episodes").set_value(40)
    app.number_input(key="eval_every").set_value(20)
    app.radio(key="mode").set_value("Batch").run()
    app.text_input(key="seeds").set_value("0,1").run()
    app.sidebar.button[0].click().run()
    batch = dashboard_training._current()["batch"]
    wait_for(batch)
    app.run()

    assert batch["status"] == "finished" and not app.exception
    summary = app.tabs[0].dataframe[0].value
    assert list(summary["agent seed"]) == ["0", "1", "mean", "sample std"]
    assert not any(b.label.startswith("Evaluate best") for b in app.button)

    assert app.multiselect(key="checkpoints").value == [run["out"].name for run in batch["runs"]]
    evaluate = next(b for b in app.button if b.label.startswith("Evaluate selected"))
    evaluate.click().run()
    assert not app.exception
    out, = (tmp_path / "evaluations").iterdir()
    assert (out / "per_workload.csv").exists()
    # Evaluating the same checkpoints again needs an explicit confirmation.
    evaluate = next(b for b in app.button if b.label.startswith("Evaluate selected"))
    assert evaluate.disabled and app.checkbox(key="allow-repeat")
    dashboard_training._current().clear()
