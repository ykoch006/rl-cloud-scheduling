import json
import time
from pathlib import Path

import numpy as np
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
pytest.importorskip("plotly")

import dashboard_training  # noqa: E402
from agents import q_learning as ql  # noqa: E402
from dashboard_training import _run_in_background, evaluate_on_test, new_run  # noqa: E402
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


def test_dashboard_starts_training_and_shows_the_test_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_training, "RESULTS", tmp_path)
    monkeypatch.setattr(ql, "TEST_SEEDS", STAND_IN_TEST_SEEDS)
    dashboard_training._current().clear()
    app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    app.sidebar.radio[0].set_value("RL training").run()
    assert not app.exception and app.info
    start, stop = app.sidebar.button
    assert stop.disabled

    app.sidebar.number_input[0].set_value(40)
    app.sidebar.number_input[4].set_value(20)
    start.click().run()
    run = dashboard_training._current()["run"]
    deadline = time.monotonic() + 60
    while run["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.1)
    app.run()

    assert run["status"] == "finished" and not app.exception and not app.dataframe
    def evaluate_button():
        return next(b for b in app.button if b.label.startswith("Evaluate"))

    assert not evaluate_button().disabled
    evaluate_button().click().run()
    assert len(app.dataframe[0].value) == 5
    assert evaluate_button().disabled
    assert [p.parent for p in tmp_path.glob("*/q_table_best.json")] == [run["out"]]
    dashboard_training._current().clear()
