import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("plotly")
pytest.importorskip("streamlit")

import dashboard_benchmarks as view  # noqa: E402
from evaluation.benchmark import Experiment, Scenario, TimingPlan, run_experiment
from evaluation.benchmark_summary import summarise_directory

DASHBOARD = Path(__file__).parent.parent / "dashboard.py"
POLICIES = ["fcfs-backfill", "sjf", "random-valid"]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """A small finished experiment with timing repeats, summarised, under results/small."""
    root = tmp_path_factory.mktemp("results")
    experiment = Experiment(
        name="small",
        scenarios=(Scenario("reference", horizon=100, drain=50),
                   Scenario("servers-10", servers=10, horizon=100, drain=50)),
        workload_seeds=(0, 1, 2),
        policies=tuple(POLICIES),
        random_policy_seeds=(0, 1),
        timing=TimingPlan(scenarios=("reference",), policies=("fcfs-backfill",),
                          workload_seeds=(0,), repeats=2),
    )
    run_experiment(experiment, root / "small", log=lambda _: None)
    summarise_directory(root / "small")
    return root


@pytest.fixture
def copy(results, tmp_path):
    """A writable copy of the small experiment."""
    shutil.copytree(results / "small", tmp_path / "small")
    return tmp_path / "small"


def quality(experiment, scenario, policy):
    return [r for r in experiment["records"] if r["kind"] == "quality"
            and r["spec"]["scenario"]["id"] == scenario and r["spec"]["policy"] == policy]


# --- Discovery and incomplete data ----------------------------------------------------


def test_only_directories_with_a_manifest_are_experiments(results, tmp_path):
    for name in ("b", "a"):
        shutil.copytree(results / "small", tmp_path / name)
    (tmp_path / "not-an-experiment").mkdir()

    assert [p.name for p in view.discover_experiments(tmp_path)] == ["a", "b"]
    assert view.discover_experiments(tmp_path / "missing") == []


def test_current_csvs_are_read_and_match_a_summary_of_the_records(results, copy):
    from_csv = view.load_experiment(results / "small")
    for name in ("summary.csv", "paired.csv", "timing.csv"):
        (copy / name).unlink()

    from_records = view.load_experiment(copy)

    assert from_csv["source"].startswith("summary.csv")
    assert from_records["source"].startswith("the run records")
    columns = ["scenario", "policy", "metric", "n", "median", "q1", "q3"]
    for name in ("summary", "paired"):
        pd.testing.assert_frame_equal(from_csv[name][columns], from_records[name][columns],
                                      check_dtype=False)
    assert len(from_csv["timing"]) == len(from_records["timing"]) == 1


def test_out_of_date_summary_is_replaced_and_missing_runs_are_counted(copy):
    [record] = (copy / "runs").glob("quality_servers-10_sjf_w2_*.json")
    record.unlink()

    experiment = view.load_experiment(copy)

    assert experiment["source"].startswith("the run records")
    counts = view.run_counts(experiment["plan"], experiment["records"]).set_index("kind")
    assert counts.loc["quality", "missing"] == 1
    assert counts.loc["quality", "ok"] == 2 * 3 * 4 - 1
    row = experiment["summary"].query(
        "scenario == 'servers-10' and policy == 'sjf' and metric == 'wait_p95'").iloc[0]
    assert (row["n"], row["missing_seeds"]) == (2, 1)


def test_a_started_experiment_without_records_has_every_run_missing(copy):
    shutil.rmtree(copy / "runs")
    for name in ("summary.csv", "paired.csv", "timing.csv"):
        (copy / name).unlink()

    experiment = view.load_experiment(copy)

    assert experiment["records"] == []
    counts = view.run_counts(experiment["plan"], experiment["records"])
    assert list(counts.columns) == ["kind", "missing"]
    assert counts["missing"].sum() == len(experiment["plan"])
    assert experiment["timing"].empty and experiment["paired"].empty


# --- Sweeps, statistics and filtering ------------------------------------------------


def settings(*changes):
    base = {"id": "reference", "servers": 5, "cpu_load": 0.7, "burst_multiplier": 1.0,
            "candidate_limit": 5}
    return {"reference": base, **{c["id"]: {**base, **c} for c in changes}}


def test_a_sweep_holds_every_other_setting_at_the_reference():
    s = settings({"id": "servers-50", "servers": 50}, {"id": "servers-10", "servers": 10},
                 {"id": "load-0.5", "cpu_load": 0.5}, {"id": "load-0.95", "cpu_load": 0.95},
                 {"id": "big-and-busy", "servers": 10, "cpu_load": 0.95},
                 {"id": "window-10", "candidate_limit": 10})

    assert view.sweep(s, "servers") == ["reference", "servers-10", "servers-50"]
    assert view.sweep(s, "cpu_load") == ["load-0.5", "reference", "load-0.95"]
    assert view.sweep(s, "candidate_limit") == ["reference", "window-10"]
    assert view.sweep(s, "burst_multiplier") == []
    del s["reference"]
    assert view.sweep(s, "servers") == []


def test_points_are_median_and_quartiles_over_workload_seeds(results):
    experiment = view.load_experiment(results / "small")
    s = view.scenarios(experiment["plan"])
    ids = view.sweep(s, "servers")

    rows = view.sweep_rows(experiment["summary"], s, ids, "servers", "queue_mean", POLICIES)

    for _, row in rows.iterrows():
        records = quality(experiment, row["scenario"], row["policy"])
        by_seed = {}
        for r in records:
            by_seed.setdefault(r["spec"]["workload_seed"], []).append(r["quality"]["queue_mean"])
        per_seed = [np.mean(v) for v in by_seed.values()]
        assert row["n"] == 3
        assert [row["q1"], row["median"], row["q3"]] == pytest.approx(
            np.percentile(per_seed, [25, 50, 75]))
    assert len(quality(experiment, "reference", "random-valid")) == 6


def test_policy_filter_selects_rows_and_traces(results):
    experiment = view.load_experiment(results / "small")
    s = view.scenarios(experiment["plan"])

    rows = view.sweep_rows(experiment["summary"], s, ["reference", "servers-10"], "servers",
                           "wait_p95", ["sjf"])
    figure = view.sweep_figure(rows, "servers", "t", "y")

    assert set(rows["policy"]) == {"sjf"}
    assert [trace.name for trace in figure.data] == ["sjf"]
    assert list(figure.data[0].x) == [5, 10]


def test_strict_fcfs_is_labelled_and_drawn_as_a_reference():
    rows = pd.DataFrame([{"servers": 5, "policy": p, "median": 1.0, "q1": 0.5, "q3": 2.0, "n": 3}
                         for p in ("fcfs-strict", "sjf")])

    figure = view.sweep_figure(rows, "servers", "t", "y")

    strict = next(t for t in figure.data if "fcfs-strict" in t.name)
    assert strict.name == "fcfs-strict (reference)" and strict.line.dash == "dash"
    assert list(strict.error_y.array) == [1.0] and list(strict.error_y.arrayminus) == [0.5]


def test_class_waits_are_summarised_per_seed_and_paired_with_fcfs_backfill(results):
    experiment = view.load_experiment(results / "small")

    rows = view.fairness_rows(experiment["records"], "reference", "mean", POLICIES)
    paired = view.fairness_paired_rows(experiment["records"], "reference", "mean", ["sjf"])

    def class_mean(policy):
        by_seed = {}
        for r in quality(experiment, "reference", policy):
            value = r["quality"]["waits_by_cpu_class"]["small"]["mean"]
            by_seed.setdefault(r["spec"]["workload_seed"], []).append(value)
        return {seed: np.mean(v) for seed, v in by_seed.items()}

    for policy in POLICIES:
        row = rows.query("policy == @policy and cpu_class == 'small'").iloc[0]
        assert row["n"] == 3
        assert row["median"] == pytest.approx(np.median(list(class_mean(policy).values())))
    assert list(dict.fromkeys(rows["policy"])) == POLICIES
    sjf, fcfs = class_mean("sjf"), class_mean("fcfs-backfill")
    row = paired.query("cpu_class == 'small'").iloc[0]
    assert set(paired["policy"]) == {"sjf"}
    assert row["mean"] == pytest.approx(np.mean([sjf[s] - fcfs[s] for s in sjf]))


# --- Streamlit -------------------------------------------------------------------------


def app_for(root, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(view, "RESULTS", root)
    app = testing.AppTest.from_file(str(DASHBOARD), default_timeout=120).run()
    app.sidebar.radio[0].set_value("Scalability experiments").run()
    return app


def page_text(app):
    return " ".join(str(e.value) for e in (*app.markdown, *app.caption, *app.info, *app.warning))


def test_view_shows_timing_repeats_and_policy_filter(results, monkeypatch):
    app = app_for(results, monkeypatch)

    assert not app.exception
    assert "uninstrumented timing repeats" not in page_text(app)
    app.sidebar.multiselect[0].set_value(["sjf"]).run()
    assert not app.exception


def test_view_handles_experiments_without_timing_or_records(copy, monkeypatch):
    for path in (copy / "runs").glob("timing_*.json"):
        path.unlink()
    (copy / "timing.csv").unlink()
    shutil.copytree(copy, copy.parent / "empty")
    shutil.rmtree(copy.parent / "empty" / "runs")

    app = app_for(copy.parent, monkeypatch)
    assert not app.exception
    assert "has finished successfully yet" in page_text(app)

    app.sidebar.selectbox[0].select_index(1).run()
    assert not app.exception
    assert "no uninstrumented timing repeats" in page_text(app)


def test_records_from_two_hosts_are_timed_one_host_at_a_time(copy, monkeypatch):
    for path in list((copy / "runs").glob("*_w1_*.json")):
        record = json.loads(path.read_text())
        record["host"]["processor"] = "another processor"
        path.write_text(json.dumps(record))

    app = app_for(copy.parent, monkeypatch)

    assert not app.exception
    assert [s.label for s in app.sidebar.selectbox] == ["Experiment", "Host for timing"]


@pytest.mark.parametrize("name", ["scalability_pilot", "scalability_core",
                                  "scalability_extended"])
def test_view_renders_saved_experiments(name, monkeypatch):
    if not (view.RESULTS / name / "manifest.json").exists():
        pytest.skip(f"no saved results for {name}")
    app = app_for(view.RESULTS, monkeypatch)
    names = [path.name for path in view.discover_experiments(view.RESULTS)]
    app.sidebar.selectbox[0].select_index(names.index(name)).run()

    assert not app.exception
    planned = len(json.loads((view.RESULTS / name / "manifest.json").read_text())["plan"])
    assert f"{planned} planned runs" in page_text(app)
