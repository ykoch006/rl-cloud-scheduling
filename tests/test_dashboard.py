from pathlib import Path

import pytest

from env.cluster import Cluster
from env.server import Server
from env.simulator import Simulator
from env.workload import instantiate_jobs
from env.workload_generator import generate_workload, profile_config
from evaluation.autoscaling import capacity_summary, compare_controllers
from evaluation.run_details import (
    job_rows,
    scaling_event_rows,
    server_rows,
    server_summary_rows,
)
from evaluation.runner import (
    PRIMARY_POLICIES,
    REFERENCE_POLICIES,
    compare_policies,
    run_policy,
    summarise,
)
from schedulers.best_fit import BestFitScheduler

DASHBOARD = Path(__file__).parent.parent / "dashboard.py"


def medium_specs(seed: int = 3, horizon: int = 100):
    return generate_workload(profile_config("medium", seed, horizon))


# --- Custom capacities -------------------------------------------------------


def test_run_policy_uses_the_given_server_capacity():
    specs = medium_specs()
    servers = [Server(id=i, cpu_capacity=150.0, memory_capacity=96.0) for i in (1, 2, 3)]
    direct = Simulator(Cluster(servers=servers), BestFitScheduler(), instantiate_jobs(specs)).run(
        max_timesteps=200
    )

    metrics = run_policy(specs, BestFitScheduler(), 100, 100, server_count=3,
                         server_cpu=150.0, server_memory=96.0)

    assert metrics.cluster_cpu_utilisation == direct.cluster_cpu_utilisation
    assert ([(j.id, j.server_id, j.start_time) for j in metrics.completed_jobs]
            == [(j.id, j.server_id, j.start_time) for j in direct.completed_jobs])


# --- Run details -------------------------------------------------------------


def test_job_rows_list_every_job_once_with_its_placement():
    metrics = run_policy(medium_specs(), BestFitScheduler(), 100, 0)

    rows = job_rows(metrics)

    assert [row["job"] for row in rows] == list(range(1, metrics.total_jobs + 1))
    for row in rows:
        assert (row["server"] is None) == (row["start"] is None)
        if row["completion"] is not None:
            assert row["completion"] == row["start"] + row["duration"]


def test_server_rows_match_recorded_utilisation_at_every_tick():
    metrics = run_policy(medium_specs(), BestFitScheduler(), 100, 100)
    cpu_by_job = {row["job"]: row["CPU"] for row in job_rows(metrics)}

    # Reference servers have 100 CPU units, so CPU % equals the CPU units reserved.

    for tick in range(metrics.total_duration):
        for row in server_rows(metrics, tick):
            running = [int(i) for i in row["running jobs"].split(", ") if i]
            assert sum(cpu_by_job[i] for i in running) == pytest.approx(row["CPU %"])


def test_server_summary_counts_every_placed_job():
    metrics = run_policy(medium_specs(), BestFitScheduler(), 100, 100)

    rows = server_summary_rows(metrics)

    assert [row["server"] for row in rows] == [1, 2, 3, 4, 5]
    placed = sum(row["server"] is not None for row in job_rows(metrics))
    assert sum(row["jobs placed"] for row in rows) == placed


def test_server_summary_and_scaling_events_from_an_autoscaling_run():
    results = compare_controllers("bursty", [0], 200, 100, controllers=["threshold"])
    metrics = results[0].metrics

    rows = server_summary_rows(metrics)
    assert [row["server"] for row in rows] == list(range(1, 11))
    assert sum(row["active ticks"] for row in rows) == metrics.capacity.active_server_ticks
    events = scaling_event_rows(metrics)
    assert [row["tick"] for row in events] == sorted(row["tick"] for row in events)
    assert sum(row["event"] == "start" for row in events) == metrics.capacity.activations


def test_runs_without_capacity_have_no_scaling_events():
    assert scaling_event_rows(run_policy(medium_specs(), BestFitScheduler(), 100, 0)) == []


# --- Dashboard ---------------------------------------------------------------


def dashboard():
    testing = pytest.importorskip("streamlit.testing.v1")
    return testing.AppTest.from_file(str(DASHBOARD), default_timeout=60).run()


@pytest.mark.parametrize("policy", [*PRIMARY_POLICIES, *REFERENCE_POLICIES])
def test_dashboard_default_run_matches_the_evaluation_runner(policy):
    app = dashboard()
    app.sidebar.selectbox[1].set_value(policy)
    app.sidebar.button[0].click().run()

    shown = app.dataframe[0].value
    policies = {**PRIMARY_POLICIES, **REFERENCE_POLICIES}
    expected = summarise(compare_policies("medium", [0], 500, 500, {policy: policies[policy]}), 500)
    assert shown.to_dict("records") == expected
    assert not app.exception


def test_dashboard_shows_an_error_when_jobs_cannot_fit():
    app = dashboard()
    app.sidebar.number_input[1].set_value(20.0)
    app.sidebar.button[0].click().run()

    assert "do not fit on any server" in app.error[0].value
    assert not app.dataframe


def test_dashboard_fixed_capacity_shows_energy_without_scaling_events():
    app = dashboard()
    app.sidebar.button[0].click().run()

    capacity = app.dataframe[1].value.to_dict("records")[0]
    assert capacity["policy"] == "fixed"
    assert capacity["mean srv"] == 5 and capacity["starts"] == 0
    assert capacity["energy T"] > 0
    assert not app.exception


def test_dashboard_threshold_autoscaling_matches_the_autoscaling_runner():
    app = dashboard()
    app.sidebar.selectbox[1].set_value("fcfs-backfill")
    app.sidebar.selectbox[2].set_value("threshold").run()
    app.sidebar.button[0].click().run()

    expected = compare_controllers("medium", [0], 500, 500, controllers=["threshold"])
    [expected_row] = summarise(expected, 500)
    assert app.dataframe[0].value.to_dict("records") == [{**expected_row,
                                                          "policy": "fcfs-backfill"}]
    assert app.dataframe[1].value.to_dict("records") == capacity_summary(expected, 500)
    events = app.dataframe[2].value
    assert set(events["event"]) <= {"start", "active", "stop", "rejected"}
    assert len(events) > 0
    assert not app.exception


def test_dashboard_reports_invalid_autoscaling_settings():
    app = dashboard()
    app.sidebar.selectbox[2].set_value("threshold").run()
    app.sidebar.number_input[7].set_value(4)          # maximum below the initial 5 servers
    app.sidebar.button[0].click().run()

    assert "Invalid autoscaling settings" in app.error[0].value
    assert not app.dataframe


def test_dashboard_reset_clears_the_results():
    app = dashboard()
    app.sidebar.button[0].click().run()
    app.sidebar.button[1].click().run()

    assert not app.dataframe
