import json
import math
import sys
from dataclasses import replace

import pytest

import evaluation.benchmark as benchmark
from env.cluster import Cluster
from env.job import Job
from env.server import Server
from env.simulator import Simulator
from env.workload_generator import (
    BurstSchedule,
    expected_offered_load,
    generate_workload,
    profile_config,
)
from evaluation.benchmark import (
    POLICIES,
    STOCHASTIC_POLICIES,
    Experiment,
    RunSpec,
    Scenario,
    TimingPlan,
    burst_recovery,
    execute,
    quality_metrics,
    run_experiment,
    worker_main,
    workload_hash,
)
from evaluation.benchmark_summary import (
    load_records,
    paired_rows,
    per_seed_values,
    summarise_directory,
    summary_rows,
)
from evaluation.runner import run_policy
from schedulers.fcfs import FCFSScheduler


def small(**overrides) -> Scenario:
    return Scenario(**{"id": "small", "horizon": 200, "drain": 100, **overrides})


def spec_for(scenario: Scenario, policy: str, seed: int = 0, **kwargs) -> RunSpec:
    policy_seed = 0 if policy in STOCHASTIC_POLICIES else None
    return RunSpec(scenario, seed, policy, policy_seed, **kwargs)


# --- Fixed-mean load formulas -------------------------------------------------


@pytest.mark.parametrize("servers", [5, 10, 25, 50])
@pytest.mark.parametrize("load", [0.5, 0.7, 0.85, 0.95])
def test_arrival_rate_gives_the_target_expected_cpu_load(servers, load):
    scenario = Scenario("s", servers=servers, cpu_load=load)

    cpu_load, _ = expected_offered_load(scenario.workload_config(0), servers)

    assert cpu_load == pytest.approx(load)


def test_arrival_rate_scales_with_total_capacity_so_job_sizes_stay_fixed():
    assert Scenario("a", servers=25).mean_arrival_rate() == pytest.approx(
        5 * Scenario("b", servers=5).mean_arrival_rate())


def test_calibrated_reference_is_not_the_named_medium_profile():
    medium_load, _ = expected_offered_load(profile_config("medium", 0, 1000))

    assert medium_load == pytest.approx(0.712, abs=1e-3)
    assert Scenario("reference").mean_arrival_rate() < 2.5


@pytest.mark.parametrize("multiplier", [2, 4])
def test_bursts_keep_the_mean_rate_and_follow_the_peak_formula(multiplier):
    scenario = Scenario("b", burst_multiplier=multiplier)
    rate = scenario.mean_arrival_rate()

    config = scenario.workload_config(0)

    assert config.burst.burst_rate == pytest.approx(multiplier * rate)
    assert config.arrival_rate == pytest.approx((rate - 0.2 * multiplier * rate) / 0.8)
    assert config.mean_arrival_rate() == pytest.approx(rate)
    assert expected_offered_load(config)[0] == pytest.approx(0.70)
    assert [t for t in range(100) if config.burst.in_burst(t)] == list(range(80, 100))


def test_multiplier_one_has_no_burst_schedule():
    assert Scenario("s", burst_multiplier=1).workload_config(0).burst is None


@pytest.mark.parametrize("multiplier", [0.5, 5, 8, math.nan, math.inf])
def test_invalid_burst_multipliers_are_rejected(multiplier):
    with pytest.raises(ValueError):
        Scenario("s", burst_multiplier=multiplier)


def test_bursty_horizon_must_be_whole_cycles():
    Scenario("steady", horizon=1050)
    with pytest.raises(ValueError, match="cycles"):
        Scenario("bursty", horizon=1050, burst_multiplier=2)


@pytest.mark.parametrize("field, value", [("servers", 0), ("candidate_limit", 0),
                                          ("cpu_load", 0), ("drain", -1), ("sla_slowdown", 0.5)])
def test_invalid_scenarios_are_rejected(field, value):
    with pytest.raises(ValueError):
        Scenario("s", **{field: value})


def test_integer_and_float_settings_give_the_same_run_id():
    a = RunSpec(Scenario("s", burst_multiplier=4, cpu_load=1), 0, "sjf")
    b = RunSpec(Scenario("s", burst_multiplier=4.0, cpu_load=1.0), 0, "sjf")

    assert a.run_id == b.run_id


def test_realised_load_is_measured_against_actual_capacity():
    record = execute(spec_for(small(servers=10), "fcfs-backfill"))
    specs = generate_workload(small(servers=10).workload_config(0))
    cpu_time = sum(s.cpu_required * s.duration for s in specs)

    assert record["workload"]["realised_cpu_load"] == pytest.approx(cpu_time / (200 * 10 * 100))
    assert record["workload"]["expected_cpu_load"] == pytest.approx(0.70)


# --- Workload identity and fairness -------------------------------------------


def test_workload_depends_on_seed_and_load_but_not_on_policy_or_window():
    hashes = {
        (policy, k): execute(spec_for(small(candidate_limit=k), policy))["workload"]["hash"]
        for policy in ("fcfs-backfill", "random-valid") for k in (5, 10)
    }

    assert len(set(hashes.values())) == 1
    assert execute(spec_for(small(), "sjf", seed=1))["workload"]["hash"] not in hashes.values()


def test_workload_hash_detects_any_change_to_a_job():
    specs = generate_workload(small().workload_config(0))
    changed = (replace(specs[0], cpu_required=specs[0].cpu_required + 1e-9), *specs[1:])

    assert workload_hash(specs) != workload_hash(changed)


def test_results_do_not_depend_on_policy_order():
    scenario = small(cpu_load=0.95)
    forward = {p: execute(spec_for(scenario, p))["outcome_fingerprint"] for p in POLICIES}
    backward = {p: execute(spec_for(scenario, p))["outcome_fingerprint"] for p in reversed(POLICIES)}

    assert forward == backward
    assert len(set(forward.values())) > 1


def test_random_policy_seed_is_separate_from_the_workload_seed():
    a = execute(RunSpec(small(), 0, "random-valid", 0))
    b = execute(RunSpec(small(), 0, "random-valid", 1))

    assert a["workload"]["hash"] == b["workload"]["hash"]
    assert a["policy_generator_seed"] != b["policy_generator_seed"]
    assert a["outcome_fingerprint"] != b["outcome_fingerprint"]


def test_stochastic_policies_need_a_policy_seed_and_others_reject_one():
    with pytest.raises(ValueError):
        RunSpec(small(), 0, "random-valid")
    with pytest.raises(ValueError):
        RunSpec(small(), 0, "sjf", 0)


class WindowRecorder:
    name = "recorder"

    def __init__(self, inner):
        self.inner = inner
        self.candidate_rule = inner.candidate_rule
        self.sizes = []

    def choose(self, candidates, servers):
        self.sizes.append(len(candidates))
        return self.inner.choose(candidates, servers)


@pytest.mark.parametrize("limit", [1, 2, 5, 10])
def test_run_policy_respects_the_candidate_limit(limit):
    specs = generate_workload(small(cpu_load=0.95).workload_config(0))
    recorder = WindowRecorder(FCFSScheduler())

    run_policy(specs, recorder, 200, 100, candidate_limit=limit)

    assert max(recorder.sizes) == limit


def test_run_policy_defaults_are_unchanged():
    specs = generate_workload(small().workload_config(0))
    recorder = WindowRecorder(FCFSScheduler())

    run_policy(specs, recorder, 200, 100)

    assert max(recorder.sizes) == 5


def test_workloads_that_do_not_fit_the_cluster_fail_instead_of_being_changed(tmp_path):
    spec = spec_for(small(server_cpu=20), "fcfs-backfill")
    (tmp_path / "spec.json").write_text(json.dumps(spec.to_dict()))

    worker_main(str(tmp_path / "spec.json"), str(tmp_path / "out.json"))

    record = json.loads((tmp_path / "out.json").read_text())
    assert record["status"] == "error"
    assert "do not fit on any server" in record["error"]
    assert "quality" not in record


# --- Instrumentation and timing -----------------------------------------------


def test_disabling_the_event_log_does_not_change_the_simulation():
    specs = generate_workload(small(cpu_load=0.95).workload_config(0))
    logged = run_policy(specs, FCFSScheduler(), 200, 100)
    silent = run_policy(specs, FCFSScheduler(), 200, 100, record_events=False)

    assert logged == silent


@pytest.mark.parametrize("policy", list(POLICIES))
def test_instrumented_and_plain_runs_produce_identical_schedules(policy):
    scenario = small(cpu_load=0.95, burst_multiplier=4)

    counted = execute(spec_for(scenario, policy))
    plain = execute(spec_for(scenario, policy, kind="timing"))

    assert counted["outcome_fingerprint"] == plain["outcome_fingerprint"]
    assert counted["instrumentation"] == "counted" and plain["instrumentation"] == "none"
    assert plain["quality"] is None and plain["operations"] is None


def test_operation_counts_are_deterministic_and_consistent():
    scenario = small(cpu_load=0.95, servers=7)
    first = execute(spec_for(scenario, "best-fit"))
    second = execute(spec_for(scenario, "best-fit"))
    ops, quality = first["operations"], first["quality"]

    assert ops == second["operations"]
    assert ops["can_fit"]["window"] == ops["queue_inspections"] * 7
    assert ops["can_fit"]["other"] == 0
    assert ops["placements"] == quality["jobs"] - quality["unfinished_queued"] - quality[
        "unfinished_not_arrived"]
    assert ops["choose_calls"] == ops["window_builds"] - ops["empty_queue_windows"] - ops[
        "blocked_windows"]
    assert ops["blocked_windows"] > 0


def test_strict_fcfs_inspects_the_head_of_the_queue_without_filtering():
    ops = execute(spec_for(small(cpu_load=0.95), "fcfs-strict"))["operations"]

    assert ops["can_fit"]["window"] == 0
    assert ops["queue_inspections"] > 0
    assert ops["no_decision"] > 0


def test_host_timing_never_affects_the_simulation(monkeypatch):
    scenario = small(cpu_load=0.95)
    expected = execute(spec_for(scenario, "sjf"))
    clock = iter(range(10**9, 10**15, 7_919_993))
    monkeypatch.setattr(benchmark, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(benchmark, "process_time_ns", lambda: next(clock))

    record = execute(spec_for(scenario, "sjf"))

    assert record["outcome_fingerprint"] == expected["outcome_fingerprint"]
    assert record["quality"] == expected["quality"]
    assert record["operations"] == expected["operations"]
    assert record["timing"] != expected["timing"]


# --- Quality metrics and censoring ----------------------------------------------


def test_quality_metrics_count_censored_and_unfinished_jobs():
    # One job fits at a time: job 1 runs 0-4, job 2 starts at 4, job 3 is still queued at 6.
    scenario = Scenario("t", servers=1, horizon=2, drain=4)
    jobs = [Job(id=i, arrival_time=0, duration=4, cpu_required=60.0, memory_required=4.0)
            for i in range(1, 4)]
    metrics = Simulator(Cluster([Server(1, 100.0, 64.0)]), FCFSScheduler(), jobs).run(6)

    q = quality_metrics(metrics, scenario)

    assert (q["wait_mean"], q["wait_max"]) == (pytest.approx(10 / 3), 6)
    assert q["completed_by_horizon"] == 0
    assert q["completed_by_end"] == pytest.approx(1 / 3)
    assert (q["unfinished_queued"], q["unfinished_running"], q["unfinished_not_arrived"]) == (1, 1, 0)
    assert q["drain_limit_reached"]
    assert q["queue_at_horizon"] == 2 and q["queue_peak"] == 2
    assert q["sla_violation_upper"] >= q["sla_violation_rate"]
    assert q["waits_by_cpu_class"]["large"]["jobs"] == 3
    assert q["burst_cycles"] is None


def test_complete_runs_have_no_unknown_sla_outcomes():
    q = execute(spec_for(small(), "fcfs-backfill"))["quality"]

    assert q["completed_by_end"] == 1
    assert q["sla_violation_upper"] == q["sla_violation_rate"]
    assert not q["drain_limit_reached"]
    assert q["arrived"] == q["jobs"]


def test_burst_recovery_is_measured_per_cycle():
    schedule = BurstSchedule(period=10, burst_start=8, burst_length=2, burst_rate=5.0)
    queue = [0, 0, 0, 0, 0, 0, 0, 1, 5, 6,
             4, 1, 3, 3, 3, 3, 3, 3, 7, 9]

    cycles = burst_recovery(queue, schedule, horizon=20)

    assert cycles[0] == {"cycle": 0, "baseline": 1, "peak": 6, "recovery_ticks": 1}
    assert cycles[1] == {"cycle": 1, "baseline": 3, "peak": 9, "recovery_ticks": 0}


def test_unrecovered_burst_cycles_are_reported_as_none():
    schedule = BurstSchedule(period=10, burst_start=8, burst_length=2, burst_rate=5.0)
    queue = [0] * 8 + [4, 8] + [6] * 8 + [9, 9, 9, 9]

    assert burst_recovery(queue, schedule, horizon=10)[0]["recovery_ticks"] is None


# --- Runner: subprocesses, failures and resume ----------------------------------


def tiny_experiment(**overrides) -> Experiment:
    settings = {
        "name": "tiny",
        "scenarios": (Scenario("tiny", horizon=100, drain=50),),
        "workload_seeds": (0,),
        "policies": ("fcfs-backfill", "random-valid"),
        "timeout_seconds": 120,
    }
    return Experiment(**{**settings, **overrides})


def read_attempts(out):
    return [json.loads(line) for line in (out / "attempts.jsonl").read_text().splitlines()]


def saved_records(out):
    return load_records(out, json.loads((out / "manifest.json").read_text())["plan"])


def test_experiment_plan_uses_balanced_seed_blocks_and_rotates_policy_order():
    experiment = tiny_experiment(
        scenarios=(Scenario("a"), Scenario("b", servers=10)),
        workload_seeds=(0, 1),
        policies=("fcfs-backfill", "sjf", "best-fit"),
    )

    plan = experiment.plan()

    assert [s.workload_seed for s in plan] == [0] * 6 + [1] * 6
    orders = [tuple(s.policy for s in plan[i:i + 3]) for i in range(0, 12, 3)]
    assert len(set(orders)) == 3
    assert all(sorted(order) == sorted(experiment.policies) for order in orders)


def test_experiment_files_resolve_to_the_expected_tiers():
    pilot = Experiment.from_file("experiments/scalability_pilot.json")
    core = Experiment.from_file("experiments/scalability_core.json")
    extended = Experiment.from_file("experiments/scalability_extended.json")

    def quality_runs(experiment):
        return sum(s.kind == "quality" for s in experiment.plan())

    assert quality_runs(pilot) == 48
    assert quality_runs(core.with_seeds(range(5))) == 150
    assert quality_runs(core) == 300
    assert quality_runs(extended) == 660
    assert {s.id for s in pilot.scenarios} < {s.id for s in extended.scenarios}


def test_run_records_resume_and_summary(tmp_path, capsys):
    experiment = tiny_experiment(
        timing=TimingPlan(scenarios=("tiny",), policies=("fcfs-backfill",),
                          workload_seeds=(0,), repeats=2))

    run_experiment(experiment, tmp_path, log=lambda _: None)
    run_experiment(experiment, tmp_path, log=lambda _: None)

    records = saved_records(tmp_path)
    assert len(records) == 4 and {r["status"] for r in records} == {"ok"}
    assert len(read_attempts(tmp_path)) == 4
    assert all(r["code"]["source_hash"] and r["host"]["python"] for r in records)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert [p["run_id"] for p in manifest["plan"]] == [s.run_id for s in experiment.plan()]

    summarise_directory(tmp_path)
    assert "schedules identical: True" in capsys.readouterr().out
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "timing.csv").exists()


def test_timeouts_are_recorded_without_metrics_and_retried_only_on_request(tmp_path):
    sleeper = (sys.executable, "-c", "import time; time.sleep(30)")
    experiment = tiny_experiment(policies=("fcfs-backfill",))

    run_experiment(experiment, tmp_path, timeout=1, command=sleeper, log=lambda _: None)
    run_experiment(experiment, tmp_path, timeout=1, command=sleeper, log=lambda _: None)
    [record] = saved_records(tmp_path)
    assert record["status"] == "timeout" and record["attempt"] == 1
    assert "quality" not in record and "timing" not in record

    run_experiment(experiment, tmp_path, timeout=1, command=sleeper, retry_failed=True,
                   log=lambda _: None)
    assert [a["attempt"] for a in read_attempts(tmp_path)] == [1, 2]


def test_crashed_workers_are_recorded_with_their_exit_code(tmp_path):
    crasher = (sys.executable, "-c", "import sys; sys.exit(3)")

    run_experiment(tiny_experiment(policies=("sjf",)), tmp_path, command=crasher,
                   log=lambda _: None)

    [record] = saved_records(tmp_path)
    assert (record["status"], record["returncode"]) == ("crashed", 3)


def test_records_from_different_code_are_not_reused(tmp_path):
    experiment = tiny_experiment(policies=("sjf",))
    run_experiment(experiment, tmp_path, log=lambda _: None)
    [path] = (tmp_path / "runs").glob("*.json")
    record = json.loads(path.read_text())
    record["code"]["source_hash"] = "something-else"
    path.write_text(json.dumps(record))

    with pytest.raises(RuntimeError, match="different source code"):
        run_experiment(experiment, tmp_path, log=lambda _: None)


def test_summary_ignores_records_outside_the_current_plan(tmp_path):
    run_experiment(tiny_experiment(policies=("sjf",), workload_seeds=(0, 1)), tmp_path,
                   log=lambda _: None)
    smaller = tiny_experiment(policies=("sjf",), workload_seeds=(0,))
    run_experiment(smaller, tmp_path, log=lambda _: None)

    plan = json.loads((tmp_path / "manifest.json").read_text())["plan"]
    rows = summary_rows(plan, saved_records(tmp_path))

    p95 = next(r for r in rows if r["metric"] == "wait_p95")
    assert (p95["n"], p95["expected_seeds"], p95["missing_seeds"]) == (1, 1, 0)
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


# --- Summaries --------------------------------------------------------------------


def quality_record(scenario, policy, seed, policy_seed=None):
    return execute(RunSpec(scenario, seed, policy, policy_seed))


def test_stochastic_replicates_are_averaged_within_each_workload_seed():
    scenario = small(cpu_load=0.95)
    records = [quality_record(scenario, "random-valid", 0, p) for p in (0, 1)]

    [values] = per_seed_values(records).values()

    assert list(values) == [0]
    assert values[0]["wait_mean"] == pytest.approx(
        (records[0]["quality"]["wait_mean"] + records[1]["quality"]["wait_mean"]) / 2)


def test_summary_reports_missing_seeds_and_failures_instead_of_zeros():
    scenario = small()
    plan = [{"run_id": s.run_id, **s.to_dict()}
            for s in (RunSpec(scenario, seed, "sjf") for seed in (0, 1, 2))]
    ok = quality_record(scenario, "sjf", 0)
    failed = {"run_id": plan[1]["run_id"], "kind": "quality", "status": "timeout",
              "spec": plan[1]}

    rows = summary_rows(plan, [ok, failed])

    p95 = next(r for r in rows if r["metric"] == "wait_p95")
    assert (p95["n"], p95["expected_seeds"], p95["missing_seeds"]) == (1, 3, 2)
    assert (p95["runs_ok"], p95["runs_failed"], p95["runs_unattempted"]) == (1, 1, 1)
    assert p95["median"] == ok["quality"]["wait_p95"]


def test_paired_differences_use_the_same_workload_seeds():
    scenario = small(cpu_load=0.95)
    records = [quality_record(scenario, p, s) for p in ("fcfs-backfill", "sjf") for s in (0, 1)]
    records.append(quality_record(scenario, "sjf", 2))

    row = next(r for r in paired_rows(records) if r["metric"] == "wait_p95")

    diffs = [records[2 + s]["quality"]["wait_p95"] - records[s]["quality"]["wait_p95"]
             for s in (0, 1)]
    assert row["n"] == 2
    assert row["mean"] == pytest.approx(sum(diffs) / 2)
