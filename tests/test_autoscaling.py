import pytest

from env.autoscaler import (
    FixedCapacityController,
    ScalingView,
    ThresholdConfig,
    ThresholdController,
)
from env.capacity import CapacityConfig, CapacityManager, ScalingAction
from env.cluster import Cluster
from env.energy import EnergyMeter, EnergyModel, TimeOfUsePrice
from env.gym_env import NOOP_ACTION, OBSERVATION_SIZE, CloudSchedulingEnv
from env.job import Job, JobStatus
from env.server import ServerState
from env.simulator import Simulator
from env.workload import instantiate_jobs
from env.workload_generator import generate_workload, profile_config, reference_servers
from evaluation.autoscaling import (
    MODE_SEEDS,
    capacity_summary,
    compare_controllers,
    main,
    paired_differences,
    run_with_capacity,
)
from evaluation.benchmark import outcome_fingerprint
from evaluation.runner import PRIMARY_POLICIES, RunResult, run_policy, summarise
from schedulers.fcfs import FCFSScheduler

UP, DOWN, HOLD = ScalingAction.SCALE_UP, ScalingAction.SCALE_DOWN, ScalingAction.HOLD


class Scripted:
    """Autoscaler that plays back fixed actions and keeps every view it was shown."""

    name = "scripted"

    def __init__(self, plan: dict[int, ScalingAction]) -> None:
        self.plan = plan
        self.views: list[ScalingView] = []

    def decide(self, view: ScalingView) -> ScalingAction:
        self.views.append(view)
        return self.plan.get(view.time, HOLD)


def scripted_simulator(jobs, plan, slots=3, initial=1, delay=2, horizon=5, price=None,
                       starting_power=0.5, interval=1, cooldown=0):
    cluster = Cluster(servers=reference_servers(slots))
    config = CapacityConfig(initial, 1, slots, delay, interval, cooldown)
    controller = Scripted(plan)
    meter = EnergyMeter(EnergyModel(starting_power=starting_power), horizon, price)
    simulator = Simulator(cluster, FCFSScheduler(), jobs, capacity=CapacityManager(cluster, config),
                          autoscaler=controller, energy=meter)
    return simulator, controller


def two_jobs():
    return [Job(id=1, arrival_time=0, duration=10, cpu_required=100.0, memory_required=1.0),
            Job(id=2, arrival_time=0, duration=1, cpu_required=50.0, memory_required=1.0)]


# --- Hand-worked trace -----------------------------------------------------------
#
# Three slots, one active, startup delay 2, power idle 0.6 / peak 1.0 / starting
# 0.5. Job 1 fills server 1 for ticks 0-9. Job 2 needs 50 CPU and cannot start
# until the server started at tick 0 is active at tick 2.
#
#   tick  server 1    server 2         server 3   E(t)
#   0     1.0 (busy)  0.5 (starting)   0          1.5
#   1     1.0         0.5 (starting)   0          1.5
#   2     1.0         0.8 (job 2)      0          1.8
#   3-9   1.0         0.6 (idle)       0          1.6 each
#
# Run energy 16.0, startup energy 1.0, horizon (T = 5) 8.0, drain 8.0.


def test_hand_worked_trace_of_lifecycle_timing_and_energy():
    jobs = two_jobs()
    simulator, controller = scripted_simulator(jobs, {0: UP})

    metrics = simulator.run(100)

    assert jobs[0].start_time == 0 and jobs[1].start_time == 2
    assert jobs[1].server_id == 2 and jobs[1].completion_time == 3
    assert metrics.total_duration == 10
    assert metrics.energy.energy == pytest.approx([1.5, 1.5, 1.8] + [1.6] * 7)
    assert metrics.energy.run_energy == pytest.approx(16.0)
    assert metrics.energy.startup_energy == pytest.approx(1.0)
    assert metrics.energy.horizon_energy == pytest.approx(8.0)
    assert metrics.energy.drain_energy == pytest.approx(8.0)
    assert metrics.capacity.active_servers == [1, 1] + [2] * 8
    assert metrics.capacity.starting_servers == [1, 1] + [0] * 8
    assert metrics.capacity.active_server_ticks == 18
    assert metrics.cluster_cpu_utilisation == pytest.approx([1.0, 1.0, 0.75] + [0.5] * 7)
    assert [(e.time, e.kind, e.server_id) for e in metrics.capacity.events] == [
        (0, "start", 2), (2, "active", 2)]
    assert (0, "Server 2 starting") in simulator.events
    assert (2, "Server 2 active") in simulator.events


def test_hand_worked_trace_energy_cost_with_a_price_schedule():
    price = TimeOfUsePrice(period=4, peak_start=2, peak_length=2, peak_factor=3.0)
    simulator, _ = scripted_simulator(two_jobs(), {0: UP}, price=price)
    metrics = simulator.run(100)
    assert metrics.energy.run_cost == pytest.approx(29.2)
    assert metrics.energy.run_energy == pytest.approx(16.0)


def test_scaling_view_reports_lifecycle_and_only_past_measurements():
    simulator, controller = scripted_simulator(two_jobs(), {0: UP})
    simulator.run(100)

    first, second, third = controller.views[:3]
    assert first.time == 0 and first.recent_queue_length == ()
    assert first.can_scale_up and not first.can_scale_down
    assert second.starting_servers == 1 and second.active_servers == 1
    assert second.recent_cpu_utilisation == (1.0,)
    assert second.recent_queue_length == (1,)
    assert third.active_servers == 2 and third.starting_servers == 0
    assert second.recent_active_servers == third.recent_active_servers == (1,)
    assert controller.views[3].recent_active_servers == (2,)


def test_startup_delay_zero_lets_a_new_server_take_jobs_in_the_same_tick():
    jobs = two_jobs()
    simulator, _ = scripted_simulator(jobs, {0: UP}, delay=0)
    simulator.run(100)
    assert jobs[1].start_time == 0 and jobs[1].server_id == 2


def test_pending_activation_at_termination_is_reported_and_charged():
    jobs = [Job(id=1, arrival_time=0, duration=3, cpu_required=10.0, memory_required=1.0)]
    simulator, _ = scripted_simulator(jobs, {1: UP}, slots=2, delay=5, starting_power=0.6)

    metrics = simulator.run(100)

    assert metrics.total_duration == 3
    assert metrics.capacity.final_starting == 1
    assert metrics.capacity.activations == 1
    assert [e.kind for e in metrics.capacity.events] == ["start"]
    assert metrics.energy.startup_energy == pytest.approx(2 * 0.6)


def test_manual_scaling_requests_between_arrivals_and_scheduling():
    cluster = Cluster(servers=reference_servers(3))
    capacity = CapacityManager(cluster, CapacityConfig(1, 1, 3, 0, 1, 0))
    jobs = two_jobs()
    simulator = Simulator(cluster, FCFSScheduler(), jobs, capacity=capacity)

    simulator.start_tick()
    assert simulator.request_scaling(UP)
    assert not simulator.request_scaling(UP)      # one request per tick
    window = simulator.candidate_window()
    assert simulator.place(window[0], cluster.servers[0], window)
    window = simulator.candidate_window()
    assert simulator.place(window[0], cluster.servers[1], window)
    simulator.finish_tick()

    assert jobs[1].server_id == 2
    assert capacity.log.rejected_requests == 1


def test_scaling_requests_outside_the_scaling_phase_are_refused():
    cluster = Cluster(servers=reference_servers(3))
    capacity = CapacityManager(cluster, CapacityConfig(1, 1, 3, 0, 1, 0))
    simulator = Simulator(cluster, FCFSScheduler(), two_jobs(), capacity=capacity)

    with pytest.raises(RuntimeError):            # before start_tick
        simulator.request_scaling(UP)
    simulator.start_tick()
    window = simulator.candidate_window()
    simulator.place(window[0], cluster.servers[0], window)
    with pytest.raises(RuntimeError):            # after a placement
        simulator.request_scaling(UP)
    simulator.finish_tick()
    with pytest.raises(RuntimeError):            # between ticks
        simulator.request_scaling(UP)
    assert capacity.log.activations == 0 and capacity.log.rejected_requests == 0


def test_a_scheduler_cannot_place_on_an_inactive_server():
    cluster = Cluster(servers=reference_servers(2))
    CapacityManager(cluster, CapacityConfig(1, 1, 2, 0, 1, 0))
    simulator = Simulator(cluster, FCFSScheduler(), two_jobs()[:1])
    simulator.start_tick()
    window = simulator.candidate_window()

    assert not simulator.place(window[0], cluster.servers[1], window)
    assert simulator.metrics.rejected_placements == 1


def test_invalid_simulator_wiring_is_rejected():
    cluster = Cluster(servers=reference_servers(2))
    other = Cluster(servers=reference_servers(2))
    capacity = CapacityManager(other, CapacityConfig(1, 1, 2))
    with pytest.raises(ValueError, match="capacity manager"):
        Simulator(cluster, FCFSScheduler(), [], autoscaler=FixedCapacityController())
    with pytest.raises(ValueError, match="different cluster"):
        Simulator(cluster, FCFSScheduler(), [], capacity=capacity)
    with pytest.raises(RuntimeError):
        Simulator(cluster, FCFSScheduler(), []).request_scaling(UP)


# --- Threshold controller --------------------------------------------------------


def view(time=5, active=5, starting=0, cpu=(0.5,), memory=None, queue=(0,), up=True, down=True,
         history=None):
    memory = tuple(0.0 for _ in cpu) if memory is None else memory
    history = tuple(active for _ in cpu) if history is None else history
    return ScalingView(
        time=time, active_servers=active, starting_servers=starting,
        can_scale_up=up, can_scale_down=down, recent_cpu_utilisation=tuple(cpu),
        recent_memory_utilisation=tuple(memory),
        recent_queue_length=tuple(queue), recent_active_servers=tuple(history),
    )


def test_threshold_holds_without_history():
    assert ThresholdController().decide(view(time=0, cpu=(), queue=())) is HOLD


def test_threshold_scales_up_on_mean_utilisation():
    assert ThresholdController().decide(view(cpu=(0.8, 0.8))) is UP
    assert ThresholdController().decide(view(cpu=(0.9, 0.69))) is HOLD
    assert ThresholdController().decide(view(cpu=(0.1,), memory=(0.85,))) is UP


def test_threshold_scales_up_on_backlog_per_server():
    assert ThresholdController().decide(view(queue=(5, 5))) is UP
    assert ThresholdController().decide(view(queue=(4, 5))) is HOLD


def test_threshold_counts_starting_servers_as_provisioned_capacity():
    # 0.9 of 5 active servers is 0.75 of the 6 that are active or starting.
    assert ThresholdController().decide(view(cpu=(0.9,), starting=1)) is HOLD
    assert ThresholdController().decide(view(queue=(6,), starting=1)) is UP


def test_threshold_holds_when_scaling_up_is_not_allowed():
    assert ThresholdController().decide(view(cpu=(0.95,), up=False)) is HOLD


def test_threshold_scales_down_after_consecutive_low_decisions():
    controller = ThresholdController()
    low = dict(active=6, cpu=(0.4, 0.5))          # 0.5 x 6 / 5 = 0.6: low
    assert controller.decide(view(time=5, **low)) is HOLD
    assert controller.decide(view(time=10, **low)) is HOLD
    assert controller.decide(view(time=15, **low)) is DOWN
    assert controller.decide(view(time=20, **low)) is HOLD   # streak starts again


def test_threshold_does_not_scale_down_with_a_queue_or_high_peak():
    for blocker in (dict(queue=(0, 1)), dict(cpu=(0.2, 0.51))):
        controller = ThresholdController()
        for t in (5, 10, 15, 20):
            assert controller.decide(view(time=t, active=6, **{"cpu": (0.2,), **blocker})) is HOLD


def test_threshold_restarts_the_scale_down_streak_when_capacity_changes():
    controller = ThresholdController()
    controller.decide(view(time=5, active=7, cpu=(0.1,)))
    controller.decide(view(time=10, active=7, cpu=(0.1,)))
    assert controller.decide(view(time=15, active=6, cpu=(0.1,))) is HOLD
    assert controller.decide(view(time=20, active=6, cpu=(0.1,))) is HOLD
    assert controller.decide(view(time=25, active=6, cpu=(0.1,))) is DOWN


@pytest.mark.parametrize("resource", ["cpu", "memory"])
def test_threshold_rescales_each_measurement_by_the_servers_active_when_it_was_taken(resource):
    # Five servers were 85% busy and a sixth became active at this decision
    # tick: that demand fills 0.85 x 5 / 6 = 0.71 of six servers, below 0.80.
    idle, busy = (0.0,) * 5, (0.85,) * 5
    load = dict(cpu=busy, memory=idle) if resource == "cpu" else dict(cpu=idle, memory=busy)
    assert ThresholdController().decide(view(active=6, history=(5,) * 5, **load)) is HOLD
    assert ThresholdController().decide(view(active=5, history=(5,) * 5, **load)) is UP


def test_threshold_pressure_with_capacity_added_part_way_through_the_window():
    # Demand 4.75, 4.75, 4.8, 4.8, 4.8 servers: a mean of 0.797 of six servers.
    cpu, history = (0.95, 0.95, 0.80, 0.80, 0.80), (5, 5, 6, 6, 6)
    assert ThresholdController().decide(view(active=6, cpu=cpu, history=history)) is HOLD
    assert ThresholdController().decide(view(active=6, cpu=cpu, history=(6,) * 5)) is UP


@pytest.mark.parametrize("cpu, history, expected", [
    # Capacity rose in the window: peak demand 0.58 x 5 = 2.9 servers, 0.58 of
    # five, so one server can go; 0.58 read as six-server utilisation could not.
    ((0.58, 0.58, 0.40, 0.40, 0.40), (5, 5, 6, 6, 6), DOWN),
    ((0.58, 0.58, 0.40, 0.40, 0.40), (6,) * 5, HOLD),
    # Capacity fell in the window: peak demand 0.45 x 6 = 2.7 servers, 0.675 of
    # four, so no server can go; 0.45 read as five-server utilisation could.
    ((0.45, 0.45, 0.45, 0.45, 0.45), (6, 6, 5, 5, 5), HOLD),
    ((0.45, 0.45, 0.45, 0.45, 0.45), (5,) * 5, DOWN),
])
def test_threshold_projects_scale_down_from_peak_demand_in_servers(cpu, history, expected):
    controller = ThresholdController()
    active = history[-1]
    decisions = [controller.decide(view(time=t, active=active, cpu=cpu, history=history))
                 for t in (5, 10, 15)]
    assert decisions == [HOLD, HOLD, expected]


def test_threshold_does_not_rescale_up_when_a_started_server_becomes_active():
    # Server 1 is 90% busy throughout. The server requested at tick 5 is
    # active from tick 10; the 90% measured on one server then means 45% of
    # two, so no third server is started even with no cooldown.
    cluster = Cluster(servers=reference_servers(3))
    capacity = CapacityManager(cluster, CapacityConfig(1, 1, 3, 5, 5, 0))
    job = Job(id=1, arrival_time=0, duration=40, cpu_required=90.0, memory_required=1.0)
    simulator = Simulator(cluster, FCFSScheduler(), [job], capacity=capacity,
                          autoscaler=ThresholdController())
    metrics = simulator.run(30)

    assert metrics.capacity.activations == 1
    assert metrics.capacity.active_servers[9:11] == [1, 2]
    assert metrics.capacity.peak_active == 2


def test_threshold_never_scales_down_while_a_server_is_starting():
    controller = ThresholdController()
    for t in (5, 10, 15, 20):
        assert controller.decide(view(time=t, active=6, starting=1, cpu=(0.1,))) is HOLD


@pytest.mark.parametrize("kwargs", [
    {"scale_down_utilisation": 0.8}, {"scale_up_backlog": -1.0}, {"scale_down_decisions": 0},
])
def test_invalid_threshold_configurations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ThresholdConfig(**kwargs)


def test_threshold_decisions_do_not_depend_on_future_arrivals():
    specs = generate_workload(profile_config("bursty", 4, 400))
    cut = 250
    prefix = tuple(spec for spec in specs if spec.arrival_time < cut)

    def events(workload):
        metrics = run_with_capacity(workload, FCFSScheduler(), ThresholdController(), 400, 0)
        return [e for e in metrics.capacity.events if e.time < cut]

    assert events(specs) == events(prefix)
    assert events(specs)


# --- Whole runs ------------------------------------------------------------------


def threshold_simulator(profile, seed, horizon, simulator_class=Simulator):
    specs = generate_workload(profile_config(profile, seed, horizon))
    cluster = Cluster(servers=reference_servers(10))
    capacity = CapacityManager(cluster, CapacityConfig())
    return simulator_class(cluster, FCFSScheduler(), instantiate_jobs(specs), capacity=capacity,
                           autoscaler=ThresholdController(),
                           energy=EnergyMeter(EnergyModel(), horizon)), specs


class CheckedSimulator(Simulator):
    """Checks, in every tick before jobs advance, that each running job stays where it started."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.placed_on: dict[int, int] = {}

    def finish_tick(self) -> None:
        for server in self.cluster.servers:
            for job in server.running_jobs:
                assert server.state is ServerState.ACTIVE
                assert job.status is JobStatus.RUNNING
                assert self.placed_on.setdefault(job.id, server.id) == server.id == job.server_id
        super().finish_tick()


@pytest.mark.parametrize("profile", ["heavy", "bursty"])
def test_no_job_is_lost_duplicated_migrated_or_interrupted(profile):
    simulator, specs = threshold_simulator(profile, 1, 300, CheckedSimulator)
    metrics = simulator.run(600)
    placed_on = simulator.placed_on

    assert metrics.capacity.activations > 0 and metrics.capacity.deactivations > 0
    ids = [job.id for job in metrics.completed_jobs + metrics.unfinished_jobs]
    assert sorted(ids) == [spec.id for spec in specs]
    for job in metrics.completed_jobs:
        assert job.completion_time == job.start_time + job.duration
        assert placed_on[job.id] == job.server_id


def test_utilisation_is_relative_to_the_servers_active_in_each_tick():
    simulator, _ = threshold_simulator("bursty", 2, 300)
    metrics = simulator.run(600)
    active = metrics.capacity.active_servers
    assert max(active) > min(active)
    for t, utilisation in enumerate(metrics.cluster_cpu_utilisation):
        reserved = sum(series[t] for series in metrics.server_cpu_utilisation.values())
        assert utilisation == pytest.approx(reserved / active[t])


def test_run_energy_decomposes_into_idle_reserved_and_startup_parts():
    simulator, specs = threshold_simulator("bursty", 3, 300)
    metrics = simulator.run(800)
    assert not metrics.unfinished_jobs
    reserved_cpu_time = sum(spec.cpu_required * spec.duration for spec in specs) / 100.0
    expected = (0.6 * metrics.capacity.active_server_ticks + 0.4 * reserved_cpu_time
                + 0.6 * metrics.capacity.starting_server_ticks)
    assert metrics.energy.run_energy == pytest.approx(expected)
    assert metrics.energy.startup_energy == pytest.approx(
        0.6 * metrics.capacity.starting_server_ticks)
    assert len(metrics.energy.energy) == metrics.total_duration


def test_runs_are_reproducible():
    def run():
        simulator, _ = threshold_simulator("heavy", 5, 300)
        metrics = simulator.run(600)
        return (outcome_fingerprint(metrics), metrics.capacity.events, metrics.energy.energy,
                simulator.events)

    assert run() == run()


def test_empty_workload_ends_immediately_and_pads_the_horizon():
    metrics = run_with_capacity((), FCFSScheduler(), ThresholdController(), 7, 10)
    assert metrics.total_duration == 0
    assert metrics.energy.run_energy == 0
    assert metrics.energy.horizon_energy == pytest.approx(5 * 0.6 * 7)
    assert metrics.capacity.mean_active_over(7) == 5


def test_truncated_runs_record_unfinished_jobs():
    specs = generate_workload(profile_config("heavy", 0, 200))
    metrics = run_with_capacity(specs, FCFSScheduler(), ThresholdController(), 200, 0)
    assert metrics.total_duration == 200
    assert metrics.unfinished_count > 0
    assert metrics.completed_count + metrics.unfinished_count == len(specs)
    assert len(metrics.energy.energy) == 200
    assert metrics.energy.drain_energy == 0


# --- Fixed-capacity equivalence --------------------------------------------------


@pytest.mark.parametrize("policy", list(PRIMARY_POLICIES))
@pytest.mark.parametrize("profile, drain", [("heavy", 200), ("bursty", 0), ("light", 100)])
def test_fixed_controller_reproduces_the_fixed_capacity_simulator_exactly(policy, profile, drain):
    specs = generate_workload(profile_config(profile, 2, 300))
    make = PRIMARY_POLICIES[policy]
    reference = run_policy(specs, make(2), 300, drain)
    dynamic = run_with_capacity(specs, make(2), FixedCapacityController(), 300, drain)

    assert outcome_fingerprint(dynamic) == outcome_fingerprint(reference)
    assert dynamic.queue_length == reference.queue_length
    assert dynamic.cluster_cpu_utilisation == reference.cluster_cpu_utilisation
    assert dynamic.cluster_memory_utilisation == reference.cluster_memory_utilisation
    assert dynamic.rejected_placements == reference.rejected_placements
    for server_id in range(1, 6):
        assert (dynamic.server_cpu_utilisation[server_id]
                == reference.server_cpu_utilisation[server_id])
    assert summarise([RunResult(policy, 2, dynamic)], 300) == summarise(
        [RunResult(policy, 2, reference)], 300)
    assert dynamic.capacity.active_servers == [5] * dynamic.total_duration
    assert dynamic.capacity.events == []


def test_simulator_without_capacity_manager_records_no_capacity_or_energy():
    metrics = run_policy(generate_workload(profile_config("light", 0, 50)), FCFSScheduler(), 50, 50)
    assert metrics.capacity is None and metrics.energy is None


def test_scheduling_only_environment_is_unchanged():
    env = CloudSchedulingEnv("medium", horizon=50, drain=50)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBSERVATION_SIZE,) == (47,)
    assert env.action_space.n == NOOP_ACTION + 1 == 26
    assert env.simulator.capacity is None and env.simulator.energy is None
    assert len(env.servers) == 5 and all(s.state is ServerState.ACTIVE for s in env.servers)


# --- Evaluation runner -----------------------------------------------------------


def test_controllers_are_compared_on_identical_workloads():
    results = compare_controllers("bursty", [0, 1], 200, 100)

    assert [(r.policy, r.workload_seed) for r in results] == [
        ("fixed", 0), ("threshold", 0), ("fixed-max", 0),
        ("fixed", 1), ("threshold", 1), ("fixed-max", 1)]
    for seed in (0, 1):
        fixed, threshold, reference = (r.metrics for r in results if r.workload_seed == seed)
        jobs = lambda m: sorted((j.id, j.arrival_time, j.duration, j.cpu_required)
                                for j in m.completed_jobs + m.unfinished_jobs)
        assert jobs(fixed) == jobs(threshold) == jobs(reference)
        assert fixed.energy.model == threshold.energy.model == reference.energy.model
        assert fixed.capacity.active_servers[0] == threshold.capacity.active_servers[0] == 5
        assert set(reference.capacity.active_servers) == {10}
        assert reference.capacity.activations == reference.capacity.deactivations == 0


def test_ten_server_reference_matches_a_plain_ten_server_run():
    specs = generate_workload(profile_config("heavy", 3, 200))
    reference = next(r.metrics for r in compare_controllers("heavy", [3], 200, 100)
                     if r.policy == "fixed-max")
    plain = run_policy(specs, PRIMARY_POLICIES["fcfs-backfill"](3), 200, 100, server_count=10)
    assert outcome_fingerprint(reference) == outcome_fingerprint(plain)


def test_capacity_summary_and_paired_differences():
    results = compare_controllers("heavy", [0, 1], 200, 100)
    rows = {row["policy"]: row for row in capacity_summary(results, 200)}

    assert rows["fixed"]["mean srv"] == 5 and rows["fixed"]["starts"] == 0
    assert rows["fixed"]["energy T"] == pytest.approx(
        sum(r.metrics.energy.horizon_energy for r in results if r.policy == "fixed") / 2)
    assert rows["threshold"]["peak srv"] > 5
    paired = {row["measure"]: row for row in paired_differences(results)}
    assert paired["energy T"]["seeds"] == 2
    by = {(r.policy, r.workload_seed): r.metrics for r in results}
    expected = sum(by[("threshold", s)].energy.run_energy - by[("fixed", s)].energy.run_energy
                   for s in (0, 1)) / 2
    assert paired["energy"]["mean"] == pytest.approx(expected)


def test_seed_ranges_do_not_overlap():
    ranges = list(MODE_SEEDS.values())
    assert [(r.start, r.stop) for r in ranges] == [(0, 1000), (10000, 10100), (20000, 20100)]
    assert not set(ranges[0]) & set(ranges[1]) and not set(ranges[1]) & set(ranges[2])


@pytest.mark.parametrize("mode, seed", [
    ("development", 20000), ("development", 10000), ("validation", 5), ("final", 10050)])
def test_runner_refuses_seeds_outside_the_mode(capsys, mode, seed):
    with pytest.raises(SystemExit):
        main(["--workloads", "light", "--seeds", str(seed), "--timesteps", "20", "--mode", mode])
    assert "outside the" in capsys.readouterr().err


def test_final_mode_runs_final_test_seeds(capsys):
    main(["--workloads", "light", "--seeds", "20000", "--timesteps", "20", "--drain", "20",
          "--mode", "final"])
    assert "final seeds [20000]" in capsys.readouterr().out


def test_runner_prints_both_configurations(capsys):
    main(["--workloads", "light", "--seeds", "0", "--timesteps", "50", "--drain", "50"])
    out = capsys.readouterr().out
    assert "== light ==" in out and "threshold" in out and "energy T" in out


def test_runner_rejects_invalid_capacity_settings(capsys):
    with pytest.raises(SystemExit):
        main(["--min-servers", "6", "--initial-servers", "5"])
