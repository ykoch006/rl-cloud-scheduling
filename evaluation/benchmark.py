"""Scalability benchmark across cluster size, mean load, burst intensity and candidate window.

    python -m evaluation.benchmark run experiments/scalability_pilot.json
    python -m evaluation.benchmark summarise results/scalability_pilot

Every run executes in its own subprocess with a timeout and leaves one JSON
record, written atomically. Re-running the same command skips runs that
already have a record from the same source code. Simulated time never depends
on host time: wall-clock and CPU time are measured around the simulation and
recorded next to it.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter, perf_counter_ns, process_time_ns

import numpy as np

from env.candidates import CANDIDATE_LIMIT, CandidateRule
from env.cluster import Cluster
from env.job import Job, JobStatus
from env.server import Server
from env.simulator import SLA_SLOWDOWN, Scheduler, SimulationMetrics, Simulator
from env.validation import is_finite_number, is_integer
from env.workload import JobSpec, instantiate_jobs, validate_workload
from env.workload_generator import (
    BURSTY_SCHEDULE,
    DEFAULT_CPU,
    DEFAULT_DRAIN,
    DEFAULT_DURATION,
    REFERENCE_SERVER_COUNT,
    REFERENCE_SERVER_CPU,
    REFERENCE_SERVER_MEMORY,
    BurstSchedule,
    WorkloadConfig,
    generate_workload,
    quiet_rate_for_average,
    reference_servers,
)
from evaluation.host import RSS_METHOD, ROOT, code_version, host_metadata, peak_rss_bytes
from evaluation.runner import PRIMARY_POLICIES, REFERENCE_POLICIES

POLICIES = {**PRIMARY_POLICIES, **REFERENCE_POLICIES}
STOCHASTIC_POLICIES = frozenset({"random-valid"})

BURST_PERIOD = BURSTY_SCHEDULE.period
BURST_START = BURSTY_SCHEDULE.burst_start
BURST_LENGTH = BURSTY_SCHEDULE.burst_length

LONG_WAIT = 100
# CPU demand classes for size-stratified waits; 10 is the demand median.
CPU_CLASSES = (("small", 0.0, 10.0), ("medium", 10.0, 30.0), ("large", 30.0, math.inf))


@dataclass(frozen=True)
class Scenario:
    """One cluster and workload intensity. The job size distributions are fixed."""

    id: str
    servers: int = REFERENCE_SERVER_COUNT
    server_cpu: float = REFERENCE_SERVER_CPU
    server_memory: float = REFERENCE_SERVER_MEMORY
    candidate_limit: int = CANDIDATE_LIMIT
    cpu_load: float = 0.70
    burst_multiplier: float = 1.0
    horizon: int = 1000
    drain: int = DEFAULT_DRAIN
    sla_slowdown: float = SLA_SLOWDOWN

    def __post_init__(self) -> None:
        for name in ("servers", "candidate_limit", "horizon"):
            value = getattr(self, name)
            if not is_integer(value) or value < 1:
                raise ValueError(f"{self.id}: {name} must be an integer >= 1, got {value!r}")
        if not is_integer(self.drain) or self.drain < 0:
            raise ValueError(f"{self.id}: drain must be an integer >= 0, got {self.drain!r}")
        for name in ("server_cpu", "server_memory", "cpu_load"):
            value = getattr(self, name)
            if not is_finite_number(value) or value <= 0:
                raise ValueError(f"{self.id}: {name} must be a finite number > 0, got {value!r}")
        if not is_finite_number(self.sla_slowdown) or self.sla_slowdown < 1:
            raise ValueError(f"{self.id}: sla_slowdown must be a finite number >= 1")
        if not is_finite_number(self.burst_multiplier):
            raise ValueError(f"{self.id}: burst_multiplier must be a finite number")
        # JSON gives 4 or 4.0 interchangeably; both must hash to the same run id.
        for name in ("server_cpu", "server_memory", "cpu_load", "burst_multiplier", "sla_slowdown"):
            object.__setattr__(self, name, float(getattr(self, name)))
        max_multiplier = BURST_PERIOD / BURST_LENGTH
        if not 1 <= self.burst_multiplier < max_multiplier:
            raise ValueError(
                f"{self.id}: burst_multiplier must be in [1, {max_multiplier:g}) so the quiet "
                f"rate stays positive, got {self.burst_multiplier!r}"
            )
        if self.burst_multiplier > 1 and self.horizon % BURST_PERIOD:
            raise ValueError(
                f"{self.id}: a bursty horizon must be whole {BURST_PERIOD}-tick cycles, "
                f"got {self.horizon}"
            )

    @property
    def total_cpu(self) -> float:
        return self.servers * self.server_cpu

    @property
    def total_memory(self) -> float:
        return self.servers * self.server_memory

    def mean_arrival_rate(self) -> float:
        """lambda = target CPU load x total CPU / E[CPU x duration]."""
        work = DEFAULT_CPU.expected_value() * DEFAULT_DURATION.expected_value()
        return self.cpu_load * self.total_cpu / work

    def burst_schedule(self) -> BurstSchedule | None:
        if self.burst_multiplier == 1:
            return None
        return BurstSchedule(
            period=BURST_PERIOD,
            burst_start=BURST_START,
            burst_length=BURST_LENGTH,
            burst_rate=self.burst_multiplier * self.mean_arrival_rate(),
        )

    def workload_config(self, seed: int) -> WorkloadConfig:
        rate = self.mean_arrival_rate()
        schedule = self.burst_schedule()
        if schedule is None:
            return WorkloadConfig(seed=seed, horizon=self.horizon, arrival_rate=rate)
        return WorkloadConfig(
            seed=seed,
            horizon=self.horizon,
            arrival_rate=quiet_rate_for_average(rate, schedule),
            burst=schedule,
        )

    def make_servers(self) -> list[Server]:
        return reference_servers(self.servers, self.server_cpu, self.server_memory)


def workload_hash(specs: tuple[JobSpec, ...]) -> str:
    digest = hashlib.sha256()
    for s in specs:
        digest.update(
            f"{s.id},{s.arrival_time},{s.duration},"
            f"{float(s.cpu_required).hex()},{float(s.memory_required).hex()};".encode()
        )
    return digest.hexdigest()


def load_summary(scenario: Scenario, config: WorkloadConfig, specs: tuple[JobSpec, ...]) -> dict:
    """Expected and realised offered load against the scenario's actual capacity."""
    duration = config.duration.expected_value()
    expected_cpu = config.cpu.expected_value() * duration
    expected_memory = config.memory.expected_value() * duration
    rate = config.mean_arrival_rate()
    peak_rate = config.burst.burst_rate if config.burst else rate
    cpu_time = sum(s.cpu_required * s.duration for s in specs)
    memory_time = sum(s.memory_required * s.duration for s in specs)
    return {
        "mean_arrival_rate": rate,
        "quiet_arrival_rate": config.arrival_rate,
        "peak_arrival_rate": peak_rate,
        "expected_cpu_load": rate * expected_cpu / scenario.total_cpu,
        "expected_ram_load": rate * expected_memory / scenario.total_memory,
        "expected_peak_cpu_load": peak_rate * expected_cpu / scenario.total_cpu,
        "realised_cpu_load": cpu_time / (scenario.horizon * scenario.total_cpu),
        "realised_ram_load": memory_time / (scenario.horizon * scenario.total_memory),
    }


def policy_generator_seed(workload_seed: int, policy_seed: int) -> int:
    """Seed for a stochastic policy, independent of the workload's own streams."""
    return int(np.random.SeedSequence([policy_seed, workload_seed]).generate_state(1)[0])


@dataclass(frozen=True)
class RunSpec:
    scenario: Scenario
    workload_seed: int
    policy: str
    policy_seed: int | None = None
    kind: str = "quality"
    repeat: int = 0

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}; choose from {list(POLICIES)}")
        if (self.policy_seed is None) == (self.policy in STOCHASTIC_POLICIES):
            raise ValueError(f"{self.policy}: policy_seed is required exactly for stochastic policies")
        if self.kind not in ("quality", "timing"):
            raise ValueError(f"kind must be 'quality' or 'timing', got {self.kind!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RunSpec":
        return cls(**{**data, "scenario": Scenario(**data["scenario"])})

    @property
    def run_id(self) -> str:
        digest = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()
        parts = [self.kind, self.scenario.id, self.policy, f"w{self.workload_seed}"]
        if self.policy_seed is not None:
            parts.append(f"p{self.policy_seed}")
        if self.kind == "timing":
            parts.append(f"r{self.repeat}")
        return "_".join(parts + [digest[:10]])

    def make_scheduler(self) -> Scheduler:
        if self.policy_seed is None:
            return POLICIES[self.policy](self.workload_seed)
        return POLICIES[self.policy](policy_generator_seed(self.workload_seed, self.policy_seed))


# --- Instrumentation ----------------------------------------------------------


@dataclass
class OperationCounts:
    """Hardware-independent controller effort for one run.

    can_fit checks are attributed to the phase active when they happen:
    building the shared candidate window, the policy's own choice, or
    validating and applying the placement.
    """

    phase: str = "other"
    can_fit: dict[str, int] = field(
        default_factory=lambda: {"window": 0, "choose": 0, "place": 0, "other": 0}
    )
    window_builds: int = 0
    empty_queue_windows: int = 0
    blocked_windows: int = 0
    queue_inspections: int = 0
    choose_calls: int = 0
    no_decision: int = 0
    placements: int = 0
    window_ns: int = 0
    choose_ns: int = 0
    place_ns: int = 0


class _CountingServer(Server):
    counts: OperationCounts

    def can_fit(self, job: Job) -> bool:
        self.counts.can_fit[self.counts.phase] += 1
        return super().can_fit(job)


class _TimedScheduler:
    def __init__(self, scheduler: Scheduler, counts: OperationCounts) -> None:
        self.inner = scheduler
        self.name = scheduler.name
        self.candidate_rule = scheduler.candidate_rule
        self.counts = counts

    def choose(self, candidates: list[Job], servers: list[Server]) -> tuple[Job, Server] | None:
        counts = self.counts
        counts.phase = "choose"
        start = perf_counter_ns()
        decision = self.inner.choose(candidates, servers)
        counts.choose_ns += perf_counter_ns() - start
        counts.phase = "other"
        counts.choose_calls += 1
        counts.no_decision += decision is None
        return decision


class InstrumentedSimulator(Simulator):
    """Simulator that counts and times each controller phase without changing decisions."""

    def __init__(self, servers: list[Server], scheduler: Scheduler, jobs: list[Job],
                 candidate_limit: int) -> None:
        self.counts = OperationCounts()
        counting = [
            _CountingServer(id=s.id, cpu_capacity=s.cpu_capacity, memory_capacity=s.memory_capacity)
            for s in servers
        ]
        for server in counting:
            server.counts = self.counts
        super().__init__(Cluster(counting), _TimedScheduler(scheduler, self.counts), jobs,
                         candidate_limit, record_events=False)

    def candidate_window(self) -> list[Job]:
        counts = self.counts
        queued = len(self.cluster.queued_jobs)
        checks_before = counts.can_fit["window"]
        counts.phase = "window"
        start = perf_counter_ns()
        window = super().candidate_window()
        counts.window_ns += perf_counter_ns() - start
        counts.phase = "other"
        counts.window_builds += 1
        if not window:
            if queued:
                counts.blocked_windows += 1
            else:
                counts.empty_queue_windows += 1
        if self.scheduler.candidate_rule is CandidateRule.HEAD_OF_QUEUE:
            counts.queue_inspections += min(queued, self.candidate_limit)
        else:
            # The feasible filter checks every server for each job it examines.
            checks = counts.can_fit["window"] - checks_before
            counts.queue_inspections += checks // len(self.cluster.servers)
        return window

    def place(self, job: Job, server: Server, candidates: list[Job]) -> bool:
        counts = self.counts
        counts.phase = "place"
        start = perf_counter_ns()
        placed = super().place(job, server, candidates)
        counts.place_ns += perf_counter_ns() - start
        counts.phase = "other"
        counts.placements += placed
        return placed


def outcome_fingerprint(metrics: SimulationMetrics) -> str:
    """Hash of every job's start, completion and server: equal iff the schedules are equal."""
    digest = hashlib.sha256(f"end={metrics.total_duration};".encode())
    for job in sorted(metrics.completed_jobs + metrics.unfinished_jobs, key=lambda j: j.id):
        digest.update(f"{job.id},{job.start_time},{job.completion_time},{job.server_id};".encode())
    return digest.hexdigest()


# --- Quality metrics ----------------------------------------------------------


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "p95": None, "p99": None, "max": None}
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"mean": fmean(values), "median": float(p50), "p95": float(p95),
            "p99": float(p99), "max": float(max(values))}


def burst_recovery(queue_length: list[int], schedule: BurstSchedule, horizon: int) -> list[dict]:
    """Per complete burst cycle: queue before the burst, its peak, and recovery time.

    Recovery is the number of ticks after the burst ends until the queue first
    returns to its pre-burst level. It is None if that does not happen before
    the next burst would start, i.e. the cycle did not recover. Ticks after the
    run ended count as an empty queue.
    """
    def queue(tick: int) -> int:
        return queue_length[tick] if tick < len(queue_length) else 0

    cycles = []
    for cycle in range(horizon // schedule.period):
        start = cycle * schedule.period + schedule.burst_start
        end = start + schedule.burst_length
        baseline = queue(start - 1) if start else 0
        following = range(end, start + schedule.period)
        recovered = next((t for t in following if queue(t) <= baseline), None)
        cycles.append({
            "cycle": cycle,
            "baseline": baseline,
            "peak": max(queue(t) for t in range(start, start + schedule.period)),
            "recovery_ticks": None if recovered is None else recovered - end,
        })
    return cycles


def quality_metrics(metrics: SimulationMetrics, scenario: Scenario) -> dict:
    horizon = scenario.horizon
    job_waits = metrics.censored_job_waits()
    waits = [wait for _, wait in job_waits]
    jobs = metrics.total_jobs
    sla = metrics.sla(scenario.sla_slowdown)
    cpu, memory = metrics.average_utilisation_over(horizon)
    queue = metrics.queue_length[:horizon]
    arrived_unfinished = [j for j in metrics.unfinished_jobs if j.arrival_time < metrics.total_duration]

    by_class = {}
    for name, low, high in CPU_CLASSES:
        class_waits = [w for job, w in job_waits if low <= job.cpu_required < high]
        stats = _percentiles(class_waits)
        by_class[name] = {"jobs": len(class_waits), "mean": stats["mean"], "p95": stats["p95"],
                          "max": stats["max"]}

    schedule = scenario.burst_schedule()
    cycles = burst_recovery(metrics.queue_length, schedule, horizon) if schedule else None
    wait_stats = _percentiles(waits)
    return {
        "jobs": jobs,
        "arrived": len(waits),
        **{f"wait_{k}": v for k, v in wait_stats.items()},
        "turnaround_mean": metrics.censored_average_turnaround_time,
        "completed_by_horizon": (
            sum(j.completion_time <= horizon for j in metrics.completed_jobs) / jobs if jobs else None
        ),
        "completed_by_end": metrics.completion_rate,
        "unfinished_queued": sum(j.status is JobStatus.QUEUED for j in arrived_unfinished),
        "unfinished_running": sum(j.status is JobStatus.RUNNING for j in arrived_unfinished),
        "unfinished_not_arrived": metrics.unfinished_count - len(arrived_unfinished),
        "run_ticks": metrics.total_duration,
        "drain_limit_reached": metrics.unfinished_count > 0,
        "sla_violation_rate": sla.violation_rate,
        "sla_unknown_rate": sla.unknown_rate,
        "sla_violation_upper": (
            sla.violation_rate + sla.unknown_rate if sla.violation_rate is not None else None
        ),
        "sla_mean_lateness": sla.mean_lateness,
        "queue_mean": metrics.average_queue_length_over(horizon),
        "queue_peak": max(queue, default=0),
        "queue_at_horizon": queue[horizon - 1] if len(queue) == horizon else 0,
        "queue_mean_per_server": metrics.average_queue_length_over(horizon) / scenario.servers,
        "cpu_utilisation": cpu,
        "ram_utilisation": memory,
        "long_wait_fraction": sum(w >= LONG_WAIT for w in waits) / len(waits) if waits else None,
        "long_wait_unstarted": sum(
            w >= LONG_WAIT for job, w in job_waits if job.start_time is None
        ),
        "rejected_placements": metrics.rejected_placements,
        "waits_by_cpu_class": by_class,
        "burst_cycles": cycles,
        "burst_unrecovered_cycles": (
            sum(c["recovery_ticks"] is None for c in cycles) if cycles is not None else None
        ),
        "burst_max_recovery_ticks": (
            max((c["recovery_ticks"] for c in cycles if c["recovery_ticks"] is not None), default=None)
            if cycles is not None else None
        ),
    }


# --- One run ------------------------------------------------------------------


def execute(spec: RunSpec) -> dict:
    """Run one spec in this process and return its record (without attempt metadata)."""
    scenario = spec.scenario
    config = scenario.workload_config(spec.workload_seed)
    start = perf_counter_ns()
    specs = generate_workload(config)
    generation_ns = perf_counter_ns() - start
    validate_workload(specs, scenario.make_servers())
    jobs = instantiate_jobs(specs)
    scheduler = spec.make_scheduler()

    if spec.kind == "quality":
        simulator = InstrumentedSimulator(scenario.make_servers(), scheduler, jobs,
                                          scenario.candidate_limit)
    else:
        simulator = Simulator(Cluster(scenario.make_servers()), scheduler, jobs,
                              scenario.candidate_limit, record_events=False)
    rss_before = peak_rss_bytes()
    wall_start, cpu_start = perf_counter_ns(), process_time_ns()
    metrics = simulator.run(max_timesteps=scenario.horizon + scenario.drain)
    wall_ns, cpu_ns = perf_counter_ns() - wall_start, process_time_ns() - cpu_start
    rss_peak = peak_rss_bytes()

    timing = {
        "workload_generation_ns": generation_ns,
        "simulation_wall_ns": wall_ns,
        "simulation_cpu_ns": cpu_ns,
    }
    operations = None
    if spec.kind == "quality":
        counts = asdict(simulator.counts)
        operations = {k: v for k, v in counts.items() if k != "phase" and not k.endswith("_ns")}
        timing.update({k: v for k, v in counts.items() if k.endswith("_ns")})

    return {
        "run_id": spec.run_id,
        "kind": spec.kind,
        "status": "ok",
        "spec": spec.to_dict(),
        "policy_generator_seed": (
            None if spec.policy_seed is None
            else policy_generator_seed(spec.workload_seed, spec.policy_seed)
        ),
        "workload": {"hash": workload_hash(specs), "jobs": len(specs),
                     **load_summary(scenario, config, specs)},
        "outcome_fingerprint": outcome_fingerprint(metrics),
        "quality": quality_metrics(metrics, scenario) if spec.kind == "quality" else None,
        "operations": operations,
        "timing": timing,
        "memory": {"rss_before_simulation_bytes": rss_before, "peak_rss_bytes": rss_peak,
                   "method": RSS_METHOD},
        "instrumentation": "counted" if spec.kind == "quality" else "none",
    }


def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1, allow_nan=False)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def worker_main(spec_path: str, out_path: str) -> None:
    spec = RunSpec.from_dict(json.loads(Path(spec_path).read_text(encoding="utf-8")))
    try:
        record = execute(spec)
    except Exception:
        record = {"run_id": spec.run_id, "kind": spec.kind, "status": "error",
                  "spec": spec.to_dict(), "error": traceback.format_exc()}
    write_json_atomic(Path(out_path), record)


WORKER_COMMAND = (sys.executable, "-m", "evaluation.benchmark", "worker")


def attempt(spec: RunSpec, timeout: float, command=WORKER_COMMAND) -> dict:
    """Run `spec` in a subprocess. Failures produce a record with no metrics, never zeros."""
    failure = {"run_id": spec.run_id, "kind": spec.kind, "spec": spec.to_dict()}
    with tempfile.TemporaryDirectory() as tmp:
        spec_path, out_path = Path(tmp) / "spec.json", Path(tmp) / "result.json"
        spec_path.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
        start = perf_counter()
        try:
            process = subprocess.run([*command, str(spec_path), str(out_path)], cwd=ROOT,
                                     capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**failure, "status": "timeout", "process_wall_s": perf_counter() - start}
        elapsed = perf_counter() - start
        if out_path.exists():
            record = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            record = {**failure, "status": "crashed", "returncode": process.returncode,
                      "stderr": process.stderr[-4000:]}
    record["process_wall_s"] = elapsed
    return record


# --- Experiments --------------------------------------------------------------


@dataclass(frozen=True)
class TimingPlan:
    """Identical repeats of selected cases, uninstrumented, for runtime variation."""

    scenarios: tuple[str, ...]
    policies: tuple[str, ...]
    workload_seeds: tuple[int, ...]
    repeats: int = 3


@dataclass(frozen=True)
class Experiment:
    name: str
    scenarios: tuple[Scenario, ...]
    workload_seeds: tuple[int, ...]
    policies: tuple[str, ...]
    random_policy_seeds: tuple[int, ...] = (0,)
    timeout_seconds: float = 600.0
    timing: TimingPlan | None = None

    def __post_init__(self) -> None:
        ids = [s.id for s in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario ids must be unique")
        unknown = set(self.policies) - set(POLICIES)
        if unknown:
            raise ValueError(f"unknown policies {sorted(unknown)}")
        for seed in (*self.workload_seeds, *self.random_policy_seeds):
            if not is_integer(seed) or seed < 0:
                raise ValueError(f"seeds must be integers >= 0, got {seed!r}")
        if self.timing and not set(self.timing.scenarios) <= set(ids):
            raise ValueError("timing scenarios must be scenarios of the experiment")

    @classmethod
    def from_file(cls, path: str | Path) -> "Experiment":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        reference = data.get("reference", {})
        scenarios = tuple(Scenario(**{**reference, **s}) for s in data["scenarios"])
        timing = data.get("timing")
        return cls(
            name=data["name"],
            scenarios=scenarios,
            workload_seeds=tuple(data["workload_seeds"]),
            policies=tuple(data["policies"]),
            random_policy_seeds=tuple(data.get("random_policy_seeds", (0,))),
            timeout_seconds=float(data.get("timeout_seconds", 600.0)),
            timing=TimingPlan(**{k: tuple(v) if isinstance(v, list) else v
                                 for k, v in timing.items()}) if timing else None,
        )

    def _specs(self, scenario: Scenario, seed: int, policy: str, **kwargs) -> list[RunSpec]:
        if policy in STOCHASTIC_POLICIES:
            return [RunSpec(scenario, seed, policy, p, **kwargs) for p in self.random_policy_seeds]
        return [RunSpec(scenario, seed, policy, **kwargs)]

    def plan(self) -> list[RunSpec]:
        """Quality runs in complete seed blocks, then timing repeats.

        Within a block the policy order rotates with the seed and scenario, so
        no policy always runs first. Order cannot change results, because each
        run is a fresh process, but it spreads any drift in host speed.
        """
        runs = []
        for i, seed in enumerate(self.workload_seeds):
            for j, scenario in enumerate(self.scenarios):
                shift = (i + j) % len(self.policies)
                for policy in self.policies[shift:] + self.policies[:shift]:
                    runs += self._specs(scenario, seed, policy)
        if self.timing:
            by_id = {s.id: s for s in self.scenarios}
            for repeat in range(self.timing.repeats):
                for scenario_id in self.timing.scenarios:
                    for seed in self.timing.workload_seeds:
                        for policy in self.timing.policies:
                            runs += self._specs(by_id[scenario_id], seed, policy,
                                                kind="timing", repeat=repeat)
        return runs

    def with_seeds(self, seeds: list[int]) -> "Experiment":
        return replace(self, workload_seeds=tuple(seeds))


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def run_experiment(experiment: Experiment, out_dir: Path, timeout: float | None = None,
                   retry_failed: bool = False, command=WORKER_COMMAND, log=print) -> None:
    """Run every planned spec serially, skipping those already recorded by the same code.

    Every attempt is appended to attempts.jsonl; runs/<run_id>.json holds the
    latest attempt. Failed runs are retried only with `retry_failed`.
    """
    timeout = experiment.timeout_seconds if timeout is None else timeout
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    code, host = code_version(), host_metadata()
    plan = experiment.plan()

    stale = [p.name for p in runs_dir.glob("*.json")
             if (_read_json(p) or {}).get("code", {}).get("source_hash") != code["source_hash"]]
    if stale:
        raise RuntimeError(
            f"{len(stale)} records in {runs_dir} were produced by different source code "
            f"(e.g. {stale[0]}); use a new output directory"
        )
    write_json_atomic(out_dir / "manifest.json", {
        "experiment": experiment.name,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "code": code,
        "host": host,
        "workers": 1,
        "timeout_seconds": timeout,
        "plan": [{"run_id": s.run_id, **s.to_dict()} for s in plan],
    })

    for index, spec in enumerate(plan, start=1):
        path = runs_dir / f"{spec.run_id}.json"
        previous = _read_json(path)
        if previous and (previous["status"] == "ok" or not retry_failed):
            continue
        started = datetime.now(timezone.utc).isoformat()
        record = attempt(spec, timeout, command)
        record.update({
            "attempt": (previous or {}).get("attempt", 0) + 1,
            "started_at": started,
            "timeout_seconds": timeout,
            "code": code,
            "host": host,
        })
        with open(out_dir / "attempts.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        write_json_atomic(path, record)
        log(f"[{index}/{len(plan)}] {spec.run_id}: {record['status']} "
            f"({record['process_wall_s']:.1f} s)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment file")
    run.add_argument("experiment", type=Path)
    run.add_argument("--out", type=Path, help="output directory (default results/<name>)")
    run.add_argument("--seeds", type=int, nargs="+", help="override the workload seeds")
    run.add_argument("--timeout", type=float, help="per-run timeout in seconds")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="list the planned runs only")
    summary = commands.add_parser("summarise", help="summarise a results directory")
    summary.add_argument("results", type=Path)
    worker = commands.add_parser("worker")
    worker.add_argument("spec")
    worker.add_argument("out")
    args = parser.parse_args(argv)

    if args.command == "worker":
        worker_main(args.spec, args.out)
    elif args.command == "summarise":
        from evaluation.benchmark_summary import summarise_directory
        summarise_directory(args.results)
    else:
        experiment = Experiment.from_file(args.experiment)
        if args.seeds:
            experiment = experiment.with_seeds(args.seeds)
        if args.dry_run:
            for spec in experiment.plan():
                print(spec.run_id)
            return
        out = args.out or ROOT / "results" / experiment.name
        run_experiment(experiment, out, args.timeout, args.retry_failed)
        print(f"Records in {out}. Summarise with: python -m evaluation.benchmark summarise {out}")


if __name__ == "__main__":
    main()
