"""Discrete-timestep simulation of jobs moving through a cluster."""

from dataclasses import dataclass, field
from statistics import fmean
from typing import Protocol

import numpy as np

from env.autoscaler import Autoscaler, ScalingView
from env.candidates import CANDIDATE_LIMIT, CandidateRule, select_candidates
from env.capacity import CapacityLog, CapacityManager, ScalingAction
from env.cluster import Cluster
from env.energy import EnergyMeter
from env.job import Job
from env.server import Server
from env.validation import is_finite_number, is_integer


class Scheduler(Protocol):
    """Anything shaped like this can drive the simulator.

    The scheduler is shown the shared candidate window and the servers and
    picks one (job, server) placement, or None to stop placing for this
    tick. It must not change jobs or servers itself; the simulator applies
    the placement through the cluster, which rejects invalid ones.
    """

    name: str
    candidate_rule: CandidateRule

    def choose(self, candidates: list[Job], servers: list[Server]) -> tuple[Job, Server] | None:
        ...


# Slowdown factor k of the SLA deadline, arrival + k x duration. A modelling
# assumption for evaluation only, not a measured SLA (docs/MODEL_ASSUMPTIONS.md).
SLA_SLOWDOWN = 3


def sla_deadline(job: Job, slowdown: float = SLA_SLOWDOWN) -> float:
    """Latest on-time completion time for `job`: arrival + slowdown x duration."""
    if not is_finite_number(slowdown) or slowdown < 1:
        raise ValueError(f"SLA slowdown must be a finite number >= 1, got {slowdown!r}")
    return job.arrival_time + slowdown * job.duration


@dataclass(frozen=True)
class SLAResult:
    """SLA outcome of one run, over every job in the workload.

    `violations` are confirmed: the job completed after its deadline, or it is
    unfinished and cannot complete by its deadline any more. `unknown` jobs
    are unfinished but could still be on time. While any job is unfinished,
    the violation count and lateness are lower bounds.
    """

    jobs: int
    violations: int
    unknown: int
    total_lateness: float

    @property
    def violation_rate(self) -> float | None:
        """Confirmed violations / all jobs in the workload."""
        return self.violations / self.jobs if self.jobs else None

    @property
    def unknown_rate(self) -> float | None:
        """Unfinished jobs that could still be on time / all jobs in the workload."""
        return self.unknown / self.jobs if self.jobs else None

    @property
    def mean_lateness(self) -> float | None:
        """Mean lateness per job in ticks (on-time jobs count as 0)."""
        return self.total_lateness / self.jobs if self.jobs else None


def _check_window(ticks: int) -> None:
    if not is_integer(ticks) or ticks < 1:
        raise ValueError(f"measurement window must be an integer >= 1 ticks, got {ticks!r}")


@dataclass
class SimulationMetrics:
    """Measurements collected while the simulation runs.

    Utilisation and queue length are sampled once per timestep, after
    scheduling, so they describe the state of the cluster during that
    timestep. Cluster utilisation is relative to the servers active in that
    timestep.

    `capacity` and `energy` are set only when the run used a capacity
    manager or an energy meter.
    """

    queue_length: list[int] = field(default_factory=list)
    server_cpu_utilisation: dict[int, list[float]] = field(default_factory=dict)
    server_memory_utilisation: dict[int, list[float]] = field(default_factory=dict)
    cluster_cpu_utilisation: list[float] = field(default_factory=list)
    cluster_memory_utilisation: list[float] = field(default_factory=list)
    completed_jobs: list[Job] = field(default_factory=list)
    # Jobs still queued, still running, or not yet arrived when the run ended.
    unfinished_jobs: list[Job] = field(default_factory=list)
    total_jobs: int = 0
    rejected_placements: int = 0
    total_duration: int = 0
    capacity: CapacityLog | None = None
    energy: EnergyMeter | None = None

    def record(self, cluster: Cluster) -> None:
        """Take one sample of the cluster's current state."""
        self.queue_length.append(len(cluster.queued_jobs))
        for server in cluster.servers:
            self.server_cpu_utilisation.setdefault(server.id, []).append(server.cpu_utilisation())
            self.server_memory_utilisation.setdefault(server.id, []).append(
                server.memory_utilisation()
            )
        self.cluster_cpu_utilisation.append(cluster.cpu_utilisation())
        self.cluster_memory_utilisation.append(cluster.memory_utilisation())

    @property
    def completed_count(self) -> int:
        return len(self.completed_jobs)

    @property
    def average_waiting_time(self) -> float | None:
        """Mean timesteps completed jobs spent queued, or None if none completed."""
        if not self.completed_jobs:
            return None
        return fmean(job.waiting_time for job in self.completed_jobs)

    @property
    def unfinished_count(self) -> int:
        return len(self.unfinished_jobs)

    @property
    def completion_rate(self) -> float | None:
        """Fraction of all jobs in the workload that completed, or None if there were none."""
        return self.completed_count / self.total_jobs if self.total_jobs else None

    @property
    def censored_average_waiting_time(self) -> float | None:
        """Mean wait over every job that arrived, including unfinished ones.

        Every job that has started (completed or still running) uses its real
        wait, start - arrival. A job that never started has only waited "at
        least" end - arrival (its wait is right-censored), and that value is
        used, so this is a lower bound on the true average wait. Unlike
        average_waiting_time, it cannot look better just because the slowest
        jobs never started.
        """
        waits = self.censored_waits()
        return fmean(waits) if waits else None

    @property
    def censored_p95_waiting_time(self) -> float | None:
        """95th percentile of the censored waits (NumPy's linear interpolation).

        A percentile never decreases when any value increases, so this is a
        lower bound on the true 95th percentile wait.
        """
        waits = self.censored_waits()
        return float(np.percentile(waits, 95)) if waits else None

    @property
    def censored_average_turnaround_time(self) -> float | None:
        """Mean earliest completion - arrival over every job that arrived (a lower bound)."""
        times = [self.earliest_completion(job) - job.arrival_time for job in self._arrived_jobs()]
        return fmean(times) if times else None

    def _arrived_jobs(self) -> list[Job]:
        return [
            job for job in self.completed_jobs + self.unfinished_jobs
            if job.arrival_time < self.total_duration
        ]

    def censored_waits(self) -> list[int]:
        """Censored wait of every arrived job, as in censored_average_waiting_time."""
        return [wait for _, wait in self.censored_job_waits()]

    def censored_job_waits(self) -> list[tuple[Job, int]]:
        """(job, wait) per arrived job: real wait if started, otherwise run end - arrival."""
        return [
            (job, job.waiting_time if job.start_time is not None
             else self.total_duration - job.arrival_time)
            for job in self._arrived_jobs()
        ]

    def earliest_completion(self, job: Job) -> int:
        """Completion time, or the earliest time an unfinished job can still complete.

        Jobs are never preempted, so a running job completes exactly when its
        remaining time runs out. A queued job cannot start before the run
        ended, and a job that has not arrived cannot start before it arrives.
        """
        if job.completion_time is not None:
            return job.completion_time
        return max(self.total_duration, job.arrival_time) + job.remaining_time

    def sla(self, slowdown: float = SLA_SLOWDOWN) -> SLAResult:
        """SLA violations and lateness for deadline = arrival + slowdown x duration.

        A job is on time if it completes at or before its deadline. Lateness
        is max(0, completion - deadline), assessed once per job at completion;
        unfinished jobs use their earliest possible completion.
        """
        violations = unknown = 0
        total_lateness = 0
        for job in self.completed_jobs + self.unfinished_jobs:
            lateness = self.earliest_completion(job) - sla_deadline(job, slowdown)
            if lateness > 0:
                violations += 1
                total_lateness += lateness
            elif job.completion_time is None:
                unknown += 1
        return SLAResult(self.total_jobs, violations, unknown, total_lateness)

    @property
    def p95_waiting_time(self) -> float | None:
        """95th percentile wait among completed jobs (NumPy's linear interpolation)."""
        waits = [job.waiting_time for job in self.completed_jobs]
        return float(np.percentile(waits, 95)) if waits else None

    @property
    def max_waiting_time(self) -> int | None:
        waits = [job.waiting_time for job in self.completed_jobs]
        return max(waits) if waits else None

    @property
    def average_turnaround_time(self) -> float | None:
        """Mean completion - arrival (wait + duration) among completed jobs."""
        if not self.completed_jobs:
            return None
        return fmean(job.completion_time - job.arrival_time for job in self.completed_jobs)

    def average_queue_length_over(self, ticks: int) -> float:
        """Mean queue length over the first `ticks` ticks.

        Uses the same window as average_utilisation_over. Ticks after the run
        ended had an empty queue and count as 0.
        """
        _check_window(ticks)
        idle = [0] * max(0, ticks - len(self.queue_length))
        return fmean(self.queue_length[:ticks] + idle)

    @property
    def average_cpu_utilisation(self) -> float:
        """Mean cluster CPU utilisation over all timesteps."""
        return fmean(self.cluster_cpu_utilisation) if self.cluster_cpu_utilisation else 0.0

    @property
    def average_memory_utilisation(self) -> float:
        """Mean cluster memory utilisation over all timesteps."""
        return fmean(self.cluster_memory_utilisation) if self.cluster_memory_utilisation else 0.0

    def average_utilisation_over(self, ticks: int) -> tuple[float, float]:
        """(CPU, RAM) cluster utilisation averaged over the first `ticks` ticks.

        Runs end at different times for different policies, and the drain
        period after arrivals stop is mostly idle. Comparing policies over the
        same fixed window (normally the arrival horizon) avoids penalising a
        policy just for running longer. If the run ended before `ticks`, the
        cluster was empty for the rest of the window, so those ticks count as 0.
        """
        _check_window(ticks)
        idle = [0.0] * max(0, ticks - len(self.cluster_cpu_utilisation))
        cpu = self.cluster_cpu_utilisation[:ticks] + idle
        memory = self.cluster_memory_utilisation[:ticks] + idle
        return fmean(cpu), fmean(memory)

    def average_server_cpu_utilisation(self, server_id: int) -> float:
        """Mean CPU utilisation of one server over all timesteps."""
        return fmean(self.server_cpu_utilisation[server_id])

    def average_server_memory_utilisation(self, server_id: int) -> float:
        """Mean memory utilisation of one server over all timesteps."""
        return fmean(self.server_memory_utilisation[server_id])


class Simulator:
    """Runs a workload through a cluster one timestep at a time.

    Each timestep `t` does, in order:

    1. Server lifecycle: starting servers whose startup delay has elapsed
       become active (autoscaling only).
    2. Move jobs whose arrival_time is `t` into the queue.
    3. Scaling: on a decision tick, ask the autoscaler for one action and
       apply it if the capacity manager allows it (autoscaling only).
    4. Repeatedly show the scheduler the current candidate window and apply
       its chosen placement, until it returns None or the window is empty.
    5. Record metrics, and energy if an energy meter is attached.
    6. Advance every running job by one timestep. Jobs that finish are
       completed at time `t + 1` and their resources are released, so they
       are free for the scheduler at the start of the next timestep.
    7. Move to timestep `t + 1`.

    A job with duration `d` that starts at time `s` therefore completes at
    exactly `s + d`.

    The simulator never decides where a job goes or how many servers are
    active. Those are up to the scheduler and the autoscaler passed in, so
    policies can be compared on the same workload without changing this
    class. Without a capacity manager every server is active for the whole
    run and phases 1 and 3 do nothing.
    """

    def __init__(
        self,
        cluster: Cluster,
        scheduler: Scheduler,
        jobs: list[Job],
        candidate_limit: int = CANDIDATE_LIMIT,
        record_events: bool = True,
        *,
        capacity: CapacityManager | None = None,
        autoscaler: Autoscaler | None = None,
        energy: EnergyMeter | None = None,
    ) -> None:
        if autoscaler is not None and capacity is None:
            raise ValueError("an autoscaler needs a capacity manager")
        if capacity is not None and capacity.cluster is not cluster:
            raise ValueError("the capacity manager belongs to a different cluster")
        self.cluster = cluster
        self.scheduler = scheduler
        self.candidate_limit = candidate_limit
        self.pending_jobs = sorted(jobs, key=lambda job: (job.arrival_time, job.id))
        self.current_time = 0
        # The event log formats every queued job id each tick, which is O(queue)
        # work unrelated to scheduling; benchmarks turn it off.
        self.record_events = record_events
        self.events: list[tuple[int, str]] = []
        self.metrics = SimulationMetrics(total_jobs=len(jobs))
        self.capacity = capacity
        self.autoscaler = autoscaler
        self.energy = energy
        self._scaling_open = False
        if capacity is not None:
            self.metrics.capacity = capacity.log
        self.metrics.energy = energy

    def is_finished(self) -> bool:
        """True when every job has arrived and completed."""
        return not (self.pending_jobs or self.cluster.queued_jobs or self.cluster.running_jobs)

    def run(self, max_timesteps: int = 1000) -> SimulationMetrics:
        """Step until all jobs complete or `max_timesteps` is reached.

        The limit stops the loop if some job can never be placed (for
        example, one that is larger than every server). Jobs that have not
        completed by then are recorded in metrics.unfinished_jobs rather than
        silently dropped.
        """
        if not is_integer(max_timesteps) or max_timesteps < 0:
            raise ValueError(f"max_timesteps must be an integer >= 0, got {max_timesteps!r}")
        while not self.is_finished() and self.current_time < max_timesteps:
            self.step()
        return self.finalise_metrics()

    def step(self) -> None:
        """Simulate a single timestep."""
        self.start_tick()
        self._apply_schedule()
        self.finish_tick()

    # The phases of one timestep. step() runs them in order with the scheduler
    # deciding in between; the Gymnasium environment (env/gym_env.py) calls the
    # same phases so that an agent's decisions go through identical code.

    def start_tick(self) -> None:
        """Phases 1-3: server lifecycle, arrivals, then the autoscaler's decision."""
        if self.capacity is not None:
            for server in self.capacity.advance_lifecycle(self.current_time):
                self._log(self.current_time, f"Server {server.id} active")
        self._admit_arrivals()
        self._scaling_open = True
        if self.autoscaler is not None and self.capacity.is_decision_tick(self.current_time):
            self.request_scaling(self.autoscaler.decide(self.scaling_view()))

    def scaling_view(self) -> ScalingView:
        """What an autoscaler may see now: capacity, feasibility and recent measurements."""
        capacity = self._require_capacity()
        t = self.current_time
        recent = slice(max(0, t - capacity.config.decision_interval), t)
        metrics = self.metrics
        return ScalingView(
            time=t,
            active_servers=len(self.cluster.active_servers),
            starting_servers=capacity.pending_activations,
            can_scale_up=capacity.can_scale_up(t),
            can_scale_down=capacity.can_scale_down(t),
            recent_cpu_utilisation=tuple(metrics.cluster_cpu_utilisation[recent]),
            recent_memory_utilisation=tuple(metrics.cluster_memory_utilisation[recent]),
            recent_queue_length=tuple(metrics.queue_length[recent]),
            recent_active_servers=tuple(capacity.log.active_servers[recent]),
        )

    def request_scaling(self, action: ScalingAction) -> bool:
        """Phase 3: apply one scaling action if the capacity manager allows it.

        Returns True if the action was HOLD or was applied, False if it was
        refused. A future environment that makes scaling decisions itself
        calls this between start_tick and scheduling; any other time raises.
        """
        capacity = self._require_capacity()
        if not self._scaling_open:
            raise RuntimeError("scaling requests are only accepted after start_tick and "
                               "before the tick's first placement")
        server = capacity.request(action, self.current_time)
        if server is not None:
            verb = "starting" if action is ScalingAction.SCALE_UP else "stopped"
            self._log(self.current_time, f"Server {server.id} {verb}")
            return True
        if action is ScalingAction.HOLD:
            return True
        reason = capacity.log.events[-1].detail
        self._log(self.current_time, f"Scaling {action.name} rejected: {reason}")
        return False

    def _require_capacity(self) -> CapacityManager:
        if self.capacity is None:
            raise RuntimeError("this simulator has no capacity manager")
        return self.capacity

    def candidate_window(self) -> list[Job]:
        """The scheduler's current candidate window, built from the live queue.

        Only active servers count when deciding whether a job fits.
        """
        return select_candidates(
            self.cluster.queued_jobs,
            self.cluster.active_servers,
            self.candidate_limit,
            self.scheduler.candidate_rule,
        )

    def place(self, job: Job, server: Server, candidates: list[Job]) -> bool:
        """Phase 4: apply one placement chosen from `candidates`.

        Returns False, counting a rejected placement, if the job was not in the
        window, the server is not an active server of the cluster, or the
        server cannot fit it.
        """
        self._scaling_open = False
        if self._is_allowed(job, server, candidates) and self.cluster.place(
            job, server, self.current_time
        ):
            self._log(self.current_time, f"Job {job.id} assigned to Server {server.id}")
            return True
        self.reject(f"Job {job.id} rejected by Server {server.id}")
        return False

    def reject(self, message: str) -> None:
        """Count a placement the simulator refused and log `message`."""
        self.metrics.rejected_placements += 1
        self._log(self.current_time, message)

    def finish_tick(self) -> None:
        """Phases 5-7: record metrics and energy, advance running jobs, move to the next tick.

        Energy is charged here, once per tick, however many scheduling
        decisions the tick contained.
        """
        self._scaling_open = False
        if self.record_events and self.cluster.queued_jobs:
            waiting = ", ".join(str(job.id) for job in self.cluster.queued_jobs)
            self._log(self.current_time, f"Waiting in queue: jobs {waiting}")
        self.metrics.record(self.cluster)
        if self.capacity is not None:
            self.capacity.record_tick()
        if self.energy is not None:
            self.energy.record(self.cluster.servers, self.current_time)
        self._advance_running_jobs()
        self.current_time += 1

    def finalise_metrics(self) -> SimulationMetrics:
        """Record the run length and every unfinished job, and return the metrics.

        Servers still starting when the run ends stay in the capacity log as
        `final_starting`; the energy they drew up to the end is already
        counted.
        """
        self.metrics.total_duration = self.current_time
        self.metrics.unfinished_jobs = (
            list(self.cluster.queued_jobs) + list(self.cluster.running_jobs) + list(self.pending_jobs)
        )
        if self.capacity is not None:
            self.capacity.finalise()
        if self.energy is not None:
            self.energy.finalise(self.cluster.servers)
        return self.metrics

    def _log(self, time: int, message: str) -> None:
        if self.record_events:
            self.events.append((time, message))

    def _admit_arrivals(self) -> None:
        while self.pending_jobs and self.pending_jobs[0].arrival_time <= self.current_time:
            job = self.pending_jobs.pop(0)
            self.cluster.enqueue(job)
            self._log(self.current_time, f"Job {job.id} arrived")

    def _apply_schedule(self) -> None:
        # One placement at a time, rebuilding the window after each, so every
        # decision sees the current free capacity. Each success removes a job
        # from the queue, so the loop runs at most len(queue) times. A rejected
        # placement ends scheduling for this tick, so a faulty scheduler cannot
        # loop forever.
        while True:
            candidates = self.candidate_window()
            if not candidates:
                break
            decision = self.scheduler.choose(candidates, self.cluster.active_servers)
            if decision is None:
                break
            job, server = decision
            if not self.place(job, server, candidates):
                break

    def _is_allowed(self, job: Job, server: Server, candidates: list[Job]) -> bool:
        # Identity checks, not ==: the scheduler may only pick a job it was
        # shown and an active server that belongs to this cluster.
        return any(job is c for c in candidates) and any(
            server is s for s in self.cluster.active_servers
        )

    def _advance_running_jobs(self) -> None:
        end_of_step = self.current_time + 1
        for job in list(self.cluster.running_jobs):
            job.tick()
            if job.is_finished():
                self.cluster.complete(job, end_of_step)
                self.metrics.completed_jobs.append(job)
                self._log(end_of_step, f"Job {job.id} completed on Server {job.server_id}")
