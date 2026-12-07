"""Gymnasium environment around the existing simulator.

One `step` is one scheduling decision, exactly as a heuristic's `choose` call
is one decision inside `Simulator._apply_schedule`. The environment drives the
simulator through the same phases (`start_tick`, `candidate_window`, `place`,
`finish_tick`), so placements, metrics and event logs are produced by the
same code that runs the heuristics. See docs/DESIGN.md for the timing rules
and the reward definition.
"""

import gymnasium as gym
import numpy as np

from env.candidates import CANDIDATE_LIMIT, CandidateRule
from env.cluster import Cluster
from env.job import Job
from env.server import Server
from env.simulator import SLA_SLOWDOWN, SimulationMetrics, Simulator, sla_deadline
from env.validation import is_finite_number, is_integer
from env.workload import instantiate_jobs, validate_workload
from env.workload_generator import (
    DEFAULT_DRAIN,
    PROFILES,
    REFERENCE_SERVER_COUNT,
    REFERENCE_SERVER_CPU,
    REFERENCE_SERVER_MEMORY,
    generate_workload,
    profile_config,
    reference_servers,
)

NUM_SERVERS = REFERENCE_SERVER_COUNT
NUM_CANDIDATES = CANDIDATE_LIMIT
# Actions 0..24 place candidate (action // 5) on server (action % 5); 25 is no-op.
NOOP_ACTION = NUM_CANDIDATES * NUM_SERVERS

SERVER_FEATURES = 4      # free CPU, free RAM, next release, last release
CANDIDATE_FEATURES = 5   # valid, CPU, RAM, duration, waiting time
OBSERVATION_SIZE = NUM_SERVERS * SERVER_FEATURES + NUM_CANDIDATES * CANDIDATE_FEATURES + 2
CANDIDATE_OFFSET = NUM_SERVERS * SERVER_FEATURES
QUEUE_INDEX = OBSERVATION_SIZE - 2
TIME_INDEX = OBSERVATION_SIZE - 1


def encode_action(candidate_index: int, server_index: int) -> int:
    """Action number for placing window slot `candidate_index` on server `server_index`."""
    if not (0 <= candidate_index < NUM_CANDIDATES and 0 <= server_index < NUM_SERVERS):
        raise ValueError(f"no action for candidate {candidate_index}, server {server_index}")
    return candidate_index * NUM_SERVERS + server_index


def decode_action(action: int) -> tuple[int, int] | None:
    """(candidate_index, server_index) for a placement action, or None for no-op."""
    if not is_integer(action) or not 0 <= action <= NOOP_ACTION:
        raise ValueError(f"action must be an integer in 0..{NOOP_ACTION}, got {action!r}")
    if action == NOOP_ACTION:
        return None
    return divmod(int(action), NUM_SERVERS)


class _AgentScheduler:
    """Stands in for a heuristic in the Simulator: decisions arrive through step()."""

    name = "gymnasium-agent"
    candidate_rule = CandidateRule.FEASIBLE

    def choose(self, candidates: list[Job], servers: list[Server]) -> tuple[Job, Server] | None:
        raise RuntimeError("the environment places jobs through step(), not choose()")


class CloudSchedulingEnv(gym.Env):
    """Job placement on the five-server reference cluster, one decision per step.

    Each episode generates a fresh workload with `profile_config(profile,
    seed, horizon)` and runs for at most `horizon + drain` ticks, the same
    limit the comparison runner gives every heuristic.

    Every simulated tick t costs waiting_weight x Q(t) + sla_weight x O(t),
    where Q(t) is the number of queued jobs and O(t) the SLA lateness that
    unfinished jobs accrue during the tick. A step's reward is minus the cost
    of the ticks it covers, minus invalid_action_penalty if the placement was
    rejected (docs/DESIGN.md, Reward).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        profile: str = "medium",
        horizon: int = 500,
        drain: int = DEFAULT_DRAIN,
        *,
        waiting_weight: float = 1.0,
        sla_weight: float = 1.0,
        invalid_action_penalty: float = 0.0,
        sla_slowdown: float = SLA_SLOWDOWN,
    ):
        if profile not in PROFILES:
            raise ValueError(f"Unknown workload profile {profile!r}; choose from {list(PROFILES)}")
        for name, value in (("horizon", horizon), ("drain", drain)):
            if not is_integer(value) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        for name, value in (("waiting_weight", waiting_weight), ("sla_weight", sla_weight),
                            ("invalid_action_penalty", invalid_action_penalty)):
            if not is_finite_number(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        if not is_finite_number(sla_slowdown) or sla_slowdown < 1:
            raise ValueError(f"sla_slowdown must be a finite number >= 1, got {sla_slowdown!r}")
        self.profile = profile
        self.horizon = horizon
        self.drain = drain
        self.waiting_weight = waiting_weight
        self.sla_weight = sla_weight
        self.invalid_action_penalty = invalid_action_penalty
        self.sla_slowdown = sla_slowdown
        self.max_timesteps = horizon + drain
        # Durations and waits are measured in units of the longest possible job.
        self._time_scale = float(profile_config(profile, 0, horizon).duration.maximum)

        self.action_space = gym.spaces.Discrete(NOOP_ACTION + 1)
        high = np.ones(OBSERVATION_SIZE, dtype=np.float32)
        wait_indices = CANDIDATE_OFFSET + 4 + CANDIDATE_FEATURES * np.arange(NUM_CANDIDATES)
        # A candidate's wait is below the episode limit, so this bound is never reached.
        high[wait_indices] = self.max_timesteps / self._time_scale
        self.observation_space = gym.spaces.Box(
            low=np.zeros(OBSERVATION_SIZE, dtype=np.float32), high=high, dtype=np.float32
        )

        self.simulator: Simulator | None = None
        self.workload = ()
        self.workload_seed: int | None = None
        self._candidates: list[Job] = []
        # (queued jobs, overdue job-ticks) of each tick finished in the current step.
        self._tick_costs: list[tuple[int, float]] = []
        self._terminated = False
        self._truncated = False
        self._end_reported = False

    # --- Gymnasium API -------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # An explicit seed is used as the workload seed itself, so env seed s
        # gives the same workload as `python -m evaluation.runner --seeds s`.
        # Without one, the next workload seed comes from the env's own RNG.
        if seed is not None:
            self.workload_seed = seed
        else:
            self.workload_seed = int(self.np_random.integers(2**31 - 1))

        servers = reference_servers(NUM_SERVERS)
        self.workload = generate_workload(
            profile_config(self.profile, self.workload_seed, self.horizon)
        )
        validate_workload(self.workload, servers)
        self.simulator = Simulator(Cluster(servers=servers), _AgentScheduler(),
                                   instantiate_jobs(self.workload))
        self._candidates = []
        self._tick_costs = []
        self._terminated = self._truncated = self._end_reported = False

        start = self.simulator.current_time
        if self._start_tick_or_end():
            self._advance_to_decision()
        return self._observation(), self._info(start)

    def step(self, action):
        if self.simulator is None:
            raise RuntimeError("call reset() before step()")
        if self._end_reported:
            raise RuntimeError("the episode has ended; call reset() to start a new one")
        decision = decode_action(action)
        start = self.simulator.current_time
        self._tick_costs = []

        if self._terminated or self._truncated:
            # The episode ended inside reset() (for example an empty workload)
            # with no decision to make; this step only reports the end.
            outcome = "ended"
        elif decision is None:
            outcome = "no-op"
            self._end_scheduling_for_tick()
        elif self._try_place(*decision):
            outcome = "placed"
            self._advance_to_decision()
        else:
            outcome = "rejected"
            self._end_scheduling_for_tick()

        self._end_reported = self._terminated or self._truncated
        info = self._info(start)
        info["outcome"] = outcome
        if outcome == "rejected":
            info["invalid_action_penalty"] = float(self.invalid_action_penalty)
        reward = sum(info["tick_rewards"]) - info["invalid_action_penalty"]
        return self._observation(), reward, self._terminated, self._truncated, info

    def action_masks(self) -> np.ndarray:
        """Boolean mask of the actions that are feasible right now (no-op is always True)."""
        mask = np.zeros(NOOP_ACTION + 1, dtype=bool)
        mask[NOOP_ACTION] = True
        servers = self.simulator.cluster.servers if self.simulator else []
        for i, job in enumerate(self._candidates):
            for j, server in enumerate(servers):
                mask[encode_action(i, j)] = server.can_fit(job)
        return mask

    # --- Read-only views for evaluation and tests ----------------------------

    @property
    def candidates(self) -> list[Job]:
        """The candidate window the current decision is about (empty once the episode ends)."""
        return list(self._candidates)

    @property
    def servers(self) -> list[Server]:
        """Servers in action order: server_index j is servers[j]."""
        return self.simulator.cluster.servers

    @property
    def metrics(self) -> SimulationMetrics:
        """The simulator's metrics; total_duration and unfinished_jobs are set at episode end."""
        return self.simulator.metrics

    # --- Simulation progression ----------------------------------------------

    def _start_tick_or_end(self) -> bool:
        """Start the next tick, or end the episode where Simulator.run would stop."""
        sim = self.simulator
        if sim.is_finished():
            self._terminated = True
        elif sim.current_time >= self.max_timesteps:
            self._truncated = True
        else:
            sim.start_tick()
            return True
        sim.finalise_metrics()
        self._candidates = []
        return False

    def _advance_to_decision(self) -> None:
        """Rebuild the window; finish ticks that have no decision until one does or the run ends."""
        while True:
            self._candidates = self.simulator.candidate_window()
            if self._candidates:
                return
            self._finish_tick()
            if not self._start_tick_or_end():
                return

    def _end_scheduling_for_tick(self) -> None:
        """No-op or refused placement: like a heuristic's None, scheduling stops for this tick."""
        self._finish_tick()
        if self._start_tick_or_end():
            self._advance_to_decision()

    def _finish_tick(self) -> None:
        """Record the cost of the tick that is ending, then let the simulator finish it."""
        sim = self.simulator
        tick_end = sim.current_time + 1
        # Each unfinished job accrues the part of [t, t + 1) after its deadline:
        # 1 once the deadline has passed, and only a fraction if the deadline
        # falls inside the tick (possible for a non-integer sla_slowdown).
        overdue = sum(
            min(1.0, max(0.0, tick_end - sla_deadline(job, self.sla_slowdown)))
            for job in sim.cluster.queued_jobs + sim.cluster.running_jobs
        )
        self._tick_costs.append((len(sim.cluster.queued_jobs), overdue))
        sim.finish_tick()

    def _try_place(self, candidate_index: int, server_index: int) -> bool:
        if candidate_index >= len(self._candidates):
            self.simulator.reject(
                f"Action {encode_action(candidate_index, server_index)} rejected: "
                f"candidate slot {candidate_index} is empty"
            )
            return False
        job = self._candidates[candidate_index]
        server = self.simulator.cluster.servers[server_index]
        return self.simulator.place(job, server, self._candidates)

    # --- Observation and info ------------------------------------------------

    def _observation(self) -> np.ndarray:
        """A new array each call, laid out as described in docs/DESIGN.md."""
        sim = self.simulator
        obs = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        for j, server in enumerate(sim.cluster.servers):
            remaining = [job.remaining_time for job in server.running_jobs]
            # max(0, ...) only removes floating-point noise of about 1e-14 left
            # by a placement that fills a server exactly (docs/MODEL_ASSUMPTIONS.md).
            obs[j * SERVER_FEATURES:(j + 1) * SERVER_FEATURES] = (
                max(0.0, server.available_cpu) / server.cpu_capacity,
                max(0.0, server.available_memory) / server.memory_capacity,
                min(remaining, default=0) / self._time_scale,
                max(remaining, default=0) / self._time_scale,
            )
        for i, job in enumerate(self._candidates):
            start = CANDIDATE_OFFSET + i * CANDIDATE_FEATURES
            obs[start:start + CANDIDATE_FEATURES] = (
                1.0,
                job.cpu_required / REFERENCE_SERVER_CPU,
                job.memory_required / REFERENCE_SERVER_MEMORY,
                job.duration / self._time_scale,
                (sim.current_time - job.arrival_time) / self._time_scale,
            )
        # q / (q + 5) is 0 for an empty queue, 0.5 when the queue exactly fills
        # the window, and approaches 1 as it grows. It is one-to-one, so the
        # count is not clipped, and it stays bounded without an assumed maximum.
        queue = len(sim.cluster.queued_jobs)
        obs[QUEUE_INDEX] = queue / (queue + NUM_CANDIDATES)
        obs[TIME_INDEX] = sim.current_time / self.max_timesteps if self.max_timesteps else 0.0
        return obs

    def _info(self, start_time: int) -> dict:
        sim = self.simulator
        queued = sum(q for q, _ in self._tick_costs)
        overdue = sum(o for _, o in self._tick_costs)
        return {
            "time": sim.current_time,
            "ticks_elapsed": sim.current_time - start_time,
            "queue_length": len(sim.cluster.queued_jobs),
            "workload_seed": self.workload_seed,
            "action_mask": self.action_masks(),
            # Undiscounted reward of each tick covered, oldest first (one per elapsed tick).
            "tick_rewards": tuple(
                -(self.waiting_weight * q + self.sla_weight * o) for q, o in self._tick_costs
            ),
            "waiting_penalty": self.waiting_weight * queued,
            "sla_penalty": self.sla_weight * overdue,
            "invalid_action_penalty": 0.0,
        }
