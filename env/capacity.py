"""Dynamic server capacity: which server slots are inactive, starting or active.

A cluster used with autoscaling has a fixed number of server slots
(`max_servers`), each with a stable id. The capacity manager moves slots
between lifecycle states:

    INACTIVE --(activation request)--> STARTING --(startup delay)--> ACTIVE
    ACTIVE --(deactivation request, only while idle)--> INACTIVE

It never decides when to scale; that is the autoscaler's job
(env/autoscaler.py). It validates every request against the capacity limits,
the decision interval and the cooldown, so a faulty or learned controller
cannot break them. See docs/DESIGN.md, Dynamic capacity and autoscaling.
"""

from dataclasses import dataclass, field
from enum import Enum

from env.cluster import Cluster
from env.server import Server, ServerState
from env.validation import is_integer


class ScalingAction(Enum):
    """One scaling decision: add a server, keep capacity, or remove an idle server."""

    SCALE_DOWN = -1
    HOLD = 0
    SCALE_UP = 1


@dataclass(frozen=True)
class CapacityConfig:
    """Capacity limits and scaling timing, all in whole servers and ticks.

    `startup_delay` is the number of ticks a server spends starting before it
    can accept jobs. Scaling requests are only accepted on decision ticks
    (multiples of `decision_interval`), and an accepted request blocks further
    requests for `cooldown` ticks.
    """

    initial_servers: int = 5
    min_servers: int = 5
    max_servers: int = 10
    startup_delay: int = 5
    decision_interval: int = 5
    cooldown: int = 10

    def __post_init__(self) -> None:
        for name in ("initial_servers", "min_servers", "max_servers", "startup_delay",
                     "decision_interval", "cooldown"):
            if not is_integer(getattr(self, name)):
                raise ValueError(f"{name} must be an integer, got {getattr(self, name)!r}")
        if not 1 <= self.min_servers <= self.initial_servers <= self.max_servers:
            raise ValueError(
                "server counts must satisfy 1 <= min_servers <= initial_servers <= max_servers, "
                f"got {self.min_servers}, {self.initial_servers}, {self.max_servers}"
            )
        if self.startup_delay < 0 or self.cooldown < 0:
            raise ValueError("startup_delay and cooldown must be >= 0")
        if self.decision_interval < 1:
            raise ValueError(f"decision_interval must be >= 1, got {self.decision_interval}")


# Reasons a scaling request is refused. Each refusal is counted and logged.
NOT_DECISION_TICK = "not a decision tick"
DUPLICATE = "a scaling request was already made this tick"
COOLDOWN = "cooldown"
AT_MAXIMUM = "maximum servers active or starting"
AT_MINIMUM = "minimum servers active"
ACTIVATION_PENDING = "an activation is pending"
NO_IDLE_SERVER = "no idle active server"


@dataclass(frozen=True)
class ScalingEvent:
    """One entry of the scaling log.

    `kind` is "start" (activation accepted, the server starts), "active"
    (startup finished), "stop" (deactivated) or "rejected" (a refused
    request, with the reason in `detail`).
    """

    time: int
    kind: str
    server_id: int | None
    detail: str = ""


@dataclass
class CapacityLog:
    """What the capacity manager recorded during one run.

    The per-tick lists are sampled once per tick, after scheduling, like the
    other simulation metrics, so entry t describes tick t.
    """

    active_servers: list[int] = field(default_factory=list)
    starting_servers: list[int] = field(default_factory=list)
    # Ticks each server spent active, by server id.
    uptime: dict[int, int] = field(default_factory=dict)
    events: list[ScalingEvent] = field(default_factory=list)
    activations: int = 0
    deactivations: int = 0
    rejected_requests: int = 0
    # State when the run ended; used to pad windows longer than the run.
    final_active: int = 0
    final_starting: int = 0

    @property
    def peak_active(self) -> int:
        return max(self.active_servers, default=self.final_active)

    @property
    def active_server_ticks(self) -> int:
        return sum(self.active_servers)

    @property
    def starting_server_ticks(self) -> int:
        return sum(self.starting_servers)

    def mean_active_over(self, ticks: int) -> float:
        """Mean active server count over ticks 0..ticks-1.

        If the run ended earlier, the servers stay in their final state for
        the rest of the window, as in EnergyMeter.horizon_energy.
        """
        if not is_integer(ticks) or ticks < 1:
            raise ValueError(f"window must be an integer >= 1 ticks, got {ticks!r}")
        padding = max(0, ticks - len(self.active_servers))
        return (sum(self.active_servers[:ticks]) + padding * self.final_active) / ticks


class CapacityManager:
    """Applies scaling requests to a cluster's server slots and checks them first.

    Server selection is deterministic and uses slot order (the order of
    `cluster.servers`): an activation starts the first inactive slot, and a
    deactivation stops the last active slot that is idle. The first
    `initial_servers` slots start active. Schedulers that use first fit pack
    jobs onto low slots, so high slots are the ones most likely to be idle.
    """

    def __init__(self, cluster: Cluster, config: CapacityConfig) -> None:
        if len(cluster.servers) != config.max_servers:
            raise ValueError(
                f"the cluster needs one slot per possible server: {config.max_servers} servers, "
                f"got {len(cluster.servers)}"
            )
        if cluster.running_jobs or cluster.queued_jobs or cluster.completed_jobs:
            raise ValueError("the capacity manager must be attached to a fresh cluster")
        self.cluster = cluster
        self.config = config
        self.log = CapacityLog(uptime={server.id: 0 for server in cluster.servers})
        self._last_accepted: int | None = None
        self._last_request: int | None = None
        self._lifecycle_time: int | None = None
        for index, server in enumerate(cluster.servers):
            active = index < config.initial_servers
            server.state = ServerState.ACTIVE if active else ServerState.INACTIVE
            server.startup_remaining = 0
        cluster.refresh_active_servers()

    # --- State ---------------------------------------------------------------

    @property
    def pending_activations(self) -> int:
        """Servers that have been started but cannot accept jobs yet."""
        return sum(server.state is ServerState.STARTING for server in self.cluster.servers)

    def server_states(self) -> tuple[ServerState, ...]:
        """Lifecycle state of every slot, in slot order."""
        return tuple(server.state for server in self.cluster.servers)

    def startup_remaining(self) -> tuple[int, ...]:
        """Ticks until each slot becomes active (0 unless it is starting), in slot order."""
        return tuple(server.startup_remaining for server in self.cluster.servers)

    def is_decision_tick(self, time: int) -> bool:
        return time % self.config.decision_interval == 0

    # --- Lifecycle -----------------------------------------------------------

    def advance_lifecycle(self, time: int) -> list[Server]:
        """Count down starting servers at the start of tick `time`; return those now active.

        A server started at tick s with delay d is starting during ticks
        s..s+d-1 and becomes active here at the start of tick s+d, before
        that tick's arrivals and scheduling. Each tick can be advanced only
        once, and only after any request of the previous tick, so a startup
        delay cannot be shortened.
        """
        latest = max(t for t in (self._lifecycle_time, self._last_request, -1) if t is not None)
        if time <= latest:
            raise RuntimeError(f"lifecycle for tick {time} must come after tick {latest}")
        self._lifecycle_time = time
        activated = []
        for server in self.cluster.servers:
            if server.state is ServerState.STARTING:
                server.startup_remaining -= 1
                if server.startup_remaining == 0:
                    server.state = ServerState.ACTIVE
                    activated.append(server)
                    self.log.events.append(ScalingEvent(time, "active", server.id))
        if activated:
            self.cluster.refresh_active_servers()
        return activated

    # --- Requests ------------------------------------------------------------

    def check(self, action: ScalingAction, time: int) -> str | None:
        """Why `action` would be refused at tick `time`, or None if it is allowed.

        HOLD is always allowed. Activations count starting servers against
        the maximum. A deactivation is refused while any activation is
        pending, since stopping one server while paying to start another is
        contradictory.
        """
        if action is ScalingAction.HOLD:
            return None
        if not self.is_decision_tick(time):
            return NOT_DECISION_TICK
        if self._last_request == time:
            return DUPLICATE
        if self._last_accepted is not None and time < self._last_accepted + self.config.cooldown:
            return COOLDOWN
        active = len(self.cluster.active_servers)
        if action is ScalingAction.SCALE_UP:
            if active + self.pending_activations >= self.config.max_servers:
                return AT_MAXIMUM
            return None
        if active <= self.config.min_servers:
            return AT_MINIMUM
        if self.pending_activations:
            return ACTIVATION_PENDING
        if self._idle_server() is None:
            return NO_IDLE_SERVER
        return None

    def can_scale_up(self, time: int) -> bool:
        return self.check(ScalingAction.SCALE_UP, time) is None

    def can_scale_down(self, time: int) -> bool:
        return self.check(ScalingAction.SCALE_DOWN, time) is None

    def request(self, action: ScalingAction, time: int) -> Server | None:
        """Apply `action` at tick `time` if it is allowed.

        Returns the server that was started or stopped, or None if the
        action was HOLD or was refused. Refusals change nothing except the
        log and the refusal count.
        """
        if not isinstance(action, ScalingAction):
            raise TypeError(f"expected a ScalingAction, got {action!r}")
        # Requests must be for the current tick: never earlier than the last
        # request, and, once lifecycle has started, the tick just advanced.
        # Otherwise a caller could pick a tick that dodges the decision
        # interval or the cooldown.
        if self._last_request is not None and time < self._last_request:
            raise RuntimeError(f"request for tick {time} after one for tick {self._last_request}")
        if self._lifecycle_time is not None and time != self._lifecycle_time:
            raise RuntimeError(
                f"request for tick {time} while the current tick is {self._lifecycle_time}"
            )
        reason = self.check(action, time)
        if action is not ScalingAction.HOLD:
            self._last_request = time
        if reason is not None:
            self.log.rejected_requests += 1
            self.log.events.append(ScalingEvent(time, "rejected", None, f"{action.name}: {reason}"))
            return None
        if action is ScalingAction.HOLD:
            return None

        self._last_accepted = time
        if action is ScalingAction.SCALE_UP:
            server = next(s for s in self.cluster.servers if s.state is ServerState.INACTIVE)
            self.log.activations += 1
            self.log.events.append(ScalingEvent(time, "start", server.id))
            if self.config.startup_delay == 0:
                server.state = ServerState.ACTIVE
                self.log.events.append(ScalingEvent(time, "active", server.id))
            else:
                server.state = ServerState.STARTING
                server.startup_remaining = self.config.startup_delay
        else:
            server = self._idle_server()
            server.state = ServerState.INACTIVE
            self.log.deactivations += 1
            self.log.events.append(ScalingEvent(time, "stop", server.id))
        self.cluster.refresh_active_servers()
        return server

    def _idle_server(self) -> Server | None:
        for server in reversed(self.cluster.active_servers):
            if server.is_idle:
                return server
        return None

    # --- Recording -----------------------------------------------------------

    def record_tick(self) -> None:
        """Sample the active and starting counts for the current tick."""
        active = self.cluster.active_servers
        self.log.active_servers.append(len(active))
        self.log.starting_servers.append(self.pending_activations)
        for server in active:
            self.log.uptime[server.id] += 1

    def finalise(self) -> CapacityLog:
        self.log.final_active = len(self.cluster.active_servers)
        self.log.final_starting = self.pending_activations
        return self.log
