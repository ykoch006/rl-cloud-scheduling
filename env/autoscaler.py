"""Autoscaling controllers: when to add or remove a server.

A controller is consulted by the simulator on each decision tick, after that
tick's arrivals and before scheduling. It sees a `ScalingView` and returns
one `ScalingAction`. It cannot change the cluster itself, and the capacity
manager refuses any action that breaks the limits, the interval or the
cooldown (env/capacity.py). Scheduling and scaling are separate decisions:
a controller never chooses placements and a scheduler never changes
capacity.
"""

from collections import deque
from dataclasses import dataclass
from typing import Protocol

from env.capacity import ScalingAction
from env.validation import is_finite_number, is_integer


@dataclass(frozen=True)
class ScalingView:
    """What a controller may see at decision tick `time`.

    Counts and feasibility describe the current tick, after lifecycle
    transitions and arrivals. The `recent_*` tuples hold the post-scheduling
    measurements of the ticks since the previous decision tick (oldest first,
    empty at tick 0), exactly as SimulationMetrics and CapacityLog record
    them. Utilisation in each of those ticks is relative to the servers
    active in that tick, given by `recent_active_servers`.
    """

    time: int
    active_servers: int
    starting_servers: int
    can_scale_up: bool
    can_scale_down: bool
    recent_cpu_utilisation: tuple[float, ...]
    recent_memory_utilisation: tuple[float, ...]
    recent_queue_length: tuple[int, ...]
    recent_active_servers: tuple[int, ...]


class Autoscaler(Protocol):
    name: str

    def decide(self, view: ScalingView) -> ScalingAction:
        ...


class FixedCapacityController:
    """Never scales: the initial active servers stay active for the whole run."""

    name = "fixed"

    def decide(self, view: ScalingView) -> ScalingAction:
        return ScalingAction.HOLD


@dataclass(frozen=True)
class ThresholdConfig:
    """Thresholds of ThresholdController. Provisional values; see docs/MODEL_ASSUMPTIONS.md."""

    scale_up_utilisation: float = 0.80
    scale_up_backlog: float = 1.0
    scale_down_utilisation: float = 0.60
    scale_down_decisions: int = 3

    def __post_init__(self) -> None:
        for name in ("scale_up_utilisation", "scale_up_backlog", "scale_down_utilisation"):
            value = getattr(self, name)
            if not is_finite_number(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        if self.scale_down_utilisation >= self.scale_up_utilisation:
            raise ValueError("scale_down_utilisation must be below scale_up_utilisation")
        if not is_integer(self.scale_down_decisions) or self.scale_down_decisions < 1:
            raise ValueError("scale_down_decisions must be an integer >= 1")


class ThresholdController:
    """Reactive threshold autoscaling: add a server under pressure, remove one when demand is low.

    The rules are defined in docs/DESIGN.md (Controller interface). Each
    recent measurement is first re-expressed on the servers active now,
    using the number active when it was taken. Servers that are still
    starting count as provisioned capacity when scaling up.
    An action the capacity manager would refuse is not requested. It keeps a
    short history, so use a new instance for each run.
    """

    name = "threshold"

    def __init__(self, config: ThresholdConfig = ThresholdConfig()) -> None:
        self.config = config
        self._low_streak: deque[bool] = deque(maxlen=config.scale_down_decisions)
        self._last_counts: tuple[int, int] | None = None

    def decide(self, view: ScalingView) -> ScalingAction:
        counts = (view.active_servers, view.starting_servers)
        if counts != self._last_counts:
            self._low_streak.clear()
            self._last_counts = counts
        if not view.recent_queue_length:
            return ScalingAction.HOLD

        config = self.config
        active = view.active_servers
        provisioned = active + view.starting_servers
        # Reserved demand in tick t is utilisation x servers active in t; dividing by the
        # servers active now gives the utilisation that demand would mean today. The
        # ratio is exactly 1 when the count did not change.
        utilisation = [max(c, m) * (n / active) for c, m, n in zip(
            view.recent_cpu_utilisation, view.recent_memory_utilisation,
            view.recent_active_servers)]
        mean_utilisation = sum(utilisation) / len(utilisation)
        mean_queue = sum(view.recent_queue_length) / len(view.recent_queue_length)
        pressure = (
            mean_utilisation * active / provisioned >= config.scale_up_utilisation
            or mean_queue / provisioned >= config.scale_up_backlog
        )
        if pressure:
            self._low_streak.clear()
            return ScalingAction.SCALE_UP if view.can_scale_up else ScalingAction.HOLD

        low = (
            view.starting_servers == 0
            and active > 1
            and not any(view.recent_queue_length)
            and max(utilisation) * active / (active - 1)
            <= config.scale_down_utilisation
        )
        self._low_streak.append(low)
        if (len(self._low_streak) == config.scale_down_decisions and all(self._low_streak)
                and view.can_scale_down):
            self._low_streak.clear()
            return ScalingAction.SCALE_DOWN
        return ScalingAction.HOLD
