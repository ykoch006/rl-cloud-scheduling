"""Normalised energy accounting for server slots.

Power is in normalised units, where 1.0 is one server's peak power, and
energy is power x ticks. Neither is a physical quantity: they are not watts
or kWh, and the price factor below is not money. They let configurations be
compared on the same scale. See docs/MODEL_ASSUMPTIONS.md, Energy.

An active server's power follows the linear model

    P(u) = P_idle + (P_peak - P_idle) x u

where u is the fraction of its CPU reserved by running jobs. Reservations
are a proxy for activity, not measured electrical utilisation: a job is
assumed to use everything it reserves for its whole duration.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from env.server import Server, ServerState
from env.validation import is_finite_number, is_integer


@dataclass(frozen=True)
class EnergyModel:
    """Power drawn by one server slot in each lifecycle state, in normalised units."""

    idle_power: float = 0.6
    peak_power: float = 1.0
    starting_power: float = 0.6
    inactive_power: float = 0.0

    def __post_init__(self) -> None:
        for name in ("idle_power", "peak_power", "starting_power", "inactive_power"):
            value = getattr(self, name)
            if not is_finite_number(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        if self.peak_power < self.idle_power:
            raise ValueError("peak_power must be >= idle_power")

    def server_power(self, server: Server) -> float:
        if server.state is ServerState.ACTIVE:
            return self.idle_power + (self.peak_power - self.idle_power) * server.cpu_utilisation()
        if server.state is ServerState.STARTING:
            return self.starting_power
        return self.inactive_power


@dataclass(frozen=True)
class TimeOfUsePrice:
    """A synthetic, deterministic energy price factor that repeats every `period` ticks.

    Ticks peak_start..peak_start+peak_length-1 of each period cost
    `peak_factor` per unit of energy; every other tick costs `offpeak_factor`.
    The factors are dimensionless weights, not tariffs.
    """

    period: int
    peak_start: int
    peak_length: int
    peak_factor: float
    offpeak_factor: float = 1.0

    def __post_init__(self) -> None:
        for name in ("period", "peak_start", "peak_length"):
            if not is_integer(getattr(self, name)):
                raise ValueError(f"{name} must be an integer, got {getattr(self, name)!r}")
        if self.period < 1 or self.peak_start < 0 or self.peak_length < 0:
            raise ValueError("need period >= 1, peak_start >= 0 and peak_length >= 0")
        if self.peak_start + self.peak_length > self.period:
            raise ValueError("the peak must fit inside one period")
        for name in ("peak_factor", "offpeak_factor"):
            value = getattr(self, name)
            if not is_finite_number(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")

    def __call__(self, tick: int) -> float:
        phase = tick % self.period
        in_peak = self.peak_start <= phase < self.peak_start + self.peak_length
        return self.peak_factor if in_peak else self.offpeak_factor


# Provisional synthetic schedule: the second half of every 200 ticks costs twice as much.
SYNTHETIC_TOU_PRICE = TimeOfUsePrice(period=200, peak_start=100, peak_length=100, peak_factor=2.0)


@dataclass
class EnergyMeter:
    """Energy and cost of every server slot, charged exactly once per simulated tick.

    `record` is called once per tick after scheduling. Entry t of `energy` is
    E(t), the sum of every slot's power during tick t, and entry t of `cost`
    is E(t) x price(t); with no price schedule the price is 1. The horizon,
    drain and run windows are defined in docs/EXPERIMENT_PROTOCOL.md.
    """

    model: EnergyModel
    horizon: int
    price: TimeOfUsePrice | None = None
    energy: list[float] = field(default_factory=list, init=False)
    cost: list[float] = field(default_factory=list, init=False)
    startup_energy: float = field(default=0.0, init=False)
    end_power: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not is_integer(self.horizon) or self.horizon < 0:
            raise ValueError(f"horizon must be an integer >= 0, got {self.horizon!r}")

    def price_at(self, tick: int) -> float:
        return 1.0 if self.price is None else self.price(tick)

    def record(self, servers: Sequence[Server], tick: int) -> float:
        """Charge tick `tick` and return its energy E(t)."""
        if tick != len(self.energy):
            raise RuntimeError(
                f"energy for tick {tick} recorded out of order; next expected tick is "
                f"{len(self.energy)}"
            )
        model = self.model
        total = 0.0
        for server in servers:
            power = model.server_power(server)
            if server.state is ServerState.STARTING:
                self.startup_energy += power
            total += power
        self.energy.append(total)
        self.cost.append(total * self.price_at(tick))
        return total

    def finalise(self, servers: Sequence[Server]) -> None:
        """Note the power drawn when the run ended, for padding the horizon window."""
        self.end_power = math.fsum(self.model.server_power(server) for server in servers)

    def _padding(self) -> range:
        padding = range(len(self.energy), self.horizon)
        if padding and self.end_power is None:
            raise RuntimeError("the run has not reached the horizon; call finalise() first")
        return padding

    @property
    def run_energy(self) -> float:
        return math.fsum(self.energy)

    @property
    def run_cost(self) -> float:
        return math.fsum(self.cost)

    @property
    def horizon_energy(self) -> float:
        padding = self._padding()
        return math.fsum(self.energy[:self.horizon] + [self.end_power] * len(padding))

    @property
    def horizon_cost(self) -> float:
        extra = [self.end_power * self.price_at(t) for t in self._padding()]
        return math.fsum(self.cost[:self.horizon] + extra)

    @property
    def drain_energy(self) -> float:
        return math.fsum(self.energy[self.horizon:])

    def energy_per_job(self, completed_jobs: int) -> float | None:
        """Run energy divided by the jobs that completed, or None if none did."""
        return self.run_energy / completed_jobs if completed_jobs else None
