"""Compare fixed capacity with threshold-based autoscaling under the same scheduler.

    python -m evaluation.autoscaling --workloads light medium heavy bursty --seeds 0 1 2 3 4

For each workload seed the workload is generated once, from the same profile
calibration as the comparison runner (the five-server reference cluster),
and each configuration runs on its own fresh copy of the jobs, its own fresh
cluster of `max_servers` slots and its own scheduler. "fixed" and
"threshold" share the scheduler, initial active servers, server
specification, SLA deadlines, energy model, arrival horizon and maximum drain
period, so only the capacity controller differs: that is the fair
comparison. "fixed-max" keeps every slot active from the start. It is a
reference for over-provisioned capacity, not a third adaptive controller.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
from statistics import fmean

from env.autoscaler import Autoscaler, FixedCapacityController, ThresholdConfig, ThresholdController
from env.capacity import CapacityConfig, CapacityManager
from env.cluster import Cluster
from env.energy import SYNTHETIC_TOU_PRICE, EnergyMeter, EnergyModel, TimeOfUsePrice
from env.simulator import SLA_SLOWDOWN, Scheduler, SimulationMetrics, Simulator
from env.workload import JobSpec, instantiate_jobs, validate_workload
from env.workload_generator import (
    DEFAULT_DRAIN,
    PROFILES,
    REFERENCE_SERVER_CPU,
    REFERENCE_SERVER_MEMORY,
    SEED_RANGES,
    generate_workload,
    profile_config,
    reference_servers,
)
from evaluation.runner import (
    PRIMARY_POLICIES,
    RunResult,
    _check_limits,
    _mean,
    print_table,
    summarise,
)

# Seeds each --mode may use. Final-test seeds are only reachable with --mode final.
MODE_SEEDS = {
    "development": SEED_RANGES["training"],
    "validation": SEED_RANGES["validation"],
    "final": SEED_RANGES["test"],
}

REFERENCE = "fixed-max"
CONTROLLERS: dict[str, Callable[[ThresholdConfig], Autoscaler]] = {
    "fixed": lambda thresholds: FixedCapacityController(),
    "threshold": lambda thresholds: ThresholdController(thresholds),
    REFERENCE: lambda thresholds: FixedCapacityController(),
}


def configuration_capacity(name: str, capacity: CapacityConfig) -> CapacityConfig:
    """The reference starts with, and keeps, every slot active; the others use `capacity`."""
    if name == REFERENCE:
        return replace(capacity, initial_servers=capacity.max_servers,
                       min_servers=capacity.max_servers)
    return capacity


def run_with_capacity(
    specs: Sequence[JobSpec], scheduler: Scheduler, controller: Autoscaler,
    horizon: int, drain: int,
    capacity: CapacityConfig = CapacityConfig(),
    energy_model: EnergyModel = EnergyModel(),
    price: TimeOfUsePrice | None = None,
    server_cpu: float = REFERENCE_SERVER_CPU,
    server_memory: float = REFERENCE_SERVER_MEMORY,
    record_events: bool = True,
) -> SimulationMetrics:
    """Run one workload on `capacity.max_servers` slots under `controller`, metering energy."""
    _check_limits(horizon, drain)
    cluster = Cluster(servers=reference_servers(capacity.max_servers, server_cpu, server_memory))
    simulator = Simulator(
        cluster, scheduler, instantiate_jobs(specs), record_events=record_events,
        capacity=CapacityManager(cluster, capacity), autoscaler=controller,
        energy=EnergyMeter(energy_model, horizon, price),
    )
    return simulator.run(max_timesteps=horizon + drain)


def compare_controllers(
    profile: str,
    seeds: Sequence[int],
    horizon: int,
    drain: int = DEFAULT_DRAIN,
    capacity: CapacityConfig = CapacityConfig(),
    thresholds: ThresholdConfig = ThresholdConfig(),
    energy_model: EnergyModel = EnergyModel(),
    price: TimeOfUsePrice | None = None,
    policy: str = "fcfs-backfill",
    controllers: Sequence[str] = tuple(CONTROLLERS),
) -> list[RunResult]:
    """Run every controller on identical workloads; RunResult.policy holds the controller name."""
    results = []
    for seed in seeds:
        specs = generate_workload(profile_config(profile, seed, horizon))
        validate_workload(specs, reference_servers())
        for name in controllers:
            metrics = run_with_capacity(
                specs, PRIMARY_POLICIES[policy](seed), CONTROLLERS[name](thresholds), horizon,
                drain, configuration_capacity(name, capacity), energy_model, price,
                record_events=False,
            )
            results.append(RunResult(name, seed, metrics))
    return results


def _percent(value: float | None) -> float | None:
    return None if value is None else 100 * value


def capacity_summary(results: list[RunResult], horizon: int) -> list[dict]:
    """One row per controller: energy and capacity columns, computed per seed then averaged.

    Column definitions are in docs/EXPERIMENT_PROTOCOL.md (Autoscaling comparison).
    """
    rows = []
    for controller in dict.fromkeys(r.policy for r in results):
        runs = [r.metrics for r in results if r.policy == controller]
        rows.append({
            "policy": controller,
            "energy T": _mean([m.energy.horizon_energy for m in runs]),
            "cost T": _mean([m.energy.horizon_cost for m in runs]),
            "energy": _mean([m.energy.run_energy for m in runs]),
            "drain E": _mean([m.energy.drain_energy for m in runs]),
            "startup E": _mean([m.energy.startup_energy for m in runs]),
            "E/job": _mean([m.energy.energy_per_job(m.completed_count) for m in runs]),
            "mean srv": _mean([m.capacity.mean_active_over(horizon) for m in runs]),
            "peak srv": _mean([m.capacity.peak_active for m in runs]),
            "srv-ticks": _mean([m.capacity.active_server_ticks for m in runs]),
            "starts": _mean([m.capacity.activations for m in runs]),
            "stops": _mean([m.capacity.deactivations for m in runs]),
            "rejected": _mean([m.capacity.rejected_requests for m in runs]),
            "pending end": _mean([m.capacity.final_starting for m in runs]),
        })
    return rows


def paired_differences(
    results: list[RunResult], controller: str = "threshold", baseline: str = "fixed",
    sla_slowdown: float = SLA_SLOWDOWN,
) -> list[dict]:
    """Per-seed difference (controller - baseline) of key outcomes: mean, min and max over seeds.

    Negative values mean lower than the baseline. Waiting time and lateness
    are lower bounds while jobs are unfinished, so they are read together
    with the unfinished-job difference.
    """
    by_key = {(r.policy, r.workload_seed): r.metrics for r in results}
    measures: dict[str, Callable[[SimulationMetrics], float | None]] = {
        "unfinished": lambda m: m.unfinished_count,
        "wait LB": lambda m: m.censored_average_waiting_time,
        "p95 wait LB": lambda m: m.censored_p95_waiting_time,
        "SLA viol %": lambda m: _percent(m.sla(sla_slowdown).violation_rate),
        "energy T": lambda m: m.energy.horizon_energy,
        "energy": lambda m: m.energy.run_energy,
    }
    seeds = list(dict.fromkeys(r.workload_seed for r in results))
    rows = []
    for name, measure in measures.items():
        diffs = []
        for seed in seeds:
            a, b = measure(by_key[(controller, seed)]), measure(by_key[(baseline, seed)])
            if a is not None and b is not None:
                diffs.append(a - b)
        rows.append({
            "policy": controller, "measure": name,
            "mean": fmean(diffs) if diffs else float("nan"),
            "min": min(diffs, default=float("nan")),
            "max": max(diffs, default=float("nan")),
            "seeds": len(diffs),
        })
    return rows


def _print_differences(rows: list[dict]) -> None:
    for row in rows:
        print(f"  {row['measure']:>12}: {row['mean']:>10.2f}  [{row['min']:.2f}, "
              f"{row['max']:.2f}]  ({row['seeds']} seeds)")


def main(argv: list[str] | None = None) -> None:
    defaults, default_thresholds = CapacityConfig(), ThresholdConfig()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workloads", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=1000,
                        help="arrival horizon (default 1000)")
    parser.add_argument("--drain", type=int, default=DEFAULT_DRAIN)
    parser.add_argument("--initial-servers", type=int, default=defaults.initial_servers)
    parser.add_argument("--min-servers", type=int, default=defaults.min_servers)
    parser.add_argument("--max-servers", type=int, default=defaults.max_servers)
    parser.add_argument("--startup-delay", type=int, default=defaults.startup_delay)
    parser.add_argument("--interval", type=int, default=defaults.decision_interval,
                        help="ticks between scaling decisions")
    parser.add_argument("--cooldown", type=int, default=defaults.cooldown)
    parser.add_argument("--up-utilisation", type=float,
                        default=default_thresholds.scale_up_utilisation)
    parser.add_argument("--up-backlog", type=float, default=default_thresholds.scale_up_backlog,
                        help="mean queued jobs per active or starting server")
    parser.add_argument("--down-utilisation", type=float,
                        default=default_thresholds.scale_down_utilisation)
    parser.add_argument("--starting-power", type=float, default=EnergyModel().starting_power)
    parser.add_argument("--price", choices=["flat", "tou"], default="flat",
                        help="synthetic energy price factor (default flat = 1)")
    parser.add_argument("--sla-slowdown", type=float, default=SLA_SLOWDOWN)
    parser.add_argument("--mode", choices=MODE_SEEDS, default="development",
                        help="development: seeds 0-999; validation: 10000-10099; "
                             "final: 20000-20099, for the final evaluation only")
    args = parser.parse_args(argv)
    if args.timesteps <= 0 or args.drain < 0:
        parser.error("--timesteps must be > 0 and --drain must be >= 0")
    allowed = MODE_SEEDS[args.mode]
    outside = [s for s in args.seeds if s not in allowed]
    if outside:
        parser.error(f"seeds {outside} are outside the {args.mode} range "
                     f"{allowed.start}-{allowed.stop - 1}")
    try:
        capacity = CapacityConfig(args.initial_servers, args.min_servers, args.max_servers,
                                  args.startup_delay, args.interval, args.cooldown)
        thresholds = ThresholdConfig(args.up_utilisation, args.up_backlog,
                                     args.down_utilisation)
        energy_model = EnergyModel(starting_power=args.starting_power)
    except ValueError as error:
        parser.error(str(error))
    price = SYNTHETIC_TOU_PRICE if args.price == "tou" else None

    print(f"Scheduler fcfs-backfill; {args.mode} seeds {args.seeds}; arrival horizon "
          f"{args.timesteps}, max drain {args.drain}.")
    print(f"Server slots {capacity.max_servers} x {REFERENCE_SERVER_CPU:g} CPU / "
          f"{REFERENCE_SERVER_MEMORY:g} GB; {capacity.initial_servers} active at the start, "
          f"minimum {capacity.min_servers}; startup delay {capacity.startup_delay}, decision "
          f"interval {capacity.decision_interval}, cooldown {capacity.cooldown} ticks.")
    print(f"Threshold controller: {thresholds}.")
    print(f"Power: idle {energy_model.idle_power:g}, peak {energy_model.peak_power:g}, starting "
          f"{energy_model.starting_power:g}, inactive {energy_model.inactive_power:g} "
          f"(normalised units); price {args.price}.")
    print("Workloads are calibrated for the 5-server reference cluster in every configuration.")
    print("Each value is computed per seed, then averaged over seeds. Queue, CPU % and RAM % cover")
    print("the arrival horizon and are relative to the servers active in each tick. Read energy")
    print("together with unfinished jobs, waits and SLA: less energy with fewer jobs completed")
    print("is not an improvement.")
    print(f"'fixed' and 'threshold' start with the same servers (the fair comparison). "
          f"'{REFERENCE}' keeps all")
    print(f"{capacity.max_servers} slots active throughout: an over-provisioned reference only.")
    for profile in args.workloads:
        results = compare_controllers(profile, args.seeds, args.timesteps, args.drain, capacity,
                                      thresholds, energy_model, price)
        print()
        print(f"== {profile} ==")
        print_table(summarise(results, args.timesteps, args.sla_slowdown))
        print()
        print_table(capacity_summary(results, args.timesteps), width=11)
        print()
        print("Fair comparison, paired per-seed differences threshold - fixed "
              "(mean, min, max over seeds):")
        _print_differences(paired_differences(results, sla_slowdown=args.sla_slowdown))
        print(f"Reference only, threshold - {REFERENCE} (different initial capacity):")
        _print_differences(paired_differences(results, baseline=REFERENCE,
                                              sla_slowdown=args.sla_slowdown))


if __name__ == "__main__":
    main()
