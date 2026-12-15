"""Per-seed summaries of benchmark records: median, IQR, mean, sample counts and missingness.

    python -m evaluation.benchmark summarise results/scalability_pilot

Stochastic policy replicates are averaged within each workload seed first, so
every workload seed counts once. Policies are compared on paired workload
seeds. Timing repeats are summarised separately and never mixed with quality
samples. Writes summary.csv, paired.csv and timing.csv next to the records.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Callable

import numpy as np

from evaluation.benchmark import POLICIES
from evaluation.runner import REFERENCE_POLICIES

QUALITY_METRICS = (
    "wait_mean", "wait_median", "wait_p95", "wait_p99", "wait_max", "turnaround_mean",
    "completed_by_horizon", "completed_by_end", "unfinished_queued", "unfinished_running",
    "sla_violation_rate", "sla_violation_upper", "sla_mean_lateness",
    "queue_mean", "queue_peak", "queue_at_horizon", "queue_mean_per_server",
    "cpu_utilisation", "ram_utilisation", "long_wait_fraction", "long_wait_unstarted",
    "burst_unrecovered_cycles", "burst_max_recovery_ticks",
)
EFFORT_METRICS = (
    "can_fit_per_job", "window_can_fit_per_job", "choose_can_fit_per_job",
    "queue_inspections_per_job", "blocked_windows",
    "controller_ns_per_job", "choose_ns_per_job", "simulation_wall_ns_per_job", "peak_rss_mb",
)
LOAD_METRICS = ("expected_cpu_load", "realised_cpu_load", "expected_ram_load", "realised_ram_load")
PAIRED_METRICS = ("wait_p95", "wait_p99", "sla_violation_rate", "queue_mean")
BASELINE = "fcfs-backfill"


def load_records(results: Path, plan: list[dict]) -> list[dict]:
    """Records of the runs in `plan`. Records left from an earlier, different plan are ignored."""
    planned = {entry["run_id"] for entry in plan}
    records = (json.loads(p.read_text(encoding="utf-8")) for p in sorted((results / "runs").glob("*.json")))
    return [r for r in records if r["run_id"] in planned]


def metric_values(record: dict) -> dict[str, float | None]:
    quality, operations, timing = record["quality"], record["operations"], record["timing"]
    jobs = record["workload"]["jobs"]
    rss = record["memory"]["peak_rss_bytes"]
    per_job = (lambda value: value / jobs) if jobs else (lambda value: None)
    values = {name: quality[name] for name in QUALITY_METRICS}
    values.update({name: record["workload"][name] for name in LOAD_METRICS})
    values.update({
        "can_fit_per_job": per_job(sum(operations["can_fit"].values())),
        "window_can_fit_per_job": per_job(operations["can_fit"]["window"]),
        "choose_can_fit_per_job": per_job(operations["can_fit"]["choose"]),
        "queue_inspections_per_job": per_job(operations["queue_inspections"]),
        "blocked_windows": operations["blocked_windows"],
        "controller_ns_per_job": per_job(timing["window_ns"] + timing["choose_ns"] + timing["place_ns"]),
        "choose_ns_per_job": per_job(timing["choose_ns"]),
        "simulation_wall_ns_per_job": per_job(timing["simulation_wall_ns"]),
        "peak_rss_mb": None if rss is None else rss / 1e6,
    })
    return {k: (float(v) if v is not None else None) for k, v in values.items()}


def describe(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "mean": None}
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {"n": len(values), "median": float(median), "q1": float(q1), "q3": float(q3),
            "mean": fmean(values)}


def per_seed_values(
    records: list[dict], values: Callable[[dict], dict] = metric_values
) -> dict[tuple[str, str], dict[int, dict]]:
    """(scenario, policy) -> workload seed -> `values` of each record averaged over policy seeds."""
    replicates = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record["kind"] != "quality" or record["status"] != "ok":
            continue
        spec = record["spec"]
        key = (spec["scenario"]["id"], spec["policy"])
        replicates[key][spec["workload_seed"]].append(values(record))
    result = {}
    for key, seeds in replicates.items():
        result[key] = {}
        for seed, runs in seeds.items():
            merged = {}
            for name in runs[0]:
                present = [r[name] for r in runs if r[name] is not None]
                merged[name] = fmean(present) if present else None
            result[key][seed] = merged
    return result


def summary_rows(plan: list[dict], records: list[dict]) -> list[dict]:
    seeds = per_seed_values(records)
    status = {r["run_id"]: r["status"] for r in records}
    expected_seeds = defaultdict(set)
    statuses = defaultdict(lambda: defaultdict(int))
    for entry in plan:
        if entry["kind"] == "quality":
            key = (entry["scenario"]["id"], entry["policy"])
            expected_seeds[key].add(entry["workload_seed"])
            statuses[key][status.get(entry["run_id"], "unattempted")] += 1
    scenarios = list(dict.fromkeys(scenario for scenario, _ in expected_seeds))
    order = list(POLICIES)
    rows = []
    for key in sorted(expected_seeds, key=lambda k: (scenarios.index(k[0]), order.index(k[1]))):
        scenario, policy = key
        values = seeds.get(key, {})
        for metric in (*QUALITY_METRICS, *EFFORT_METRICS, *LOAD_METRICS):
            present = [v[metric] for v in values.values() if v[metric] is not None]
            rows.append({
                "scenario": scenario,
                "policy": policy,
                "group": "reference" if policy in REFERENCE_POLICIES else "primary",
                "metric": metric,
                **describe(present),
                "expected_seeds": len(expected_seeds[key]),
                "missing_seeds": len(expected_seeds[key] - set(values)),
                "undefined": len(values) - len(present),
                "runs_ok": statuses[key].get("ok", 0),
                "runs_failed": sum(n for s, n in statuses[key].items() if s not in ("ok", "unattempted")),
                "runs_unattempted": statuses[key].get("unattempted", 0),
            })
    return rows


def paired_rows(
    records: list[dict], metrics: tuple[str, ...] = PAIRED_METRICS,
    values: Callable[[dict], dict] = metric_values,
) -> list[dict]:
    """Per-seed differences policy - FCFS-backfill on the same workloads (positive = worse)."""
    seeds = per_seed_values(records, values)
    rows = []
    for (scenario, policy), values in seeds.items():
        baseline = seeds.get((scenario, BASELINE))
        if policy == BASELINE or baseline is None:
            continue
        for metric in metrics:
            diffs = [values[s][metric] - baseline[s][metric] for s in values.keys() & baseline.keys()
                     if values[s][metric] is not None and baseline[s][metric] is not None]
            rows.append({"scenario": scenario, "policy": policy, "metric": metric,
                         "baseline": BASELINE, **describe(diffs)})
    return rows


def timing_rows(records: list[dict]) -> list[dict]:
    """Uninstrumented repeats per case, with the instrumented run's time and schedule check."""
    quality = {}
    repeats = defaultdict(list)
    for record in records:
        if record["status"] != "ok":
            continue
        spec = record["spec"]
        key = (spec["scenario"]["id"], spec["policy"], spec["workload_seed"], spec["policy_seed"])
        if record["kind"] == "quality":
            quality[key] = record
        else:
            repeats[key].append(record)
    rows = []
    for key, runs in repeats.items():
        wall_ms = [r["timing"]["simulation_wall_ns"] / 1e6 for r in runs]
        instrumented = quality.get(key)
        fingerprints = {r["outcome_fingerprint"] for r in runs}
        if instrumented:
            fingerprints.add(instrumented["outcome_fingerprint"])
        rows.append({
            "scenario": key[0], "policy": key[1], "workload_seed": key[2],
            "repeats": len(runs),
            "wall_ms_median": float(np.median(wall_ms)),
            "wall_ms_min": min(wall_ms),
            "wall_ms_max": max(wall_ms),
            "instrumented_wall_ms": (
                instrumented["timing"]["simulation_wall_ns"] / 1e6 if instrumented else None
            ),
            "schedules_identical": len(fingerprints) == 1,
        })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _cell(row: dict | None, scale: float = 1.0, digits: int = 1) -> str:
    if row is None or row["median"] is None:
        return "-"
    return (f"{row['median'] * scale:.{digits}f} "
            f"[{row['q1'] * scale:.{digits}f}, {row['q3'] * scale:.{digits}f}]")


def print_summary(rows: list[dict]) -> None:
    index = {(r["scenario"], r["policy"], r["metric"]): r for r in rows}
    columns = (
        ("p95 wait", "wait_p95", 1, 1),
        ("p99 wait", "wait_p99", 1, 1),
        ("SLA viol %", "sla_violation_rate", 100, 1),
        ("SLA upper %", "sla_violation_upper", 100, 1),
        ("queue", "queue_mean", 1, 1),
        ("can_fit/job", "can_fit_per_job", 1, 0),
        ("ctrl us/job", "controller_ns_per_job", 1e-3, 1),
    )
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        policies = list(dict.fromkeys(r["policy"] for r in rows if r["scenario"] == scenario))
        load = index.get((scenario, policies[0], "realised_cpu_load"))
        print(f"\n{scenario}  (realised CPU load {_cell(load, 1, 3)}; median [IQR] over workload seeds)")
        print(f"{'policy':>14} {'n':>3} {'miss':>4} " + " ".join(f"{c[0]:>20}" for c in columns))
        for policy in policies:
            first = index[(scenario, policy, "wait_p95")]
            cells = [_cell(index.get((scenario, policy, metric)), scale, digits)
                     for _, metric, scale, digits in columns]
            print(f"{policy:>14} {first['n']:>3} {first['missing_seeds']:>4} "
                  + " ".join(f"{c:>20}" for c in cells))


def summarise_directory(results: Path) -> None:
    manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    records = load_records(results, manifest["plan"])
    rows = summary_rows(manifest["plan"], records)
    paired = paired_rows(records)
    timing = timing_rows(records)
    _write_csv(results / "summary.csv", rows)
    _write_csv(results / "paired.csv", paired)
    _write_csv(results / "timing.csv", timing)

    statuses = defaultdict(int)
    for record in records:
        statuses[record["status"]] += 1
    statuses["unattempted"] = len(manifest["plan"]) - len(records)
    print(f"{manifest['experiment']}: " + ", ".join(f"{k} {v}" for k, v in statuses.items()))
    print_summary(rows)
    if timing:
        print("\nTiming repeats (uninstrumented simulation wall time, ms):")
        for row in timing:
            instrumented = row["instrumented_wall_ms"]
            print(f"  {row['scenario']:>12} {row['policy']:>14} w{row['workload_seed']}: "
                  f"median {row['wall_ms_median']:.1f} (min {row['wall_ms_min']:.1f}, "
                  f"max {row['wall_ms_max']:.1f}, n={row['repeats']}); instrumented "
                  f"{instrumented if instrumented is None else f'{instrumented:.1f}'}; "
                  f"schedules identical: {row['schedules_identical']}")
    print(f"\nWrote summary.csv, paired.csv and timing.csv to {results}")
