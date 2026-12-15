"""Evaluate saved tabular Q-learning checkpoints on the reserved test workloads.

Each run directory under results/rl_training/, written by the dashboard's RL
training view, holds training.json and q_table_best.json, the Q-table that
scored best on the validation workloads. The selected checkpoints are run
greedily (no exploration, no Q-table updates) on the test workloads
(agents.q_learning.TEST_SEEDS), next to the heuristics on the same
workloads. The results go to a new directory under
results/rl_training/evaluations/; training results are never changed.

A checkpoint already evaluated on the test workloads, here or with the
dashboard's single-run button, is evaluated again only with --allow-repeat,
and that evaluation is saved separately.

    python -m agents.batch_evaluation --list
    python -m agents.batch_evaluation RUN [RUN ...] [--allow-repeat]

RUN is a run directory, or its name under results/rl_training/.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from agents import q_learning as ql
from evaluation.host import code_version

RESULTS = Path(__file__).resolve().parent.parent / "results" / "rl_training"


def seed_ranges() -> dict:
    return {"validation": [ql.VALIDATION_SEEDS.start, ql.VALIDATION_SEEDS.stop],
            "test": [ql.TEST_SEEDS.start, ql.TEST_SEEDS.stop]}


def load_run(path: Path) -> dict:
    """Summary of a saved run; `problem` says why it cannot be evaluated, if it cannot."""
    saved = json.loads((path / "training.json").read_text())
    config, code = saved.get("config", {}), saved.get("code") or {}
    seeds = saved.get("workload_seeds") or {}
    if not (path / "q_table_best.json").exists():
        problem = "no saved checkpoint"
    elif {key: seeds.get(key) for key in ("validation", "test")} != seed_ranges():
        problem = "other workload seed ranges (older format)"
    else:
        problem = None
    return {
        "name": path.name, "path": path, "config": config, "agent_seed": config.get("seed"),
        "status": saved.get("status"),
        "episodes_completed": saved.get("episodes_completed", saved.get("episode")),
        "best_episode": saved.get("best_episode"),
        "best_validation": None if saved.get("best_score") is None else -saved["best_score"],
        "training_seconds": saved.get("training_seconds"),
        "commit": code.get("commit"), "dirty": code.get("dirty"),
        "tested": bool(saved.get("test")), "problem": problem,
    }


def discover_runs(root: Path = RESULTS) -> list[dict]:
    return [load_run(path.parent) for path in sorted(root.glob("*/training.json"))]


def batch_evaluations(root: Path = RESULTS) -> dict[str, list[str]]:
    """Run name -> the saved evaluations that include it."""
    found = {}
    for path in sorted((root / "evaluations").glob("*/evaluation.json")):
        for run in json.loads(path.read_text())["runs"]:
            found.setdefault(run["name"], []).append(f"evaluations/{path.parent.name}")
    return found


def earlier_test_evaluations(runs: list[dict], root: Path = RESULTS) -> dict[str, list[str]]:
    """Run name -> where it was evaluated on the test workloads before, for runs that were."""
    batches = batch_evaluations(root)
    earlier = {}
    for run in runs:
        where = (["training.json"] if run["tested"] else []) + batches.get(run["name"], [])
        if where:
            earlier[run["name"]] = where
    return earlier


def latest_per_seed(runs: list[dict]) -> list[dict]:
    """The latest finished, evaluable run of each agent seed (names start with the start time)."""
    chosen = {}
    for run in sorted(runs, key=lambda run: run["name"]):
        if run["problem"] is None and run["status"] == "finished":
            chosen[run["agent_seed"]] = run
    return [chosen[seed] for seed in sorted(chosen)]


def selection_warnings(runs: list[dict]) -> list[str]:
    warnings = []
    by_seed = {}
    for run in runs:
        by_seed.setdefault(run["agent_seed"], []).append(run["name"])
    for seed, names in by_seed.items():
        if len(names) > 1:
            warnings.append(f"Agent seed {seed} is selected {len(names)} times "
                            f"({', '.join(names)}); keep one run per seed.")
    settings = {json.dumps({k: v for k, v in run["config"].items() if k != "seed"}, sort_keys=True)
                for run in runs}
    if len(settings) > 1:
        warnings.append("The selected runs were trained with different settings: "
                        + "; ".join(sorted(settings)))
    if len({run["commit"] for run in runs}) > 1:
        warnings.append("The selected runs were trained from different Git commits.")
    if any(run["dirty"] for run in runs):
        warnings.append("Some selected runs were trained from uncommitted changes.")
    for run in runs:
        if run["status"] != "finished":
            warnings.append(f"{run['name']} is {run['status']} after "
                            f"{run['episodes_completed']} episodes.")
    return warnings


def percent(value: float, reference: float) -> float:
    return 100 * (value - reference) / reference if reference else float("nan")


def evaluate(runs: list[dict]) -> dict:
    """Total waiting time of each checkpoint and heuristic on each test workload, and summaries."""
    seeds = ql.TEST_SEEDS
    workloads = [ql.generate_workload(s) for s in seeds]
    waiting = {run["name"]: [-r for r in ql.evaluate_greedy(
        ql.load_q_table(run["path"] / "q_table_best.json"), workloads)] for run in runs}
    heuristics = {name: [-r for r in values]
                  for name, values in ql.baseline_returns(seeds).items()}
    heuristic_means = {name: float(np.mean(values)) for name, values in heuristics.items()}

    per_agent = []
    for run in runs:
        mean = float(np.mean(waiting[run["name"]]))
        row = {"run": run["name"], "agent_seed": run["agent_seed"],
               "best_episode": run["best_episode"], "validation_waiting": run["best_validation"],
               "test_waiting": mean}
        for name, reference in heuristic_means.items():
            row[f"diff_vs_{name}"] = mean - reference
            row[f"pct_diff_vs_{name}"] = percent(mean, reference)
        per_agent.append(row)

    means = np.array([row["test_waiting"] for row in per_agent])
    mean = float(means.mean())
    sd = float(means.std(ddof=1)) if len(means) > 1 else None
    comparison = [{"heuristic": name, "heuristic_waiting": reference, "agent_mean": mean,
                   "agent_sample_sd": sd, "difference": mean - reference,
                   "pct_difference": percent(mean, reference)}
                  for name, reference in heuristic_means.items()]
    return {
        "test_seeds": [seeds.start, seeds.stop],
        "runs": [{key: run[key] for key in ("name", "agent_seed", "config", "status",
                                             "episodes_completed", "best_episode",
                                             "best_validation", "commit", "dirty")}
                 for run in runs],
        "per_agent": per_agent,
        "aggregate": {"agents": len(runs), "mean_test_waiting": mean, "sample_sd": sd},
        "comparison": comparison,
        "per_workload": {"workload_seed": list(seeds), **waiting, **heuristics},
    }


def command(runs: list[dict]) -> str:
    return "python -m agents.batch_evaluation " + " ".join(run["name"] for run in runs)


def new_directory(path: Path) -> Path:
    """Create `path`, or path-2, path-3, ... if it exists, so nothing is overwritten."""
    candidate, n = path, 1
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.name}-{n}")
    candidate.mkdir(parents=True)
    return candidate


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(result: dict, out: Path) -> None:
    (out / "evaluation.json").write_text(json.dumps(result, indent=1))
    _write_csv(out / "per_agent.csv", result["per_agent"])
    _write_csv(out / "comparison.csv", result["comparison"])
    columns = result["per_workload"]
    _write_csv(out / "per_workload.csv",
               [dict(zip(columns, values)) for values in zip(*columns.values())])


def run_evaluation(runs: list[dict], root: Path = RESULTS, allow_repeat: bool = False,
                   out: Path | None = None) -> tuple[dict, Path]:
    """Evaluate `runs` on the test workloads and save the results in a new directory."""
    if not runs:
        raise ValueError("no runs selected")
    problems = [f"{run['name']}: {run['problem']}" for run in runs if run["problem"]]
    if problems:
        raise ValueError("cannot evaluate " + "; ".join(problems))
    earlier = earlier_test_evaluations(runs, root)
    if earlier and not allow_repeat:
        raise ValueError("already evaluated on the test workloads: "
                         + "; ".join(f"{name} ({', '.join(where)})"
                                     for name, where in earlier.items())
                         + ". Use allow_repeat (--allow-repeat) to evaluate them again.")
    result = evaluate(runs)
    result.update(created=datetime.now().isoformat(timespec="seconds"), code=code_version(),
                  warnings=selection_warnings(runs), repeated=earlier,
                  command=command(runs) + (" --allow-repeat" if earlier else ""))
    out = new_directory(out or root / "evaluations" / f"{datetime.now():%Y%m%d-%H%M%S}")
    save(result, out)
    return result, out


def _print_runs(runs: list[dict], earlier: dict) -> None:
    print(f"{'run':36s} seed {'status':9s} {'episodes':>9s} alpha  gamma  eps        "
          f"every  best ep  valid  note")
    for run in runs:
        c = run["config"]
        best = "-" if run["best_validation"] is None else f"{run['best_validation']:.2f}"
        note = run["problem"] or ("tested before" if run["name"] in earlier else "")
        print(f"{run['name']:36s} {run['agent_seed']!s:>4s} {run['status']!s:9s} "
              f"{run['episodes_completed']!s:>9s} {c.get('alpha')!s:6s} {c.get('gamma')!s:6s} "
              f"{c.get('epsilon_start')}-{c.get('epsilon_end')!s:7s} {c.get('eval_every')!s:>5s} "
              f"{run['best_episode']!s:>8s} {best:>6s}  {note}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*",
                        help="run directories, or names under results/rl_training")
    parser.add_argument("--list", action="store_true", help="list the saved runs and stop")
    parser.add_argument("--allow-repeat", action="store_true",
                        help="evaluate checkpoints already evaluated on the test workloads")
    parser.add_argument("--out", type=Path, help="new directory for the results")
    args = parser.parse_args(argv)

    if args.list or not args.runs:
        runs = discover_runs(RESULTS)
        _print_runs(runs, earlier_test_evaluations(runs, RESULTS))
        latest = latest_per_seed(runs)
        if latest:
            print(f"\nLatest finished run per seed:\n  {command(latest)}")
        return

    runs = [load_run(Path(name) if Path(name).is_dir() else RESULTS / name) for name in args.runs]
    for warning in selection_warnings(runs):
        print(f"Warning: {warning}")
    try:
        result, out = run_evaluation(runs, RESULTS, args.allow_repeat, args.out)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")

    print(f"Mean total waiting time on {len(ql.TEST_SEEDS)} test workloads (lower is better):")
    for row in result["per_agent"]:
        print(f"  {row['run']:36s} seed {row['agent_seed']}: {row['test_waiting']:.3f}")
    aggregate = result["aggregate"]
    sd = "-" if aggregate["sample_sd"] is None else f"{aggregate['sample_sd']:.3f}"
    print(f"  q-learning, {aggregate['agents']} agents: mean {aggregate['mean_test_waiting']:.3f}, "
          f"sample sd {sd}")
    for row in result["comparison"]:
        print(f"  {row['heuristic']:15s} {row['heuristic_waiting']:.3f}   q-learning "
              f"{row['difference']:+.3f} ({row['pct_difference']:+.1f}%)")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
