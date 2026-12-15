"""Scalability-experiments view of the dashboard.

Reads what `python -m evaluation.benchmark run` and `summarise` left under results/:
manifest.json, summary.csv, paired.csv, timing.csv and the per-run records in runs/.
Nothing is simulated again. Every point is the median over workload seeds, and the bars
run from Q1 to Q3 over those seeds: they show spread across workloads and are not
confidence intervals. Random-valid replicates are averaged within each workload seed by
evaluation.benchmark_summary before any of this, so each workload seed counts once.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from evaluation.benchmark import CPU_CLASSES, LONG_WAIT, POLICIES
from evaluation.benchmark_summary import (
    BASELINE,
    PAIRED_METRICS,
    describe,
    load_records,
    paired_rows,
    per_seed_values,
    summary_rows,
    timing_rows,
)
from evaluation.host import code_version
from evaluation.runner import REFERENCE_POLICIES

RESULTS = Path(__file__).parent / "results"

# Scenario fields a sweep may vary, with their axis labels.
SWEEPS = {
    "servers": "Number of servers",
    "cpu_load": "Expected CPU offered load",
    "burst_multiplier": "Peak arrival-rate multiplier",
    "candidate_limit": "Candidate limit K",
}
# Metrics measured with the host clock. With records from several hosts these are
# recomputed from one host's records instead of the pooled summary.
HOST_TIMED_METRICS = ("controller_ns_per_job", "choose_ns_per_job", "simulation_wall_ns_per_job",
                      "peak_rss_mb")

COLOURS = {
    "fcfs-backfill": "#257de0",
    "sjf": "#f47230",
    "best-fit": "#00b894",
    "round-robin": "#f2a600",
    "random-valid": "#ee7fac",
    "fcfs-strict": "#666666",
}
MARKERS = {
    "fcfs-backfill": "circle",
    "sjf": "square",
    "best-fit": "triangle-up",
    "round-robin": "diamond",
    "random-valid": "triangle-down",
    "fcfs-strict": "x",
}
CLASS_LABELS = {name: (f"{name} (<{high:g} CPU)" if low == 0
                       else f"{name} (≥{low:g} CPU)" if high == float("inf")
                       else f"{name} ({low:g}–<{high:g} CPU)")
                for name, low, high in CPU_CLASSES}

IQR_NOTE = ("Points are medians over workload seeds; bars span Q1–Q3 over the same seeds "
            "(spread across workloads, not a confidence interval).")


def label(policy: str) -> str:
    return f"{policy} (reference)" if policy in REFERENCE_POLICIES else policy


# --- Loading ------------------------------------------------------------------------


def discover_experiments(root: Path = RESULTS) -> list[Path]:
    """Result directories that have a manifest, i.e. were started by the benchmark runner."""
    return sorted(path.parent for path in root.glob("*/manifest.json"))


def summary_is_current(summary: pd.DataFrame, records: list[dict]) -> bool:
    """Whether summary.csv counts the same quality runs as the records now on disk."""
    quality = [r for r in records if r["kind"] == "quality"]
    rows = summary[summary["metric"] == summary["metric"].iloc[0]]
    ok = sum(r["status"] == "ok" for r in quality)
    return rows["runs_ok"].sum() == ok and rows["runs_failed"].sum() == len(quality) - ok


def load_experiment(path: Path) -> dict:
    """Manifest, records and summary tables of one result directory.

    The CSVs written by `summarise` are used when they match the records. If they are
    missing or older than the records, the same summary functions are applied to the
    records instead, which reads results and never re-runs a simulation.
    """
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    plan = manifest["plan"]
    records = load_records(path, plan) if (path / "runs").exists() else []
    summary_csv = path / "summary.csv"
    summary = pd.read_csv(summary_csv) if summary_csv.exists() else None
    if summary is not None and not summary.empty and summary_is_current(summary, records):
        source = "summary.csv, paired.csv and timing.csv"
        paired = read_csv(path / "paired.csv")
        timing = read_csv(path / "timing.csv")
    else:
        source = "the run records (the summary CSVs are missing or out of date)"
        summary = pd.DataFrame(summary_rows(plan, records))
        paired = pd.DataFrame(paired_rows(records))
        timing = pd.DataFrame(timing_rows(records))
    return {"path": path, "manifest": manifest, "plan": plan, "records": records,
            "summary": summary, "paired": paired, "timing": timing, "source": source}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def scenarios(plan: list[dict]) -> dict[str, dict]:
    """Scenario id -> settings, in plan order."""
    return {entry["scenario"]["id"]: entry["scenario"] for entry in plan}


def run_counts(plan: list[dict], records: list[dict]) -> pd.DataFrame:
    """Planned runs per kind, split by status; planned runs without a record are 'missing'."""
    status = {r["run_id"]: r["status"] for r in records}
    rows = pd.DataFrame([{"kind": e["kind"], "status": status.get(e["run_id"], "missing")}
                         for e in plan])
    if rows.empty:
        return rows
    return rows.value_counts().unstack(fill_value=0).reset_index()


def host_key(record: dict) -> str | None:
    host = record.get("host")
    return None if host is None else json.dumps(host, sort_keys=True)


def sweep(settings: dict[str, dict], parameter: str) -> list[str]:
    """Scenario ids that differ from the reference scenario in `parameter` alone, sorted by it.

    The reference scenario is the shared point of every sweep. A scenario that changes
    any other setting as well is left out, so one sweep never mixes parameters.
    """
    base = settings.get("reference")
    if base is None:
        return []
    members = [
        scenario_id for scenario_id, scenario in settings.items()
        if all(scenario[k] == base[k] for k in scenario if k not in ("id", parameter))
    ]
    members.sort(key=lambda scenario_id: settings[scenario_id][parameter])
    return members if len({settings[s][parameter] for s in members}) > 1 else []


def sweep_rows(summary: pd.DataFrame, settings: dict[str, dict], ids: list[str], parameter: str,
               metric: str, policies: list[str]) -> pd.DataFrame:
    rows = summary[(summary["metric"] == metric) & summary["scenario"].isin(ids)
                   & summary["policy"].isin(policies)].copy()
    rows.insert(0, parameter, rows["scenario"].map(lambda s: settings[s][parameter]))
    return rows.sort_values([parameter, "policy"])


def class_waits(record: dict) -> dict:
    """Per-run waiting-time statistics of each CPU-demand class, as benchmark recorded them."""
    by_class = record["quality"]["waits_by_cpu_class"]
    return {f"{name}_{stat}": by_class[name][stat]
            for name, _, _ in CPU_CLASSES for stat in ("mean", "p95", "max")}


def fairness_rows(records: list[dict], scenario: str, stat: str,
                  policies: list[str]) -> pd.DataFrame:
    """Median and quartiles over workload seeds of each class's per-run `stat` wait."""
    chosen = [r for r in records if r["spec"]["scenario"]["id"] == scenario]
    rows = []
    for (_, policy), seeds in per_seed_values(chosen, class_waits).items():
        if policy not in policies:
            continue
        for name, _, _ in CPU_CLASSES:
            values = [v[f"{name}_{stat}"] for v in seeds.values() if v[f"{name}_{stat}"] is not None]
            rows.append({"policy": policy, "cpu_class": name, **describe(values),
                         "undefined": len(seeds) - len(values)})
    order = list(POLICIES)
    return pd.DataFrame(sorted(rows, key=lambda row: order.index(row["policy"])))


def fairness_paired_rows(records: list[dict], scenario: str, stat: str,
                         policies: list[str]) -> pd.DataFrame:
    """Per-seed class-wait differences policy - FCFS-backfill on the same workloads."""
    chosen = [r for r in records if r["spec"]["scenario"]["id"] == scenario]
    metrics = tuple(f"{name}_{stat}" for name, _, _ in CPU_CLASSES)
    rows = pd.DataFrame(paired_rows(chosen, metrics, class_waits))
    if rows.empty:
        return rows
    rows = rows[rows["policy"].isin(policies)]
    rows.insert(2, "cpu_class", rows.pop("metric").str.rsplit("_", n=1).str[0])
    return rows.sort_values("policy", key=lambda column: column.map(list(POLICIES).index),
                            kind="stable")


def incomplete_runs(records: list[dict], ids: list[str]) -> list[str]:
    """Quality runs in `ids` that ended with jobs unfinished."""
    return sorted(
        r["run_id"] for r in records
        if r["kind"] == "quality" and r["status"] == "ok"
        and r["spec"]["scenario"]["id"] in ids and r["quality"]["completed_by_end"] < 1
    )


# --- Figures ------------------------------------------------------------------------


def _layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title, template="simple_white", height=460, hovermode="closest",
        xaxis_title=x_title, yaxis_title=y_title,
        legend={"orientation": "h", "yanchor": "top", "y": -0.25, "x": 0},
        margin={"l": 60, "r": 20, "t": 50, "b": 100},
    )
    fig.update_yaxes(showgrid=True, rangemode="tozero")
    return fig


def _errorbar_trace(policy: str, x, rows: pd.DataFrame, scale: float, **kwargs) -> go.Scatter:
    median, q1, q3 = rows["median"] * scale, rows["q1"] * scale, rows["q3"] * scale
    return go.Scatter(
        x=x, y=median, name=label(policy),
        error_y={"type": "data", "array": q3 - median, "arrayminus": median - q1,
                 "thickness": 1, "width": 4},
        marker={"color": COLOURS.get(policy, "#191919"), "symbol": MARKERS.get(policy, "circle"),
                "size": 8},
        customdata=list(zip(q1, q3, rows["n"])),
        hovertemplate=(f"<b>{label(policy)}</b><br>%{{x}}<br>median %{{y:.4g}}<br>"
                       "Q1 %{customdata[0]:.4g}, Q3 %{customdata[1]:.4g}<br>"
                       "workload seeds %{customdata[2]}<extra></extra>"),
        **kwargs,
    )


def sweep_figure(rows: pd.DataFrame, parameter: str, title: str, y_title: str,
                 scale: float = 1.0) -> go.Figure:
    """Median and Q1–Q3 per policy against a numeric scenario parameter."""
    fig = go.Figure()
    rows = rows.dropna(subset=["median"])
    for policy in POLICIES:
        part = rows[rows["policy"] == policy]
        if not part.empty:
            dash = "dash" if policy in REFERENCE_POLICIES else "solid"
            fig.add_trace(_errorbar_trace(policy, part[parameter], part, scale,
                                          mode="lines+markers", line={"width": 2, "dash": dash}))
    fig.update_xaxes(tickvals=sorted(rows[parameter].unique()))
    return _layout(fig, title, SWEEPS[parameter], y_title)


def policy_figure(rows: pd.DataFrame, title: str, y_title: str, scale: float = 1.0,
                  zero_line: bool = False) -> go.Figure:
    """Median and Q1–Q3 per policy, one point per policy."""
    fig = go.Figure()
    rows = rows.dropna(subset=["median"])
    for policy in POLICIES:
        part = rows[rows["policy"] == policy]
        if not part.empty:
            fig.add_trace(_errorbar_trace(policy, [label(policy)], part, scale, mode="markers",
                                          showlegend=False))
    if zero_line:
        fig.add_hline(y=0, line={"color": "#999999", "width": 1})
    fig = _layout(fig, title, "Policy", y_title)
    if zero_line:
        fig.update_yaxes(rangemode="normal")
    return fig


def fairness_figure(rows: pd.DataFrame, title: str, y_title: str) -> go.Figure:
    """Per-class median and Q1–Q3, policies side by side within each class."""
    fig = go.Figure()
    rows = rows.dropna(subset=["median"])
    present = [p for p in POLICIES if p in set(rows["policy"])]
    for i, policy in enumerate(present):
        part = rows[rows["policy"] == policy]
        offset = (i - (len(present) - 1) / 2) * 0.1
        x = [[name for name, _, _ in CPU_CLASSES].index(c) + offset for c in part["cpu_class"]]
        fig.add_trace(_errorbar_trace(policy, x, part, 1.0, mode="markers"))
    fig.update_xaxes(tickvals=list(range(len(CPU_CLASSES))),
                     ticktext=[CLASS_LABELS[name] for name, _, _ in CPU_CLASSES])
    return _layout(fig, title, "Job CPU demand class", y_title)


def timing_figure(records: list[dict], policies: list[str]) -> go.Figure:
    """Each uninstrumented timing repeat, next to the instrumented quality run of the same case."""
    fig = go.Figure()
    cases = {}
    for record in records:
        spec = record["spec"]
        if record["status"] != "ok" or spec["policy"] not in policies:
            continue
        case = f"{spec['scenario']['id']} / {spec['policy']} / w{spec['workload_seed']}"
        cases.setdefault(case, {"timing": [], "quality": []})[record["kind"]].append(
            record["timing"]["simulation_wall_ns"] / 1e6)
    cases = {case: runs for case, runs in sorted(cases.items()) if runs["timing"]}
    for kind, name, symbol in (("timing", "uninstrumented repeat", "circle"),
                               ("quality", "instrumented quality run", "x-thin-open")):
        x = [case for case, runs in cases.items() for _ in runs[kind]]
        y = [ms for runs in cases.values() for ms in runs[kind]]
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=name,
                                 marker={"symbol": symbol, "size": 9,
                                         "color": "#257de0" if kind == "timing" else "#f47230",
                                         "line": {"width": 2}},
                                 hovertemplate="%{x}<br>%{y:.2f} ms<extra>" + name + "</extra>"))
    return _layout(fig, "Simulation wall time per run", "Scenario / policy / workload seed",
                   "Wall time (ms)")


# --- Page ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Reading results")
def _cached_experiment(path: str, stamp: tuple) -> dict:
    return load_experiment(Path(path))


def _stamp(path: Path) -> tuple:
    files = [path / "manifest.json", path / "summary.csv", path / "paired.csv",
             path / "timing.csv", path / "runs"]
    return tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files)


def _show(fig: go.Figure, data: pd.DataFrame, name: str, image_format: str) -> None:
    config = {"displaylogo": False,
              "toImageButtonOptions": {"format": image_format, "filename": name,
                                       "scale": 3 if image_format == "png" else 1}}
    st.plotly_chart(fig, config=config, key=f"fig-{name}")
    st.download_button(f"Data ({name}.csv)", data.to_csv(index=False), f"{name}.csv", "text/csv",
                       key=f"csv-{name}")


def _metric_figures(view: dict, parameter: str, figures: list[tuple]) -> None:
    """One sweep figure per (metric, title, y axis, scale), two per row."""
    ids = sweep(view["settings"], parameter)
    if not ids:
        st.info(f"This experiment has no scenarios that vary {SWEEPS[parameter].lower()} alone.")
        return
    st.caption(f"Scenarios in this sweep: {', '.join(ids)}. Every other setting is the "
               f"reference scenario's. {IQR_NOTE}")
    columns = st.columns(2)
    for i, (metric, title, y_title, scale) in enumerate(figures):
        summary = view["timed_summary"] if metric in HOST_TIMED_METRICS else view["summary"]
        rows = sweep_rows(summary, view["settings"], ids, parameter, metric, view["policies"])
        with columns[i % 2]:
            _show(sweep_figure(rows, parameter, title, y_title, scale), rows,
                  f"{view['name']}_{parameter}_{metric}", view["format"])
    incomplete = incomplete_runs(view["records"], ids)
    if incomplete:
        st.warning(f"{len(incomplete)} runs in this sweep ended with unfinished jobs. Their wait "
                   "statistics use waits censored at the end of the run, and their SLA rate "
                   "counts only known violations, so both are lower bounds "
                   "(sla_violation_upper in summary.csv is the upper bound).")


def _overview(view: dict, experiment: dict) -> None:
    manifest, plan, records = experiment["manifest"], experiment["plan"], experiment["records"]
    code = manifest["code"]
    quality_plan = [e for e in plan if e["kind"] == "quality"]
    st.write(f"Written {manifest['written_at']}. Summaries read from {experiment['source']}.")
    st.subheader("Runs")
    st.dataframe(run_counts(plan, records), hide_index=True)
    st.write(f"Workload seeds: {sorted({e['workload_seed'] for e in quality_plan})}. "
             f"Random-valid policy seeds: "
             f"{sorted({e['policy_seed'] for e in quality_plan if e['policy_seed'] is not None})}. "
             f"Policies: {', '.join(dict.fromkeys(label(e['policy']) for e in quality_plan))}.")
    st.subheader("Scenarios")
    st.dataframe(pd.DataFrame(view["settings"].values()), hide_index=True)
    st.subheader("Code and host")
    current = code_version()["source_hash"]
    st.write(f"Commit {code['commit']}{' with uncommitted changes' if code['dirty'] else ''}, "
             f"source hash {code['source_hash'][:12]}.")
    if current != code["source_hash"]:
        st.warning("The simulator or benchmark source has changed since these results were "
                   "produced.")
    other_code = sum(r.get("code", code)["source_hash"] != code["source_hash"] for r in records)
    if other_code:
        st.warning(f"{other_code} records were produced by a different source version.")
    st.dataframe(pd.DataFrame([json.loads(h) for h in view["hosts"]]), hide_index=True)
    st.write(f"Workers: {manifest['workers']}. Timeout per run: {manifest['timeout_seconds']} s.")
    st.subheader("Downloads")
    for name in ("summary", "paired", "timing"):
        table = experiment[name]
        if not table.empty:
            st.download_button(f"{name}.csv", table.to_csv(index=False), f"{name}.csv", "text/csv",
                               key=f"download-{name}")


def _cluster(view: dict) -> None:
    _metric_figures(view, "servers", [
        ("can_fit_per_job", "Feasibility checks per job", "can_fit calls per job", 1),
        ("controller_ns_per_job", "Controller time per job (instrumented)",
         "Window + choose + place time (µs per job)", 1e-3),
        ("wait_p95", "p95 waiting time", "Per-run p95 wait (ticks)", 1),
        ("wait_p99", "p99 waiting time", "Per-run p99 wait (ticks)", 1),
        ("sla_violation_rate", "SLA violation rate", "Jobs violating the SLA (%)", 100),
    ])
    st.caption("Controller time comes from the instrumented quality runs and includes the "
               "profiling overhead; uninstrumented measurements are on the Timing tab.")


def _load(view: dict) -> None:
    _metric_figures(view, "cpu_load", [
        ("wait_p95", "p95 waiting time", "Per-run p95 wait (ticks)", 1),
        ("wait_p99", "p99 waiting time", "Per-run p99 wait (ticks)", 1),
        ("wait_mean", "Mean waiting time", "Per-run mean wait (ticks)", 1),
        ("sla_violation_rate", "SLA violation rate", "Jobs violating the SLA (%)", 100),
        ("queue_mean", "Mean queue length", "Queued jobs (mean over the arrival horizon)", 1),
    ])
    ids = sweep(view["settings"], "cpu_load")
    if ids:
        st.subheader("Expected load, realised load and utilisation (medians over seeds)")
        st.caption("Expected load is the scenario target. Realised load is the CPU demand of "
                   "the generated jobs over capacity and horizon, the same for every policy. "
                   "Utilisation is the CPU actually reserved during the arrival horizon.")
        summary = view["summary"]
        rows = summary[summary["scenario"].isin(ids) & summary["policy"].isin(view["policies"])
                       & summary["metric"].isin(["realised_cpu_load", "cpu_utilisation"])]
        table = rows.pivot_table(index=["scenario", "policy"], columns="metric",
                                 values="median").reset_index()
        table.insert(1, "expected_cpu_load",
                     table["scenario"].map(lambda s: view["settings"][s]["cpu_load"]))
        st.dataframe(table.sort_values(["expected_cpu_load", "policy"]), hide_index=True)


def _burst(view: dict) -> None:
    _metric_figures(view, "burst_multiplier", [
        ("sla_violation_rate", "SLA violation rate", "Jobs violating the SLA (%)", 100),
        ("wait_p95", "p95 waiting time", "Per-run p95 wait (ticks)", 1),
        ("wait_p99", "p99 waiting time", "Per-run p99 wait (ticks)", 1),
        ("can_fit_per_job", "Feasibility checks per job", "can_fit calls per job", 1),
        ("burst_max_recovery_ticks", "Longest burst recovery",
         "Longest recovered cycle (ticks)", 1),
        ("burst_unrecovered_cycles", "Unrecovered burst cycles", "Cycles per run", 1),
    ])
    st.caption("A cycle has recovered once the queue returns to its pre-burst length. The "
               "longest recovery covers recovered cycles only, so read it together with the "
               "unrecovered count. The reference scenario has no bursts and no recovery values.")


def _window(view: dict) -> None:
    _metric_figures(view, "candidate_limit", [
        ("wait_p95", "p95 waiting time", "Per-run p95 wait (ticks)", 1),
        ("wait_p99", "p99 waiting time", "Per-run p99 wait (ticks)", 1),
        ("sla_violation_rate", "SLA violation rate", "Jobs violating the SLA (%)", 100),
        ("can_fit_per_job", "Feasibility checks per job", "can_fit calls per job", 1),
        ("controller_ns_per_job", "Controller time per job (instrumented)",
         "Window + choose + place time (µs per job)", 1e-3),
    ])
    st.caption("fcfs-strict only ever looks at the head of the queue, so K does not affect it.")


def _fairness(view: dict) -> None:
    ids = list(view["settings"])
    default = ids.index("load-0.95") if "load-0.95" in ids else 0
    scenario = st.selectbox("Scenario", ids, index=default, key="fairness-scenario")
    stat = st.radio("Per-run statistic", ["p95", "mean", "max"], horizontal=True,
                    key="fairness-stat")
    rows = fairness_rows(view["records"], scenario, stat, view["policies"])
    if rows.empty:
        st.info("No successful quality runs for this scenario.")
        return
    st.caption(f"Jobs are grouped by CPU demand as recorded by the benchmark. {IQR_NOTE}")
    name = f"{view['name']}_{scenario}_class_{stat}_wait"
    _show(fairness_figure(rows, f"{stat} waiting time by job size ({scenario})",
                          f"Per-run {stat} wait (ticks)"), rows, name, view["format"])

    st.subheader(f"Difference from {BASELINE}")
    st.caption(f"Policy minus {BASELINE} on the same workload seed, then median and Q1–Q3 "
               "over seeds. Negative means shorter waits than FCFS-backfill for that class.")
    paired = fairness_paired_rows(view["records"], scenario, stat, view["policies"])
    st.dataframe(paired, hide_index=True)

    st.subheader(f"Long waits (≥ {LONG_WAIT} ticks)")
    summary = view["summary"]
    for metric, title, y_title, scale in (
        ("long_wait_fraction", f"Jobs waiting at least {LONG_WAIT} ticks", "Jobs (%)", 100),
        ("long_wait_unstarted", "Long-waiting jobs never started", "Jobs per run", 1),
    ):
        rows = summary[(summary["scenario"] == scenario) & (summary["metric"] == metric)
                       & summary["policy"].isin(view["policies"])]
        _show(policy_figure(rows, f"{title} ({scenario})", y_title, scale), rows,
              f"{view['name']}_{scenario}_{metric}", view["format"])


def _paired(view: dict, paired: pd.DataFrame) -> None:
    if paired.empty:
        st.info(f"No paired results: the experiment has no {BASELINE} runs to compare with.")
        return
    present = set(paired["scenario"])
    scenario = st.selectbox("Scenario", [s for s in view["settings"] if s in present],
                            key="paired-scenario")
    st.caption(f"Each value is policy minus {BASELINE} on the same workload seed. All four "
               "metrics are better when lower, so a negative difference favours the policy "
               f"and a positive one favours {BASELINE}. Points are medians over seeds; bars "
               "span Q1–Q3 of the differences (not a confidence interval).")
    columns = st.columns(2)
    titles = {"wait_p95": ("p95 wait", "ticks", 1), "wait_p99": ("p99 wait", "ticks", 1),
              "sla_violation_rate": ("SLA violation rate", "percentage points", 100),
              "queue_mean": ("Mean queue length", "jobs", 1)}
    for i, metric in enumerate(PAIRED_METRICS):
        rows = paired[(paired["scenario"] == scenario) & (paired["metric"] == metric)
                      & paired["policy"].isin(view["policies"])]
        title, unit, scale = titles[metric]
        with columns[i % 2]:
            _show(policy_figure(rows, f"{title}: policy − {BASELINE}",
                                f"Difference ({unit}; < 0 favours the policy)", scale, True),
                  rows, f"{view['name']}_{scenario}_paired_{metric}", view["format"])


def _timing(view: dict) -> None:
    records = view["timed_records"]
    if not any(r["kind"] == "timing" for r in records):
        st.info("This experiment has no uninstrumented timing repeats. Its only timing data are "
                "the instrumented quality runs on the other tabs.")
        return
    st.caption("Timing repeats run the simulation without operation counting, in separate "
               "processes, after all quality runs. The instrumented time is the quality run of "
               "the same workload and includes the profiling overhead. Times depend on the "
               "host and on anything else it was running.")
    table = view["timing"]
    table = table[table["policy"].isin(view["policies"])]
    if not table["schedules_identical"].all():
        st.error("Some timing repeats produced a different schedule from their quality run.")
    st.dataframe(table, hide_index=True)
    _show(timing_figure(records, view["policies"]), table, f"{view['name']}_timing",
          view["format"])


def show() -> None:
    st.title("Scalability experiments")
    experiments = discover_experiments(RESULTS)
    if not experiments:
        st.info(f"No results under {RESULTS}. Run an experiment first, for example "
                "`python -m evaluation.benchmark run experiments/scalability_pilot.json`.")
        return
    with st.sidebar:
        path = st.selectbox("Experiment", experiments, format_func=lambda p: p.name)
    experiment = _cached_experiment(str(path), _stamp(path))
    records, plan = experiment["records"], experiment["plan"]
    settings = scenarios(plan)
    hosts = list(dict.fromkeys(k for k in map(host_key, records) if k is not None))
    planned_policies = list(dict.fromkeys(e["policy"] for e in plan))
    with st.sidebar:
        policies = st.multiselect("Policies", planned_policies, default=planned_policies,
                                  format_func=label)
        image_format = st.radio("Figure download format", ["svg", "png"], horizontal=True,
                                help="Used by the camera button above each figure.")
        timed_records, timed_summary, timing = records, experiment["summary"], experiment["timing"]
        if len(hosts) > 1:
            host = st.selectbox("Host for timing", hosts,
                                format_func=lambda h: f"{json.loads(h)['processor']}, "
                                                      f"{json.loads(h)['platform']}")
            timed_records = [r for r in records if host_key(r) == host]
            timed_summary = pd.DataFrame(summary_rows(plan, timed_records))
            timing = pd.DataFrame(timing_rows(timed_records))
            st.caption("Records come from several hosts. Times are shown for one host at a "
                       "time; operation counts and quality metrics use every record.")

    view = {"name": experiment["manifest"]["experiment"], "settings": settings,
            "records": records, "summary": experiment["summary"], "policies": policies,
            "timed_records": timed_records, "timed_summary": timed_summary, "timing": timing,
            "hosts": hosts or [json.dumps(experiment["manifest"]["host"], sort_keys=True)], "format": image_format}
    st.write(f"**{view['name']}**: {len(settings)} scenarios, "
             f"{len({e['workload_seed'] for e in plan if e['kind'] == 'quality'})} workload "
             f"seeds, {len(plan)} planned runs, {len(records)} records.")
    if not policies:
        st.warning("Select at least one policy.")
        return
    if not any(r["kind"] == "quality" and r["status"] == "ok" for r in records):
        st.warning("No quality run of this experiment has finished successfully yet.")
        _overview(view, experiment)
        return

    tabs = st.tabs(["Overview", "Cluster size", "Offered load", "Burst intensity",
                    "Candidate window", "Job-size fairness", f"Paired vs {BASELINE}", "Timing"])
    with tabs[0]:
        _overview(view, experiment)
    with tabs[1]:
        _cluster(view)
    with tabs[2]:
        _load(view)
    with tabs[3]:
        _burst(view)
    with tabs[4]:
        _window(view)
    with tabs[5]:
        _fairness(view)
    with tabs[6]:
        _paired(view, experiment["paired"])
    with tabs[7]:
        _timing(view)
