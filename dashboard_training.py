"""RL training view of the dashboard.

Trains the tabular Q-learning agent of agents/q_learning.py in a background
thread, so training carries on through reruns of the page and does not
depend on the browser tab. The dashboard server runs one training at a time:
a single run, or a batch that trains one agent per seed in turn, each with
its own Q-table and random generator and the same settings.

Every `eval_every` episodes the greedy policy is evaluated on the fixed
validation workloads (VALIDATION_SEEDS). Whenever it is the best so far, its
Q-table is saved. Only the "Evaluate best checkpoint on test workloads"
button compares the best validated Q-table and the heuristics on the test
workloads (TEST_SEEDS), which play no part in training or choosing it. Each
run writes to results/rl_training/<agent>_<start time>_seed<seed>/:

- q_table_best.json: the best validated Q-table (agents.q_learning.load_q_table);
- training.json: Git commit, settings, agent seed, workload seed conventions,
  status, training time, training returns, validation curve, best checkpoint
  episode, validation baselines and, once evaluated, the test results.

The "Evaluate saved checkpoints" tab evaluates checkpoints chosen from
results/rl_training/, from this or earlier sessions, with
agents/batch_evaluation.py.

A DQN or PPO agent would add its own training function with the same shape
as train_q_learning: it fills the same fields of `run` and saves its own best
model next to training.json.
"""

import json
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import batch_evaluation as be
from agents import q_learning as ql
from dashboard_benchmarks import COLOURS
from evaluation.host import code_version

RESULTS = be.RESULTS
AGENT = "q-learning"


def new_run(config: dict, out: Path, stop: threading.Event | None = None,
            batch: dict | None = None) -> dict:
    """Shared state of one training run; the training thread writes it, the page reads it."""
    return {
        "agent": AGENT, "code": code_version(), "config": config, "out": out,
        "status": "running", "stop": stop or threading.Event(), "started": time.monotonic(),
        "elapsed": None, "episode": 0, "returns": [], "validation": [], "best_episode": None,
        "best_score": None, "best_q": None, "validation_baselines": {}, "test": {},
        "error": None, "batch": batch,
    }


def parse_seeds(text: str) -> list[int]:
    """'0,1,2' -> [0, 1, 2]; rejects empty, negative and repeated seeds."""
    try:
        seeds = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"agent seeds must be whole numbers separated by commas, got {text!r}")
    if not seeds or min(seeds) < 0 or len(set(seeds)) < len(seeds):
        raise ValueError(f"give one or more different, non-negative agent seeds, got {text!r}")
    return seeds


def new_batch(config: dict, seeds: list[int]) -> dict:
    """A batch trains one run per seed in turn; one stop event stops the batch."""
    return {"id": f"{datetime.now():%Y%m%d-%H%M%S}", "config": config, "seeds": seeds,
            "runs": [], "stop": threading.Event(), "status": "running"}


def run_batch(batch: dict) -> None:
    """Train the seeds of `batch` one after another; stopping keeps every saved run."""
    info = {"id": batch["id"], "seeds": batch["seeds"]} if len(batch["seeds"]) > 1 else None
    for seed in batch["seeds"]:
        if batch["stop"].is_set():
            break
        out = be.new_directory(RESULTS / f"{AGENT}_{datetime.now():%Y%m%d-%H%M%S}_seed{seed}")
        run = new_run({**batch["config"], "seed": seed}, out, batch["stop"], info)
        batch["runs"].append(run)
        _run_in_background(run)
        if run["status"] == "failed":
            break
    statuses = {run["status"] for run in batch["runs"]}
    batch["status"] = ("failed" if "failed" in statuses else
                       "stopped" if batch["stop"].is_set() else "finished")


def train_q_learning(run: dict) -> None:
    """Train, saving the best validated Q-table and the results as they improve."""
    config, out = run["config"], run["out"]
    out.mkdir(parents=True, exist_ok=True)
    validation = [ql.generate_workload(s) for s in ql.VALIDATION_SEEDS]
    run["validation_baselines"] = {name: -float(np.mean(v))
                                   for name, v in ql.baseline_returns(ql.VALIDATION_SEEDS).items()}

    def checkpoint(episode, q, returns, curve):
        run["episode"], run["returns"], run["validation"] = episode, returns, curve
        if curve and curve[-1][0] == episode and (
                run["best_score"] is None or curve[-1][1] > run["best_score"]):
            run["best_episode"], run["best_score"] = curve[-1]
            run["best_q"] = {state: values.copy() for state, values in q.items()}
            ql.save_q_table(run["best_q"], out / "q_table_best.json")
            save_results(run)
        return run["stop"].is_set()

    ql.train(config["episodes"], config["alpha"], config["gamma"], config["epsilon_start"],
             config["epsilon_end"], config["seed"], config["eval_every"], validation,
             callback=checkpoint)


def evaluate_on_test(run: dict) -> None:
    """Compare the best validated Q-table and the heuristics on the test workloads."""
    test = [ql.generate_workload(s) for s in ql.TEST_SEEDS]
    results = {f"{AGENT} (best validated)": ql.evaluate_greedy(run["best_q"], test),
               **ql.baseline_returns(ql.TEST_SEEDS)}
    run["test"] = {name: -float(np.mean(v)) for name, v in results.items()}
    save_results(run)


def _run_in_background(run: dict) -> None:
    try:
        train_q_learning(run)
        stopped = run["stop"].is_set() and run["episode"] < run["config"]["episodes"]
        run["status"] = "stopped" if stopped else "finished"
    except Exception:
        run["status"], run["error"] = "failed", traceback.format_exc()
    run["elapsed"] = time.monotonic() - run["started"]
    save_results(run)


def save_results(run: dict) -> None:
    data = {key: run[key] for key in ("agent", "code", "config", "status")}
    data["agent_seed"] = run["config"]["seed"]
    data["batch"] = run["batch"]
    data["workload_seeds"] = {
        "training": "episode i (counted from 0) uses workload seed i",
        "validation": [ql.VALIDATION_SEEDS.start, ql.VALIDATION_SEEDS.stop],
        "test": [ql.TEST_SEEDS.start, ql.TEST_SEEDS.stop],
        "note": "ranges are [start, stop); see agents/q_learning.py",
    }
    data["episodes_completed"] = run["episode"]
    data["training_seconds"] = elapsed(run)
    for key in ("best_episode", "best_score", "validation_baselines", "test", "error"):
        data[key] = run[key]
    data["returns"] = list(run["returns"])
    data["validation"] = list(run["validation"])
    run["out"].mkdir(parents=True, exist_ok=True)
    (run["out"] / "training.json").write_text(json.dumps(data, indent=1))


def elapsed(run: dict) -> float:
    return run["elapsed"] if run["elapsed"] is not None else time.monotonic() - run["started"]


@st.cache_resource
def _current() -> dict:
    """Holds the latest training (a batch of one or more runs), for every rerun and browser tab."""
    return {}


def learning_curve(run: dict) -> go.Figure:
    returns = -np.array(run["returns"], dtype=float)
    window = min(100, max(1, len(returns) // 10))
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
    step = max(1, len(smooth) // 1000)   # at most about 1000 points, however long the run
    fig = go.Figure()
    fig.add_scatter(x=np.arange(window, len(returns) + 1)[::step], y=smooth[::step],
                    name=f"training (epsilon-greedy, {window}-episode mean)",
                    line=dict(width=1, color="#9ab8d8"), opacity=0.6)
    if run["validation"]:
        episodes, scores = zip(*run["validation"])
        fig.add_scatter(x=episodes, y=[-s for s in scores], mode="lines+markers",
                        name="greedy policy, validation", line=dict(color="#7b3fe4", width=2))
    for name, value in run["validation_baselines"].items():
        fig.add_scatter(x=[0, len(returns)], y=[value, value], mode="lines", name=name,
                        line=dict(dash="dash", width=1, color=COLOURS.get(name)))
    fig.update_layout(xaxis_title="training episode", yaxis_title="mean total waiting time (ticks)",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=30), height=450)
    return fig


def summary_table(runs: list[dict]) -> pd.DataFrame:
    """One row per agent, then the mean and sample standard deviation over finished agents."""
    numeric = ["best validation waiting time", "best episode", "training time (s)"]
    table = pd.DataFrame({
        "agent seed": [str(run["config"]["seed"]) for run in runs],
        "status": [run["status"] for run in runs],
        numeric[0]: [None if run["best_score"] is None else -run["best_score"] for run in runs],
        numeric[1]: [run["best_episode"] for run in runs],
        numeric[2]: [elapsed(run) for run in runs],
    })
    finished = table[table["status"] == "finished"]
    if finished.empty:
        return table
    stats = pd.DataFrame([{"agent seed": "mean", "status": "",
                           **finished[numeric].astype(float).mean()},
                          {"agent seed": "sample std", "status": "",
                           **finished[numeric].astype(float).std(ddof=1)}])
    return pd.concat([table, stats], ignore_index=True)


def validation_curves(runs: list[dict]):
    """(episodes, mean, sample std, count) of the validation waiting time of finished runs."""
    curves = [run["validation"] for run in runs
              if run["status"] == "finished" and run["validation"]]
    if not curves:
        return None
    length = min(len(curve) for curve in curves)
    episodes = [episode for episode, _ in curves[0][:length]]
    waiting = -np.array([[score for _, score in curve[:length]] for curve in curves])
    std = waiting.std(axis=0, ddof=1) if len(curves) > 1 else np.full(length, np.nan)
    return episodes, waiting.mean(axis=0), std, len(curves)


def aggregate_curve(runs: list[dict]) -> go.Figure:
    episodes, mean, std, count = validation_curves(runs)
    fig = go.Figure()
    if count > 1:
        fig.add_scatter(x=episodes, y=mean + std, mode="lines", line=dict(width=0),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=episodes, y=mean - std, mode="lines", line=dict(width=0),
                        fill="tonexty", fillcolor="rgba(123, 63, 228, 0.2)",
                        name="± 1 sample std")
    fig.add_scatter(x=episodes, y=mean, mode="lines+markers",
                    name=f"greedy policy, validation (mean of {count} agents)",
                    line=dict(color="#7b3fe4", width=2))
    for name, value in runs[0]["validation_baselines"].items():
        fig.add_scatter(x=[0, episodes[-1]], y=[value, value], mode="lines", name=name,
                        line=dict(dash="dash", width=1, color=COLOURS.get(name)))
    fig.update_layout(xaxis_title="training episode", yaxis_title="mean total waiting time (ticks)",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=30), height=450)
    return fig


def _run_progress(run: dict) -> None:
    total = run["config"]["episodes"]
    st.progress(run["episode"] / total,
                text=f"{run['status']}: episode {run['episode']:,} of {total:,}, "
                     f"{elapsed(run):.1f} s elapsed")
    if run["error"]:
        st.error(f"Training failed:\n\n```\n{run['error']}\n```")
    columns = st.columns(3)
    columns[0].metric("Best validation waiting time",
                      "–" if run["best_score"] is None else f"{-run['best_score']:.2f}")
    columns[1].metric("Best at episode", "–" if run["best_episode"] is None
                      else f"{run['best_episode']:,}")
    baselines = run["validation_baselines"]
    best = min(baselines, key=baselines.get) if baselines else None
    columns[2].metric("Best heuristic on validation",
                      "–" if best is None else f"{baselines[best]:.2f} ({best})")
    if run["returns"]:
        st.plotly_chart(learning_curve(run), key="learning-curve")
    st.caption(f"Validation: mean total waiting time over {len(ql.VALIDATION_SEEDS)} fixed "
               "workloads, lower is better. Dashed lines are the heuristics on the same "
               f"workloads. Choosing the best of many checkpoints flatters its validation "
               f"score; the test workloads do not. Results are saved in `{run['out']}`.")


def _progress(batch: dict, live: bool) -> None:
    if live and batch["status"] != "running":
        st.rerun()      # finished or stopped: redraw the whole page once, then stop polling
    runs, seeds = batch["runs"], batch["seeds"]
    if len(seeds) > 1:
        done = sum(run["episode"] for run in runs)
        st.progress(done / (len(seeds) * batch["config"]["episodes"]),
                    text=f"batch {batch['status']}: agent {len(runs)} of {len(seeds)}, "
                         f"{sum(elapsed(run) for run in runs):.1f} s elapsed")
    if not runs:
        return
    if len(seeds) > 1:
        st.markdown(f"**Current agent: seed {runs[-1]['config']['seed']}**")
    _run_progress(runs[-1])
    if len(seeds) > 1:
        st.subheader("Agents in this batch")
        st.dataframe(summary_table(runs), hide_index=True)
        st.caption("Mean and sample standard deviation over the finished agents.")
        if validation_curves(runs):
            st.plotly_chart(aggregate_curve(runs), key="aggregate-curve")
            st.caption("Validation waiting time of the greedy policy, mean over the finished "
                       "agents, with a band of one sample standard deviation.")


def _training() -> None:
    current = _current()
    batch = current.get("batch")
    running = batch is not None and batch["status"] == "running"
    with st.sidebar:
        st.header("Tabular Q-learning")
        episodes = st.number_input("Episodes", min_value=1, max_value=ql.MAX_EPISODES,
                                   value=ql.EPISODES, step=1000, key="episodes")
        alpha = st.number_input("Learning rate (alpha)", min_value=0.0001, max_value=1.0,
                                value=ql.ALPHA, format="%.4f", key="alpha")
        gamma = st.number_input("Discount per tick (gamma)", min_value=0.0, max_value=1.0,
                                value=ql.GAMMA, format="%.4f", key="gamma")
        epsilon_start = st.slider("Epsilon at the first episode", 0.0, 1.0, ql.EPSILON_START)
        epsilon_end = st.slider("Epsilon at the last episode", 0.0, 1.0, ql.EPSILON_END)
        eval_every = st.number_input("Validate every (episodes)", min_value=1, value=50,
                                     key="eval_every")
        mode = st.radio("Agents", ["Single run", "Batch"], horizontal=True, key="mode")
        if mode == "Single run":
            seeds = str(st.number_input("Agent seed", min_value=0, value=0, key="seed"))
        else:
            seeds = st.text_input("Agent seeds, comma-separated", "0,1,2,3,4,5", key="seeds")
        start = st.button("Start training", disabled=running)
        stop = st.button("Stop training", disabled=not running,
                         help="Stops after the current episode. Finished agents and saved "
                              "checkpoints are kept; later seeds of a batch are not started.")

    if start and not running:
        try:
            seed_list = parse_seeds(seeds)
        except ValueError as error:
            st.error(str(error))
        else:
            config = {"episodes": int(episodes), "alpha": alpha, "gamma": gamma,
                      "epsilon_start": epsilon_start, "epsilon_end": epsilon_end,
                      "eval_every": int(eval_every)}
            current["batch"] = new_batch(config, seed_list)
            threading.Thread(target=run_batch, args=(current["batch"],), daemon=True).start()
            st.rerun()
    if stop and running:
        batch["stop"].set()
        st.rerun()

    st.caption("Simplified problem of agents/q_learning.py: 2 servers of 2 CPU / 2 RAM units, "
               "8 jobs per episode of four types (1 or 2 units, 1 or 3 ticks), candidate "
               "window of 2. Training episode i uses workload seed i; epsilon decays linearly.")
    if batch is None:
        st.info("Choose the settings in the sidebar and press Start training. Training "
                "continues in the background while you use other views.")
        return
    if batch["config"]["eval_every"] > batch["config"]["episodes"]:
        st.warning("Validation runs every eval_every episodes, so this run is never "
                    "validated and saves no Q-table.")
    st.fragment(run_every=1.0 if running else None)(_progress)(batch, running)

    if len(batch["seeds"]) > 1 or not batch["runs"]:
        st.info("Evaluate the saved checkpoints on the test workloads in the "
                "Evaluate saved checkpoints tab.")
        return
    run = batch["runs"][0]
    st.subheader("Test workloads")
    tested = bool(run["test"]) or run["out"].name in be.batch_evaluations(RESULTS)
    evaluate = st.button("Evaluate best checkpoint on test workloads",
                         disabled=running or run["best_q"] is None or tested,
                         help="Use once, for the final comparison. Test workloads play no "
                              "part in training or in choosing the checkpoint.")
    if evaluate:
        evaluate_on_test(run)
        st.rerun()
    if run["test"]:
        table = pd.DataFrame({"policy": list(run["test"]),
                              "mean total waiting time": list(run["test"].values())})
        st.dataframe(table.sort_values("mean total waiting time"), hide_index=True)
        st.caption(f"{len(ql.TEST_SEEDS)} test workloads, not used in training or to choose "
                   "the Q-table. Random-valid is seeded per workload.")
    elif tested:
        st.caption("This checkpoint was evaluated in the Evaluate saved checkpoints tab.")


def runs_table(runs: list[dict], earlier: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "run": [run["name"] for run in runs],
        "agent seed": [run["agent_seed"] for run in runs],
        "status": [run["status"] for run in runs],
        "episodes": [run["episodes_completed"] for run in runs],
        "alpha": [run["config"].get("alpha") for run in runs],
        "gamma": [run["config"].get("gamma") for run in runs],
        "epsilon": [f"{run['config'].get('epsilon_start')} → {run['config'].get('epsilon_end')}"
                    for run in runs],
        "validate every": [run["config"].get("eval_every") for run in runs],
        "best episode": [run["best_episode"] for run in runs],
        "best validation waiting time": [run["best_validation"] for run in runs],
        "commit": [(run["commit"] or "")[:8] for run in runs],
        "tested before": [", ".join(earlier.get(run["name"], [])) for run in runs],
        "cannot evaluate": [run["problem"] or "" for run in runs],
    })


def _show_evaluation(result: dict, out: Path) -> None:
    aggregate = result["aggregate"]
    sd = aggregate["sample_sd"]
    st.metric(f"Q-learning on the test workloads, {aggregate['agents']} agents",
              f"{aggregate['mean_test_waiting']:.3f}"
              + ("" if sd is None else f" ± {sd:.3f}"))
    st.dataframe(pd.DataFrame(result["per_agent"]), hide_index=True)
    st.dataframe(pd.DataFrame(result["comparison"]), hide_index=True)
    st.caption(f"Mean total waiting time over {result['test_seeds'][1] - result['test_seeds'][0]} "
               "test workloads, lower is better; ± is the sample standard deviation over "
               "agents. Differences are Q-learning minus the heuristic, and percentages are "
               "relative to the heuristic, so negative means Q-learning waits less. "
               f"Per-workload results for paired comparisons are in `{out}`.")


def _evaluation() -> None:
    runs = be.discover_runs(RESULTS)
    if not runs:
        st.info(f"No saved runs in `{RESULTS}` yet.")
        return
    earlier = be.earlier_test_evaluations(runs, RESULTS)
    st.subheader("Saved runs")
    st.dataframe(runs_table(runs, earlier), hide_index=True)
    usable = [run for run in runs if run["problem"] is None]
    selected_names = st.multiselect(
        "Checkpoints to evaluate", [run["name"] for run in usable],
        default=[run["name"] for run in be.latest_per_seed(usable)], key="checkpoints",
        help="Preselected: the latest finished run of each agent seed.")
    selected = [run for run in usable if run["name"] in selected_names]
    if selected:
        for warning in be.selection_warnings(selected):
            st.warning(warning)
        repeated = {name: where for name, where in earlier.items() if name in selected_names}
        allow = False
        if repeated:
            st.warning("Already evaluated on the test workloads: "
                       + "; ".join(f"{name} ({', '.join(where)})"
                                   for name, where in repeated.items()))
            allow = st.checkbox("Evaluate them again (saved as a separate evaluation)",
                                key="allow-repeat")
        st.code(be.command(selected) + (" --allow-repeat" if repeated else ""), language="bash")
        if st.button("Evaluate selected checkpoints on test workloads",
                     disabled=bool(repeated) and not allow):
            with st.spinner("Evaluating on the test workloads"):
                st.session_state["batch-evaluation"] = be.run_evaluation(
                    selected, RESULTS, allow_repeat=allow)
            st.rerun()
    if "batch-evaluation" in st.session_state:
        st.subheader("Test results")
        _show_evaluation(*st.session_state["batch-evaluation"])


def show() -> None:
    st.title("RL training")
    train, evaluate = st.tabs(["Train", "Evaluate saved checkpoints"])
    with train:
        _training()
    with evaluate:
        _evaluation()
