"""RL training view of the dashboard.

Trains the tabular Q-learning agent of agents/q_learning.py in a background
thread, so training carries on through reruns of the page and does not
depend on the browser tab. The dashboard server runs one training at a time.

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

from agents import q_learning as ql
from dashboard_benchmarks import COLOURS
from evaluation.host import code_version

RESULTS = Path(__file__).parent / "results" / "rl_training"
AGENT = "q-learning"


def new_run(config: dict, out: Path) -> dict:
    """Shared state of one training run; the training thread writes it, the page reads it."""
    return {
        "agent": AGENT, "code": code_version(), "config": config, "out": out,
        "status": "running", "stop": threading.Event(), "started": time.monotonic(),
        "elapsed": None, "episode": 0, "returns": [], "validation": [], "best_episode": None,
        "best_score": None, "best_q": None, "validation_baselines": {}, "test": {},
        "error": None,
    }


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
        run["status"] = "stopped" if run["stop"].is_set() else "finished"
    except Exception:
        run["status"], run["error"] = "failed", traceback.format_exc()
    run["elapsed"] = time.monotonic() - run["started"]
    save_results(run)


def save_results(run: dict) -> None:
    data = {key: run[key] for key in ("agent", "code", "config", "status")}
    data["agent_seed"] = run["config"]["seed"]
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
    """Holds the latest run, for every rerun and browser tab of this dashboard server."""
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


def _progress(run: dict, live: bool) -> None:
    if live and run["status"] != "running":
        st.rerun()      # finished or stopped: redraw the whole page once, then stop polling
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
               f"score; the test table below does not. Results are saved in `{run['out']}`.")


def show() -> None:
    st.title("RL training")
    current = _current()
    run = current.get("run")
    running = run is not None and run["status"] == "running"
    with st.sidebar:
        st.header("Tabular Q-learning")
        episodes = st.number_input("Episodes", min_value=1, max_value=ql.MAX_EPISODES,
                                   value=ql.EPISODES, step=1000)
        alpha = st.number_input("Learning rate (alpha)", min_value=0.0001, max_value=1.0,
                                value=ql.ALPHA, format="%.4f")
        gamma = st.number_input("Discount per tick (gamma)", min_value=0.0, max_value=1.0,
                                value=ql.GAMMA, format="%.4f")
        epsilon_start = st.slider("Epsilon at the first episode", 0.0, 1.0, ql.EPSILON_START)
        epsilon_end = st.slider("Epsilon at the last episode", 0.0, 1.0, ql.EPSILON_END)
        seed = st.number_input("Agent seed", min_value=0, value=0)
        eval_every = st.number_input("Validate every (episodes)", min_value=1, value=50)
        start = st.button("Start training", disabled=running)
        stop = st.button("Stop training", disabled=not running)

    if start and not running:
        config = {"episodes": int(episodes), "alpha": alpha, "gamma": gamma,
                  "epsilon_start": epsilon_start, "epsilon_end": epsilon_end,
                  "seed": int(seed), "eval_every": int(eval_every)}
        out = RESULTS / f"{AGENT}_{datetime.now():%Y%m%d-%H%M%S}_seed{int(seed)}"
        current["run"] = new_run(config, out)
        threading.Thread(target=_run_in_background, args=(current["run"],), daemon=True).start()
        st.rerun()
    if stop and running:
        run["stop"].set()
        st.rerun()

    st.caption("Simplified problem of agents/q_learning.py: 2 servers of 2 CPU / 2 RAM units, "
               "8 jobs per episode of four types (1 or 2 units, 1 or 3 ticks), candidate "
               "window of 2. Training episode i uses workload seed i; epsilon decays linearly.")
    if run is None:
        st.info("Choose the settings in the sidebar and press Start training. Training "
                "continues in the background while you use other views.")
        return
    if run["config"]["eval_every"] > run["config"]["episodes"]:
        st.warning("Validation runs every eval_every episodes, so this run is never "
                    "validated and saves no Q-table.")
    st.fragment(run_every=1.0 if running else None)(_progress)(run, running)

    st.subheader("Test workloads")
    evaluate = st.button("Evaluate best checkpoint on test workloads",
                         disabled=running or run["best_q"] is None or bool(run["test"]),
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
