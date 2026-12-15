"""Interactive demonstration of the heuristic schedulers.

    streamlit run dashboard.py

The Simulator view generates one workload, runs one policy on it through
evaluation.runner, and shows the outcome, the per-server allocation and every
job's placement. The Scalability experiments view (dashboard_benchmarks.py)
plots benchmark results already saved under results/.
"""

import streamlit as st

import dashboard_benchmarks
from env.workload import validate_workload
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
from evaluation.run_details import job_rows, server_rows, server_summary_rows
from evaluation.runner import PRIMARY_POLICIES, REFERENCE_POLICIES, RunResult, run_policy, summarise

POLICIES = {**PRIMARY_POLICIES, **REFERENCE_POLICIES}

view = st.sidebar.radio("View", ["Simulator", "Scalability experiments"])
if view == "Scalability experiments":
    st.set_page_config(layout="wide")
    dashboard_benchmarks.show()
    st.stop()

st.title("Cloud scheduling simulator")

with st.sidebar:
    st.header("Cluster")
    server_count = st.number_input("Servers", min_value=1, value=REFERENCE_SERVER_COUNT)
    cpu = st.number_input("CPU capacity per server", min_value=1.0, value=REFERENCE_SERVER_CPU)
    memory = st.number_input("RAM capacity per server (GB)", min_value=1.0,
                             value=REFERENCE_SERVER_MEMORY)
    st.caption(f"Workload profiles are calibrated for {REFERENCE_SERVER_COUNT} servers of "
               f"{REFERENCE_SERVER_CPU:g} CPU / {REFERENCE_SERVER_MEMORY:g} GB. Other cluster "
               "settings leave the workload unchanged, so the effective load changes.")
    st.header("Workload")
    profile = st.selectbox("Profile", PROFILES, index=PROFILES.index("medium"))
    seed = st.number_input("Seed", min_value=0, value=0)
    horizon = st.number_input("Arrival horizon (ticks)", min_value=1, value=500)
    drain = st.number_input("Drain period (ticks)", min_value=0, value=DEFAULT_DRAIN)
    st.header("Scheduler")
    policy = st.selectbox("Policy", list(POLICIES))
    run = st.button("Run")
    reset = st.button("Reset")

if reset:
    st.session_state.pop("result", None)
if run:
    st.session_state.pop("result", None)
    specs = generate_workload(profile_config(profile, seed, horizon))
    try:
        validate_workload(specs, reference_servers(server_count, cpu, memory))
    except ValueError as error:
        st.error(f"The cluster cannot run this workload: {error}")
    else:
        metrics = run_policy(specs, POLICIES[policy](seed), horizon, drain, server_count, cpu,
                             memory)
        st.session_state.result = {
            "policy": policy, "profile": profile, "seed": seed, "horizon": horizon,
            "drain": drain, "servers": server_count, "cpu": cpu, "memory": memory,
            "metrics": metrics,
        }

result = st.session_state.get("result")
if result is None:
    st.write("Set the configuration in the sidebar and press Run.")
    st.stop()

metrics = result["metrics"]
horizon = result["horizon"]
st.write(f"{result['policy']} on the {result['profile']} profile, seed {result['seed']}, "
         f"arrival horizon {horizon}, drain {result['drain']}, {result['servers']} servers of "
         f"{result['cpu']:g} CPU / {result['memory']:g} GB. {metrics.total_jobs} jobs, "
         f"run length {metrics.total_duration} ticks.")

st.header("Outcome")
st.dataframe(summarise([RunResult(result["policy"], result["seed"], metrics)], horizon),
             hide_index=True)
st.caption("Computed by evaluation.runner.summarise. 'LB' columns, SLA and lateness are lower "
           "bounds while any job is unfinished. Queue, CPU % and RAM % cover the arrival "
           "horizon only. See docs/EXPERIMENT_PROTOCOL.md.")

st.header("Queue length")
st.line_chart({"queued jobs": metrics.queue_length}, x_label="tick", y_label="jobs")
st.header("Cluster utilisation")
st.line_chart({"CPU %": [100 * u for u in metrics.cluster_cpu_utilisation],
               "RAM %": [100 * u for u in metrics.cluster_memory_utilisation]},
              x_label="tick", y_label="% reserved")

st.header("Servers")
st.dataframe(server_summary_rows(metrics), hide_index=True)
if metrics.total_duration > 0:
    tick = st.number_input("Allocation at tick", min_value=0,
                           max_value=metrics.total_duration - 1, value=0)
    st.dataframe(server_rows(metrics, tick), hide_index=True)

st.header("Job placements")
st.dataframe(job_rows(metrics), hide_index=True)
