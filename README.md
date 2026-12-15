# Reinforcement Learning for Cloud Resource Scheduling and Autoscaling

Final-year BSc Computer Science project (CS3IP), University of Reading.

The project investigates whether reinforcement learning (RL) can learn cloud
job scheduling and autoscaling policies that outperform conventional
heuristics, and under which workload conditions RL gives a real advantage.
It does not assume that RL will outperform the heuristics.

## Current status

Implemented:

- **Simulator.** A discrete-time cluster simulator in plain Python with no RL
  libraries. Jobs arrive, wait in a shared queue, are placed on servers, hold
  CPU and memory for their duration without preemption, complete and release
  their resources.
- **Workload generator.** Seeded, reproducible workloads with Poisson
  arrivals, bounded log-normal CPU and RAM demands and bounded exponential
  durations. Profiles: light, medium, heavy and bursty.
- **Heuristic baselines.** FCFS with backfilling, SJF, Best-Fit, Round-Robin
  and Random-valid, all limited to the same five-job candidate window, plus
  strict FCFS as a reference policy.
- **Comparison runner.** Runs every policy on identical workloads and reports
  waiting time, turnaround, unfinished jobs, SLA violations and lateness
  (deadlines of arrival + 3 × duration, not seen by schedulers), queue length and
  utilisation.
- **Gymnasium environment.** `env/gym_env.py` exposes the simulator as a
  Gymnasium environment with 26 actions (five window slots × five servers,
  plus no-op), an action mask and a 47-value observation. Each simulated
  tick costs alpha × (queued jobs) + beta × (SLA lateness accrued that tick),
  with alpha = beta = 1 by default. An undiscounted complete episode
  therefore returns minus (total waiting time + total SLA lateness). See
  [docs/DESIGN.md](docs/DESIGN.md#reward). Replaying each heuristic through
  it reproduces the simulator's results exactly.
- **Dashboard.** `dashboard.py` is a Streamlit interface with two views.
  Simulator runs one heuristic on one generated workload and shows its
  outcome, per-server allocation and job placements. Scalability
  experiments plots saved benchmark results without re-running them.

Not yet implemented: the stress workload profile, an energy
model (not informative with always-on servers; see the protocol), RL agents
(Q-learning, DQN, PPO) and autoscaling.

## Documentation

| File | Contents |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | Simulation loop, scheduler interface, candidate window, policy definitions, workload generator, Gymnasium environment |
| [docs/MODEL_ASSUMPTIONS.md](docs/MODEL_ASSUMPTIONS.md) | Time model, every parameter labelled SOURCE / DERIVED / ASSUMPTION, expected loads |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | How policies are compared, metric definitions, measurement windows, aggregation over seeds |
| [docs/RESULTS.md](docs/RESULTS.md) | Results obtained so far, with the commands that reproduce them |

## Architecture

```
env/
  job.py                 Job: demands, duration, lifecycle (queued -> running -> completed)
  server.py              Server: capacity, can_fit / allocate / release, utilisation
  cluster.py             Cluster: servers and job states, validates placements
  candidates.py          Shared candidate window: which waiting jobs a scheduler may see
  workload.py            JobSpec, instantiate_jobs, validate_workload, fixed 10-job workload
  workload_generator.py  WorkloadConfig, distributions, burst schedule, profiles, offered load
  simulator.py           Discrete-time loop, Scheduler interface, metrics
  gym_env.py             Gymnasium environment: actions, action mask, observation, reward
schedulers/              fcfs.py, sjf.py, best_fit.py, round_robin.py, random_valid.py
evaluation/runner.py     Runs every policy on identical generated workloads
evaluation/benchmark.py  Scalability benchmark: isolated, resumable runs with timing and operation counts
evaluation/benchmark_summary.py  Median / IQR summaries, paired differences and timing repeats
experiments/             Benchmark experiment files (pilot, core, extended)
evaluation/run_details.py  Per-job and per-server tables of one run, for the dashboard
dashboard.py             Streamlit dashboard
dashboard_benchmarks.py  Dashboard view of saved scalability results
tests/                   pytest suite
docs/                    Design, assumptions, protocol and results
main.py                  Deterministic demo, or a stochastic workload summary
```

At each tick, arriving jobs join the queue. The scheduler is then shown the
five oldest waiting jobs that currently fit on some server and picks one
placement at a time, with the window refreshed after each placement. Running
jobs then advance by one tick. The simulator rejects any choice outside the
window or the cluster, so every policy works with the same information. See
[docs/DESIGN.md](docs/DESIGN.md) for details.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

The commands below assume the virtual environment is active.

**Deterministic demo.** Runs a fixed 10-job workload with `fcfs-backfill` on
three servers and prints every event and a summary:

```bash
python main.py
```

**Inspect a generated workload.** Prints the job count, observed means next
to their expected values, the first 10 arrivals and the offered load. This
only generates the workload; nothing is simulated.

```bash
python main.py --workload medium --seed 42 --timesteps 1000
```

Give two or more seeds to compare them side by side, or use the bursty
profile to see its quiet and burst rates:

```bash
python main.py --workload medium --seed 1 2 --timesteps 200
python main.py --workload bursty --seed 42 --timesteps 500
```

**Compare policies.** Profiles are `light`, `medium`, `heavy` and `bursty`.
`--timesteps` is the arrival horizon and `--drain` the extra time allowed for
queued jobs to finish (default 500):

```bash
python -m evaluation.runner --workload heavy --seeds 0 1 2 3 4 --timesteps 500 --drain 500
python -m evaluation.runner --workload bursty --seeds 0 1 2 3 4 5 6 7 8 9 --timesteps 1000 --drain 500
```

Each column is computed per seed and then averaged over seeds. Queue length
and utilisation cover the arrival horizon only, and unfinished jobs are
reported next to the waiting times. `--sla-slowdown` changes the SLA
deadline factor (default 3). For bursty workloads the runner also
prints the mean queue length across the burst cycle. Column definitions are
in [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

**Scalability benchmark.** Scenarios vary cluster size, mean load, burst
intensity and candidate window at fixed job sizes. Each run is a separate
process with a timeout, and records go to `results/<experiment>/`:

```bash
python -m evaluation.benchmark run experiments/scalability_pilot.json
python -m evaluation.benchmark summarise results/scalability_pilot
```

**Dashboard.** Install the extra dependency once, then launch it from the
repository root:

```bash
pip install -r requirements-dashboard.txt
streamlit run dashboard.py
```

In the sidebar, set the server count and per-server CPU and RAM capacity
(default: 5 servers of 100 CPU / 64 GB), the workload profile, seed,
arrival horizon and drain period, and the policy, then press Run. Reset
clears the results. The page shows the runner's summary row (waiting time,
turnaround, SLA violations, lateness, unfinished jobs, queue length and
utilisation), queue length and cluster utilisation over time, each server's
allocation at a chosen tick, and every job's server, start and completion
time. The results come from `evaluation.runner.run_policy` and `summarise`,
so the default configuration matches `python -m evaluation.runner` for the
same seed. Workload profiles are calibrated for the reference cluster;
other capacities or server counts keep the same jobs, so the effective
load changes. A capacity too small for some generated job is reported as
an error rather than changing the workload.

The Scalability experiments view lists every directory under `results/`
that has a `manifest.json`. It reads `summary.csv`, `paired.csv`,
`timing.csv` and the run records, and if the CSVs are missing or older than
the records it applies the same summary functions to the records. It never
re-runs a simulation. Tabs plot cluster size, offered load, burst intensity
and candidate window, each against the reference scenario only, plus
waiting times by job size, paired differences from FCFS-backfill and timing
repeats. Points are medians over workload seeds, and the bars span Q1 to Q3
over those seeds. Each figure has a CSV download, and its camera button
saves SVG or PNG as chosen in the sidebar.

## Tests

```bash
python -m pytest
```

The suite covers jobs, servers, the cluster, the candidate window, every
scheduling policy, workload generation and validation, the simulator, the
metrics, the comparison runner and the Gymnasium environment.
`tests/test_gym_env.py` also replays every heuristic through the environment
and checks that the results match a direct simulator run exactly.
`tests/test_dashboard.py` checks that the dashboard's summary matches the
runner for every policy; its dashboard tests are skipped if Streamlit is not
installed. `tests/test_dashboard_benchmarks.py` covers the experiments view:
discovery, missing and out-of-date results, sweep selection, medians and
quartiles, policy filtering, job-size statistics and missing timing data. `tests/test_simulator.py` checks the demo workload against a hand-worked
trace of every job's server, start time and completion time.

## Limitations

- All workload parameters are provisional development assumptions. They are
  not calibrated against production traces; calibration, possibly using the
  Alibaba cluster trace, is planned.
- Results are descriptive means over a few seeds. Paired statistical
  comparisons have not been carried out yet.
- Large-CPU jobs can be starved under heavy load (waits over 500 ticks); see
  docs/RESULTS.md.
- CPU and RAM demands are sampled independently, and SJF assumes it knows
  each job's exact duration.
- SLA deadlines are a modelling assumption (k = 3) used for evaluation and
  the reward. The equal reward weights are an initial assumption, not yet
  tested by sensitivity analysis. Energy and the stress profile are not
  implemented.
