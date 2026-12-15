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
  therefore returns minus (total waiting time + total SLA lateness).
  Replaying each heuristic through
  it reproduces the simulator's results exactly.
- **Autoscaling and energy.** Server slots with stable ids move between
  inactive, starting and active states (`env/capacity.py`); the simulator
  validates every scaling request against the 5–10 server limits, decision
  interval, cooldown and pending activations, and stops only idle servers.
  Fixed-capacity and threshold controllers are in `env/autoscaler.py`, and
  a normalised power model P(u) = 0.6 + 0.4 × u is charged once per tick
  (`env/energy.py`). `evaluation/autoscaling.py` compares the two
  controllers under FCFS-backfill on identical workloads. Without
  autoscaling the simulator reproduces its earlier results exactly.
- **Tabular Q-learning prototype.** `agents/q_learning.py` trains a
  dictionary-based Q-table with masked epsilon-greedy exploration on a
  small, simplified scheduling problem built from the existing simulator:
  2 servers of 2 CPU / 2 RAM units, 8 jobs per episode of four types
  (1 or 2 units, 1 or 3 ticks) and a candidate window of 2. Rewards are
  per tick and discounted per elapsed tick, so steps covering zero or
  several ticks are handled exactly. Six agents (seeds 0–5, 100,000
  episodes each) were evaluated once on 200 held-out test workloads: mean
  total waiting time 4.5992 ticks (sample sd 0.0201), 13.79% below
  random-valid, 11.98% below FCFS-backfill and 11.21% below best-fit, and
  comparable to SJF (0.24% lower, not tested statistically). These results
  are for the simplified problem only, not the full-scale comparison.
- **Dashboard.** `dashboard.py` is a Streamlit interface with three views.
  Simulator runs one heuristic on one generated workload, with fixed
  capacity or threshold autoscaling, and shows its outcome, server counts,
  scaling events, energy, per-server allocation and job placements.
  Scalability experiments plots saved benchmark results without re-running
  them. RL training trains the tabular Q-learning agent in the background,
  as a single run or a batch of agent seeds, with live progress and
  learning curves, validates it periodically, and saves the best validated
  Q-table with its settings and Git commit. Saved checkpoints, including
  those of earlier sessions, are evaluated on the final-test workloads only
  on request.

The autoscaling infrastructure was brought forward, ahead of the RL agents,
without changing the research objectives or the planned comparisons.

The Q-learning prototype uses its own workload generator and seed ranges,
separate from the full-scale experiments (`SEED_RANGES` in
`env/workload_generator.py`). Training episode i uses seed i; validation
uses seeds 1,000,000,000–1,000,000,099 and final testing
3,000,000,000–3,000,000,199 (`agents/q_learning.py`), and training is
limited to fewer episodes than the first validation seed, so the three
never overlap. Its training seeds are small integers like the full-scale
training range, but they feed a different generator, so they produce
unrelated workloads.

Not yet implemented: the stress workload profile, DQN and PPO agents for
the full-scale scheduling environment, and the joint scheduling and
autoscaling environment.

## Architecture

```
env/
  job.py                 Job: demands, duration, lifecycle (queued -> running -> completed)
  server.py              Server: capacity, lifecycle state, can_fit / allocate / release, utilisation
  cluster.py             Cluster: server slots, active servers and job states, validates placements
  capacity.py            CapacityManager: server lifecycle, validated scaling requests, scaling log
  autoscaler.py          Autoscaler interface, fixed-capacity and threshold controllers
  energy.py              Normalised power model, price factor, per-tick energy meter
  candidates.py          Shared candidate window: which waiting jobs a scheduler may see
  workload.py            JobSpec, instantiate_jobs, validate_workload, fixed 10-job workload
  workload_generator.py  WorkloadConfig, distributions, burst schedule, profiles, offered load
  simulator.py           Discrete-time loop, Scheduler interface, metrics
  gym_env.py             Gymnasium environment: actions, action mask, observation, reward
schedulers/              fcfs.py, sjf.py, best_fit.py, round_robin.py, random_valid.py
evaluation/runner.py     Runs every policy on identical generated workloads
evaluation/autoscaling.py  Fixed capacity versus threshold autoscaling on identical workloads
evaluation/benchmark.py  Scalability benchmark: isolated, resumable runs with timing and operation counts
evaluation/benchmark_summary.py  Median / IQR summaries, paired differences and timing repeats
experiments/             Benchmark experiment files (pilot, core, extended)
evaluation/run_details.py  Per-job and per-server tables of one run, for the dashboard
dashboard.py             Streamlit dashboard
dashboard_benchmarks.py  Dashboard view of saved scalability results
tests/                   pytest suite
main.py                  Deterministic demo, or a stochastic workload summary
```

At each tick, starting servers whose delay has elapsed become active and
arriving jobs join the queue. With autoscaling, the controller may then
request one server more or fewer. The scheduler is shown the five oldest
waiting jobs that currently fit on some active server and picks one placement
at a time, with the window refreshed after each placement. Metrics and
energy are recorded, and running jobs then advance by one tick. The
simulator rejects any placement outside the window or the active servers,
and any scaling request that breaks the capacity rules, so every policy
works with the same information.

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
prints the mean queue length across the burst cycle.

**Compare fixed capacity with threshold autoscaling.** Both run
FCFS-backfill on the same workloads, with ten server slots, five active at
the start and the same energy model. A fixed ten-server reference
(`fixed-max`) is reported alongside but is not part of the fair comparison:

```bash
python -m evaluation.autoscaling --seeds 0 1 2 3 4 5 6 7 8 9 --timesteps 1000 --drain 500
python -m evaluation.autoscaling --workloads bursty --seeds 0 1 2 --startup-delay 20 --price tou
```

`--help` lists the capacity, timing, threshold and price options.
`--mode` (development, validation or final) restricts seeds to 0–999,
10000–10099 or 20000–20099; final-test seeds run only with `--mode final`. Energy is in normalised units, not kWh.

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

In the sidebar, set the initially active server count and per-server CPU
and RAM capacity (default: 5 servers of 100 CPU / 64 GB), the workload
profile, seed, arrival horizon and drain period, the policy and the
capacity controller, then press Run. With threshold autoscaling, the
minimum and maximum server counts, startup delay and thresholds can be set. Reset
clears the results. The page shows the runner's summary row (waiting time,
turnaround, SLA violations, lateness, unfinished jobs, queue length and
utilisation), queue length and cluster utilisation over time, each server's
allocation at a chosen tick, and every job's server, start and completion
time. It also shows energy and capacity figures, the active and starting
server counts and the energy of every tick, and the scaling event log. The
results come from `evaluation.autoscaling.run_with_capacity` and
`evaluation.runner.summarise`. With fixed capacity the schedule is identical
to `evaluation.runner.run_policy`, so the default configuration matches
`python -m evaluation.runner` for the same seed. Workload profiles are calibrated for the reference cluster;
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

**Tabular Q-learning prototype.** `agents/q_learning.py` trains a tabular
Q-learning agent on a small, simplified problem (2 servers, 8 jobs of four
types, candidate window of 2). The CLI trains once, then compares the
greedy policy with the heuristics on the validation workloads and saves a
learning curve to `results/q_learning/`:

```bash
python -m agents.q_learning --episodes 1000 --alpha 0.1 --gamma 0.99 --seed 0
```

In the dashboard's RL training view, set the episodes, learning rate,
gamma, epsilon schedule, agent seed and validation interval, then press
Start training. Training runs in the background; the best Q-table on the
validation workloads and `training.json` (Git commit, settings, seed
conventions, training time, curves) are saved to
`results/rl_training/<run>/`. Choose Batch and give agent seeds such as
`0,1,2,3,4,5` to train one agent per seed in turn with the same settings;
the batch shows a summary table and the validation curve as mean ± sample
standard deviation over the finished agents. Stopping keeps every saved run.
Training episode i uses workload seed i; validation and test seeds are
fixed, disjoint ranges in `agents/q_learning.py`.

Final-test workloads are used only on request: with "Evaluate best
checkpoint on test workloads" after a single run, or in the "Evaluate saved
checkpoints" tab, which lists the saved runs with their settings and
validation results, preselects the latest finished run of each agent seed
and warns about repeated seeds or differing settings. `agents/batch_evaluation.py`
does the same from the command line:

```bash
python -m agents.batch_evaluation --list
python -m agents.batch_evaluation <run> [<run> ...]
```

Each evaluation runs the greedy policies and the heuristics on the same
test workloads and is saved to a new folder,
`results/rl_training/evaluations/<time>/`: per-agent results, mean and
sample standard deviation over agents, differences from each heuristic
(absolute and as a percentage) and per-workload results for paired
comparisons, as CSV and JSON. Training results are never changed, and a
checkpoint evaluated before is evaluated again only with `--allow-repeat`
(or the matching checkbox).

## Tests

```bash
python -m pytest
```

The suite covers jobs, servers, the cluster, the candidate window, every
scheduling policy, workload generation and validation, the simulator, the
metrics, the comparison runner and the Gymnasium environment.
`tests/test_gym_env.py` also replays every heuristic through the environment
and checks that the results match a direct simulator run exactly.
`tests/test_capacity.py`, `tests/test_energy.py` and
`tests/test_autoscaling.py` cover server lifecycle, scaling rules, energy
accounting, hand-worked lifecycle and energy traces, the threshold
controller and the autoscaling runner, and check that the fixed controller
reproduces the original simulator exactly.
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
- Large-CPU jobs can be starved under heavy load (waits over 500 ticks).
- CPU and RAM demands are sampled independently, and SJF assumes it knows
  each job's exact duration.
- SLA deadlines are a modelling assumption (k = 3) used for evaluation and
  the reward. The equal reward weights are an initial assumption, not yet
  tested by sensitivity analysis. The stress profile is not implemented.
- Energy is a normalised proxy based on reserved CPU, not measured power,
  with provisional idle and starting power. Shutdown is instantaneous and
  free.
- The threshold controller's values are provisional and untuned. With the
  minimum at five servers it can only add capacity to the fixed baseline,
  so it trades energy for shorter waits rather than saving energy.
