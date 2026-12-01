# Design: simulator, schedulers and workload generator

This document describes how the implemented system works. Parameter values
and their justification are in [MODEL_ASSUMPTIONS.md](MODEL_ASSUMPTIONS.md);
how policies are compared is in [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Components

Responsibilities are split so that each part does one thing:

| Component | Decides | Does not |
|---|---|---|
| `Scheduler` | which candidate goes on which server | change any state |
| candidate window (`env/candidates.py`) | which waiting jobs the scheduler sees | choose placements |
| `Cluster` | whether a placement is valid | choose placements |
| `Server` | whether a job fits right now | know about queues or time |
| `Simulator` | the order of events in time | know which scheduling policy runs |

`Server` recomputes its free capacity from its running jobs after every
allocation and release, rather than adding and subtracting each time. This
stops floating-point rounding from building up over thousands of placements
(see [MODEL_ASSUMPTIONS.md](MODEL_ASSUMPTIONS.md#modelling-choices-to-review)).

## Simulation loop

Time moves in whole ticks; the time model is defined in
[MODEL_ASSUMPTIONS.md](MODEL_ASSUMPTIONS.md#time-model). At each tick `t`:

1. Jobs with `arrival_time == t` join the back of the queue.
2. The simulator builds the candidate window from the current queue and free
   capacity. The scheduler picks one `(job, server)` from it, or `None`. A
   valid placement is applied and the window is rebuilt with the new free
   capacity. This repeats until the scheduler returns `None` or no candidate
   fits.
3. Metrics are recorded: queue length and per-server and cluster utilisation.
4. Every running job advances by one tick. Jobs that finish are completed at
   `t + 1` and release their resources, which are free at the start of the
   next tick.

A job with duration `d` that starts at tick `s` completes at exactly `s + d`.
Resources are reserved for the whole duration and jobs are never preempted.

The simulator enforces the scheduler contract. A scheduler may only choose a
job from the window it was shown (checked by identity) and a server that
belongs to the cluster. Anything else, or a placement the cluster rejects for
lack of capacity, is counted as a rejected placement and ends scheduling for
that tick, so a faulty scheduler cannot loop forever. Each successful
placement removes a job from the queue, so the loop runs at most once per
queued job.

`Simulator.run(max_timesteps)` stops when every job has completed or the
limit is reached. Jobs still queued, running or not yet arrived at that
point are recorded in `metrics.unfinished_jobs` rather than dropped.

## Scheduler interface

A scheduler is any object with:

- `name`: a label used in output;
- `candidate_rule`: which candidate window it receives (below);
- `choose(candidates, servers) -> (job, server) | None`.

Choosing one placement at a time, against a window that is refreshed after
every placement, is the same decision loop the Gymnasium environment uses
(below), so heuristics and learned policies face the same choices.

## Candidate window

The shared window follows the project scope (§5.2). The RL agents will
observe a fixed number of waiting jobs, so a heuristic that could inspect the
whole queue would have an unfair information advantage.

- **Size:** five jobs (`CANDIDATE_LIMIT`).
- **`CandidateRule.FEASIBLE`** (all primary policies): the five oldest
  waiting jobs that fit on at least one server with its current free
  capacity. Skipping jobs that cannot fit yet stops a few large blocked jobs
  at the front from hiding younger jobs that could run.
- **`CandidateRule.HEAD_OF_QUEUE`** (strict FCFS only): the five oldest jobs,
  whether or not they fit.
- **Order:** queue order. Jobs are enqueued by `(arrival_time, id)`, so ties
  between jobs that arrived in the same tick are broken by id.
- Selecting candidates never modifies the queue, so a job outside the window
  is not discarded.

## Scheduling policies

| Policy | Job | Server | Ties |
|---|---|---|---|
| `fcfs-backfill` | oldest candidate | first server with room (first fit) | queue order, then server order |
| `sjf` | shortest duration in the window | first fit | older job |
| `best-fit` | oldest candidate | least normalised capacity left after placing | earlier server |
| `round-robin` | oldest candidate | next server with room after the last one used | rotation order |
| `random-valid` | random candidate | random server with room | own seeded generator |
| `fcfs-strict` (reference) | head of the queue only | first fit | — |

**Strict FCFS versus backfilling.** Because the feasible window only holds
jobs that fit somewhere, `fcfs-backfill` skips an oldest job that is too big
to fit yet and lets younger jobs use the free space. `fcfs-strict` starts
nothing until the head of the queue fits (head-of-line blocking). Strict FCFS
needs to see the blocked head, which the primary policies cannot, so it is
reported separately as a reference rather than as an equal comparison.
Backfilling improves utilisation but can starve large jobs; under heavy load
some large-CPU jobs waited over 500 ticks (see RESULTS.md).

**Best-Fit score:** `(free CPU − job CPU) / CPU capacity + (free RAM − job
RAM) / RAM capacity`. Dividing by capacity puts both resources on a 0–1
scale, so neither unit dominates. Lower means a tighter fit.

**SJF** compares only jobs in the window (window-limited SJF, not global SJF)
and uses each job's true duration as its runtime estimate, i.e. perfect
estimates.

**Round-robin** keeps its rotation position between ticks, so each simulation
run needs a new instance.

**Random-valid** chooses uniformly among candidates and then among servers
that fit the chosen job. It uses its own `numpy.random.default_rng(seed)`
and never touches global random state. It is the "no preference" reference
that a learned policy should at least beat.

All primary policies are work-conserving: they start a job whenever one fits
and never wait on purpose.

## Workload generation

### Arrivals and job properties

At each tick `t` from `0` to `horizon − 1`, the number of arriving jobs is

    N_t ~ Poisson(lambda_t)

so a tick can have zero, one or several arrivals, and no job arrives at or
after `horizon`. Jobs are numbered 1, 2, 3, ... in arrival order.
`WorkloadConfig.arrival_rates()` returns `lambda_t` for every tick: constant
for light, medium and heavy, and following a `BurstSchedule` for bursty.

Each job then independently gets:

| Property | Distribution | Bounds |
|---|---|---|
| CPU demand | log-normal, median 10 units, sigma 0.8 | 1 to 100 units |
| RAM demand | log-normal, median 4 GB, sigma 0.9 | 0.25 to 64 GB |
| Duration | `ceil(Exponential(mean 10))` | 1 to 100 ticks |

Values outside the bounds are redrawn (rejection sampling) rather than
clipped, so no artificial spike of jobs appears at the maximum. Rounding
durations up makes every duration at least one tick, with a resulting mean of
about 10.5 ticks.

### Configuration and validation

A workload is fully described by one frozen `WorkloadConfig`: `seed`,
`horizon`, `arrival_rate`, the `cpu`, `memory` and `duration` distributions,
and an optional `burst` schedule. Invalid values raise a `ValueError` that
names the parameter, for example a negative rate, a non-integer horizon, a
burst that does not fit inside its period, or a maximum demand above one
server's capacity. `profile_config(profile, seed, horizon)` builds the
configuration for a named profile.

`validate_workload(specs, servers)` checks any workload (generated, the fixed
demo workload, or a trace in future) against the servers it will run on:
unique ids, arrival order, integer times, finite non-negative demands that
are not both zero, and that every job fits on at least one server when that
server is empty. A job that
could never fit would otherwise wait forever and inflate the unfinished
count.

### Reproducibility

- All randomness comes from `numpy.random.default_rng(seed)`; there is no
  global random state.
- Arrivals, CPU, RAM and durations each use their own child stream spawned
  from that seed, so changing one distribution does not change the values
  drawn for the others.
- The same `WorkloadConfig` always produces exactly the same workload.
- `generate_workload` returns immutable `JobSpec`s. The simulator changes
  `Job` objects as it runs, so every run is given fresh jobs:

```python
from env.workload import instantiate_jobs
from env.workload_generator import generate_workload, profile_config

specs = generate_workload(profile_config("medium", seed=42, horizon=1000))
jobs_for_run_a = instantiate_jobs(specs)   # independent copies of the
jobs_for_run_b = instantiate_jobs(specs)   # same arrivals and demands
```

### Deterministic demo workload

`build_deterministic_workload()` returns ten hand-chosen jobs for three
servers. They are chosen so that some jobs wait for CPU (job 6), some wait
for memory (jobs 5 and 8), and some later, smaller jobs start before earlier
larger ones (jobs 7 and 9). `tests/test_simulator.py` checks every job's
server, start and completion time against a hand-worked trace.

## Gymnasium environment

`env/gym_env.py` defines `CloudSchedulingEnv(profile, horizon, drain)`. It
drives the existing `Simulator` through the same tick phases that
`Simulator.step` uses (`start_tick`, `candidate_window`, `place`,
`finish_tick`), so an agent's placements, the metrics and the event log come
from the same code as the heuristics'. It always uses the five reference
servers (`reference_servers` in `env/workload_generator.py`, shared with the
runner) and the shared `FEASIBLE` window. Strict FCFS needs the
head-of-queue window, so it stays a separate reference policy run only by
the comparison runner. The reward is a constant 0.0 until reward design is
done.

### Reset

`reset(seed=s)` seeds Gymnasium's RNG and generates the workload with
`profile_config(profile, s, horizon)`, so env seed `s` gives the same jobs as
`python -m evaluation.runner --seeds s`. `reset()` without a seed takes the
next workload seed from the env's RNG. Every reset builds new servers, jobs
and a new simulator. `info["workload_seed"]` gives the seed that was used.

### Actions

`Discrete(26)`. Action `a < 25` places window slot `a // 5` on server
`a % 5` (servers in cluster order, ids 1-5); action 25 is no-op.
`env.action_masks()` and `info["action_mask"]` give a boolean mask of
placements that fit right now. No-op is always allowed. Every job in the
window fits on at least one server, so each filled slot has at least one
allowed action.

| Action | Effect |
|---|---|
| allowed placement | job starts; the window is rebuilt; time does not move if the window is still non-empty |
| no-op | scheduling stops for this tick, like a heuristic returning `None` |
| empty slot, or a server without room | a rejected placement: counted in `rejected_placements`, logged, and scheduling stops for this tick, as for a heuristic |
| outside 0-25 | `ValueError`; nothing changes |

### Simulation progression

One `step` is one decision. Arrivals join the queue at the start of a tick,
then the agent makes decisions until it chooses no-op, a placement is
rejected or the window is empty. The tick then finishes as in the
simulator: metrics are recorded, running jobs advance, finished jobs release
their resources, and time moves to the next tick. Ticks whose window is empty
have no decision, so they are simulated without asking the agent.
`info["ticks_elapsed"]` says how many ticks one step covered:

| Step | `ticks_elapsed` |
|---|---|
| placement with a decision left in the same tick | 0 |
| placement that empties the window, no-op, rejected placement | 1, plus any following ticks with no decision |
| the step that reports an episode ended in `reset` | 0 |

Steps are therefore not equally spaced in simulated time. A future reward
must be accumulated over all ticks a step covers, including ticks advanced
automatically, and discounting should use elapsed ticks (for example
`gamma ** ticks_elapsed`) rather than one factor per step. Otherwise
several placements in one tick would be discounted as if time had passed,
and long automatic advances as if it had not.

### Episode boundaries

An episode stops exactly where `Simulator.run(horizon + drain)` stops:
`terminated` when every job has completed, `truncated` when tick
`horizon + drain` is reached with jobs unfinished. `env.metrics` is then the
same `SimulationMetrics` the runner would produce. An empty workload ends
during `reset`; the first `step` then reports `terminated` without
simulating anything. Stepping again after the end raises `RuntimeError`
until `reset` is called.

`tests/test_gym_env.py` replays every primary heuristic through the
environment, on every profile and with and without a drain, and checks that
job outcomes, the per-tick metrics, the event log and the summary table
match the simulator's own run exactly.

### Observation

A `float32` vector of 47 values, all at least 0. Times are divided by the
longest possible duration (100 ticks), and demands by one server's capacity.

| Index | Values | Range |
|---|---|---|
| 0-19 | per server (4 each): free CPU / capacity, free RAM / capacity, shortest and longest remaining time of its running jobs / 100 (0 if idle) | 0-1 |
| 20-44 | per window slot (5 each): filled flag, CPU / 100, RAM / 64, duration / 100, wait so far / 100 (all 0 for an empty slot) | 0-1; wait below `(horizon + drain) / 100` |
| 45 | queue length q as q / (q + 5) | 0-1 |
| 46 | current tick / (horizon + drain) | 0-1 |

The queue transform is one-to-one, so no information is clipped. Free
capacity is floored at 0 only to remove the floating-point noise described
in [MODEL_ASSUMPTIONS.md](MODEL_ASSUMPTIONS.md#modelling-choices-to-review).
Future arrivals and SLA deadlines are not included.

### Known limitations

- Partial observability: the agent sees only the window, not queued jobs
  outside it or jobs that do not fit anywhere yet (the same information
  limit as the primary heuristics). The queue length is a single number, and
  each server's running jobs are summarised by two remaining times, not by
  when each job's CPU and RAM will be released. Different states can
  therefore give the same observation, so the environment is not fully
  Markov from the agent's point of view.
- The clock feature (index 46) tells the agent how far the episode has
  progressed towards the `horizon + drain` limit, and so indirectly when
  arrivals stop and truncation will happen. The existing heuristics do not
  explicitly use this information. It is kept for now so that an agent can
  tell the drain period from the arrival period.
- One step can cover several ticks (`ticks_elapsed`), and a no-op or rejected
  action ends the tick. Reward design must account for both (see Simulation
  progression).
- Unlike the heuristics, an agent can choose to wait (no-op) while jobs
  could start, so it does not have to be work-conserving.
