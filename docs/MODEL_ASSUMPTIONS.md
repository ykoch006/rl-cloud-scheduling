# Model assumptions: workloads and scheduling

Status as of 11 November 2026. These are **provisional development settings**.
They have not been calibrated against Google, AWS, Alibaba or any other
production trace, and must not be presented as representative of real cloud
workloads. Calibration (including Alibaba trace-informed validation) is a
later research task.

Each value is labelled:

- **SOURCE**: taken from the submitted Project Initiation Document (PID).
- **DERIVED**: follows from a SOURCE value or from mathematics.
- **ASSUMPTION**: chosen for development; needs justification or calibration.

"Scope" below refers to my working project scope (v1.3.1), which refines the PID.

## Time model

The simulator moves in whole ticks (timesteps). A tick has no fixed real-world
length; it is the unit of both arrival time and job duration.

- The arrival rate λ is the **expected number of new jobs per tick**. At each
  tick t, the number of arrivals is drawn as N_t ~ Poisson(λ), so a tick can
  have zero, one or several arrivals. λ = 2.5 means 2.5 jobs per tick on
  average, not one job every 2.5 ticks.
- Jobs arriving at tick t join the queue at the **start** of tick t, before
  the scheduler runs, so a job can start in the tick it arrives (waiting time 0).
- A job with duration d that starts at tick s holds its CPU and RAM during
  ticks s, s+1, ..., s+d-1 and completes at s+d. Its resources are free for
  the scheduler at the start of tick s+d.
- Arrivals happen only at ticks 0..horizon-1. The simulation can carry on
  after the horizon so that queued and running jobs can finish.

## Parameters

| Parameter | Value | Label | Notes |
|---|---|---|---|
| Server CPU capacity | 100 units | SOURCE | PID §2.3 |
| Server RAM capacity | 64 GB | SOURCE | PID §2.3 |
| Reference cluster size (for offered load) | 5 servers | SOURCE | Lower end of the PID's 5–10 range |
| Arrival process | Poisson count per timestep | SOURCE | PID §2.3; time-varying λ_t used by the bursty profile |
| CPU / RAM demand family | Log-normal | SOURCE | PID §2.3 |
| Duration family | Exponential | SOURCE | PID §2.3 |
| Maximum CPU demand | 100 units | DERIVED | One server's capacity, so every job can run somewhere |
| Maximum RAM demand | 64 GB | DERIVED | As above |
| Duration rounding | `ceil(X)` | DERIVED | Gives whole timesteps ≥ 1; makes durations geometric |
| Offered load formula | rate × E[demand × duration] / total capacity | DERIVED | Standard queueing definition |
| CPU median, sigma | 10 units, 0.8 | ASSUMPTION | |
| CPU minimum | 1 unit | ASSUMPTION | |
| RAM median, sigma | 4 GB, 0.9 | ASSUMPTION | |
| RAM minimum | 0.25 GB | ASSUMPTION | |
| Mean duration (before rounding) | 10 timesteps | ASSUMPTION | |
| Maximum duration | 100 timesteps | ASSUMPTION | |
| Target CPU load bands | light 40–50%, medium 65–75%, heavy 85–95% | ASSUMPTION | Scope §3.5; development targets, not cloud standards |
| Light / medium / heavy arrival rate | 1.6 / 2.5 / 3.2 jobs per tick | DERIVED | Chosen so the expected CPU load lands inside each target band |
| Bursty profile shape | alternating quiet and burst periods, medium average, temporary overload | SOURCE | Scope §3.3B and §3.5 (no numbers given) |
| Burst cycle length | 100 ticks | ASSUMPTION | |
| Burst position and length | ticks 80–99 of each cycle (20 ticks) | ASSUMPTION | Quiet first, so runs do not start in overload |
| Burst arrival rate | 5.0 jobs per tick | ASSUMPTION | Expected CPU load 1.425 during a burst, i.e. overload |
| Quiet arrival rate | 1.875 jobs per tick | DERIVED | (2.5 × 100 − 5.0 × 20) / 80, so a full cycle averages medium's 2.5 |
| CPU and RAM independent | — | ASSUMPTION | Real traces show correlation |
| Demand independent of duration | — | ASSUMPTION | Needed for E[demand × duration] = E[demand] × E[duration] |
| Rejection guard | Bounds must keep ≥ 50% of the distribution | ASSUMPTION | Catches mistaken parameters |

## Resulting expectations

Computed by the code (`expected_value`, `expected_offered_load`), not measured.

| Quantity | Untruncated | After truncation |
|---|---|---|
| Mean CPU demand | 13.77 units | 13.56 units (99.6% of draws accepted) |
| Mean RAM demand | 6.00 GB | 5.92 GB (99.8% accepted) |
| Mean duration | — | 10.50 timesteps (>99.99% accepted) |

| Profile | Arrival rate | Expected CPU load | Expected RAM load |
|---|---|---|---|
| light | 1.6 | 0.456 | 0.311 |
| medium | 2.5 | 0.712 | 0.486 |
| heavy | 3.2 | 0.912 | 0.622 |

Loads are for 5 servers. With 10 servers every load halves. CPU is the
bottleneck resource in all three profiles. Even "heavy" is below 1.0
nominal load, although fragmentation across servers means queueing can
appear well before that.

These are expectations. A single short workload can differ noticeably from
them because CPU × duration has a heavy right tail; see
[RESULTS.md](RESULTS.md#seed-to-seed-variation-in-short-workloads).

### Bursty profile

N_t ~ Poisson(λ_t), where λ_t = 5.0 in ticks 80–99 of every 100-tick cycle
and 1.875 otherwise. Job demands and durations use the same distributions as
every other profile.

| Period | Arrival rate | Expected CPU load | Expected RAM load |
|---|---|---|---|
| quiet (80 ticks per cycle) | 1.875 | 0.534 | 0.364 |
| burst (20 ticks per cycle) | 5.0 | 1.425 | 0.972 |
| average over whole cycles | 2.5 | 0.712 | 0.486 |

The expected offered load over a horizon is the average of λ_t over the
ticks in that horizon, so it equals medium's 0.712 only when the horizon is
a whole number of cycles. For example, 250 ticks ends in a quiet period and
gives 0.677. The code computes this from the schedule
(`WorkloadConfig.mean_arrival_rate`).

**Offered load is not measured utilisation.** Offered load is demand
relative to capacity and can exceed 1, as it does during bursts. Measured
utilisation is the fraction of capacity actually reserved and can never
exceed 1. Demand above capacity waits in the queue and is served later.

When every job eventually completes, utilisation measured over the arrival
horizon equals the realised offered load × (1 − the share of reserved
CPU-time that falls after the horizon). It is therefore below the expected
offered load whenever a sample generates less work than expected or some work
is finished during the drain. Measured values are in
[RESULTS.md](RESULTS.md#measured-utilisation-versus-offered-load); the
measurement window is defined in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md#measurement-windows).

Not yet implemented from the scope: the stress profile.

## Scheduling assumptions

| Parameter | Value | Label | Notes |
|---|---|---|---|
| Candidate window size | 5 jobs | ASSUMPTION | Scope §5.2; matches the planned RL observation |
| Candidate rule | 5 oldest jobs that fit on at least one server now | ASSUMPTION | Scope §5.2; rebuilt after every placement |
| Runtime estimates | equal to true durations | ASSUMPTION | Perfect estimates; real schedulers are less certain |
| Best-Fit score | sum of CPU and RAM left over, each divided by capacity | ASSUMPTION | One documented scoring function, as the scope requires |
| Random-valid seed | the workload seed | ASSUMPTION | Its own generator, separate from the workload's streams |
| Drain period in comparisons | 500 ticks | ASSUMPTION | Scope §7.1 provisional value |
| Utilisation and queue-length window in comparisons | ticks 0 to T−1 (arrival horizon); drain ticks excluded | DERIVED | Same window for every policy; ticks after an early finish count as idle |
| Aggregation over seeds | compute each metric per seed, then take the unweighted mean of seeds | ASSUMPTION | p95 is a mean of per-seed percentiles, not a pooled percentile |
| SLA deadline | arrival + k × duration, k = 3 | ASSUMPTION | Used by evaluation and the RL reward, never observed by schedulers; k configurable (2 and 5 planned for sensitivity); not an empirical SLA |
| Reward weights | waiting alpha = 1.0, SLA beta = 1.0, invalid-action penalty 0 | ASSUMPTION | Equal weights are an initial choice for sensitivity and ablation studies (DESIGN.md, Reward) |
| Energy | not modelled | — | Under always-on fixed servers it would repeat CPU utilisation; see EXPERIMENT_PROTOCOL.md |

## Modelling choices to review

- **Truncation is by rejection, not clipping.** Out-of-range values are
  redrawn, so there is no spike of jobs at exactly the maximum. The mean
  shifts slightly (table above), and the offered-load formulas use the
  truncated means.
- **Zero demand.** A job may need 0 CPU or 0 RAM, but not both, since a job
  that reserves nothing never competes for capacity. The generator still
  only produces strictly positive demands (minimum 1 CPU unit and 0.25 GB).
- **Whole-number time.** Arrival times, durations, horizons, seeds, burst
  positions, server and job ids and the candidate limit must be Python or
  NumPy integers; fractional values and booleans are rejected. Demands,
  capacities and rates must be finite.
- **Separate random streams.** Arrivals, CPU, RAM and durations each use a
  child generator spawned from the single seed. Changing one distribution
  does not change the values drawn for the others.
- **Floating-point demands.** Demands are continuous. Free capacity used to
  be updated by adding and subtracting on every placement, which drifted by
  up to about 1e-13 after thousands of jobs. It is now recomputed from the
  running jobs, so an empty server always reports exactly its full capacity.
  A single placement can still exceed capacity by one rounding step
  (about 1e-14), so the capacity tests allow a 1e-9 tolerance.
- **Starvation.** Work-conserving policies with the feasible-only window let
  small jobs keep taking capacity a large job is waiting for. Under heavy
  load some large-CPU jobs waited over 500 ticks (RESULTS.md). The scope
  schedules size-stratified tail checks with the Gymnasium work.
