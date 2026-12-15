"""Tabular Q-learning on a small, simplified scheduling problem.

The problem runs on the existing simulator, scaled down until its state
space fits in a table:

- two servers with 2 CPU units and 2 RAM units each;
- four job types: small (1 CPU, 1 RAM) or large (2 CPU, 2 RAM), and short
  (1 tick) or long (3 ticks);
- each episode is a seeded workload of 8 jobs of random type, arriving at
  random ticks in 0..5;
- the candidate window holds the 2 oldest jobs that fit somewhere.

Action a places window slot a // 2 on server a % 2. The choices are which
job starts first and where it goes. There is no no-op: like every heuristic
it is compared with, the agent starts a job whenever one fits, so every
episode ends with all jobs complete. Each simulated tick costs the number of
jobs still queued after scheduling, so the undiscounted return of an episode
is minus the total waiting time, as in CloudSchedulingEnv.

The state is (free CPU of server 0, free CPU of server 1, type of window slot
0, type of window slot 1, queued jobs outside the window capped at 2). Job
types are numbered 1..4 in JOB_TYPES order and 0 marks an empty slot. Whether
a placement fits depends only on the state, so the action mask does too.

One step may cover zero ticks (another decision in the same tick) or several
(ticks with nothing to place). Rewards are therefore kept per tick and
discounted per tick: a step's reward is sum_i gamma^i r_i and its bootstrap
term is discounted by gamma^ticks.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from env.candidates import CandidateRule
from env.cluster import Cluster
from env.server import Server
from env.simulator import Simulator
from env.workload import JobSpec, instantiate_jobs, validate_workload
from schedulers.best_fit import BestFitScheduler
from schedulers.fcfs import FCFSScheduler
from schedulers.random_valid import RandomValidScheduler
from schedulers.sjf import SJFScheduler

NUM_SERVERS = 2
SERVER_CAPACITY = 2.0                          # CPU units, and as many RAM units
WINDOW = 2
JOB_TYPES = ((1, 1), (1, 3), (2, 1), (2, 3))   # (CPU = RAM units, duration)
N_JOBS = 8
ARRIVAL_TICKS = 6
N_ACTIONS = WINDOW * NUM_SERVERS
# Simulator.run needs a limit; a policy that always starts a job when one
# fits finishes by tick 5 + 8 x 3 = 29.
MAX_TICKS = 50

EPISODES, ALPHA, GAMMA = 1000, 0.1, 0.99
EPSILON_START, EPSILON_END = 1.0, 0.05
# Workload seeds. Training episode i uses seed i, and train() refuses more
# than MAX_EPISODES episodes, so training seeds never reach the validation
# seeds. Validation workloads choose between Q-tables saved during training;
# test workloads are for the final comparison only. Seeds 2_000_000_000 to
# 2_000_000_199 were the test set of the first pilot runs and are retired.
VALIDATION_SEEDS = range(1_000_000_000, 1_000_000_100)
TEST_SEEDS = range(3_000_000_000, 3_000_000_200)
MAX_EPISODES = VALIDATION_SEEDS.start

# The simulator only reads the candidate rule; the agent's decisions arrive through step().
_AGENT = SimpleNamespace(name="q-learning", candidate_rule=CandidateRule.FEASIBLE)

# (state, expected action, reason): decisions that can be checked by hand.
PROBES = (
    ((1, 2, 2, 0, 0), 0, "pack a small long job onto half-full server 0"),
    ((2, 1, 2, 0, 0), 1, "pack a small long job onto half-full server 1"),
    ((1, 0, 2, 1, 1), 2, "only one small job fits: start the short one"),
)


def generate_workload(seed: int) -> list[JobSpec]:
    rng = np.random.default_rng(seed)
    arrivals = np.sort(rng.integers(ARRIVAL_TICKS, size=N_JOBS))
    kinds = rng.integers(len(JOB_TYPES), size=N_JOBS)
    return [
        JobSpec(i, int(t), JOB_TYPES[k][1], float(JOB_TYPES[k][0]), float(JOB_TYPES[k][0]))
        for i, (t, k) in enumerate(zip(arrivals, kinds))
    ]


def make_simulator(specs: list[JobSpec], scheduler) -> Simulator:
    servers = [Server(i, SERVER_CAPACITY, SERVER_CAPACITY) for i in range(NUM_SERVERS)]
    validate_workload(specs, servers)
    return Simulator(Cluster(servers), scheduler, instantiate_jobs(specs),
                     candidate_limit=WINDOW, record_events=False)


def total_waiting(metrics) -> int:
    return sum(metrics.censored_waits())


def action_mask(state: tuple) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=bool)
    for slot, kind in enumerate(state[NUM_SERVERS:NUM_SERVERS + WINDOW]):
        if kind:
            for server in range(NUM_SERVERS):
                mask[slot * NUM_SERVERS + server] = JOB_TYPES[kind - 1][0] <= state[server]
    return mask


class SmallSchedulingProblem:
    """Drives the simulator one decision at a time, through the phases CloudSchedulingEnv uses."""

    def reset(self, specs: list[JobSpec]) -> tuple:
        self.sim = make_simulator(specs, _AGENT)
        self.candidates = []
        # Ticks finished before the first decision; nothing is queued in them.
        self.tick_rewards = []
        self.terminated = False
        self._start_tick()
        self._advance_to_decision()
        return self.state()

    def step(self, action: int) -> tuple[tuple, tuple, bool]:
        """Returns (next state, reward of each tick that elapsed, terminated)."""
        if self.terminated:
            raise RuntimeError("the episode has ended")
        if not action_mask(self.state())[action]:
            raise ValueError(f"action {action} is not valid in state {self.state()}")
        self.tick_rewards = []
        slot, server = divmod(action, NUM_SERVERS)
        if not self.sim.place(self.candidates[slot], self.sim.cluster.servers[server],
                              self.candidates):
            raise RuntimeError(f"the simulator refused action {action}")
        self._advance_to_decision()
        return self.state(), tuple(self.tick_rewards), self.terminated

    def state(self) -> tuple:
        free = tuple(int(round(server.available_cpu)) for server in self.sim.cluster.servers)
        kinds = [JOB_TYPES.index((int(job.cpu_required), job.duration)) + 1
                 for job in self.candidates]
        kinds += [0] * (WINDOW - len(kinds))
        outside = min(2, len(self.sim.cluster.queued_jobs) - len(self.candidates))
        return free + tuple(kinds) + (outside,)

    def _start_tick(self) -> None:
        if self.sim.is_finished():
            self.terminated = True
            self.sim.finalise_metrics()
        else:
            self.sim.start_tick()

    def _advance_to_decision(self) -> None:
        """Finish ticks with nothing to place until a decision is needed or the episode ends."""
        while not self.terminated:
            self.candidates = self.sim.candidate_window()
            if self.candidates:
                return
            self.tick_rewards.append(-float(len(self.sim.cluster.queued_jobs)))
            self.sim.finish_tick()
            self._start_tick()


def choose_action(q: dict, state: tuple, epsilon: float, rng: np.random.Generator) -> int:
    """Masked epsilon-greedy; ties between greedy actions are broken at random."""
    valid = np.flatnonzero(action_mask(state))
    if rng.random() < epsilon:
        return int(rng.choice(valid))
    values = q.get(state, np.zeros(N_ACTIONS))[valid]
    return int(rng.choice(valid[values == values.max()]))


def discounted_reward(tick_rewards, gamma: float) -> float:
    return sum(gamma ** i * r for i, r in enumerate(tick_rewards))


def q_update(q: dict, state, action, tick_rewards, next_state, terminated: bool,
             alpha: float, gamma: float) -> float:
    """One Q-learning update with per-tick discounting; returns the target."""
    target = discounted_reward(tick_rewards, gamma)
    if not terminated:
        next_values = q.get(next_state, np.zeros(N_ACTIONS))[action_mask(next_state)]
        target += gamma ** len(tick_rewards) * next_values.max()
    row = q.setdefault(state, np.zeros(N_ACTIONS))
    row[action] += alpha * (target - row[action])
    return target


def run_episode(q: dict, specs, epsilon: float, rng, alpha: float | None = None,
                gamma: float = GAMMA) -> float:
    """Run one episode, learning if alpha is given; returns the undiscounted return."""
    problem = SmallSchedulingProblem()
    state = problem.reset(specs)
    total = sum(problem.tick_rewards)
    while not problem.terminated:
        action = choose_action(q, state, epsilon, rng)
        next_state, rewards, terminated = problem.step(action)
        if alpha is not None:
            q_update(q, state, action, rewards, next_state, terminated, alpha, gamma)
        total += sum(rewards)
        state = next_state
    return total


def evaluate_greedy(q: dict, workloads) -> list[float]:
    # Its own generator, so evaluating during training does not change training.
    rng = np.random.default_rng(0)
    return [run_episode(q, specs, 0.0, rng) for specs in workloads]


def train(episodes=EPISODES, alpha=ALPHA, gamma=GAMMA, epsilon_start=EPSILON_START,
          epsilon_end=EPSILON_END, seed=0, eval_every=0, eval_workloads=(),
          workload=generate_workload, callback=None):
    """Train for `episodes` episodes, with epsilon decaying linearly.

    Episode i runs on workload(i). Returns the Q-table, the undiscounted return
    of each training episode, and (episode, mean greedy return on
    eval_workloads) every eval_every episodes. If given, callback(episode, q,
    returns, curve) runs after every episode (counted from 1), and training
    stops early when it returns True.
    """
    if not 0 <= episodes <= MAX_EPISODES:
        raise ValueError(f"episodes must be in 0..{MAX_EPISODES}, got {episodes}")
    rng = np.random.default_rng(seed)
    q, returns, curve = {}, [], []
    for episode in range(episodes):
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * episode / max(1, episodes - 1)
        returns.append(run_episode(q, workload(episode), epsilon, rng, alpha, gamma))
        if eval_every and (episode + 1) % eval_every == 0:
            curve.append((episode + 1, float(np.mean(evaluate_greedy(q, eval_workloads)))))
        if callback is not None and callback(episode + 1, q, returns, curve):
            break
    return q, returns, curve


def run_heuristic(scheduler, specs) -> float:
    """Minus the total waiting time of a heuristic run through Simulator.run."""
    return -total_waiting(make_simulator(specs, scheduler).run(MAX_TICKS))


def baseline_returns(seeds) -> dict[str, list[float]]:
    """Return of each heuristic on the workloads of `seeds` (random-valid seeded per workload)."""
    workloads = [generate_workload(s) for s in seeds]
    results = {"random-valid": [run_heuristic(RandomValidScheduler(s), w)
                                for s, w in zip(seeds, workloads)]}
    for scheduler in (FCFSScheduler(), SJFScheduler(), BestFitScheduler()):
        results[scheduler.name] = [run_heuristic(scheduler, w) for w in workloads]
    return results


def save_q_table(q: dict, path: Path) -> None:
    path.write_text(json.dumps([[list(state), values.tolist()] for state, values in q.items()]))


def load_q_table(path: Path) -> dict:
    return {tuple(state): np.array(values) for state, values in json.loads(path.read_text())}


def greedy_action(q: dict, state: tuple) -> int:
    valid = np.flatnonzero(action_mask(state))
    return int(valid[np.argmax(q.get(state, np.zeros(N_ACTIONS))[valid])])


def plot_learning_curve(returns, curve, baselines: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = 100
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(np.arange(window, len(returns) + 1), smooth, lw=1, alpha=0.5,
            label=f"training episodes (epsilon-greedy, {window}-episode mean)")
    ax.plot(*zip(*curve), marker="o", ms=3, label="greedy policy, validation workloads")
    for (name, value), color in zip(baselines.items(), ("C2", "C3", "C4", "C5")):
        ax.axhline(value, ls="--", color=color, lw=1, label=f"{name}, validation workloads")
    ax.set_xlabel("training episode")
    ax.set_ylabel("return = - total waiting time (ticks)")
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--seed", type=int, default=0, help="agent seed (exploration)")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results/q_learning"))
    args = parser.parse_args()

    # Final-test workloads are left to the dashboard's explicit evaluation.
    validation = [generate_workload(s) for s in VALIDATION_SEEDS]
    q, returns, curve = train(args.episodes, args.alpha, args.gamma, seed=args.seed,
                              eval_every=args.eval_every, eval_workloads=validation)

    results = {"q-learning (greedy)": evaluate_greedy(q, validation),
               **baseline_returns(VALIDATION_SEEDS)}

    print(f"{args.episodes} episodes, alpha={args.alpha}, gamma={args.gamma}, "
          f"seed={args.seed}: {len(q)} states visited")
    print(f"Total waiting time on {len(VALIDATION_SEEDS)} validation workloads (lower is better):")
    for name, values in results.items():
        print(f"  {name:20s} mean {-np.mean(values):5.2f}  std {np.std(values):5.2f}")
    print("Hand-checkable decisions:")
    for state, expected, reason in PROBES:
        action = greedy_action(q, state)
        verdict = "agrees" if action == expected and state in q else "DISAGREES"
        print(f"  {state}: greedy {action}, expected {expected} ({reason}): {verdict}; "
              f"Q = {np.round(q.get(state, np.zeros(N_ACTIONS)), 2)}")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"learning_curve_seed{args.seed}.png"
    baselines = {name: float(np.mean(v)) for name, v in results.items()
                 if name != "q-learning (greedy)"}
    plot_learning_curve(returns, curve, baselines, path)
    print(f"Learning curve: {path}")


if __name__ == "__main__":
    main()
