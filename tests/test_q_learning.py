import numpy as np
import pytest

from agents.q_learning import (
    N_ACTIONS,
    NUM_SERVERS,
    MAX_EPISODES,
    TEST_SEEDS,
    VALIDATION_SEEDS,
    SmallSchedulingProblem,
    action_mask,
    choose_action,
    discounted_reward,
    evaluate_greedy,
    generate_workload,
    load_q_table,
    q_update,
    run_heuristic,
    save_q_table,
    total_waiting,
    train,
)
from env.workload import JobSpec
from schedulers.fcfs import FCFSScheduler
from schedulers.random_valid import RandomValidScheduler

# Job 0 (small, long) starts at tick 0. At tick 1 a small short job and a
# large short job arrive. Putting the small one on the empty server leaves
# no room for the large one, which then waits one tick; any other order
# makes nobody wait. So the optimum is 0 and the only mistake costs 1.
TRAP = [JobSpec(0, 0, 3, 1.0, 1.0), JobSpec(1, 1, 1, 1.0, 1.0), JobSpec(2, 1, 1, 2.0, 2.0)]


def test_discounted_reward_is_per_tick():
    assert discounted_reward((), 0.9) == 0
    assert discounted_reward((-1.0, -2.0, -3.0), 0.5) == pytest.approx(-1 - 1 - 0.75)


@pytest.mark.parametrize("tick_rewards, terminated, expected", [
    ((), False, -2.0),                                 # zero ticks: bootstrap factor 1
    ((-1.0, -2.0), False, -1 - 0.9 * 2 + 0.81 * -2),   # two ticks: factor gamma^2
    ((-1.0, -2.0), True, -1 - 0.9 * 2),                # terminal: no bootstrap
])
def test_q_update_target(tick_rewards, terminated, expected):
    state, next_state = (2, 2, 1, 1, 0), (2, 2, 1, 0, 0)
    # Only actions 0 and 1 are valid in next_state; the large invalid values must be ignored.
    q = {next_state: np.array([-2.0, -5.0, 100.0, 100.0])}
    target = q_update(q, state, 3, tick_rewards, next_state, terminated, alpha=0.5, gamma=0.9)
    assert target == pytest.approx(expected)
    assert q[state][3] == pytest.approx(0.5 * expected)
    assert q[state][[0, 1, 2]].tolist() == [0, 0, 0]


def test_choose_action_never_picks_masked_actions():
    rng = np.random.default_rng(0)
    states = [(2, 2, 3, 0, 0), (1, 0, 2, 1, 1), (0, 2, 4, 1, 2), (1, 1, 1, 0, 0)]
    q = {s: np.where(action_mask(s), -1.0, 100.0) for s in states}
    for state in states:
        for epsilon in (0.0, 0.5, 1.0):
            for _ in range(50):
                assert action_mask(state)[choose_action(q, state, epsilon, rng)]


def test_mask_matches_simulator_and_return_is_total_waiting():
    rng = np.random.default_rng(1)
    ticks_seen = set()
    for seed in range(30):
        problem = SmallSchedulingProblem()
        state = problem.reset(generate_workload(seed))
        total = sum(problem.tick_rewards)
        while not problem.terminated:
            servers = problem.sim.cluster.servers
            fits = np.zeros(N_ACTIONS, dtype=bool)
            for i, job in enumerate(problem.candidates):
                for j, server in enumerate(servers):
                    fits[i * NUM_SERVERS + j] = server.can_fit(job)
            assert action_mask(state).tolist() == fits.tolist()
            state, rewards, _ = problem.step(choose_action({}, state, 1.0, rng))
            ticks_seen.add(len(rewards))
            total += sum(rewards)
        assert total == -total_waiting(problem.sim.metrics)
        assert problem.sim.metrics.unfinished_count == 0
    assert 0 in ticks_seen and max(ticks_seen) > 1


def test_lowest_valid_action_reproduces_fcfs_backfill():
    # FCFS-backfill takes the oldest candidate on the first server with room,
    # which is the lowest valid action number.
    for seed in range(20):
        specs = generate_workload(seed)
        problem = SmallSchedulingProblem()
        state = problem.reset(specs)
        total = sum(problem.tick_rewards)
        while not problem.terminated:
            state, rewards, _ = problem.step(int(np.flatnonzero(action_mask(state))[0]))
            total += sum(rewards)
        assert total == run_heuristic(FCFSScheduler(), specs)


def test_step_rejects_invalid_action_and_steps_after_the_end():
    problem = SmallSchedulingProblem()
    problem.reset(TRAP)                     # job 0 is the only candidate
    with pytest.raises(ValueError):
        problem.step(2)                     # window slot 1 is empty
    problem.step(0)
    problem.step(1)                         # the mistake: small job on the empty server
    *_, terminated = problem.step(1)        # the large job, one tick late
    assert terminated and total_waiting(problem.sim.metrics) == 1
    with pytest.raises(RuntimeError):
        problem.step(0)


def test_training_is_reproducible():
    q1, returns1, _ = train(100, seed=3)
    q2, returns2, _ = train(100, seed=3)
    assert returns1 == returns2
    assert q1.keys() == q2.keys() and all(np.array_equal(q1[s], q2[s]) for s in q1)


def test_learns_the_hand_checked_optimum():
    random_returns = {run_heuristic(RandomValidScheduler(s), TRAP) for s in range(20)}
    assert random_returns == {0, -1}        # the mistake is a real possibility
    q, _, _ = train(200, seed=0, workload=lambda episode: TRAP)
    assert evaluate_greedy(q, [TRAP] * 10) == [0] * 10


def test_beats_random_valid_on_held_out_workloads():
    q, _, _ = train(1000, seed=0)
    held_out = [generate_workload(s) for s in VALIDATION_SEEDS]
    random_valid = [run_heuristic(RandomValidScheduler(s), w)
                    for s, w in zip(VALIDATION_SEEDS, held_out)]
    assert np.mean(evaluate_greedy(q, held_out)) > np.mean(random_valid)


def test_callback_sees_progress_and_can_stop_training():
    seen = []

    def callback(episode, q, returns, curve):
        seen.append((episode, len(returns), len(curve)))
        return episode == 7

    _, returns, curve = train(100, seed=0, eval_every=5, eval_workloads=[TRAP], callback=callback)
    assert len(returns) == 7 and curve == [(5, curve[0][1])]
    assert seen == [(e, e, int(e >= 5)) for e in range(1, 8)]


def test_q_table_round_trips_through_a_file(tmp_path):
    q, _, _ = train(50, seed=0)
    save_q_table(q, tmp_path / "q.json")
    loaded = load_q_table(tmp_path / "q.json")
    assert loaded.keys() == q.keys() and all(np.array_equal(loaded[s], q[s]) for s in q)


def test_training_validation_and_test_seeds_cannot_overlap():
    training = range(MAX_EPISODES)              # the most train() allows
    assert training.stop <= VALIDATION_SEEDS.start
    assert VALIDATION_SEEDS.stop <= TEST_SEEDS.start
    assert TEST_SEEDS.start > 2_000_000_199     # the retired pilot test seeds
    with pytest.raises(ValueError):
        train(MAX_EPISODES + 1)
