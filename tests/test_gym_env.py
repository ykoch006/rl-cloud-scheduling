"""The Gymnasium environment must expose the simulator without changing it."""

import copy
import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.candidates import CANDIDATE_LIMIT, CandidateRule, select_candidates
from env.cluster import Cluster
from env.gym_env import (
    CANDIDATE_FEATURES,
    CANDIDATE_OFFSET,
    NOOP_ACTION,
    NUM_CANDIDATES,
    NUM_SERVERS,
    OBSERVATION_SIZE,
    QUEUE_INDEX,
    SERVER_FEATURES,
    TIME_INDEX,
    CloudSchedulingEnv,
    decode_action,
    encode_action,
)
from env.job import JobStatus
from env.simulator import Simulator
from env.workload import instantiate_jobs
from env.workload_generator import PROFILES, generate_workload, profile_config, reference_servers
from evaluation.runner import PRIMARY_POLICIES, RunResult, run_policy, summarise

HORIZON = 150
DRAIN = 500
TOLERANCE = 1e-9


def make_env(profile="medium", horizon=HORIZON, drain=DRAIN) -> CloudSchedulingEnv:
    return CloudSchedulingEnv(profile=profile, horizon=horizon, drain=drain)


def first_feasible(mask: np.ndarray) -> int:
    """A work-conserving choice: the lowest feasible placement, else no-op."""
    placements = np.flatnonzero(mask[:NOOP_ACTION])
    return int(placements[0]) if placements.size else NOOP_ACTION


def run_episode(env, choose=first_feasible, seed=0):
    """Play one episode, checking every observation; return the final step's result."""
    obs, info = env.reset(seed=seed)
    assert env.observation_space.contains(obs)
    while True:
        obs, reward, terminated, truncated, info = env.step(choose(info["action_mask"]))
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            return obs, reward, terminated, truncated, info


def advance_until(env, condition, seed=0):
    """Step with first_feasible until `condition(env)` holds at a decision point."""
    _, info = env.reset(seed=seed)
    while not condition(env):
        _, _, terminated, truncated, info = env.step(first_feasible(info["action_mask"]))
        assert not (terminated or truncated), "the episode ended before the condition held"
    return info


def job_outcomes(metrics) -> dict[int, tuple]:
    return {
        job.id: (job.server_id, job.start_time, job.completion_time, job.status)
        for job in metrics.completed_jobs + metrics.unfinished_jobs
    }


# --- Gymnasium API -----------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_passes_gymnasium_env_checker(profile):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(make_env(profile), skip_render_check=True)


def test_spaces_have_the_documented_shape():
    env = make_env()
    assert env.action_space.n == 26 == NUM_CANDIDATES * NUM_SERVERS + 1
    assert env.observation_space.shape == (OBSERVATION_SIZE,) == (47,)
    assert env.observation_space.dtype == np.float32


@pytest.mark.parametrize("kwargs", [
    {"profile": "stress"}, {"horizon": -1}, {"drain": -1}, {"horizon": 10.0}, {"drain": True},
])
def test_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        CloudSchedulingEnv(**kwargs)


def test_reward_is_a_constant_placeholder():
    env = make_env("light", horizon=30)
    _, info = env.reset(seed=0)
    while True:
        _, reward, terminated, truncated, info = env.step(first_feasible(info["action_mask"]))
        assert reward == 0.0
        if terminated or truncated:
            break


# --- Seeded reset ------------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_seeded_reset_uses_the_runner_workload(profile):
    env = make_env(profile)
    _, info = env.reset(seed=7)
    assert info["workload_seed"] == 7
    assert env.workload == generate_workload(profile_config(profile, 7, HORIZON))


def test_same_seed_gives_identical_resets_and_episodes():
    env = make_env("heavy")
    first, _ = env.reset(seed=3)
    final_a = run_episode(env, seed=3)
    second, _ = env.reset(seed=3)
    final_b = run_episode(env, seed=3)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(final_a[0], final_b[0])
    assert final_a[1:4] == final_b[1:4]


def test_unseeded_resets_follow_the_env_rng():
    a, b = make_env(), make_env()
    a.reset(seed=11)
    b.reset(seed=11)
    seeds_a = [a.reset()[1]["workload_seed"] for _ in range(3)]
    seeds_b = [b.reset()[1]["workload_seed"] for _ in range(3)]
    assert seeds_a == seeds_b
    assert len(set(seeds_a)) == 3


def test_different_seeds_give_different_workloads():
    env = make_env()
    env.reset(seed=0)
    first = env.workload
    env.reset(seed=1)
    assert env.workload != first


def test_reset_discards_all_state_from_the_previous_episode():
    env = make_env("heavy")
    fresh_obs, fresh_info = env.reset(seed=5)
    old_simulator = env.simulator
    run_episode(env, seed=5)
    obs, info = env.reset(seed=5)
    np.testing.assert_array_equal(obs, fresh_obs)
    assert info["time"] == fresh_info["time"]
    assert env.simulator is not old_simulator
    assert env.metrics.completed_count == 0 and env.metrics.rejected_placements == 0
    assert all(not s.running_jobs and s.available_cpu == s.cpu_capacity for s in env.servers)
    # Every job is a new object, so the old episode cannot leak into this one.
    old_jobs = {id(job) for job in old_simulator.metrics.completed_jobs}
    assert not old_jobs & {id(job) for job in env.simulator.cluster.queued_jobs}


def test_reset_mid_episode_starts_cleanly():
    env = make_env()
    fresh_obs, _ = env.reset(seed=2)
    for _ in range(20):
        env.step(NOOP_ACTION)
    obs, info = env.reset(seed=2)
    np.testing.assert_array_equal(obs, fresh_obs)
    assert info["time"] == 0


def test_independent_instances_share_no_state():
    a, b = make_env(), make_env()
    obs_a, _ = a.reset(seed=4)
    obs_b, _ = b.reset(seed=4)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert a.servers[0] is not b.servers[0]
    assert not {id(j) for j in a.candidates} & {id(j) for j in b.candidates}

    # Driving one environment to the end leaves the other where it was.
    run_episode(a, seed=4)
    assert b.metrics.completed_count == 0
    assert b.observation_space.contains(obs_b)
    np.testing.assert_array_equal(b._observation(), obs_b)


# --- Actions -----------------------------------------------------------------


def test_action_encoding_round_trips():
    for candidate in range(NUM_CANDIDATES):
        for server in range(NUM_SERVERS):
            action = encode_action(candidate, server)
            assert action == candidate * 5 + server
            assert decode_action(action) == (candidate, server)
            assert decode_action(np.int64(action)) == (candidate, server)
    assert decode_action(NOOP_ACTION) is None
    assert sorted(encode_action(c, s) for c in range(5) for s in range(5)) == list(range(25))


@pytest.mark.parametrize("action", [-1, 26, 3.0, True, "1", None])
def test_actions_outside_the_space_raise_without_changing_state(action):
    env = make_env()
    obs, info = env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(action)
    np.testing.assert_array_equal(env._observation(), obs)
    assert env.metrics.rejected_placements == 0


@pytest.mark.parametrize("candidate, server", [(5, 0), (-1, 0), (0, 5)])
def test_encode_rejects_out_of_range_indices(candidate, server):
    with pytest.raises(ValueError):
        encode_action(candidate, server)


def test_valid_placement_starts_the_job_on_the_chosen_server():
    env = make_env()
    _, info = env.reset(seed=0)
    action = first_feasible(info["action_mask"])
    candidate, server_index = decode_action(action)
    job, server = env.candidates[candidate], env.servers[server_index]
    _, _, _, _, info = env.step(action)
    assert info["outcome"] == "placed"
    assert job.status == JobStatus.RUNNING
    assert job in server.running_jobs and job.server_id == server.id


def test_empty_candidate_slot_is_a_rejected_placement_that_ends_the_tick():
    env = make_env("light")
    advance_until(env, lambda e: len(e.candidates) < NUM_CANDIDATES)
    time, queued = env.simulator.current_time, list(env.simulator.cluster.queued_jobs)
    _, _, _, _, info = env.step(encode_action(NUM_CANDIDATES - 1, 0))
    assert info["outcome"] == "rejected"
    assert env.metrics.rejected_placements == 1
    assert info["time"] > time
    assert all(job.status == JobStatus.QUEUED for job in queued)  # nothing was placed
    assert any("candidate slot 4 is empty" in message for _, message in env.simulator.events)


def test_placement_on_a_server_without_room_is_rejected_safely():
    env = make_env("heavy")
    advance_until(
        env, lambda e: not e.action_masks()[:len(e.candidates) * NUM_SERVERS].all()
    )
    mask = env.action_masks()
    action = int(np.flatnonzero(~mask[:len(env.candidates) * NUM_SERVERS])[0])
    candidate, server_index = decode_action(action)
    job, server = env.candidates[candidate], env.servers[server_index]
    time = env.simulator.current_time

    _, _, _, _, info = env.step(action)
    assert info["outcome"] == "rejected"
    assert env.metrics.rejected_placements == 1
    assert job not in server.running_jobs and job.start_time is None
    assert info["time"] > time  # a refused placement ends scheduling for the tick
    assert_capacity_respected(env)


def test_invalid_actions_cannot_stall_the_episode():
    # Always choosing an empty slot or a full server must still reach the end.
    env = make_env("light", horizon=40, drain=10)
    env.reset(seed=0)
    for _ in range(1000):
        _, _, terminated, truncated, _ = env.step(encode_action(NUM_CANDIDATES - 1, 0))
        if terminated or truncated:
            break
    assert terminated or truncated
    assert env.simulator.current_time <= env.max_timesteps


def test_gym_env_does_not_depend_on_the_evaluation_package():
    import ast
    import env.gym_env as module
    tree = ast.parse(open(module.__file__, encoding="utf-8").read())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imported += [a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for a in node.names]
    assert not any(name.split(".")[0] == "evaluation" for name in imported)


@pytest.mark.parametrize("profile", PROFILES)
def test_ticks_elapsed_matches_simulated_ticks(profile):
    # Mix placements, no-ops and invalid actions, and check every step's
    # ticks_elapsed against the clock and against the ticks the simulator
    # recorded (one metrics sample per finished tick).
    env = make_env(profile)
    rng = np.random.default_rng(0)
    _, info = env.reset(seed=0)
    assert info["ticks_elapsed"] == info["time"] == len(env.metrics.queue_length)
    seen = {}
    while True:
        time, recorded = info["time"], len(env.metrics.queue_length)
        roll = rng.random()
        if roll < 0.1:
            action = NOOP_ACTION
        elif roll < 0.2:
            action = int(rng.integers(NOOP_ACTION))  # often an invalid action
        else:
            action = first_feasible(info["action_mask"])
        decision_left = None
        if info["action_mask"][action] and action != NOOP_ACTION:
            # Apply the same placement to a copy of the simulator to see,
            # independently, whether this tick still has a decision after it.
            sim, (candidate, server) = copy.deepcopy(env.simulator), decode_action(action)
            window = sim.candidate_window()
            sim.place(window[candidate], sim.cluster.servers[server], window)
            decision_left = bool(sim.candidate_window())
        _, _, terminated, truncated, info = env.step(action)
        elapsed = info["ticks_elapsed"]
        assert elapsed == info["time"] - time == env.simulator.current_time - time
        assert elapsed == len(env.metrics.queue_length) - recorded
        if info["outcome"] == "placed":
            # Zero ticks exactly when a decision remains in the same tick.
            assert (elapsed == 0) == decision_left
        else:
            assert elapsed >= 1  # no-op and rejected placements finish the tick
        seen.setdefault(info["outcome"], set()).add(min(elapsed, 2))
        if terminated or truncated:
            break
    # Every kind of step occurred: zero-tick and tick-ending placements,
    # no-ops and rejected placements.
    assert {0, 1} <= seen["placed"] and seen["no-op"] and seen["rejected"]
    assert env.metrics.total_duration == env.simulator.current_time


def test_ticks_without_a_decision_are_counted_in_ticks_elapsed():
    # Light load leaves ticks with an empty queue; the env simulates them
    # without asking the agent, and the step that triggered them counts them.
    env = make_env("light")
    _, info = env.reset(seed=0)
    longest = 0
    while True:
        time = info["time"]
        _, _, terminated, truncated, info = env.step(first_feasible(info["action_mask"]))
        if info["ticks_elapsed"] > 1:
            # Every tick skipped over had an empty window after its arrivals.
            assert all(q == 0 for q in env.metrics.queue_length[time + 1:info["time"]])
        longest = max(longest, info["ticks_elapsed"])
        if terminated or truncated:
            break
    assert longest > 1


def test_ended_step_after_an_empty_reset_elapses_no_ticks():
    env = make_env("medium", horizon=0)
    env.reset(seed=0)
    _, _, terminated, _, info = env.step(NOOP_ACTION)
    assert terminated and info["outcome"] == "ended" and info["ticks_elapsed"] == 0


def test_noop_ends_the_tick_and_advances_time():
    env = make_env()
    _, info = env.reset(seed=0)
    assert env.candidates
    _, _, _, _, info = env.step(NOOP_ACTION)
    assert info["outcome"] == "no-op"
    assert info["ticks_elapsed"] >= 1 and info["time"] >= 1
    assert env.metrics.rejected_placements == 0
    assert len(env.metrics.queue_length) == info["time"]


def test_several_placements_can_happen_in_one_tick():
    env = make_env("medium")
    info = advance_until(env, lambda e: len(e.candidates) >= 3)
    time, recorded = info["time"], len(env.metrics.queue_length)
    # With three candidates, the first two placements leave a decision in the same tick.
    for _ in range(2):
        _, _, _, _, info = env.step(first_feasible(env.action_masks()))
        assert info["outcome"] == "placed"
        assert info["time"] == time and info["ticks_elapsed"] == 0
    assert env.candidates
    assert len(env.metrics.queue_length) == recorded  # the tick has not been recorded yet


def test_window_is_rebuilt_after_every_placement():
    env = make_env("heavy")
    _, info = env.reset(seed=1)
    for _ in range(300):
        action = first_feasible(info["action_mask"])
        placed = env.candidates[decode_action(action)[0]] if action != NOOP_ACTION else None
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
        expected = select_candidates(
            env.simulator.cluster.queued_jobs, env.servers, CANDIDATE_LIMIT,
            CandidateRule.FEASIBLE,
        )
        assert [job.id for job in env.candidates] == [job.id for job in expected]
        assert placed is None or placed not in env.candidates


def assert_capacity_respected(env):
    for server in env.servers:
        assert sum(j.cpu_required for j in server.running_jobs) <= server.cpu_capacity + TOLERANCE
        assert (sum(j.memory_required for j in server.running_jobs)
                <= server.memory_capacity + TOLERANCE)


@pytest.mark.parametrize("profile", PROFILES)
def test_random_actions_never_exceed_capacity(profile):
    env = make_env(profile)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    while True:
        _, _, terminated, truncated, _ = env.step(int(rng.integers(NOOP_ACTION + 1)))
        assert_capacity_respected(env)
        if terminated or truncated:
            break


# --- Action mask -------------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_action_mask_matches_feasible_placements(profile):
    env = make_env(profile)
    rng = np.random.default_rng(1)
    _, info = env.reset(seed=1)
    while True:
        mask = info["action_mask"]
        assert mask.dtype == bool and mask.shape == (26,)
        assert mask[NOOP_ACTION]
        np.testing.assert_array_equal(mask, env.action_masks())
        for action in range(NOOP_ACTION):
            candidate, server_index = decode_action(action)
            feasible = (candidate < len(env.candidates)
                        and env.servers[server_index].can_fit(env.candidates[candidate]))
            assert mask[action] == feasible
        # The window only holds jobs that fit somewhere, so a valid slot always
        # has at least one feasible server.
        assert all(mask[c * 5:(c + 1) * 5].any() for c in range(len(env.candidates)))
        action = int(rng.choice(np.flatnonzero(mask[:NOOP_ACTION])))
        _, _, terminated, truncated, info = env.step(action)
        assert info["outcome"] == "placed"
        if terminated or truncated:
            break
    assert env.metrics.rejected_placements == 0


def test_mask_is_a_fresh_array_each_time():
    env = make_env()
    _, info = env.reset(seed=0)
    info["action_mask"][:] = False
    assert env.action_masks()[:NOOP_ACTION].any()


# --- Observation -------------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_every_observation_is_inside_the_space(profile):
    env = make_env(profile)
    obs, _, _, _, _ = run_episode(env, seed=2)
    assert obs.dtype == np.float32 and obs.shape == (47,)


def test_observation_values_describe_the_current_state():
    env = make_env("heavy")
    advance_until(env, lambda e: e.simulator.current_time >= 30 and len(e.candidates) >= 2)
    obs = env._observation()
    sim = env.simulator
    for j, server in enumerate(env.servers):
        row = obs[j * SERVER_FEATURES:(j + 1) * SERVER_FEATURES]
        remaining = [job.remaining_time for job in server.running_jobs] or [0]
        np.testing.assert_allclose(row, [
            server.available_cpu / 100, server.available_memory / 64,
            min(remaining) / 100, max(remaining) / 100,
        ], atol=1e-6)
    for i in range(NUM_CANDIDATES):
        row = obs[CANDIDATE_OFFSET + i * CANDIDATE_FEATURES:][:CANDIDATE_FEATURES]
        if i < len(env.candidates):
            job = env.candidates[i]
            np.testing.assert_allclose(row, [
                1, job.cpu_required / 100, job.memory_required / 64, job.duration / 100,
                (sim.current_time - job.arrival_time) / 100,
            ], rtol=1e-6)
        else:
            assert not row.any()
    queue = len(sim.cluster.queued_jobs)
    assert obs[QUEUE_INDEX] == pytest.approx(queue / (queue + 5))
    assert obs[TIME_INDEX] == pytest.approx(sim.current_time / env.max_timesteps)


def test_observations_are_not_changed_by_later_steps():
    env = make_env("heavy")
    obs, info = env.reset(seed=0)
    history = [obs]
    copies = [obs.copy()]
    for _ in range(50):
        obs, _, terminated, truncated, info = env.step(first_feasible(info["action_mask"]))
        history.append(obs)
        copies.append(obs.copy())
    for returned, copy in zip(history, copies):
        np.testing.assert_array_equal(returned, copy)
    assert len({id(o) for o in history}) == len(history)


def test_observation_contains_no_future_arrivals_or_deadlines():
    # Two workloads that agree up to the current tick must look identical:
    # the observation is built only from the queue, servers and clock.
    env = make_env()
    obs_a, _ = env.reset(seed=0)
    pending = list(env.simulator.pending_jobs)
    env.simulator.pending_jobs = []
    np.testing.assert_array_equal(env._observation(), obs_a)
    env.simulator.pending_jobs = pending


# --- Episode boundaries ------------------------------------------------------


@pytest.mark.parametrize("profile", PROFILES)
def test_episode_terminates_when_every_job_completes(profile):
    env = make_env(profile)
    obs, _, terminated, truncated, info = run_episode(env)
    assert terminated and not truncated
    assert env.simulator.is_finished()
    assert env.metrics.unfinished_count == 0
    assert env.metrics.completed_count == env.metrics.total_jobs == len(env.workload)
    assert env.metrics.total_duration == info["time"] <= env.max_timesteps
    assert not env.candidates and not info["action_mask"][:NOOP_ACTION].any()
    assert obs[TIME_INDEX] <= 1.0


def test_episode_is_truncated_at_the_time_limit():
    env = make_env("heavy", horizon=HORIZON, drain=0)
    _, _, terminated, truncated, info = run_episode(env)
    assert truncated and not terminated
    assert info["time"] == env.metrics.total_duration == HORIZON
    assert env.metrics.unfinished_count > 0
    assert env.metrics.completed_count + env.metrics.unfinished_count == env.metrics.total_jobs


def test_noops_alone_end_in_truncation():
    env = make_env("light", horizon=20, drain=5)
    env.reset(seed=0)
    while True:
        _, _, terminated, truncated, info = env.step(NOOP_ACTION)
        if terminated or truncated:
            break
    assert truncated and not terminated
    assert info["time"] == 25 and env.metrics.completed_count == 0


def test_empty_workload_ends_on_the_first_step():
    env = make_env("medium", horizon=0)
    obs, info = env.reset(seed=0)
    assert env.workload == () and info["time"] == 0
    assert env.observation_space.contains(obs)
    assert info["action_mask"].tolist() == [False] * NOOP_ACTION + [True]
    obs, reward, terminated, truncated, info = env.step(NOOP_ACTION)
    assert (reward, terminated, truncated, info["outcome"]) == (0.0, True, False, "ended")
    assert env.metrics.total_duration == 0 and env.metrics.rejected_placements == 0
    # Same result as the simulator run directly.
    assert env.metrics == run_policy((), PRIMARY_POLICIES["fcfs-backfill"](0), 0, DRAIN)


def test_stepping_a_finished_episode_raises():
    env = make_env("light", horizon=20)
    run_episode(env)
    with pytest.raises(RuntimeError):
        env.step(NOOP_ACTION)
    env.reset(seed=0)
    env.step(NOOP_ACTION)  # usable again after reset


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        make_env().step(NOOP_ACTION)


# --- Heuristic replay equivalence ---------------------------------------------


def replay(env, scheduler, seed):
    """Feed a heuristic's choices through the environment as actions."""
    _, info = env.reset(seed=seed)
    while True:
        decision = scheduler.choose(env.candidates, env.servers)
        if decision is None:
            action = NOOP_ACTION
        else:
            job, server = decision
            candidate = next(i for i, c in enumerate(env.candidates) if c is job)
            action = encode_action(candidate, next(
                j for j, s in enumerate(env.servers) if s is server))
            assert info["action_mask"][action]
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return terminated, truncated


@pytest.mark.parametrize("drain", [DRAIN, 0], ids=["drain-500", "drain-0"])
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("policy", PRIMARY_POLICIES)
@pytest.mark.parametrize("seed", [0, 1])
def test_heuristic_replay_matches_the_simulator(policy, profile, seed, drain):
    make_scheduler = PRIMARY_POLICIES[policy]
    specs = generate_workload(profile_config(profile, seed, HORIZON))

    direct = Simulator(Cluster(servers=reference_servers()), make_scheduler(seed),
                       instantiate_jobs(specs))
    direct_metrics = direct.run(max_timesteps=HORIZON + drain)
    runner_metrics = run_policy(specs, make_scheduler(seed), HORIZON, drain)

    env = make_env(profile, HORIZON, drain)
    terminated, truncated = replay(env, make_scheduler(seed), seed)

    assert env.workload == specs
    assert terminated == direct.is_finished() and truncated == (not direct.is_finished())
    assert job_outcomes(env.metrics) == job_outcomes(direct_metrics)
    # Every recorded field: queue length, utilisation per tick and server,
    # completed and unfinished jobs, run length and rejected placements.
    assert env.metrics == direct_metrics == runner_metrics
    assert env.simulator.events == direct.events
    assert env.metrics.sla() == direct_metrics.sla()
    assert [(s.id, s.available_cpu, s.available_memory) for s in env.servers] == [
        (s.id, s.available_cpu, s.available_memory) for s in direct.cluster.servers
    ]
    rows = summarise([RunResult(policy, seed, env.metrics)], HORIZON)
    expected = summarise([RunResult(policy, seed, runner_metrics)], HORIZON)
    assert repr(rows) == repr(expected)  # repr so that NaN columns compare equal
