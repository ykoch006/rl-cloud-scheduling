import pytest

from env.candidates import select_candidates
from env.capacity import (
    ACTIVATION_PENDING,
    AT_MAXIMUM,
    AT_MINIMUM,
    COOLDOWN,
    DUPLICATE,
    NO_IDLE_SERVER,
    NOT_DECISION_TICK,
    CapacityConfig,
    CapacityManager,
    ScalingAction,
)
from env.cluster import Cluster
from env.job import Job
from env.server import Server, ServerState
from env.workload_generator import reference_servers

UP, DOWN, HOLD = ScalingAction.SCALE_UP, ScalingAction.SCALE_DOWN, ScalingAction.HOLD
A, S, I = ServerState.ACTIVE, ServerState.STARTING, ServerState.INACTIVE


def manager(slots=4, initial=2, minimum=1, delay=2, interval=1, cooldown=0):
    cluster = Cluster(servers=reference_servers(slots))
    config = CapacityConfig(initial, minimum, slots, delay, interval, cooldown)
    return CapacityManager(cluster, config)


def job(job_id=1, cpu=10.0, memory=1.0, duration=5, arrival=0):
    return Job(id=job_id, arrival_time=arrival, duration=duration, cpu_required=cpu,
               memory_required=memory)


def start_job(cluster, server_id, job_id=1, cpu=10.0):
    j = job(job_id, cpu)
    cluster.enqueue(j)
    assert cluster.place(j, cluster.get_server(server_id), 0)
    return j


# --- Configuration -------------------------------------------------------------


def test_default_configuration_matches_the_project_scope():
    config = CapacityConfig()
    assert (config.initial_servers, config.min_servers, config.max_servers) == (5, 5, 10)


@pytest.mark.parametrize("kwargs", [
    {"min_servers": 0, "initial_servers": 0},
    {"initial_servers": 4},                      # below the minimum of 5
    {"initial_servers": 11},                     # above the maximum of 10
    {"startup_delay": -1},
    {"cooldown": -1},
    {"decision_interval": 0},
    {"startup_delay": 1.5},
    {"max_servers": True},
])
def test_invalid_configurations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        CapacityConfig(**kwargs)


def test_initial_servers_are_the_first_slots_and_the_rest_are_inactive():
    m = manager(slots=10, initial=5, minimum=5)
    assert m.server_states() == (A,) * 5 + (I,) * 5
    assert [s.id for s in m.cluster.active_servers] == [1, 2, 3, 4, 5]
    assert m.startup_remaining() == (0,) * 10
    assert m.cluster.total_cpu_capacity() == 500.0
    assert m.cluster.total_memory_capacity() == 5 * 64.0


def test_cluster_must_have_one_slot_per_possible_server():
    cluster = Cluster(servers=reference_servers(5))
    with pytest.raises(ValueError, match="slot"):
        CapacityManager(cluster, CapacityConfig())


def test_manager_needs_a_fresh_cluster():
    cluster = Cluster(servers=reference_servers(10))
    cluster.enqueue(job())
    with pytest.raises(ValueError, match="fresh"):
        CapacityManager(cluster, CapacityConfig())


# --- Lifecycle transitions -----------------------------------------------------


def test_activation_starts_the_first_inactive_slot_and_counts_down_the_delay():
    m = manager(delay=2)

    server = m.request(UP, 0)

    assert server.id == 3
    assert m.server_states() == (A, A, S, I)
    assert m.startup_remaining() == (0, 0, 2, 0)
    assert m.pending_activations == 1
    assert server not in m.cluster.active_servers
    assert m.advance_lifecycle(1) == []
    assert m.startup_remaining() == (0, 0, 1, 0)
    assert m.advance_lifecycle(2) == [server]
    assert m.server_states() == (A, A, A, I)
    assert server in m.cluster.active_servers
    assert [(e.time, e.kind, e.server_id) for e in m.log.events] == [
        (0, "start", 3), (2, "active", 3)]


def test_startup_delay_of_one_tick_is_starting_for_exactly_one_tick():
    m = manager(delay=1)
    server = m.request(UP, 4)
    assert server.state is S
    assert m.advance_lifecycle(5) == [server]


def test_startup_delay_of_zero_activates_immediately():
    m = manager(delay=0)
    server = m.request(UP, 0)
    assert server.state is A
    assert server in m.cluster.active_servers
    assert m.pending_activations == 0


def test_deactivation_stops_the_last_idle_active_slot():
    m = manager(slots=4, initial=4)
    start_job(m.cluster, 4)

    server = m.request(DOWN, 0)

    assert server.id == 3
    assert m.server_states() == (A, A, I, A)
    assert server not in m.cluster.active_servers
    assert m.log.deactivations == 1


def test_busy_servers_are_never_shut_down():
    m = manager(slots=3, initial=3)
    for server_id in (1, 2, 3):
        start_job(m.cluster, server_id, job_id=server_id)

    assert m.request(DOWN, 0) is None
    assert m.log.events[-1].detail == f"SCALE_DOWN: {NO_IDLE_SERVER}"
    assert m.server_states() == (A, A, A)
    assert all(len(s.running_jobs) == 1 for s in m.cluster.servers)


# --- Placement on inactive and starting servers --------------------------------


@pytest.mark.parametrize("state", [ServerState.INACTIVE, ServerState.STARTING])
def test_servers_that_are_not_active_refuse_jobs(state):
    server = Server(id=1, cpu_capacity=100.0, memory_capacity=64.0)
    server.state = state
    cluster = Cluster(servers=[server])
    j = job()
    cluster.enqueue(j)

    assert not server.can_fit(j)
    assert not cluster.place(j, server, 0)
    with pytest.raises(ValueError, match=state.value):
        server.allocate(j)
    assert j in cluster.queued_jobs and not server.running_jobs


def test_candidate_feasibility_ignores_inactive_and_starting_servers():
    m = manager(slots=3, initial=1, delay=2)
    start_job(m.cluster, 1, job_id=1, cpu=100.0)
    waiting = job(2, cpu=60.0)
    m.cluster.enqueue(waiting)

    # Slots 2 and 3 are empty but inactive, so the job fits nowhere yet.
    assert select_candidates(m.cluster.queued_jobs, m.cluster.active_servers) == []
    m.request(UP, 0)
    assert select_candidates(m.cluster.queued_jobs, m.cluster.active_servers) == []
    m.advance_lifecycle(1)
    assert select_candidates(m.cluster.queued_jobs, m.cluster.active_servers) == []
    m.advance_lifecycle(2)
    assert select_candidates(m.cluster.queued_jobs, m.cluster.active_servers) == [waiting]


def test_capacity_and_utilisation_follow_the_active_servers():
    m = manager(slots=4, initial=2, delay=0)
    start_job(m.cluster, 1, cpu=50.0)

    assert m.cluster.cpu_utilisation() == pytest.approx(50 / 200)
    assert m.cluster.memory_utilisation() == pytest.approx(1 / 128)
    m.request(UP, 0)
    assert m.cluster.total_cpu_capacity() == 300.0
    assert m.cluster.cpu_utilisation() == pytest.approx(50 / 300)
    assert m.request(DOWN, 1).id == 3
    assert m.cluster.cpu_utilisation() == pytest.approx(50 / 200)


# --- Request validation --------------------------------------------------------


def test_maximum_counts_pending_activations():
    m = manager(slots=3, initial=2, delay=3)
    assert m.request(UP, 0) is not None
    assert len(m.cluster.active_servers) == 2
    assert m.check(UP, 1) == AT_MAXIMUM
    assert m.request(UP, 1) is None
    assert m.log.rejected_requests == 1


def test_minimum_is_enforced():
    m = manager(slots=3, initial=2, minimum=2)
    assert m.check(DOWN, 0) == AT_MINIMUM
    assert m.request(DOWN, 0) is None
    assert len(m.cluster.active_servers) == 2


def test_scale_down_conflicts_with_a_pending_activation():
    m = manager(slots=4, initial=2, minimum=1, delay=3)
    m.request(UP, 0)
    assert m.check(DOWN, 1) == ACTIVATION_PENDING
    for t in (1, 2, 3):
        m.advance_lifecycle(t)
    assert m.check(DOWN, 3) is None


def test_only_one_scaling_request_per_tick():
    m = manager(slots=4, initial=2, delay=0)
    assert m.request(UP, 0) is not None
    assert m.check(UP, 0) == DUPLICATE
    assert m.request(UP, 0) is None
    assert m.request(DOWN, 0) is None
    assert m.log.activations == 1 and m.log.rejected_requests == 2
    assert len(m.cluster.active_servers) == 3


def test_a_refused_request_also_uses_up_the_tick():
    m = manager(slots=3, initial=3, minimum=3)
    assert m.request(DOWN, 0) is None            # at minimum
    assert m.check(UP, 0) == DUPLICATE


def test_hold_is_never_refused_or_counted():
    m = manager()
    assert m.request(HOLD, 3) is None
    assert m.check(UP, 3) is None
    assert m.log.events == [] and m.log.rejected_requests == 0


def test_cooldown_boundary():
    m = manager(slots=6, initial=1, delay=0, cooldown=3)
    m.request(UP, 0)
    assert m.check(UP, 1) == COOLDOWN
    assert m.check(UP, 2) == COOLDOWN
    assert m.check(DOWN, 2) == COOLDOWN
    assert m.check(UP, 3) is None


def test_refused_requests_do_not_restart_the_cooldown():
    m = manager(slots=6, initial=1, delay=0, cooldown=3)
    m.request(UP, 0)
    m.request(UP, 2)                             # refused: cooldown
    assert m.check(UP, 3) is None


def test_decision_interval_boundary():
    m = manager(slots=6, initial=1, delay=0, interval=5)
    assert m.is_decision_tick(0) and m.is_decision_tick(5)
    for t in (1, 4, 6, 9):
        assert m.check(UP, t) == NOT_DECISION_TICK
    assert m.request(UP, 4) is None
    assert m.request(UP, 5) is not None


def test_request_needs_a_scaling_action():
    with pytest.raises(TypeError):
        manager().request(1, 0)


def test_requests_cannot_choose_another_tick_to_dodge_the_rules():
    m = manager(slots=6, initial=1, delay=0, interval=5, cooldown=10)
    m.advance_lifecycle(0)
    assert m.request(UP, 0) is not None
    with pytest.raises(RuntimeError):            # a tick past the cooldown
        m.request(UP, 10)
    m.advance_lifecycle(1)
    with pytest.raises(RuntimeError):            # an earlier tick
        m.request(UP, 0)
    assert m.log.activations == 1


def test_lifecycle_cannot_be_advanced_twice_to_shorten_startup():
    m = manager(delay=3)
    m.advance_lifecycle(0)
    m.request(UP, 0)
    with pytest.raises(RuntimeError):
        m.advance_lifecycle(0)
    m.advance_lifecycle(1)
    with pytest.raises(RuntimeError):
        m.advance_lifecycle(1)
    assert m.startup_remaining() == (0, 0, 2, 0)


def test_selection_is_deterministic_across_identical_managers():
    def history():
        m = manager(slots=6, initial=2, delay=1)
        for t in range(12):
            m.advance_lifecycle(t)
            m.request(UP if t < 6 else DOWN, t)
        return m.log.events, m.server_states()

    assert history() == history()


# --- Recording -----------------------------------------------------------------


def test_record_tick_counts_states_and_uptime():
    m = manager(slots=4, initial=2, delay=2)
    m.record_tick()
    m.request(UP, 1)
    m.record_tick()
    m.advance_lifecycle(2)
    m.record_tick()
    m.advance_lifecycle(3)
    m.record_tick()

    assert m.log.active_servers == [2, 2, 2, 3]
    assert m.log.starting_servers == [0, 1, 1, 0]
    assert m.log.uptime == {1: 4, 2: 4, 3: 1, 4: 0}
    assert m.log.active_server_ticks == 9
    assert m.log.starting_server_ticks == 2
    assert m.log.peak_active == 3


def test_mean_active_pads_with_the_final_state():
    m = manager(slots=4, initial=2, delay=0)
    m.record_tick()
    m.request(UP, 1)
    m.record_tick()
    log = m.finalise()

    assert log.final_active == 3
    assert log.mean_active_over(2) == pytest.approx(2.5)
    assert log.mean_active_over(4) == pytest.approx((2 + 3 + 3 + 3) / 4)
    with pytest.raises(ValueError):
        log.mean_active_over(0)
