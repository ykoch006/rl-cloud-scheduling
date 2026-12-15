import pytest

from env.energy import SYNTHETIC_TOU_PRICE, EnergyMeter, EnergyModel, TimeOfUsePrice
from env.job import Job
from env.server import Server, ServerState


def server(state=ServerState.ACTIVE, cpu_used=0.0):
    s = Server(id=1, cpu_capacity=100.0, memory_capacity=64.0)
    if cpu_used:
        s.allocate(Job(id=1, arrival_time=0, duration=5, cpu_required=cpu_used,
                       memory_required=1.0))
    s.state = state
    return s


def test_defaults_are_the_provisional_power_values():
    model = EnergyModel()
    assert (model.idle_power, model.peak_power, model.inactive_power) == (0.6, 1.0, 0.0)


@pytest.mark.parametrize("state, cpu_used, expected", [
    (ServerState.INACTIVE, 0.0, 0.0),
    (ServerState.STARTING, 0.0, 0.5),
    (ServerState.ACTIVE, 0.0, 0.6),             # idle
    (ServerState.ACTIVE, 25.0, 0.7),            # 0.6 + 0.4 x 0.25
    (ServerState.ACTIVE, 100.0, 1.0),           # fully reserved
])
def test_power_of_each_lifecycle_state(state, cpu_used, expected):
    model = EnergyModel(starting_power=0.5)
    assert model.server_power(server(state, cpu_used)) == pytest.approx(expected)


@pytest.mark.parametrize("kwargs", [
    {"idle_power": -0.1}, {"peak_power": 0.5}, {"starting_power": float("nan")},
    {"inactive_power": True},
])
def test_invalid_energy_models_are_rejected(kwargs):
    with pytest.raises(ValueError):
        EnergyModel(**kwargs)


def test_time_of_use_price_repeats_every_period():
    price = TimeOfUsePrice(period=4, peak_start=2, peak_length=2, peak_factor=3.0)
    assert [price(t) for t in range(9)] == [1, 1, 3, 3, 1, 1, 3, 3, 1]
    assert [SYNTHETIC_TOU_PRICE(t) for t in (0, 99, 100, 199, 200)] == [1, 1, 2, 2, 1]


@pytest.mark.parametrize("kwargs", [
    {"period": 0}, {"peak_start": 3, "peak_length": 2}, {"peak_factor": -1.0}, {"period": 4.0},
])
def test_invalid_price_schedules_are_rejected(kwargs):
    values = {"period": 4, "peak_start": 0, "peak_length": 2, "peak_factor": 2.0, **kwargs}
    with pytest.raises(ValueError):
        TimeOfUsePrice(**values)


def test_meter_sums_every_slot_and_keeps_energy_and_cost_separate():
    meter = EnergyMeter(EnergyModel(starting_power=0.5), horizon=2,
                        price=TimeOfUsePrice(period=2, peak_start=1, peak_length=1,
                                             peak_factor=2.0))
    slots = [server(cpu_used=50.0), server(ServerState.STARTING), server(ServerState.INACTIVE)]

    assert meter.record(slots, 0) == pytest.approx(0.8 + 0.5)
    meter.record(slots, 1)

    assert meter.energy == pytest.approx([1.3, 1.3])
    assert meter.cost == pytest.approx([1.3, 2.6])
    assert meter.startup_energy == pytest.approx(1.0)
    assert meter.run_energy == pytest.approx(2.6)
    assert meter.run_cost == pytest.approx(3.9)


def test_flat_price_makes_cost_equal_energy():
    meter = EnergyMeter(EnergyModel(), horizon=1)
    meter.record([server(cpu_used=30.0)], 0)
    assert meter.cost == meter.energy


def test_each_tick_is_charged_exactly_once_and_in_order():
    meter = EnergyMeter(EnergyModel(), horizon=3)
    meter.record([server()], 0)
    with pytest.raises(RuntimeError):
        meter.record([server()], 0)
    with pytest.raises(RuntimeError):
        meter.record([server()], 2)
    assert len(meter.energy) == 1


def test_horizon_and_drain_windows():
    meter = EnergyMeter(EnergyModel(), horizon=2)
    for t, used in enumerate([100.0, 50.0, 0.0]):
        meter.record([server(cpu_used=used)], t)
    meter.finalise([server()])

    assert meter.horizon_energy == pytest.approx(1.0 + 0.8)
    assert meter.drain_energy == pytest.approx(0.6)
    assert meter.run_energy == pytest.approx(meter.horizon_energy + meter.drain_energy)


def test_early_finish_pads_the_horizon_with_the_final_power():
    meter = EnergyMeter(EnergyModel(), horizon=5,
                        price=TimeOfUsePrice(period=5, peak_start=4, peak_length=1,
                                             peak_factor=10.0))
    meter.record([server(cpu_used=50.0), server(ServerState.INACTIVE)], 0)
    meter.finalise([server(), server(ServerState.INACTIVE)])

    assert meter.run_energy == pytest.approx(0.8)
    assert meter.drain_energy == 0
    assert meter.horizon_energy == pytest.approx(0.8 + 4 * 0.6)
    assert meter.horizon_cost == pytest.approx(0.8 + 3 * 0.6 + 10 * 0.6)


def test_padding_needs_the_final_state():
    meter = EnergyMeter(EnergyModel(), horizon=3)
    with pytest.raises(RuntimeError, match="finalise"):
        meter.horizon_energy


def test_energy_per_job_is_undefined_without_completed_jobs():
    meter = EnergyMeter(EnergyModel(), horizon=1)
    meter.record([server()], 0)
    assert meter.energy_per_job(0) is None
    assert meter.energy_per_job(2) == pytest.approx(0.3)


def test_negative_horizon_is_rejected():
    with pytest.raises(ValueError):
        EnergyMeter(EnergyModel(), horizon=-1)
