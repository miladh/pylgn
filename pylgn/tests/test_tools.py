import numpy as np
import pytest
import quantities as pq

from pylgn.tools import (
    generate_spike_train,
    heaviside_nonlinearity,
    nonstationary_poisson,
    scale_rates,
)


def test_heaviside_nonlinearity():
    rates = np.array([0, 1, 2, 3, 4.5]) * pq.Hz
    assert (heaviside_nonlinearity(rates) == rates).all()

    rates = np.array([0, -1, -22, -3.1, 1]) * pq.Hz
    assert (heaviside_nonlinearity(rates) == np.array([0, 0, 0, 0, 1]) * pq.Hz).all()

    rates = np.array([0, 1, 2, 3, 4.5])
    with pytest.raises(AttributeError):
        heaviside_nonlinearity(rates)

    rates = np.array([0, 1, 2, 3, 4.5]) * pq.s
    rates_nonlinear = heaviside_nonlinearity(rates)
    assert (rates_nonlinear == rates).all()
    assert rates_nonlinear.units == pq.s


def test_scale_rates():
    rates = np.array([0, 1, 2, 3, 4]) * pq.Hz
    scaled_rates = scale_rates(rates, 10 * pq.Hz)
    assert (5.0 * np.array([0, 1, 2, 3, 4]) * pq.Hz == scaled_rates).all()
    assert (rates == np.array([0, 1, 2, 3, 4]) * pq.Hz).all()

    scaled_rates = scale_rates(rates, 1 * pq.Hz)
    assert (0.5 * np.array([0, 1, 2, 3, 4]) * pq.Hz == scaled_rates).all()

    with pytest.raises(ValueError, match="same unit"):
        scale_rates(rates, 15 * pq.s)

    scaled_rates = scale_rates(rates, 15 / pq.s)
    assert (7.5 * np.array([0, 1, 2, 3, 4]) * pq.Hz == scaled_rates).all()

    scaled_rates = scale_rates(rates)
    assert (30 * np.array([0, 1, 2, 3, 4]) * pq.Hz == scaled_rates).all()

    with pytest.raises(ValueError, match="target_population_rate must not be negative"):
        scale_rates(rates, -15 * pq.Hz)


def test_nonstationary_poisson_follows_the_rate():
    times = np.arange(1000) * pq.ms
    rate = np.where(times < 500 * pq.ms, 100.0, 0.0) * pq.Hz

    spikes = nonstationary_poisson(times, rate)

    # About 50 spikes are expected, all while the rate is above zero
    assert 20 < len(spikes) < 80
    assert (np.diff(spikes) >= 0).all()
    assert (spikes >= 0).all()
    assert (spikes < 500).all()


def test_nonstationary_poisson_uses_the_rate_of_each_time_step():
    # Each rate holds until the next time, so nothing fires before 5 ms
    times = np.arange(10) * pq.ms
    rate = np.where(times >= 5 * pq.ms, 5000.0, 0.0) * pq.Hz

    spikes = np.concatenate(
        [nonstationary_poisson(times, rate, rng=s) for s in range(20)]
    )

    assert len(spikes) > 0
    assert (spikes >= 5).all()


def test_generate_spike_train_gives_one_train_per_neuron():
    times = np.arange(200) * pq.ms
    # Only the first neuron fires
    rates = np.zeros((200, 2, 3))
    rates[:, 0, 0] = 200
    rates = rates * pq.Hz

    spike_trains = generate_spike_train(rates, times)

    assert spike_trains.shape == (2, 3)
    assert spike_trains[0, 0].units == pq.ms
    assert len(spike_trains[0, 0]) > 0
    assert all(len(train) == 0 for train in spike_trains.flatten()[1:])


@pytest.mark.parametrize(
    "make_rng", [lambda: 7, lambda: np.random.default_rng(7)], ids=["seed", "generator"]
)
def test_spike_trains_repeat_with_the_same_rng(make_rng):
    times = np.arange(100) * pq.ms
    rates = np.full((100, 2, 2), 100.0) * pq.Hz

    first = generate_spike_train(rates, times, rng=make_rng())
    second = generate_spike_train(rates, times, rng=make_rng())

    for a, b in zip(first.flatten(), second.flatten(), strict=True):
        assert (a == b).all()


def test_spike_trains_follow_numpys_global_seed_by_default():
    times = np.arange(100) * pq.ms
    rate = np.full(100, 100.0) * pq.Hz

    # The legacy global seed is what this test is about
    np.random.seed(3)  # noqa: NPY002
    first = nonstationary_poisson(times, rate)
    np.random.seed(3)  # noqa: NPY002
    second = nonstationary_poisson(times, rate)

    assert (first == second).all()
