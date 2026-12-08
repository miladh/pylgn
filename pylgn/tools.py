import numpy as np
import quantities as pq

from .typing import QuantityArray


def heaviside_nonlinearity(rates: QuantityArray) -> QuantityArray:
    """
    Set negative rates to zero.

    Parameters
    ----------
    rates : quantity array

    Returns
    -------
    quantity array
        A new array with the same units.
    """
    return rates.clip(min=0 * rates.units)


def scale_rates(
    rates: QuantityArray, target_population_rate: pq.Quantity = 60.0 * pq.Hz
) -> QuantityArray:
    """
    Scale rates so that their mean equals a target rate.

    Parameters
    ----------
    rates : quantity array
    target_population_rate : quantity scalar, optional
        The mean rate after scaling, in the same units as ``rates``.

    Returns
    -------
    quantity array
        A new array; ``rates`` is unchanged.

    Raises
    ------
    ValueError
        If the target rate is negative or its units differ from those of ``rates``.
    """
    if target_population_rate < 0.0:
        raise ValueError(
            f"target_population_rate must not be negative, not {target_population_rate}"
        )
    if not rates.units == target_population_rate.units:
        raise ValueError(
            f"rates (unit: {rates.units}) and target rate (unit: {target_population_rate.units}) must have same unit"
        )

    return rates * (target_population_rate / np.mean(rates))


def nonstationary_poisson(
    times: QuantityArray,
    rate: QuantityArray,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    Draw spike times from a Poisson process whose rate changes over time.

    Implemented by Alexander Stasik.

    Parameters
    ----------
    times : quantity array
        The times at which ``rate`` is given, in increasing order. Spikes are
        drawn from the first time to the last.
    rate : quantity array
        The rate at each time, which holds until the next time.
    rng : int or numpy.random.Generator, optional
        A seed or generator, to draw the same spikes every time. By default,
        NumPy's global random state is used, which ``np.random.seed`` sets.

    Returns
    -------
    ndarray
        The sorted spike times, as numbers in the units of ``times``.
    """
    random = _random_source(rng)
    n_exp = (rate.max() * (times.max() - times.min())).simplified
    t_events = np.sort(random.uniform(times.min(), times.max(), random.poisson(n_exp)))
    # The time step each spike falls in: times[step] <= spike < times[step + 1]
    step = np.digitize(t_events, times) - 1
    ratio = rate[step] / rate.max()
    mask = random.uniform(0.0, 1.0, len(ratio)) < ratio
    return t_events[mask]


def generate_spike_train(
    data: QuantityArray,
    times: QuantityArray,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    Draw a spike train for each neuron from its rate over time.

    Parameters
    ----------
    data : quantity array
        The rates, with shape (Nt, Nx, Ny), such as a neuron's response after
        :func:`heaviside_nonlinearity`.
    times : quantity array
        The Nt times, such as ``integrator.times``.
    rng : int or numpy.random.Generator, optional
        A seed or generator, to draw the same spikes every time. By default,
        NumPy's global random state is used, which ``np.random.seed`` sets.

    Returns
    -------
    ndarray of quantity arrays
        The spike times of each neuron, with shape (Nx, Ny).
    """
    if rng is not None:
        rng = np.random.default_rng(rng)  # one generator for all the neurons
    Nx, Ny = data.shape[1:]
    spike_trains = np.zeros([Nx, Ny], dtype=object)

    for i in range(Nx):
        for j in range(Ny):
            spikes = nonstationary_poisson(times, data[:, i, j], rng=rng)
            spike_trains[i, j] = spikes * times.units

    return spike_trains


def _random_source(rng):
    # None keeps NumPy's global random state, so np.random.seed still applies
    return np.random if rng is None else np.random.default_rng(rng)
