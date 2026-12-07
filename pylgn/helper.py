"""Math helpers for the kernels and stimuli."""

from typing import Any

import numpy as np
import quantities as pq

from .typing import Result, Scalar

#: Tolerance for treating two floats as equal
epsilon = 1e-12


def find_nearest(array: np.ndarray, value: float) -> Any:
    """Return the element of ``array`` closest to ``value``."""
    return array[np.abs(array - value).argmin()]


def heaviside(x: float | np.ndarray) -> np.ndarray:
    """Return 1 where ``x >= 0`` and 0 where ``x < 0``."""
    return np.where(x < 0, 0.0, 1.0)


def kronecker_delta(x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    """Return 1 where ``x`` equals ``y``, within ``epsilon``, and 0 elsewhere."""
    return np.where(abs(x - y) < epsilon, 1.0, 0.0)


def first_kind_bessel(x: float | np.ndarray) -> Result:
    """Evaluate the Bessel function of the first kind of order 1, J1(x).

    A quantity is evaluated at its magnitude.
    """
    from scipy.special import jn

    x = x.magnitude if isinstance(x, pq.Quantity) else x
    return jn(1, x)


def confluent_hypergeometric(a: float, b: float, x: float | np.ndarray) -> Result:
    """Evaluate the confluent hypergeometric function 1F1(a; b; x).

    A quantity is evaluated at its magnitude.
    """
    from scipy.special import hyp1f1

    x = x.magnitude if isinstance(x, pq.Quantity) else x
    return hyp1f1(a, b, x)


def in_grid_units(value: Scalar, unit: pq.Quantity, grid: Any) -> Any:
    """
    Express a kernel parameter in the units that ``grid`` is the inverse of.

    Then the parameter times the grid is a plain number, whatever units each was
    given in. A plain-number ``value`` is taken to be in ``unit``. If ``grid`` has
    no units, ``value`` is returned as it is.
    """
    if not isinstance(grid, pq.Quantity):
        return value
    if not isinstance(value, pq.Quantity):
        value = value * unit
    return value.rescale(1 / grid.units)
