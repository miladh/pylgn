from typing import Any

import numpy as np
import quantities as pq

from ._typing import Result

epsilon = 1e-12


def find_nearest(array: np.ndarray, value: float) -> Any:
    """Return the element of ``array`` closest to ``value``."""
    return array[np.abs(array - value).argmin()]


def heaviside(x: float | np.ndarray) -> np.ndarray:
    return np.where(x < 0, 0.0, 1.0)


def kronecker_delta(x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    return np.where(abs(x - y) < epsilon, 1.0, 0.0)


def first_kind_bessel(x: float | np.ndarray) -> Result:
    from scipy.special import jn

    x = x.magnitude if isinstance(x, pq.Quantity) else x
    return jn(1, x)


def confluent_hypergeometric(a: float, b: float, x: float | np.ndarray) -> Result:
    from scipy.special import hyp1f1

    x = x.magnitude if isinstance(x, pq.Quantity) else x
    return hyp1f1(a, b, x)
