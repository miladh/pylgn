"""Short names for the types in pyLGN's signatures."""

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

#: A plain number, taken to be in the default unit, or a quantity with its own unit.
#: Not type-checked: NumPy's types lose track of quantities (an element of
#: ``np.linspace(0, 6, 5) * pq.deg`` looks like a plain array), so a strict type would
#: reject ordinary code.
type Scalar = Any

#: Where a kernel or stimulus is evaluated: one value, or a list or array of values
#: or quantities
type Values = npt.ArrayLike

#: What a kernel or stimulus returns: a NumPy scalar for one value, else an array
type Result = np.ndarray | np.number


class SpatialKernelFT(Protocol):
    """Fourier transform of a spatial kernel, called with angular wavenumbers kx and ky."""

    def __call__(self, kx: Values, ky: Values) -> Result: ...


class TemporalKernelFT(Protocol):
    """Fourier transform of a temporal kernel, called with angular frequencies w."""

    def __call__(self, w: Values) -> Result: ...
