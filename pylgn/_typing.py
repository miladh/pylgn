"""Short names for the types in pyLGN's signatures."""

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

#: A plain number, taken to be in the default unit, or a quantity with its own unit.
#: Not type-checked: NumPy's types lose track of quantities (an element of
#: ``np.linspace(0, 6, 5) * pq.deg`` looks like a plain array), so a strict type would
#: reject ordinary code.
type Scalar = Any

#: An array with units, such as ``np.array([1, 2]) * pq.Hz``. Not type-checked: NumPy's
#: types drop the units in arithmetic, so no static type fits both ways it's used.
type QuantityArray = Any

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


class StimulusFunction(Protocol):
    """A stimulus, called with times t and positions x and y."""

    def __call__(self, t: Values, x: Values, y: Values) -> Result: ...


class StimulusFT(Protocol):
    """Fourier transform of a stimulus, called with angular frequencies w and
    angular wavenumbers kx and ky."""

    def __call__(self, w: Values, kx: Values, ky: Values) -> Result: ...


class SpatiotemporalKernelFT(Protocol):
    """Fourier transform of a spatiotemporal kernel, called with angular frequencies w
    and angular wavenumbers kx and ky."""

    def __call__(self, w: Values, kx: Values, ky: Values) -> Result: ...


#: A kernel: a spatiotemporal kernel, or a spatial and a temporal kernel as a pair,
#: in either order
type Kernel = (
    SpatiotemporalKernelFT
    | tuple[SpatialKernelFT, TemporalKernelFT]
    | tuple[TemporalKernelFT, SpatialKernelFT]
)
