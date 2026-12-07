"""Short names for the types in pyLGN's signatures.

Use them to annotate your own kernels and stimuli, for example::

    from pylgn.typing import SpatialKernelFT
"""

from typing import Any, Protocol

import numpy as np

__all__ = [
    "Kernel",
    "QuantityArray",
    "Result",
    "Scalar",
    "SpatialKernelFT",
    "SpatiotemporalKernelFT",
    "StimulusFT",
    "StimulusFunction",
    "TemporalKernelFT",
    "Values",
]

#: A plain number, taken to be in the default unit, or a quantity with its own unit.
#: Not type-checked: NumPy's types lose track of quantities (an element of
#: ``np.linspace(0, 6, 5) * pq.deg`` looks like a plain array), so a strict type would
#: reject ordinary code.
type Scalar = Any

#: An array with units, such as ``np.array([1, 2]) * pq.Hz``. Not type-checked: NumPy's
#: types drop the units in arithmetic, so no static type fits both ways it's used.
type QuantityArray = Any

#: Where a kernel or stimulus is evaluated: pyLGN passes arrays of quantities from the
#: integrator's grids, such as spatial frequencies in 1/deg. Not type-checked, so a
#: kernel you write can annotate its parameters as ``np.ndarray``, ``pq.Quantity`` or
#: whatever it needs. A stricter type here would reject those annotations.
type Values = Any

#: What a kernel or stimulus returns: usually an array, or a NumPy scalar for one value.
#: The ``Any`` lets your kernel return a plain number, and lets you use a result as an
#: array without first checking which of the two it is.
type Result = np.ndarray | Any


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
