"""
Types for annotating your own kernels and stimuli.

For example, a type checker can check that a kernel has the right signature::

    from pylgn.typing import SpatialKernelFT

    def create_my_kernel() -> SpatialKernelFT: ...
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

#: A quantity, such as ``0.62 * pq.deg``. Functions that also take a plain number
#: say which unit they assume. Not type-checked: NumPy's types lose track of
#: quantities (an element of ``np.linspace(0, 6, 5) * pq.deg`` looks like a plain
#: array), so a strict type would reject ordinary code.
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
    """The Fourier transform of a spatial kernel: a function of the angular
    wavenumbers ``kx`` and ``ky``."""

    def __call__(self, kx: Values, ky: Values) -> Result: ...


class TemporalKernelFT(Protocol):
    """The Fourier transform of a temporal kernel: a function of the angular
    frequency ``w``."""

    def __call__(self, w: Values) -> Result: ...


class StimulusFunction(Protocol):
    """A stimulus: a function of the time ``t`` and the position ``x``, ``y``."""

    def __call__(self, t: Values, x: Values, y: Values) -> Result: ...


class StimulusFT(Protocol):
    """The Fourier transform of a stimulus: a function of the angular frequency
    ``w`` and the angular wavenumbers ``kx`` and ``ky``."""

    def __call__(self, w: Values, kx: Values, ky: Values) -> Result: ...


class SpatiotemporalKernelFT(Protocol):
    """The Fourier transform of a spatiotemporal kernel: a function of the angular
    frequency ``w`` and the angular wavenumbers ``kx`` and ``ky``."""

    def __call__(self, w: Values, kx: Values, ky: Values) -> Result: ...


#: A kernel: a spatiotemporal kernel, or a pair of a spatial and a temporal kernel,
#: in either order
type Kernel = (
    SpatiotemporalKernelFT
    | tuple[SpatialKernelFT, TemporalKernelFT]
    | tuple[TemporalKernelFT, SpatialKernelFT]
)
