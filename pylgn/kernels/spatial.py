"""
Spatial kernels, as Fourier transforms of functions of x and y.

Each function returns a kernel of the angular wavenumbers ``kx`` and ``ky``. Pair
it with a temporal kernel to make a neuron's impulse-response function or a
connection kernel, such as ``(create_gauss_ft(), temporal.create_delta_ft())``.

Give lengths as quantities in the integrator's spatial unit, such as ``pq.deg``.
"""

import numpy as np
import quantities as pq

from ..typing import Scalar, SpatialKernelFT


def create_delta_ft(
    shift_x: Scalar = 0 * pq.deg, shift_y: Scalar = 0 * pq.deg
) -> SpatialKernelFT:
    r"""
    Create a Dirac delta kernel: all weight at one point.

    .. math:: f(x, y) = \delta(x - \mathrm{shift\_x})\, \delta(y - \mathrm{shift\_y})

    Parameters
    ----------
    shift_x, shift_y : quantity scalar, optional
        Where the point is.

    Returns
    -------
    :class:`~pylgn.typing.SpatialKernelFT`
        The Fourier transform, a function of ``kx`` and ``ky``.
    """

    def evaluate(kx, ky):
        """Evaluate the delta kernel's Fourier transform at ``kx`` and ``ky``."""
        return np.exp(-1j * (kx * shift_x + ky * shift_y))

    return evaluate


def create_gauss_ft(
    A: float = 1,
    a: Scalar = 0.62 * pq.deg,
    dx: Scalar = 0.0 * pq.deg,
    dy: Scalar = 0.0 * pq.deg,
) -> SpatialKernelFT:
    r"""
    Create a Gaussian kernel.

    .. math:: f(x, y) = \frac{A}{\pi a^2}
        \exp\left(-\frac{(x - dx)^2 + (y - dy)^2}{a^2}\right)

    Parameters
    ----------
    A : float, optional
        The integral of the Gaussian over x and y.
    a : quantity scalar, optional
        The width: the distance from the center at which the Gaussian falls to
        1/e of its peak.
    dx, dy : quantity scalar, optional
        Where the center is.

    Returns
    -------
    :class:`~pylgn.typing.SpatialKernelFT`
        The Fourier transform, a function of ``kx`` and ``ky``.
    """

    def evaluate(kx, ky):
        """Evaluate the Gaussian's Fourier transform at ``kx`` and ``ky``."""
        k2 = kx**2 + ky**2
        return A * np.exp(-(a**2) * k2 / 4.0) * np.exp(-1j * (kx * dx + ky * dy))

    return evaluate


def create_dog_ft(
    A: float = 1,
    a: Scalar = 0.62 * pq.deg,
    B: float = 0.85,
    b: Scalar = 1.26 * pq.deg,
    dx: Scalar = 0.0 * pq.deg,
    dy: Scalar = 0.0 * pq.deg,
) -> SpatialKernelFT:
    """
    Create a difference-of-Gaussians kernel: a center minus a wider surround.

    Both are Gaussians centered at ``(dx, dy)``, as in :func:`create_gauss_ft`.

    Parameters
    ----------
    A : float, optional
        The integral of the center Gaussian.
    a : quantity scalar, optional
        The width of the center.
    B : float, optional
        The integral of the surround Gaussian.
    b : quantity scalar, optional
        The width of the surround.
    dx, dy : quantity scalar, optional
        Where the center is.

    Returns
    -------
    :class:`~pylgn.typing.SpatialKernelFT`
        The Fourier transform, a function of ``kx`` and ``ky``.
    """
    center = create_gauss_ft(A, a, dx, dy)
    surround = create_gauss_ft(B, b, dx, dy)

    def evaluate(kx, ky):
        """Evaluate the difference of Gaussians' Fourier transform at ``kx`` and ``ky``."""
        return center(kx, ky) - surround(kx, ky)

    return evaluate
