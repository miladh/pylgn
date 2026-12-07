"""
Temporal kernels, as Fourier transforms of functions of time.

Each function returns a kernel of the angular frequency ``w``. Pair it with a
spatial kernel to make a neuron's impulse-response function or a connection
kernel, such as ``(spatial.create_gauss_ft(), create_delta_ft())``.

Give times as quantities in the integrator's time unit, such as ``pq.ms``.
"""

import numpy as np
import quantities as pq

from ..typing import Scalar, TemporalKernelFT


def create_delta_ft(delay: Scalar = 0 * pq.ms) -> TemporalKernelFT:
    r"""
    Create a Dirac delta kernel: an instant response after a delay.

    .. math:: f(t) = \delta(t - \mathrm{delay})

    Parameters
    ----------
    delay : quantity scalar, optional
        When the response happens.

    Returns
    -------
    :class:`~pylgn.typing.TemporalKernelFT`
        The Fourier transform, a function of ``w``.
    """

    def evaluate(w):
        """Evaluate the delta kernel's Fourier transform at ``w``."""
        return np.exp(1j * delay * w)

    return evaluate


def create_biphasic_ft(
    phase: Scalar = 43 * pq.ms, damping: float = 0.38, delay: Scalar = 0 * pq.ms
) -> TemporalKernelFT:
    r"""
    Create a biphasic kernel: a positive phase followed by a weaker negative one.

    Each phase is half a period of a sine wave and lasts ``phase``. With
    :math:`s = t - \mathrm{delay}`, :math:`\varphi` = ``phase`` and
    :math:`\xi` = ``damping``:

    .. math::

        f(t) = \begin{cases}
            \sin(\pi s / \varphi) & 0 \le s \le \varphi \\
            \xi \sin(\pi s / \varphi) & \varphi < s \le 2 \varphi \\
            0 & \text{otherwise}
        \end{cases}

    Parameters
    ----------
    phase : quantity scalar, optional
        How long each phase lasts.
    damping : float, optional
        The size of the negative phase relative to the positive one.
    delay : quantity scalar, optional
        When the positive phase starts.

    Returns
    -------
    :class:`~pylgn.typing.TemporalKernelFT`
        The Fourier transform, a function of ``w``.
    """

    def evaluate(w):
        """Evaluate the biphasic kernel's Fourier transform at ``w``."""
        factor = np.pi * phase / (np.pi**2 - phase**2 * w**2)
        exp_term = np.exp(1j * phase * w)
        term1 = 1.0 + (1.0 - damping) * exp_term
        term2 = damping * np.exp(1j * phase * 2.0 * w)

        factor = (
            factor.magnitude if isinstance(factor, pq.Quantity) else factor
        )  # TODO: hack
        return factor * np.exp(1j * delay * w) * (term1 - term2)

    return evaluate


def create_exp_decay_ft(tau: Scalar, delay: Scalar) -> TemporalKernelFT:
    r"""
    Create an exponential decay kernel that starts after a delay.

    .. math:: f(t) = \frac{1}{\tau} e^{-(t - \mathrm{delay}) / \tau}
        \quad \text{for } t \ge \mathrm{delay}, \text{ else } 0

    Parameters
    ----------
    tau : quantity scalar
        The time constant.
    delay : quantity scalar
        When the decay starts.

    Returns
    -------
    :class:`~pylgn.typing.TemporalKernelFT`
        The Fourier transform, a function of ``w``.
    """

    def evaluate(w):
        """Evaluate the exponential decay's Fourier transform at ``w``."""
        return np.exp(1j * w * delay) / (1 - 1j * w * tau)

    return evaluate
