import warnings
from collections.abc import Sequence

import numpy as np
import quantities as pq

from .helper import epsilon, first_kind_bessel, heaviside, kronecker_delta
from .typing import Scalar, StimulusFT, StimulusFunction


def _check_valid_orient(orient):
    orient = (
        orient.rescale(pq.deg) if isinstance(orient, pq.Quantity) else orient * pq.deg
    )
    if orient < 0 * pq.deg or orient > 360 * pq.deg:
        raise ValueError(f"orient must be in the range [0, 360] deg, not {orient}")


def _check_valid_spatial_freq(kx_vec, ky_vec, kx_g, ky_g):
    kx_g = kx_g if isinstance(kx_g, pq.Quantity) else kx_g * kx_vec.units
    ky_g = ky_g if isinstance(ky_g, pq.Quantity) else ky_g * ky_vec.units

    for k, k_vec in zip([kx_g, ky_g], [kx_vec, ky_vec], strict=True):
        if not np.any(abs(k_vec - k) < epsilon) and not np.any(
            abs(k_vec + k) < epsilon
        ):
            raise ValueError(
                f"required freq ({k}) doesn't exist in array. Use numerical integration instead"
            )


def _check_valid_temporal_freq(w_vec, w_g):
    w_g = w_g if isinstance(w_g, pq.Quantity) else w_g * w_vec.units

    if not np.any(abs(w_vec - w_g) < epsilon):
        raise ValueError(
            f"required freq ({w_g}) doesn't exist in array. Use numerical integration instead"
        )


def _convert_to_cartesian(angular_freq, wavenumber, orient):
    _check_valid_orient(orient)

    if angular_freq < 0:
        warnings.warn(
            "The sign of angular_freq is ignored. Use orient to set the direction.",
            stacklevel=3,
        )
    if wavenumber < 0:
        warnings.warn(
            "The sign of wavenumber is ignored. Use orient to set the direction.",
            stacklevel=3,
        )

    orient = (
        orient.rescale(pq.deg) if isinstance(orient, pq.Quantity) else orient * pq.deg
    )
    angular_freq = (
        abs(angular_freq)
        if isinstance(angular_freq, pq.Quantity)
        else abs(angular_freq) * pq.Hz
    )
    wavenumber = (
        abs(wavenumber)
        if isinstance(wavenumber, pq.Quantity)
        else abs(wavenumber) / pq.deg
    )

    if orient.rescale("deg") > 180 * pq.deg:
        angular_freq *= -1
        orient -= 180 * pq.deg

    kx = wavenumber * np.cos(orient.rescale("rad"))
    ky = wavenumber * np.sin(orient.rescale("rad"))
    return angular_freq, kx, ky


def create_fullfield_grating(
    angular_freq: Scalar = 0 * pq.Hz,
    wavenumber: Scalar = 0 / pq.deg,
    orient: Scalar = 0 * pq.deg,
    contrast: float = 1,
) -> StimulusFunction:
    """
    Create a drifting grating that fills the visual field.

    The grating is ``contrast * cos(kx * x + ky * y - w * t)``.

    The signs of ``angular_freq`` and ``wavenumber`` are ignored, with a warning:
    ``orient`` sets the direction.

    Parameters
    ----------
    angular_freq : quantity scalar, optional
        The angular frequency at which the grating drifts (Hz if a plain number).
    wavenumber : quantity scalar, optional
        The spatial angular frequency (1/deg if a plain number).
    orient : quantity scalar, optional
        The direction of drift, from 0 to 360 (deg if a plain number).
    contrast : float, optional
        The amplitude.

    Returns
    -------
    callable
        The stimulus, a function of ``t``, ``x`` and ``y``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.
    """
    w_g, kx_g, ky_g = _convert_to_cartesian(angular_freq, wavenumber, orient)

    def evaluate(t, x, y):
        """The grating at times t and positions x, y."""
        return contrast * np.cos(kx_g * x + ky_g * y - w_g * t)

    return evaluate


def create_fullfield_grating_ft(
    angular_freq: Scalar = 0 * pq.Hz,
    wavenumber: Scalar = 0 / pq.deg,
    orient: Scalar = 0 * pq.deg,
    contrast: float = 1,
) -> StimulusFT:
    """
    Create the Fourier transform of a drifting full-field grating.

    The transform is exact, but only for frequencies on the integrator's grid:
    choose them from its :attr:`~pylgn.core.Integrator.temporal_angular_freqs`
    and :attr:`~pylgn.core.Integrator.spatial_angular_freqs`.

    The signs of ``angular_freq`` and ``wavenumber`` are ignored, with a warning:
    ``orient`` sets the direction.

    Parameters
    ----------
    angular_freq : quantity scalar, optional
        The angular frequency at which the grating drifts (Hz if a plain number).
    wavenumber : quantity scalar, optional
        The spatial angular frequency (1/deg if a plain number).
    orient : quantity scalar, optional
        The direction of drift, from 0 to 360 (deg if a plain number).
    contrast : float, optional
        The amplitude.

    Returns
    -------
    callable
        The Fourier transform, a function of ``w``, ``kx`` and ``ky``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.
    """
    w_g, kx_g, ky_g = _convert_to_cartesian(angular_freq, wavenumber, orient)

    def evaluate(w, kx, ky):
        """The grating's transform at frequencies w, kx, ky."""
        _check_valid_spatial_freq(kx, ky, kx_g, ky_g)
        _check_valid_temporal_freq(w, w_g)

        dw = (
            abs(w.flatten()[1] - w.flatten()[0])
            if isinstance(w, np.ndarray) and w.ndim > 0
            else 1 * pq.Hz
        )
        dkx = (
            abs(kx.flatten()[1] - kx.flatten()[0])
            if isinstance(kx, np.ndarray) and kx.ndim > 0
            else 1 / pq.deg
        )
        dky = (
            abs(ky.flatten()[1] - ky.flatten()[0])
            if isinstance(ky, np.ndarray) and ky.ndim > 0
            else 1 / pq.deg
        )

        g_1 = (
            kronecker_delta(kx, kx_g)
            * kronecker_delta(ky, ky_g)
            * kronecker_delta(w, w_g)
        )
        g_2 = (
            kronecker_delta(kx, -kx_g)
            * kronecker_delta(ky, -ky_g)
            * kronecker_delta(w, -w_g)
        )

        return (
            4
            * np.pi**3
            * contrast
            * (g_1 + g_2)
            / dw.magnitude
            / dkx.magnitude
            / dky.magnitude
        )

    return evaluate


def create_patch_grating(
    angular_freq: Scalar = 0 * pq.Hz,
    wavenumber: Scalar = 0 / pq.deg,
    orient: Scalar = 0 * pq.deg,
    contrast: float = 1,
    patch_diameter: Scalar = 1 * pq.deg,
) -> StimulusFunction:
    """
    Create a drifting grating inside a circular patch centred on the origin.

    The signs of ``angular_freq`` and ``wavenumber`` are ignored, with a warning:
    ``orient`` sets the direction.

    Parameters
    ----------
    angular_freq : quantity scalar, optional
        The angular frequency at which the grating drifts (Hz if a plain number).
    wavenumber : quantity scalar, optional
        The spatial angular frequency (1/deg if a plain number).
    orient : quantity scalar, optional
        The direction of drift, from 0 to 360 (deg if a plain number).
    contrast : float, optional
        The amplitude.
    patch_diameter : quantity scalar, optional
        The diameter of the patch (deg if a plain number).

    Returns
    -------
    callable
        The stimulus, a function of ``t``, ``x`` and ``y``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.
    """
    w_g, kx_g, ky_g = _convert_to_cartesian(angular_freq, wavenumber, orient)
    patch_diameter = (
        patch_diameter
        if isinstance(patch_diameter, pq.Quantity)
        else patch_diameter * pq.deg
    )

    def evaluate(t, x, y):
        """The patch grating at times t and positions x, y."""
        r = np.sqrt(x**2 + y**2)
        return (
            contrast
            * np.cos(kx_g * x + ky_g * y - w_g * t)
            * (1 - heaviside(r - patch_diameter * 0.5))
        )

    return evaluate


def create_patch_grating_ft(
    angular_freq: Scalar = 0 * pq.Hz,
    wavenumber: Scalar = 0 / pq.deg,
    orient: Scalar = 0 * pq.deg,
    contrast: float = 1,
    patch_diameter: Scalar = 1 * pq.deg,
) -> StimulusFT:
    """
    Create the Fourier transform of a drifting grating in a circular patch.

    The transform needs frequencies on the integrator's grid: choose them from its
    :attr:`~pylgn.core.Integrator.temporal_angular_freqs` and
    :attr:`~pylgn.core.Integrator.spatial_angular_freqs`.

    The signs of ``angular_freq`` and ``wavenumber`` are ignored, with a warning:
    ``orient`` sets the direction.

    Parameters
    ----------
    angular_freq : quantity scalar, optional
        The angular frequency at which the grating drifts (Hz if a plain number).
    wavenumber : quantity scalar, optional
        The spatial angular frequency (1/deg if a plain number).
    orient : quantity scalar, optional
        The direction of drift, from 0 to 360 (deg if a plain number).
    contrast : float, optional
        The amplitude.
    patch_diameter : quantity scalar, optional
        The diameter of the patch (deg if a plain number).

    Returns
    -------
    callable
        The Fourier transform, a function of ``w``, ``kx`` and ``ky``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.
    """
    w_g, kx_g, ky_g = _convert_to_cartesian(angular_freq, wavenumber, orient)
    patch_diameter = (
        patch_diameter
        if isinstance(patch_diameter, pq.Quantity)
        else patch_diameter * pq.deg
    )

    def evaluate(w, kx, ky):
        """The patch grating's transform at frequencies w, kx, ky."""
        _check_valid_spatial_freq(kx, ky, kx_g, ky_g)  # TODO: is this necessary?
        _check_valid_temporal_freq(w, w_g)

        dw = (
            abs(w.flatten()[1] - w.flatten()[0])
            if isinstance(w, np.ndarray) and w.ndim > 0
            else 1 * pq.Hz
        )

        factor = contrast * np.pi**2 * patch_diameter**2 / dw / 4
        dk_1 = np.sqrt((kx - kx_g) ** 2 + (ky - ky_g) ** 2)
        dk_2 = np.sqrt((kx + kx_g) ** 2 + (ky + ky_g) ** 2)
        arg_1 = dk_1 * patch_diameter * 0.5
        arg_2 = dk_2 * patch_diameter * 0.5

        # NOTE: a runtime warning will arise since np.where evaluates the function
        # in all points, including 0, and then proper final results are selected
        with np.errstate(invalid="ignore"):
            term_1 = np.where(arg_1 == 0, 1, 2 * first_kind_bessel(arg_1) / arg_1)
            term_2 = np.where(arg_2 == 0, 1, 2 * first_kind_bessel(arg_2) / arg_2)

        return factor.magnitude * (
            term_1 * kronecker_delta(w, w_g) + term_2 * kronecker_delta(w, -w_g)
        )

    return evaluate


def create_flashing_spot(
    contrast: float = 1,
    patch_diameter: Scalar = 1 * pq.deg,
    delay: Scalar = 0 * pq.ms,
    duration: Scalar = 0 * pq.ms,
) -> StimulusFunction:
    """
    Create a spot, centred on the origin, that turns on and off once.

    Parameters
    ----------
    contrast : float, optional
        The amplitude.
    patch_diameter : quantity scalar, optional
        The diameter of the spot (deg if a plain number).
    delay : quantity scalar, optional
        When the spot turns on (ms if a plain number).
    duration : quantity scalar, optional
        How long the spot stays on (ms if a plain number).

    Returns
    -------
    callable
        The stimulus, a function of ``t``, ``x`` and ``y``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.

    Raises
    ------
    ValueError
        If ``delay`` or ``duration`` is negative.
    """
    if delay < 0:
        raise ValueError(f"delay must not be negative, not {delay}")

    if duration < 0:
        raise ValueError(f"duration must not be negative, not {duration}")

    patch_diameter = (
        patch_diameter
        if isinstance(patch_diameter, pq.Quantity)
        else patch_diameter * pq.deg
    )

    delay = delay if isinstance(delay, pq.Quantity) else delay * pq.ms
    duration = duration if isinstance(duration, pq.Quantity) else duration * pq.ms

    def evaluate(t, x, y):
        """The spot at times t and positions x, y."""
        r = np.sqrt(x**2 + y**2)

        return (
            contrast
            * (1 - heaviside(r - patch_diameter * 0.5))
            * (heaviside(t - delay) - heaviside(t - delay - duration))
        )

    return evaluate


def create_flashing_spot_ft(
    contrast: float = 1,
    patch_diameter: Scalar = 1 * pq.deg,
    delay: Scalar = 0 * pq.ms,
    duration: Scalar = 0 * pq.ms,
) -> StimulusFT:
    """
    Create the Fourier transform of a spot that turns on and off once.

    Parameters
    ----------
    contrast : float, optional
        The amplitude.
    patch_diameter : quantity scalar, optional
        The diameter of the spot (deg if a plain number).
    delay : quantity scalar, optional
        When the spot turns on (ms if a plain number).
    duration : quantity scalar, optional
        How long the spot stays on (ms if a plain number).

    Returns
    -------
    callable
        The Fourier transform, a function of ``w``, ``kx`` and ``ky``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.

    Raises
    ------
    ValueError
        If ``delay`` or ``duration`` is negative.
    """
    if delay < 0:
        raise ValueError(f"delay must not be negative, not {delay}")

    if duration < 0:
        raise ValueError(f"duration must not be negative, not {duration}")

    delay = delay if isinstance(delay, pq.Quantity) else delay * pq.ms
    duration = duration if isinstance(duration, pq.Quantity) else duration * pq.ms
    patch_diameter = (
        patch_diameter
        if isinstance(patch_diameter, pq.Quantity)
        else patch_diameter * pq.deg
    )

    def evaluate(w, kx, ky):
        """The spot's transform at frequencies w, kx, ky."""
        factor = contrast * patch_diameter.magnitude**2 * np.pi / 4
        arg = np.sqrt(kx**2 + ky**2) * patch_diameter * 0.5

        # NOTE: a runtime warning will arise since np.where evaluates the function
        # in all points, including 0, and then proper final results are selected
        with np.errstate(invalid="ignore"):
            spatial = np.where(arg == 0, 1, 2 * first_kind_bessel(arg) / arg)

        half_duration = duration.rescale(1 / w.units) / 2
        temporal = np.sinc(w * half_duration / np.pi) * np.exp(
            1j * w * (delay + half_duration).rescale(1 / w.units)
        )
        return factor * duration.magnitude * temporal * spatial

    return evaluate


def create_natural_image(
    filenames: str | Sequence[str],
    delay: Scalar = 0 * pq.ms,
    duration: Scalar | None = None,
) -> StimulusFunction:
    """
    Create a stimulus from one or more images, shown one after another.

    Each image appears after ``delay`` and stays for ``duration``, then the next
    one follows the same way. Without a ``duration``, a single image stays until
    the end. The images are converted to grayscale, resized to the integrator's
    grid and scaled to the range -1 to 1.

    Parameters
    ----------
    filenames : str or sequence of str
        The image file, or files in the order they are shown.
    delay : quantity scalar, optional
        The blank time before each image (ms if a plain number).
    duration : quantity scalar, optional
        How long each image is shown (ms if a plain number). By default, a single
        image stays until the end.

    Returns
    -------
    callable
        The stimulus, a function of ``t``, ``x`` and ``y``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.

    Raises
    ------
    ValueError
        If ``delay`` or ``duration`` is negative, or if several images have no
        ``duration``.
    """

    if isinstance(filenames, str):
        filenames = [filenames]

    if delay < 0:
        raise ValueError(f"delay must not be negative, not {delay}")

    if duration is not None and duration < 0:
        raise ValueError(f"duration must not be negative, not {duration}")

    delay = delay if isinstance(delay, pq.Quantity) else delay * pq.ms

    # When each image turns on and off
    if duration is None:
        if len(filenames) > 1:
            raise ValueError("Several images need a duration to follow each other")
        windows = [(delay, np.inf * pq.ms)]
    else:
        duration = duration if isinstance(duration, pq.Quantity) else duration * pq.ms
        period = delay + duration
        windows = [
            (delay + i * period, (i + 1) * period) for i in range(len(filenames))
        ]

    def evaluate(t, x, y):
        """The images at times t and positions x, y."""
        # TODO: fix normalization
        from PIL import Image

        Nt = t.shape[0]
        Nx = x.shape[2]
        Ny = y.shape[1]
        stim = np.zeros([Nt, Nx, Ny])

        for filename, (t_start, t_stop) in zip(filenames, windows, strict=True):
            with Image.open(filename) as image:
                im = image.convert("L").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            stim += np.array(im.resize((Ny, Nx))) * (
                heaviside(t - t_start) - heaviside(t - t_stop)
            )

        if stim.max() - stim.min() != 0:
            stim = 2 * ((stim - stim.min()) / (stim.max() - stim.min())) - 1
        return stim

    return evaluate


def create_natural_movie(filename: str) -> StimulusFunction:
    """
    Create a stimulus from a GIF movie.

    Each frame lasts as long as the GIF says, or 30 ms if it doesn't say. The
    frames are converted to grayscale, resized to the integrator's grid and scaled
    to the range -1 to 1.

    Parameters
    ----------
    filename : str
        The GIF file.

    Returns
    -------
    callable
        The stimulus, a function of ``t``, ``x`` and ``y``. Pass it to
        :meth:`Network.set_stimulus() <pylgn.core.Network.set_stimulus>`.

    Raises
    ------
    ValueError
        If the file isn't a ``.gif``.
    """
    if not filename.endswith(".gif"):
        raise ValueError(f"The movie must be a .gif file, not {filename}")

    def evaluate(t, x, y):
        """The movie at times t and positions x, y."""
        from PIL import Image

        Nt = t.shape[0]
        Nx = x.shape[2]
        Ny = y.shape[1]

        stim = np.zeros([Nt, Ny, Nx])
        with Image.open(filename) as im:
            duration = (im.info.get("duration") or 30) * pq.ms
            n_frames = getattr(im, "n_frames", 1)
            # The frame on screen at each time step
            shown = (t.flatten().rescale("ms") / duration).magnitude.astype(int)
            frame = None
            for i, index in enumerate(shown):
                if index >= n_frames:
                    break  # the movie has ended; the rest stays blank
                if i == 0 or index != shown[i - 1]:
                    im.seek(index)
                    frame = _scaled_frame(im, Nx, Ny)
                stim[i, :, :] = frame

        return stim

    return evaluate


def _scaled_frame(image, Nx, Ny):
    """The current frame in grayscale, resized and scaled to -1 to 1."""
    from PIL import Image

    frame = np.array(
        image.convert("L").transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((Ny, Nx)),
        dtype=float,
    )
    low, high = frame.min(), frame.max()
    if high == low:
        return np.zeros_like(frame)  # no contrast
    return 2 * (frame - low) / (high - low) - 1
