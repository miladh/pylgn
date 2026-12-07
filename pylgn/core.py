from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping
from inspect import getfullargspec, signature
from types import FunctionType
from typing import Any, TypedDict, TypeGuard

import numpy as np
import quantities as pq

from .kernels.spatial import create_dog_ft
from .kernels.temporal import create_biphasic_ft
from .typing import (
    Kernel,
    QuantityArray,
    Result,
    Scalar,
    SpatiotemporalKernelFT,
    StimulusFT,
    StimulusFunction,
    Values,
)

__all__ = [
    "Cortical",
    "DescriptiveNeuron",
    "Ganglion",
    "Integrator",
    "Network",
    "Neuron",
    "Relay",
    "Stimulus",
    "closure_params",
]


def _is_stimulus_ft(
    closure: StimulusFunction | StimulusFT,
) -> TypeGuard[StimulusFT]:
    """True if the stimulus takes w, kx and ky: a Fourier-transformed stimulus."""
    return all(arg in ("w", "kx", "ky") for arg in getfullargspec(closure).args)


def _is_stimulus_function(
    closure: StimulusFunction | StimulusFT,
) -> TypeGuard[StimulusFunction]:
    """True if the stimulus takes t, x and y: a stimulus in space and time."""
    return all(arg in ("t", "x", "y") for arg in getfullargspec(closure).args)


def _unpack_kernel_tuple(
    kernel: tuple[Callable[..., Result], Callable[..., Result]],
) -> SpatiotemporalKernelFT:
    """Combine a (spatial, temporal) kernel pair, in either order, into one kernel."""
    if not isinstance(kernel, tuple):
        raise TypeError(f"kernel must be a tuple, not {type(kernel).__name__}")

    # Only a parameter named exactly "w" marks the temporal kernel; a spatial
    # kernel may have other parameters, such as width
    if "w" in signature(kernel[0]).parameters:
        temporal, spatial = kernel
    else:
        spatial, temporal = kernel
    return lambda w, kx, ky: temporal(w) * spatial(kx, ky)


def closure_params(closure: Callable[..., object]) -> dict[str, Any]:
    """
    Return the parameters a kernel or stimulus was created with.

    pyLGN's ``create_*`` functions return functions that remember their
    parameters. This reads them back, including those of nested kernels.

    Parameters
    ----------
    closure : callable
        A kernel or stimulus, such as one returned by
        :func:`pylgn.kernels.spatial.create_gauss_ft`.

    Returns
    -------
    dict
        ``"type"``: the name of the function that created it, and ``"params"``:
        its parameters. Empty for callables that aren't functions, such as
        class instances.
    """
    attrs: dict[str, Any] = {}

    # Only functions have captured variables. A kernel can also be another
    # callable, such as a class instance or a functools.partial.
    if not isinstance(closure, FunctionType):
        return attrs

    # A function that captures no variables has no __closure__
    for cell_name, cell in zip(
        closure.__code__.co_freevars, closure.__closure__ or (), strict=True
    ):
        cell_contents = cell.cell_contents
        if not callable(cell_contents):
            if "params" not in attrs:
                attrs["params"] = {}
            attrs["params"][cell_name] = cell_contents
            attrs["type"] = closure.__qualname__.split(".")[0]
        else:
            attrs[cell_name] = closure_params(cell_contents)
            # A class instance or a functools.partial has no __qualname__ of its own
            name = getattr(
                cell_contents, "__qualname__", type(cell_contents).__qualname__
            )
            attrs[cell_name]["type"] = name.split(".")[0]

    return attrs


##############################################################
# Integrator class
##############################################################
class Integrator:
    """
    The grid in time and space that responses are computed on.

    The grid has ``2**nt`` time steps and ``2**nr`` by ``2**nr`` positions.
    Usually created with :meth:`Network.create_integrator`.

    Parameters
    ----------
    nt : int
        The number of time steps is ``2**nt``.
    nr : int
        The number of positions along x and along y is ``2**nr``.
    dt : quantity scalar
        The time step. A plain number is in ms.
    dr : quantity scalar
        The distance between neighbouring positions. A plain number is in deg.

    Attributes
    ----------
    Nt : int
        The number of time steps.
    Nr : int
        The number of positions along x and along y.
    dt : quantity scalar
        The time step, in ms.
    dr : quantity scalar
        The distance between neighbouring positions, in deg.
    dw : quantity scalar
        The step between temporal angular frequencies.
    dk : quantity scalar
        The step between spatial angular frequencies.
    """

    def __init__(self, nt: int, nr: int, dt: Scalar, dr: Scalar) -> None:
        self.Nt = int(2**nt)
        self.Nr = int(2**nr)
        self.dt = dt.rescale("ms") if isinstance(dt, pq.Quantity) else dt * pq.ms
        self.dr = dr.rescale("deg") if isinstance(dr, pq.Quantity) else dr * pq.deg
        self.w_s = 2 * np.pi / self.dt
        self.k_s = 2 * np.pi / self.dr
        self.dw = self.w_s / self.Nt
        self.dk = self.k_s / self.Nr

        self._t_vec: QuantityArray = np.linspace(0, self.Nt - 1, self.Nt) * self.dt
        self._r_vec: QuantityArray = (
            np.linspace(-self.Nr / 2, self.Nr / 2 - 1, self.Nr) * self.dr
        )
        self._w_vec: QuantityArray = np.fft.fftfreq(self.Nt, self.dt) * -2 * np.pi
        self._k_vec: QuantityArray = np.fft.fftfreq(self.Nr, self.dr) * 2 * np.pi

        self._fft_factor = self.dt.magnitude * self.dr.magnitude**2
        self._ifft_factor = 1.0 / self._fft_factor

    def meshgrid(self) -> tuple[QuantityArray, ...]:
        """
        Return the times and positions of the grid, ready to broadcast.

        Returns
        -------
        t, y, x : quantity arrays
            Sparse arrays that broadcast to shape (Nt, Nr, Nr).
        """
        return np.meshgrid(
            self._t_vec, self._r_vec, self._r_vec, indexing="ij", sparse=True
        )

    def freq_meshgrid(self) -> tuple[QuantityArray, ...]:
        """
        Return the angular frequencies of the grid, ready to broadcast.

        Only the ``Nr // 2 + 1`` non-negative ``kx`` are included: responses are
        real, so the rest of their Fourier transform is redundant.

        Returns
        -------
        w, ky, kx : quantity arrays
            Sparse arrays that broadcast to shape (Nt, Nr, Nr // 2 + 1).
        """
        return np.meshgrid(
            self._w_vec,
            self._k_vec,
            np.abs(self._k_vec[: int(self.Nr / 2 + 1)]),
            indexing="ij",
            sparse=True,
        )

    @property
    def times(self) -> QuantityArray:
        """The time of each step, starting at 0, in ms."""
        return self._t_vec

    @property
    def positions(self) -> QuantityArray:
        """The positions along x and along y, centred on 0, in deg."""
        return self._r_vec

    @property
    def temporal_angular_freqs(self) -> QuantityArray:
        """
        The temporal angular frequencies of the grid, in kHz (1/ms).

        In the order the FFT uses: 0, then the positive, then the negative ones.
        """
        return self._w_vec.rescale(pq.kHz)

    @property
    def temporal_freqs(self) -> QuantityArray:
        """The temporal frequencies, :attr:`temporal_angular_freqs` / 2π."""
        return self.temporal_angular_freqs / 2 / np.pi

    @property
    def spatial_angular_freqs(self) -> QuantityArray:
        """
        The spatial angular frequencies of the grid, in 1/deg.

        In the order the FFT uses: 0, then the positive, then the negative ones.
        """
        return self._k_vec

    @property
    def spatial_freqs(self) -> QuantityArray:
        """The spatial frequencies, :attr:`spatial_angular_freqs` / 2π."""
        return self.spatial_angular_freqs / 2 / np.pi

    def compute_inverse_fft(self, cube: np.ndarray) -> np.ndarray:
        """
        Transform from frequencies back to time and space.

        The inverse of :meth:`compute_fft`.

        Parameters
        ----------
        cube : ndarray
            Values on the frequency grid, with shape (Nt, Nr, Nr // 2 + 1).

        Returns
        -------
        ndarray
            Real values on the grid, with shape (Nt, Nr, Nr).
        """
        cube = np.fft.irfftn(cube)
        return np.fft.fftshift(cube, axes=(1, 2)) * self._ifft_factor

    def compute_fft(self, cube: np.ndarray) -> np.ndarray:
        """
        Transform values in time and space to frequencies.

        Scaled by ``dt * dr**2``, so it approximates the continuous Fourier
        transform that the analytical kernels and stimuli use.

        Parameters
        ----------
        cube : ndarray
            Real values on the grid, with shape (Nt, Nr, Nr).

        Returns
        -------
        ndarray
            Values on the frequency grid, with shape (Nt, Nr, Nr // 2 + 1).
        """
        cube = np.fft.rfftn(np.fft.fftshift(cube, axes=(1, 2)))
        return cube * self._fft_factor


##############################################################
# Network
##############################################################
class Network:
    """
    A network of neuron populations, the stimulus they see, and the grid.

    Build a network in four steps: create the grid with
    :meth:`create_integrator`, add neurons with the ``create_*`` methods and
    :meth:`connect` them, set a stimulus with :meth:`set_stimulus`, then
    :meth:`compute_response`.

    Parameters
    ----------
    memory_efficient : bool, optional
        Free each Fourier transform once it has been used. This includes the
        stimulus's, so call :meth:`set_stimulus` again before computing the
        response of another neuron.

    Attributes
    ----------
    neurons : list of Neuron
        The neuron populations, in the order they were created.
    stimulus : Stimulus or None
        The stimulus, set by :meth:`set_stimulus`.

    Examples
    --------
    >>> import pylgn
    >>> network = pylgn.Network()
    >>> integrator = network.create_integrator(nt=5, nr=6, dt=1, dr=0.1)
    >>> ganglion = network.create_ganglion_cell()
    >>> network.set_stimulus(pylgn.stimulus.create_fullfield_grating_ft())
    >>> network.compute_response(ganglion)
    >>> ganglion.response.shape
    (32, 64, 64)
    """

    def __init__(self, memory_efficient: bool = False) -> None:
        self.neurons: list[Neuron] = []
        self.stimulus: Stimulus | None = None
        self.memory_efficient = memory_efficient
        self._integrator: Integrator | None = None

    @property
    def integrator(self) -> Integrator:
        """
        The grid, set by :meth:`create_integrator`.

        Raises
        ------
        ValueError
            If :meth:`create_integrator` hasn't been called.
        """
        if self._integrator is None:
            raise ValueError(
                "Integrator is not set. Use network.create_integrator(nt, nr, dt, dr)."
            )
        return self._integrator

    @integrator.setter
    def integrator(self, integrator: Integrator) -> None:
        self._integrator = integrator

    def create_integrator(self, nt: int, nr: int, dt: Scalar, dr: Scalar) -> Integrator:
        """
        Create the grid in time and space that responses are computed on.

        Parameters
        ----------
        nt : int
            The number of time steps is ``2**nt``.
        nr : int
            The number of positions along x and along y is ``2**nr``.
        dt : quantity scalar
            The time step. A plain number is in ms.
        dr : quantity scalar
            The distance between neighbouring positions. A plain number is in deg.

        Returns
        -------
        Integrator
        """
        self.integrator = Integrator(nt, nr, dt, dr)
        return self.integrator

    def create_descriptive_neuron(
        self,
        background_response: Scalar = 0 / pq.s,
        kernel: Kernel | None = None,
        annotations: Mapping[str, object] | None = None,
    ) -> "DescriptiveNeuron":
        """
        Add a population of neurons described by their impulse response alone.

        Parameters
        ----------
        background_response : quantity scalar, optional
            The rate without a stimulus. A plain number is in 1/s.
        kernel : kernel
            The impulse-response function: a function of ``w``, ``kx`` and
            ``ky``, or a (spatial, temporal) pair of kernels. Required.
        annotations : dict, optional
            Extra information to store in :attr:`Neuron.annotations`.

        Returns
        -------
        DescriptiveNeuron
        """
        neuron = DescriptiveNeuron(
            background_response=background_response,
            kernel=kernel,
            annotations=annotations,
        )
        self.neurons.append(neuron)

        return neuron

    def create_ganglion_cell(
        self,
        background_response: Scalar = 0 / pq.s,
        kernel: Kernel | None = None,
        annotations: Mapping[str, object] | None = None,
    ) -> "Ganglion":
        """
        Add a population of retinal ganglion cells.

        Parameters
        ----------
        background_response : quantity scalar, optional
            The rate without a stimulus. A plain number is in 1/s.
        kernel : kernel, optional
            The impulse-response function: a function of ``w``, ``kx`` and
            ``ky``, or a (spatial, temporal) pair of kernels. By default, a
            difference of Gaussians in space and a biphasic function in time.
        annotations : dict, optional
            Extra information to store in :attr:`Neuron.annotations`.

        Returns
        -------
        Ganglion
        """
        ganglion = Ganglion(
            background_response=background_response,
            kernel=kernel,
            annotations=annotations,
        )
        self.neurons.append(ganglion)

        return ganglion

    def create_relay_cell(
        self,
        background_response: Scalar = 0 / pq.s,
        annotations: Mapping[str, object] | None = None,
    ) -> "Relay":
        """
        Add the population of relay cells. A network has at most one.

        Parameters
        ----------
        background_response : quantity scalar, optional
            The rate without a stimulus. A plain number is in 1/s.
        annotations : dict, optional
            Extra information to store in :attr:`Neuron.annotations`.

        Returns
        -------
        Relay

        Raises
        ------
        ValueError
            If the network already has relay cells.
        """
        if len([neuron for neuron in self.neurons if isinstance(neuron, Relay)]) != 0:
            raise ValueError("network already has relay cell population")

        relay = Relay(background_response, annotations=annotations)
        self.neurons.append(relay)

        return relay

    def create_cortical_cell(
        self,
        background_response: Scalar = 0 / pq.s,
        annotations: Mapping[str, object] | None = None,
    ) -> "Cortical":
        """
        Add a population of cortical cells.

        Parameters
        ----------
        background_response : quantity scalar, optional
            The rate without a stimulus. A plain number is in 1/s.
        annotations : dict, optional
            Extra information to store in :attr:`Neuron.annotations`.

        Returns
        -------
        Cortical
        """
        cortical = Cortical(background_response, annotations=annotations)
        self.neurons.append(cortical)

        return cortical

    def set_stimulus(
        self,
        closure: StimulusFunction | StimulusFT,
        compute_fft: bool | None = None,
    ) -> None:
        """
        Set the stimulus that the neurons respond to.

        Give either the stimulus's Fourier transform, a function of ``w``, ``kx``
        and ``ky``, or the stimulus itself, a function of ``t``, ``x`` and ``y``.
        A stimulus itself is transformed numerically on the grid, which works for
        any stimulus but is slower and less exact. See :mod:`pylgn.stimulus`.

        Parameters
        ----------
        closure : callable
            The stimulus or its Fourier transform.
        compute_fft : bool, optional
            Whether to transform the stimulus numerically. By default, this
            follows from the argument names of ``closure``.

        Raises
        ------
        TypeError
            If ``closure`` takes neither ``w``, ``kx`` and ``ky`` nor ``t``,
            ``x`` and ``y``.
        """
        self.stimulus = Stimulus(closure)
        closure_args = getfullargspec(closure).args

        if compute_fft is None:
            if _is_stimulus_ft(closure):
                compute_fft = False
            elif _is_stimulus_function(closure):
                compute_fft = True
            else:
                raise TypeError(
                    "The stimulus should take w, kx and ky (its Fourier transform) "
                    f"or t, x and y, not {closure_args}"
                )

        if not compute_fft:
            if not _is_stimulus_ft(closure):
                raise TypeError(
                    f"Fourier transformed stimulus closure should have w, kx, and ky as arguments, not {closure_args}"
                )
            w_vec, ky_vec, kx_vec = self.integrator.freq_meshgrid()
            self.stimulus.ft = closure(w=w_vec, kx=kx_vec, ky=ky_vec)
        else:
            if not _is_stimulus_function(closure):
                raise TypeError(
                    f"Stimulus closure should have t, x, and y as arguments, not {closure_args} for computing FFT"
                )
            t_vec, y_vec, x_vec = self.integrator.meshgrid()
            stimulus: np.ndarray = closure(t=t_vec, x=x_vec, y=y_vec)
            self.stimulus.ft = self.integrator.compute_fft(stimulus)

    def connect(
        self, source: "Neuron", target: "Neuron", kernel: Kernel, weight: float = 1.0
    ) -> None:
        """
        Connect one neuron population to another.

        Relay cells take input from ganglion and cortical cells, and cortical
        cells from one relay population.

        Parameters
        ----------
        source : Neuron
            The population that sends the input.
        target : Neuron
            The population that receives it.
        kernel : kernel
            How the input spreads in space and time: a function of ``w``, ``kx``
            and ``ky``, or a (spatial, temporal) pair of kernels in either order.
        weight : float, optional
            The strength of the connection. Negative for inhibition.

        Raises
        ------
        TypeError
            If ``target`` can't receive input from ``source``.
        """
        if isinstance(kernel, tuple):
            spatiotemporal_kernel = _unpack_kernel_tuple(kernel)
        else:
            spatiotemporal_kernel = kernel

        target.add_connection(source, spatiotemporal_kernel, weight)

    def compute_irf_ft(self, neuron: "Neuron") -> None:
        """
        Compute the Fourier transform of a neuron's impulse response.

        The result is stored in ``neuron.irf_ft``.

        Parameters
        ----------
        neuron : Neuron
        """
        neuron.irf_ft_is_computed = True
        w_vec, ky_vec, kx_vec = self.integrator.freq_meshgrid()
        neuron.irf_ft = neuron.evaluate_irf_ft(w_vec, kx_vec, ky_vec)

    def compute_response_ft(
        self, neuron: "Neuron", recompute_irf_ft: bool = False
    ) -> None:
        """
        Compute the Fourier transform of a neuron's response to the stimulus.

        The result is stored in ``neuron.response_ft``.

        Parameters
        ----------
        neuron : Neuron
        recompute_irf_ft : bool, optional
            Recompute the impulse response's transform even if it is already set.

        Raises
        ------
        ValueError
            If no stimulus is set.
        """
        if self.stimulus is None or self.stimulus.ft is None:
            raise ValueError("Stimulus is not set. Use network.set_stimulus(stimulus).")

        neuron.response_ft_is_computed = True
        if not neuron.irf_ft_is_computed or recompute_irf_ft:
            self.compute_irf_ft(neuron)

        neuron.response_ft = np.multiply(neuron.irf_ft, self.stimulus.ft)

        if neuron.background_response.magnitude != 0:
            neuron.response_ft[0, 0, 0] += (
                8
                * np.pi**3
                / self.integrator.dk.magnitude**2
                / self.integrator.dw.magnitude
                * neuron.background_response.rescale(1 / pq.s).magnitude
            )

        if self.memory_efficient:
            neuron.irf_ft_is_computed = False
            neuron.irf_ft = None
            self.stimulus.ft = None

    def compute_irf(self, neuron: "Neuron", recompute_ft: bool = False) -> None:
        """
        Compute a neuron's impulse response.

        The impulse response is the response to a flash at one point in space and
        time. The result, with shape (Nt, Nr, Nr), is stored in ``neuron.irf``.

        Parameters
        ----------
        neuron : Neuron
        recompute_ft : bool, optional
            Recompute the Fourier transform even if it is already set, for
            example after changing the network.
        """
        if not neuron.irf_ft_is_computed or recompute_ft:
            self.compute_irf_ft(neuron)

        neuron.irf = self.integrator.compute_inverse_fft(neuron.irf_ft) * neuron.unit

        if self.memory_efficient:
            neuron.irf_ft_is_computed = False
            neuron.irf_ft = None

    def compute_response(self, neuron: "Neuron", recompute_ft: bool = False) -> None:
        """
        Compute a neuron's response to the stimulus.

        The response, a rate in 1/s with shape (Nt, Nr, Nr), is stored in
        ``neuron.response``. Negative rates of cortical cells are set to zero.

        Parameters
        ----------
        neuron : Neuron
        recompute_ft : bool, optional
            Recompute the Fourier transforms even if they are already set, for
            example after changing the stimulus.

        Raises
        ------
        ValueError
            If no stimulus is set.
        """
        if not neuron.response_ft_is_computed or recompute_ft:
            self.compute_response_ft(neuron, recompute_irf_ft=True)

        neuron.response = (
            self.integrator.compute_inverse_fft(neuron.response_ft) * neuron.unit
        )

        if self.memory_efficient:
            neuron.response_ft_is_computed = False
            neuron.response_ft = None

        # NOTE half-wave rectified function for cortical cells
        if isinstance(neuron, Cortical):
            neuron.response = neuron.response.clip(min=0 * neuron.unit)

    def clear(self) -> None:
        """Remove all neurons from the network. The grid and stimulus stay."""
        self.neurons.clear()


##############################################################
# Stimulus
##############################################################
class Stimulus:
    """
    A stimulus, as set by :meth:`Network.set_stimulus`.

    Parameters
    ----------
    closure : callable
        The stimulus, a function of ``t``, ``x`` and ``y``, or its Fourier
        transform, a function of ``w``, ``kx`` and ``ky``.

    Attributes
    ----------
    closure : callable
        The stimulus, or its Fourier transform.
    ft : ndarray or None
        The Fourier transform of the stimulus on the grid.
    """

    def __init__(self, closure: StimulusFunction | StimulusFT) -> None:
        self.closure = closure
        # Set by Network.set_stimulus()
        self.ft: np.ndarray | None = None


##############################################################
# Neuron classes
##############################################################
class _Connection(TypedDict):
    """One input to a neuron, as stored by Neuron.add_connection()."""

    neuron: "Neuron"
    kernel: SpatiotemporalKernelFT
    weight: float


class Neuron(ABC):
    """
    The base class of the neuron populations.

    A neuron object is a population: one neuron at each position of the grid.
    Create populations with the ``create_*`` methods of :class:`Network`.

    Parameters
    ----------
    background_response : quantity scalar
        The rate without a stimulus. A plain number is in 1/s.
    annotations : dict or None
        Extra information to store in :attr:`annotations`.

    Attributes
    ----------
    background_response : quantity scalar
        The rate without a stimulus.
    annotations : dict
        The neuron's kernel, connections and background rate, with any extra
        information given, such as a label.
    connections : dict
        The inputs to the neuron, by the class name of their source.
    response : quantity array or None
        The response, set by :meth:`Network.compute_response`.
    response_ft : quantity array or None
        The Fourier transform of the response.
    irf : quantity array or None
        The impulse response, set by :meth:`Network.compute_irf`.
    irf_ft : quantity array or None
        The Fourier transform of the impulse response.
    """

    def __init__(
        self, background_response: Scalar, annotations: Mapping[str, object] | None
    ) -> None:
        self.unit = 1.0 / pq.s
        self.background_response = (
            background_response
            if isinstance(background_response, pq.Quantity)
            else background_response * self.unit
        )
        self.connections: defaultdict[str, list[_Connection]] = defaultdict(list)
        # Set by Network.compute_*(); None until then. Typed loosely: they're read only
        # after the *_is_computed flags say they're set, which ty can't follow
        self.response: QuantityArray = None
        self.response_ft: QuantityArray = None
        self.irf: QuantityArray = None
        self.irf_ft: QuantityArray = None

        self.irf_ft_is_computed = False
        self.response_ft_is_computed = False
        self.annotations: dict[str, Any] = {"background_response": background_response}
        self.annotations.update({"connections": defaultdict(list)})
        self.annotate(annotations or {})

    def annotate(self, annotations: Mapping[str, object]) -> None:
        """
        Add information to :attr:`annotations`, such as a label.

        Parameters
        ----------
        annotations : dict
        """
        self.annotations.update(annotations)

    def add_connection(
        self, neuron: "Neuron", kernel: SpatiotemporalKernelFT, weight: float
    ) -> None:
        """
        Add an input from another population.

        Usually called by :meth:`Network.connect`.

        Parameters
        ----------
        neuron : Neuron
            The population that sends the input.
        kernel : callable
            The connectivity kernel, a function of ``w``, ``kx`` and ``ky``.
        weight : float
            The strength of the connection.

        Raises
        ------
        TypeError
            If this population can't receive input from ``neuron``.
        """
        self._check_if_connection_is_allowed(neuron)
        connection: _Connection = {"neuron": neuron, "kernel": kernel, "weight": weight}
        self.connections[type(neuron).__name__].append(connection)

        annotation = {"kernel": closure_params(kernel), "weight": weight}
        self.annotations["connections"][type(neuron).__name__.lower()].append(
            annotation
        )

    @abstractmethod
    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        pass

    @abstractmethod
    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluate the Fourier transform of the impulse response.

        Parameters
        ----------
        w : quantity array
            Temporal angular frequencies.
        kx, ky : quantity array
            Spatial angular frequencies.

        Returns
        -------
        ndarray
        """

    @property
    def center_response(self) -> QuantityArray:
        """
        The response over time of the neuron at the centre of the grid.

        Raises
        ------
        ValueError
            If the response hasn't been computed.
        """
        if self.response is None:
            raise ValueError(
                "Response is not computed. Use network.compute_response(neuron)."
            )
        idx = int(self.response.shape[1] / 2)
        return np.real(self.response[:, idx, idx])


class DescriptiveNeuron(Neuron):
    """
    A population of neurons described by their impulse response alone.

    The response is the stimulus filtered by the kernel. These neurons can't
    receive input from other populations.

    Parameters
    ----------
    background_response : quantity scalar
        The rate without a stimulus. A plain number is in 1/s.
    kernel : kernel
        The impulse-response function: a function of ``w``, ``kx`` and ``ky``,
        or a (spatial, temporal) pair of kernels.
    annotations : dict, optional
        Extra information to store in :attr:`Neuron.annotations`.
    """

    def __init__(
        self,
        background_response: Scalar,
        kernel: Kernel | None,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(background_response, annotations)
        if kernel is None:
            raise ValueError("A descriptive neuron needs a kernel")
        self.set_kernel(kernel)

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        raise TypeError("Descriptive cells cannot receive connection")

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """Evaluate the Fourier transform of the impulse response: the kernel."""
        return self.kernel(w, kx, ky)

    def set_kernel(self, kernel: Kernel) -> None:
        """
        Set the impulse-response function.

        Parameters
        ----------
        kernel : kernel
            A function of ``w``, ``kx`` and ``ky``, or a (spatial, temporal)
            pair of kernels in either order.
        """
        if isinstance(kernel, tuple):
            self.kernel = _unpack_kernel_tuple(kernel)
        else:
            self.kernel = kernel

        self.annotations["kernel"] = closure_params(self.kernel)


class Ganglion(DescriptiveNeuron):
    """
    A population of retinal ganglion cells.

    The response is the stimulus filtered by the kernel. Ganglion cells can't
    receive input from other populations.

    Parameters
    ----------
    background_response : quantity scalar
        The rate without a stimulus. A plain number is in 1/s.
    kernel : kernel or None
        The impulse-response function: a function of ``w``, ``kx`` and ``ky``,
        or a (spatial, temporal) pair of kernels. If None, a difference of
        Gaussians in space and a biphasic function in time.
    annotations : dict, optional
        Extra information to store in :attr:`Neuron.annotations`.
    """

    def __init__(
        self,
        background_response: Scalar,
        kernel: Kernel | None,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        if kernel is None:
            kernel = (create_dog_ft(), create_biphasic_ft())
        super().__init__(background_response, kernel, annotations)

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        raise TypeError("Ganglion cells cannot receive connection")


class Relay(Neuron):
    """
    A population of relay cells in the thalamus (dLGN).

    Relay cells take input from ganglion cells, and feedback through cortical
    cells that they send input to.

    Parameters
    ----------
    background_response : quantity scalar
        The rate without a stimulus. A plain number is in 1/s.
    annotations : dict, optional
        Extra information to store in :attr:`Neuron.annotations`.
    """

    def __init__(
        self,
        background_response: Scalar,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(background_response, annotations)

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        if not isinstance(neuron, (Ganglion, Cortical)):
            raise TypeError(
                "A relay cell can only receive connections from ganglion or cortical "
                f"cells, not {type(neuron).__name__}"
            )

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluate the Fourier transform of the impulse response.

        The retinal input, divided by one minus the gain of the loop through
        cortex.
        """
        retinal_input = 0
        cortical_input = 0

        for c in self.connections["Ganglion"]:
            Krg = c["kernel"](w, kx, ky)
            Wg = c["neuron"].evaluate_irf_ft(w, kx, ky)
            w_rg = c["weight"]
            retinal_input += w_rg * Krg * Wg

        for c in self.connections["Cortical"]:
            thalamocortical_connection = c["neuron"].connections["Relay"][0]
            Kcr = thalamocortical_connection["kernel"](w, kx, ky)
            Krc = c["kernel"](w, kx, ky)
            w_rc = c["weight"]
            w_cr = thalamocortical_connection["weight"]
            cortical_input += w_rc * w_cr * Krc * Kcr

        return retinal_input / (1 - cortical_input)


class Cortical(Neuron):
    """
    A population of cortical cells.

    Cortical cells take input from one relay population, and can send feedback
    to it. Negative rates in their response are set to zero.

    Parameters
    ----------
    background_response : quantity scalar
        The rate without a stimulus. A plain number is in 1/s.
    annotations : dict, optional
        Extra information to store in :attr:`Neuron.annotations`.
    """

    def __init__(
        self,
        background_response: Scalar,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(background_response, annotations)

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluate the Fourier transform of the impulse response.

        The sum of the relay inputs, each filtered by its connection kernel.
        """
        thalamic_input = 0
        for c in self.connections["Relay"]:
            Kcr = c["kernel"](w, kx, ky)
            Rr = c["neuron"].evaluate_irf_ft(w, kx, ky)
            w_cr = c["weight"]
            thalamic_input += w_cr * Kcr * Rr

        return thalamic_input

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        if not isinstance(neuron, Relay):
            raise TypeError(
                "A cortical cell can only receive connections from relay cells, "
                f"not {type(neuron).__name__}"
            )
        if self.connections.get("Relay"):
            raise ValueError("Cortical cell already has a thalamic connection")
