from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Mapping
from inspect import getfullargspec, signature
from types import FunctionType
from typing import Any, TypedDict, TypeGuard

import numpy as np
import quantities as pq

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
    """Combines a (spatial, temporal) kernel pair, in either order, into one kernel."""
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
    Stores closure parameters in a dict

    Parameters
    ----------
    closure : function
            A closure function

    Returns
    -------
    out : dict
        Dictionary

    """
    attrs: dict[str, Any] = {}

    # Only functions have captured variables. A kernel can also be another
    # callable, such as a class instance or a functools.partial.
    if not isinstance(closure, FunctionType):
        return attrs

    # A function that captures no variables has no __closure__
    for cell_name, cell in zip(closure.__code__.co_freevars, closure.__closure__ or ()):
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
    Integrator class for fast Fourier transform calculations.

    Attributes
    ----------
    times
    positions
    temporal_angular_freqs
    spatial_angular_freqs
    Nt : int
         Number of spatial points.
    Nr : int
         Number of temporal points
    dt : quantity scalar
         Temporal resolution
    dr : quantity scalar
         Spatial resolution
    dw : quantity scalar
         Temporal frequency resolution
    dk : quantity scalar
         Spatial frequency resolution
    """

    def __init__(self, nt: int, nr: int, dt: Scalar, dr: Scalar) -> None:
        """
        Integrator constructor

        Parameters
        ----------
        nt : int
             The power to raise 2 to. Number of temporal points is 2**nt.
        nr : int
             The power to raise 2 to. Number of spatial points is 2**nr.
        dt : quantity scalar
             Temporal resolution
        dr : quantity scalar
             Spatial resolution
        """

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
        Spatiotemporal meshgrid

        Returns
        -------
        out : t_vec, y_vec, x_vec: quantity arrays
            time, x, and y values.

        """
        return np.meshgrid(
            self._t_vec, self._r_vec, self._r_vec, indexing="ij", sparse=True
        )

    def freq_meshgrid(self) -> tuple[QuantityArray, ...]:
        """
        Frequency meshgrid

        Returns
        -------
        out : w_vec, ky_vec, kx_vec: quantity arrays
            temporal and spatial frequency values.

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
        """
        Time array

        Returns
        -------
        out : quantity array
            times

        """
        return self._t_vec

    @property
    def positions(self) -> QuantityArray:
        """
        Position array

        Returns
        -------
        out : quantity array
            positions

        """
        return self._r_vec

    @property
    def temporal_angular_freqs(self) -> QuantityArray:
        """
        Temporal angular frequency array

        Returns
        -------
        out : quantity array
            temporal angular frequencies

        """
        return self._w_vec.rescale(pq.kHz)

    @property
    def temporal_freqs(self) -> QuantityArray:
        """
        Temporal frequency array

        Returns
        -------
        out : quantity array
            temporal frequencies

        """
        return self.temporal_angular_freqs / 2 / np.pi

    @property
    def spatial_angular_freqs(self) -> QuantityArray:
        """
        Spatial angular frequency array

        Returns
        -------
        out : quantity array
            spatial angular frequencies

        """
        return self._k_vec

    @property
    def spatial_freqs(self) -> QuantityArray:
        """
        Spatial frequency array

        Returns
        -------
        out : quantity array
            spatial frequencies

        """
        return self.spatial_angular_freqs / 2 / np.pi

    def compute_inverse_fft(self, cube: np.ndarray) -> np.ndarray:
        """
        Computes inverse fast Fourier transform.

        Parameters
        ----------
        cube : array_like
             input array (3-dimensional)


        Returns
        -------
        out : array_like
            transformed array

        """
        cube = np.fft.irfftn(cube)
        return np.fft.fftshift(cube, axes=(1, 2)) * self._ifft_factor

    def compute_fft(self, cube: np.ndarray) -> np.ndarray:
        """
        Computes fast Fourier transform.

        Parameters
        ----------
        cube : array_like
             input array (3-dimensional)


        Returns
        -------
        out : array_like
            transformed array

        """
        cube = np.fft.rfftn(np.fft.fftshift(cube, axes=(1, 2)))
        return cube * self._fft_factor


##############################################################
# Network
##############################################################
class Network:
    """
    Network class

    Parameters
    ----------
    memory_efficient : bool, optional
        Free each Fourier transform once it has been used. This includes the
        stimulus's, so call :meth:`set_stimulus` again before computing the
        response of another neuron.

    Attributes
    ----------
    neurons : list
         List with pylgn.Neuron objects
    integrator : pylgn.Integrator
         Integrator object
    stimulus : pylgn.Stimulus
         Stimulus object
    """

    def __init__(self, memory_efficient: bool = False) -> None:
        self.neurons: list[Neuron] = []
        self.stimulus: Stimulus | None = None
        self.memory_efficient = memory_efficient
        self._integrator: Integrator | None = None

    @property
    def integrator(self) -> Integrator:
        """The integrator, set by :meth:`create_integrator`."""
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
        Create and set integrator

        Parameters
        ----------
        nt : int
             The power to raise 2 to. Number of temporal points is 2**nt.
        nr : int
             The power to raise 2 to. Number of spatial points is 2**nr.
        dt : quantity scalar
             Temporal resolution
        dr : quantity scalar
             Spatial resolution

        Returns
        -------
        out : pylgn.Integrator
            Integrator object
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
        Create descriptive neuron

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        kernel : function
            Impulse-response function.
        annotations : dict, optional
            Dictionary with various annotations.

        Returns
        -------
        out : pylgn.DescriptiveNeuron
            Descriptive neuron object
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
        Create ganglion cell

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        kernel : function
            Impulse-response function.
        annotations : dict, optional
            Dictionary with various annotations.

        Returns
        -------
        out : pylgn.Ganglion
            Ganglion object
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
        Create relay cell

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        annotations : dict, optional
            Dictionary with various annotations.

        Returns
        -------
        out : pylgn.Relay
            Relay object
        """

        if (
            len([neuron for neuron in self.neurons if type(neuron).__name__ == "Relay"])
            != 0
        ):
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
        Create cortical cell

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        annotations : dict, optional
            Dictionary with various annotations.

        Returns
        -------
        out : pylgn.Cortical
            Cortical object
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
        Sets the stimulus.

        Parameters
        ----------
        closure : callable
            The stimulus: either its Fourier transform, a function of ``w``, ``kx``
            and ``ky``, or the stimulus itself, a function of ``t``, ``x`` and ``y``.
        compute_fft : bool, optional
            Whether to compute the Fourier transform of the stimulus numerically.
            By default, this follows from the argument names of ``closure``: True
            for ``t``, ``x`` and ``y``, False for ``w``, ``kx`` and ``ky``.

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
        Connect neurons.

        Parameters
        ----------
        source : pylgn.Neuron
            Source neuron
        target : pylgn.Neuron
            Target neuron
        kernel : function
            Connectivity kernel
        weight : float
            Connectivity weight
        """
        if isinstance(kernel, tuple):
            spatiotemporal_kernel = _unpack_kernel_tuple(kernel)
        else:
            spatiotemporal_kernel = kernel

        target.add_connection(source, spatiotemporal_kernel, weight)

    def compute_irf_ft(self, neuron: "Neuron") -> None:
        """
        Computes the Fourier transform of the
        impulse-response function of a neuron.

        Parameters
        ----------
        neuron : pylgn.Neuron
        """
        neuron.irf_ft_is_computed = True
        w_vec, ky_vec, kx_vec = self.integrator.freq_meshgrid()
        neuron.irf_ft = neuron.evaluate_irf_ft(w_vec, kx_vec, ky_vec)

    def compute_response_ft(
        self, neuron: "Neuron", recompute_irf_ft: bool = False
    ) -> None:
        """
        Computes the Fourier transform of the response of a neuron.

        Parameters
        ----------
        neuron : pylgn.Neuron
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
        Computes the impulse-response function of a neuron.

        Parameters
        ----------
        neuron : pylgn.Neuron
        recompute_ft : bool
            If True the Fourier transform is recalculated.
        """
        if not neuron.irf_ft_is_computed or recompute_ft:
            self.compute_irf_ft(neuron)

        neuron.irf = self.integrator.compute_inverse_fft(neuron.irf_ft) * neuron.unit

        if self.memory_efficient:
            neuron.irf_ft_is_computed = False
            neuron.irf_ft = None

    def compute_response(self, neuron: "Neuron", recompute_ft: bool = False) -> None:
        """
        Computes the response of a neuron.

        Parameters
        ----------
        neuron : pylgn.Neuron
        recompute_ft : bool
            If True the Fourier transform is recalculated.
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
        """
        Clears the neuron list.
        """
        del self.neurons[:]


##############################################################
# Stimulus
##############################################################
class Stimulus:
    """
    A stimulus, as set by :meth:`Network.set_stimulus`.

    Attributes
    ----------
    closure : callable
        The stimulus, or its Fourier transform
    ft : numpy.ndarray or None
        The Fourier transform of the stimulus on the integrator's grid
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
    Neuron base class.

    Attributes
    ----------
    center_response
    background_response : quantity scalar
         Background activity.
    annotations : dict
        Dictionary with various annotations on the Neuron object.
    connections : dict
        Dictionary with connected neurons including the connectivity
        kernel and weight.
    response : quantity array
         Spatiotemporal response
    response_ft : quantity array
         Fourier transformed response
    irf : quantity array
         Spatiotemporal impulse-response function
    irf_ft : quantity array
         Fourier transformed impulse-response function
    """

    def __init__(
        self, background_response: Scalar, annotations: Mapping[str, object] | None
    ) -> None:
        """
        Neuron constructor

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        annotations : dict
            Dictionary with various annotations on the Neuron object.
        """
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
        Add annotations to a Neuron object.

        Parameters
        ----------
        annotations : dict
            Dictionary containing annotations

        """
        self.annotations.update(annotations)

    def add_connection(
        self, neuron: "Neuron", kernel: SpatiotemporalKernelFT, weight: float
    ) -> None:
        """
        Add connection to another neuron.

        Parameters
        ----------
        neuron : pylgn.Neuron
             Source neuron
        kernel : functions
                Connectivity kernel
        weight : float
              Connectivity weight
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
        Evaluates the Fourier transform of
        impulse-response function
        """

    @property
    def center_response(self) -> QuantityArray:
        """
        Response of neuron in the center of grid over time

        Returns
        -------
        out : quantity array
            Response of neuron in the center of grid over time

        """
        if self.response is None:
            raise ValueError(
                "Response is not computed. Use network.compute_response(neuron)."
            )
        idx = int(self.response.shape[1] / 2)
        return np.real(self.response[:, idx, idx])


class DescriptiveNeuron(Neuron):
    def __init__(
        self,
        background_response: Scalar,
        kernel: Kernel | None,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        """
        Descriptive neuron constructor

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        kernel : function
            Impulse-response function.
        annotations : dict, optional
            Dictionary with various annotations.
        """
        Neuron.__init__(self, background_response, annotations)
        if kernel is None:
            raise ValueError("A descriptive neuron needs a kernel")
        self.set_kernel(kernel)

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        raise TypeError("Descriptive cells cannot receive connection")

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluates the Fourier transform of
        impulse-response function
        """
        return self.kernel(w, kx, ky)

    def set_kernel(self, kernel: Kernel) -> None:
        """
        Set the impulse-response function.

        Parameters
        ----------
        kernel : func or tuple
             Fourier transformed kernel/
             tuple of Fourier transformed spatial
             and temporal kernel
        """
        if isinstance(kernel, tuple):
            self.kernel = _unpack_kernel_tuple(kernel)
        else:
            self.kernel = kernel

        self.annotations["kernel"] = closure_params(self.kernel)


class Ganglion(Neuron):
    def __init__(
        self,
        background_response: Scalar,
        kernel: Kernel | None,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        """
        Ganglion constructor

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.
        kernel : function
            Impulse-response function.
        annotations : dict, optional
            Dictionary with various annotations.
        """
        from .kernels.spatial import create_dog_ft
        from .kernels.temporal import create_biphasic_ft

        Neuron.__init__(self, background_response, annotations)

        if kernel is None:
            kernel = (create_dog_ft(), create_biphasic_ft())
        self.set_kernel(kernel)

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        raise TypeError("Ganglion cells cannot receive connection")

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluates the Fourier transform of
        impulse-response function
        """
        return self.kernel(w, kx, ky)

    def set_kernel(self, kernel: Kernel) -> None:
        """
        Set the impulse-response function.

        Parameters
        ----------
        kernel : func or tuple
             Fourier transformed kernel/
             tuple of Fourier transformed spatial
             and temporal kernel
        """
        if isinstance(kernel, tuple):
            self.kernel = _unpack_kernel_tuple(kernel)
        else:
            self.kernel = kernel

        self.annotations["kernel"] = closure_params(self.kernel)


class Relay(Neuron):
    def __init__(
        self,
        background_response: Scalar,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        """
        Relay constructor

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.

        annotations : dict, optional
            Dictionary with various annotations.
        """
        Neuron.__init__(self, background_response, annotations)

    def _check_if_connection_is_allowed(self, neuron: "Neuron") -> None:
        if not isinstance(neuron, (Ganglion, Cortical)):
            raise TypeError(
                "A relay cell can only receive connections from ganglion or cortical "
                f"cells, not {type(neuron).__name__}"
            )

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluates the Fourier transform of
        impulse-response function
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
    def __init__(
        self,
        background_response: Scalar,
        annotations: Mapping[str, object] | None = None,
    ) -> None:
        """
        Cortical constructor

        Parameters
        ----------
        background_response : quantity scalar
            Background activity.

        annotations : dict, optional
            Dictionary with various annotations.
        """
        Neuron.__init__(self, background_response, annotations)

    def evaluate_irf_ft(self, w: Values, kx: Values, ky: Values) -> Result:
        """
        Evaluates the Fourier transform of
        impulse-response function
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
