from importlib import metadata as _metadata

from . import kernels as kernels
from . import plot as plot
from . import stimulus as stimulus
from . import tools as tools
from .core import (
    Cortical,
    DescriptiveNeuron,
    Ganglion,
    Integrator,
    Network,
    Neuron,
    Relay,
    Stimulus,
    closure_params,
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
    "kernels",
    "plot",
    "stimulus",
    "tools",
]

try:
    __version__ = _metadata.version("cinpla-pylgn")
except (
    _metadata.PackageNotFoundError
):  # running from a source tree that isn't installed
    __version__ = "unknown"
