from importlib import import_module as _import_module
from importlib import metadata as _metadata
from typing import TYPE_CHECKING

from . import kernels as kernels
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

if TYPE_CHECKING:
    from . import plot as plot
else:
    # pylgn.plot needs matplotlib, which is slow to import, so it's imported
    # the first time it's used. Type checkers see the import above instead, so
    # they still catch a misspelled name in pylgn.

    def __getattr__(name):
        if name == "plot":
            return _import_module(".plot", __name__)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __dir__():
        return sorted({*globals(), "plot"})


try:
    __version__ = _metadata.version("cinpla-pylgn")
except (
    _metadata.PackageNotFoundError
):  # running from a source tree that isn't installed
    __version__ = "unknown"
