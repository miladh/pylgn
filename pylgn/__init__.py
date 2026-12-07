import importlib.metadata

from pylgn.core import *

from . import kernels as kernels
from . import plot as plot
from . import stimulus as stimulus
from . import tools as tools

try:
    __version__ = importlib.metadata.version("cinpla-pylgn")
except (
    importlib.metadata.PackageNotFoundError
):  # running from a source tree that isn't installed
    __version__ = "unknown"
