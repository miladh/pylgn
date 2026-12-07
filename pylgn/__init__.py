from importlib import metadata as _metadata

from pylgn.core import *

from . import kernels as kernels
from . import plot as plot
from . import stimulus as stimulus
from . import tools as tools

try:
    __version__ = _metadata.version("cinpla-pylgn")
except (
    _metadata.PackageNotFoundError
):  # running from a source tree that isn't installed
    __version__ = "unknown"
