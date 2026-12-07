import importlib.metadata

from pylgn.core import *
from . import kernels
from . import stimulus
from . import plot
from . import tools


try:
    __version__ = importlib.metadata.version("pylgn")
except importlib.metadata.PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "unknown"
