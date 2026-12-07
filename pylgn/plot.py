from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import quantities as pq
from matplotlib import animation, colors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.typing import ColorType, LineStyleType

from .typing import QuantityArray


class MidpointNormalize(colors.Normalize):
    """
    https://matplotlib.org/stable/users/explain/colors/colormapnorms.html
    """

    def __init__(
        self,
        vmin: float | None = None,
        vmax: float | None = None,
        midpoint: float | None = None,
        clip: bool = False,
    ) -> None:
        self.midpoint = midpoint
        colors.Normalize.__init__(self, vmin, vmax, clip)

    def __call__(self, value, clip=None):
        if self.vmin is None or self.vmax is None or self.midpoint is None:
            raise ValueError("MidpointNormalize needs vmin, vmax and midpoint")
        x, y = [self.vmin, self.midpoint, self.vmax], [0, 0.5, 1]
        return np.ma.masked_array(np.interp(value, x, y))


def raster_plot(
    data: npt.ArrayLike | Sequence[npt.ArrayLike],
    xlabel: str = "Time",
    ylabel: str = "Neuron",
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    lineoffsets: float | Sequence[float] = 1,
    linelengths: float | Sequence[float] = 0.5,
    linewidths: float | Sequence[float] | None = None,
    colors: ColorType | Sequence[ColorType] | None = None,
    linestyles: LineStyleType | Sequence[LineStyleType] = "solid",
) -> tuple[Figure, Axes]:
    """
    Raster plot

    Parameters
    ----------
    data : list or ndarray
        list/array of spike trains for individual locations.
        Each row corresponds to a location.

    xlabel : str, optional

    ylabel : str, optional

    orientation : {'horizontal', 'vertical'}, optional

    lineoffsets :  scalar or sequence of scalars, optional

    linelengths : scalar or sequence of scalars, optional

    linewidths : scalar, scalar sequence or None, optional

    colors : color, sequence of colors or None, optional

    linestyles : str or tuple or a sequence of such values, optional

    """
    fig, ax = plt.subplots()
    ax.eventplot(
        data,
        colors=colors,
        lineoffsets=lineoffsets,
        linelengths=linelengths,
        orientation=orientation,
        linewidths=linewidths,
        linestyles=linestyles,
    )
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    plt.show()

    return fig, ax


def animate_cube(
    cube: np.ndarray,
    title: str | None = None,
    dt: pq.Quantity | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "RdBu_r",
    save_anim: bool = False,
    filename: str = "anim.mp4",
    writer: str = "ffmpeg",
) -> animation.FuncAnimation:
    """
    Animates 3d array

    Parameters
    ----------
    cube : quantity array/array_like
        input array (Nt x Nx x Ny)

    title : str, optional

    dt : quantity scalar, optional, default: None

    vmin : quantity scalar/float, optional, default: cube.min()

    vmax : quantity scalar/float, optional, default: cube.max()

    cmap : str, optional, default: "RdBu_r"

    save_anim : bool, optional, default: False

    filename : str, optional, default: "anim.mp4"

    writer : str, optional, default: "ffmpeg"

    """
    fig = plt.figure()
    vmin = cube.min() if vmin is None else vmin
    vmax = cube.max() if vmax is None else vmax
    plt.title("") if title is None else plt.title(title)

    def init():
        im.set_data(cube[0, :, :])
        ttl.set_text("")
        return im, ttl

    def animate(j):
        im.set_data(cube[j, :, :])
        ttl.set_text("Frame = " + str(j)) if dt is None else ttl.set_text(
            f"Time = {round(j * dt.magnitude, 2)} {dt.dimensionality}"
        )
        return im, ttl

    ttl = plt.suptitle("")
    im = plt.imshow(
        cube[0, :, :],
        animated=True,
        origin="lower",
        cmap=cmap,
        norm=MidpointNormalize(vmin=vmin, vmax=vmax, midpoint=0.0),
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.9)

    anim = animation.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=cube.shape[0],
        interval=50,
        repeat=True,
        repeat_delay=1000,
    )

    plt.colorbar()
    if save_anim:
        anim.save(filename, writer=writer)
    plt.show()

    return anim


def animate_spike_activity(
    data: np.ndarray,
    times: QuantityArray,
    positions: QuantityArray,
    title: str | None = None,
    marker: str = "o",
    marker_size: float = 10,
    marker_color: ColorType = "C0",
    save_anim: bool = False,
    filename: str = "anim.mp4",
    writer: str = "ffmpeg",
) -> animation.FuncAnimation:
    """
    Animates spike activity

    Parameters
    ----------
    data : array_like
        input array (Nx x Ny x N_spikes)

    times : quantity array

    positions : quantity array

    title : str, optional

    marker : MarkerStyle, optional, default: 'o'
        marker style

    marker_size : float, optional, default: 10
        marker size

    marker_color : color, sequence, or sequence of color, optional, default: 'C0'
        marker color

    save_anim : bool, optional, default: False

    filename : str, optional, default: "anim.mp4"

    writer : str, optional, default: "ffmpeg"

    """
    fig, ax = plt.subplots(1)
    ax.set_xlabel("x (deg)")
    ax.set_ylabel("y (deg)")
    plt.title("") if title is None else plt.title(title)

    Nx, Ny = data.shape
    cube = np.zeros([times.shape[0], Nx, Ny])

    x, y = np.meshgrid(positions, positions)
    dt = times[1] - times[0]

    for m in range(Nx):
        for n in range(Ny):
            ids = np.round(data[m, n][:] / dt).astype(int).magnitude
            for i in ids:
                cube[i, m, n] = marker_size

    def init():
        scat.set_sizes(cube[0, :, :].flatten())
        ttl.set_text("")
        return scat, ttl

    def animate(j):
        scat.set_sizes(cube[j, :, :].flatten())
        ttl.set_text(f"Time = {round(j * dt.magnitude, 2)} {dt.dimensionality}")
        return scat, ttl

    ttl = plt.suptitle("")
    scat = plt.scatter(x=x, y=y, s=cube[0, :, :], marker=marker, c=marker_color)

    anim = animation.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=cube.shape[0],
        interval=100,
        repeat=True,
        repeat_delay=1000,
    )

    if save_anim:
        anim.save(filename, writer=writer)
    plt.show()

    return anim
