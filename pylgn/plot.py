from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import quantities as pq
from matplotlib import animation, colors
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from matplotlib.typing import ColorType, LineStyleType

from .typing import QuantityArray


class MidpointNormalize(colors.Normalize):
    """
    Map ``vmin``, ``midpoint`` and ``vmax`` to 0, 0.5 and 1, linearly in between.

    Matplotlib's recipe for a norm with two linear ranges:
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
        super().__init__(vmin, vmax, clip)

    def __call__(self, value, clip=None):
        x, y = self._points()
        # Values outside vmin to vmax map outside 0 to 1, so a colour bar leaves
        # out their ticks instead of piling them up at its ends
        return np.ma.masked_array(np.interp(value, x, y, left=-np.inf, right=np.inf))

    def inverse(self, value):
        x, y = self._points()
        return np.interp(value, y, x, left=-np.inf, right=np.inf)

    def _points(self) -> tuple[list[float], list[float]]:
        if self.vmin is None or self.vmax is None or self.midpoint is None:
            raise ValueError("MidpointNormalize needs vmin, vmax and midpoint")
        return [self.vmin, self.midpoint, self.vmax], [0, 0.5, 1]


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
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """
    Plot spike trains as a raster, one row per train.

    Call ``plt.show()`` to display the plot.

    Parameters
    ----------
    data : sequence of array_like
        The spike times of each train. The trains may differ in length.
    xlabel, ylabel : str, optional
        Axis labels.
    orientation, lineoffsets, linelengths, linewidths, colors, linestyles : optional
        Passed to :meth:`matplotlib.axes.Axes.eventplot`.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on. By default, a new figure is created.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """
    fig, ax = _figure_and_axes(ax)
    ax.eventplot(
        data,
        colors=colors,
        lineoffsets=lineoffsets,
        linelengths=linelengths,
        orientation=orientation,
        linewidths=linewidths,
        linestyles=linestyles,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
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
    ax: Axes | None = None,
) -> animation.FuncAnimation:
    """
    Animate a response over time, one frame per time step.

    Keep the returned animation in a variable until it has been shown with
    ``plt.show()`` or saved: matplotlib stops an animation that is deleted.

    Parameters
    ----------
    cube : array_like
        The values to show, with shape (Nt, Nx, Ny), such as ``neuron.response``.
    title : str, optional
        The title above the animation.
    dt : quantity scalar, optional
        The time step. If given, each frame is labelled with its time;
        otherwise with its frame number.
    vmin, vmax : float, optional
        The range of the color scale. By default, the range of ``cube``.
        Zero is always in the middle of the color map.
    cmap : str, optional
        The matplotlib color map.
    save_anim : bool, optional
        Also save the animation to ``filename``, using ``writer``.
    filename : str, optional
        The file to save to.
    writer : str, optional
        The matplotlib animation writer, such as ``"ffmpeg"`` or ``"pillow"``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on. By default, a new figure is created.

    Returns
    -------
    matplotlib.animation.FuncAnimation
    """
    fig, ax = _figure_and_axes(ax)
    vmin = cube.min() if vmin is None else vmin
    vmax = cube.max() if vmax is None else vmax
    ax.set_title("" if title is None else title)
    label = fig.suptitle("")
    image = ax.imshow(
        cube[0, :, :],
        animated=True,
        origin="lower",
        cmap=cmap,
        norm=MidpointNormalize(vmin=vmin, vmax=vmax, midpoint=0.0),
    )
    fig.colorbar(image, ax=ax)

    def init():
        image.set_data(cube[0, :, :])
        label.set_text("")
        return image, label

    def update(j):
        image.set_data(cube[j, :, :])
        if dt is None:
            label.set_text(f"Frame = {j}")
        else:
            label.set_text(f"Time = {round(j * dt.magnitude, 2)} {dt.dimensionality}")
        return image, label

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=cube.shape[0],
        interval=50,
        repeat=True,
        repeat_delay=1000,
    )
    if save_anim:
        anim.save(filename, writer=writer)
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
    ax: Axes | None = None,
) -> animation.FuncAnimation:
    """
    Animate spikes on the spatial grid, one frame per time step.

    Each spike shows as a marker at its neuron's position during the time step
    it falls in. Keep the returned animation in a variable until it has been
    shown with ``plt.show()`` or saved: matplotlib stops an animation that is
    deleted.

    Parameters
    ----------
    data : ndarray of spike trains
        The spike times of each neuron, with shape (Nx, Ny), as returned by
        :func:`pylgn.tools.generate_spike_train`.
    times : quantity array
        The time steps, such as ``integrator.times``.
    positions : quantity array
        The positions along x and y, such as ``integrator.positions``.
    title : str, optional
        The title above the animation.
    marker : str, optional
        The matplotlib marker style.
    marker_size : float, optional
        The marker size.
    marker_color : color, optional
        The marker color.
    save_anim : bool, optional
        Also save the animation to ``filename``, using ``writer``.
    filename : str, optional
        The file to save to.
    writer : str, optional
        The matplotlib animation writer, such as ``"ffmpeg"`` or ``"pillow"``.
    ax : matplotlib.axes.Axes, optional
        The axes to draw on. By default, a new figure is created.

    Returns
    -------
    matplotlib.animation.FuncAnimation
    """
    fig, ax = _figure_and_axes(ax)
    ax.set_xlabel("x (deg)")
    ax.set_ylabel("y (deg)")
    ax.set_title("" if title is None else title)
    label = fig.suptitle("")

    Nx, Ny = data.shape
    cube = np.zeros([times.shape[0], Nx, Ny])
    x, y = np.meshgrid(positions, positions)
    dt = times[1] - times[0]
    for m in range(Nx):
        for n in range(Ny):
            ids = np.round(data[m, n][:] / dt).astype(int).magnitude
            for i in ids:
                cube[i, m, n] = marker_size

    scatter = ax.scatter(x=x, y=y, s=cube[0, :, :], marker=marker, c=marker_color)

    def init():
        scatter.set_sizes(cube[0, :, :].flatten())
        label.set_text("")
        return scatter, label

    def update(j):
        scatter.set_sizes(cube[j, :, :].flatten())
        label.set_text(f"Time = {round(j * dt.magnitude, 2)} {dt.dimensionality}")
        return scatter, label

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=cube.shape[0],
        interval=100,
        repeat=True,
        repeat_delay=1000,
    )
    if save_anim:
        anim.save(filename, writer=writer)
    return anim


def _figure_and_axes(ax: Axes | None) -> tuple[Figure, Axes]:
    """The figure of ``ax``, or a new figure and axes if ``ax`` is None."""
    if ax is None:
        fig, ax = plt.subplots()
        return fig, ax
    fig = ax.figure
    # An animation redraws a whole figure, so use the root of a subfigure
    if isinstance(fig, SubFigure):
        fig = fig.figure
    return fig, ax
