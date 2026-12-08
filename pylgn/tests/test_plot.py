import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import quantities as pq

import pylgn

matplotlib.use("Agg")  # draw without a display


@pytest.fixture(autouse=True)
def close_figures(monkeypatch):
    # The plot functions leave showing to the caller
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: pytest.fail("plt.show"))
    yield
    plt.close("all")


def test_animate_cube_renders_every_frame(tmp_path):
    cube = np.random.default_rng(0).normal(size=(3, 8, 8)) / pq.s
    gif = tmp_path / "cube.gif"

    # Saving draws every frame, so any plotting error surfaces here
    pylgn.plot.animate_cube(
        cube,
        title="cube",
        dt=1 * pq.ms,
        save_anim=True,
        filename=str(gif),
        writer="pillow",
    )

    assert gif.stat().st_size > 0


def test_animate_cube_keeps_zero_limits(tmp_path):
    cube = np.linspace(-1, 1, 2 * 4 * 4).reshape(2, 4, 4)

    anim = pylgn.plot.animate_cube(cube, vmin=0.0, vmax=0.5)
    anim.save(str(tmp_path / "cube.gif"), writer="pillow")

    norm = plt.gcf().axes[0].images[0].norm
    assert (norm.vmin, norm.vmax) == (0.0, 0.5)


def test_animate_cube_colorbar_ticks_stay_within_the_data(tmp_path):
    cube = np.linspace(-12.7, 15.4, 2 * 4 * 4).reshape(2, 4, 4)

    _, ax = plt.subplots()
    anim = pylgn.plot.animate_cube(cube, ax=ax)
    anim.save(str(tmp_path / "cube.gif"), writer="pillow")

    # The ticks drawn on the colour bar: those inside its axes
    colorbar = ax.images[0].colorbar
    assert colorbar is not None
    bottom, top = colorbar.ax.get_window_extent().intervaly
    ticks = colorbar.ax.yaxis.get_majorticklocs()
    heights = colorbar.ax.transData.transform([(0, tick) for tick in ticks])[:, 1]
    drawn = ticks[np.isfinite(heights) & (heights >= bottom) & (heights <= top)]

    assert list(drawn) == [-10, -5, 0, 5, 10, 15]


def test_raster_plot_takes_spike_trains_of_different_lengths():
    spike_trains = [np.array([1.0, 2.0, 3.0]) * pq.ms, np.array([2.5]) * pq.ms]

    _, ax = pylgn.plot.raster_plot(spike_trains)

    assert len(ax.collections) == 2


def test_animate_spike_activity_renders_every_frame(tmp_path):
    spike_trains = np.empty((3, 3), dtype=object)
    for index in np.ndindex(spike_trains.shape):
        spike_trains[index] = np.array([1.0, 2.0]) * pq.ms
    gif = tmp_path / "spikes.gif"

    pylgn.plot.animate_spike_activity(
        spike_trains,
        times=np.arange(4) * pq.ms,
        positions=np.arange(3) * pq.deg,
        title="spikes",
        save_anim=True,
        filename=str(gif),
        writer="pillow",
    )

    assert gif.stat().st_size > 0


def test_plots_draw_on_the_given_axes(tmp_path):
    fig, (ax_raster, ax_cube) = plt.subplots(1, 2)

    returned_fig, returned_ax = pylgn.plot.raster_plot([[1.0, 2.0]], ax=ax_raster)
    anim = pylgn.plot.animate_cube(np.zeros((2, 4, 4)), ax=ax_cube)
    anim.save(str(tmp_path / "cube.gif"), writer="pillow")

    assert (returned_fig, returned_ax) == (fig, ax_raster)
    assert len(ax_raster.collections) == 1
    assert len(ax_cube.images) == 1
