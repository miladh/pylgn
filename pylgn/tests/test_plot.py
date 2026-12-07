import matplotlib
import numpy as np
import pytest
import quantities as pq

import pylgn

matplotlib.use("Agg")  # draw without a display


# animate_cube calls plt.show(), which Agg can only warn about
@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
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
