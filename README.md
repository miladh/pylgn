[![CI](https://github.com/miladh/pylgn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/miladh/pylgn/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/pylgn/badge/?version=latest)](https://pylgn.readthedocs.io/en/latest/)
[![codecov](https://codecov.io/gh/miladh/pylgn/branch/main/graph/badge.svg)](https://codecov.io/gh/miladh/pylgn)
[![Project Status: Active - The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)

# pyLGN

**Simulate how the early visual system responds to what it sees.**

pyLGN computes how cells in the retina, the lateral geniculate nucleus (LGN) and the primary visual cortex respond over space and time to a visual stimulus. It is built on a mechanistic firing-rate model that includes the feedback loop between thalamus and cortex. Responses are computed in Fourier space, so a whole network runs in seconds, which makes it quick to explore how the LGN circuit might be organized.

## Install

    pip install cinpla-pylgn

pyLGN needs Python 3.12 or newer. On PyPI the package is `cinpla-pylgn`; in Python it is `import pylgn`.

## Example

Show a natural image to a layer of ON-center ganglion cells and watch them respond:

```python
import matplotlib.pyplot as plt
import quantities as pq

import pylgn

network = pylgn.Network()
integrator = network.create_integrator(nt=8, nr=9, dt=1 * pq.ms, dr=0.1 * pq.deg)
ganglion = network.create_ganglion_cell()

# The image appears after 40 ms and stays for 80 ms
stimulus = pylgn.stimulus.create_natural_image(
    "natural_scene.png", delay=40 * pq.ms, duration=80 * pq.ms
)
network.set_stimulus(stimulus)
network.compute_response(ganglion)

anim = pylgn.plot.animate_cube(
    ganglion.response, title="Ganglion cell responses", dt=integrator.dt
)
plt.show()
```

<p align="center">
  <img width="384" height="288" src="https://raw.githubusercontent.com/miladh/pylgn/main/docs/images/natural_scene.gif" alt="Animated response of the ganglion cells to the image">
</p>

The response goes from low (blue) to high (red). Run the example from the [examples](https://github.com/miladh/pylgn/tree/main/examples) folder, which has the image: a "cameraman" photo by Lav Varshney, released as CC0 and taken from [scikit-image](https://scikit-image.org).

## Learn more

- [Documentation](https://pylgn.readthedocs.io): a quick start, the building blocks of a network, and the full API.
- [Examples](https://github.com/miladh/pylgn/tree/main/examples): reproduce figures from published studies, or turn responses into spike trains.

## Citation

If you use pyLGN in your work, please cite:

> Mobarhan MH, Halnes G, Martínez-Cañada P, Hafting T, Fyhn M, Einevoll GT (2018). Firing-rate based network modeling of the dLGN circuit: Effects of cortical feedback on spatiotemporal response properties of relay cells. *PLOS Computational Biology* 14(5): e1006156. https://doi.org/10.1371/journal.pcbi.1006156

## Contributing

[CONTRIBUTING.md](https://github.com/miladh/pylgn/blob/main/CONTRIBUTING.md) explains how to set up a development environment, run the checks and make a release.

## License

pyLGN is released under the [GNU General Public License v3.0](https://github.com/miladh/pylgn/blob/main/LICENSE).
