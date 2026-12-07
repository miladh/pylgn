[![CI](https://github.com/miladh/pylgn/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/miladh/pylgn/actions/workflows/ci.yml)
[![Documentation Status](https://readthedocs.org/projects/pylgn/badge/?version=latest)](https://pylgn.readthedocs.io/en/latest/)
[![codecov](https://codecov.io/gh/miladh/pylgn/branch/dev/graph/badge.svg)](https://codecov.io/gh/miladh/pylgn)
[![Project Status: Active - The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)



## pyLGN: a simulator of neural activity in the early part of the visual system 

pyLGN is a visual stimulus-driven simulator of spatiotemporal cell responses in the early part of the visual system consisting of the retina, lateral geniculate nucleus (LGN) and primary visual cortex. The simulator is based on a mechanistic, firing rate model that incorporates the influence of thalamocortical loops, in addition to the feedforward responses. The advantage of the simulator lies in its computational and conceptual ease, allowing for fast and comprehensive exploration of various scenarios for the organization of the LGN circuit.

### Table of contents

- [Example](#example)
- [Documentation](#documentation)
- [Installation](#installation)
- [Dependencies](#dependencies)
- [Development](#development)
- [Citation](#citation)

### Example
In this example a natural image is used as stimulus to stimulate a layer of (ON-center) ganglion cells. The static image is shown in 80 ms after a 40 ms delay, and the response of the ganglion cells is shown as a heatmap from blue to red (low to high response).

```python
import pylgn
import pylgn.kernels as kernel
import quantities as pq

# create network
network = pylgn.Network()

# create integrator
integrator = network.create_integrator(nt=8, nr=9, dt=1 * pq.ms, dr=0.1 * pq.deg)

# create kernels
Wg_r = kernel.spatial.create_dog_ft()
Wg_t = kernel.temporal.create_biphasic_ft()

# create neurons
ganglion = network.create_ganglion_cell(kernel=(Wg_r, Wg_t))

# create stimulus
stimulus = pylgn.stimulus.create_natural_image(
    filenames="natural_scene.png", delay=40 * pq.ms, duration=80 * pq.ms
)
network.set_stimulus(stimulus, compute_fft=True)

# compute
network.compute_response(ganglion)

# visualize
pylgn.plot.animate_cube(
    ganglion.response, title="Ganglion cell responses", dt=integrator.dt.rescale("ms")
)
```

Run it from the [examples](https://github.com/miladh/pylgn/tree/dev/examples) folder, where the image is. The image is a "cameraman" photo by Lav Varshney, released as CC0 and taken from [scikit-image](https://scikit-image.org).

The resulting response is shown below:
<p align="center">
  <img width="384" height="288" src="https://raw.githubusercontent.com/miladh/pylgn/dev/docs/images/natural_scene.gif">
</p>


### Documentation 
- The documentation for pyLGN can be found at https://pylgn.readthedocs.io.

- Scientific paper: [Mobarhan MH, Halnes G, Martínez-Cañada P, Hafting T, Fyhn M, Einevoll G. (2018). PLOS Computational Biology 14(5): e1006156. https://doi.org/10.1371/journal.pcbi.1006156](https://doi.org/10.1371/journal.pcbi.1006156)


### Installation

Install pyLGN from [PyPI](https://pypi.org/project/cinpla-pylgn/) with pip, which also installs the [dependencies](#dependencies):

    pip install cinpla-pylgn

On PyPI the package is called `cinpla-pylgn`, but in Python it is still `import pylgn`.
For the latest changes that aren't released yet, install from GitHub:

    pip install git+https://github.com/miladh/pylgn

The 2018 release (0.92) is still on the [cinpla conda channel](https://anaconda.org/cinpla/pylgn). It runs on Python 3.10 or older:

    conda install -c conda-forge -c cinpla pylgn=0.92

### Dependencies

pyLGN has the following dependencies:

- `python >=3.12`
- `matplotlib`
- `numpy`
- `scipy`
- `pillow`
- `quantities`

### Development

The repo has a [devcontainer](https://github.com/miladh/pylgn/tree/dev/.devcontainer) with everything set up. Without it, install [uv](https://docs.astral.sh/uv/) and run:

    uv sync              # create .venv with pylgn and the dev tools
    uv run pytest        # run the tests
    uv run ruff check    # lint; add --fix to apply the safe fixes
    uv run ruff format   # format the code
    uv run ty check      # check the types

To see which lines the tests don't reach:

    uv run coverage run -m pytest
    uv run coverage report

To build the docs into `docs/build/html`:

    uv run --group docs sphinx-build docs/source docs/build/html

To release, raise `version` in `pyproject.toml` in a PR. Versions follow
[Semantic Versioning](https://semver.org): raise the patch number (0.93.**1**) for bug fixes,
the minor number (0.**94**.0) for new features, and the major number (**2**.0.0) for changes
that break existing code. When the PR is merged into `dev`, the
[release workflow](https://github.com/miladh/pylgn/blob/dev/.github/workflows/release.yml)
tags the commit, creates a GitHub Release and publishes to PyPI.

### Citation
If you use pyLGN in your work, please cite:

[Mobarhan MH, Halnes G, Martínez-Cañada P, Hafting T, Fyhn M, Einevoll G. (2018). PLOS Computational Biology 14(5): e1006156. https://doi.org/10.1371/journal.pcbi.1006156](https://doi.org/10.1371/journal.pcbi.1006156)
