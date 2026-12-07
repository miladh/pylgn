"""Kernels written the way users write them must fit pyLGN's types.

CI's type check (ty) reads this file; pytest checks that the kernels also run.
"""

import numpy as np
import quantities as pq

import pylgn
import pylgn.kernels.spatial as spl
from pylgn._typing import SpatialKernelFT, TemporalKernelFT


# Annotated with the types pyLGN actually passes and returns
def gauss(kx: pq.Quantity, ky: pq.Quantity) -> np.ndarray:
    return np.exp(-(kx**2 + ky**2) * (0.1 * pq.deg) ** 2)


# A temporal kernel can return a plain number
def constant(w: np.ndarray) -> float:
    return 1.0


def test_annotated_kernels_fit_and_run():
    spatial: SpatialKernelFT = gauss
    temporal: TemporalKernelFT = constant

    network = pylgn.Network()
    network.create_integrator(nt=2, nr=3, dt=1 * pq.ms, dr=0.1 * pq.deg)
    neuron = network.create_descriptive_neuron(kernel=(spatial, temporal))
    network.set_stimulus(pylgn.stimulus.create_fullfield_grating_ft())
    network.compute_response(neuron)
    assert neuron.response is not None


def test_kernel_result_used_as_array():
    kx = np.array([0.0, 1.0]) / pq.deg
    values: np.ndarray = spl.create_gauss_ft()(kx, kx)
    assert values.shape == (2,)
