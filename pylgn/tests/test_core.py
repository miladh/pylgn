import functools

import numpy as np
import pytest
import quantities as pq

import pylgn
import pylgn.kernels.spatial as spl
import pylgn.kernels.temporal as tpl


def test_freqs():
    integrator = pylgn.Integrator(nt=1, nr=7, dt=1 * pq.ms, dr=0.1 * pq.deg)
    assert (
        2 * np.pi * integrator.spatial_freqs == integrator.spatial_angular_freqs
    ).all()
    assert (
        2 * np.pi * integrator.temporal_freqs == integrator.temporal_angular_freqs
    ).all()

    assert integrator.spatial_freqs.units == 1 / pq.deg
    assert integrator.spatial_angular_freqs.units == 1 / pq.deg
    assert integrator.temporal_freqs.units == pq.kHz
    assert integrator.temporal_angular_freqs.units == pq.kHz

    integrator = pylgn.Integrator(nt=5, nr=5, dt=1 * pq.ms, dr=2 * pq.deg)
    assert (
        integrator.spatial_freqs == integrator.spatial_angular_freqs / 2 / np.pi
    ).all()
    assert (
        integrator.temporal_freqs == integrator.temporal_angular_freqs / 2 / np.pi
    ).all()

    assert integrator.spatial_freqs.units == 1 / pq.deg
    assert integrator.spatial_angular_freqs.units == 1 / pq.deg
    assert integrator.temporal_freqs.units == pq.kHz
    assert integrator.temporal_angular_freqs.units == pq.kHz


@pytest.mark.core
def test_core():
    dt = 5 * pq.ms
    dr = 0.1 * pq.deg

    # create network
    network = pylgn.Network()

    # create integrator
    network.create_integrator(nt=10, nr=7, dt=dt, dr=dr)

    # create neurons
    ganglion = network.create_ganglion_cell()
    relay = network.create_relay_cell(2.0 / pq.s)
    cortical = network.create_cortical_cell(0 / pq.s)

    # connect neurons
    Wg_r = spl.create_dog_ft(A=1, a=0.62 * pq.deg, B=0.83, b=1.26 * pq.deg)
    Wg_t = tpl.create_biphasic_ft(phase=43 * pq.ms, damping=0.38, delay=0 * pq.ms)

    Krg_r = spl.create_delta_ft(shift_x=0 * pq.deg, shift_y=0 * pq.deg)
    Krg_t = tpl.create_delta_ft(delay=0 * pq.ms)

    Krc_r = spl.create_dog_ft(A=1 * 0.9, a=0.1 * pq.deg, B=2 * 0.9, b=0.9 * pq.deg)
    Krc_t = tpl.create_delta_ft(delay=20 * pq.ms)

    Kcr_r = spl.create_delta_ft(shift_x=0 * pq.deg, shift_y=0 * pq.deg)
    Kcr_t = tpl.create_delta_ft(delay=0 * pq.ms)

    ganglion.set_kernel((Wg_r, Wg_t))
    network.connect(ganglion, relay, (Krg_r, Krg_t))
    network.connect(cortical, relay, (Krc_r, Krc_t))
    network.connect(relay, cortical, (Kcr_r, Kcr_t))

    print(ganglion.annotations["kernel"], "\n")

    # create stimulus
    stimulus = pylgn.stimulus.create_flashing_spot_ft(
        patch_diameter=4 * pq.deg, contrast=4, delay=4 * pq.ms, duration=20 * pq.ms
    )
    network.set_stimulus(stimulus, compute_fft=False)
    # network.set_stimulus(stimulus)

    # print(pylgn.closure_params(stimulus))
    #
    # # compute
    # network.compute_irf(relay)
    network.compute_response(relay)
    # network.compute_response(ganglion)
    #
    # # write
    # print("shape cube: ", relay.irf_ft.shape)
    # print("Unit irf:", relay.irf.units)
    # # print("Units irf_ft: ", relay.irf_ft.units)
    # print("Units resp: ", relay.response.units)

    # visualize
    # import matplotlib.pyplot as plt
    # # import matplotlib.animation as animation
    # # plt.imshow(relay.irf[0, :, :].real)
    #
    # plt.figure()
    # # plt.plot(integrator.times, relay.response[:, 64, 64])
    # w_g = w_g.rescale(pq.Hz) * integrator.times/integrator.times.max()
    # plt.plot(w_g/2./np.pi, relay.response[:, 64, 64])
    # plt.show()
    # pylgn.plot.animate_cube(relay.response)

    # clear network
    network.clear()


def test_compute_response_without_stimulus():
    network = pylgn.Network()
    network.create_integrator(nt=1, nr=2, dt=1 * pq.ms, dr=1 * pq.deg)
    ganglion = network.create_ganglion_cell()
    with pytest.raises(ValueError, match="Stimulus is not set"):
        network.compute_response(ganglion)


def test_center_response_before_compute():
    ganglion = pylgn.Network().create_ganglion_cell()
    with pytest.raises(ValueError, match="Response is not computed"):
        _ = ganglion.center_response


def test_kernel_without_captured_variables():
    # The pattern from the docs: the inner function captures no variables
    def create_my_kernel():
        def evaluate(w, kx, ky):
            return np.ones_like(w)

        return evaluate

    neuron = pylgn.Network().create_descriptive_neuron(kernel=create_my_kernel())
    assert neuron.annotations["kernel"] == {}


def test_descriptive_neuron_needs_kernel():
    with pytest.raises(ValueError, match="needs a kernel"):
        pylgn.Network().create_descriptive_neuron()


def _response_with(kernel):
    network = pylgn.Network()
    integrator = network.create_integrator(nt=2, nr=3, dt=1 * pq.ms, dr=0.1 * pq.deg)
    neuron = network.create_descriptive_neuron(kernel=kernel)
    # A grating with stripes, so the response depends on the spatial kernel's shape
    wavenumber = integrator.spatial_angular_freqs[1]
    network.set_stimulus(
        pylgn.stimulus.create_fullfield_grating_ft(wavenumber=wavenumber)
    )
    network.compute_response(neuron)
    # Plain numbers, since np.allclose can't compare quantities
    return neuron.response.magnitude


def test_kernel_as_callable_object():
    # A kernel can be any callable, not only a function
    class Gauss:
        def __call__(self, kx, ky):
            return spl.create_gauss_ft()(kx, ky)

    def gauss_with_unused_param(kx, ky, a):
        return spl.create_gauss_ft()(kx, ky)

    expected = _response_with((spl.create_gauss_ft(), tpl.create_delta_ft()))
    from_object = _response_with((Gauss(), tpl.create_delta_ft()))
    from_partial = _response_with(
        (functools.partial(gauss_with_unused_param, a=1), tpl.create_delta_ft())
    )
    assert np.allclose(from_object, expected)
    assert np.allclose(from_partial, expected)


def test_spatial_kernel_with_w_in_a_parameter_name():
    # Only a parameter named exactly "w" marks the temporal kernel
    def gauss(kx, ky, width=0.5 * pq.deg):
        return spl.create_gauss_ft(a=width)(kx, ky)

    delta = tpl.create_delta_ft()
    expected = _response_with((spl.create_gauss_ft(a=0.5 * pq.deg), delta))
    assert np.allclose(_response_with((gauss, delta)), expected)
    assert np.allclose(_response_with((delta, gauss)), expected)


def _stimulus_ft_with(compute_fft=None):
    network = pylgn.Network()
    network.create_integrator(nt=2, nr=3, dt=1 * pq.ms, dr=0.1 * pq.deg)
    stimulus = pylgn.stimulus.create_fullfield_grating(contrast=0.5)
    if compute_fft is None:
        network.set_stimulus(stimulus)
    else:
        network.set_stimulus(stimulus, compute_fft=compute_fft)
    assert network.stimulus is not None
    return network.stimulus.ft


def test_set_stimulus_infers_compute_fft():
    # A stimulus of t, x and y needs no compute_fft=True
    assert np.allclose(_stimulus_ft_with(), _stimulus_ft_with(compute_fft=True))


def test_set_stimulus_explicit_compute_fft_is_still_checked():
    with pytest.raises(TypeError, match="w, kx, and ky"):
        _stimulus_ft_with(compute_fft=False)


def test_set_stimulus_rejects_other_arguments():
    network = pylgn.Network()
    network.create_integrator(nt=2, nr=3, dt=1 * pq.ms, dr=0.1 * pq.deg)
    with pytest.raises(TypeError, match="w, kx and ky .* or t, x and y"):
        network.set_stimulus(lambda a, b: a)  # ty: ignore[invalid-argument-type]


def test_cortical_cell_connects_after_being_evaluated():
    network = pylgn.Network()
    network.create_integrator(nt=1, nr=1, dt=1 * pq.ms, dr=1 * pq.deg)
    relay = network.create_relay_cell()
    cortical = network.create_cortical_cell()
    kernel = (spl.create_delta_ft(), tpl.create_delta_ft())

    cortical.evaluate_irf_ft(0, 0, 0)
    network.connect(relay, cortical, kernel)

    with pytest.raises(ValueError, match="already has a thalamic connection"):
        network.connect(relay, cortical, kernel)


def test_stimulus_needs_an_integrator():
    network = pylgn.Network()

    with pytest.raises(ValueError, match="create_integrator"):
        network.set_stimulus(pylgn.stimulus.create_fullfield_grating_ft())
