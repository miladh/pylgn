import matplotlib.pyplot as plt
import numpy as np
import quantities as pq

import pylgn
import pylgn.kernels.spatial as spl
import pylgn.kernels.temporal as tpl

# Widths of the inhibitory feedback kernel in degrees, one panel each
inh_fb_widths = [1, 3, 9, 40]
patch_diameters = np.arange(76) * pq.deg


def size_tuning(inh_fb_width, fb_weight):
    """The relay cell's response to a grating patch of each diameter."""
    network = pylgn.Network()
    integrator = network.create_integrator(nt=1, nr=7, dt=1 * pq.ms, dr=1 * pq.deg)
    delta_t = tpl.create_delta_ft()
    gauss = spl.create_gauss_ft

    ganglion = network.create_ganglion_cell(
        kernel=(
            spl.create_dog_ft(A=1, a=3.33 * pq.deg, B=0.2, b=7.67 * pq.deg),
            delta_t,
        )
    )
    relay = network.create_relay_cell()
    cortical = network.create_cortical_cell()

    # Excitation and inhibition from the retina, and both again from cortex
    Krg = gauss(A=1, a=1 * pq.deg)
    Krig = gauss(A=-1, a=3 * pq.deg)
    Krc_ex = gauss(A=0.3, a=1 * pq.deg)
    Krc_in = gauss(A=-0.6, a=inh_fb_width * pq.deg)
    network.connect(ganglion, relay, (Krg, delta_t), 1)
    network.connect(ganglion, relay, (Krig, delta_t), 0.5)
    network.connect(cortical, relay, (Krc_ex, delta_t), fb_weight)
    network.connect(cortical, relay, (Krc_in, delta_t), fb_weight)
    network.connect(relay, cortical, (spl.create_delta_ft(), delta_t), 1)

    response = np.zeros(len(patch_diameters)) / pq.s
    wavenumber = integrator.spatial_angular_freqs[1]  # about 0.05/deg
    for i, diameter in enumerate(patch_diameters):
        stimulus = pylgn.stimulus.create_patch_grating_ft(
            wavenumber=wavenumber, patch_diameter=diameter
        )
        network.set_stimulus(stimulus)
        network.compute_response(relay, recompute_ft=True)
        response[i] = relay.center_response[0]
    return response


# Without feedback the width doesn't matter; normalize to that curve's peak
no_fb = size_tuning(inh_fb_widths[0], fb_weight=0)

fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
for ax, width in zip(axes.flat, inh_fb_widths, strict=True):
    with_fb = size_tuning(width, fb_weight=1)
    ax.plot(patch_diameters, no_fb / no_fb.max(), "tab:blue", label="Without feedback")
    ax.plot(patch_diameters, with_fb / no_fb.max(), "k", label="With feedback")
    ax.set_title(f"Inhibitory feedback width {width}°")
fig.supxlabel("Patch diameter (deg)")
fig.supylabel("Normalized response")
axes[0, 0].legend()
fig.tight_layout()
plt.show()
