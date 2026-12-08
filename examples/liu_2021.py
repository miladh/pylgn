import matplotlib.pyplot as plt
import numpy as np
import quantities as pq

import pylgn
import pylgn.kernels.spatial as spl
import pylgn.kernels.temporal as tpl
from pylgn.tools import heaviside_nonlinearity

network = pylgn.Network()
integrator = network.create_integrator(nt=9, nr=7, dt=2 * pq.ms, dr=0.2 * pq.deg)

# An ON relay cell, excited by the ganglion cell at its position and, a little
# later, inhibited by the ganglion cells around it
ganglion = network.create_ganglion_cell()
relay = network.create_relay_cell(background_response=10 / pq.s)
Krg = (
    spl.create_gauss_ft(A=1, a=0.1 * pq.deg),
    tpl.create_exp_decay_ft(tau=5 * pq.ms, delay=0 * pq.ms),
)
Krig = (
    spl.create_gauss_ft(A=1, a=0.3 * pq.deg),
    tpl.create_exp_decay_ft(tau=5 * pq.ms, delay=3 * pq.ms),
)
network.connect(ganglion, relay, Krg, 1.0)
network.connect(ganglion, relay, Krig, -0.5)

# Spots of growing diameter, on for the first 500 ms; finer steps for small spots
diameters = np.concatenate([np.arange(0, 3, 0.2), np.arange(3, 10.1, 0.5)])
spots = [("Bright spot", 8), ("Dark spot", -8)]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True, layout="constrained")
for ax, (title, contrast) in zip(axes, spots, strict=True):
    rates = np.zeros((len(diameters), len(integrator.times)))
    for i, diameter in enumerate(diameters):
        stimulus = pylgn.stimulus.create_flashing_spot_ft(
            contrast=contrast, patch_diameter=diameter * pq.deg, duration=500 * pq.ms
        )
        network.set_stimulus(stimulus)
        network.compute_response(relay, recompute_ft=True)
        rates[i] = heaviside_nonlinearity(relay.center_response).magnitude
    mesh = ax.pcolormesh(integrator.times, diameters, rates, vmin=0, vmax=80)
    ax.axvline(500, color="w", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
axes[0].set_ylabel("Spot diameter (deg)")
fig.colorbar(mesh, ax=axes, label="Response (1/s)")
plt.show()
