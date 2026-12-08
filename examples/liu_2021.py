import matplotlib.pyplot as plt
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

# Spots of three sizes, on from 100 to 600 ms
spots = [("Bright spot", 8), ("Dark spot", -8)]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
for ax, (title, contrast) in zip(axes, spots, strict=True):
    for diameter in [0.5, 2, 10]:
        stimulus = pylgn.stimulus.create_flashing_spot_ft(
            contrast=contrast,
            patch_diameter=diameter * pq.deg,
            delay=100 * pq.ms,
            duration=500 * pq.ms,
        )
        network.set_stimulus(stimulus)
        network.compute_response(relay, recompute_ft=True)
        rate = heaviside_nonlinearity(relay.center_response)
        ax.plot(integrator.times, rate, label=f"{diameter}°")
    ax.axvspan(100, 600, color="0.9")
    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
axes[0].set_ylabel("Response (1/s)")
axes[0].legend(title="Diameter")
fig.tight_layout()
plt.show()
