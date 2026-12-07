.. _generate_spiketrain:

Generate spike trains
=====================

In this example a static image is shown in 80 ms after a 40 ms delay.

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :end-at: network.compute_response(ganglion)

The calculated rates can be converted to spikes via a nonstationary Poisson process:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :start-at: # apply static nonlinearity
    :end-at: spike_trains = tls.generate_spike_train

In the animation below the generated spikes at each location are shown as dots:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :start-at: anim = pylgn.plot.animate_spike_activity(
    :end-at: )

.. figure:: ../../images/generate_spiketrain.gif
      :scale: 100 %
      :align: center

A simple raster plot of individual locations can be created using:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :start-at: pylgn.plot.raster_plot

.. figure:: ../../images/raster.png
      :scale: 100 %
      :align: center
