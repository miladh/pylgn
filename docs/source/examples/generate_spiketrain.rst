.. _generate_spiketrain:

Spike trains
============

This example turns the response to a natural image into spike trains. First, compute the
response of a ganglion cell population to an image shown for 80 ms after a 40 ms delay:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :end-at: network.compute_response(ganglion)

Then set negative rates to zero, scale the rates to a mean of 60 Hz, and draw spikes from a
Poisson process whose rate follows the response:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :start-at: # apply static nonlinearity
    :end-at: spike_trains = tls.generate_spike_train

Animate the spikes, as a dot at each neuron's position:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :start-at: anim = pylgn.plot.animate_spike_activity(
    :end-at: )

.. figure:: ../../images/generate_spiketrain.gif
      :scale: 100 %
      :align: center

Or draw a raster plot of some of the neurons:

.. literalinclude:: ../../../examples/generate_spiketrain.py
    :language: python
    :start-at: pylgn.plot.raster_plot

.. figure:: ../../images/raster.png
      :scale: 100 %
      :align: center
