.. _quick:

Getting started
===============

This page builds a small network: ganglion cells, which see the stimulus, feed relay cells
in the LGN. The stimulus is a drifting grating that covers the whole visual field.
Install pyLGN first (see :ref:`installation`)::

    pip install cinpla-pylgn

Here is the whole script. The sections below go through it step by step.

.. code-block:: python

    import matplotlib.pyplot as plt

    import pylgn
    import pylgn.kernels.spatial as spl
    import pylgn.kernels.temporal as tpl

    # create network
    network = pylgn.Network()

    # create integrator
    integrator = network.create_integrator(nt=5, nr=7, dt=1, dr=0.1)

    # create neurons
    ganglion = network.create_ganglion_cell()
    relay = network.create_relay_cell()

    # connect neurons
    spatial = spl.create_gauss_ft()
    temporal = tpl.create_delta_ft()
    network.connect(ganglion, relay, (spatial, temporal))

    # create stimulus
    wavenumber = integrator.spatial_angular_freqs[3]
    angular_freq = -integrator.temporal_angular_freqs[1]
    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=angular_freq, wavenumber=wavenumber
    )
    network.set_stimulus(stimulus)

    # compute
    network.compute_response(relay)

    # visualize
    anim = pylgn.plot.animate_cube(relay.response, title="Relay cell response")
    plt.show()


Create a network
----------------

A :class:`~pylgn.core.Network` holds the neurons, the integrator and the stimulus:

.. testcode::

    import pylgn
    import pylgn.kernels.spatial as spl
    import pylgn.kernels.temporal as tpl

    network = pylgn.Network()


Create the integrator
---------------------

The :class:`~pylgn.core.Integrator` sets the grid on which responses are computed:
:math:`2^{nt}` time steps of ``dt``, and :math:`2^{nr} \times 2^{nr}` positions ``dr`` apart.
Plain numbers are taken as milliseconds for ``dt`` and degrees for ``dr``.

.. testcode::

    integrator = network.create_integrator(nt=5, nr=7, dt=1, dr=0.1)


Create neurons
--------------

Add a population of each cell type with the network's ``create_*_cell`` methods:

.. testcode::

    ganglion = network.create_ganglion_cell()
    relay = network.create_relay_cell()

A ganglion cell's impulse-response function is, by default, a difference of Gaussians (DoG)
in space and a biphasic function in time. To use another, pass ``kernel=`` to
:meth:`~pylgn.core.Network.create_ganglion_cell`, or call
:meth:`ganglion.set_kernel() <pylgn.core.DescriptiveNeuron.set_kernel>` later.

Each neuron records its parameters in ``annotations``:

.. doctest::

    >>> sorted(ganglion.annotations)
    ['background_response', 'connections', 'kernel']
    >>> ganglion.annotations["kernel"]["spatial"]["type"]
    'create_dog_ft'
    >>> ganglion.annotations["kernel"]["temporal"]["type"]
    'create_biphasic_ft'


Connect neurons
---------------

:meth:`~pylgn.core.Network.connect` takes the source, the target, a connectivity kernel and
an optional weight, 1 by default. Here the kernel is a Gaussian in space and a delta
function in time, given as a ``(spatial, temporal)`` tuple. The order doesn't matter.

.. testcode::

    spatial = spl.create_gauss_ft()
    temporal = tpl.create_delta_ft()
    network.connect(ganglion, relay, (spatial, temporal))

:func:`~pylgn.core.closure_params` shows a kernel's parameters:

.. doctest::

    >>> params = pylgn.closure_params(spatial)
    >>> params["type"]
    'create_gauss_ft'
    >>> sorted(params["params"])
    ['A', 'a', 'dx', 'dy']


Set the stimulus
----------------

Each stimulus comes in two forms: its Fourier transform, such as
:func:`~pylgn.stimulus.create_fullfield_grating_ft`, or in time and space, such as
:func:`~pylgn.stimulus.create_fullfield_grating`. The Fourier transform is exact and fast,
but its frequencies must lie on the integrator's grid, so take them from
``integrator.spatial_angular_freqs`` and ``integrator.temporal_angular_freqs``. Element 1 of
``temporal_angular_freqs`` is the lowest nonzero frequency with a negative sign, hence the
minus:

.. testcode::

    wavenumber = integrator.spatial_angular_freqs[3]
    angular_freq = -integrator.temporal_angular_freqs[1]
    stimulus = pylgn.stimulus.create_fullfield_grating_ft(
        angular_freq=angular_freq, wavenumber=wavenumber
    )
    network.set_stimulus(stimulus)

For other frequencies, use the stimulus in time and space.
:meth:`~pylgn.core.Network.set_stimulus` tells the two forms apart by their argument names,
and computes the Fourier transform numerically.


Compute the response
--------------------

.. testcode::

    network.compute_response(relay)

The response has one value per time step and position:

.. doctest::

    >>> relay.response.shape
    (32, 128, 128)

Animate it with :func:`~pylgn.plot.animate_cube`. Keep the animation in a variable until it
has been shown:

.. code-block:: python

    import matplotlib.pyplot as plt

    anim = pylgn.plot.animate_cube(relay.response, title="Relay cell response")
    plt.show()


Next steps
----------

* :ref:`examples` reproduce figures from papers and use natural images as stimuli.
* :ref:`kernels` lists the built-in kernels and shows how to write your own.
* :ref:`stimulus` lists the built-in stimuli.
