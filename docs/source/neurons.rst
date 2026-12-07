.. _neurons:

Neurons
=======

Each neuron object is a population of one cell type, with one cell at each position of the
integrator's grid. Create them with the network's ``create_*`` methods, such as
:meth:`~pylgn.core.Network.create_ganglion_cell`. The types differ in where their input
comes from:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Type
     - Input
   * - :class:`~pylgn.core.Ganglion`
     - The stimulus, through its impulse-response function. By default a difference of
       Gaussians in space and a biphasic function in time.
   * - :class:`~pylgn.core.Relay`
     - Ganglion cells and cortical cells.
   * - :class:`~pylgn.core.Cortical`
     - One relay cell population.
   * - :class:`~pylgn.core.DescriptiveNeuron`
     - The stimulus, through an impulse-response function you give.

All of them are :class:`~pylgn.core.Neuron` objects.


Neuron
------

.. autoclass:: pylgn.core.Neuron
   :members:
   :undoc-members:


Ganglion
--------

.. autoclass:: pylgn.core.Ganglion
   :members:
   :undoc-members:
   :show-inheritance:


Relay
-----

.. autoclass:: pylgn.core.Relay
   :members:
   :undoc-members:
   :show-inheritance:


Cortical
--------

.. autoclass:: pylgn.core.Cortical
   :members:
   :undoc-members:
   :show-inheritance:


DescriptiveNeuron
-----------------

.. autoclass:: pylgn.core.DescriptiveNeuron
   :members:
   :undoc-members:
   :show-inheritance:
