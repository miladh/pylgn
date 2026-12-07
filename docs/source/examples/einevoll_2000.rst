.. _einevoll_2000:

Receptive fields of nonlagged cells in cat dLGN
===============================================

This example reproduces figure 5 of
`Einevoll et al. (2000) <https://www.cambridge.org/core/services/aop-cambridge-core/content/view/S0952523800176060/>`_:
the response of an OFF-center ganglion cell and a relay cell to dark spots of growing
diameter. The relay cell gets excitatory input from the ganglion cell at its own position,
and inhibitory input from ganglion cells around it.

.. figure:: ../../images/einevoll_2000.png
   :scale: 80 %
   :align: center

   Area-summation curves of an OFF-center ganglion cell and relay cell, for a dark spot.

.. literalinclude:: ../../../examples/einevoll_2000.py
    :language: python
