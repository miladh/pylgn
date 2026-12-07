pyLGN
=====

pyLGN simulates how cells in the early visual system respond to visual stimuli: ganglion
cells in the retina, relay cells in the lateral geniculate nucleus (LGN), and cells in
primary visual cortex. Its firing-rate model includes both the feedforward pathway and the
feedback loop between thalamus and cortex. Responses are computed in Fourier space, which
keeps the model fast and simple to explore.

New to pyLGN? Install it, then follow :ref:`quick`.

.. toctree::
   :maxdepth: 1
   :caption: User guide

   installation
   quick
   examples

.. toctree::
   :maxdepth: 1
   :caption: API reference

   network
   neurons
   integrator
   kernels
   stimulus
   tools
   plot
   types

.. toctree::
   :maxdepth: 1
   :caption: About

   citing
