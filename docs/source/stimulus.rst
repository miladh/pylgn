.. _stimulus:

Stimulus
========

Give a stimulus to the network with :meth:`~pylgn.core.Network.set_stimulus`. Most stimuli
come in two forms:

* **Fourier transform** (``create_*_ft``): exact and fast, but its frequencies must lie on
  the integrator's grid, as listed in ``integrator.spatial_angular_freqs`` and
  ``integrator.temporal_angular_freqs``.
* **Time and space**: any frequency works. pyLGN computes the Fourier transform
  numerically.

:meth:`~pylgn.core.Network.set_stimulus` tells the forms apart by their argument names:
``w``, ``kx`` and ``ky`` for a Fourier transform, ``t``, ``x`` and ``y`` otherwise.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Stimulus
     - Fourier transform
     - Time and space
   * - Full-field grating
     - :func:`~pylgn.stimulus.create_fullfield_grating_ft`
     - :func:`~pylgn.stimulus.create_fullfield_grating`
   * - Patch grating
     - :func:`~pylgn.stimulus.create_patch_grating_ft`
     - :func:`~pylgn.stimulus.create_patch_grating`
   * - Flashing spot
     - :func:`~pylgn.stimulus.create_flashing_spot_ft`
     - :func:`~pylgn.stimulus.create_flashing_spot`
   * - Natural images
     -
     - :func:`~pylgn.stimulus.create_natural_image`
   * - Natural movie (GIF)
     -
     - :func:`~pylgn.stimulus.create_natural_movie`

.. automodule:: pylgn.stimulus
   :members:
   :undoc-members:
