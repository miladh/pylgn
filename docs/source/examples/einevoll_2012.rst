.. _einevoll_2012:

Extended DoG model with cortical feedback
=========================================

This example reproduces figure 6 of
`Einevoll and Plesser (2012) <https://doi.org/10.1007/s11571-011-9183-8>`_: the response of the
extended difference-of-Gaussians (eDoG) model to a spot, as a function of spot diameter,
with and without feedback from cortex.

.. figure:: ../../images/einevoll_2012_a.png
   :scale: 80 %
   :align: center

   Spot response as a function of spot diameter, for two feedback weights.

.. literalinclude:: ../../../examples/einevoll_2012.py
    :language: python

For the response to a patch grating instead of a spot, set
``wavenumber=integrator.spatial_angular_freqs[4]``, about 2/deg, instead of 0:

.. figure:: ../../images/einevoll_2012_b.png
   :scale: 80 %
   :align: center

   Patch-grating response (wavenumber about 2/deg) as a function of patch diameter, for two
   feedback weights.
