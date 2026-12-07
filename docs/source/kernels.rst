.. _kernels:

Kernels
=======

A kernel describes how a neuron responds to its input over space and time: the
impulse-response function of a ganglion cell, or the connection from one population to
another. pyLGN uses the Fourier transforms of kernels:

* a spatial kernel is a function of the wavenumbers ``kx`` and ``ky``;
* a temporal kernel is a function of the angular frequency ``w``;
* a spatiotemporal kernel is a function of ``w``, ``kx`` and ``ky``.

Wherever pyLGN takes a kernel, you can give a spatiotemporal kernel or a
``(spatial, temporal)`` tuple, in either order.


Built-in kernels
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Kind
     - Kernels
   * - Spatial
     - Dirac delta (:func:`~pylgn.kernels.spatial.create_delta_ft`),
       Gaussian (:func:`~pylgn.kernels.spatial.create_gauss_ft`),
       difference of Gaussians (:func:`~pylgn.kernels.spatial.create_dog_ft`)
   * - Temporal
     - Dirac delta (:func:`~pylgn.kernels.temporal.create_delta_ft`),
       biphasic (:func:`~pylgn.kernels.temporal.create_biphasic_ft`),
       exponential decay (:func:`~pylgn.kernels.temporal.create_exp_decay_ft`)


Write your own kernel
---------------------

Write a function that takes the kernel's parameters and returns the kernel. pyLGN records
the parameters the kernel uses, under the name of the outer function, in the annotations of
the neurons that use it.

.. code-block:: python

    def create_my_kernel():
        def evaluate(w, kx, ky):
            ...  # compute the kernel at w, kx and ky
        return evaluate

Annotate the outer function with a type from :ref:`types`, and a type checker can check
your kernel against what pyLGN expects:

.. code-block:: python

    from pylgn.typing import SpatiotemporalKernelFT

    def create_my_kernel() -> SpatiotemporalKernelFT:
        ...


Spatial kernels
---------------

.. automodule:: pylgn.kernels.spatial
   :members:
   :undoc-members:


Temporal kernels
----------------

.. automodule:: pylgn.kernels.temporal
   :members:
   :undoc-members:
