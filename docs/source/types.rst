.. _types:

Types
=====

.. automodule:: pylgn._typing
    :members: Scalar, QuantityArray, Values, Result
    :member-order: bysource

.. autoclass:: pylgn._typing.SpatialKernelFT(kx: Values, ky: Values) -> Result

.. autoclass:: pylgn._typing.TemporalKernelFT(w: Values) -> Result

.. autoclass:: pylgn._typing.StimulusFunction(t: Values, x: Values, y: Values) -> Result

.. autoclass:: pylgn._typing.StimulusFT(w: Values, kx: Values, ky: Values) -> Result

.. autoclass:: pylgn._typing.SpatiotemporalKernelFT(w: Values, kx: Values, ky: Values) -> Result

.. autotype:: pylgn._typing.Kernel
