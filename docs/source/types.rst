.. _types:

Types
=====

.. automodule:: pylgn.typing
    :members: Scalar, QuantityArray, Values, Result
    :member-order: bysource
    :ignore-module-all:

.. autoclass:: pylgn.typing.SpatialKernelFT(kx: Values, ky: Values) -> Result

.. autoclass:: pylgn.typing.TemporalKernelFT(w: Values) -> Result

.. autoclass:: pylgn.typing.StimulusFunction(t: Values, x: Values, y: Values) -> Result

.. autoclass:: pylgn.typing.StimulusFT(w: Values, kx: Values, ky: Values) -> Result

.. autoclass:: pylgn.typing.SpatiotemporalKernelFT(w: Values, kx: Values, ky: Values) -> Result

.. autotype:: pylgn.typing.Kernel
