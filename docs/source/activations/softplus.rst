.. _softplus-activation:

Softplus Activation
===================

``softplus_actv_type``

.. code-block:: fortran

  softplus_actv_type(
    scale=1.0,
    threshold=20.0,
    attributes=...
  )


The Softplus activation function is a smooth approximation of the ReLU function.

.. math::

   f(x) = \frac{1}{\beta} \log\left(1 + e^{\beta x}\right)

where :math:`\beta` is a positive parameter. For softplus, ``scale`` is
:math:`\beta` (the softplus parameter), **not** an output multiplier. By
default, :math:`\beta = 1.0`.

``threshold`` is always a cutoff in pre-activation units: if
:math:`\beta x > \text{threshold}`, the activation returns :math:`x` with
derivative :math:`1`. The default threshold is ``20.0``. A threshold of
``0.0`` makes the entire positive region (:math:`\beta x > 0`) linear. To
disable the linear region entirely, use a very large threshold such as
``huge(1.0_real32)``.

The default path (``scale=1``, ``threshold=20``) uses the stable softplus
formulation and is numerically equivalent in real32 to the linear-region form,
without allocating a threshold mask.

Standard ONNX ``Softplus`` has no beta or threshold attributes. Exporting a
non-default softplus activation to ONNX therefore does not preserve its
``scale`` (beta) or ``threshold`` values.

Arguments
---------

* **scale** (`real`): Softplus parameter :math:`\beta`; must be positive. Default: ``1.0``.
* **threshold** (`real`): Pre-activation cutoff above which the activation is linear. Default: ``20.0``.
* **attributes** (`array`): Optional ONNX attributes.

Shape:
------

* Input: Any shape.
* Output: Same shape as input.
