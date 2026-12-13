.. _softplus-activation:

Softplus Activation
===================

``softplus_actv_type``

.. code-block:: fortran

  softplus_actv_type(
    scale=1.0,
    beta=1.0,
    threshold=20.0,
    attributes=...
  )


The Softplus activation function is a smooth approximation of the ReLU function.

.. math::

   f(x) = s \frac{1}{\beta} \log\left(1 + e^{\beta x}\right)

where :math:`s` is the ``scale`` output multiplier and :math:`\beta` is the
positive softplus inverse-temperature parameter. By default,
:math:`s = 1.0` and :math:`\beta = 1.0`.

``threshold`` is always a cutoff in pre-activation units: if
:math:`\beta x > \text{threshold}`, the activation returns :math:`x` with
derivative :math:`1`. The default threshold is ``20.0``. A threshold of
``0.0`` makes the entire positive region (:math:`\beta x > 0`) linear. To
disable the linear region entirely, use a very large threshold such as
``huge(1.0_real32)``.

The default path (``beta=1``, ``threshold=20``) uses the stable softplus
formulation and is numerically equivalent in real32 to the linear-region form,
without allocating a threshold mask.

Standard ONNX ``Softplus`` has no scale, beta, or threshold attributes.
Athena emits non-default softplus parameters as athena-specific node
attributes so they round-trip through athena's own ONNX reader. External ONNX
consumers may ignore these non-standard attributes.

Arguments
---------

* **scale** (`real`): Output multiplier :math:`s`. Default: ``1.0``.
* **beta** (`real`): Positive softplus inverse-temperature parameter :math:`\beta`. Default: ``1.0``.
* **threshold** (`real`): Pre-activation cutoff above which the activation is linear. A value of ``0.0`` makes the whole positive region linear; use ``huge(1.0_real32)`` to disable the linear region. Default: ``20.0``.
* **attributes** (`array`): Optional ONNX attributes.

Shape:
------

* Input: Any shape.
* Output: Same shape as input.
