.. _router-layer:

Router Layer
============

``router_layer_type``

.. code-block:: fortran

  router_layer_type(
    num_experts,
    num_inputs=...,
    top_k=0,
    temperature=1.0,
    use_bias=.true.,
    use_noise=.false.,
    noise_std=1.0,
    kernel_initialiser=...,
    bias_initialiser=...
  )


The ``router_layer_type`` derived type implements the router of a
mixture-of-experts model. For every input token it computes one gate per expert
by projecting the token into the expert dimension, optionally perturbing the
logits during training, optionally applying a temperature, and then applying a
softmax over the expert dimension:

.. math::

   \mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad
   \mathbf{g} = \operatorname{softmax}(\mathbf{z} / T)

where :math:`T` is ``temperature``. During training, optional Gaussian noise can
be added to the logits as a constant sample (gradients pass through unchanged).
The noise is always disabled during inference (``inference=.true.``).

When ``0 < top_k < num_experts``, only the ``top_k`` largest gates are kept for
each token and the retained gates are renormalised. The selection itself is a
straight-through (non-differentiable) mask, so gradients flow through the
selected gates back to the router weights.

Arguments
---------

* **num_experts** (`integer`): Number of experts (gate outputs). Must be positive.
* **num_inputs** (`integer`): Number of input features. If not provided, it is inferred when the layer is initialised.
* **top_k** (`integer`): Number of experts retained per token. ``0`` (the default) uses dense softmax routing over all experts. Must lie in ``[0, num_experts]``. Default: ``0``.
* **temperature** (`real(real32)`): Softmax temperature :math:`T`. Must be positive. Default: ``1.0``.
* **use_bias** (`logical`): If ``.false.``, the layer will not use a bias term. Default: ``.true.``.
* **use_noise** (`logical`): If ``.true.``, add Gaussian noise to the logits during training. The noise is disabled during inference. Default: ``.false.``.
* **noise_std** (`real(real32)`): Standard deviation of the training-time logit noise. Must be non-negative. Default: ``1.0``.
* **kernel_initialiser** (`class(*)`): Initialiser for :math:`\mathbf{W}` (see :ref:`Initialisers <initialisers>`). Default: ``glorot_uniform_init_type``.
* **bias_initialiser** (`class(*)`): Initialiser for :math:`\mathbf{b}` (see :ref:`Initialisers <initialisers>`). Default: ``zeros_init_type``.

Shape
-----

Values are stored as ``(num_inputs, batch/tokens)``.

* Input: ``(num_inputs, batch/tokens)``.
* Output: ``(num_experts, batch/tokens)``.

When the layer is initialised with a rank-1 input shape ``[num_inputs]``, the
output metadata is rank 1. When it is initialised with ``[num_inputs, tokens]``,
the output metadata is rank 2.

Parameters
----------

The layer contains the following learnable parameters:

* **W**: Gate weight matrix of shape ``(num_experts, num_inputs)``.
* **b**: Bias vector of shape ``(num_experts)`` when ``use_bias=.true.``.

Total learnable parameters:

* With bias: ``num_experts * num_inputs + num_experts``
* Without bias: ``num_experts * num_inputs``

Defaults
--------

* **Kernel**: Glorot-uniform initialisation.
* **Bias**: Zero initialisation.

Examples
--------

**Dense softmax routing:**

.. code-block:: fortran

   use athena
   type(network_type) :: network

   call network%add(input_layer_type(input_shape=[num_inputs]))
   call network%add(router_layer_type( &
        num_experts=4, &
        num_inputs=num_inputs, &
        top_k=0 &
   ), input_list=[1])

Setting ``top_k > 0`` enables sparse routing: only the ``top_k`` largest gates
are kept per token and renormalised. A complete mixture-of-experts network that
pairs the router with the :ref:`MoE Combine Layer <moe-combine-layer>` can be
found in ``example/moe_router``.

ONNX Support
------------

The router layer is not currently exportable to ONNX. Calling ``write_onnx`` on
a network containing this layer reports ``ATHENA_ONNX_UNSUPPORTED``.

Native text save and load are supported through the usual network ``print`` and
``read`` methods.

See Also
--------

* :ref:`moe_combine_layer_type <moe-combine-layer>` - Weighted combination of expert outputs using the router gates
* :ref:`full_layer_type <full-layer>` - Standard dense layer
