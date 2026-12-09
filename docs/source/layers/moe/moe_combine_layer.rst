.. _moe-combine-layer:

MoE Combine Layer
=================

``moe_combine_layer_type``

.. code-block:: fortran

  moe_combine_layer_type(
    input_layer_ids,
    input_rank=1,
    verbose=0
  )


The ``moe_combine_layer_type`` derived type combines the router gates with the
outputs of several experts. It takes a list of inputs ordered as
``[router_gates, expert_1, ..., expert_N]`` and computes the weighted sum

.. math::

   \mathbf{y} = \sum_{k=1}^{N} g_k\, \mathbf{e}_k

where :math:`g_k` is the gate for expert :math:`k` and :math:`\mathbf{e}_k` is
that expert's output. The number of experts is
``num_experts = size(input_layer_ids) - 1``. The operation is differentiable
with respect to both the gates and every expert output.

Arguments
---------

* **input_layer_ids** (`integer, dimension(:)`): Identifiers of the input layers, ordered as ``[router, expert_1, ..., expert_N]``. This must match the ``input_list`` passed to ``network%add``. At least one gate and one expert are required.
* **input_rank** (`integer`): Logical rank of the inputs. Default: ``1``.
* **verbose** (`integer`): Verbosity level. Default: ``0``.

Shape
-----

* Gates: ``(num_experts, tokens)`` for token-level routing, or ``(num_experts,)`` for a single token.
* Each expert: ``(num_features, tokens)``. All experts must have the same shape.
* Output: ``(num_features,)`` or ``(num_features, tokens)``, mirroring the rank of the gates.

No learnable parameters.

Examples
--------

The following excerpt from ``example/moe_router`` combines three experts whose
outputs are layers 3, 4 and 5 with the router gates produced by layer 2:

.. code-block:: fortran

   call network%add(moe_combine_layer_type( &
        input_layer_ids=[2,3,4,5], input_rank=1), &
        input_list=[2,3,4,5] &
   )

ONNX Support
------------

The combine layer is not currently exportable to ONNX. There is no ONNX creator
for this layer, and calling ``write_onnx`` on a network containing it reports
``ATHENA_ONNX_UNSUPPORTED``.

See Also
--------

* :ref:`router_layer_type <router-layer>` - Mixture-of-experts router producing per-expert gate weights
* :ref:`merge-layers` - Layers that combine multiple inputs
