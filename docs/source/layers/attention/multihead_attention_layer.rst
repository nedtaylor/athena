.. _multihead-attention-layer:

Multi-Head Attention Layer
==========================

``multihead_attention_layer_type``

.. code-block:: fortran

  multihead_attention_layer_type(
    num_outputs,
    num_heads=1,
    num_inputs=...,
    causal=.false.,
    use_bias=.true.,
    activation=...,
    kernel_initialiser=...,
    bias_initialiser=...
  )


The ``multihead_attention_layer_type`` derived type implements transformer-style
multi-head self-attention over the sequence axis. The layer applies a fused
query/key/value projection, splits the result into Q, K and V, performs scaled
dot-product attention independently for each head with an optional causal mask,
projects the concatenated heads back to the output feature dimension and applies
the layer activation:

.. math::

   [\mathbf{Q};\mathbf{K};\mathbf{V}] = \mathbf{W}_{qkv}\mathbf{X} + \mathbf{b}_{qkv}

.. math::

   \operatorname{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) =
   \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{T}}{\sqrt{d_k}}\right)\mathbf{V}

.. math::

   \mathbf{Y} = \sigma(\mathbf{W}_o\mathbf{A} + \mathbf{b}_o)

where :math:`\mathbf{A}` is the attention result, :math:`\sigma` is the layer
activation, and :math:`d_k = \texttt{num\_outputs} / \texttt{num\_heads}` is the
per-head feature dimension. The attention is evaluated per head; the optional
causal mask prevents each query token from attending to later key/value tokens.

Arguments
---------

* **num_outputs** (`integer`): Number of output features. Must be divisible by ``num_heads``.
* **num_heads** (`integer`): Number of attention heads. Must be positive. Default: ``1``.
* **num_inputs** (`integer`): Number of input features. If not provided, it is inferred when the layer is initialised.
* **causal** (`logical`): If ``.true.``, apply a causal attention mask. Default: ``.false.``.
* **use_bias** (`logical`): If ``.false.``, the layer will not use bias terms. Default: ``.true.``.
* **activation** (`class(*)`): Activation function applied after the output projection.

  * Accepts ``character(*)`` or ``class(base_actv_type)``.
  * See :ref:`Activation Functions <activation-functions>` for available options.
  * Default: ``none_actv_type``.

* **kernel_initialiser** (`class(*)`): Initialiser for :math:`\mathbf{W}_{qkv}` and :math:`\mathbf{W}_o` (see :ref:`Initialisers <initialisers>`). The default is selected from the activation (``glorot_uniform_init_type`` for most activations).
* **bias_initialiser** (`class(*)`): Initialiser for the bias terms (see :ref:`Initialisers <initialisers>`). Default: ``zeros_init_type``.

Shape
-----

* Input: ``(num_inputs, seq_len)`` per batch column.
* Output: ``(num_outputs, seq_len)``.

Parameters
----------

The layer contains the following learnable parameters:

* **W_qkv**: Fused QKV projection of shape ``(3*num_outputs, num_inputs)``.
* **b_qkv**: Fused QKV bias of shape ``(3*num_outputs)`` when ``use_bias=.true.``.
* **W_o**: Output projection of shape ``(num_outputs, num_outputs)``.
* **b_o**: Output bias of shape ``(num_outputs)`` when ``use_bias=.true.``.

Total learnable parameters:

* With bias: ``3*num_outputs*num_inputs + num_outputs*num_outputs + 4*num_outputs``
* Without bias: ``3*num_outputs*num_inputs + num_outputs*num_outputs``

Examples
--------

**Causal multi-head self-attention:**

.. code-block:: fortran

   use athena
   integer, parameter :: embed_dim = 4
   integer, parameter :: seq_len = 4
   integer, parameter :: num_heads = 2
   type(network_type) :: network

   call network%add(input_layer_type(input_shape=[embed_dim, seq_len]))
   call network%add(multihead_attention_layer_type( &
        num_outputs=embed_dim, &
        num_heads=num_heads, &
        causal=.true., &
        activation='none' &
   ), input_list=[1])

A complete training example is provided in ``example/attention_sequence``.

ONNX Support
------------

The layer exports to ONNX as the node sequence

``Transpose -> MatMul -> Add -> Split -> Attention -> MatMul -> Add -> [activation] -> Transpose``

using the standard ONNX ``Attention`` operator with the ``q_num_heads``,
``kv_num_heads``, ``is_causal`` and ``scale`` attributes. The exported model
declares opset 28, so consumers must support opset 28, and in particular the
``Attention`` operator (opset 23+). When ``use_bias=.false.`` the ``Add`` nodes
for the bias terms are omitted, and the activation node is omitted when the
layer activation is ``none``.

.. note::

   The ONNX ``Attention`` operator's causal-mask alignment assumes square
   query/key-value lengths. This caveat does not apply to self-attention with
   equal query and key/value lengths, which is what this layer implements.

Notes
-----

* Heads are contiguous blocks of ``head_dim`` rows within the fused projection.
* With :math:`N = \texttt{num\_outputs}`, the fused projection rows are laid out as Q rows ``1:N``, K rows ``N+1:2N`` and V rows ``2N+1:3N``.
* ``num_outputs`` must be divisible by ``num_heads`` so that every head has the same ``head_dim``.
* The layer operates over the sequence axis: each batch column is one ``(num_inputs, seq_len)`` sequence.

See Also
--------

* :ref:`router_layer_type <router-layer>` - Mixture-of-experts router producing per-expert gate weights
* :ref:`full_layer_type <full-layer>` - Standard dense layer
