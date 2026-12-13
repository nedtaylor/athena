.. _orthogonal-attention-layer:

Orthogonal Attention Layer
==========================

``orthogonal_attention_layer_type``

.. code-block:: fortran

  orthogonal_attention_layer_type(
    num_outputs,
    num_basis,
    num_inputs=...,
    use_bias=.true.,
    activation="none",
    kernel_initialiser=...,
    bias_initialiser=...
  )


The ``orthogonal_attention_layer_type`` derived type implements the paper's
orthogonal-attention update (Eq. 5) of Xiao et al., *Improved Operator Learning
by Orthogonal Attention* (arXiv:2310.12487), for a single-channel input,
followed by athena's affine readout and activation. The layer projects the input
onto a learned orthonormal basis, applies a learnable positive gain per mode,
adds the input residual, and maps the result through a projection and activation:

.. math::

   \mathbf{c} = \mathbf{\Phi}^T \mathbf{u}, \qquad
   \mathbf{g} = \operatorname{softplus}(\mathbf{\mu})

.. math::

   \mathbf{v} = \sigma\left(
   \mathbf{W}\left(\mathbf{\Phi}\,\operatorname{diag}(\mathbf{g})\,
   \mathbf{c} + \mathbf{u}\right) + \mathbf{b}
   \right)

where:

* :math:`\mathbf{u} \in \mathbb{R}^{n_{in}}` is the input sampled on a grid
* :math:`\mathbf{\Phi} \in \mathbb{R}^{n_{in} \times k}` is the orthonormal basis obtained by modified Gram-Schmidt orthogonalisation of the basis weights :math:`\mathbf{B}`
* :math:`\mathbf{c} \in \mathbb{R}^{k}` are the spectral coefficients in that basis
* :math:`\mathbf{\mu} \in \mathbb{R}^{k}` is a learnable per-mode log-gain, initialised to zero
* :math:`\mathbf{g} = \operatorname{softplus}(\mathbf{\mu})` is the positive per-mode gain
* :math:`\mathbf{W} \in \mathbb{R}^{n_{out} \times n_{in}}` is the output projection
* :math:`\mathbf{b} \in \mathbb{R}^{n_{out}}` is the bias vector when ``use_bias=.true.``
* :math:`\sigma` is the activation function

There are no query, key, value, or softmax-attention matrices. The post-residual
projection :math:`\mathbf{W}` and the activation represent the paper's
FFN/output map. The modified Gram-Schmidt construction of :math:`\mathbf{\Phi}`
is a standalone analogue of the paper's orthogonalisation of NN features.

Arguments
---------

* **num_outputs** (``integer``): Number of output discretisation points.
* **num_basis** (``integer``): Number of orthogonal basis functions, :math:`k`.
* **num_inputs** (``integer``): Number of input discretisation points. If not provided, it is inferred when the layer is initialised.
* **use_bias** (``logical``): If ``.false.``, the layer will not use a bias term. Default: ``.true.``.
* **activation** (``class(*)``): Activation function for the layer.

  * Accepts ``character(*)`` or ``class(base_actv_type)``.
  * See :ref:`Activation Functions <activation-functions>` for available options.
  * Default: ``none_actv_type``.

* **kernel_initialiser** (``class(*)``): Initialiser for :math:`\mathbf{B}` and :math:`\mathbf{W}` (see :ref:`Initialisers <initialisers>`). The per-mode log-gain :math:`\mathbf{\mu}` is always initialised to zero.

  * If ``activation`` is ``selu_actv_type``, default: ``lecun_normal_init_type``.
  * If ``activation`` is a version of ``relu_actv_type``, default: ``he_normal_init_type``.
  * For all other activations, default: ``glorot_uniform_init_type``.

* **bias_initialiser** (``class(*)``): Initialiser for the bias (see :ref:`Initialisers <initialisers>`). Default: ``zeros_init_type``.

Shape
-----

* Input: ``(num_inputs, batch_size)``.
* Output: ``(num_outputs, batch_size)``.

Parameters
----------

The layer contains the following learnable parameters:

* **B**: Basis weight matrix of shape ``(num_inputs, num_basis)``.
* **mu**: Per-mode log-gain vector of shape ``(num_basis)``.
* **W**: Output projection matrix of shape ``(num_outputs, num_inputs)``.
* **b**: Bias vector of shape ``(num_outputs)`` when ``use_bias=.true.``.

The following tensor is derived from the basis weights and rebuilt during forward propagation:

* **Phi**: Orthogonal basis of shape ``(num_inputs, num_basis)``.

Total learnable parameters:

* With bias: ``num_inputs * num_basis + num_basis + num_outputs * num_inputs + num_outputs``
* Without bias: ``num_inputs * num_basis + num_basis + num_outputs * num_inputs``

Examples
--------

**Basic orthogonal attention block:**

.. code-block:: fortran

   use athena
   type(network_type) :: network

   call network%add(orthogonal_attention_layer_type( &
        num_inputs=128, &
        num_outputs=128, &
        num_basis=16, &
        activation="relu" &
   ))

**Orthogonal attention stack with dense readout:**

.. code-block:: fortran

   call network%add(orthogonal_attention_layer_type( &
        num_inputs=256, &
        num_outputs=256, &
        num_basis=32, &
        activation="swish" &
   ))
   call network%add(orthogonal_attention_layer_type( &
        num_outputs=128, &
        num_basis=16, &
        activation="swish" &
   ))
   call network%add(full_layer_type( &
        num_outputs=1, &
        activation="none" &
   ))

Notes
-----

* ``num_basis`` controls the rank of the orthogonal projection used to approximate the global interaction.
* The per-mode gain is constrained positive through ``softplus(mu)``; ``mu`` starts at zero so the initial gain is ``log(2)``.
* The layer includes the paper's input residual before the output projection: ``W (Phi diag(softplus(mu)) Phi^T u + u) + b``.
* Single-channel reductions: the paper's pointwise LayerNorm is degenerate for one channel and is omitted; the paper's FFN is represented by the readout ``W`` + activation; ``w_V`` is a scalar for single-channel input and is absorbed into ``mu``.
* ``Phi`` is obtained by Gram-Schmidt of ``B`` rather than the paper's EMA-covariance eigenbasis, so mode ordering and truncation can differ.
* Legacy text or ONNX checkpoints containing ``key_dim`` are rejected; re-export them with the current parameter layout.
* This layer is useful when you want an operator-style global coupling block without fixing a spectral basis analytically.

See Also
--------

* :ref:`orthogonal_nop_block_type <orthogonal-nop-block>` - Orthogonal neural operator block with spectral mixing on the same learned basis
* :ref:`neural_operator_layer_type <neural-operator-layer>` - Simpler mean-field neural operator layer
* :ref:`fixed_lno_layer_type <fixed-lno-layer>` - Laplace neural operator layer with fixed encoder/decoder bases and spectral mixing
* :ref:`full_layer_type <full-layer>` - Standard dense layer
