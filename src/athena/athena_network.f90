module athena__network
  !! Module containing the network class used to define a neural network
  !!
  !! This module contains the types and interfaces for the network class used
  !! to define a neural network.
  !! The network class is used to define a neural network with overloaded
  !! procedures for training, testing, predicting, and updating the network.
  !! The network class is also used to define the network structure and
  !! compile the network with an optimiser, loss function, and accuracy
  !! function.
  use coreutils, only: real32
  use graphstruc, only: graph_type
  use athena__metrics, only: metric_dict_type
  use athena__optimiser, only: base_optimiser_type
  use athena__loss, only: base_loss_type
  use athena__accuracy, only: comp_acc_func => compute_accuracy_function
  use athena__base_layer, only: base_layer_type, learnable_layer_type
  use diffstruc, only: array_type, discard_sources
  use athena__misc_types, only: &
       onnx_node_type, onnx_initialiser_type, onnx_tensor_type
  use athena__container_layer, only: container_layer_type
  use athena__diffstruc_extd, only: array_ptr_type
  implicit none


  private

  public :: network_type


  type :: network_type
     !! Type for defining a neural network with overloaded procedures
     character(len=:), allocatable :: name
     !! Name of the network
     real(real32) :: accuracy_val = 0._real32, loss_val = huge(1._real32)
     !! Accuracy and loss of the network
     integer :: batch_size = 0
     !! Batch size
     integer :: epoch = 0
     !! Epoch number
     integer :: num_layers = 0
     !! Number of layers
     integer :: num_outputs = 0
     !! Number of outputs
     integer :: num_params = 0
     !! Number of parameters
     logical :: compiled = .false.
     !! Boolean flag for whether the network is compiled
     logical :: owns_params = .false.
     !! Boolean flag for whether the network owns its parameters
     logical :: use_graph_input = .false.
     !! Boolean flag for graph input
     logical :: use_graph_output = .false.
     !! Boolean flag for graph output
     class(base_optimiser_type), allocatable :: optimiser
     !! Optimiser for the network
     class(base_loss_type), allocatable :: loss
     !! Loss method for the network
     type(metric_dict_type), dimension(2) :: metrics
     !! Metrics for the network
     type(container_layer_type), allocatable, dimension(:) :: model
     !! Model layers
     character(len=:), allocatable :: loss_method, accuracy_method
     !! Loss and accuracy method names
     procedure(comp_acc_func), nopass, pointer :: get_accuracy => null()
     !! Pointer to accuracy function
     integer, dimension(:), allocatable :: vertex_order
     !! Order of vertices
     integer, dimension(:), allocatable :: root_vertices, leaf_vertices
     !! Root and output vertices
     type(graph_type) :: auto_graph
     !! Graph structure for the network

     ! Pre-computed forward pass navigation (populated during compile)
     integer, dimension(:), allocatable :: fwd_layer_id
     !! Layer ID for each vertex in forward order
     integer, dimension(:), allocatable :: fwd_num_inputs
     !! Number of input layers for each vertex in forward order
     integer, dimension(:), allocatable :: fwd_parent_id
     !! Parent layer ID for single-input vertices
     integer, dimension(:), allocatable :: fwd_layer_type
     !! Layer type: 0=input, 1=merge, 2=default

     ! Pre-computed parameter segment layout (populated during compile)
     integer :: param_num_segments = 0
     !! Number of parameter segments
     type(parameter_segment), dimension(:), allocatable :: param_segments
     !! Parameter segments

     type(array_type), dimension(:,:), allocatable :: input_array
     !! Input array for the network
     logical :: input_array_owned = .false.
     !! Whether the input records were created here and must be released
     type(graph_type), dimension(:,:), allocatable :: input_graph
     !! Input graph for the network
     type(array_type), dimension(:,:), allocatable :: expected_array
     !! Expected output array for the network
#ifdef __INTEL_LLVM_COMPILER
     type(array_type), dimension(:,:), pointer :: batch_input => null()
#else
     type(array_type), dimension(:,:), allocatable :: batch_input
#endif
     !! Append-only input records for real-valued batches, retained while a
     !! live graph may reference them
     integer :: batch_input_next = 0
     !! Index of the last appended batch-input record
     type(array_type), dimension(:,:), allocatable :: expected_scratch
     !! Reused expected records for loss evaluation
   contains
     procedure, pass(this) :: print
     !! Print the network to file
     procedure, pass(this) :: print_summary
     !! Print a summary of the network architecture
     procedure, pass(this) :: read
     !! Read the network from a file
     procedure, pass(this) :: save_model_state
     !! Save learnable parameters and persistent buffers to a binary file
     procedure, pass(this) :: load_model_state
     !! Load learnable parameters and persistent buffers from a binary file
     procedure, pass(this) :: save_checkpoint
     !! Save model state, optimiser state, and training metadata
     procedure, pass(this) :: load_checkpoint
     !! Load model state, optimiser state, and training metadata
     procedure, pass(this), private :: read_network_settings
     !! Read network settings from a file
     procedure, pass(this), private :: read_optimiser_settings
     !! Read optimiser settings from a file
     procedure, pass(this) :: build_from_onnx
     !! Build network from ONNX nodes and initialisers
     procedure, pass(this) :: add_layer
     !! Add a base layer to the network
     procedure, pass(this) :: add_container
     !! Add a container layer to the network
     generic :: add => add_layer, add_container
     !! Add a layer or container layer to the network
     procedure, pass(this) :: reset
     !! Reset the network
     procedure, pass(this) :: compile
     !! Compile the network
     procedure, pass(this) :: set_batch_size
     !! Set batch size
     procedure, pass(this) :: set_metrics
     !! Set network metrics
     procedure, pass(this) :: set_loss
     !! Set network loss method
     procedure, pass(this) :: set_accuracy
     !! Set network accuracy method
     procedure, pass(this) :: reset_state
     !! Reset hidden state of recurrent layers
     procedure, pass(this) :: set_training_mode
     !! Set training mode for layers with training/inference-specific behaviour
     procedure, pass(this) :: set_inference_mode
     !! Set inference mode for layers with training/inference-specific behaviour
     procedure, pass(this), private :: restore_mode
     !! Reset the training/inference mode of layers to the values stored in mode_store.

     procedure, pass(this) :: save_input => save_input_to_network
     !! Convert and save polymorphic input to array or graph
     procedure, pass(this) :: save_output => save_output_to_network
     !! Convert and save polymorphic output to array or graph

     procedure, pass(this) :: layer_from_id
     !! Get the layer of the network from its ID
     procedure, pass(this), private :: leaf_layer_id
     !! Resolve a leaf position to its stable layer ID

     procedure, pass(this) :: train
     !! Train the network
     procedure, pass(this) :: test
     !! Test the network

     procedure, pass(this) :: predict_real
     !! Return predicted results from supplied inputs using the trained network
     procedure, pass(this) :: predict_array_from_real
     !! Return predicted results as array from supplied inputs using the trained network
     procedure, pass(this) :: predict_graph1d, predict_graph2d
     !! Return predicted results from supplied inputs using the trained network (graph input)
     procedure, pass(this) :: predict_array
     !! Predict array type output for a generic input
     procedure, pass(this) :: predict_generic
     !! Predict generic type output for a generic input
     generic :: predict => &
          predict_real, predict_graph1d, predict_graph2d, &
          predict_array, predict_array_from_real
     !! Predict function for different input types


     procedure, pass(this), private :: dfs
     !! Depth first search
     procedure, pass(this), private :: build_vertex_order
     !! Generate vertex order
     procedure, pass(this), private :: build_root_vertices
     !! Calculate root vertices
     procedure, pass(this), private :: build_leaf_vertices
     !! Calculate output vertices

     procedure, pass(this) :: reduce => network_reduction
     !! Reduce two networks down to one (i.e. add two networks - parallel)
     procedure, pass(this) :: copy => network_copy
     !! Copy a network

     procedure, pass(this) :: get_num_params
     !! Get number of learnable parameters in the network
     procedure, pass(this) :: get_params
     !! Get learnable parameters
     procedure, pass(this) :: set_params
     !! Set learnable parameters
     procedure, pass(this) :: get_gradients
     !! Get gradients of learnable parameters
     procedure, pass(this) :: set_gradients
     !! Set learnable parameter gradients
     procedure, pass(this) :: reset_gradients
     !! Reset learnable parameter gradients
     procedure, pass(this) :: get_output
     !! Get the output of the network
     procedure, pass(this) :: get_output_shape
     !! Get the output shape of the network
     procedure, pass(this) :: extract_output => extract_output_real
     !! Extract network output as real array (only works for single output layer models)

     procedure :: set_param_segments
     !! Set the parameter segments for the network
     procedure, private :: set_param_segments_container
     !! Recursively set the parameter segments for the network
     procedure, private :: get_layer_by_path
     !! Traverse container hierarchy using path to find layer


     procedure, pass(this) :: forward => forward_generic2d
     !! Forward pass for generic 2D input
     procedure, pass(this) :: forward_eval
     !! Forward pass and return pointer to output (only works for single output layer models)
     procedure, pass(this) :: forward_eval_multi
     !! Forward pass and return pointers to all leaf outputs
     procedure, pass(this) :: accuracy_eval
     !! Get the accuracy for the output
     procedure, pass(this) :: loss_eval
     !! Get the loss for the output
     procedure, pass(this) :: update
     !! Update the learnable parameters of the network based on gradients

     procedure, pass(this) :: nullify_graph
     !! Nullify graph data in the network to free memory
     procedure, pass(this) :: discard_forward_history
     !! Discard forward pass history and release the batch input records
     procedure, pass(this), private :: discard_output_history
     !! Discard the expression history held by layer outputs
     procedure, pass(this), private :: release_batch_input
     !! Release the batch input records to free memory
     procedure, pass(this), private :: release_runtime_data
     !! Release runtime arrays and temporary forward state held by a network
     procedure, pass(this), private :: release_owned_params
     !! Release parameter nodes cloned into this network by network%copy

     procedure, pass(this) :: post_epoch_hook
     !! Called after each training epoch; override in derived types for custom
     !! per-epoch callbacks (e.g. logging to Weights & Biases).

     procedure, pass(this), private :: inverse_design_real
     !! Inverse design with real inputs
     procedure, pass(this), private :: inverse_design_array_0d
     !! Inverse design with 0d array_type inputs
     procedure, pass(this), private :: inverse_design_array_2d
     !! Inverse design with 2d array_type inputs
     generic :: inverse_design => &
          inverse_design_real, inverse_design_array_0d, inverse_design_array_2d
     !! Optimise input to match a target output
  end type network_type

  interface network_type
     !! Interface for setting up the network (network initialisation)
     module function network_setup( &
          layers, &
          optimiser, loss_method, accuracy_method, &
          metrics, batch_size &
     ) result(network)
       !! Set up the network
       type(container_layer_type), dimension(:), intent(in) :: layers
       !! Layers
       class(base_optimiser_type), optional, intent(in) :: optimiser
       !! Optimiser
       class(*), optional, intent(in) :: loss_method
       !! Loss method
       character(*), optional, intent(in) :: accuracy_method
       !! Accuracy method
       class(*), dimension(..), optional, intent(in) :: metrics
       !! Metrics
       integer, optional, intent(in) :: batch_size
       !! Batch size
       type(network_type) :: network
       !! Instance of the network
     end function network_setup
  end interface network_type

  type :: parameter_segment
     integer :: depth
     !! Depth of the layer in the network
     integer, allocatable :: path(:)
     !! Path from the root to the layer in the network
     integer :: param_index
     !! Index of the parameter within the layer
     integer :: start_idx, end_idx
     !! Start and end indices of the parameter segment in the flat parameter array
     character(len=:), allocatable :: name
     !! Name of the parameter segment
     class(learnable_layer_type), pointer :: layer => null()
     !! Layer owning this segment (non-owning; rebuilt with the layout)
  end type parameter_segment

  interface
     !! Interface for setting the parameter segments for the network
     module subroutine set_param_segments(this)
       !! Set the parameter segments for the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine set_param_segments

     !! Interface for recursively setting the parameter segments for the network
     recursive module subroutine set_param_segments_container( &
          this, container, seg_count, e_idx, depth, path &
     )
       !! Recursively set the parameter segments for the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(container_layer_type), dimension(:), intent(in), target :: container
       !! Container to set segments for
       integer, intent(inout) :: seg_count
       !! Count of segments
       integer, intent(inout) :: e_idx
       !! End index of last segment
       integer, intent(in) :: depth
       !! Depth of recursion
       integer, dimension(:), intent(in) :: path
       !! Path to the current layer in the container hierarchy
     end subroutine set_param_segments_container

     !! Interface for traversing the container hierarchy using a path to find a layer
     module function get_layer_by_path(this, path) result(layer_ptr)
       !! Traverse container hierarchy using path to find layer
       class(network_type), intent(in), target :: this
       !! Instance of network
       integer, dimension(:), intent(in) :: path
       !! Path to the layer in the container hierarchy
       class(learnable_layer_type), pointer :: layer_ptr
       !! Pointer to the learnable layer found at the end of the path
     end function get_layer_by_path
  end interface

  interface
     !! Interface for printing the network to file
     module subroutine print(this, file, verbose, status, errmsg)
       !! Print the network to file
       class(network_type), intent(in) :: this
       !! Instance of the network
       character(*), intent(in) :: file
       !! File name
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(out) :: status
       !! Write status (ATHENA_MODEL_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Write error message
     end subroutine print

     !! Interface for printing a summary of the network
     module subroutine print_summary(this)
       !! Print a summary of the network architecture
       class(network_type), intent(in) :: this
       !! Instance of the network
     end subroutine print_summary

     !! Interface for reading the network from a file
     module subroutine read(this, file)
       !! Read the network from a file
       class(network_type), intent(inout) :: this
       !! Instance of the network
       character(*), intent(in) :: file
       !! File name
     end subroutine read

     !! Interface for saving learnable parameters and persistent buffers
     module subroutine save_model_state(this, file, verbose, status, errmsg)
       !! Save model state to a binary file
       class(network_type), intent(in) :: this
       !! Instance of the network
       character(*), intent(in) :: file
       !! File name
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(out) :: status
       !! Write status (ATHENA_MODEL_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Write error message
     end subroutine save_model_state

     !! Interface for loading learnable parameters and persistent buffers
     module subroutine load_model_state(this, file, verbose, status, errmsg)
       !! Load model state from a binary file
       class(network_type), intent(inout) :: this
       !! Instance of the network
       character(*), intent(in) :: file
       !! File name
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(out) :: status
       !! Read status (ATHENA_MODEL_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Read error message
     end subroutine load_model_state

     !! Interface for saving a full training checkpoint
     module subroutine save_checkpoint(this, file, verbose, status, errmsg)
       !! Save a full training checkpoint to a binary file
       class(network_type), intent(in) :: this
       !! Instance of the network
       character(*), intent(in) :: file
       !! File name
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(out) :: status
       !! Write status (ATHENA_MODEL_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Write error message
     end subroutine save_checkpoint

     !! Interface for loading a full training checkpoint
     module subroutine load_checkpoint(this, file, verbose, status, errmsg)
       !! Load a full training checkpoint from a binary file
       class(network_type), intent(inout) :: this
       !! Instance of the network
       character(*), intent(in) :: file
       !! File name
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(out) :: status
       !! Read status (ATHENA_MODEL_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Read error message
     end subroutine load_checkpoint

     !! Interface for reading network settings from a file
     module subroutine read_network_settings(this, unit)
       !! Read network settings from a file
       class(network_type), intent(inout) :: this
       !! Instance of the network
       integer, intent(in) :: unit
       !! Unit number for input
     end subroutine read_network_settings

     !! Interface for reading optimiser settings from a file
     module subroutine read_optimiser_settings(this, unit)
       !! Read optimiser settings from a file
       class(network_type), intent(inout) :: this
       !! Instance of the network
       integer, intent(in) :: unit
       !! Unit number for input
     end subroutine read_optimiser_settings

     !! Interface for building network from ONNX nodes and initialisers
     module subroutine build_from_onnx( &
          this, nodes, initialisers, inputs, value_info, verbose, &
          status, errmsg &
     )
       !! Build network from ONNX nodes and initialisers
       class(network_type), intent(inout) :: this
       !! Instance of the network
       type(onnx_node_type), dimension(:), intent(in) :: nodes
       !! Array of ONNX nodes
       type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
       !! Array of ONNX initialisers
       type(onnx_tensor_type), dimension(:), intent(in) :: inputs
       !! Array of ONNX input tensors
       type(onnx_tensor_type), dimension(:), intent(in) :: value_info
       !! Array of ONNX value info tensors
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(out) :: status
       !! Import status (ATHENA_ONNX_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Import error message
     end subroutine build_from_onnx

     !! Interface for adding a base layer to the network
     module subroutine add_layer(this, layer, input_list, output_list, operator)
       !! Add a base layer to the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(base_layer_type), intent(in) :: layer
       !! Layer to add
       integer, dimension(:), intent(in), optional :: input_list, output_list
       !! Input and output list
       class(*), optional, intent(in) :: operator
       !! Operator
     end subroutine add_layer

     !! Interface for adding a container layer to the network
     module subroutine add_container( &
          this, container, input_list, output_list, operator &
     )
       !! Add a container layer to the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       type(container_layer_type), intent(in) :: container
       !! Container layer to add
       integer, dimension(:), intent(in), optional :: input_list, output_list
       !! Input and output list
       class(*), optional, intent(in) :: operator
       !! Operator
     end subroutine add_container

     !! Interface for resetting the network
     module subroutine reset(this)
       !! Reset the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine reset

     !! Interface for compiling the network
     module subroutine compile( &
          this, optimiser, loss_method, accuracy_method, &
          metrics, batch_size, check_shapes, verbose &
     )
       !! Compile the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(base_optimiser_type), optional, intent(in) :: optimiser
       !! Optimiser
       class(*), optional, intent(in) :: loss_method
       !! Loss method
       character(*), optional, intent(in) :: accuracy_method
       !! Accuracy method
       class(*), dimension(..), optional, intent(in) :: metrics
       !! Metrics
       integer, optional, intent(in) :: batch_size
       !! Batch size
       logical, optional, intent(in) :: check_shapes
       !! Whether to check input shapes
       integer, optional, intent(in) :: verbose
       !! Verbosity level
     end subroutine compile

     !! Interface for setting batch size
     module subroutine set_batch_size(this, batch_size)
       !! Set batch size
       class(network_type), intent(inout) :: this
       !! Instance of the network
       integer, intent(in) :: batch_size
       !! Batch size
     end subroutine set_batch_size

     !! Interface for setting network metrics
     module subroutine set_metrics(this, metrics)
       !! Set network metrics
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(*), dimension(..), intent(in) :: metrics
       !! Metrics
     end subroutine set_metrics

     !! Interface for setting network loss method
     module subroutine set_loss(this, loss_method, verbose)
       !! Set network loss method
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(*), intent(in) :: loss_method
       !! Loss method
       integer, optional, intent(in) :: verbose
       !! Verbosity level
     end subroutine set_loss

     !! Interface for setting network accuracy method
     module subroutine set_accuracy(this, accuracy_method, verbose)
       !! Set network accuracy method
       class(network_type), intent(inout) :: this
       !! Instance of the network
       character(*), intent(in) :: accuracy_method
       !! Accuracy method
       integer, optional, intent(in) :: verbose
       !! Verbosity level
     end subroutine set_accuracy

     !! Interface for resetting state of recurrent layers
     module subroutine reset_state(this)
       !! Reset hidden state of recurrent layers
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine reset_state

     module subroutine set_training_mode(this, mode_store, layer_indices)
       !! Put the network in training mode.
       !! Layers such as dropout and batch normalisation use their training
       !! behaviour after this call.
       class(network_type), intent(inout) :: this
       !! Instance of the network
       logical, dimension(:), allocatable, intent(out), optional :: mode_store
       !! Optional array to store the training mode of each layer
       integer, dimension(:), intent(in), optional :: layer_indices
       !! Optional array of layer indices to set to training mode.
     end subroutine set_training_mode

     module subroutine set_inference_mode(this, mode_store, layer_indices)
       !! Put the network in inference mode.
       !! Layers such as dropout and batch normalisation use their inference
       !! behaviour after this call.
       class(network_type), intent(inout) :: this
       !! Instance of the network
       logical, dimension(:), allocatable, intent(out), optional :: mode_store
       !! Optional array to store the training mode of each layer
       integer, dimension(:), intent(in), optional :: layer_indices
       !! Optional array of layer indices to set to inference mode.
     end subroutine set_inference_mode

     module subroutine restore_mode(this, mode_store)
       !! Restore the training/inference mode of layers to the values stored in
       !! mode_store. This is used after temporarily switching
       !! modes for prediction or evaluation on a training batch.
       class(network_type), intent(inout) :: this
       !! Instance of the network
       logical, dimension(:), intent(in) :: mode_store
     end subroutine restore_mode

     !! Interface for saving input to network
     module function save_input_to_network( this, input ) result(num_samples)
       !! Convert and save polymorphic input to array or graph
       class(network_type), intent(inout) :: this
       !! Instance of network
       class(*), dimension(..), intent(in) :: input
       !! Input
       integer :: num_samples
       !! Number of samples
     end function save_input_to_network

     !! Interface for saving output to network
     module subroutine save_output_to_network( this, output )
       !! Convert and save polymorphic output to array or graph
       class(network_type), intent(inout) :: this
       !! Instance of network
       class(*), dimension(:,:), intent(in) :: output
       !! Output
     end subroutine save_output_to_network

     module function layer_from_id(this, id) result(layer)
       !! Get the layer of the network from its ID
       class(network_type), intent(in), target :: this
       !! Instance of the network
       integer, intent(in) :: id
       !! Layer ID
       class(base_layer_type), pointer :: layer
       !! Layer pointer
     end function layer_from_id

     pure module function leaf_layer_id(this, index) result(layer_id)
       !! Resolve a leaf position to its stable layer ID
       class(network_type), intent(in) :: this
       !! Instance of the network
       integer, intent(in) :: index
       !! Leaf position
       integer :: layer_id
       !! Stable layer ID
     end function leaf_layer_id

     !! Interface for training the network
     module subroutine train( &
          this, input, output, num_epochs, batch_size, &
          plateau_threshold, shuffle_batches, batch_print_step, verbose, &
          print_precision, scientific_print, early_stopping, &
          val_input, val_output &
     )
       !! Train the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(*), dimension(..), intent(in) :: input
       !! Input data
       class(*), dimension(:,:), intent(in) :: output
       !! Expected output data (data labels)
       integer, intent(in) :: num_epochs
       !! Number of additional epochs to train for, starting from the current
       !! epoch
       integer, optional, intent(in) :: batch_size
       !! Batch size (DEPRECATED)
       real(real32), optional, intent(in) :: plateau_threshold
       !! Threshold for checking learning plateau
       logical, optional, intent(in) :: shuffle_batches
       !! Shuffle batch order
       integer, optional, intent(in) :: batch_print_step
       !! Print step for batch
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       integer, optional, intent(in) :: print_precision
       !! Number of decimal places to print for training metrics
       logical, optional, intent(in) :: scientific_print
       !! Whether to print training metrics in scientific notation
       logical, optional, intent(in) :: early_stopping
       !! Whether to stop training early if learning plateau is detected
       class(*), dimension(..), optional, intent(in) :: val_input
       !! Validation input data
       class(*), dimension(:,:), optional, intent(in) :: val_output
       !! Validation expected output data
     end subroutine train

     !! Interface for testing the network
     module subroutine test(this, input, output, verbose)
       !! Test the network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(*), dimension(..), intent(in) :: input
       !! Input data
       class(*), dimension(:,:), intent(in) :: output
       !! Expected output data (data labels)
       integer, optional, intent(in) :: verbose
       !! Verbosity level
     end subroutine test

     !! Interface for returning predicted results from supplied inputs
     !! using the trained network
     module function predict_real(this, input, verbose) result(output)
       !! Get predicted results from supplied inputs using the trained network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       real(real32), dimension(..), intent(in) :: input
       !! Input data
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       real(real32), dimension(:,:), allocatable :: output
       !! Predicted output data
     end function predict_real

     module function predict_array_from_real( &
          this, input, output_as_array, verbose &
     ) result(output)
       !! Get predicted results as array from supplied inputs using the trained network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       class(*), dimension(..), intent(in) :: input
       !! Input data
       logical, intent(in) :: output_as_array
       !! Whether to output as array
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(array_type), dimension(:,:), allocatable :: output
       !! Predicted output data as array
     end function predict_array_from_real

     !! Interface for returning predicted results from supplied inputs
     !! using the trained network (graph input)
     module function predict_graph1d(this, input, verbose) result(output)
       !! Get predicted results from supplied inputs using the trained network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       type(graph_type), dimension(:), intent(in) :: input
       !! Input data
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(graph_type), dimension(size(this%leaf_vertices),size(input)) :: &
            output
       !! Predicted output data
     end function predict_graph1d
     module function predict_graph2d(this, input, verbose) result(output)
       !! Get predicted results from supplied inputs using the trained network
       class(network_type), intent(inout) :: this
       !! Instance of the network
       type(graph_type), dimension(:,:), intent(in) :: input
       !! Input data
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(graph_type), dimension(size(this%leaf_vertices),size(input, 2)) :: &
            output
       !! Predicted output data
     end function predict_graph2d

     module function predict_array( this, input, verbose ) &
          result(output)
       !! Predict the output for a generic input
       class(network_type), intent(inout) :: this
       !! Instance of network
       class(array_type), dimension(..), intent(in) :: input
       !! Input graph
       integer, intent(in), optional :: verbose
       !! Verbosity level
       type(array_type), dimension(:,:), allocatable :: output
     end function predict_array

     module function predict_generic( this, input, verbose, output_as_graph ) &
          result(output)
       !! Predict the output for a generic input
       class(network_type), intent(inout) :: this
       !! Instance of network
       class(*), dimension(:,:), intent(in) :: input
       !! Input graph
       integer, intent(in), optional :: verbose
       !! Verbosity level
       logical, intent(in), optional :: output_as_graph
       !! Boolean whether to output as graph
       class(*), dimension(:,:), allocatable :: output
     end function predict_generic

     !! Interface for updating the learnable parameters of the network
     !! based on gradients
     module subroutine update(this)
       !! Update the learnable parameters of the network based on gradients
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine update

     !! Interface for generating vertex order
     module subroutine build_vertex_order(this)
       !! Generate vertex order
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine build_vertex_order

     !! Interface for depth first search
     recursive module subroutine dfs( &
          this, vertex_index, visited, order, order_index &
     )
       !! Depth first search
       class(network_type), intent(in) :: this
       !! Instance of the network
       integer, intent(in) :: vertex_index
       !! Vertex index
       logical, dimension(this%auto_graph%num_vertices), intent(inout) :: &
            visited
       !! Visited vertices
       integer, dimension(this%auto_graph%num_vertices), intent(inout) :: order
       !! Order of vertices
       integer, intent(inout) :: order_index
       !! Index of order
     end subroutine dfs

     !! Interface for calculating root vertices
     module subroutine build_root_vertices(this)
       !! Calculate root vertices
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine build_root_vertices

     !! Interface for calculating output vertices
     module subroutine build_leaf_vertices(this)
       !! Calculate output vertices
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine build_leaf_vertices

     !! Interface for reducing two networks down to one
     !! (i.e. add two networks - parallel)
     module subroutine network_reduction(this, source)
       !! Reduce two networks down to one (i.e. add two networks - parallel)
       class(network_type), intent(inout) :: this
       !! Instance of the network
       type(network_type), intent(in) :: source
       !! Source network
     end subroutine network_reduction

     !! Interface for copying a network
     module subroutine network_copy(this, source)
       !! Copy a network
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       type(network_type), intent(in), target :: source
       !! Source network
     end subroutine network_copy

     !! Interface for getting number of learnable parameters in the network
     pure module function get_num_params(this) result(num_params)
       !! Get number of learnable parameters in the network
       class(network_type), intent(in) :: this
       !! Instance of the network
       integer :: num_params
       !! Number of parameters
     end function get_num_params

     !! Interface for getting learnable parameters
     pure module function get_params(this) result(params)
       !! Get learnable parameters
       class(network_type), intent(in) :: this
       !! Instance of the network
       real(real32), dimension(this%num_params) :: params
       !! Learnable parameters
     end function get_params

     !! Interface for setting learnable parameters
     module subroutine set_params(this, params)
       !! Set learnable parameters
       class(network_type), intent(inout) :: this
       !! Instance of the network
       real(real32), dimension(this%num_params), intent(in) :: params
       !! Learnable parameters
     end subroutine set_params

     !! Interface for getting gradients of learnable parameters
     pure module function get_gradients(this) result(gradients)
       !! Get gradients of learnable parameters
       class(network_type), intent(in) :: this
       !! Instance of the network
       real(real32), dimension(this%num_params) :: gradients
       !! Gradients
     end function get_gradients

     !! Interface for setting learnable parameter gradients
     module subroutine set_gradients(this, gradients)
       !! Set learnable parameter gradients
       class(network_type), intent(inout) :: this
       !! Instance of the network
       real(real32), dimension(..), intent(in) :: gradients
       !! Gradients
     end subroutine set_gradients

     !! Interface for resetting learnable parameter gradients
     module subroutine reset_gradients(this)
       !! Reset learnable parameter gradients
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine reset_gradients

     module function get_output(this) result(output)
       class(network_type), intent(in) :: this
       !! Instance of the network
       type(array_type), dimension(:,:), allocatable :: output
       !! Output
     end function get_output

     module function get_output_shape(this) result(output_shape)
       class(network_type), intent(in) :: this
       !! Instance of the network
       integer, dimension(2) :: output_shape
       !! Output shape
     end function get_output_shape

     module subroutine extract_output_real(this, output)
       class(network_type), intent(in) :: this
       !! Instance of network
       real(real32), dimension(..), allocatable, intent(out) :: output
       !! Output
     end subroutine extract_output_real

     module function accuracy_eval(this, output, start_index, end_index) &
          result(accuracy)
       !! Get the accuracy for the output
       class(network_type), intent(in) :: this
       !! Instance of network
       class(*), dimension(:,:), intent(in) :: output
       !! Output
       integer, intent(in) :: start_index, end_index
       !! Start and end batch indices
       real(real32) :: accuracy
       !! Accuracy value
     end function accuracy_eval

     module function loss_eval(this, start_index, end_index) result(loss)
       !! Get the loss for the output
       ! Arguments
       class(network_type), intent(inout), target :: this
       !! Instance of network
       integer, intent(in) :: start_index, end_index
       !! Start and end batch indices

       type(array_type), pointer :: loss
     end function loss_eval

     !! Interface for forward pass
     module subroutine forward_generic2d(this, input, input_requires_grad)
       !! Forward pass for generic 2D input
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       class(*), dimension(:,:), intent(in) :: input
       !! Input data
       logical, intent(in), optional :: input_requires_grad
       !! Boolean whether the input requires gradient. Default is .false.
     end subroutine forward_generic2d

     module function forward_eval(this, input, input_requires_grad) result(output)
       !! Forward pass evaluation
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       class(*), dimension(:,:), intent(in) :: input
       !! Input data
       logical, intent(in), optional :: input_requires_grad
       !! Boolean whether the input requires gradient. Default is .false.
       type(array_type), pointer :: output(:,:)
       !! Output data
     end function forward_eval

     module function forward_eval_multi(this, input, input_requires_grad) result(output)
       !! Forward pass evaluation for multiple outputs
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       class(*), dimension(:,:), intent(in) :: input
       !! Input data
       logical, intent(in), optional :: input_requires_grad
       !! Boolean whether the input requires gradient. Default is .false.
       type(array_ptr_type), pointer :: output(:)
       !! Output data
     end function forward_eval_multi

     module subroutine nullify_graph(this)
       !! Nullify graph data in the network to free memory
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine nullify_graph

     module subroutine discard_forward_history(this)
       !! Discard the forward pass history and release the batch input records
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine discard_forward_history

     module subroutine discard_output_history(this)
       !! Release the forward expression trees held by layer outputs
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine discard_output_history

     module subroutine release_batch_input(this)
       !! Release the batch input records to free memory
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine release_batch_input

     module subroutine release_runtime_data(this)
       !! Release runtime arrays and temporary forward state held by a network
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine release_runtime_data

     module subroutine release_owned_params(this)
       !! Release parameter nodes cloned into this network by network%copy
       class(network_type), intent(inout) :: this
       !! Instance of the network
     end subroutine release_owned_params

     module subroutine post_epoch_hook(this, epoch, loss, accuracy)
       !! Hook called after each training epoch.
       !! The default implementation is a no-op; override in a derived type to
       !! add custom per-epoch behaviour (e.g. W&B metric logging).
       class(network_type), intent(inout) :: this
       !! Instance of the network
       integer, intent(in) :: epoch
       !! Current epoch number (1-based)
       real(real32), intent(in) :: loss
       !! Current loss value
       real(real32), intent(in) :: accuracy
       !! Current accuracy value
     end subroutine post_epoch_hook

     module function inverse_design_real( &
          this, target, x_init, optimiser, steps &
     ) result(x_opt)
       !! Optimise input to match a target output (real inputs)
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       real(real32), dimension(:,:), intent(in) :: target
       !! Target output values
       real(real32), dimension(:,:), intent(in) :: x_init
       !! Initial input values
       class(base_optimiser_type), optional, intent(in) :: optimiser
       !! Optimiser for input updates (defaults to network optimiser)
       integer, intent(in) :: steps
       !! Number of optimisation iterations
       real(real32), dimension(size(x_init,1), size(x_init,2)) :: x_opt
       !! Optimised input
     end function inverse_design_real

     module function inverse_design_array_0d( &
          this, target, x_init, optimiser, steps &
     ) result(x_opt)
       !! Optimise input to match a target output (array_type inputs)
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       type(array_type), intent(in) :: target
       !! Target output values
       type(array_type), intent(in) :: x_init
       !! Initial input values
       class(base_optimiser_type), optional, intent(in) :: optimiser
       !! Optimiser for input updates (defaults to network optimiser)
       integer, intent(in) :: steps
       !! Number of optimisation iterations
       type(array_type) :: x_opt
       !! Optimised input
     end function inverse_design_array_0d

     module function inverse_design_array_2d( &
          this, target, x_init, optimiser, steps &
     ) result(x_opt)
       !! Optimise input to match a target output (array_type inputs)
       class(network_type), intent(inout), target :: this
       !! Instance of the network
       type(array_type), dimension(:,:), intent(in) :: target
       !! Target output values
       type(array_type), dimension(:,:), intent(in) :: x_init
       !! Initial input values
       class(base_optimiser_type), optional, intent(in) :: optimiser
       !! Optimiser for input updates (defaults to network optimiser)
       integer, intent(in) :: steps
       !! Number of optimisation iterations
       type(array_type), dimension(size(x_init,1), size(x_init,2)) :: x_opt
       !! Optimised input
     end function inverse_design_array_2d
  end interface

  interface get_sample
     module function get_sample_ptr( &
          input, start_index, end_index, batch_size &
     ) result(sample_ptr)
       !! Get a sample from a rank
       implicit none
       ! Arguments
       integer, intent(in) :: start_index, end_index
       !! Start and end indices
       integer, intent(in) :: batch_size
       !! Batch size
       real(real32), dimension(..), contiguous, intent(in), target :: input
       !! Input array
       ! Local variables
       real(real32), pointer :: sample_ptr(:,:)
       !! Pointer to sample
     end function get_sample_ptr
     module function get_sample_array( &
          input, start_index, end_index, batch_size, as_graph&
     ) result(sample)
       !! Get sample for mixed input
       integer, intent(in) :: start_index, end_index
       !! Start and end indices
       integer, intent(in) :: batch_size
       !! Batch size
       class(array_type), dimension(:,:), intent(in) :: input
       !! Input array
       logical, intent(in) :: as_graph
       !! Boolean whether to treat the input as a graph
       type(array_type), dimension(:,:), allocatable :: sample
       !! Sample array
     end function get_sample_array
     module function get_sample_graph1d( &
          input, start_index, end_index, batch_size &
     ) result(sample)
       !! Get sample for graph input
       integer, intent(in) :: start_index, end_index
       !! Start and end indices
       integer, intent(in) :: batch_size
       !! Batch size
       class(graph_type), dimension(:), intent(in) :: input
       !! Input array
       type(graph_type), dimension(1, batch_size) :: sample
       !! Sample array
     end function get_sample_graph1d
     module function get_sample_graph2d( &
          input, start_index, end_index, batch_size &
     ) result(sample)
       !! Get sample for graph input
       integer, intent(in) :: start_index, end_index
       !! Start and end indices
       integer, intent(in) :: batch_size
       !! Batch size
       class(graph_type), dimension(:,:), intent(in) :: input
       !! Input array
       type(graph_type), dimension(size(input,1), batch_size) :: sample
       !! Sample array
     end function get_sample_graph2d
  end interface get_sample

end module athena__network
