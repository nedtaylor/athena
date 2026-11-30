submodule(athena__network) athena__network_submodule_inference
  !! Submodule containing inference implementations for the network module
  use coreutils, only: stop_program
  use athena__loss, only: release_loss
  use athena__diffstruc_extd, only: release_data

contains

!###############################################################################
  module subroutine test( &
       this, input, output, verbose &
  )
    !! Test the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), dimension(..), intent(in) :: input
    !! Input data
    class(*), dimension(:,:), intent(in) :: output
    !! Output data
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: l, sample, num_samples
    !! Loop index
    integer :: verbose_
    !! Verbosity level
    logical :: use_accuracy
    !! Whether accuracy evaluation is available
    real(real32) :: acc_val, loss_val
    !! Loss and accuracy
    class(*), allocatable, dimension(:,:) :: data_poly
    !! Polymorphic data array
    type(array_type), pointer :: loss => null()
    !! Loss
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if
    use_accuracy = associated(this%get_accuracy)

    if(allocated(this%leaf_vertices))then
       if(size(this%leaf_vertices,1).gt.1)then
          call stop_program( &
               "test only supports single-output networks; use &
               &forward_eval_multi/get_output for multiple outputs" &
          )
          return
       end if
    end if

    do l = 1, size(this%metrics,dim=1)
       this%metrics(l)%val = 0._real32
    end do
    loss_val  = 0._real32
    acc_val = 0._real32


    num_samples = this%save_input( input )
    ! The loss path reads this%expected_array, so it must be refreshed with the
    ! test labels; otherwise accuracy (which uses the output argument directly)
    ! and loss are evaluated against different targets.
    call this%save_output( output )


    !---------------------------------------------------------------------------
    ! Reset batch size for testing
    !---------------------------------------------------------------------------
    call this%set_batch_size(1)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)


    !---------------------------------------------------------------------------
    ! Testing loop
    !---------------------------------------------------------------------------
    test_loop1: do sample = 1, num_samples

       ! Forward pass
       !------------------------------------------------------------------------
       select case(this%use_graph_input)
       case(.true.)
          data_poly = get_sample( &
               this%input_graph, sample, sample, 1 &
          )
       case default
          data_poly = get_sample_array( &
               this%input_array, sample, sample, 1, &
               as_graph = .false. &
          )
       end select
       call this%forward(data_poly)

       ! Compute loss and accuracy (for monitoring)
       !------------------------------------------------------------------------
       loss => this%loss_eval(sample, sample)
       loss_val = sum(loss%val)
       call release_loss(loss)
       call discard_forward_history(this)
       call release_data(data_poly)
       if(use_accuracy)then
          acc_val = this%accuracy_eval(output, sample, sample)
          this%metrics(2)%val = this%metrics(2)%val + acc_val
       end if
       this%metrics(1)%val = this%metrics(1)%val + loss_val

    end do test_loop1


    ! Normalise metrics by number of samples
    !---------------------------------------------------------------------------
    if(use_accuracy)then
       this%accuracy_val = this%metrics(2)%val / real(num_samples, real32)
    else
       this%accuracy_val = 0._real32
    end if
    this%loss_val     = this%metrics(1)%val / real(num_samples, real32)


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end subroutine test
!###############################################################################


!###############################################################################
  module function predict_real( &
       this, input, verbose &
  ) result(output)
    !! Predict the output for a 1D input
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    real(real32), dimension(..), intent(in) :: input
    !! Input
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    real(real32), dimension(:,:), allocatable :: output
    !! Output
    integer :: verbose_, batch_size
    !! Verbosity level
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if

    if(allocated(this%leaf_vertices))then
       if(size(this%leaf_vertices,1).gt.1)then
          call stop_program( &
               "predict_real only supports single-output networks; use &
               &forward_eval_multi/get_output for multiple outputs" &
          )
          allocate(output(0,0))
          return
       end if
    end if

    select rank(input)
    rank(2)
       batch_size = size(input,dim=2)
    rank(3)
       batch_size = size(input,dim=3)
    rank(4)
       batch_size = size(input,dim=4)
    rank(5)
       batch_size = size(input,dim=5)
    rank(6)
       batch_size = size(input,dim=6)
    rank default
       batch_size = size(input,dim=rank(input))
    end select


    !---------------------------------------------------------------------------
    ! Reset batch size for testing
    !---------------------------------------------------------------------------
    call this%set_batch_size(batch_size)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)


    !---------------------------------------------------------------------------
    ! Predict
    !---------------------------------------------------------------------------
    ! Release the previous call's records before retaining this call's input.
    call this%discard_forward_history()
    call this%forward(get_sample(input, 1, batch_size, batch_size))
    output = this%model(this%leaf_layer_id(1))%layer%output(1,1)%val


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end function predict_real
!###############################################################################


!###############################################################################
  module function predict_graph1d( this, input, verbose ) result(output)
    !! Predict the output for a graph input
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    type(graph_type), dimension(:), intent(in) :: input
    !! Input graph
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: l, s
    !! Loop index
    type(graph_type), dimension(size(this%leaf_vertices),size(input)) :: output
    !! Output graph
    integer :: verbose_ = 0, batch_size
    !! Verbosity level
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose)) verbose_ = verbose

    !---------------------------------------------------------------------------
    ! Reset batch size for testing
    !---------------------------------------------------------------------------
    batch_size = size(input)
    call this%set_batch_size(batch_size)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)


    !---------------------------------------------------------------------------
    ! Predict
    !---------------------------------------------------------------------------
    call this%forward(get_sample(input, 1, batch_size, batch_size))

    do l = 1, size(this%leaf_vertices)
       do s = 1, batch_size
          output(l,s)%num_vertices = input(s)%num_vertices
          output(l,s)%num_edges = input(s)%num_edges
          output(l,s)%num_vertex_features = &
               this%model(this%leaf_layer_id(l))%layer%output_shape(1)
          output(l,s)%num_edge_features = &
               this%model(this%leaf_layer_id(l))%layer%output_shape(2)
          output(l,s)%vertex_features = &
               this%model(this%leaf_layer_id(l))%layer%output(1,s)%val
          if(size(this%model(this%leaf_layer_id(l))%layer%output,1).eq.1)then
             output(l,s)%edge_features = input(s)%edge_features
          else
             output(l,s)%edge_features = &
                  this%model(this%leaf_layer_id(l))%layer%output(2,s)%val
          end if
       end do
    end do


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end function predict_graph1d
!-------------------------------------------------------------------------------
  module function predict_graph2d( this, input, verbose ) result(output)
    !! Predict the output for a graph input
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    type(graph_type), dimension(:,:), intent(in) :: input
    !! Input graph
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: l, s
    !! Loop index
    type(graph_type), dimension(size(this%leaf_vertices),size(input,dim=2)) :: &
         output
    !! Output graph
    integer :: verbose_ = 0, batch_size
    !! Verbosity level
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose)) verbose_ = verbose

    !---------------------------------------------------------------------------
    ! Reset batch size for testing
    !---------------------------------------------------------------------------
    batch_size = size(input, 2)
    call this%set_batch_size(batch_size)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)


    !---------------------------------------------------------------------------
    ! Predict
    !---------------------------------------------------------------------------
    call this%forward(get_sample(input, 1, batch_size, batch_size))

    do l = 1, size(this%leaf_vertices)
       do s = 1, batch_size
          output(l,s)%num_vertices = input(1,s)%num_vertices
          output(l,s)%num_edges = input(1,s)%num_edges
          output(l,s)%num_vertex_features = &
               this%model(this%leaf_layer_id(l))%layer%output_shape(1)
          output(l,s)%num_edge_features = &
               this%model(this%leaf_layer_id(l))%layer%output_shape(2)
          output(l,s)%vertex_features = &
               this%model(this%leaf_layer_id(l))%layer%output(1,s)%val
          if(size(this%model(this%leaf_layer_id(l))%layer%output,1).eq.1)then
             output(l,s)%edge_features = input(1,s)%edge_features
          else
             output(l,s)%edge_features = &
                  this%model(this%leaf_layer_id(l))%layer%output(2,s)%val
          end if
       end do
    end do


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end function predict_graph2d
!###############################################################################


!###############################################################################
  module function predict_array_from_real( this, input, output_as_array, verbose ) &
       result(output)
    !! Predict the output for a generic input
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), dimension(..), intent(in) :: input
    !! Input graph
    logical, intent(in) :: output_as_array
    !! Whether to output as array
    integer, intent(in), optional :: verbose
    !! Verbosity level

    type(array_type), dimension(:,:), allocatable :: output
    !! Predicted output

    ! Local variables
    integer :: s, i
    !! Loop index
    integer :: num_samples
    !! Number of samples
    integer :: verbose_
    !! Verbosity level
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if
    if(.not.output_as_array)then
       call stop_program("predict_array_from_real: output_as_array must be true")
       return
    end if

    if(allocated(this%leaf_vertices))then
       if(size(this%leaf_vertices,1).gt.1)then
          call stop_program( &
               "predict_array_from_real only supports single-output networks; &
               &use forward_eval_multi/get_output for multiple outputs" &
          )
          allocate(output(0,0))
          return
       end if
    end if

    !---------------------------------------------------------------------------
    ! Set number of samples for predicting
    !---------------------------------------------------------------------------
    num_samples = this%save_input( input )
    ! call this%set_batch_size(num_samples)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)

    !---------------------------------------------------------------------------
    ! Forward pass
    !---------------------------------------------------------------------------
    select case(this%use_graph_input)
    case(.true.)
       call this%forward(this%input_graph)
    case default
       call this%forward(this%input_array)
    end select


    !---------------------------------------------------------------------------
    ! Allocate output data
    !---------------------------------------------------------------------------
    allocate(output( &
         size(this%model(this%leaf_layer_id(1))%layer%output, 1), &
         size(this%model(this%leaf_layer_id(1))%layer%output, 2) &
    ))
    do s = 1, size(this%model(this%leaf_layer_id(1))%layer%output, 2)
       do i = 1, size(this%model(this%leaf_layer_id(1))%layer%output, 1)
          output(i,s) = this%model(this%leaf_layer_id(1))%layer%output(i,s)
       end do
    end do


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end function predict_array_from_real
!###############################################################################


!###############################################################################
  module function predict_array( this, input, verbose ) &
       result(output)
    !! Predict the output for a generic input
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(array_type), dimension(..), intent(in) :: input
    !! Input graph
    integer, intent(in), optional :: verbose
    !! Verbosity level

    type(array_type), dimension(:,:), allocatable :: output
    !! Predicted output

    ! Local variables
    integer :: num_samples
    !! Number of samples
    integer :: verbose_
    !! Verbosity level
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if

    if(size(this%leaf_vertices,1).gt.1)then
       call stop_program( &
            "predict_array only supports single-output networks; use &
            &forward_eval_multi/get_output for multiple outputs" &
       )
       allocate(output(0,0))
       return
    end if


    !---------------------------------------------------------------------------
    ! Set number of samples for predicting
    !---------------------------------------------------------------------------
    num_samples = this%save_input( input )
    ! call this%set_batch_size(num_samples)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)

    !---------------------------------------------------------------------------
    ! Forward pass
    !---------------------------------------------------------------------------
    select case(this%use_graph_input)
    case(.true.)
       call this%forward(this%input_graph)
    case default
       call this%forward(this%input_array)
    end select


    !---------------------------------------------------------------------------
    ! Collect the single leaf output with the standard array-output contract
    !---------------------------------------------------------------------------
    output = this%get_output()


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end function predict_array
!###############################################################################


!###############################################################################
  module function predict_generic( this, input, verbose, output_as_graph ) &
       result(output)
    !! Predict the output for a generic input
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), dimension(:,:), intent(in) :: input
    !! Input graph
    integer, intent(in), optional :: verbose
    !! Verbosity level
    logical, intent(in), optional :: output_as_graph
    !! Boolean whether to output as graph

    class(*), dimension(:,:), allocatable :: output
    !! Predicted output

    ! Local variables
    integer :: l, s
    !! Loop index
    integer :: num_samples
    !! Number of samples
    integer :: verbose_
    !! Verbosity level
    logical :: output_as_graph_
    !! Output as graph boolean
    integer, dimension(2) :: output_shape
    !! Output shape
    logical, allocatable :: mode_store(:)
    !! Storage for inference mode booleans


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if

    if(present(output_as_graph))then
       output_as_graph_ = output_as_graph
    else
       output_as_graph_ = .false.
    end if
    if(output_as_graph_.and..not.this%use_graph_output)then
       call stop_program("output_as_graph is true but network does not use &
            &graph output")
    end if
    if(.not.output_as_graph_)then
       if(size(this%leaf_vertices,1).gt.1)then
          call stop_program( &
               "predict_generic array output only supports single-output &
               &networks; use forward_eval_multi/get_output for multiple &
               &outputs" &
          )
          allocate(output(1,1), source=array_type())
          return
       end if
    end if


    !---------------------------------------------------------------------------
    ! Set number of samples for predicting
    !---------------------------------------------------------------------------
    num_samples = this%save_input( input )
    call this%set_batch_size(num_samples)


    !---------------------------------------------------------------------------
    ! Enable inference mode
    !---------------------------------------------------------------------------
    call this%set_inference_mode(mode_store)

    !---------------------------------------------------------------------------
    ! Forward pass
    !---------------------------------------------------------------------------
    select case(this%use_graph_input)
    case(.true.)
       call this%forward(this%input_graph)
    case default
       call this%forward(this%input_array)
    end select


    !---------------------------------------------------------------------------
    ! Allocate output data
    !---------------------------------------------------------------------------
    output_shape = this%get_output_shape()
    if(output_as_graph_)then
       allocate(output(output_shape(1), output_shape(2)), source = graph_type())
       select type(output)
       type is(graph_type)
          select type(input)
          type is(graph_type)
             do l = 1, size(this%leaf_vertices)
                do s = 1, num_samples
                   output(l,s)%num_vertices = input(1,s)%num_vertices
                   output(l,s)%num_edges = input(1,s)%num_edges
                   output(l,s)%num_vertex_features = &
                        this%model(this%leaf_layer_id(l))%layer%output_shape(1)
                   output(l,s)%num_edge_features = &
                        this%model(this%leaf_layer_id(l))%layer%output_shape(2)
                   output(l,s)%vertex_features = &
                        this%model(this%leaf_layer_id(l))%layer%output(1,s)%val
                   if(size(this%model(this%leaf_layer_id(l))%layer%output,1).eq.1)then
                      output(l,s)%edge_features = input(1,s)%edge_features
                   else
                      output(l,s)%edge_features = &
                           this%model(this%leaf_layer_id(l))%layer%output(2,s)%val
                   end if
                end do
             end do
          class default
             call stop_program("input is not of type graph_type")
          end select
       class default
          call stop_program("allocation of output as graph_type failed")
       end select
    else
       output = this%get_output()
    end if


    !---------------------------------------------------------------------------
    ! Restore training/inference mode
    !---------------------------------------------------------------------------
    call this%restore_mode(mode_store)

  end function predict_generic
!###############################################################################

end submodule athena__network_submodule_inference
