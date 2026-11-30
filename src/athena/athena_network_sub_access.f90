submodule(athena__network) athena__network_submodule_access
  !! Submodule containing access implementations for the network module
  use coreutils, only: stop_program, to_lower
  use athena__block_layer, only: block_layer_type

contains


!###############################################################################
  module subroutine set_metrics(this, metrics)
    !! Set the metrics for the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), dimension(..), intent(in) :: metrics
    !! Metrics

    ! Local variables
    integer :: i
    !! Loop index


    this%metrics%active = .false.
    this%metrics(1)%key = "loss"
    this%metrics(2)%key = "accuracy"
    this%metrics%threshold = 1.E-1_real32
    select rank(metrics)
#if defined(GFORTRAN)
    rank(0)
       select type(metrics)
       type is(character(*))
          ! ERROR: ifort cannot identify that the rank of metrics has been ...
          ! ... identified as scalar here
          where(to_lower(trim(metrics)).eq.this%metrics%key)
             this%metrics%active = .true.
          end where
       end select
#endif
    rank(1)
       select type(metrics)
       type is(character(*))
          do i=1,size(metrics,1)
             where(to_lower(trim(metrics(i))).eq.this%metrics%key)
                this%metrics%active = .true.
             end where
          end do
       type is(metric_dict_type)
          if(size(metrics,1).eq.2)then
             this%metrics(:2) = metrics(:2)
          else
             call stop_program("invalid length array for metric_dict_type")
             return
          end if
       end select
    rank default
       call stop_program("provided metrics rank in compile invalid")
       return
    end select

  end subroutine set_metrics
!###############################################################################


!###############################################################################
  module subroutine set_loss(this, loss_method, verbose)
    !! Set the loss method for the network
    use athena__loss, only: &
         bce_loss_type, &
         cce_loss_type, &
         mae_loss_type, &
         mse_loss_type, &
         nll_loss_type, &
         huber_loss_type
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), intent(in) :: loss_method
    !! Loss method
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: verbose_
    !! Verbosity level
    character(len=:), allocatable :: loss_method_
    !! Loss method
    character(256) :: err_msg
    !! Error message


    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if

    !---------------------------------------------------------------------------
    ! Handle analogous definitions
    !---------------------------------------------------------------------------

    !---------------------------------------------------------------------------
    ! Set loss method
    !---------------------------------------------------------------------------
    select type(loss_method)
    class is(base_loss_type)
       this%loss = loss_method
       if(verbose_.gt.0) write(*,*) "Loss method: ", trim(loss_method%name)
       loss_method_ = trim(loss_method%name)
    type is(character(*))
       loss_method_ = to_lower(loss_method)
       select case(loss_method)
       case("binary_crossentropy")
          loss_method_ = "bce"
       case("categorical_crossentropy")
          loss_method_ = "cce"
       case("mean_absolute_error")
          loss_method_ = "mae"
       case("mean_squared_error")
          loss_method_ = "mse"
       case("negative_log_likelihood")
          loss_method_ = "nll"
       case("huber")
          loss_method_ = "hub"
       end select
       select case(loss_method_)
       case("bce")
          this%loss = bce_loss_type()
          if(verbose_.gt.0) write(*,*) "Loss method: Binary Cross Entropy"
       case("cce")
          this%loss = cce_loss_type()
          if(verbose_.gt.0) write(*,*) "Loss method: Categorical Cross Entropy"
       case("mae")
          this%loss = mae_loss_type()
          if(verbose_.gt.0) write(*,*) "Loss method: Mean Absolute Error"
       case("mse")
          this%loss = mse_loss_type()
          if(verbose_.gt.0) write(*,*) "Loss method: Mean Squared Error"
       case("nll")
          this%loss = nll_loss_type()
          if(verbose_.gt.0) write(*,*) "Loss method: Negative Log Likelihood"
       case("hub")
          this%loss = huber_loss_type()
          if(verbose_.gt.0) write(*,*) "Loss method: Huber"
       case default
          write(err_msg,'(A)') &
               "No loss method provided" // &
               achar(13) // achar(10) // &
               "Failed loss method: "//trim(loss_method_)
          call stop_program(trim(err_msg))
          return
       end select
    end select
    this%loss_method = loss_method_

  end subroutine set_loss
!###############################################################################


!###############################################################################
  module subroutine set_accuracy(this, accuracy_method, verbose)
    !! Set the accuracy method for the network
    use athena__accuracy, only: &
         categorical_score, &
         mae_score, &
         mse_score, &
         rmse_score, &
         r2_score
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    character(*), intent(in) :: accuracy_method
    !! Accuracy method
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: verbose_
    !! Verbosity level
    character(len=:), allocatable :: accuracy_method_
    !! Accuracy method
    character(256) :: err_msg
    !! Error message


    if(present(verbose))then
       verbose_ = verbose
    else
       verbose_ = 0
    end if

    !---------------------------------------------------------------------------
    ! Handle analogous definitions
    !---------------------------------------------------------------------------
    accuracy_method_ = to_lower(accuracy_method)
    select case(accuracy_method)
    case("categorical")
       accuracy_method_ = "cat"
    case("mean_absolute_error")
       accuracy_method_ = "mae"
    case("mean_squared_error")
       accuracy_method_ = "mse"
    case("root_mean_squared_error")
       accuracy_method_ = "rmse"
    case("r2", "r^2", "r squared")
       accuracy_method_ = "r2"
    end select

    !---------------------------------------------------------------------------
    ! Set accuracy method
    !---------------------------------------------------------------------------
    select case(accuracy_method_)
    case("cat")
       this%get_accuracy => categorical_score
       if(verbose_.gt.0) write(*,*) "Accuracy method: Categorical "
    case("mae")
       this%get_accuracy => mae_score
       if(verbose_.gt.0) write(*,*) "Accuracy method: Mean Absolute Error"
    case("mse")
       this%get_accuracy => mse_score
       if(verbose_.gt.0) write(*,*) "Accuracy method: Mean Squared Error"
    case("rmse")
       this%get_accuracy => rmse_score
       if(verbose_.gt.0) write(*,*) "Accuracy method: Root Mean Squared Error"
    case("r2")
       this%get_accuracy => r2_score
       if(verbose_.gt.0) write(*,*) "Accuracy method: R^2"
    case default
       write(err_msg,'(A)') &
            "No accuracy method provided" // &
            achar(13) // achar(10) // &
            "Failed accuracy method: "//trim(accuracy_method_)
       call stop_program(trim(err_msg))
       return
    end select
    this%accuracy_method = accuracy_method_

  end subroutine set_accuracy
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module subroutine set_batch_size(this, batch_size)
    !! Set the batch size for the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    integer, intent(in) :: batch_size
    !! Batch size

    ! Local variables
    integer :: l
    !! Loop index


    this%batch_size = batch_size

  end subroutine set_batch_size
!###############################################################################


!###############################################################################
  module subroutine reset_state(this)
    !! Reset the hidden state of all layers in the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: l
    !! Loop index

    if(.not.allocated(this%model)) return
    do l = 1, size(this%model, dim = 1)
       if(allocated(this%model(l)%layer)) call this%model(l)%layer%reset_state()
    end do

  end subroutine reset_state
!###############################################################################


!###############################################################################
  module subroutine set_training_mode(this, mode_store, layer_indices)
    !! Put the network in training mode.
    !!
    !! `mode_store`, when supplied, is a flat array over every layer in the
    !! network, including layers nested inside blocks, in depth-first order.
    !! `layer_indices`, when supplied, selects top-level layers (and therefore
    !! their nested subtrees) to change; other layers keep their mode.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    logical, dimension(:), allocatable, intent(out), optional :: mode_store
    !! Optional array to store the training mode of each layer
    integer, dimension(:), intent(in), optional :: layer_indices
    !! Optional array of top-level layer indices to set to training mode.

    ! Local variables
    integer :: l, total, pos
    !! Loop index and flat-store positions
    logical :: apply
    !! Whether the current top-level subtree is selected
    logical, dimension(:), allocatable :: mode_store_
    !! Internal array to store the training mode of each layer

    if(.not.allocated(this%model))then
       if(present(mode_store)) allocate(mode_store(0))
       return
    end if
    total = 0
    call count_modes(this%model, total)
    allocate(mode_store_(total))
    pos = 0
    do l = 1, size(this%model, dim=1)
       apply = .true.
       if(present(layer_indices)) apply = any(layer_indices.eq.l)
       if(allocated(this%model(l)%layer)) &
            call apply_mode(this%model(l)%layer, .false., apply, pos, mode_store_)
    end do
    if(present(mode_store)) call move_alloc(mode_store_, mode_store)

  end subroutine set_training_mode
!-------------------------------------------------------------------------------
  module subroutine set_inference_mode(this, mode_store, layer_indices)
    !! Put the network in inference mode.
    !!
    !! `mode_store` has the same flat, depth-first semantics as
    !! `set_training_mode`; `layer_indices` selects top-level subtrees.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    logical, dimension(:), allocatable, intent(out), optional :: mode_store
    !! Optional array to store the training mode of each layer
    integer, dimension(:), intent(in), optional :: layer_indices
    !! Optional array of top-level layer indices to set to inference mode.

    ! Local variables
    integer :: l, total, pos
    !! Loop index and flat-store positions
    logical :: apply
    !! Whether the current top-level subtree is selected
    logical, dimension(:), allocatable :: mode_store_
    !! Internal array to store the training mode of each layer

    if(.not.allocated(this%model))then
       if(present(mode_store)) allocate(mode_store(0))
       return
    end if
    total = 0
    call count_modes(this%model, total)
    allocate(mode_store_(total))
    pos = 0
    do l = 1, size(this%model, dim=1)
       apply = .true.
       if(present(layer_indices)) apply = any(layer_indices.eq.l)
       if(allocated(this%model(l)%layer)) &
            call apply_mode(this%model(l)%layer, .true., apply, pos, mode_store_)
    end do
    if(present(mode_store)) call move_alloc(mode_store_, mode_store)

  end subroutine set_inference_mode
!-------------------------------------------------------------------------------
  module subroutine restore_mode(this, mode_store)
    !! Restore the training/inference mode of all layers from a stored array.
    !!
    !! `mode_store` must use the flat, depth-first layout produced by
    !! `set_training_mode`/`set_inference_mode`.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    logical, dimension(:), intent(in) :: mode_store
    !! Array storing the mode of each layer
    !! .true. = inference, .false. = training

    ! Local variables
    integer :: total, pos
    !! Number of stored layers and traversal position

    if(.not.allocated(this%model))then
       if(size(mode_store).ne.0)then
          call stop_program("mode_store size does not match number of layers")
       end if
       return
    end if
    total = 0
    call count_modes(this%model, total)
    if(size(mode_store) .ne. total)then
       call stop_program("mode_store size does not match number of layers")
       return
    end if
    pos = 0
    call apply_mode_store(this%model, pos, mode_store)

  end subroutine restore_mode
!-------------------------------------------------------------------------------
  recursive subroutine count_modes(container, n)
    implicit none
    type(container_layer_type), dimension(:), intent(in) :: container
    integer, intent(inout) :: n
    integer :: i

    do i = 1, size(container)
       if(.not.allocated(container(i)%layer)) cycle
       n = n + 1
       select type(layer => container(i)%layer)
       class is(block_layer_type)
          if(allocated(layer%layers)) call count_modes(layer%layers, n)
       end select
    end do
  end subroutine count_modes
!-------------------------------------------------------------------------------
  recursive subroutine apply_mode(layer, set_inference, apply_here, p, mode_store)
    implicit none
    class(base_layer_type), intent(inout) :: layer
    logical, intent(in) :: set_inference
    logical, intent(in) :: apply_here
    integer, intent(inout) :: p
    logical, dimension(:), intent(inout) :: mode_store
    integer :: i

    p = p + 1
    mode_store(p) = layer%inference
    if(apply_here) layer%inference = set_inference
    select type(layer)
    class is(block_layer_type)
       if(allocated(layer%layers))then
          do i = 1, size(layer%layers)
             if(allocated(layer%layers(i)%layer))then
                call apply_mode(layer%layers(i)%layer, set_inference, &
                     apply_here, p, mode_store)
             end if
          end do
       end if
    end select
  end subroutine apply_mode
!-------------------------------------------------------------------------------
  recursive subroutine apply_mode_store(container, p, mode_store)
    implicit none
    type(container_layer_type), dimension(:), intent(inout) :: container
    integer, intent(inout) :: p
    logical, dimension(:), intent(in) :: mode_store
    integer :: i

    do i = 1, size(container)
       if(.not.allocated(container(i)%layer)) cycle
       p = p + 1
       container(i)%layer%inference = mode_store(p)
       select type(layer => container(i)%layer)
       class is(block_layer_type)
          if(allocated(layer%layers)) &
               call apply_mode_store(layer%layers, p, mode_store)
       end select
    end do
  end subroutine apply_mode_store
!###############################################################################


!###############################################################################
  module function layer_from_id(this, id) result(layer)
    !! Get layer from its ID
    implicit none

    ! Arguments
    class(network_type), intent(in), target :: this
    !! Instance of network
    integer, intent(in) :: id
    !! Layer ID

    class(base_layer_type), pointer :: layer
    !! Layer

    ! Local variables
    integer :: i, itmp1
    !! Loop index

    itmp1 = 0
    do i = 1, size(this%model, dim = 1)
       if(this%model(i)%layer%id.eq.id)then
          if(itmp1.ne.0)then
             call stop_program("multiple layers with same ID found")
             return
          end if
          layer => this%model(i)%layer
          itmp1 = itmp1 + 1
       end if
    end do

  end function layer_from_id
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
#ifdef __flang__
  module function get_sample_flang( &
       input, start_index, end_index, batch_size &
  ) result(sample)
    !! Get samples of batch size from a real array
    implicit none

    ! Arguments
    integer, intent(in) :: start_index, end_index
    !! Start and end indices
    integer, intent(in) :: batch_size
    !! Batch size
    real(real32), dimension(..), intent(in) :: input
    !! Input array

    real(real32), allocatable :: sample(:,:)
    !! Sample array

    integer :: num_samples

    num_samples = end_index - start_index + 1

    select rank(input)
    rank(2)
       sample = input(:, start_index:end_index)
    rank(3)
       sample = reshape(input(:, :, start_index:end_index), &
            [size(input,1) * size(input,2), num_samples])
    rank(4)
       sample = reshape(input(:, :, :, start_index:end_index), &
            [size(input,1) * size(input,2) * size(input,3), num_samples])
    rank(5)
       sample = reshape(input(:, :, :, :, start_index:end_index), &
            [size(input,1) * size(input,2) * size(input,3) * size(input,4), &
                 num_samples])
    rank(6)
       sample = reshape(input(:, :, :, :, :, start_index:end_index), &
            [size(input,1) * size(input,2) * size(input,3) * size(input,4) * &
                 size(input,5), num_samples])
    rank default
       allocate(sample(0, 0))
    end select

  end function get_sample_flang
#else
  module function get_sample_ptr( &
       input, start_index, end_index, batch_size &
  ) result(sample_ptr)
    !! Get samples of batch size from a real array
    implicit none

    ! Arguments
    integer, intent(in) :: start_index, end_index
    !! Start and end indices
    integer, intent(in) :: batch_size
    !! Batch size
    real(real32), dimension(..), intent(in), target :: input
    !! Input array

    real(real32), pointer :: sample_ptr(:,:)
    !! Pointer to sample


    select rank(input)
    rank(2)
       sample_ptr(1:size(input(:,1)),1:end_index-start_index+1) => &
            input(:,start_index:end_index)
    rank(3)
       sample_ptr(1:size(input(:,:,1)),1:end_index-start_index+1) => &
            input(:,:,start_index:end_index)
    rank(4)
       sample_ptr(1:size(input(:,:,:,1)),1:end_index-start_index+1) => &
            input(:,:,:,start_index:end_index)
    rank(5)
       sample_ptr(1:size(input(:,:,:,:,1)),1:end_index-start_index+1) => &
            input(:,:,:,:,start_index:end_index)
    rank(6)
       sample_ptr(1:size(input(:,:,:,:,:,1)),1:end_index-start_index+1) => &
            input(:,:,:,:,:,start_index:end_index)
    rank default
       sample_ptr => null()
    end select

  end function get_sample_ptr
#endif
!-------------------------------------------------------------------------------
  module function get_sample_array( &
       input, start_index, end_index, batch_size, as_graph &
  ) result(sample)
    !! Get samples of batch size from a derived type array
    implicit none

    ! Arguments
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

    ! Local variables
    integer :: i, j
    !! Loop index

    if(as_graph)then
       allocate(sample(size(input,1), batch_size))
       do i = 1, size(input,1)
          do j = start_index, end_index, 1
             call sample(i, j - start_index + 1)%allocate( &
                  array_shape=[input(i,j)%shape, size(input(i,j)%val,2)], &
                  source=input(i,j)%val &
             )
          end do
       end do
    else
       allocate(sample(size(input,1), size(input,2)))
       do i = 1, size(input,1)
          do j = 1, size(input,2)
             call sample(i,j)%allocate(array_shape=[input(i,j)%shape, &
                  end_index - start_index + 1])
             sample(i,j)%val = input(i,j)%val(:,start_index:end_index)
          end do
       end do
    end if

  end function get_sample_array
!-------------------------------------------------------------------------------
  module function get_sample_graph1d( &
       input, start_index, end_index, batch_size &
  ) result(sample)
    !! Get samples of batch size from a graph
    implicit none

    ! Arguments
    integer, intent(in) :: start_index, end_index
    !! Start and end indices
    integer, intent(in) :: batch_size
    !! Batch size
    class(graph_type), dimension(:), intent(in) :: input
    !! Input array

    type(graph_type), dimension(1, batch_size) :: sample
    !! Sample array

    sample(1,1:batch_size) = input(start_index:end_index)

  end function get_sample_graph1d
!-------------------------------------------------------------------------------
  module function get_sample_graph2d( &
       input, start_index, end_index, batch_size &
  ) result(sample)
    !! Get samples of batch size from a graph
    implicit none

    ! Arguments
    integer, intent(in) :: start_index, end_index
    !! Start and end indices
    integer, intent(in) :: batch_size
    !! Batch size
    class(graph_type), dimension(:,:), intent(in) :: input
    !! Input array

    type(graph_type), dimension(size(input,1), batch_size) :: sample
    !! Sample array

    sample(1:size(input,1),1:batch_size) = input(:,start_index:end_index)

  end function get_sample_graph2d
!###############################################################################


!###############################################################################
  pure module function get_num_params(this) result(num_params)
    !! Get the number of learnable parameters in the network
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    integer :: num_params
    !! Number of parameters

    num_params = get_num_params_container(this%model)

  end function get_num_params
!-------------------------------------------------------------------------------
  pure recursive function get_num_params_container(container) result(num_params)
    !! Get the number of learnable parameters in a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(in) :: container
    !! Container layer
    integer :: num_params
    !! Number of parameters

    ! Local variables
    integer :: l, i
    !! Loop index

    num_params = 0
    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          num_params = num_params + get_num_params_container(current%layers)
       class is(learnable_layer_type)
          do i = 1, size(current%params)
             num_params = num_params + size(current%params(i)%val, 1)
          end do
       end select
    end do

  end function get_num_params_container
!###############################################################################


!###############################################################################
  pure module function get_params(this) result(params)
    !! Get learnable parameters
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    real(real32), dimension(this%num_params) :: params
    !! Parameters

    params = get_params_container(this%model, this%num_params)

  end function get_params
!-------------------------------------------------------------------------------
  pure recursive function get_params_container(container, num_params) result(params)
    !! Get learnable parameters from a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(in) :: container
    !! Container layer
    integer, intent(in) :: num_params
    !! Number of parameters
    real(real32) :: params(num_params)
    !! Parameters

    ! Local variables
    integer :: l, i, start_idx, end_idx, num_params_block
    !! Loop index

    start_idx = 0
    end_idx   = 0
    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          num_params_block = get_num_params_container(current%layers)
          start_idx = end_idx + 1
          end_idx = end_idx + num_params_block
          params(start_idx:end_idx) = get_params_container(current%layers, &
               num_params_block)
       class is(learnable_layer_type)
          do i = 1, size(current%params)
             start_idx = end_idx + 1
             end_idx = end_idx + size(current%params(i)%val, 1)
             params(start_idx:end_idx) = current%params(i)%val(:,1)
          end do
       end select
    end do

  end function get_params_container
!###############################################################################


!###############################################################################
  module subroutine set_params(this, params)
    !! Set learnable parameters
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    real(real32), dimension(this%num_params), intent(in) :: params
    !! Parameters

    ! Local variables
    integer :: start_idx, end_idx
    !! Loop index

    start_idx = 0
    end_idx   = 0
    call set_params_container(this%model, params, start_idx, end_idx)

  end subroutine set_params
!-------------------------------------------------------------------------------
  recursive subroutine set_params_container(container, params, start_idx, end_idx)
    !! Set learnable parameters in a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(inout) :: container
    !! Container layer
    real(real32), dimension(:), intent(in) :: params
    !! Parameters
    integer, intent(inout) :: start_idx, end_idx
    !! Start and end indices of parameters

    ! Local variables
    integer :: l, i
    !! Loop index

    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          call set_params_container(current%layers, params, start_idx, end_idx)
       class is(learnable_layer_type)
          do i = 1, size(current%params)
             start_idx = end_idx + 1
             end_idx = end_idx + size(current%params(i)%val, 1)
             current%params(i)%val(:,1) = params(start_idx:end_idx)
          end do
       end select
    end do

  end subroutine set_params_container
!###############################################################################


!###############################################################################
  pure module function get_gradients(this) result(gradients)
    !! Get gradients
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    real(real32), dimension(this%num_params) :: gradients
    !! Gradients

    gradients = get_gradients_container(this%model, this%num_params)
    call this%optimiser%clip_dict%apply(size(gradients),gradients)

  end function get_gradients
!-------------------------------------------------------------------------------
  pure recursive function get_gradients_container(container, num_params) &
       result(gradients)
    !! Get gradients from a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(in) :: container
    !! Container layer
    integer, intent(in) :: num_params
    !! Number of parameters
    real(real32) :: gradients(num_params)
    !! Gradients

    ! Local variables
    integer :: l, i, start_idx, end_idx, num_params_block
    !! Loop index

    start_idx = 0
    end_idx   = 0
    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          num_params_block = get_num_params_container(current%layers)
          start_idx = end_idx + 1
          end_idx = end_idx + num_params_block
          gradients(start_idx:end_idx) = get_gradients_container(current%layers, &
               num_params_block)
       class is(learnable_layer_type)
          do i = 1, size(current%params)
             if(associated(current%params(i)%grad))then
                start_idx = end_idx + 1
                end_idx = end_idx + size(current%params(i)%val, 1)
                gradients(start_idx:end_idx) = [ &
                     sum(current%params(i)%grad%val, dim=2) / &
                     real(size(current%params(i)%grad%val, dim=2), real32) &
                ]
             end if
          end do
       end select
    end do

  end function get_gradients_container
!###############################################################################


!###############################################################################
  module subroutine set_gradients(this, gradients)
    !! Set gradients
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    real(real32), dimension(..), intent(in) :: gradients
    !! Gradients

    ! Local variables
    integer :: start_idx, end_idx
    !! Loop index

    start_idx = 0
    end_idx   = 0
    call set_gradients_container(this%model, gradients, start_idx, end_idx)

  end subroutine set_gradients
!-------------------------------------------------------------------------------
  recursive subroutine set_gradients_container(container, gradients, start_idx, end_idx)
    !! Set gradients in a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(inout) :: container
    !! Container layer
    real(real32), dimension(..), intent(in) :: gradients
    !! Gradients
    integer, intent(inout) :: start_idx, end_idx
    !! Start and end indices of gradients

    ! Local variables
    integer :: l, i
    !! Loop index

    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          call set_gradients_container(current%layers, gradients, start_idx, end_idx)
       class is(learnable_layer_type)
          start_idx = end_idx + 1
          end_idx = end_idx + current%num_params
          select rank(gradients)
          rank(0)
             call current%set_gradients(gradients)
          rank(1)
             call current%set_gradients(gradients(start_idx:end_idx))
          rank default
             call stop_program("gradients array has unexpected rank, expected 0 or 1")
          end select
       end select
    end do

  end subroutine set_gradients_container
!###############################################################################


!###############################################################################
  module subroutine reset_gradients(this)
    !! Reset gradients
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    call reset_gradients_container(this%model)

  end subroutine reset_gradients
!-------------------------------------------------------------------------------
  recursive subroutine reset_gradients_container(container)
    !! Reset gradients in a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(inout) :: container
    !! Container layer

    ! Local variables
    integer :: l, i
    !! Loop index

    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          call reset_gradients_container(current%layers)
       class is(learnable_layer_type)
          do i = 1, size(current%params)
             call current%params(i)%zero_grad()
          end do
       end select
    end do

  end subroutine reset_gradients_container
!###############################################################################


!###############################################################################
  module function get_output_shape(this) result(output_shape)
    !! Get the output handle-array shape
    !!
    !! Array output is returned as one (1,1) record containing all leaf values
    !! concatenated along the first value dimension. Graph output keeps the
    !! existing multi-record layout.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    integer, dimension(2) :: output_shape
    !! Output handle-array shape

    ! Local variables
    integer :: i, layer_idx
    !! Loop indices

    if(this%use_graph_output)then
       output_shape = [0, this%batch_size]
       do i = 1, size(this%leaf_vertices,1), 1
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(i))%id
          if(size(this%model(layer_idx)%layer%output,2).ne.this%batch_size)then
             call stop_program( &
                  "Inconsistent batch size in output layers" &
             )
             return
          end if
          output_shape(1) = output_shape(1) + &
               size( this%model(layer_idx)%layer%output, 1 )
       end do
    else
       output_shape = [1, 1]
    end if

  end function get_output_shape
!-------------------------------------------------------------------------------
  module function get_output(this) result(output)
    !! Get the output of the network
    !!
    !! For array output this returns one record whose value dimension contains
    !! every leaf output concatenated in leaf order. For graph output the
    !! existing one-record-per-vertex/edge layout is retained:
    !! array data: [ layer idx, empty ]
    !! graph data: [ vertex/edge idx, sample idx]
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    type(array_type), dimension(:,:), allocatable :: output
    !! Output

    ! Local variables
    integer :: i, layer_idx, start_idx, n_rows, batch, total_rows
    !! Loop indices and output offsets
    logical :: single_leaf
    !! Whether there is exactly one leaf

    if(this%use_graph_output)then
       batch = 0
       do i = 1, size(this%leaf_vertices,1)
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(i))%id
          if(.not.allocated(this%model(layer_idx)%layer%output))then
             call stop_program("network output layer has no output")
             return
          end if
          if(batch.eq.0)then
             batch = size(this%model(layer_idx)%layer%output,2)
          else if(size(this%model(layer_idx)%layer%output,2).ne.batch)then
             call stop_program("Inconsistent batch size in output layers")
             return
          end if
       end do
       start_idx = 0
       do i = 1, size(this%leaf_vertices,1)
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(i))%id
          start_idx = start_idx + size(this%model(layer_idx)%layer%output,1)
       end do
       allocate(output(start_idx, batch))
       start_idx = 1
       do i = 1, size(this%leaf_vertices,1)
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(i))%id
          n_rows = size(this%model(layer_idx)%layer%output,1)
          output(start_idx:start_idx+n_rows-1,:) = &
               this%model(layer_idx)%layer%output(1:n_rows,:)
          start_idx = start_idx + n_rows
       end do
    else
       batch = 0
       total_rows = 0
       single_leaf = size(this%leaf_vertices,1).eq.1
       do i = 1, size(this%leaf_vertices,1)
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(i))%id
          if(.not.allocated(this%model(layer_idx)%layer%output))then
             call stop_program("network output layer has no output")
             return
          end if
          if(.not.associated(this%model(layer_idx)%layer%output(1,1)%val))then
             call stop_program("network output layer has no values")
             return
          end if
          if(batch.eq.0)then
             batch = size(this%model(layer_idx)%layer%output(1,1)%val,2)
          else if(size(this%model(layer_idx)%layer%output(1,1)%val,2) &
               .ne.batch)then
             call stop_program("Inconsistent batch size in output layers")
             return
          end if
          total_rows = total_rows + &
               size(this%model(layer_idx)%layer%output(1,1)%val,1)
       end do

       allocate(output(1,1))
       call output(1,1)%allocate(array_shape=[total_rows, batch])
       start_idx = 1
       do i = 1, size(this%leaf_vertices,1)
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(i))%id
          n_rows = size(this%model(layer_idx)%layer%output(1,1)%val,1)
          output(1,1)%val(start_idx:start_idx+n_rows-1,:) = &
               this%model(layer_idx)%layer%output(1,1)%val
          start_idx = start_idx + n_rows
       end do
       if(single_leaf)then
          layer_idx = this%auto_graph%vertex(this%leaf_vertices(1))%id
          if(allocated(this%model(layer_idx)%layer%output_shape))then
             call output(1,1)%set_shape( &
                  this%model(layer_idx)%layer%output_shape &
             )
          else if(allocated( &
               this%model(layer_idx)%layer%output(1,1)%shape))then
             call output(1,1)%set_shape( &
                  this%model(layer_idx)%layer%output(1,1)%shape &
             )
          end if
       end if
       output(1,1)%size = total_rows
       output(1,1)%is_temporary = .false.
       call output(1,1)%set_requires_grad(.false.)
    end if

  end function get_output
!-------------------------------------------------------------------------------
  module subroutine extract_output_real(this, output)
    !! Get the output of the network as real array
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    ! Instance of network
    real(real32), dimension(..), allocatable, intent(out) :: output
    !! Output

    ! Local variables
    integer :: layer_id
    !! Layer ID

    ! check if number of leaf vertices is 1
    if(size(this%leaf_vertices,1).gt.1)then
       call stop_program( &
            "Output extraction to real array only works for single-output &
            &networks; use forward_eval_multi/get_output for multiple outputs" &
       )
       return
    end if

    ! Get output from the first (and only) leaf vertex
    layer_id = this%leaf_layer_id(1)
    call this%model(layer_id)%layer%output(1,1)%extract(output)

  end subroutine extract_output_real
!###############################################################################

end submodule athena__network_submodule_access
