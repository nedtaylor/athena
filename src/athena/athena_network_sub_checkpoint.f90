submodule(athena__network) athena__network_submodule_checkpoint
  !! Submodule containing binary model-state and checkpoint implementations
  !!
  !! Model-state files store the learnable parameters and persistent
  !! non-learnable layer buffers (batch-normalisation running mean and
  !! variance). Full checkpoints additionally store optimiser state and
  !! training metadata so that training can be resumed. Neither file type
  !! stores the network architecture; the caller must rebuild the network and
  !! call ``compile()`` before loading.
  use coreutils, only: stop_program
  use athena__checkpoint_io
  use athena__misc_types, only: &
       ATHENA_MODEL_OK, ATHENA_MODEL_INVALID, ATHENA_MODEL_IO_ERROR, &
       ATHENA_MODEL_INCOMPATIBLE
  use athena__base_layer, only: learnable_layer_type, batch_layer_type
  use athena__block_layer, only: block_layer_type
  use athena__container_layer, only: container_layer_type
  use athena__optimiser, only: &
       base_optimiser_type, sgd_optimiser_type, rmsprop_optimiser_type, &
       adagrad_optimiser_type, adam_optimiser_type
  use athena__regulariser, only: &
       l1_regulariser_type, l2_regulariser_type, l1l2_regulariser_type
  use athena__learning_rate_decay, only: &
       base_lr_decay_type, exp_lr_decay_type, step_lr_decay_type, &
       inv_lr_decay_type
  use, intrinsic :: iso_fortran_env, only: int32, int64
  implicit none

  !-----------------------------------------------------------------------------
  ! Buffer layout descriptor (batch-normalisation running statistics)
  !-----------------------------------------------------------------------------
  type :: buffer_layout
     integer :: depth = 0
     !! Depth of the layer in the network
     integer, allocatable :: path(:)
     !! Path from the root to the layer in the container hierarchy
     integer :: kind = 0
     !! 1 = mean, 2 = variance
  end type buffer_layout

  !-----------------------------------------------------------------------------
  ! Checkpoint metadata descriptor (read before any network mutation)
  !-----------------------------------------------------------------------------
  type :: checkpoint_metadata
     integer :: epoch = 0
     integer :: batch_size = 0
     real(real32) :: loss_val = 0._real32
     real(real32) :: accuracy_val = 0._real32
     character(10) :: metric_key(2) = ''
     real(real32) :: metric_val(2) = 0._real32
     real(real32) :: metric_threshold(2) = 0._real32
     logical :: metric_active(2) = .false.
     integer :: metric_window(2) = 0
     integer :: metric_entries(2) = 0
     real(real32), allocatable :: history1(:), history2(:)
     character(20) :: optimiser_tag = ''
     real(real32) :: learning_rate = 0._real32
     integer :: iter = 0
     integer :: optimiser_epoch = 0
     logical :: regularisation = .false.
     integer :: regulariser_tag = 0
     real(real32) :: regulariser_coeff1 = 0._real32
     real(real32) :: regulariser_coeff2 = 0._real32
     logical :: regulariser_decoupled = .true.
     integer :: lr_decay_tag = 0
     real(real32) :: lr_decay_rate = 0._real32
     logical :: lr_decay_iterate = .false.
     integer :: lr_decay_steps = 0
     real(real32) :: lr_decay_power = 0._real32
     logical :: clip_min_max = .false.
     logical :: clip_norm = .false.
     real(real32) :: clip_min = 0._real32
     real(real32) :: clip_max = 0._real32
     real(real32) :: clip_norm_value = 0._real32
     real(real32) :: sgd_momentum = 0._real32
     logical :: sgd_nesterov = .false.
     real(real32) :: rmsprop_beta = 0._real32
     real(real32) :: rmsprop_epsilon = 0._real32
     real(real32) :: adagrad_epsilon = 0._real32
     real(real32) :: adam_beta1 = 0._real32
     real(real32) :: adam_beta2 = 0._real32
     real(real32) :: adam_epsilon = 0._real32
     integer(int32) :: state_len(2) = 0_int32
  end type checkpoint_metadata

contains

!###############################################################################
  module subroutine save_model_state(this, file, verbose, status, errmsg)
    !! Save learnable parameters and persistent buffers to a binary file
    implicit none

    ! Arguments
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

    ! Local variables
    type(buffer_layout), allocatable, dimension(:) :: buffers
    integer :: status_, verbose_, unit, stat
    !! Status, verbosity, unit, and I/O status
    logical :: opened
    !! Whether the file is open
    character(512) :: errmsg_
    !! Internal error message

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    status_ = ATHENA_MODEL_OK
    errmsg_ = ''

    if(.not.this%compiled)then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'save_model_state: network must be compiled before saving'
    else if(.not.allocated(this%param_segments))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'save_model_state: network parameter layout is unavailable'
    end if

    if(status_.eq.ATHENA_MODEL_OK) &
         call validate_param_total(this, status_, errmsg_)
    if(status_.eq.ATHENA_MODEL_OK) call build_buffer_layout(this, buffers)

    opened = .false.
    if(status_.eq.ATHENA_MODEL_OK)then
       open(newunit=unit,file=file,status='replace',access='stream', &
            form='unformatted',action='write',iostat=stat)
       if(stat.ne.0)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'save_model_state: could not create file '''// &
               trim(file)//''''
       else
          opened = .true.
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call write_header(unit, CHECKPOINT_MAGIC_MODEL, status_)
       call write_model_descriptor(unit, this, buffers, status_)
       call write_model_payload(unit, this, buffers, status_)
    end if

    if(opened)then
       if(status_.eq.ATHENA_MODEL_OK)then
          close(unit,iostat=stat)
       else
          close(unit,iostat=stat,status='delete')
       end if
       if(stat.ne.0.and.status_.eq.ATHENA_MODEL_OK)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'save_model_state: failed writing file '''// &
               trim(file)//''''
       end if
    end if

    if(status_.ne.ATHENA_MODEL_OK .and. len_trim(errmsg_).eq.0)then
       errmsg_ = 'save_model_state: failed to write model state'
    end if

    if(verbose_.gt.0.and.status_.eq.ATHENA_MODEL_OK)then
       write(*,'("Saved model state to ",A)') trim(file)
    end if

    call report_status(status, errmsg, status_, errmsg_)

  end subroutine save_model_state
!###############################################################################


!###############################################################################
  module subroutine load_model_state(this, file, verbose, status, errmsg)
    !! Load learnable parameters and persistent buffers from a binary file
    implicit none

    ! Arguments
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

    ! Local variables
    type(buffer_layout), allocatable, dimension(:) :: buffers
    integer :: status_, verbose_, unit, stat
    !! Status, verbosity, unit, and I/O status
    logical :: opened
    !! Whether the file is open
    character(512) :: errmsg_, header_err
    !! Internal and header error messages
    integer(int64) :: file_num_params, buffer_bytes, file_pos, expected_size
    !! Descriptor values and expected file size
    integer(int64) :: file_size
    !! Actual file size

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    status_ = ATHENA_MODEL_OK
    errmsg_ = ''

    if(.not.this%compiled)then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'load_model_state: network must be compiled before loading'
    else if(.not.allocated(this%param_segments))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'load_model_state: network parameter layout is unavailable'
    end if

    if(status_.eq.ATHENA_MODEL_OK) call build_buffer_layout(this, buffers)

    opened = .false.
    if(status_.eq.ATHENA_MODEL_OK)then
       open(newunit=unit,file=file,status='old',access='stream', &
            form='unformatted',action='read',iostat=stat)
       if(stat.ne.0)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'load_model_state: could not open file '''// &
               trim(file)//''''
       else
          opened = .true.
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       header_err = ''
       call read_header(unit, CHECKPOINT_MAGIC_MODEL, status_, header_err)
       if(status_.ne.ATHENA_MODEL_OK) &
            errmsg_ = 'load_model_state: '//trim(header_err)
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call read_model_descriptor( &
            unit, this, buffers, file_num_params, buffer_bytes, &
            status_, errmsg_)
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       inquire(unit=unit, pos=file_pos)
       expected_size = file_pos - 1_int64 + &
            4_int64 * (file_num_params + buffer_bytes)
       inquire(file=file, size=file_size)
       if(file_size.ne.expected_size)then
          status_ = ATHENA_MODEL_INVALID
          write(errmsg_,'("load_model_state: file size is ",I0, &
               &" bytes, expected ",I0)') file_size, expected_size
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call read_model_payload(unit, this, buffers, status_)
    end if

    if(opened)then
       close(unit,iostat=stat)
       if(stat.ne.0.and.status_.eq.ATHENA_MODEL_OK)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'load_model_state: failed reading file '''// &
               trim(file)//''''
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call this%reset_gradients()
       if(verbose_.gt.0) write(*,'("Loaded model state from ",A)') trim(file)
    end if

    if(status_.ne.ATHENA_MODEL_OK .and. len_trim(errmsg_).eq.0)then
       errmsg_ = 'load_model_state: failed to read model state'
    end if

    call report_status(status, errmsg, status_, errmsg_)

  end subroutine load_model_state
!###############################################################################


!###############################################################################
  module subroutine save_checkpoint(this, file, verbose, status, errmsg)
    !! Save model state, optimiser state, and training metadata to a file
    implicit none

    ! Arguments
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

    ! Local variables
    type(buffer_layout), allocatable, dimension(:) :: buffers
    integer :: status_, verbose_, unit, stat
    !! Status, verbosity, unit, and I/O status
    logical :: opened
    !! Whether the file is open
    character(512) :: errmsg_
    !! Internal error message

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    status_ = ATHENA_MODEL_OK
    errmsg_ = ''

    if(.not.this%compiled)then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'save_checkpoint: network must be compiled before saving'
    else if(.not.allocated(this%param_segments))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'save_checkpoint: network parameter layout is unavailable'
    else if(.not.allocated(this%optimiser))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'save_checkpoint: network has no optimiser'
    else if(.not.is_builtin_optimiser(this%optimiser))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'save_checkpoint: custom optimisers are not supported'
    end if

    if(status_.eq.ATHENA_MODEL_OK) &
         call validate_param_total(this, status_, errmsg_)
    if(status_.eq.ATHENA_MODEL_OK)then
       call validate_optimiser_state( &
            this%optimiser, this%num_params, status_, errmsg_)
    end if
    if(status_.eq.ATHENA_MODEL_OK) call build_buffer_layout(this, buffers)

    opened = .false.
    if(status_.eq.ATHENA_MODEL_OK)then
       open(newunit=unit,file=file,status='replace',access='stream', &
            form='unformatted',action='write',iostat=stat)
       if(stat.ne.0)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'save_checkpoint: could not create file '''// &
               trim(file)//''''
       else
          opened = .true.
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call write_header(unit, CHECKPOINT_MAGIC_CHECKPOINT, status_)
       call write_model_descriptor(unit, this, buffers, status_)
       call write_checkpoint_metadata(unit, this, status_)
       call write_model_payload(unit, this, buffers, status_)
       call write_optimiser_payload(unit, this%optimiser, status_)
    end if

    if(opened)then
       if(status_.eq.ATHENA_MODEL_OK)then
          close(unit,iostat=stat)
       else
          close(unit,iostat=stat,status='delete')
       end if
       if(stat.ne.0.and.status_.eq.ATHENA_MODEL_OK)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'save_checkpoint: failed writing file '''// &
               trim(file)//''''
       end if
    end if

    if(status_.ne.ATHENA_MODEL_OK .and. len_trim(errmsg_).eq.0)then
       errmsg_ = 'save_checkpoint: unsupported optimiser configuration'
    end if

    if(verbose_.gt.0.and.status_.eq.ATHENA_MODEL_OK)then
       write(*,'("Saved checkpoint to ",A)') trim(file)
    end if

    call report_status(status, errmsg, status_, errmsg_)

  end subroutine save_checkpoint
!###############################################################################


!###############################################################################
  module subroutine load_checkpoint(this, file, verbose, status, errmsg)
    !! Load model state, optimiser state, and training metadata from a file
    implicit none

    ! Arguments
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

    ! Local variables
    type(buffer_layout), allocatable, dimension(:) :: buffers
    type(checkpoint_metadata) :: meta
    integer :: status_, verbose_, unit, stat
    !! Status, verbosity, unit, and I/O status
    logical :: opened
    !! Whether the file is open
    character(512) :: errmsg_, header_err
    !! Internal and header error messages
    integer(int64) :: file_num_params, buffer_bytes, file_pos, expected_size
    !! Descriptor values and expected file size
    integer(int64) :: file_size
    !! Actual file size
    integer(int64) :: opt_state_bytes
    !! Optimiser state payload size

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    status_ = ATHENA_MODEL_OK
    errmsg_ = ''

    if(.not.this%compiled)then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'load_checkpoint: network must be compiled before loading'
    else if(.not.allocated(this%param_segments))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'load_checkpoint: network parameter layout is unavailable'
    else if(.not.allocated(this%optimiser))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'load_checkpoint: network has no optimiser'
    else if(.not.is_builtin_optimiser(this%optimiser))then
       status_ = ATHENA_MODEL_INVALID
       errmsg_ = 'load_checkpoint: custom optimisers are not supported'
    end if

    if(status_.eq.ATHENA_MODEL_OK) call build_buffer_layout(this, buffers)

    opened = .false.
    if(status_.eq.ATHENA_MODEL_OK)then
       open(newunit=unit,file=file,status='old',access='stream', &
            form='unformatted',action='read',iostat=stat)
       if(stat.ne.0)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'load_checkpoint: could not open file '''// &
               trim(file)//''''
       else
          opened = .true.
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       header_err = ''
       call read_header(unit, CHECKPOINT_MAGIC_CHECKPOINT, status_, header_err)
       if(status_.ne.ATHENA_MODEL_OK) &
            errmsg_ = 'load_checkpoint: '//trim(header_err)
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call read_model_descriptor( &
            unit, this, buffers, file_num_params, buffer_bytes, &
            status_, errmsg_)
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call read_checkpoint_metadata( &
            unit, this, meta, opt_state_bytes, status_, errmsg_)
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       inquire(unit=unit, pos=file_pos)
       expected_size = file_pos - 1_int64 + &
            4_int64 * (file_num_params + buffer_bytes) + opt_state_bytes
       inquire(file=file, size=file_size)
       if(file_size.ne.expected_size)then
          status_ = ATHENA_MODEL_INVALID
          write(errmsg_,'("load_checkpoint: file size is ",I0, &
               &" bytes, expected ",I0)') file_size, expected_size
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call apply_checkpoint_metadata(this, meta)
       call read_model_payload(unit, this, buffers, status_)
       call read_optimiser_payload(unit, this%optimiser, status_)
    end if

    if(opened)then
       close(unit,iostat=stat)
       if(stat.ne.0.and.status_.eq.ATHENA_MODEL_OK)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'load_checkpoint: failed reading file '''// &
               trim(file)//''''
       end if
    end if

    if(status_.eq.ATHENA_MODEL_OK)then
       call this%reset_gradients()
       if(verbose_.gt.0) write(*,'("Loaded checkpoint from ",A)') trim(file)
    end if

    if(status_.ne.ATHENA_MODEL_OK .and. len_trim(errmsg_).eq.0)then
       errmsg_ = 'load_checkpoint: failed to read checkpoint'
    end if

    call report_status(status, errmsg, status_, errmsg_)

  end subroutine load_checkpoint
!###############################################################################


!###############################################################################
! Descriptor and payload helpers
!###############################################################################
  subroutine build_buffer_layout(this, buffers)
    !! Collect the persistent buffer layout in deterministic layer order
    implicit none

    class(network_type), intent(in) :: this
    type(buffer_layout), allocatable, dimension(:), intent(out) :: buffers
    integer :: count, idx

    count = 0
    if(allocated(this%model)) call count_buffer_segments(this%model, count)
    allocate(buffers(count))
    idx = 0
    if(allocated(this%model))then
       call fill_buffer_layout(this%model, 0, [0], buffers, idx)
    end if

  end subroutine build_buffer_layout
!-------------------------------------------------------------------------------
  recursive subroutine count_buffer_segments(container, count)
    !! Count persistent buffer segments in a container hierarchy
    implicit none
    type(container_layer_type), dimension(:), intent(in) :: container
    integer, intent(inout) :: count
    integer :: l

    do l = 1, size(container)
       if(.not.allocated(container(l)%layer)) cycle
       select type(current => container(l)%layer)
       class is(block_layer_type)
          if(allocated(current%layers)) &
               call count_buffer_segments(current%layers, count)
       class is(batch_layer_type)
          count = count + 2
       end select
    end do

  end subroutine count_buffer_segments
!-------------------------------------------------------------------------------
  recursive subroutine fill_buffer_layout(container, depth, path, buffers, idx)
    !! Fill persistent buffer segments in a container hierarchy
    implicit none
    type(container_layer_type), dimension(:), intent(in) :: container
    integer, intent(in) :: depth
    integer, dimension(:), intent(in) :: path
    type(buffer_layout), dimension(:), intent(inout) :: buffers
    integer, intent(inout) :: idx
    integer :: l, k
    integer, allocatable :: new_path(:)

    do l = 1, size(container)
       if(.not.allocated(container(l)%layer)) cycle
       allocate(new_path(depth + 1))
       if(depth.gt.0) new_path(1:depth) = path
       new_path(depth + 1) = l

       select type(current => container(l)%layer)
       class is(block_layer_type)
          if(allocated(current%layers))then
             call fill_buffer_layout( &
                  current%layers, depth + 1, new_path, buffers, idx)
          end if
       class is(batch_layer_type)
          do k = 1, 2
             idx = idx + 1
             buffers(idx)%depth = depth + 1
             allocate(buffers(idx)%path(depth + 1))
             buffers(idx)%path = new_path
             buffers(idx)%kind = k
          end do
       end select

       deallocate(new_path)
    end do

  end subroutine fill_buffer_layout
!-------------------------------------------------------------------------------
  subroutine get_param_shape(layer, param_index, shape, status)
    !! Return the logical shape of a layer parameter
    implicit none
    class(learnable_layer_type), intent(in) :: layer
    integer, intent(in) :: param_index
    integer, dimension(:), allocatable, intent(out) :: shape
    integer, intent(inout) :: status

    if(status.ne.ATHENA_MODEL_OK) return
    if(param_index.lt.1 .or. param_index.gt.size(layer%params))then
       status = ATHENA_MODEL_INVALID
       return
    end if
    if(allocated(layer%params(param_index)%shape))then
       allocate(shape(size(layer%params(param_index)%shape)))
       shape = layer%params(param_index)%shape
    else if(associated(layer%params(param_index)%val))then
       allocate(shape(1))
       shape = [ size(layer%params(param_index)%val, 1) ]
    else
       allocate(shape(0))
    end if

  end subroutine get_param_shape
!-------------------------------------------------------------------------------
  subroutine buffer_length(layer, kind, length)
    !! Return the length of a persistent batch-normalisation buffer
    implicit none
    class(batch_layer_type), intent(in) :: layer
    integer, intent(in) :: kind
    integer(int64), intent(out) :: length

    length = 0_int64
    select case(kind)
    case(1)
       if(allocated(layer%mean)) length = int(size(layer%mean), int64)
    case(2)
       if(allocated(layer%variance)) &
            length = int(size(layer%variance), int64)
    end select

  end subroutine buffer_length
!-------------------------------------------------------------------------------
  subroutine resolve_buffer_layer(this, buffer, layer, status)
    !! Resolve a learnable layer pointer from a buffer layout entry
    implicit none
    class(network_type), intent(in) :: this
    type(buffer_layout), intent(in) :: buffer
    class(learnable_layer_type), pointer, intent(out) :: layer
    integer, intent(inout) :: status

    layer => null()
    if(status.ne.ATHENA_MODEL_OK) return
    layer => this%get_layer_by_path(buffer%path)
    if(.not.associated(layer)) status = ATHENA_MODEL_INVALID

  end subroutine resolve_buffer_layer
!-------------------------------------------------------------------------------
  subroutine write_model_descriptor(unit, this, buffers, status)
    !! Write the model parameter and buffer descriptors
    implicit none
    integer, intent(in) :: unit
    class(network_type), intent(in) :: this
    type(buffer_layout), dimension(:), intent(in) :: buffers
    integer, intent(inout) :: status

    class(learnable_layer_type), pointer :: layer
    integer, dimension(:), allocatable :: shape
    integer :: seg, i, k, depth, param_index
    integer(int64) :: length, total_buffers
    character(4) :: layer_type
    character(20) :: layer_subtype
    logical :: valid

    if(status.ne.ATHENA_MODEL_OK) return

    call write_i64(unit, int(this%num_params, int64), status)
    call write_i32(unit, int(size(this%param_segments), int32), status)
    do seg = 1, size(this%param_segments)
       layer => this%param_segments(seg)%layer
       param_index = this%param_segments(seg)%param_index
       length = int( &
            this%param_segments(seg)%end_idx - &
            this%param_segments(seg)%start_idx + 1, int64)
       depth = this%param_segments(seg)%depth
       call write_i64(unit, length, status)
       call write_i32(unit, int(depth, int32), status)
       do k = 1, depth
          call write_i32(unit, &
               int(this%param_segments(seg)%path(k), int32), status)
       end do
       call write_i32(unit, int(param_index, int32), status)
       layer_type = layer%type
       layer_subtype = layer%subtype
       call write_fixed(unit, layer_type, 4, status)
       call write_fixed(unit, layer_subtype, 20, status)
       call get_param_shape(layer, param_index, shape, status)
       call write_i32(unit, int(size(shape), int32), status)
       do k = 1, size(shape)
          call write_i32(unit, int(shape(k), int32), status)
       end do
       if(allocated(shape)) deallocate(shape)
    end do

    total_buffers = 0_int64
    do i = 1, size(buffers)
       call resolve_buffer_layer(this, buffers(i), layer, status)
       if(status.ne.ATHENA_MODEL_OK) return
       call buffer_is_valid(layer, valid)
       if(.not.valid)then
          status = ATHENA_MODEL_INVALID
          return
       end if
       call buffer_length_from_layer(layer, buffers(i)%kind, length)
       total_buffers = total_buffers + length
    end do
    call write_i64(unit, total_buffers, status)
    call write_i32(unit, int(size(buffers), int32), status)
    do i = 1, size(buffers)
       call resolve_buffer_layer(this, buffers(i), layer, status)
       if(status.ne.ATHENA_MODEL_OK) return
       call buffer_length_from_layer(layer, buffers(i)%kind, length)
       call write_i64(unit, length, status)
       call write_i32(unit, int(buffers(i)%depth, int32), status)
       do k = 1, buffers(i)%depth
          call write_i32(unit, int(buffers(i)%path(k), int32), status)
       end do
       call write_i32(unit, int(buffers(i)%kind, int32), status)
       layer_type = layer%type
       layer_subtype = layer%subtype
       call write_fixed(unit, layer_type, 4, status)
       call write_fixed(unit, layer_subtype, 20, status)
    end do

  end subroutine write_model_descriptor
!-------------------------------------------------------------------------------
  subroutine buffer_is_valid(layer, valid)
    !! Return whether a buffer layer is a batch-normalisation layer
    implicit none
    class(learnable_layer_type), pointer, intent(in) :: layer
    logical, intent(out) :: valid

    valid = .false.
    select type(bl => layer)
    class is(batch_layer_type)
       valid = .true.
    end select

  end subroutine buffer_is_valid
!-------------------------------------------------------------------------------
  subroutine buffer_length_from_layer(layer, kind, length)
    !! Return a buffer length from a learnable layer pointer
    implicit none
    class(learnable_layer_type), pointer, intent(in) :: layer
    integer, intent(in) :: kind
    integer(int64), intent(out) :: length

    length = 0_int64
    select type(bl => layer)
    class is(batch_layer_type)
       call buffer_length(bl, kind, length)
    end select

  end subroutine buffer_length_from_layer
!-------------------------------------------------------------------------------
  subroutine read_model_descriptor( &
       unit, this, buffers, file_num_params, buffer_bytes, status, errmsg &
  )
    !! Read and validate the model parameter and buffer descriptors
    implicit none
    integer, intent(in) :: unit
    class(network_type), intent(in) :: this
    type(buffer_layout), dimension(:), intent(in) :: buffers
    integer(int64), intent(out) :: file_num_params
    integer(int64), intent(out) :: buffer_bytes
    integer, intent(inout) :: status
    character(*), intent(out) :: errmsg

    class(learnable_layer_type), pointer :: layer
    integer, dimension(:), allocatable :: path, shape, expected_shape
    integer :: seg, i, k, depth, param_index, num_segments, num_buffers
    integer(int32) :: ival, nshape
    integer(int64) :: length, expected_length, total_buffers, file_buffers
    character(4) :: layer_type
    character(20) :: layer_subtype
    logical :: valid

    errmsg = ''
    file_num_params = 0_int64
    buffer_bytes = 0_int64
    if(status.ne.ATHENA_MODEL_OK) return

    call read_i64(unit, file_num_params, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load: could not read parameter count'
       return
    end if
    if(file_num_params.ne.int(this%num_params, int64))then
       status = ATHENA_MODEL_INCOMPATIBLE
       write(errmsg,'("load: parameter count mismatch (file ",I0, &
            &", network ",I0,")")') file_num_params, this%num_params
       return
    end if

    call read_i32(unit, ival, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load: could not read parameter segment count'
       return
    end if
    num_segments = int(ival)
    if(num_segments.ne.size(this%param_segments))then
       status = ATHENA_MODEL_INCOMPATIBLE
       write(errmsg,'("load: parameter segment count mismatch (file ",I0, &
            &", network ",I0,")")') num_segments, size(this%param_segments)
       return
    end if

    do seg = 1, num_segments
       layer => this%param_segments(seg)%layer
       param_index = this%param_segments(seg)%param_index
       expected_length = int( &
            this%param_segments(seg)%end_idx - &
            this%param_segments(seg)%start_idx + 1, int64)

       call read_i64(unit, length, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read parameter segment length'
          return
       end if
       if(length.ne.expected_length)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0," length mismatch &
               &(file ",I0,", network ",I0,")")') seg, length, expected_length
          return
       end if

       call read_i32(unit, ival, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read layer depth'
          return
       end if
       depth = int(ival)
       if(depth.lt.0.or.depth.gt.64)then
          status = ATHENA_MODEL_INVALID
          errmsg = 'load: invalid layer depth in parameter descriptor'
          return
       end if
       allocate(path(depth))
       do k = 1, depth
          call read_i32(unit, ival, status)
          if(status.ne.ATHENA_MODEL_OK)then
             errmsg = 'load: could not read layer path'
             return
          end if
          path(k) = int(ival)
       end do
       if(depth.ne.this%param_segments(seg)%depth)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0, &
               &" layer depth mismatch")') seg
          return
       end if
       if(any(path.ne.this%param_segments(seg)%path))then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0, &
               &" layer path mismatch")') seg
          return
       end if
       deallocate(path)

       call read_i32(unit, ival, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read parameter index'
          return
       end if
       if(int(ival).ne.param_index)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0, &
               &" parameter index mismatch")') seg
          return
       end if

       call read_fixed(unit, layer_type, 4, status)
       call read_fixed(unit, layer_subtype, 20, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read layer type'
          return
       end if
       if(layer_type.ne.layer%type .or. layer_subtype.ne.layer%subtype)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0," layer type &
               &mismatch (file ",A,", network ",A,")")') &
          seg, trim(layer_type), trim(layer%type)
          return
       end if

       call read_i32(unit, nshape, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read parameter shape count'
          return
       end if
       if(nshape.lt.0_int32 .or. nshape.gt.16_int32)then
          status = ATHENA_MODEL_INVALID
          errmsg = 'load: invalid parameter shape in file'
          return
       end if
       allocate(shape(int(nshape)))
       do k = 1, size(shape)
          call read_i32(unit, ival, status)
          if(status.ne.ATHENA_MODEL_OK)then
             errmsg = 'load: could not read parameter shape'
             return
          end if
          shape(k) = int(ival)
       end do
       call get_param_shape(layer, param_index, expected_shape, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not determine network parameter shape'
          return
       end if
       if(size(shape).ne.size(expected_shape))then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0, &
               &" shape rank mismatch")') seg
          return
       end if
       if(any(shape.ne.expected_shape))then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: parameter segment ",I0, &
               &" shape mismatch")') seg
          return
       end if
       deallocate(shape, expected_shape)
    end do

    call read_i64(unit, file_buffers, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load: could not read buffer count'
       return
    end if
    total_buffers = 0_int64
    do i = 1, size(buffers)
       layer => this%get_layer_by_path(buffers(i)%path)
       select type(bl => layer)
       class is(batch_layer_type)
          call buffer_length(bl, buffers(i)%kind, length)
       class default
          length = 0_int64
       end select
       total_buffers = total_buffers + length
    end do
    if(file_buffers.ne.total_buffers)then
       status = ATHENA_MODEL_INCOMPATIBLE
       write(errmsg,'("load: buffer length mismatch (file ",I0, &
            &", network ",I0,")")') file_buffers, total_buffers
       return
    end if

    call read_i32(unit, ival, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load: could not read buffer segment count'
       return
    end if
    num_buffers = int(ival)
    if(num_buffers.ne.size(buffers))then
       status = ATHENA_MODEL_INCOMPATIBLE
       write(errmsg,'("load: buffer segment count mismatch (file ",I0, &
            &", network ",I0,")")') num_buffers, size(buffers)
       return
    end if

    do i = 1, size(buffers)
       layer => this%get_layer_by_path(buffers(i)%path)
       call buffer_is_valid(layer, valid)
       if(.not.valid)then
          status = ATHENA_MODEL_INCOMPATIBLE
          errmsg = 'load: buffer layer is not a batch-normalisation layer'
          return
       end if

       select type(bl => layer)
       class is(batch_layer_type)
          call buffer_length(bl, buffers(i)%kind, expected_length)
       end select
       call read_i64(unit, length, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read buffer length'
          return
       end if
       if(length.ne.expected_length)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: buffer segment ",I0," length mismatch &
               &(file ",I0,", network ",I0,")")') i, length, expected_length
          return
       end if

       call read_i32(unit, ival, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read buffer layer depth'
          return
       end if
       depth = int(ival)
       if(depth.lt.0.or.depth.gt.64)then
          status = ATHENA_MODEL_INVALID
          errmsg = 'load: invalid layer depth in buffer descriptor'
          return
       end if
       allocate(path(depth))
       do k = 1, depth
          call read_i32(unit, ival, status)
          if(status.ne.ATHENA_MODEL_OK)then
             errmsg = 'load: could not read buffer layer path'
             return
          end if
          path(k) = int(ival)
       end do
       if(depth.ne.buffers(i)%depth)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: buffer segment ",I0, &
               &" layer depth mismatch")') i
          return
       end if
       if(any(path.ne.buffers(i)%path))then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: buffer segment ",I0, &
               &" layer path mismatch")') i
          return
       end if
       deallocate(path)

       call read_i32(unit, ival, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read buffer kind'
          return
       end if
       if(int(ival).ne.buffers(i)%kind)then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load: buffer segment ",I0," kind mismatch")') i
          return
       end if

       call read_fixed(unit, layer_type, 4, status)
       call read_fixed(unit, layer_subtype, 20, status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load: could not read buffer layer type'
          return
       end if
       select type(bl => layer)
       class is(batch_layer_type)
          if(layer_type.ne.bl%type .or. &
               layer_subtype.ne.bl%subtype)then
             status = ATHENA_MODEL_INCOMPATIBLE
             write(errmsg,'("load: buffer segment ",I0," layer type &
                  &mismatch")') i
             return
          end if
       end select
    end do

    buffer_bytes = total_buffers

  end subroutine read_model_descriptor
!-------------------------------------------------------------------------------
  subroutine write_model_payload(unit, this, buffers, status)
    !! Write learnable parameters and persistent buffers
    implicit none
    integer, intent(in) :: unit
    class(network_type), intent(in) :: this
    type(buffer_layout), dimension(:), intent(in) :: buffers
    integer, intent(inout) :: status

    class(learnable_layer_type), pointer :: layer
    integer :: seg, i

    if(status.ne.ATHENA_MODEL_OK) return

    do seg = 1, size(this%param_segments)
       layer => this%param_segments(seg)%layer
       call write_real32_array(unit, &
            layer%params(this%param_segments(seg)%param_index)%val(:,1), &
            status)
    end do
    do i = 1, size(buffers)
       layer => this%get_layer_by_path(buffers(i)%path)
       select type(bl => layer)
       class is(batch_layer_type)
          select case(buffers(i)%kind)
          case(1)
             if(allocated(bl%mean)) &
                  call write_real32_array(unit, bl%mean, status)
          case(2)
             if(allocated(bl%variance)) &
                  call write_real32_array(unit, bl%variance, status)
          end select
       end select
    end do

  end subroutine write_model_payload
!-------------------------------------------------------------------------------
  subroutine read_model_payload(unit, this, buffers, status)
    !! Read learnable parameters and persistent buffers
    implicit none
    integer, intent(in) :: unit
    class(network_type), intent(inout) :: this
    type(buffer_layout), dimension(:), intent(in) :: buffers
    integer, intent(inout) :: status

    class(learnable_layer_type), pointer :: layer
    integer :: seg, i

    if(status.ne.ATHENA_MODEL_OK) return

    do seg = 1, size(this%param_segments)
       layer => this%param_segments(seg)%layer
       call read_real32_array(unit, &
            layer%params(this%param_segments(seg)%param_index)%val(:,1), &
            status)
    end do
    do i = 1, size(buffers)
       layer => this%get_layer_by_path(buffers(i)%path)
       select type(bl => layer)
       class is(batch_layer_type)
          select case(buffers(i)%kind)
          case(1)
             if(allocated(bl%mean)) &
                  call read_real32_array(unit, bl%mean, status)
          case(2)
             if(allocated(bl%variance)) &
                  call read_real32_array(unit, bl%variance, status)
          end select
       end select
    end do

  end subroutine read_model_payload
!###############################################################################


!###############################################################################
! Checkpoint metadata and optimiser helpers
!###############################################################################
  subroutine write_checkpoint_metadata(unit, this, status)
    !! Write training metadata and optimiser descriptors
    implicit none
    integer, intent(in) :: unit
    class(network_type), intent(in) :: this
    integer, intent(inout) :: status

    character(20) :: tag
    integer :: i, hist_len

    if(status.ne.ATHENA_MODEL_OK) return

    call write_i32(unit, int(this%epoch, int32), status)
    call write_i32(unit, int(this%batch_size, int32), status)
    call write_real32(unit, this%loss_val, status)
    call write_real32(unit, this%accuracy_val, status)

    do i = 1, 2
       call write_string(unit, this%metrics(i)%key, status)
       call write_real32(unit, this%metrics(i)%val, status)
       call write_logical(unit, this%metrics(i)%active, status)
       call write_real32(unit, this%metrics(i)%threshold, status)
       call write_i32(unit, int(this%metrics(i)%window_width, int32), status)
       call write_i32(unit, int(this%metrics(i)%num_entries, int32), status)
       hist_len = 0
       if(allocated(this%metrics(i)%history)) &
            hist_len = size(this%metrics(i)%history)
       call write_i32(unit, int(hist_len, int32), status)
       if(hist_len.gt.0)then
          call write_real32_array(unit, this%metrics(i)%history, status)
       end if
    end do

    call get_optimiser_tag(this%optimiser, tag, status)
    call write_string(unit, tag, status)
    call write_real32(unit, this%optimiser%learning_rate, status)
    call write_i32(unit, int(this%optimiser%iter, int32), status)
    call write_i32(unit, int(this%optimiser%epoch, int32), status)
    call write_logical(unit, this%optimiser%regularisation, status)

    call write_regulariser(unit, this%optimiser, status)
    call write_lr_decay(unit, this%optimiser, status)

    call write_logical(unit, this%optimiser%clip_dict%l_min_max, status)
    call write_logical(unit, this%optimiser%clip_dict%l_norm, status)
    call write_real32(unit, this%optimiser%clip_dict%min, status)
    call write_real32(unit, this%optimiser%clip_dict%max, status)
    call write_real32(unit, this%optimiser%clip_dict%norm, status)

    select type(opt => this%optimiser)
    type is(sgd_optimiser_type)
       call write_real32(unit, opt%momentum, status)
       call write_logical(unit, opt%nesterov, status)
       call write_state_descriptor(unit, 1, opt%velocity, status)
    type is(rmsprop_optimiser_type)
       call write_real32(unit, opt%beta, status)
       call write_real32(unit, opt%epsilon, status)
       call write_state_descriptor(unit, 2, opt%moving_avg, status)
    type is(adagrad_optimiser_type)
       call write_real32(unit, opt%epsilon, status)
       call write_state_descriptor(unit, 3, opt%sum_squares, status)
    type is(adam_optimiser_type)
       call write_real32(unit, opt%beta1, status)
       call write_real32(unit, opt%beta2, status)
       call write_real32(unit, opt%epsilon, status)
       call write_state_descriptor(unit, 4, opt%m, status)
       call write_state_descriptor(unit, 5, opt%v, status)
    end select

  end subroutine write_checkpoint_metadata
!-------------------------------------------------------------------------------
  subroutine write_regulariser(unit, optimiser, status)
    !! Write the regulariser tag and coefficients
    implicit none
    integer, intent(in) :: unit
    class(base_optimiser_type), intent(in) :: optimiser
    integer, intent(inout) :: status

    integer(int32) :: tag

    if(status.ne.ATHENA_MODEL_OK) return

    tag = 0_int32
    if(allocated(optimiser%regulariser))then
       select type(reg => optimiser%regulariser)
       type is(l1_regulariser_type)
          tag = 1_int32
       type is(l2_regulariser_type)
          tag = 2_int32
       type is(l1l2_regulariser_type)
          tag = 3_int32
       class default
          status = ATHENA_MODEL_INVALID
          return
       end select
    end if
    call write_i32(unit, tag, status)
    select case(int(tag))
    case(1)
       select type(reg => optimiser%regulariser)
       type is(l1_regulariser_type)
          call write_real32(unit, reg%l1, status)
       end select
    case(2)
       select type(reg => optimiser%regulariser)
       type is(l2_regulariser_type)
          call write_real32(unit, reg%l2, status)
          call write_real32(unit, reg%l2_decoupled, status)
          call write_logical(unit, reg%decoupled, status)
       end select
    case(3)
       select type(reg => optimiser%regulariser)
       type is(l1l2_regulariser_type)
          call write_real32(unit, reg%l1, status)
          call write_real32(unit, reg%l2, status)
       end select
    end select

  end subroutine write_regulariser
!-------------------------------------------------------------------------------
  subroutine write_lr_decay(unit, optimiser, status)
    !! Write the learning-rate decay tag and parameters
    implicit none
    integer, intent(in) :: unit
    class(base_optimiser_type), intent(in) :: optimiser
    integer, intent(inout) :: status

    integer(int32) :: tag
    real(real32) :: decay_rate
    logical :: iterate_per_epoch

    if(status.ne.ATHENA_MODEL_OK) return

    tag = 0_int32
    decay_rate = 0._real32
    iterate_per_epoch = .false.
    if(allocated(optimiser%lr_decay))then
       decay_rate = optimiser%lr_decay%decay_rate
       iterate_per_epoch = optimiser%lr_decay%iterate_per_epoch
       select type(decay => optimiser%lr_decay)
       type is(base_lr_decay_type)
          tag = 0_int32
       type is(exp_lr_decay_type)
          tag = 1_int32
       type is(step_lr_decay_type)
          tag = 2_int32
       type is(inv_lr_decay_type)
          tag = 3_int32
       class default
          status = ATHENA_MODEL_INVALID
          return
       end select
    end if
    call write_i32(unit, tag, status)
    call write_real32(unit, decay_rate, status)
    call write_logical(unit, iterate_per_epoch, status)
    select case(int(tag))
    case(2)
       select type(decay => optimiser%lr_decay)
       type is(step_lr_decay_type)
          call write_i32(unit, int(decay%decay_steps, int32), status)
       end select
    case(3)
       select type(decay => optimiser%lr_decay)
       type is(inv_lr_decay_type)
          call write_real32(unit, decay%decay_power, status)
       end select
    end select

  end subroutine write_lr_decay
!-------------------------------------------------------------------------------
  subroutine write_state_descriptor(unit, kind, array, status)
    !! Write an optimiser state-array descriptor
    implicit none
    integer, intent(in) :: unit
    integer, intent(in) :: kind
    real(real32), allocatable, dimension(:), intent(in) :: array
    integer, intent(inout) :: status

    integer(int32) :: length

    if(status.ne.ATHENA_MODEL_OK) return
    length = 0_int32
    if(allocated(array)) length = int(size(array), int32)
    call write_i32(unit, int(kind, int32), status)
    call write_i32(unit, length, status)

  end subroutine write_state_descriptor
!-------------------------------------------------------------------------------
  subroutine get_optimiser_tag(optimiser, tag, status)
    !! Return the file tag for a built-in optimiser
    implicit none
    class(base_optimiser_type), intent(in) :: optimiser
    character(*), intent(out) :: tag
    integer, intent(inout) :: status

    tag = ''
    if(status.ne.ATHENA_MODEL_OK) return
    select type(optimiser)
    type is(base_optimiser_type)
       tag = 'base'
    type is(sgd_optimiser_type)
       tag = 'sgd'
    type is(rmsprop_optimiser_type)
       tag = 'rmsprop'
    type is(adagrad_optimiser_type)
       tag = 'adagrad'
    type is(adam_optimiser_type)
       tag = 'adam'
    class default
       status = ATHENA_MODEL_INVALID
    end select

  end subroutine get_optimiser_tag
!-------------------------------------------------------------------------------
  logical function is_builtin_optimiser(optimiser)
    !! Return whether an optimiser is one of the built-in types
    implicit none
    class(base_optimiser_type), intent(in) :: optimiser

    is_builtin_optimiser = .false.
    select type(optimiser)
    type is(base_optimiser_type)
       is_builtin_optimiser = .true.
    type is(sgd_optimiser_type)
       is_builtin_optimiser = .true.
    type is(rmsprop_optimiser_type)
       is_builtin_optimiser = .true.
    type is(adagrad_optimiser_type)
       is_builtin_optimiser = .true.
    type is(adam_optimiser_type)
       is_builtin_optimiser = .true.
    end select

  end function is_builtin_optimiser
!-------------------------------------------------------------------------------
  subroutine read_checkpoint_metadata( &
       unit, this, meta, state_bytes, status, errmsg &
  )
    !! Read and validate training metadata and optimiser descriptors
    implicit none
    integer, intent(in) :: unit
    class(network_type), intent(in) :: this
    type(checkpoint_metadata), intent(out) :: meta
    integer(int64), intent(out) :: state_bytes
    integer, intent(inout) :: status
    character(*), intent(out) :: errmsg

    character(20) :: file_tag, expected_tag
    character(10) :: metric_key(2)
    real(real32) :: metric_val(2), metric_threshold(2)
    logical :: metric_active(2)
    integer :: metric_window(2), metric_entries(2), metric_hist_len(2)
    real(real32), allocatable, dimension(:) :: history1, history2
    integer :: i, reg_tag, ld_tag, nstate
    integer(int32) :: ival, epoch_val, batch_val, iter_val, opt_epoch_val
    real(real32) :: loss_val, accuracy_val, lr, decay_rate
    real(real32) :: reg1, reg2, ld_power, clip_min, clip_max, clip_norm
    real(real32) :: sgd_momentum, rms_beta, rms_epsilon, ada_epsilon
    real(real32) :: adam_beta1, adam_beta2, adam_epsilon
    logical :: reg_flag, reg_decoupled, ld_iterate, sgd_nesterov
    logical :: clip_min_max, clip_norm_flag
    integer :: decay_steps
    integer(int32) :: state_kind(2), state_len(2)
    integer(int32) :: expected_kind(2)

    errmsg = ''
    state_bytes = 0_int64
    if(status.ne.ATHENA_MODEL_OK) return

    call read_i32(unit, epoch_val, status)
    call read_i32(unit, batch_val, status)
    call read_real32(unit, loss_val, status)
    call read_real32(unit, accuracy_val, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read training metadata'
       return
    end if

    do i = 1, 2
       call read_string(unit, metric_key(i), status)
       call read_real32(unit, metric_val(i), status)
       call read_logical(unit, metric_active(i), status)
       call read_real32(unit, metric_threshold(i), status)
       call read_i32(unit, ival, status)
       metric_window(i) = int(ival)
       call read_i32(unit, ival, status)
       metric_entries(i) = int(ival)
       call read_i32(unit, ival, status)
       metric_hist_len(i) = int(ival)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load_checkpoint: could not read metric metadata'
          return
       end if
       if(metric_hist_len(i).lt.0)then
          status = ATHENA_MODEL_INVALID
          errmsg = 'load_checkpoint: invalid metric history length'
          return
       end if
       if(i.eq.1 .and. metric_hist_len(1).gt.0)then
          allocate(history1(metric_hist_len(1)))
          call read_real32_array(unit, history1, status)
       else if(i.eq.2 .and. metric_hist_len(2).gt.0)then
          allocate(history2(metric_hist_len(2)))
          call read_real32_array(unit, history2, status)
       end if
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load_checkpoint: could not read metric history'
          return
       end if
    end do

    call get_optimiser_tag(this%optimiser, expected_tag, status)
    call read_string(unit, file_tag, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read optimiser type'
       return
    end if
    if(trim(file_tag).ne.trim(expected_tag))then
       status = ATHENA_MODEL_INCOMPATIBLE
       write(errmsg,'("load_checkpoint: optimiser mismatch (file ''",A, &
            &"'', network ''",A,"'')")') trim(file_tag), trim(expected_tag)
       return
    end if

    call read_real32(unit, lr, status)
    call read_i32(unit, iter_val, status)
    call read_i32(unit, opt_epoch_val, status)
    call read_logical(unit, reg_flag, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read optimiser fields'
       return
    end if

    call read_i32(unit, ival, status)
    reg_tag = int(ival)
    reg1 = 0._real32
    reg2 = 0._real32
    reg_decoupled = .true.
    select case(reg_tag)
    case(0)
    case(1)
       call read_real32(unit, reg1, status)
    case(2)
       call read_real32(unit, reg1, status)
       call read_real32(unit, reg2, status)
       call read_logical(unit, reg_decoupled, status)
    case(3)
       call read_real32(unit, reg1, status)
       call read_real32(unit, reg2, status)
    case default
       status = ATHENA_MODEL_INVALID
       errmsg = 'load_checkpoint: unrecognised regulariser in file'
       return
    end select
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read regulariser'
       return
    end if
    if(reg_flag.and.reg_tag.eq.0)then
       status = ATHENA_MODEL_INVALID
       errmsg = 'load_checkpoint: regularisation flag set without a regulariser'
       return
    end if

    call read_i32(unit, ival, status)
    ld_tag = int(ival)
    call read_real32(unit, decay_rate, status)
    call read_logical(unit, ld_iterate, status)
    decay_steps = 0
    ld_power = 0._real32
    select case(ld_tag)
    case(0,1)
    case(2)
       call read_i32(unit, ival, status)
       decay_steps = int(ival)
    case(3)
       call read_real32(unit, ld_power, status)
    case default
       status = ATHENA_MODEL_INVALID
       errmsg = 'load_checkpoint: unrecognised learning-rate decay in file'
       return
    end select
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read learning-rate decay'
       return
    end if

    call read_logical(unit, clip_min_max, status)
    call read_logical(unit, clip_norm_flag, status)
    call read_real32(unit, clip_min, status)
    call read_real32(unit, clip_max, status)
    call read_real32(unit, clip_norm, status)
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read clipping settings'
       return
    end if

    sgd_momentum = 0._real32
    sgd_nesterov = .false.
    rms_beta = 0._real32
    rms_epsilon = 0._real32
    ada_epsilon = 0._real32
    adam_beta1 = 0._real32
    adam_beta2 = 0._real32
    adam_epsilon = 0._real32
    select case(trim(file_tag))
    case('base')
       nstate = 0
    case('sgd')
       nstate = 1
       expected_kind(1) = 1_int32
       call read_real32(unit, sgd_momentum, status)
       call read_logical(unit, sgd_nesterov, status)
    case('rmsprop')
       nstate = 1
       expected_kind(1) = 2_int32
       call read_real32(unit, rms_beta, status)
       call read_real32(unit, rms_epsilon, status)
    case('adagrad')
       nstate = 1
       expected_kind(1) = 3_int32
       call read_real32(unit, ada_epsilon, status)
    case('adam')
       nstate = 2
       expected_kind(1) = 4_int32
       expected_kind(2) = 5_int32
       call read_real32(unit, adam_beta1, status)
       call read_real32(unit, adam_beta2, status)
       call read_real32(unit, adam_epsilon, status)
    case default
       status = ATHENA_MODEL_INVALID
       errmsg = 'load_checkpoint: unrecognised optimiser in file'
       return
    end select
    if(status.ne.ATHENA_MODEL_OK)then
       errmsg = 'load_checkpoint: could not read optimiser scalars'
       return
    end if

    state_kind = 0_int32
    state_len = 0_int32
    do i = 1, nstate
       call read_i32(unit, state_kind(i), status)
       call read_i32(unit, state_len(i), status)
       if(status.ne.ATHENA_MODEL_OK)then
          errmsg = 'load_checkpoint: could not read optimiser state descriptor'
          return
       end if
       if(state_kind(i).ne.expected_kind(i))then
          status = ATHENA_MODEL_INVALID
          errmsg = 'load_checkpoint: optimiser state kind mismatch'
          return
       end if
       if(int(state_len(i), int64).ne.int(this%num_params, int64))then
          status = ATHENA_MODEL_INCOMPATIBLE
          write(errmsg,'("load_checkpoint: optimiser state length ",I0, &
               &" does not match num_params ",I0)') state_len(i), this%num_params
          return
       end if
       state_bytes = state_bytes + 4_int64 * int(state_len(i), int64)
    end do

    ! All descriptors are valid. Store them without mutating the network.
    meta%epoch = int(epoch_val)
    meta%batch_size = int(batch_val)
    meta%loss_val = loss_val
    meta%accuracy_val = accuracy_val
    meta%metric_key = metric_key
    meta%metric_val = metric_val
    meta%metric_active = metric_active
    meta%metric_threshold = metric_threshold
    meta%metric_window = metric_window
    meta%metric_entries = metric_entries
    if(metric_hist_len(1).gt.0)then
       allocate(meta%history1(size(history1)))
       meta%history1 = history1
    end if
    if(metric_hist_len(2).gt.0)then
       allocate(meta%history2(size(history2)))
       meta%history2 = history2
    end if
    meta%optimiser_tag = trim(file_tag)
    meta%learning_rate = lr
    meta%iter = int(iter_val)
    meta%optimiser_epoch = int(opt_epoch_val)
    meta%regularisation = reg_flag
    meta%regulariser_tag = reg_tag
    meta%regulariser_coeff1 = reg1
    meta%regulariser_coeff2 = reg2
    meta%regulariser_decoupled = reg_decoupled
    meta%lr_decay_tag = ld_tag
    meta%lr_decay_rate = decay_rate
    meta%lr_decay_iterate = ld_iterate
    meta%lr_decay_steps = decay_steps
    meta%lr_decay_power = ld_power
    meta%clip_min_max = clip_min_max
    meta%clip_norm = clip_norm_flag
    meta%clip_min = clip_min
    meta%clip_max = clip_max
    meta%clip_norm_value = clip_norm
    meta%sgd_momentum = sgd_momentum
    meta%sgd_nesterov = sgd_nesterov
    meta%rmsprop_beta = rms_beta
    meta%rmsprop_epsilon = rms_epsilon
    meta%adagrad_epsilon = ada_epsilon
    meta%adam_beta1 = adam_beta1
    meta%adam_beta2 = adam_beta2
    meta%adam_epsilon = adam_epsilon
    meta%state_len = state_len

  end subroutine read_checkpoint_metadata
!-------------------------------------------------------------------------------
  subroutine apply_checkpoint_metadata(this, meta)
    !! Apply validated checkpoint metadata to the network and optimiser
    implicit none
    class(network_type), intent(inout) :: this
    type(checkpoint_metadata), intent(in) :: meta

    integer :: i

    this%epoch = meta%epoch
    this%batch_size = meta%batch_size
    this%loss_val = meta%loss_val
    this%accuracy_val = meta%accuracy_val
    do i = 1, 2
       this%metrics(i)%key = meta%metric_key(i)
       this%metrics(i)%val = meta%metric_val(i)
       this%metrics(i)%active = meta%metric_active(i)
       this%metrics(i)%threshold = meta%metric_threshold(i)
       this%metrics(i)%window_width = meta%metric_window(i)
       this%metrics(i)%num_entries = meta%metric_entries(i)
       if(allocated(this%metrics(i)%history)) &
            deallocate(this%metrics(i)%history)
    end do
    if(allocated(meta%history1))then
       allocate(this%metrics(1)%history(size(meta%history1)))
       this%metrics(1)%history = meta%history1
    end if
    if(allocated(meta%history2))then
       allocate(this%metrics(2)%history(size(meta%history2)))
       this%metrics(2)%history = meta%history2
    end if

    this%optimiser%name = trim(meta%optimiser_tag)
    this%optimiser%learning_rate = meta%learning_rate
    this%optimiser%iter = meta%iter
    this%optimiser%epoch = meta%optimiser_epoch
    this%optimiser%regularisation = meta%regularisation

    if(allocated(this%optimiser%regulariser)) &
         deallocate(this%optimiser%regulariser)
    select case(meta%regulariser_tag)
    case(1)
       allocate(l1_regulariser_type :: this%optimiser%regulariser)
       select type(reg => this%optimiser%regulariser)
       type is(l1_regulariser_type)
          reg%l1 = meta%regulariser_coeff1
       end select
    case(2)
       allocate(l2_regulariser_type :: this%optimiser%regulariser)
       select type(reg => this%optimiser%regulariser)
       type is(l2_regulariser_type)
          reg%l2 = meta%regulariser_coeff1
          reg%l2_decoupled = meta%regulariser_coeff2
          reg%decoupled = meta%regulariser_decoupled
       end select
    case(3)
       allocate(l1l2_regulariser_type :: this%optimiser%regulariser)
       select type(reg => this%optimiser%regulariser)
       type is(l1l2_regulariser_type)
          reg%l1 = meta%regulariser_coeff1
          reg%l2 = meta%regulariser_coeff2
       end select
    end select

    if(allocated(this%optimiser%lr_decay)) &
         deallocate(this%optimiser%lr_decay)
    select case(meta%lr_decay_tag)
    case(0)
       allocate(base_lr_decay_type :: this%optimiser%lr_decay)
       this%optimiser%lr_decay%name = 'base'
    case(1)
       allocate(exp_lr_decay_type :: this%optimiser%lr_decay)
       this%optimiser%lr_decay%name = 'exp'
    case(2)
       allocate(step_lr_decay_type :: this%optimiser%lr_decay)
       this%optimiser%lr_decay%name = 'step'
    case(3)
       allocate(inv_lr_decay_type :: this%optimiser%lr_decay)
       this%optimiser%lr_decay%name = 'inv'
    end select
    select type(decay => this%optimiser%lr_decay)
    type is(base_lr_decay_type)
       decay%decay_rate = meta%lr_decay_rate
       decay%iterate_per_epoch = meta%lr_decay_iterate
    type is(exp_lr_decay_type)
       decay%decay_rate = meta%lr_decay_rate
       decay%iterate_per_epoch = meta%lr_decay_iterate
    type is(step_lr_decay_type)
       decay%decay_rate = meta%lr_decay_rate
       decay%iterate_per_epoch = meta%lr_decay_iterate
       decay%decay_steps = meta%lr_decay_steps
    type is(inv_lr_decay_type)
       decay%decay_rate = meta%lr_decay_rate
       decay%iterate_per_epoch = meta%lr_decay_iterate
       decay%decay_power = meta%lr_decay_power
    end select

    this%optimiser%clip_dict%l_min_max = meta%clip_min_max
    this%optimiser%clip_dict%l_norm = meta%clip_norm
    this%optimiser%clip_dict%min = meta%clip_min
    this%optimiser%clip_dict%max = meta%clip_max
    this%optimiser%clip_dict%norm = meta%clip_norm_value

    select type(opt => this%optimiser)
    type is(sgd_optimiser_type)
       opt%momentum = meta%sgd_momentum
       opt%nesterov = meta%sgd_nesterov
       if(allocated(opt%velocity)) deallocate(opt%velocity)
       allocate(opt%velocity(int(meta%state_len(1))))
    type is(rmsprop_optimiser_type)
       opt%beta = meta%rmsprop_beta
       opt%epsilon = meta%rmsprop_epsilon
       if(allocated(opt%moving_avg)) deallocate(opt%moving_avg)
       allocate(opt%moving_avg(int(meta%state_len(1))))
    type is(adagrad_optimiser_type)
       opt%epsilon = meta%adagrad_epsilon
       if(allocated(opt%sum_squares)) deallocate(opt%sum_squares)
       allocate(opt%sum_squares(int(meta%state_len(1))))
    type is(adam_optimiser_type)
       opt%beta1 = meta%adam_beta1
       opt%beta2 = meta%adam_beta2
       opt%epsilon = meta%adam_epsilon
       if(allocated(opt%m)) deallocate(opt%m)
       if(allocated(opt%v)) deallocate(opt%v)
       allocate(opt%m(int(meta%state_len(1))))
       allocate(opt%v(int(meta%state_len(2))))
    end select

  end subroutine apply_checkpoint_metadata
!-------------------------------------------------------------------------------
  subroutine write_optimiser_payload(unit, optimiser, status)
    !! Write optimiser state arrays
    implicit none
    integer, intent(in) :: unit
    class(base_optimiser_type), intent(in) :: optimiser
    integer, intent(inout) :: status

    if(status.ne.ATHENA_MODEL_OK) return

    select type(opt => optimiser)
    type is(sgd_optimiser_type)
       if(allocated(opt%velocity)) &
            call write_real32_array(unit, opt%velocity, status)
    type is(rmsprop_optimiser_type)
       if(allocated(opt%moving_avg)) &
            call write_real32_array(unit, opt%moving_avg, status)
    type is(adagrad_optimiser_type)
       if(allocated(opt%sum_squares)) &
            call write_real32_array(unit, opt%sum_squares, status)
    type is(adam_optimiser_type)
       if(allocated(opt%m)) call write_real32_array(unit, opt%m, status)
       if(allocated(opt%v)) call write_real32_array(unit, opt%v, status)
    end select

  end subroutine write_optimiser_payload
!-------------------------------------------------------------------------------
  subroutine read_optimiser_payload(unit, optimiser, status)
    !! Read optimiser state arrays
    implicit none
    integer, intent(in) :: unit
    class(base_optimiser_type), intent(inout) :: optimiser
    integer, intent(inout) :: status

    if(status.ne.ATHENA_MODEL_OK) return

    select type(opt => optimiser)
    type is(sgd_optimiser_type)
       if(allocated(opt%velocity)) &
            call read_real32_array(unit, opt%velocity, status)
    type is(rmsprop_optimiser_type)
       if(allocated(opt%moving_avg)) &
            call read_real32_array(unit, opt%moving_avg, status)
    type is(adagrad_optimiser_type)
       if(allocated(opt%sum_squares)) &
            call read_real32_array(unit, opt%sum_squares, status)
    type is(adam_optimiser_type)
       if(allocated(opt%m)) call read_real32_array(unit, opt%m, status)
       if(allocated(opt%v)) call read_real32_array(unit, opt%v, status)
    end select

  end subroutine read_optimiser_payload
!-------------------------------------------------------------------------------
  subroutine validate_param_total(this, status, errmsg)
    !! Verify that the parameter segments cover the network parameter count
    implicit none
    class(network_type), intent(in) :: this
    integer, intent(inout) :: status
    character(*), intent(inout) :: errmsg

    integer(int64) :: total
    integer :: seg

    if(status.ne.ATHENA_MODEL_OK) return
    total = 0_int64
    do seg = 1, size(this%param_segments)
       total = total + int( &
            this%param_segments(seg)%end_idx - &
            this%param_segments(seg)%start_idx + 1, int64)
    end do
    if(total.ne.int(this%num_params, int64))then
       status = ATHENA_MODEL_INVALID
       write(errmsg,'("parameter segment total ",I0, &
            &" does not match num_params ",I0)') total, this%num_params
    end if

  end subroutine validate_param_total
!-------------------------------------------------------------------------------
  subroutine validate_optimiser_state(optimiser, num_params, status, errmsg)
    !! Verify that built-in optimiser state arrays match the parameter count
    implicit none
    class(base_optimiser_type), intent(in) :: optimiser
    integer, intent(in) :: num_params
    integer, intent(inout) :: status
    character(*), intent(inout) :: errmsg

    logical :: valid

    if(status.ne.ATHENA_MODEL_OK) return
    valid = .true.
    select type(opt => optimiser)
    type is(sgd_optimiser_type)
       if(.not.allocated(opt%velocity))then
          valid = .false.
       else
          valid = size(opt%velocity).eq.num_params
       end if
    type is(rmsprop_optimiser_type)
       if(.not.allocated(opt%moving_avg))then
          valid = .false.
       else
          valid = size(opt%moving_avg).eq.num_params
       end if
    type is(adagrad_optimiser_type)
       if(.not.allocated(opt%sum_squares))then
          valid = .false.
       else
          valid = size(opt%sum_squares).eq.num_params
       end if
    type is(adam_optimiser_type)
       if(.not.allocated(opt%m) .or. .not.allocated(opt%v))then
          valid = .false.
       else
          valid = size(opt%m).eq.num_params .and. &
               size(opt%v).eq.num_params
       end if
    end select
    if(.not.valid)then
       status = ATHENA_MODEL_INVALID
       errmsg = 'optimiser state arrays do not match num_params'
    end if

  end subroutine validate_optimiser_state
!-------------------------------------------------------------------------------
  subroutine report_status(status, errmsg, status_, errmsg_)
    !! Copy an internal status/message to optional arguments or stop
    implicit none
    integer, optional, intent(out) :: status
    character(*), optional, intent(out) :: errmsg
    integer, intent(in) :: status_
    character(*), intent(in) :: errmsg_

    if(status_.ne.ATHENA_MODEL_OK)then
       if(present(status))then
          status = status_
          if(present(errmsg)) errmsg = trim(errmsg_)
       else
          call stop_program(trim(errmsg_))
       end if
       return
    end if
    if(present(status)) status = ATHENA_MODEL_OK
    if(present(errmsg)) errmsg = ''

  end subroutine report_status
!###############################################################################

end submodule athena__network_submodule_checkpoint
