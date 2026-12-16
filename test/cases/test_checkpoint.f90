module test_checkpoint_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__batchnorm1d_layer, only: batchnorm1d_layer_type
  use athena__optimiser, only: base_optimiser_type, sgd_optimiser_type, &
       rmsprop_optimiser_type, adagrad_optimiser_type, adam_optimiser_type
  use athena__regulariser, only: l1_regulariser_type, l2_regulariser_type, &
       l1l2_regulariser_type
  use athena__learning_rate_decay, only: base_lr_decay_type, exp_lr_decay_type, &
       step_lr_decay_type, inv_lr_decay_type
  use athena__clipper, only: clip_type
  use athena__base_layer, only: batch_layer_type
  use athena__misc_types, only: ATHENA_MODEL_OK, &
       ATHENA_MODEL_INVALID, ATHENA_MODEL_IO_ERROR, ATHENA_MODEL_INCOMPATIBLE
  implicit none
  private
  public :: run_test_checkpoint
contains
  subroutine run_test_checkpoint()
    use, intrinsic :: iso_fortran_env, only: int32

    logical :: success
    character(*), parameter :: model_file = "test_checkpoint_model.bin"
    character(*), parameter :: ckpt_file = "test_checkpoint_full.bin"
    character(*), parameter :: trunc_file = "test_checkpoint_trunc.bin"
    character(*), parameter :: trunc_ckpt = "test_checkpoint_trunc_ckpt.bin"
    character(*), parameter :: over_ckpt = "test_checkpoint_over_ckpt.bin"

    success = .true.

    call test_model_state(success)
    call test_full_checkpoint(success)
    call test_resume(success)
    call test_optimiser_coverage(success)
    call test_untrained(success)
    call test_negative(success)
    call test_checkpoint_truncation(success)

    call delete_if_exists(model_file)
    call delete_if_exists(ckpt_file)
    call delete_if_exists(trunc_file)
    call delete_if_exists(trunc_ckpt)
    call delete_if_exists(over_ckpt)

    if(success)then
       write(*,*) 'test_checkpoint passed all tests'
    else
       write(0,*) 'test_checkpoint failed one or more tests'
       stop 1
    end if

  contains

!###############################################################################
! Network builders
!###############################################################################
    subroutine build_network(net)
      !! Standard test network: input -> full -> batchnorm1d -> full
      type(network_type), intent(out) :: net

      call net%add(input_layer_type(input_shape=[2]))
      call net%add(full_layer_type(num_outputs=3, num_inputs=2))
      call net%add(batchnorm1d_layer_type(input_shape=[3]))
      call net%add(full_layer_type(num_outputs=1, num_inputs=3))

    end subroutine build_network
!-------------------------------------------------------------------------------
    subroutine build_plain_network(net)
      !! Network without persistent buffers, used for training round-trips
      type(network_type), intent(out) :: net

      call net%add(input_layer_type(input_shape=[2]))
      call net%add(full_layer_type(num_outputs=3, num_inputs=2))
      call net%add(full_layer_type(num_outputs=1, num_inputs=3))

    end subroutine build_plain_network
!-------------------------------------------------------------------------------
    subroutine build_wide_network(net)
      !! Network with a different parameter count
      type(network_type), intent(out) :: net

      call net%add(input_layer_type(input_shape=[2]))
      call net%add(full_layer_type(num_outputs=4, num_inputs=2))
      call net%add(full_layer_type(num_outputs=1, num_inputs=4))

    end subroutine build_wide_network
!-------------------------------------------------------------------------------
    subroutine compile_network(net, optimiser)
      !! Compile the standard architecture with an optimiser
      type(network_type), intent(inout) :: net
      class(base_optimiser_type), intent(in) :: optimiser
      character(8), dimension(2) :: metric_names

      metric_names = [ 'loss    ', 'accuracy' ]
      call net%compile( &
           optimiser=optimiser, &
           loss_method='mse', &
           accuracy_method='mse', &
           metrics=metric_names, &
           batch_size=2, verbose=0 &
      )

    end subroutine compile_network
!-------------------------------------------------------------------------------
    subroutine compile_with_tag(net, tag)
      !! Compile the standard architecture with a built-in optimiser tag
      type(network_type), intent(inout) :: net
      character(*), intent(in) :: tag

      select case(trim(tag))
      case('base')
         call compile_network(net, base_optimiser_type(learning_rate=0.01_real32))
      case('sgd')
         call compile_network(net, sgd_optimiser_type( &
              learning_rate=0.01_real32, momentum=0.9_real32))
      case('rmsprop')
         call compile_network(net, rmsprop_optimiser_type( &
              learning_rate=0.01_real32, beta=0.9_real32))
      case('adagrad')
         call compile_network(net, adagrad_optimiser_type( &
              learning_rate=0.01_real32))
      case('adam')
         call compile_network(net, adam_optimiser_type( &
              learning_rate=0.01_real32))
      end select

    end subroutine compile_with_tag
!-------------------------------------------------------------------------------
    subroutine set_known_state(net)
      !! Set deterministic parameters and batch-normalisation buffers
      type(network_type), intent(inout) :: net
      real(real32), dimension(:), allocatable :: params
      integer :: i, nc
      integer :: nparams

      nparams = net%get_num_params()
      allocate(params(nparams))
      do i = 1, nparams
         params(i) = real(i, real32) * 0.013_real32 - 0.11_real32
      end do
      call net%set_params(params)
      deallocate(params)

      do i = 1, size(net%model)
         select type(layer => net%model(i)%layer)
         class is(batch_layer_type)
            nc = layer%num_channels
            layer%mean(1:nc) = [ (real(nc + i, real32) * 0.07_real32, &
                 i = 1, nc) ]
            layer%variance(1:nc) = [ (1.0_real32 + 0.1_real32 * real(i, real32), &
                 i = 1, nc) ]
         end select
      end do

    end subroutine set_known_state
!###############################################################################


!###############################################################################
! Test 1: model-state round-trip
!###############################################################################
    subroutine test_model_state(success)
      logical, intent(inout) :: success
      type(network_type) :: net_a, net_b
      real(real32) :: input_data(2,4)
      real(real32), allocatable :: out_a(:,:), out_b(:,:)
      integer :: status
      character(512) :: errmsg

      call build_network(net_a)
      call compile_network(net_a, adam_optimiser_type(learning_rate=0.01_real32))
      call set_known_state(net_a)
      call net_a%set_inference_mode()

      input_data = reshape( &
           [0.1_real32, 0.2_real32, 0.3_real32, 0.4_real32, &
                0.5_real32, 0.6_real32, 0.7_real32, 0.8_real32], [2,4] &
      )
      out_a = net_a%predict(input_data)

      call net_a%save_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, "save_model_state", &
           errmsg, success)

      call build_network(net_b)
      call compile_network(net_b, adam_optimiser_type(learning_rate=0.01_real32))
      call net_b%load_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, "load_model_state", &
           errmsg, success)

      call net_b%set_inference_mode()
      out_b = net_b%predict(input_data)

      call require_array_equal(net_a%get_params(), net_b%get_params(), &
           0._real32, "model parameters", success)
      call require_buffers_equal(net_a, net_b, success)
      call require_array_equal_2d(out_a, out_b, 0._real32, &
           "model-state predictions", success)

    end subroutine test_model_state
!###############################################################################


!###############################################################################
! Test 2: full-checkpoint round-trip
!###############################################################################
    subroutine test_full_checkpoint(success)
      logical, intent(inout) :: success
      type(network_type) :: net_a, net_b
      type(adam_optimiser_type) :: optimiser
      integer :: status
      character(512) :: errmsg

      optimiser = adam_optimiser_type( &
           learning_rate=0.007_real32, &
           beta1=0.85_real32, beta2=0.995_real32, epsilon=1.E-7_real32 &
      )

      call build_network(net_a)
      call compile_network(net_a, optimiser)
      call set_known_state(net_a)
      call set_training_metadata(net_a)
      call set_optimiser_state(net_a, 'adam')

      ! Configure the optimiser extras that must survive the checkpoint.
      net_a%optimiser%regularisation = .true.
      net_a%optimiser%regulariser = l2_regulariser_type( &
           l2=0.003_real32, l2_decoupled=0.002_real32, decoupled=.false.)
      net_a%optimiser%lr_decay = exp_lr_decay_type(decay_rate=0.05_real32)
      net_a%optimiser%clip_dict = clip_type( &
           clip_min=-2._real32, clip_max=2._real32, clip_norm=3._real32)

      call net_a%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, "save_checkpoint", &
           errmsg, success)

      call build_network(net_b)
      call compile_network(net_b, optimiser)
      call net_b%load_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, "load_checkpoint", &
           errmsg, success)

      call require_array_equal(net_a%get_params(), net_b%get_params(), &
           0._real32, "checkpoint parameters", success)
      call require_buffers_equal(net_a, net_b, success)
      call require_equal_int(net_a%epoch, net_b%epoch, &
           "checkpoint epoch", success)
      call require_equal_int(net_a%batch_size, net_b%batch_size, &
           "checkpoint batch_size", success)
      call require_close_real(net_a%loss_val, net_b%loss_val, 0._real32, &
           "checkpoint loss", success)
      call require_close_real(net_a%accuracy_val, net_b%accuracy_val, 0._real32, &
           "checkpoint accuracy", success)
      call compare_metrics(net_a, net_b, success)
      call compare_optimisers(net_a, net_b, success)

    end subroutine test_full_checkpoint
!###############################################################################


!###############################################################################
! Test 3: resume equivalence
!###############################################################################
    subroutine test_resume(success)
      logical, intent(inout) :: success
      type(network_type) :: net_a, net_b
      type(adam_optimiser_type) :: optimiser
      real(real32) :: train_x(2,6), train_y(1,6)
      real(real32), dimension(:), allocatable :: params_a, params_b
      integer :: saved_epoch, status
      character(512) :: errmsg

      call make_training_data(train_x, train_y)
      optimiser = adam_optimiser_type(learning_rate=0.01_real32)

      call build_plain_network(net_a)
      call compile_network(net_a, optimiser)
      call set_known_state(net_a)
      call net_a%train( &
           train_x, train_y, num_epochs=1, &
           shuffle_batches=.false., early_stopping=.false., verbose=-1)
      saved_epoch = net_a%epoch

      call net_a%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, "resume save_checkpoint", &
           errmsg, success)

      call net_a%train( &
           train_x, train_y, num_epochs=1, &
           shuffle_batches=.false., early_stopping=.false., verbose=-1)

      call build_plain_network(net_b)
      call compile_network(net_b, optimiser)
      call net_b%load_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, "resume load_checkpoint", &
           errmsg, success)
      call require_equal_int(net_b%epoch, saved_epoch, &
           "resume loaded epoch", success)
      call require_equal_int(net_b%epoch + 1, net_a%epoch, &
           "resume epoch advanced by one", success)

      call net_b%train( &
           train_x, train_y, num_epochs=1, &
           shuffle_batches=.false., early_stopping=.false., verbose=-1)

      params_a = net_a%get_params()
      params_b = net_b%get_params()
      call require_array_equal(params_a, params_b, 1.E-6_real32, &
           "resumed parameters", success)
      call compare_optimisers(net_a, net_b, success)

    end subroutine test_resume
!###############################################################################


!###############################################################################
! Test 4: optimiser coverage
!###############################################################################
    subroutine test_optimiser_coverage(success)
      logical, intent(inout) :: success
      character(7), dimension(5), parameter :: tags = &
           [ character(7) :: "base", "sgd", "rmsprop", "adagrad", "adam" ]
      integer :: i

      do i = 1, size(tags)
         call roundtrip_optimiser(trim(tags(i)), success)
      end do

    end subroutine test_optimiser_coverage
!-------------------------------------------------------------------------------
    subroutine roundtrip_optimiser(tag, success)
      character(*), intent(in) :: tag
      logical, intent(inout) :: success
      type(network_type) :: net_a, net_b
      integer :: status
      character(512) :: errmsg

      call build_network(net_a)
      call compile_with_tag(net_a, tag)
      call set_optimiser_state(net_a, tag)

      call net_a%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "optimiser "//trim(tag)//" save", errmsg, success)

      call build_network(net_b)
      call compile_with_tag(net_b, tag)
      call net_b%load_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "optimiser "//trim(tag)//" load", errmsg, success)

      call compare_optimisers(net_a, net_b, success)

    end subroutine roundtrip_optimiser
!-------------------------------------------------------------------------------
    subroutine set_training_metadata(net)
      !! Set deterministic training metadata and metric histories
      type(network_type), intent(inout) :: net

      net%epoch = 3
      net%batch_size = 2
      net%loss_val = 0.123_real32
      net%accuracy_val = 0.456_real32

      net%metrics(1)%key = 'loss'
      net%metrics(1)%val = 0.123_real32
      net%metrics(1)%active = .true.
      net%metrics(1)%threshold = 0.001_real32
      net%metrics(1)%window_width = 5
      net%metrics(1)%num_entries = 3
      allocate(net%metrics(1)%history(5))
      net%metrics(1)%history = [0.5_real32, 0.4_real32, 0.3_real32, &
           0.2_real32, 0.123_real32]

      net%metrics(2)%key = 'accuracy'
      net%metrics(2)%val = 0.456_real32
      net%metrics(2)%active = .true.
      net%metrics(2)%threshold = 0.01_real32
      net%metrics(2)%window_width = 4
      net%metrics(2)%num_entries = 2
      allocate(net%metrics(2)%history(4))
      net%metrics(2)%history = [0.1_real32, 0.2_real32, 0.3_real32, &
           0.456_real32]

    end subroutine set_training_metadata
!-------------------------------------------------------------------------------
    subroutine set_optimiser_state(net, tag)
      !! Give each built-in optimiser distinctive non-default state
      type(network_type), intent(inout) :: net
      character(*), intent(in) :: tag
      integer :: i, n

      n = net%num_params
      net%optimiser%learning_rate = 0.0123_real32
      net%optimiser%iter = 7
      net%optimiser%epoch = 3
      net%optimiser%clip_dict%l_min_max = .true.
      net%optimiser%clip_dict%l_norm = .true.
      net%optimiser%clip_dict%min = -1.5_real32
      net%optimiser%clip_dict%max = 1.5_real32
      net%optimiser%clip_dict%norm = 2.5_real32

      select type(opt => net%optimiser)
      type is(sgd_optimiser_type)
         opt%momentum = 0.8_real32
         opt%nesterov = .true.
         do i = 1, n
            opt%velocity(i) = real(i, real32) * 0.001_real32
         end do
      type is(rmsprop_optimiser_type)
         opt%beta = 0.85_real32
         opt%epsilon = 1.E-7_real32
         do i = 1, n
            opt%moving_avg(i) = real(i, real32) * 0.002_real32
         end do
      type is(adagrad_optimiser_type)
         opt%epsilon = 2.E-7_real32
         do i = 1, n
            opt%sum_squares(i) = real(i, real32) * 0.003_real32
         end do
      type is(adam_optimiser_type)
         opt%beta1 = 0.81_real32
         opt%beta2 = 0.991_real32
         opt%epsilon = 3.E-7_real32
         do i = 1, n
            opt%m(i) = real(i, real32) * 0.004_real32
            opt%v(i) = real(i, real32) * 0.005_real32
         end do
      end select

    end subroutine set_optimiser_state
!###############################################################################


!###############################################################################
! Test 5: untrained checkpoint
!###############################################################################
    subroutine test_untrained(success)
      logical, intent(inout) :: success
      type(network_type) :: net_a, net_b
      type(adam_optimiser_type) :: optimiser
      integer :: status
      character(512) :: errmsg

      optimiser = adam_optimiser_type(learning_rate=0.01_real32)

      call build_network(net_a)
      call compile_network(net_a, optimiser)
      call net_a%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "untrained save_checkpoint", errmsg, success)

      call build_network(net_b)
      call compile_network(net_b, optimiser)
      call net_b%load_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "untrained load_checkpoint", errmsg, success)

      call require_equal_int(net_b%epoch, 0, "untrained epoch", success)
      call require_array_equal(net_a%get_params(), net_b%get_params(), &
           0._real32, "untrained parameters", success)
      call require_buffers_equal(net_a, net_b, success)
      call compare_optimisers(net_a, net_b, success)

    end subroutine test_untrained
!###############################################################################


!###############################################################################
! Test 6: negative tests
!###############################################################################
    subroutine test_negative(success)
      logical, intent(inout) :: success
      type(network_type) :: net_a, net_b, net_fresh
      integer :: status
      character(512) :: errmsg

      ! Different parameter count -------------------------------------------------
      call build_network(net_a)
      call compile_network(net_a, adam_optimiser_type(learning_rate=0.01_real32))
      call net_a%save_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "negative save model", errmsg, success)

      call build_wide_network(net_b)
      call compile_network(net_b, adam_optimiser_type(learning_rate=0.01_real32))
      call net_b%load_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INCOMPATIBLE, &
           "parameter-count mismatch", errmsg, success)

      ! Same total count but different shapes -------------------------------------
      call build_shape_network(net_a, .true.)
      call compile_network(net_a, adam_optimiser_type(learning_rate=0.01_real32))
      call net_a%save_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "shape save model", errmsg, success)

      call build_shape_network(net_b, .false.)
      call compile_network(net_b, adam_optimiser_type(learning_rate=0.01_real32))
      call net_b%load_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INCOMPATIBLE, &
           "shape mismatch", errmsg, success)

      ! Adam checkpoint into an SGD network ---------------------------------------
      call build_network(net_a)
      call compile_network(net_a, adam_optimiser_type(learning_rate=0.01_real32))
      call net_a%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "optimiser-mismatch save", errmsg, success)

      call build_network(net_b)
      call compile_network(net_b, sgd_optimiser_type(learning_rate=0.01_real32))
      call net_b%load_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INCOMPATIBLE, &
           "optimiser mismatch", errmsg, success)

      ! Model-state file passed to load_checkpoint and vice versa -----------------
      call build_network(net_a)
      call compile_network(net_a, adam_optimiser_type(learning_rate=0.01_real32))
      call net_a%save_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "cross-format model save", errmsg, success)

      call build_network(net_b)
      call compile_network(net_b, adam_optimiser_type(learning_rate=0.01_real32))
      call net_b%load_checkpoint( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, &
           "model file as checkpoint", errmsg, success)

      call net_a%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "cross-format checkpoint save", errmsg, success)
      call net_b%load_model_state( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, &
           "checkpoint file as model state", errmsg, success)

      ! Truncated file ------------------------------------------------------------
      call truncate_file(model_file, trunc_file, 20)
      call net_b%load_model_state( &
           trunc_file, verbose=0, status=status, errmsg=errmsg)
      if(status.ne.ATHENA_MODEL_IO_ERROR.and. &
           status.ne.ATHENA_MODEL_INVALID)then
         success = .false.
         write(0,*) "truncated file returned unexpected status: ", status
      end if

      ! Save/load before compile --------------------------------------------------
      call build_network(net_fresh)
      call net_fresh%save_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, &
           "save_model_state before compile", errmsg, success)
      call net_fresh%load_model_state( &
           model_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, &
           "load_model_state before compile", errmsg, success)
      call net_fresh%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, &
           "save_checkpoint before compile", errmsg, success)
      call net_fresh%load_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, &
           "load_checkpoint before compile", errmsg, success)

    end subroutine test_negative
!-------------------------------------------------------------------------------
    subroutine build_shape_network(net, variant)
      !! Two architectures with equal parameter totals but different shapes
      type(network_type), intent(out) :: net
      logical, intent(in) :: variant

      if(variant)then
         call net%add(input_layer_type(input_shape=[2]))
         call net%add(full_layer_type(num_outputs=2, num_inputs=2))
         call net%add(batchnorm1d_layer_type(input_shape=[2]))
         call net%add(full_layer_type(num_outputs=1, num_inputs=2))
      else
         call net%add(input_layer_type(input_shape=[2]))
         call net%add(full_layer_type(num_outputs=1, num_inputs=2))
         call net%add(batchnorm1d_layer_type(input_shape=[1]))
         call net%add(full_layer_type(num_outputs=4, num_inputs=1))
      end if

    end subroutine build_shape_network
!-------------------------------------------------------------------------------
    subroutine truncate_file(source, target, nbytes)
      character(*), intent(in) :: source, target
      integer, intent(in) :: nbytes
      integer :: in_unit, out_unit
      character(64) :: buffer
      integer :: n

      n = min(nbytes, len(buffer))
      open(newunit=in_unit, file=source, status='old', access='stream', &
           form='unformatted', action='read')
      read(in_unit) buffer(1:n)
      close(in_unit)
      open(newunit=out_unit, file=target, status='replace', access='stream', &
           form='unformatted', action='write')
      write(out_unit) buffer(1:n)
      close(out_unit)

    end subroutine truncate_file
!###############################################################################


!###############################################################################
! Test 7: failed checkpoint loads must not mutate the destination network
!###############################################################################
    subroutine test_checkpoint_truncation(success)
      logical, intent(inout) :: success
      type(network_type) :: source
      type(adam_optimiser_type) :: optimiser
      integer :: status, file_size
      character(512) :: errmsg

      optimiser = adam_optimiser_type(learning_rate=0.01_real32)

      call build_network(source)
      call compile_network(source, optimiser)
      call set_known_state(source)
      call set_training_metadata(source)
      call set_optimiser_state(source, 'adam')
      call source%save_checkpoint( &
           ckpt_file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_OK, &
           "truncation source save", errmsg, success)
      if(status.ne.ATHENA_MODEL_OK) return

      inquire(file=ckpt_file, size=file_size)
      call copy_prefix(ckpt_file, trunc_ckpt, file_size - 4)
      call check_bad_checkpoint_load( &
           trunc_ckpt, "truncated checkpoint", success)

      call copy_with_extra(ckpt_file, over_ckpt, 4)
      call check_bad_checkpoint_load( &
           over_ckpt, "oversized checkpoint", success)

    end subroutine test_checkpoint_truncation
!-------------------------------------------------------------------------------
    subroutine check_bad_checkpoint_load(file, label, success)
      character(*), intent(in) :: file, label
      logical, intent(inout) :: success
      type(network_type) :: dest, snapshot
      type(adam_optimiser_type) :: optimiser
      integer :: status, epoch_before, batch_before
      real(real32) :: loss_before, accuracy_before
      real(real32), dimension(:), allocatable :: params_before
      real(real32), dimension(:), allocatable :: hist1_before, hist2_before
      character(512) :: errmsg

      optimiser = adam_optimiser_type(learning_rate=0.01_real32)
      call build_network(dest)
      call compile_network(dest, optimiser)
      call set_sentinel_metadata(dest)
      call set_sentinel_optimiser_state(dest)

      epoch_before = dest%epoch
      batch_before = dest%batch_size
      loss_before = dest%loss_val
      accuracy_before = dest%accuracy_val
      params_before = dest%get_params()
      allocate(hist1_before(size(dest%metrics(1)%history)))
      hist1_before = dest%metrics(1)%history
      allocate(hist2_before(size(dest%metrics(2)%history)))
      hist2_before = dest%metrics(2)%history
      snapshot%optimiser = dest%optimiser

      call dest%load_checkpoint( &
           file, verbose=0, status=status, errmsg=errmsg)
      call require_status(status, ATHENA_MODEL_INVALID, label, errmsg, success)

      call require_equal_int(dest%epoch, epoch_before, &
           trim(label)//" epoch unchanged", success)
      call require_equal_int(dest%batch_size, batch_before, &
           trim(label)//" batch_size unchanged", success)
      call require_close_real(dest%loss_val, loss_before, 0._real32, &
           trim(label)//" loss unchanged", success)
      call require_close_real(dest%accuracy_val, accuracy_before, 0._real32, &
           trim(label)//" accuracy unchanged", success)
      call require_array_equal(dest%get_params(), params_before, 0._real32, &
           trim(label)//" parameters unchanged", success)
      call require_array_equal(dest%metrics(1)%history, hist1_before, &
           0._real32, trim(label)//" metric 1 history unchanged", success)
      call require_array_equal(dest%metrics(2)%history, hist2_before, &
           0._real32, trim(label)//" metric 2 history unchanged", success)
      call compare_optimisers(snapshot, dest, success)

    end subroutine check_bad_checkpoint_load
!-------------------------------------------------------------------------------
    subroutine set_sentinel_metadata(net)
      !! Distinct destination metadata that must survive a failed load
      type(network_type), intent(inout) :: net

      net%epoch = 77
      net%batch_size = 9
      net%loss_val = 5.5_real32
      net%accuracy_val = 0.125_real32

      if(allocated(net%metrics(1)%history)) deallocate(net%metrics(1)%history)
      net%metrics(1)%key = 'loss'
      net%metrics(1)%val = 5.5_real32
      net%metrics(1)%active = .false.
      net%metrics(1)%threshold = 0.75_real32
      net%metrics(1)%window_width = 6
      net%metrics(1)%num_entries = 4
      allocate(net%metrics(1)%history(6))
      net%metrics(1)%history = [6.0_real32, 5.0_real32, 4.0_real32, &
           3.0_real32, 2.0_real32, 5.5_real32]

      if(allocated(net%metrics(2)%history)) deallocate(net%metrics(2)%history)
      net%metrics(2)%key = 'accuracy'
      net%metrics(2)%val = 0.125_real32
      net%metrics(2)%active = .true.
      net%metrics(2)%threshold = 0.5_real32
      net%metrics(2)%window_width = 3
      net%metrics(2)%num_entries = 3
      allocate(net%metrics(2)%history(3))
      net%metrics(2)%history = [0.9_real32, 0.8_real32, 0.125_real32]

    end subroutine set_sentinel_metadata
!-------------------------------------------------------------------------------
    subroutine set_sentinel_optimiser_state(net)
      !! Distinct destination optimiser state that must survive a failed load
      type(network_type), intent(inout) :: net
      integer :: i

      net%optimiser%name = 'sentinel'
      net%optimiser%learning_rate = 0.777_real32
      net%optimiser%iter = 91
      net%optimiser%epoch = 17
      net%optimiser%regularisation = .false.
      select type(opt => net%optimiser)
      type is(adam_optimiser_type)
         opt%beta1 = 0.7_real32
         opt%beta2 = 0.8_real32
         opt%epsilon = 1.E-4_real32
         do i = 1, net%num_params
            opt%m(i) = -real(i, real32) * 0.011_real32
            opt%v(i) = -real(i, real32) * 0.012_real32
         end do
      end select

    end subroutine set_sentinel_optimiser_state
!-------------------------------------------------------------------------------
    subroutine copy_prefix(source, target, nbytes)
      character(*), intent(in) :: source, target
      integer, intent(in) :: nbytes
      integer :: in_unit, out_unit, chunk
      integer :: remaining
      character(4096) :: buffer

      open(newunit=in_unit, file=source, status='old', access='stream', &
           form='unformatted', action='read')
      open(newunit=out_unit, file=target, status='replace', access='stream', &
           form='unformatted', action='write')
      remaining = nbytes
      do while(remaining.gt.0)
         chunk = min(len(buffer), remaining)
         read(in_unit) buffer(1:chunk)
         write(out_unit) buffer(1:chunk)
         remaining = remaining - chunk
      end do
      close(in_unit)
      close(out_unit)

    end subroutine copy_prefix
!-------------------------------------------------------------------------------
    subroutine copy_with_extra(source, target, extra_bytes)
      character(*), intent(in) :: source, target
      integer, intent(in) :: extra_bytes
      integer :: out_unit, file_size
      integer(int32) :: padding

      inquire(file=source, size=file_size)
      call copy_prefix(source, target, file_size)
      padding = 0_int32
      open(newunit=out_unit, file=target, status='old', access='stream', &
           form='unformatted', action='write')
      if(extra_bytes.gt.0) &
           write(out_unit, pos=file_size + 1) padding
      close(out_unit)

    end subroutine copy_with_extra
!###############################################################################


!###############################################################################
! Shared checks
!###############################################################################
    subroutine make_training_data(train_x, train_y)
      real(real32), dimension(:,:), intent(out) :: train_x
      real(real32), dimension(:,:), intent(out) :: train_y
      integer :: i, n

      n = size(train_x, 2)
      do i = 1, n
         train_x(1,i) = real(i, real32) * 0.11_real32
         train_x(2,i) = real(i, real32) * 0.07_real32 - 0.2_real32
         train_y(1,i) = 0.8_real32 * train_x(1,i) - &
              0.3_real32 * train_x(2,i) + 0.05_real32
      end do

    end subroutine make_training_data
!-------------------------------------------------------------------------------
    subroutine require_status(status, expected, label, errmsg, success)
      integer, intent(in) :: status, expected
      character(*), intent(in) :: label, errmsg
      logical, intent(inout) :: success

      if(status.ne.expected)then
         success = .false.
         write(0,'("FAILED: ",A," (status ",I0,", expected ",I0,"): ",A)') &
              trim(label), status, expected, trim(errmsg)
      end if

    end subroutine require_status
!-------------------------------------------------------------------------------
    subroutine require_equal_int(a, b, label, success)
      integer, intent(in) :: a, b
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(a.ne.b)then
         success = .false.
         write(0,'("FAILED: ",A," (",I0," /= ",I0,")")') trim(label), a, b
      end if

    end subroutine require_equal_int
!-------------------------------------------------------------------------------
    subroutine require_close_real(a, b, tol, label, success)
      real(real32), intent(in) :: a, b, tol
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(abs(a-b).gt.tol)then
         success = .false.
         write(0,'("FAILED: ",A," (",ES12.5," vs ",ES12.5,")")') &
              trim(label), a, b
      end if

    end subroutine require_close_real
!-------------------------------------------------------------------------------
    subroutine require_array_equal(a, b, tol, label, success)
      real(real32), dimension(:), intent(in) :: a, b
      real(real32), intent(in) :: tol
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(size(a).ne.size(b))then
         success = .false.
         write(0,'("FAILED: ",A," size mismatch (",I0," vs ",I0,")")') &
              trim(label), size(a), size(b)
         return
      end if
      if(size(a).eq.0) return
      if(maxval(abs(a-b)).gt.tol)then
         success = .false.
         write(0,'("FAILED: ",A," (max diff ",ES12.5,")")') &
              trim(label), maxval(abs(a-b))
      end if

    end subroutine require_array_equal
!-------------------------------------------------------------------------------
    subroutine require_array_equal_2d(a, b, tol, label, success)
      real(real32), dimension(:,:), intent(in) :: a, b
      real(real32), intent(in) :: tol
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(any(shape(a).ne.shape(b)))then
         success = .false.
         write(0,*) "FAILED: ", trim(label), " shape mismatch"
         return
      end if
      if(size(a).eq.0) return
      if(maxval(abs(a-b)).gt.tol)then
         success = .false.
         write(0,'("FAILED: ",A," (max diff ",ES12.5,")")') &
              trim(label), maxval(abs(a-b))
      end if

    end subroutine require_array_equal_2d
!-------------------------------------------------------------------------------
    subroutine require_buffers_equal(net_a, net_b, success)
      type(network_type), intent(in) :: net_a, net_b
      logical, intent(inout) :: success

      integer :: i
      logical :: found_a, found_b

      if(size(net_a%model).ne.size(net_b%model))then
         success = .false.
         write(0,*) "FAILED: model size mismatch"
         return
      end if
      do i = 1, size(net_a%model)
         found_a = .false.
         found_b = .false.
         select type(layer_a => net_a%model(i)%layer)
         class is(batch_layer_type)
            found_a = .true.
            select type(layer_b => net_b%model(i)%layer)
            class is(batch_layer_type)
               found_b = .true.
               call require_array_equal(layer_a%mean, layer_b%mean, 0._real32, &
                    "batchnorm mean", success)
               call require_array_equal(layer_a%variance, layer_b%variance, &
                    0._real32, "batchnorm variance", success)
            end select
         end select
         if(found_a.neqv.found_b)then
            success = .false.
            write(0,*) "FAILED: batchnorm layer presence mismatch at ", i
         end if
      end do

    end subroutine require_buffers_equal
!-------------------------------------------------------------------------------
    subroutine compare_metrics(net_a, net_b, success)
      type(network_type), intent(in) :: net_a, net_b
      logical, intent(inout) :: success
      integer :: i

      do i = 1, 2
         if(trim(net_a%metrics(i)%key).ne.trim(net_b%metrics(i)%key))then
            success = .false.
            write(0,*) "FAILED: metric key mismatch"
         end if
         call require_close_real(net_a%metrics(i)%val, net_b%metrics(i)%val, &
              0._real32, "metric value", success)
         if(net_a%metrics(i)%active.neqv.net_b%metrics(i)%active)then
            success = .false.
            write(0,*) "FAILED: metric active mismatch"
         end if
         call require_close_real(net_a%metrics(i)%threshold, &
              net_b%metrics(i)%threshold, 0._real32, "metric threshold", success)
         call require_equal_int(net_a%metrics(i)%window_width, &
              net_b%metrics(i)%window_width, "metric window_width", success)
         call require_equal_int(net_a%metrics(i)%num_entries, &
              net_b%metrics(i)%num_entries, "metric num_entries", success)
         if(allocated(net_a%metrics(i)%history).neqv. &
              allocated(net_b%metrics(i)%history))then
            success = .false.
            write(0,*) "FAILED: metric history allocation mismatch"
         else if(allocated(net_a%metrics(i)%history))then
            call require_array_equal(net_a%metrics(i)%history, &
                 net_b%metrics(i)%history, 0._real32, "metric history", success)
         end if
      end do

    end subroutine compare_metrics
!-------------------------------------------------------------------------------
    subroutine compare_optimisers(net_a, net_b, success)
      type(network_type), intent(in) :: net_a, net_b
      logical, intent(inout) :: success
      class(base_optimiser_type), allocatable :: o1, o2

      o1 = net_a%optimiser
      o2 = net_b%optimiser

      if(trim(o1%name).ne.trim(o2%name))then
         success = .false.
         write(0,'("FAILED: optimiser name mismatch (''",A,"'' vs ''",A,"'')")') &
              trim(o1%name), trim(o2%name)
      end if
      call require_close_real(o1%learning_rate, o2%learning_rate, 0._real32, &
           "optimiser learning_rate", success)
      call require_equal_int(o1%iter, o2%iter, "optimiser iter", success)
      call require_equal_int(o1%epoch, o2%epoch, "optimiser epoch", success)
      if(o1%regularisation.neqv.o2%regularisation)then
         success = .false.
         write(0,*) "FAILED: optimiser regularisation flag mismatch"
      end if
      call compare_regulariser(o1, o2, success)
      call compare_lr_decay(o1, o2, success)
      if(o1%clip_dict%l_min_max.neqv.o2%clip_dict%l_min_max)then
         success = .false.
         write(0,*) "FAILED: clip min/max flag mismatch"
      end if
      if(o1%clip_dict%l_norm.neqv.o2%clip_dict%l_norm)then
         success = .false.
         write(0,*) "FAILED: clip norm flag mismatch"
      end if
      call require_close_real(o1%clip_dict%min, o2%clip_dict%min, 0._real32, &
           "clip min", success)
      call require_close_real(o1%clip_dict%max, o2%clip_dict%max, 0._real32, &
           "clip max", success)
      call require_close_real(o1%clip_dict%norm, o2%clip_dict%norm, 0._real32, &
           "clip norm", success)

      select type(a => o1)
      type is(sgd_optimiser_type)
         select type(b => o2)
         type is(sgd_optimiser_type)
            call require_close_real(a%momentum, b%momentum, 0._real32, &
                 "sgd momentum", success)
            if(a%nesterov.neqv.b%nesterov)then
               success = .false.
               write(0,*) "FAILED: sgd nesterov mismatch"
            end if
            call require_array_equal(a%velocity, b%velocity, 0._real32, &
                 "sgd velocity", success)
         end select
      type is(rmsprop_optimiser_type)
         select type(b => o2)
         type is(rmsprop_optimiser_type)
            call require_close_real(a%beta, b%beta, 0._real32, &
                 "rmsprop beta", success)
            call require_close_real(a%epsilon, b%epsilon, 0._real32, &
                 "rmsprop epsilon", success)
            call require_array_equal(a%moving_avg, b%moving_avg, 0._real32, &
                 "rmsprop moving_avg", success)
         end select
      type is(adagrad_optimiser_type)
         select type(b => o2)
         type is(adagrad_optimiser_type)
            call require_close_real(a%epsilon, b%epsilon, 0._real32, &
                 "adagrad epsilon", success)
            call require_array_equal(a%sum_squares, b%sum_squares, 0._real32, &
                 "adagrad sum_squares", success)
         end select
      type is(adam_optimiser_type)
         select type(b => o2)
         type is(adam_optimiser_type)
            call require_close_real(a%beta1, b%beta1, 0._real32, &
                 "adam beta1", success)
            call require_close_real(a%beta2, b%beta2, 0._real32, &
                 "adam beta2", success)
            call require_close_real(a%epsilon, b%epsilon, 0._real32, &
                 "adam epsilon", success)
            call require_array_equal(a%m, b%m, 0._real32, "adam m", success)
            call require_array_equal(a%v, b%v, 0._real32, "adam v", success)
         end select
      end select

    end subroutine compare_optimisers
!-------------------------------------------------------------------------------
    subroutine compare_regulariser(o1, o2, success)
      class(base_optimiser_type), intent(in) :: o1, o2
      logical, intent(inout) :: success

      if(allocated(o1%regulariser).neqv.allocated(o2%regulariser))then
         success = .false.
         write(0,*) "FAILED: regulariser allocation mismatch"
         return
      end if
      if(.not.allocated(o1%regulariser)) return

      select type(r1 => o1%regulariser)
      type is(l1_regulariser_type)
         select type(r2 => o2%regulariser)
         type is(l1_regulariser_type)
            call require_close_real(r1%l1, r2%l1, 0._real32, "l1", success)
         class default
            success = .false.
            write(0,*) "FAILED: regulariser type mismatch"
         end select
      type is(l2_regulariser_type)
         select type(r2 => o2%regulariser)
         type is(l2_regulariser_type)
            call require_close_real(r1%l2, r2%l2, 0._real32, "l2", success)
            call require_close_real(r1%l2_decoupled, r2%l2_decoupled, &
                 0._real32, "l2_decoupled", success)
            if(r1%decoupled.neqv.r2%decoupled)then
               success = .false.
               write(0,*) "FAILED: l2 decoupled mismatch"
            end if
         class default
            success = .false.
            write(0,*) "FAILED: regulariser type mismatch"
         end select
      type is(l1l2_regulariser_type)
         select type(r2 => o2%regulariser)
         type is(l1l2_regulariser_type)
            call require_close_real(r1%l1, r2%l1, 0._real32, "l1l2 l1", &
                 success)
            call require_close_real(r1%l2, r2%l2, 0._real32, "l1l2 l2", &
                 success)
         class default
            success = .false.
            write(0,*) "FAILED: regulariser type mismatch"
         end select
      end select

    end subroutine compare_regulariser
!-------------------------------------------------------------------------------
    subroutine compare_lr_decay(o1, o2, success)
      class(base_optimiser_type), intent(in) :: o1, o2
      logical, intent(inout) :: success

      if(allocated(o1%lr_decay).neqv.allocated(o2%lr_decay))then
         success = .false.
         write(0,*) "FAILED: lr_decay allocation mismatch"
         return
      end if
      if(.not.allocated(o1%lr_decay)) return

      if(trim(o1%lr_decay%name).ne.trim(o2%lr_decay%name))then
         success = .false.
         write(0,'("FAILED: lr_decay name mismatch (''",A,"'' vs ''",A,"'')")') &
              trim(o1%lr_decay%name), trim(o2%lr_decay%name)
      end if
      call require_close_real(o1%lr_decay%decay_rate, &
           o2%lr_decay%decay_rate, 0._real32, "lr_decay rate", success)
      if(o1%lr_decay%iterate_per_epoch.neqv. &
           o2%lr_decay%iterate_per_epoch)then
         success = .false.
         write(0,*) "FAILED: lr_decay iterate_per_epoch mismatch"
      end if

      select type(d1 => o1%lr_decay)
      type is(step_lr_decay_type)
         select type(d2 => o2%lr_decay)
         type is(step_lr_decay_type)
            call require_equal_int(d1%decay_steps, d2%decay_steps, &
                 "lr_decay steps", success)
         class default
            success = .false.
            write(0,*) "FAILED: lr_decay type mismatch"
         end select
      type is(inv_lr_decay_type)
         select type(d2 => o2%lr_decay)
         type is(inv_lr_decay_type)
            call require_close_real(d1%decay_power, d2%decay_power, &
                 0._real32, "lr_decay power", success)
         class default
            success = .false.
            write(0,*) "FAILED: lr_decay type mismatch"
         end select
      class default
         ! base or exponential decay needs no extra fields
      end select

    end subroutine compare_lr_decay
!-------------------------------------------------------------------------------
    subroutine delete_if_exists(path)
      character(*), intent(in) :: path
      integer :: funit
      logical :: exists

      inquire(file=path, exist=exists)
      if(exists)then
         open(newunit=funit, file=path)
         close(funit, status="delete")
      end if

    end subroutine delete_if_exists
!###############################################################################

  end subroutine run_test_checkpoint
end module test_checkpoint_case
