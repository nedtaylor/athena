module test_onnx_recurrent_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__recurrent_layer, only: recurrent_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__onnx, only: write_onnx, read_onnx
  use athena__misc_types, only: ATHENA_ONNX_OK, ATHENA_ONNX_UNSUPPORTED
  implicit none
  private
  public :: run_test_onnx_recurrent
contains
  subroutine run_test_onnx_recurrent()
    type(network_type) :: network, imported_network
    real(real32), allocatable :: reference(:,:), restored(:,:)
    real(real32), allocatable :: reference_params(:), restored_params(:)
    real(real32) :: input_data(3,1)
    integer :: status
    logical :: success, found
    character(512) :: errmsg
    character(*), parameter :: file = "test_onnx_recurrent.json"

    success = .true.
    found = .false.
    input_data(:,1) = [0.25_real32, -0.5_real32, 0.75_real32]

    call network%add(input_layer_type(input_shape=[3]))
    call network%add(recurrent_layer_type( &
         input_size = 3, hidden_size = 4, use_bias = .true., &
         activation = "tanh", kernel_initialiser = "ones", &
         bias_initialiser = "zeros" &
    ))
    call compile_network(network)
    call network%reset_state()
    reference = network%predict(input_data)
    reference_params = network%get_params()

    ! ONNX exports the RNN with a zero initial state for one step, so a
    ! persisted hidden state must be rejected rather than silently dropped.
    call write_onnx(file, network, status=status, errmsg=errmsg)
    call require(status.eq.ATHENA_ONNX_UNSUPPORTED, &
         "recurrent export with active hidden state was not rejected", success)
    call require(.not.file_exists(file), &
         "rejected recurrent export left an output file", success)

    call network%reset_state()
    call write_onnx(file, network, status=status, errmsg=errmsg)
    call require(status.eq.ATHENA_ONNX_OK, &
         "write_onnx failed: "//trim(errmsg), success)
    call require(.not.file_contains(file, '"Unknown"'), &
         "exported JSON contains Unknown", success)

    imported_network = read_onnx(file, status=status, errmsg=errmsg)
    call require(status.eq.ATHENA_ONNX_OK, &
         "read_onnx failed: "//trim(errmsg), success)
    if(status.eq.ATHENA_ONNX_OK)then
       call compile_network(imported_network)
       call imported_network%reset_state()
       restored = imported_network%predict(input_data)
       restored_params = imported_network%get_params()

       if(any(shape(restored).ne.shape(reference)))then
          success = .false.
          write(0,*) "recurrent ONNX output shape changed"
       elseif(any(abs(restored-reference).gt.1.E-5_real32))then
          success = .false.
          write(0,*) "recurrent ONNX output changed"
       end if
       if(size(restored_params).ne.size(reference_params))then
          success = .false.
          write(0,*) "recurrent ONNX parameter count changed"
       elseif(any(abs(restored_params-reference_params).gt.1.E-5_real32))then
          success = .false.
          write(0,*) "recurrent ONNX parameters changed"
       end if

       block
         integer :: i
         do i = 1, size(imported_network%model)
            select type(layer => imported_network%model(i)%layer)
            type is(recurrent_layer_type)
               found = .true.
            end select
         end do
       end block
       call require(found, "recurrent ONNX dynamic type was not restored", success)
    end if

    call delete_if_exists(file)

    if(success)then
       write(*,*) 'test_onnx_recurrent passed all tests'
    else
       write(0,*) 'test_onnx_recurrent failed one or more tests'
       stop 1
    end if

  contains

    subroutine compile_network(net)
      type(network_type), intent(inout) :: net

      call net%compile( &
           optimiser = base_optimiser_type(learning_rate=0.01_real32), &
           loss_method = "mse" &
      )
      call net%set_batch_size(1)

    end subroutine compile_network

    subroutine require(condition, message, success)
      logical, intent(in) :: condition
      character(*), intent(in) :: message
      logical, intent(inout) :: success

      if(.not.condition)then
         success = .false.
         write(0,'(A)') trim(message)
      end if

    end subroutine require

    logical function file_contains(path, needle)
      character(*), intent(in) :: path, needle
      integer :: unit, stat
      character(131072) :: line

      file_contains = .false.
      open(newunit=unit, file=path, status="old", action="read", iostat=stat)
      if(stat.ne.0) return
      do
         read(unit,'(A)',iostat=stat) line
         if(stat.ne.0) exit
         if(index(line, needle).gt.0)then
            file_contains = .true.
            exit
         end if
      end do
      close(unit)
    end function file_contains

    logical function file_exists(path)
      character(*), intent(in) :: path
      inquire(file=path, exist=file_exists)
    end function file_exists

    subroutine delete_if_exists(path)
      character(*), intent(in) :: path
      integer :: unit
      logical :: exists

      inquire(file=path, exist=exists)
      if(exists)then
         open(newunit=unit, file=path)
         close(unit, status="delete")
      end if
    end subroutine delete_if_exists

  end subroutine run_test_onnx_recurrent
end module test_onnx_recurrent_case
