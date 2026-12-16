module test_model_file_size_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__onnx, only: write_onnx
  use athena__misc_types, only: ATHENA_MODEL_OK, ATHENA_ONNX_OK
  implicit none
  private
  public :: run_test_model_file_size
contains
  subroutine run_test_model_file_size()

    logical :: success
    character(1024) :: self, arg
    integer :: num_args, exitstat

    character(*), parameter :: verbose_log = "test_model_file_size_verbose.log"
    character(*), parameter :: quiet_log = "test_model_file_size_quiet.log"
    character(*), parameter :: text_file = "test_model_file_size.txt"
    character(*), parameter :: onnx_file = "test_model_file_size.json"

    success = .true.

    num_args = command_argument_count()
    if(num_args.ge.1)then
       call get_command_argument(1, arg)
       if(trim(arg).eq."child")then
          call run_child()
          stop
       end if
    end if

    !----------------------------------------------------------------------------
    ! Run the writer in a child process so stdout can be inspected.
    !----------------------------------------------------------------------------
    call get_command_argument(0, self)
    call delete_if_exists(verbose_log)
    call delete_if_exists(quiet_log)

    call execute_command_line( &
         "'"//trim(self)//"' child 1 > "//verbose_log//" 2>&1", &
         exitstat=exitstat)
    call require(exitstat.eq.0, &
         "verbose child writer failed", success)
    call require(file_contains(verbose_log, "Expected model file size:"), &
         "verbose model write did not print a size estimate", success)
    call require(count_occurrences(verbose_log, &
         "Expected model file size:").eq.2, &
    "verbose model write did not print both text and ONNX estimates", &
    success)
    call require(file_contains(verbose_log, "bytes (estimate)"), &
         "size estimate was not labelled as an estimate", success)

    call execute_command_line( &
         "'"//trim(self)//"' child 0 > "//quiet_log//" 2>&1", &
         exitstat=exitstat)
    call require(exitstat.eq.0, &
         "quiet child writer failed", success)
    call require(.not.file_contains(quiet_log, "Expected model file size:"), &
         "non-verbose model write printed a size estimate", success)

    call delete_if_exists(verbose_log)
    call delete_if_exists(quiet_log)

    if(success)then
       write(*,*) 'test_model_file_size passed all tests'
    else
       write(0,*) 'test_model_file_size failed one or more tests'
       stop 1
    end if

  contains

    subroutine run_child()
      type(network_type) :: net
      integer :: verbose, status
      character(512) :: errmsg

      call get_command_argument(2, arg)
      read(arg,*) verbose

      call build_network(net)

      call net%print(text_file, verbose=verbose, status=status, errmsg=errmsg)
      if(status.ne.ATHENA_MODEL_OK)then
         write(0,*) "text write failed: ", trim(errmsg)
         stop 1
      end if
      call write_onnx(onnx_file, net, verbose=verbose, status=status, &
           errmsg=errmsg)
      if(status.ne.ATHENA_ONNX_OK)then
         write(0,*) "ONNX write failed: ", trim(errmsg)
         stop 1
      end if
      if(verbose.eq.0)then
         call require(file_exists(text_file), &
              "text model file was not created", success)
         call require(file_exists(onnx_file), &
              "ONNX model file was not created", success)
      end if
      call delete_if_exists(text_file)
      call delete_if_exists(onnx_file)
      if(.not.success) stop 1
    end subroutine run_child

    subroutine build_network(net)
      type(network_type), intent(inout) :: net

      call net%add(input_layer_type(input_shape=[2]))
      call net%add(full_layer_type(num_outputs=1))
      call net%compile( &
           optimiser = base_optimiser_type(learning_rate=0.01_real32), &
           loss_method = "mse" &
      )
      call net%set_batch_size(1)
    end subroutine build_network

    subroutine require(condition, message, success)
      logical, intent(in) :: condition
      character(*), intent(in) :: message
      logical, intent(inout) :: success

      if(.not.condition)then
         success = .false.
         write(0,'(A)') trim(message)
      end if
    end subroutine require

    logical function file_exists(path)
      character(*), intent(in) :: path
      inquire(file=path, exist=file_exists)
    end function file_exists

    logical function file_contains(path, needle)
      character(*), intent(in) :: path, needle
      file_contains = count_occurrences(path, needle).gt.0
    end function file_contains

    integer function count_occurrences(path, needle)
      character(*), intent(in) :: path, needle
      integer :: unit, stat, pos, start, line_len
      character(131072) :: line

      count_occurrences = 0
      if(len_trim(needle).eq.0) return
      open(newunit=unit, file=path, status="old", action="read", iostat=stat)
      if(stat.ne.0) return
      do
         read(unit,'(A)',iostat=stat) line
         if(stat.ne.0) exit
         line_len = len_trim(line)
         start = 1
         do while(start.le.line_len)
            pos = index(line(start:line_len), needle)
            if(pos.eq.0) exit
            count_occurrences = count_occurrences + 1
            start = start + pos - 1 + len_trim(needle)
         end do
      end do
      close(unit)
    end function count_occurrences

    subroutine delete_if_exists(path)
      character(*), intent(in) :: path
      integer :: io_unit
      logical :: exists

      inquire(file=path, exist=exists)
      if(exists)then
         open(newunit=io_unit, file=path)
         close(io_unit, status="delete")
      end if
    end subroutine delete_if_exists

  end subroutine run_test_model_file_size
end module test_model_file_size_case
