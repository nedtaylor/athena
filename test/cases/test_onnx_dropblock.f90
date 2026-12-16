module test_onnx_dropblock_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__dropblock2d_layer, only: dropblock2d_layer_type
  use athena__dropblock3d_layer, only: dropblock3d_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__onnx, only: write_onnx, read_onnx
  use diffstruc, only: array_type
  use athena__base_layer, only: base_layer_type
  use athena__misc_types, only: onnx_initialiser_type, ATHENA_ONNX_OK
  use athena__onnx_creators, only: create_from_onnx_dropblock2d_layer
  implicit none
  private
  public :: run_test_onnx_dropblock
contains
  subroutine run_test_onnx_dropblock()

    logical :: success
    type(array_type), dimension(16,1) :: live_inputs
    integer :: live_input_count = 0
    character(1024) :: self, arg

    success = .true.

    if(command_argument_count().ge.1)then
       call get_command_argument(1, arg)
       if(trim(arg).eq."malformed")then
          call run_malformed_child()
          stop
       end if
    end if

    call check_dropblock2d(success)
    call check_dropblock3d(success)

    call get_command_argument(0, self)
    call check_malformed_metadata(self, success)

    if(success)then
       write(*,*) 'test_onnx_dropblock passed all tests'
    else
       write(0,*) 'test_onnx_dropblock failed one or more tests'
       stop 1
    end if

  contains

    subroutine check_dropblock2d(success)
      logical, intent(inout) :: success
      type(network_type) :: net, text_net, onnx_net
      integer, dimension(3) :: input_shape
      real(real32), allocatable :: reference(:,:), restored(:,:)
      integer :: status
      character(512) :: errmsg
      logical :: found

      input_shape = [3,3,1]
      call net%add(input_layer_type(input_shape=input_shape))
      call net%add(dropblock2d_layer_type( &
           rate=0.5_real32, block_size=2, input_shape=input_shape))
      call compile_network(net)
      call net%set_inference_mode()
      reference = evaluate_network(net, input_shape)

      call net%print("test_onnx_dropblock2d.txt")
      call text_net%read("test_onnx_dropblock2d.txt")
      call compile_network(text_net)
      call text_net%set_inference_mode()
      restored = evaluate_network(text_net, input_shape)
      call require_same(restored, reference, "dropblock2d text", success)
      call require_dropblock2d(text_net, 0.5_real32, 2, input_shape, &
           found, success)

      call write_onnx("test_onnx_dropblock2d.json", net, &
           status=status, errmsg=errmsg)
      call require(status.eq.ATHENA_ONNX_OK, &
           "dropblock2d ONNX write failed: "//trim(errmsg), success)
      call require(.not.file_contains( &
           "test_onnx_dropblock2d.json", '"Unknown"'), &
      "dropblock2d JSON contains Unknown", success)
      onnx_net = read_onnx("test_onnx_dropblock2d.json", &
           status=status, errmsg=errmsg)
      call require(status.eq.ATHENA_ONNX_OK, &
           "dropblock2d ONNX read failed: "//trim(errmsg), success)
      if(status.eq.ATHENA_ONNX_OK)then
         call compile_network(onnx_net)
         call onnx_net%set_inference_mode()
         restored = evaluate_network(onnx_net, input_shape)
         call require_same(restored, reference, "dropblock2d ONNX", success)
         call require_dropblock2d(onnx_net, 0.5_real32, 2, input_shape, &
              found, success)
      end if

      call delete_if_exists("test_onnx_dropblock2d.txt")
      call delete_if_exists("test_onnx_dropblock2d.json")
    end subroutine check_dropblock2d

    subroutine check_dropblock3d(success)
      logical, intent(inout) :: success
      type(network_type) :: net, text_net, onnx_net
      integer, dimension(4) :: input_shape
      real(real32), allocatable :: reference(:,:), restored(:,:)
      integer :: status
      character(512) :: errmsg
      logical :: found

      input_shape = [2,2,2,1]
      call net%add(input_layer_type(input_shape=input_shape))
      call net%add(dropblock3d_layer_type( &
           rate=0.4_real32, block_size=2, input_shape=input_shape))
      call compile_network(net)
      call net%set_inference_mode()
      reference = evaluate_network(net, input_shape)

      call net%print("test_onnx_dropblock3d.txt")
      call text_net%read("test_onnx_dropblock3d.txt")
      call compile_network(text_net)
      call text_net%set_inference_mode()
      restored = evaluate_network(text_net, input_shape)
      call require_same(restored, reference, "dropblock3d text", success)
      call require_dropblock3d(text_net, 0.4_real32, 2, input_shape, &
           found, success)

      call write_onnx("test_onnx_dropblock3d.json", net, &
           status=status, errmsg=errmsg)
      call require(status.eq.ATHENA_ONNX_OK, &
           "dropblock3d ONNX write failed: "//trim(errmsg), success)
      call require(.not.file_contains( &
           "test_onnx_dropblock3d.json", '"Unknown"'), &
      "dropblock3d JSON contains Unknown", success)
      onnx_net = read_onnx("test_onnx_dropblock3d.json", &
           status=status, errmsg=errmsg)
      call require(status.eq.ATHENA_ONNX_OK, &
           "dropblock3d ONNX read failed: "//trim(errmsg), success)
      if(status.eq.ATHENA_ONNX_OK)then
         call compile_network(onnx_net)
         call onnx_net%set_inference_mode()
         restored = evaluate_network(onnx_net, input_shape)
         call require_same(restored, reference, "dropblock3d ONNX", success)
         call require_dropblock3d(onnx_net, 0.4_real32, 2, input_shape, &
              found, success)
      end if

      call delete_if_exists("test_onnx_dropblock3d.txt")
      call delete_if_exists("test_onnx_dropblock3d.json")
    end subroutine check_dropblock3d

    subroutine check_malformed_metadata(self, success)
      character(*), intent(in) :: self
      logical, intent(inout) :: success
      integer :: exitstat, cmdstat
      character(*), parameter :: log_file = "test_onnx_dropblock_malformed.log"

      call delete_if_exists(log_file)
      call execute_command_line( &
           "'"//trim(self)//"' malformed > "//log_file//" 2>&1", &
           exitstat=exitstat, cmdstat=cmdstat)
      call require(exitstat.ne.0, &
           "malformed dropblock metadata did not fail", success)
      call require(file_contains(log_file, "dropblock metadata has invalid rate"), &
           "malformed dropblock metadata did not report a clear error", success)
      call require(.not.file_contains(log_file, "SIGSEGV"), &
           "malformed dropblock metadata caused a segmentation fault", success)
      call delete_if_exists(log_file)
    end subroutine check_malformed_metadata

    subroutine run_malformed_child()
      type(onnx_initialiser_type), allocatable :: inits(:)
      class(base_layer_type), allocatable :: layer

      allocate(inits(0))
      layer = create_from_onnx_dropblock2d_layer( &
           "athena_nop_1", &
           "subtype=dropblock2d;rate=2.0;block_size=2;input_shape=3 3 1", &
           inits, 0)
      ! The creator is expected to stop before returning.
      stop 0
    end subroutine run_malformed_child

    subroutine compile_network(net)
      type(network_type), intent(inout) :: net

      call net%compile( &
           optimiser = base_optimiser_type(learning_rate=0.01_real32), &
           loss_method = "mse" &
      )
      call net%set_batch_size(1)
    end subroutine compile_network

    function evaluate_network(net, input_shape) result(output)
      type(network_type), intent(inout) :: net
      integer, intent(in) :: input_shape(:)
      real(real32), allocatable :: output(:,:)
      real(real32), allocatable :: values(:)
      integer :: leaf_id, i

      allocate(values(product(input_shape)))
      values = [ (real(i, real32), i = 1, size(values)) ]
      live_input_count = live_input_count + 1
      call live_inputs(live_input_count,1)%allocate( &
           array_shape=[input_shape, 1])
      call live_inputs(live_input_count,1)%set(values)
      call net%forward(live_inputs(live_input_count:live_input_count,1:1))
      leaf_id = net%auto_graph%vertex(net%leaf_vertices(1))%id
      allocate(output, source=net%model(leaf_id)%layer%output(1,1)%val)
      deallocate(values)
    end function evaluate_network

    subroutine require_same(output, reference, label, success)
      real(real32), intent(in) :: output(:,:), reference(:,:)
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(any(shape(output).ne.shape(reference)))then
         success = .false.
         write(0,*) trim(label)//" output shape changed"
      elseif(any(abs(output-reference).gt.1.E-5_real32))then
         success = .false.
         write(0,*) trim(label)//" output changed"
      end if
    end subroutine require_same

    subroutine require_dropblock2d(net, rate, block_size, input_shape, &
         found, success)
      type(network_type), intent(in) :: net
      real(real32), intent(in) :: rate
      integer, intent(in) :: block_size, input_shape(:)
      logical, intent(out) :: found
      logical, intent(inout) :: success
      integer :: i

      found = .false.
      do i = 1, size(net%model)
         select type(layer => net%model(i)%layer)
         type is(dropblock2d_layer_type)
            found = .true.
            if(abs(layer%rate-rate).gt.1.E-6_real32 .or. &
                 layer%block_size.ne.block_size .or. &
                 any(layer%input_shape.ne.input_shape))then
               success = .false.
               write(0,*) "dropblock2d state was not restored"
            end if
         end select
      end do
      call require(found, "dropblock2d dynamic type was not restored", success)
    end subroutine require_dropblock2d

    subroutine require_dropblock3d(net, rate, block_size, input_shape, &
         found, success)
      type(network_type), intent(in) :: net
      real(real32), intent(in) :: rate
      integer, intent(in) :: block_size, input_shape(:)
      logical, intent(out) :: found
      logical, intent(inout) :: success
      integer :: i

      found = .false.
      do i = 1, size(net%model)
         select type(layer => net%model(i)%layer)
         type is(dropblock3d_layer_type)
            found = .true.
            if(abs(layer%rate-rate).gt.1.E-6_real32 .or. &
                 layer%block_size.ne.block_size .or. &
                 any(layer%input_shape.ne.input_shape))then
               success = .false.
               write(0,*) "dropblock3d state was not restored"
            end if
         end select
      end do
      call require(found, "dropblock3d dynamic type was not restored", success)
    end subroutine require_dropblock3d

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

  end subroutine run_test_onnx_dropblock
end module test_onnx_dropblock_case
