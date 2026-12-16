module test_io_layer_matrix_case
  use coreutils, only: real32
  use athena__misc_types, only: ATHENA_ONNX_OK, ATHENA_ONNX_UNSUPPORTED
  use athena__actv_layer, only: actv_layer_type
  use athena__add_layer, only: add_layer_type
  use athena__avgpool1d_layer, only: avgpool1d_layer_type
  use athena__avgpool2d_layer, only: avgpool2d_layer_type
  use athena__avgpool3d_layer, only: avgpool3d_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__batchnorm0d_layer, only: batchnorm0d_layer_type
  use athena__batchnorm1d_layer, only: batchnorm1d_layer_type
  use athena__batchnorm2d_layer, only: batchnorm2d_layer_type
  use athena__batchnorm3d_layer, only: batchnorm3d_layer_type
  use athena__block_layer, only: block_layer_type
  use athena__concat_layer, only: concat_layer_type
  use athena__container_layer, only: container_layer_type
  use athena__conv1d_layer, only: conv1d_layer_type
  use athena__conv2d_layer, only: conv2d_layer_type
  use athena__conv3d_layer, only: conv3d_layer_type
  use athena__dropblock2d_layer, only: dropblock2d_layer_type
  use athena__dropblock3d_layer, only: dropblock3d_layer_type
  use athena__dropout_layer, only: dropout_layer_type
  use athena__flatten_layer, only: flatten_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__input_layer, only: input_layer_type
  use athena__maxpool1d_layer, only: maxpool1d_layer_type
  use athena__maxpool2d_layer, only: maxpool2d_layer_type
  use athena__maxpool3d_layer, only: maxpool3d_layer_type
  use athena__network, only: network_type
  use athena__pad1d_layer, only: pad1d_layer_type
  use athena__pad2d_layer, only: pad2d_layer_type
  use athena__pad3d_layer, only: pad3d_layer_type
  use athena__onnx, only: read_onnx, read_onnx_into, write_onnx
  use athena__reshape_layer, only: reshape_layer_type
  use diffstruc, only: array_type
  implicit none
  private
  public :: run_test_io_layer_matrix
contains
  subroutine run_test_io_layer_matrix()

    logical :: success
    type(array_type), dimension(256,1) :: live_inputs
    integer :: live_input_count = 0
    integer :: nargs, i, exitstat
    character(256) :: arg, exe
    character(16), dimension(12) :: groups
    logical :: all_ok

    groups = [ character(16) :: &
         "full", "conv", "pool", "batchnorm", "activation", "flatten", &
         "reshape", "dropout", "dropblock", "pad", "merge", "block" ]

    success = .true.
    nargs = command_argument_count()

    if(nargs.eq.0)then
       call get_command_argument(0, exe)
       all_ok = .true.
       do i = 1, size(groups)
          call execute_command_line( &
               '"'//trim(exe)//'" '//trim(groups(i)), exitstat=exitstat)
          if(exitstat.ne.0)then
             all_ok = .false.
             write(0,'("test_io_layer_matrix group failed: ",A)') &
                  trim(groups(i))
          end if
       end do
       if(all_ok)then
          write(*,*) 'test_io_layer_matrix passed all tests'
       else
          write(0,*) 'test_io_layer_matrix failed one or more tests'
          stop 1
       end if
       return
    end if

    call get_command_argument(1, arg)

    select case(trim(arg))
    case('full')
       call run_full(success)
    case('conv')
       call run_conv(success)
    case('pool')
       call run_pool(success)
    case('batchnorm')
       call run_batchnorm(success)
    case('activation')
       call run_activation(success)
    case('flatten')
       call run_flatten(success)
    case('reshape')
       call run_reshape(success)
    case('dropout')
       call run_dropout(success)
    case('dropblock')
       call run_dropblock(success)
    case('pad')
       call run_pad(success)
    case('merge')
       call run_merge(success)
    case('block')
       call run_block(success)
    case default
       success = .false.
    end select

    if(.not.success) stop 1

  contains

    subroutine run_full(success)
      logical, intent(inout) :: success
      type(network_type) :: net

      call net%add(input_layer_type(input_shape=[4]))
      call net%add(full_layer_type( &
           num_outputs=3, activation="tanh", &
           kernel_initialiser="ones", bias_initialiser="zeros"))
      call check_case(net, [4], "full", 1, success)
    end subroutine run_full

    subroutine run_conv(success)
      logical, intent(inout) :: success
      type(network_type) :: net1, net2, net3

      call net1%add(input_layer_type(input_shape=[4,1]))
      call net1%add(conv1d_layer_type( &
           num_filters=3, kernel_size=2, activation="relu", &
           input_shape=[4,1]))
      call check_case(net1, [4,1], "conv1d", 1, success)

      call net2%add(input_layer_type(input_shape=[4,4,1]))
      call net2%add(conv2d_layer_type( &
           num_filters=3, kernel_size=2, activation="relu", &
           input_shape=[4,4,1]))
      call check_case(net2, [4,4,1], "conv2d", 1, success)

      call net3%add(input_layer_type(input_shape=[3,3,3,1]))
      call net3%add(conv3d_layer_type( &
           num_filters=2, kernel_size=2, activation="relu", &
           input_shape=[3,3,3,1]))
      call check_case(net3, [3,3,3,1], "conv3d", 1, success)
    end subroutine run_conv

    subroutine run_pool(success)
      logical, intent(inout) :: success
      type(network_type) :: net1, net2, net3, net4, net5, net6

      call net1%add(input_layer_type(input_shape=[4,1]))
      call net1%add(avgpool1d_layer_type(pool_size=2, input_shape=[4,1]))
      call check_case(net1, [4,1], "avgpool1d", 1, success)

      call net2%add(input_layer_type(input_shape=[4,4,1]))
      call net2%add(avgpool2d_layer_type(pool_size=2, input_shape=[4,4,1]))
      call check_case(net2, [4,4,1], "avgpool2d", 1, success)

      call net3%add(input_layer_type(input_shape=[3,3,3,1]))
      call net3%add(avgpool3d_layer_type(pool_size=2, input_shape=[3,3,3,1]))
      call check_case(net3, [3,3,3,1], "avgpool3d", 1, success)

      call net4%add(input_layer_type(input_shape=[4,1]))
      call net4%add(maxpool1d_layer_type(pool_size=2, input_shape=[4,1]))
      call check_case(net4, [4,1], "maxpool1d", 1, success)

      call net5%add(input_layer_type(input_shape=[4,4,1]))
      call net5%add(maxpool2d_layer_type(pool_size=2, input_shape=[4,4,1]))
      call check_case(net5, [4,4,1], "maxpool2d", 1, success)

      call net6%add(input_layer_type(input_shape=[3,3,3,1]))
      call net6%add(maxpool3d_layer_type(pool_size=2, input_shape=[3,3,3,1]))
      call check_case(net6, [3,3,3,1], "maxpool3d", 1, success)
    end subroutine run_pool

    subroutine run_batchnorm(success)
      logical, intent(inout) :: success
      type(network_type) :: net0, net1, net2, net3

      call net0%add(input_layer_type(input_shape=[3]))
      call net0%add(batchnorm0d_layer_type(num_inputs=3))
      call check_case(net0, [3], "batchnorm0d", 1, success)

      call net1%add(input_layer_type(input_shape=[4,2]))
      call net1%add(batchnorm1d_layer_type(input_shape=[4,2]))
      call check_case(net1, [4,2], "batchnorm1d", 1, success)

      call net2%add(input_layer_type(input_shape=[3,3,2]))
      call net2%add(batchnorm2d_layer_type(input_shape=[3,3,2]))
      call check_case(net2, [3,3,2], "batchnorm2d", 1, success)

      call net3%add(input_layer_type(input_shape=[2,2,2,2]))
      call net3%add(batchnorm3d_layer_type(input_shape=[2,2,2,2]))
      call check_case(net3, [2,2,2,2], "batchnorm3d", 1, success)
    end subroutine run_batchnorm

    subroutine run_activation(success)
      logical, intent(inout) :: success
      type(network_type) :: net

      call net%add(input_layer_type(input_shape=[4]))
      call net%add(actv_layer_type("relu", input_shape=[4]))
      call check_case(net, [4], "actv", 1, success)
    end subroutine run_activation

    subroutine run_flatten(success)
      logical, intent(inout) :: success
      type(network_type) :: net

      call net%add(input_layer_type(input_shape=[2,2]))
      call net%add(flatten_layer_type(input_shape=[2,2]))
      call check_case(net, [2,2], "flatten", 1, success)
    end subroutine run_flatten

    subroutine run_reshape(success)
      logical, intent(inout) :: success
      type(network_type) :: net

      call net%add(input_layer_type(input_shape=[2,2,3]))
      call net%add(reshape_layer_type(output_shape=[3,4], input_shape=[2,2,3]))
      call check_case(net, [2,2,3], "reshape", 0, success)
    end subroutine run_reshape

    subroutine run_dropout(success)
      logical, intent(inout) :: success
      type(network_type) :: net

      call net%add(input_layer_type(input_shape=[4]))
      call net%add(dropout_layer_type( &
           rate=0.5_real32, num_masks=1, input_shape=[4]))
      call check_case(net, [4], "dropout", 1, success)
    end subroutine run_dropout

    subroutine run_dropblock(success)
      logical, intent(inout) :: success
      type(network_type) :: net1, net2

      call net1%add(input_layer_type(input_shape=[3,3,1]))
      call net1%add(dropblock2d_layer_type( &
           rate=0.5_real32, block_size=2, input_shape=[3,3,1]))
      call check_case(net1, [3,3,1], "dropblock2d", 1, success)

      call net2%add(input_layer_type(input_shape=[2,2,2,1]))
      call net2%add(dropblock3d_layer_type( &
           rate=0.5_real32, block_size=2, input_shape=[2,2,2,1]))
      call check_case(net2, [2,2,2,1], "dropblock3d", 1, success)
    end subroutine run_dropblock

    subroutine run_pad(success)
      logical, intent(inout) :: success
      type(network_type) :: net1, net2, net3

      call net1%add(input_layer_type(input_shape=[3,1]))
      call net1%add(pad1d_layer_type( &
           padding=[1], method="constant", input_shape=[3,1]))
      call check_case(net1, [3,1], "pad1d", 0, success)

      call net2%add(input_layer_type(input_shape=[2,2,1]))
      call net2%add(pad2d_layer_type( &
           padding=[1,1], method="constant", input_shape=[2,2,1]))
      call check_case(net2, [2,2,1], "pad2d", 0, success)

      call net3%add(input_layer_type(input_shape=[2,2,2,1]))
      call net3%add(pad3d_layer_type( &
           padding=[1,1,1], method="constant", input_shape=[2,2,2,1]))
      call check_case(net3, [2,2,2,1], "pad3d", 0, success)
    end subroutine run_pad

    subroutine run_merge(success)
      logical, intent(inout) :: success
      type(network_type) :: net1, net2

      call net1%add(input_layer_type(input_shape=[3]))
      call net1%add(actv_layer_type("relu"), input_list=[1])
      call net1%add(actv_layer_type("tanh"), input_list=[1])
      call net1%add(add_layer_type(input_layer_ids=[2,3], input_rank=1), &
           input_list=[2,3])
      call check_case(net1, [3], "add", 0, success)

      call net2%add(input_layer_type(input_shape=[3]))
      call net2%add(actv_layer_type("relu"), input_list=[1])
      call net2%add(actv_layer_type("tanh"), input_list=[1])
      call net2%add(concat_layer_type(input_layer_ids=[2,3], input_rank=1), &
           input_list=[2,3])
      call check_case(net2, [3], "concat", 0, success)
    end subroutine run_merge

    subroutine run_block(success)
      logical, intent(inout) :: success
      type(network_type) :: net
      type(container_layer_type) :: layers(2)

      layers(1) = container_layer_type(full_layer_type( &
           num_outputs=3, kernel_initialiser="ones", &
           bias_initialiser="zeros"))
      layers(2) = container_layer_type(full_layer_type( &
           num_outputs=2, kernel_initialiser="ones", &
           bias_initialiser="zeros"))

      call net%add(input_layer_type(input_shape=[4]))
      call net%add(block_layer_type(layers=layers, input_shape=[4]))
      call check_case(net, [4], "block", 0, success)
    end subroutine run_block

    subroutine check_case(net, input_shape, label, onnx_mode, success)
      type(network_type), intent(inout) :: net
      integer, intent(in) :: input_shape(:)
      character(*), intent(in) :: label
      integer, intent(in) :: onnx_mode
      logical, intent(inout) :: success

      type(network_type) :: restored, onnx_restored
      real(real32), allocatable :: reference_output(:,:), restored_output(:,:)
      real(real32), allocatable :: reference_params(:), restored_params(:)
      character(256) :: text_file, onnx_file, errmsg
      integer :: status
      logical :: exists

      text_file = "test_io_matrix_"//trim(label)//".txt"
      onnx_file = "test_io_matrix_"//trim(label)//".json"

      call compile_network(net)
      call net%set_inference_mode()
      reference_output = evaluate_network(net, input_shape)
      reference_params = net%get_params()

      call net%print(trim(text_file))
      call restored%read(trim(text_file))
      call compile_network(restored)
      call restored%set_inference_mode()
      restored_output = evaluate_network(restored, input_shape)
      restored_params = restored%get_params()

      call require_outputs( &
           restored_output, reference_output, trim(label)//" text", success)
      call require_params( &
           restored_params, reference_params, trim(label)//" text", success)
      call require_types(restored, net, trim(label)//" text", success)

      if(onnx_mode .eq. 1)then
         call write_onnx(trim(onnx_file), net, status=status, errmsg=errmsg)
         call require_status( &
              status, ATHENA_ONNX_OK, trim(label)//" ONNX write", success)
         call require( &
              .not.file_contains(trim(onnx_file), '"Unknown"'), &
              trim(label)//" ONNX export contains Unknown", success)

#ifdef __INTEL_LLVM_COMPILER
         call read_onnx_into(onnx_restored, trim(onnx_file), &
              status=status, errmsg=errmsg)
#else
         onnx_restored = read_onnx( &
              trim(onnx_file), status=status, errmsg=errmsg)
#endif
         call require_status( &
              status, ATHENA_ONNX_OK, trim(label)//" ONNX read", success)
         if(status .eq. ATHENA_ONNX_OK)then
            call compile_network(onnx_restored)
            call onnx_restored%set_inference_mode()
            restored_output = evaluate_network(onnx_restored, input_shape)
            restored_params = onnx_restored%get_params()
            call require_outputs( &
                 restored_output, reference_output, trim(label)//" ONNX", success)
            call require_params( &
                 restored_params, reference_params, trim(label)//" ONNX", success)
         end if
      elseif(onnx_mode .eq. 0)then
         call delete_if_exists(trim(onnx_file))
         call write_onnx(trim(onnx_file), net, status=status, errmsg=errmsg)
         call require_status( &
              status, ATHENA_ONNX_UNSUPPORTED, &
              trim(label)//" ONNX unsupported", success)
         inquire(file=trim(onnx_file), exist=exists)
         call require(.not.exists, &
              trim(label)//" ONNX unsupported created a file", success)
      end if

      call delete_if_exists(trim(text_file))
      call delete_if_exists(trim(onnx_file))
    end subroutine check_case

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
      if(live_input_count.gt.size(live_inputs,1))then
         call fail("live input storage exhausted", success)
         allocate(output(0,0))
         return
      end if
      call live_inputs(live_input_count,1)%allocate( &
           array_shape=[input_shape, 1])
      call live_inputs(live_input_count,1)%set(values)
      call net%forward(live_inputs(live_input_count:live_input_count,1:1))
      leaf_id = net%auto_graph%vertex(net%leaf_vertices(1))%id
      allocate(output, source=net%model(leaf_id)%layer%output(1,1)%val)
      deallocate(values)
    end function evaluate_network

    subroutine require_outputs(output, reference, label, success)
      real(real32), intent(in) :: output(:,:), reference(:,:)
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(any(shape(output).ne.shape(reference)))then
         call fail(trim(label)//" output shape changed", success)
      elseif(any(abs(output-reference).gt.1.E-4_real32))then
         call fail(trim(label)//" output changed", success)
      end if
    end subroutine require_outputs

    subroutine require_params(params, reference, label, success)
      real(real32), intent(in) :: params(:), reference(:)
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(size(params).ne.size(reference))then
         call fail(trim(label)//" parameter count changed", success)
      elseif(size(params).gt.0)then
         if(any(abs(params-reference).gt.1.E-4_real32))then
            call fail(trim(label)//" parameters changed", success)
         end if
      end if
    end subroutine require_params

    subroutine require_types(restored, reference, label, success)
      type(network_type), intent(in) :: restored, reference
      character(*), intent(in) :: label
      logical, intent(inout) :: success
      integer :: i

      if(size(restored%model).ne.size(reference%model))then
         call fail(trim(label)//" layer count changed", success)
         return
      end if
      do i = 1, size(reference%model)
         if(trim(restored%model(i)%layer%type).ne. &
              trim(reference%model(i)%layer%type))then
            call fail(trim(label)//" layer type changed", success)
            return
         end if
      end do
    end subroutine require_types

    subroutine require_status(status, expected, label, success)
      integer, intent(in) :: status, expected
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(status.ne.expected)then
         call fail(trim(label)//" returned wrong status", success)
      end if
    end subroutine require_status

    subroutine require(condition, message, success)
      logical, intent(in) :: condition
      character(*), intent(in) :: message
      logical, intent(inout) :: success

      if(.not.condition) call fail(message, success)
    end subroutine require

    subroutine fail(message, success)
      character(*), intent(in) :: message
      logical, intent(inout) :: success

      success = .false.
      write(0,'(A)') trim(message)
    end subroutine fail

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

  end subroutine run_test_io_layer_matrix
end module test_io_layer_matrix_case
