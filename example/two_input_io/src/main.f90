program two_input_io
  use coreutils, only: real32, stop_program
  use athena
  use two_input_io_example
  implicit none

  type(network_type) :: network, text_network, onnx_network
  type(array_type), dimension(2,1) :: x
  class(*), dimension(:,:), allocatable :: prediction
  real(real32), allocatable :: reference(:,:), text_output(:,:)
  real(real32), allocatable :: onnx_output(:,:)
  integer :: status, unit
  logical :: success, found
  character(512) :: errmsg

  character(*), parameter :: text_file = &
       "example/two_input_io/two_input_io.txt"
  character(*), parameter :: onnx_file = &
       "example/two_input_io/two_input_io.json"

  success = .true.
  found = .false.

  call x(1,1)%allocate(array_shape=[3,1])
  call x(2,1)%allocate(array_shape=[3,1])
  call x(1,1)%set(reshape([1.0_real32, 2.0_real32, 3.0_real32], [3,1]))
  call x(2,1)%set(reshape([4.0_real32, -1.0_real32, 0.5_real32], [3,1]))

  call register_layer_type("customsum", read_sum_layer, status)
  if(status.ne.0) call stop_program("failed to register custom text reader")
  call register_onnx_layer_creator( &
       "Sum", create_from_onnx_sum_layer, status)
  if(status.ne.0) call stop_program("failed to register custom ONNX creator")

  call network%add(input_layer_type(input_shape=[3], index=1))
  call network%add(input_layer_type(input_shape=[3], index=2))
  call network%add(sum_layer_type(input_rank=1), input_list=[1,2])
  call network%add(full_layer_type(num_outputs=1))
  call network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call network%set_batch_size(1)
  call network%set_inference_mode()
  prediction = network%predict(x)
  select type(prediction)
  type is(real(real32))
     allocate(reference, source=prediction)
  type is(array_type)
     allocate(reference, source=prediction(1,1)%val)
  class default
     call stop_program("unexpected prediction type")
  end select

  call network%print(text_file, verbose=1, status=status, errmsg=errmsg)
  if(status.ne.ATHENA_MODEL_OK) call stop_program(trim(errmsg))
  call text_network%read(text_file)
  call text_network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call text_network%set_batch_size(1)
  call text_network%set_inference_mode()
  text_output = evaluate_network(text_network, x)

  call write_onnx(onnx_file, network, verbose=1, status=status, &
       errmsg=errmsg)
  if(status.ne.ATHENA_ONNX_OK) call stop_program(trim(errmsg))
  onnx_network = read_onnx(onnx_file, status=status, errmsg=errmsg)
  if(status.ne.ATHENA_ONNX_OK) call stop_program(trim(errmsg))
  call onnx_network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call onnx_network%set_batch_size(1)
  call onnx_network%set_inference_mode()
  onnx_output = evaluate_network(onnx_network, x)

  call require_same(text_output, reference, "text", success)
  call require_same(onnx_output, reference, "ONNX", success)
  call require_sum_state(text_network, found, success)
  if(.not.found)then
     success = .false.
     write(0,*) "text round-trip lost custom sum layer"
  end if
  found = .false.
  call require_sum_state(onnx_network, found, success)
  if(.not.found)then
     success = .false.
     write(0,*) "ONNX round-trip lost custom sum layer"
  end if

  call x(1,1)%deallocate()
  call x(2,1)%deallocate()
  open(newunit=unit, file=text_file)
  close(unit, status="delete")
  open(newunit=unit, file=onnx_file)
  close(unit, status="delete")

  if(success)then
     write(*,*) 'two_input_io example passed'
  else
     write(0,*) 'two_input_io example failed'
     stop 1
  end if

contains

  function evaluate_network(net, input) result(output)
    type(network_type), intent(inout) :: net
    type(array_type), dimension(:,:), intent(in) :: input
    real(real32), allocatable :: output(:,:)
    class(*), dimension(:,:), allocatable :: prediction
    integer :: leaf_id

    prediction = net%predict(input)
    select type(prediction)
    type is(real(real32))
       allocate(output, source=prediction)
    type is(array_type)
       allocate(output, source=prediction(1,1)%val)
    class default
       call stop_program("unexpected prediction type")
       allocate(output(0,0))
    end select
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

  subroutine require_sum_state(net, found, success)
    type(network_type), intent(in) :: net
    logical, intent(out) :: found
    logical, intent(inout) :: success
    integer :: i

    found = .false.
    do i = 1, size(net%model)
       select type(layer => net%model(i)%layer)
       type is(sum_layer_type)
          found = .true.
          if(.not.allocated(layer%input_shape))then
             success = .false.
             write(0,*) "custom sum layer lost input shape"
          elseif(any(layer%input_shape.ne.[3]))then
             success = .false.
             write(0,*) "custom sum layer state changed"
          end if
       end select
    end do
  end subroutine require_sum_state

end program two_input_io
