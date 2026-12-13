program custom_layer_io
  use coreutils, only: real32, stop_program
  use athena
  use custom_layer_io_example
  implicit none

  type(network_type) :: network, text_network, onnx_network
  real(real32) :: x(3,1)
  real(real32), allocatable :: reference(:,:), text_output(:,:)
  real(real32), allocatable :: onnx_output(:,:)
  real(real32), dimension(3) :: expected_scales
  integer :: status, unit
  logical :: success, found
  character(512) :: errmsg

  character(*), parameter :: text_file = &
       "example/custom_layer_io/custom_layer_io.txt"
  character(*), parameter :: onnx_file = &
       "example/custom_layer_io/custom_layer_io.json"

  success = .true.
  found = .false.
  expected_scales = [1.5_real32, -0.5_real32, 2.0_real32]
  x(:,1) = [1.0_real32, 2.0_real32, -3.0_real32]

  call register_layer_type("customscale", read_custom_scale_layer, status)
  if(status.ne.0) call stop_program("failed to register custom text reader")
  call register_onnx_layer_creator( &
       "Mul", create_from_onnx_custom_scale, status)
  if(status.ne.0) call stop_program("failed to register custom ONNX creator")

  call network%add(input_layer_type(input_shape=[3]))
  call network%add(custom_scale_layer_type(scales=expected_scales))
  call network%add(full_layer_type(num_outputs=2))
  call network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call network%set_batch_size(1)
  call network%set_inference_mode()
  reference = network%predict(x)

  call network%print(text_file, verbose=1, status=status, errmsg=errmsg)
  if(status.ne.ATHENA_MODEL_OK) call stop_program(trim(errmsg))
  call text_network%read(text_file)
  call text_network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call text_network%set_batch_size(1)
  call text_network%set_inference_mode()
  text_output = text_network%predict(x)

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
  onnx_output = onnx_network%predict(x)

  call require_same(text_output, reference, "text", success)
  call require_same(onnx_output, reference, "ONNX", success)
  call require_scale_state(text_network, expected_scales, found, success)
  if(.not.found)then
     success = .false.
     write(0,*) "text round-trip lost custom scale layer"
  end if
  found = .false.
  call require_scale_state(onnx_network, expected_scales, found, success)
  if(.not.found)then
     success = .false.
     write(0,*) "ONNX round-trip lost custom scale layer"
  end if

  open(newunit=unit, file=text_file)
  close(unit, status="delete")
  open(newunit=unit, file=onnx_file)
  close(unit, status="delete")

  if(success)then
     write(*,*) 'custom_layer_io example passed'
  else
     write(0,*) 'custom_layer_io example failed'
     stop 1
  end if

contains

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

  subroutine require_scale_state(net, expected, found, success)
    type(network_type), intent(in) :: net
    real(real32), intent(in) :: expected(:)
    logical, intent(out) :: found
    logical, intent(inout) :: success
    integer :: i

    found = .false.
    do i = 1, size(net%model)
       select type(layer => net%model(i)%layer)
       type is(custom_scale_layer_type)
          found = .true.
          if(.not.allocated(layer%scales))then
             success = .false.
             write(0,*) "custom scale layer has no scales"
          elseif(any(abs(layer%scales-expected).gt.1.E-6_real32))then
             success = .false.
             write(0,*) "custom scale state changed"
          end if
       end select
    end do
  end subroutine require_scale_state

end program custom_layer_io
