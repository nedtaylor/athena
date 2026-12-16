program test_group_onnx
  use test_onnx_case, only: run_test_onnx
  use test_onnx_gnn_case, only: run_test_onnx_gnn
  use test_onnx_nop_case, only: run_test_onnx_nop
  use test_onnx_recurrent_case, only: run_test_onnx_recurrent
  use test_onnx_duvenaud_gnn_case, only: run_test_onnx_duvenaud_gnn
  use test_custom_layer_onnx_io_case, only: run_test_custom_layer_onnx_io
  use test_onnx_dropblock_case, only: run_test_onnx_dropblock
  implicit none

  character(512) :: cli_arg

  if(command_argument_count() .ge. 1)then
     call get_command_argument(1, cli_arg)
     select case(trim(cli_arg))
     case('malformed')
        call run_test_onnx_dropblock()
        stop 0
     case default
        write(0,'(A)') 'test_group_onnx: unknown argument: '//trim(cli_arg)
        stop 1
     end select
  end if

  call run_test_onnx()
  call run_test_onnx_gnn()
  call run_test_onnx_nop()
  call run_test_onnx_recurrent()
  call run_test_onnx_duvenaud_gnn()
  call run_test_custom_layer_onnx_io()
  call run_test_onnx_dropblock()

end program test_group_onnx
