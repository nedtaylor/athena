program test_group_onnx
  use test_onnx_case, only: run_test_onnx
  use test_onnx_gnn_case, only: run_test_onnx_gnn
  use test_onnx_nop_case, only: run_test_onnx_nop
  use test_onnx_recurrent_case, only: run_test_onnx_recurrent
  use test_onnx_duvenaud_gnn_case, only: run_test_onnx_duvenaud_gnn
  use test_custom_layer_onnx_io_case, only: run_test_custom_layer_onnx_io
  implicit none

  call run_test_onnx()
  call run_test_onnx_gnn()
  call run_test_onnx_nop()
  call run_test_onnx_recurrent()
  call run_test_onnx_duvenaud_gnn()
  call run_test_custom_layer_onnx_io()

end program test_group_onnx
