program test_group_activations
  use test_activation_layer_case, only: run_test_activation_layer
  use test_activation_onnx_case, only: run_test_activation_onnx
  use test_activations_case, only: run_test_activations
  use test_fused_operations_case, only: run_test_fused_operations
  use test_onnx_activation_attrs_case, only: run_test_onnx_activation_attrs
  use test_batchnorm_io_state_case, only: run_test_batchnorm_io_state
  use test_batchnorm1d_layer_case, only: run_test_batchnorm1d_layer
  use test_batchnorm2d_layer_case, only: run_test_batchnorm2d_layer
  use test_batchnorm3d_layer_case, only: run_test_batchnorm3d_layer
  use test_dropout_layer_case, only: run_test_dropout_layer
  use test_dropblock2d_layer_case, only: run_test_dropblock2d_layer
  use test_dropblock3d_layer_case, only: run_test_dropblock3d_layer
  implicit none

  call run_test_activation_layer()
  call run_test_activation_onnx()
  call run_test_activations()
  call run_test_fused_operations()
  call run_test_onnx_activation_attrs()
  call run_test_batchnorm_io_state()
  call run_test_batchnorm1d_layer()
  call run_test_batchnorm2d_layer()
  call run_test_batchnorm3d_layer()
  call run_test_dropout_layer()
  call run_test_dropblock2d_layer()
  call run_test_dropblock3d_layer()

end program test_group_activations
