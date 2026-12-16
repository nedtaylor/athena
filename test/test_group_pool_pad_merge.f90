program test_group_pool_pad_merge
  use test_avgpool1d_layer_case, only: run_test_avgpool1d_layer
  use test_avgpool2d_layer_case, only: run_test_avgpool2d_layer
  use test_avgpool3d_layer_case, only: run_test_avgpool3d_layer
  use test_maxpool1d_layer_case, only: run_test_maxpool1d_layer
  use test_maxpool2d_layer_case, only: run_test_maxpool2d_layer
  use test_maxpool3d_layer_case, only: run_test_maxpool3d_layer
  use test_pad1d_layer_case, only: run_test_pad1d_layer
  use test_pad2d_layer_case, only: run_test_pad2d_layer
  use test_pad3d_layer_case, only: run_test_pad3d_layer
  use test_block_layer_case, only: run_test_block_layer
  use test_input_layer_case, only: run_test_input_layer
  use test_reshape_layer_case, only: run_test_reshape_layer
  use test_add_layer_case, only: run_test_add_layer
  use test_concat_layer_case, only: run_test_concat_layer
  implicit none

  call run_test_avgpool1d_layer()
  call run_test_avgpool2d_layer()
  call run_test_avgpool3d_layer()
  call run_test_maxpool1d_layer()
  call run_test_maxpool2d_layer()
  call run_test_maxpool3d_layer()
  call run_test_pad1d_layer()
  call run_test_pad2d_layer()
  call run_test_pad3d_layer()
  call run_test_block_layer()
  call run_test_input_layer()
  call run_test_reshape_layer()
  call run_test_add_layer()
  call run_test_concat_layer()

end program test_group_pool_pad_merge
