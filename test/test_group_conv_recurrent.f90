program test_group_conv_recurrent
  use test_conv1d_layer_case, only: run_test_conv1d_layer
  use test_conv2d_layer_case, only: run_test_conv2d_layer
  use test_conv3d_layer_case, only: run_test_conv3d_layer
  use test_conv1d_network_case, only: run_test_conv1d_network
  use test_conv2d_network_case, only: run_test_conv2d_network
  use test_conv3d_network_case, only: run_test_conv3d_network
  use test_recurrent_layer_case, only: run_test_recurrent_layer
  implicit none

  call run_test_conv1d_layer()
  call run_test_conv2d_layer()
  call run_test_conv3d_layer()
  call run_test_conv1d_network()
  call run_test_conv2d_network()
  call run_test_conv3d_network()
  call run_test_recurrent_layer()

end program test_group_conv_recurrent
