program test_group_network_io
  use test_network_case, only: run_test_network
  use test_full_network_case, only: run_test_full_network
  use test_full_layer_case, only: run_test_full_layer
  use test_container_layer_registry_case, only: run_test_container_layer_registry
  use test_io_layer_coverage_case, only: run_test_io_layer_coverage
  use test_io_registry_extensibility_case, only: run_test_io_registry_extensibility
  use test_checkpoint_case, only: run_test_checkpoint
  use test_custom_layer_text_io_case, only: run_test_custom_layer_text_io
  implicit none

  call run_test_network()
  call run_test_full_network()
  call run_test_full_layer()
  call run_test_container_layer_registry()
  call run_test_io_layer_coverage()
  call run_test_io_registry_extensibility()
  call run_test_checkpoint()
  call run_test_custom_layer_text_io()

end program test_group_network_io
