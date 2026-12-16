program test_group_graph
  use test_diffstruc_extd_case, only: run_test_diffstruc_extd
  use test_diffstruc_extd_kipf_case, only: run_test_diffstruc_extd_kipf
  use test_threaded_reductions_case, only: run_test_threaded_reductions
  use test_duvenaud_msgpass_layer_case, only: run_test_duvenaud_msgpass_layer
  use test_kipf_msgpass_layer_case, only: run_test_kipf_msgpass_layer
  use test_gno_layer_case, only: run_test_gno_layer
  use test_msgpass_network_case, only: run_test_msgpass_network
  use test_network_input_dispatch_case, only: run_test_network_input_dispatch
  use test_forward_eval_input_lifetime_case, only: run_test_forward_eval_input_lifetime
  use test_inverse_design_input_copy_case, only: run_test_inverse_design_input_copy
  implicit none

  call run_test_diffstruc_extd()
  call run_test_diffstruc_extd_kipf()
  call run_test_threaded_reductions()
  call run_test_duvenaud_msgpass_layer()
  call run_test_kipf_msgpass_layer()
  call run_test_gno_layer()
  call run_test_msgpass_network()
  call run_test_network_input_dispatch()
  call run_test_forward_eval_input_lifetime()
  call run_test_inverse_design_input_copy()

end program test_group_graph
