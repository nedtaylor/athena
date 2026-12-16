program test_group_operators
  use test_neural_operator_layer_case, only: run_test_neural_operator_layer
  use test_dynamic_lno_layer_case, only: run_test_dynamic_lno_layer
  use test_fixed_lno_layer_case, only: run_test_fixed_lno_layer
  use test_spectral_filter_layer_case, only: run_test_spectral_filter_layer
  use test_orthogonal_attention_layer_case, only: run_test_orthogonal_attention_layer
  use test_orthogonal_nop_layer_case, only: run_test_orthogonal_nop_layer
  use test_router_layer_case, only: run_test_router_layer
  use test_moe_combine_layer_case, only: run_test_moe_combine_layer
  implicit none

  call run_test_neural_operator_layer()
  call run_test_dynamic_lno_layer()
  call run_test_fixed_lno_layer()
  call run_test_spectral_filter_layer()
  call run_test_orthogonal_attention_layer()
  call run_test_orthogonal_nop_layer()
  call run_test_router_layer()
  call run_test_moe_combine_layer()

end program test_group_operators
