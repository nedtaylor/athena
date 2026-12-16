program test_group_core
  use test_accuracy_case, only: run_test_accuracy
  use test_clipper_case, only: run_test_clipper
  use test_io_utils_case, only: run_test_io_utils
  use test_initialisers_case, only: run_test_initialisers
  use test_loss_case, only: run_test_loss
  use test_lr_decay_case, only: run_test_lr_decay
  use test_metrics_case, only: run_test_metrics
  use test_misc_types_case, only: run_test_misc_types
  use test_normalisation_case, only: run_test_normalisation
  use test_optimiser_case, only: run_test_optimiser
  use test_padding_case, only: run_test_padding
  use test_random_case, only: run_test_random
  use test_regulariser_case, only: run_test_regulariser
  use test_shuffle_case, only: run_test_shuffle
  use test_split_case, only: run_test_split
  use test_tools_infile_case, only: run_test_tools_infile
  implicit none

  call run_test_accuracy()
  call run_test_clipper()
  call run_test_io_utils()
  call run_test_initialisers()
  call run_test_loss()
  call run_test_lr_decay()
  call run_test_metrics()
  call run_test_misc_types()
  call run_test_normalisation()
  call run_test_optimiser()
  call run_test_padding()
  call run_test_random()
  call run_test_regulariser()
  call run_test_shuffle()
  call run_test_split()
  call run_test_tools_infile()

end program test_group_core
