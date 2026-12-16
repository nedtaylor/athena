program test_group_network_io
  use test_network_case, only: run_test_network
  use test_full_network_case, only: run_test_full_network
  use test_full_layer_case, only: run_test_full_layer
  use test_container_layer_registry_case, only: run_test_container_layer_registry
  use test_io_layer_coverage_case, only: run_test_io_layer_coverage
  use test_io_registry_extensibility_case, only: run_test_io_registry_extensibility
  use test_checkpoint_case, only: run_test_checkpoint
  use test_custom_layer_text_io_case, only: run_test_custom_layer_text_io
  use test_io_layer_matrix_case, only: run_test_io_layer_matrix
  use test_model_file_size_case, only: run_test_model_file_size
  implicit none

  character(512) :: cli_arg

  if(command_argument_count() .ge. 1)then
     call get_command_argument(1, cli_arg)
     select case(trim(cli_arg))
     case('bench')
        call run_test_full_layer()
        stop 0
     case('child')
        call run_test_model_file_size()
        stop 0
     case('full', 'conv', 'pool', 'batchnorm', 'activation', 'flatten', &
          'reshape', 'dropout', 'dropblock', 'pad', 'merge', 'block')
        call run_test_io_layer_matrix()
        stop 0
     case default
        write(0,'(A)') 'test_group_network_io: unknown argument: '// &
             trim(cli_arg)
        stop 1
     end select
  end if

  call run_test_network()
  call run_test_full_network()
  call run_test_full_layer()
  call run_test_container_layer_registry()
  call run_test_io_layer_coverage()
  call run_test_io_registry_extensibility()
  call run_test_checkpoint()
  call run_test_custom_layer_text_io()
  call run_test_io_layer_matrix()
  call run_test_model_file_size()

end program test_group_network_io
