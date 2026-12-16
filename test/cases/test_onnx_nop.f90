module test_onnx_nop_case
  use coreutils, only: real32
  use athena__optimiser, only: base_optimiser_type
  use athena__dynamic_lno_layer, only: dynamic_lno_layer_type
  use athena__fixed_lno_layer, only: fixed_lno_layer_type
  use athena__network, only: network_type
  use athena__neural_operator_layer, only: neural_operator_layer_type
  use athena__orthogonal_attention_layer, only: orthogonal_attention_layer_type
  use athena__orthogonal_nop_block, only: orthogonal_nop_block_type
  use athena__random, only: random_setup
  use athena__onnx, only: read_onnx, write_onnx
  use athena__spectral_filter_layer, only: spectral_filter_layer_type
  implicit none
  private
  public :: run_test_onnx_nop
contains
  subroutine run_test_onnx_nop()
    integer, parameter :: num_inputs = 24
    integer, parameter :: batch_size = 3
    logical :: success = .true.
    real(real32), parameter :: tol = 1.e-5_real32
    real(real32) :: input(num_inputs, batch_size)


!-------------------------------------------------------------------------------
! Exercise abstract and expanded ONNX round-trips for each NOP layer type.
!-------------------------------------------------------------------------------
    call random_setup(777, restart=.false.)
    call random_number(input)
    call check_dynamic_lno_roundtrip(input)
    call check_fixed_lno_roundtrip(input)
    call check_neural_operator_roundtrip(input)
    call check_orthogonal_nop_roundtrip(input)
    call check_spectral_filter_roundtrip(input)
    call check_orthogonal_attention_roundtrip(input)


!-------------------------------------------------------------------------------
! Check for failures.
!-------------------------------------------------------------------------------
    write(*,*) "----------------------------------------"
    if(success)then
       write(*,*) 'test_onnx_nop passed all tests'
    else
       write(0,*) 'test_onnx_nop failed one or more tests'
       stop 1
    end if


  contains

!-------------------------------------------------------------------------------
    subroutine check_dynamic_lno_roundtrip(input_batch)
      real(real32), intent(in) :: input_batch(:,:)
      type(network_type) :: network, imported_network
      real(real32), allocatable :: output_ref(:,:), output_new(:,:)

      call network%add(dynamic_lno_layer_type( &
           num_inputs = num_inputs, &
           num_outputs = 18, &
           num_modes = 6, &
           use_bias = .true., &
           activation = 'relu' &
      ))
      call compile_nop_network(network)
      output_ref = network%predict(input_batch)
      call check_text_roundtrip( &
           network, input_batch, output_ref, 'dynamic_lno')

      call write_onnx('test_dynamic_lno_model.json', network)
      imported_network = read_onnx('test_dynamic_lno_model.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'ATHENA dynamic_lno round-trip changed predictions')

      call write_onnx( &
           'test_dynamic_lno_model_expanded.json', network, &
           format='onnx_expanded' &
      )
      imported_network = read_onnx( &
           'test_dynamic_lno_model_expanded.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'expanded dynamic_lno round-trip changed predictions')
    end subroutine check_dynamic_lno_roundtrip

    !-------------------------------------------------------------------------------
    subroutine check_fixed_lno_roundtrip(input_batch)
      real(real32), intent(in) :: input_batch(:,:)
      type(network_type) :: network, imported_network
      real(real32), allocatable :: output_ref(:,:), output_new(:,:)

      call network%add(fixed_lno_layer_type( &
           num_inputs = num_inputs, &
           num_outputs = 12, &
           num_modes = 4, &
           use_bias = .true., &
           activation = 'relu' &
      ))
      call compile_nop_network(network)
      output_ref = network%predict(input_batch)
      call check_text_roundtrip( &
           network, input_batch, output_ref, 'fixed_lno')

      call write_onnx('test_fixed_lno_model.json', network)
      imported_network = read_onnx('test_fixed_lno_model.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'ATHENA fixed_lno round-trip changed predictions')

      call write_onnx( &
           'test_fixed_lno_model_expanded.json', network, &
           format='onnx_expanded' &
      )
      imported_network = read_onnx( &
           'test_fixed_lno_model_expanded.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'expanded fixed_lno round-trip changed predictions')
    end subroutine check_fixed_lno_roundtrip

    !-------------------------------------------------------------------------------
    subroutine check_neural_operator_roundtrip(input_batch)
      real(real32), intent(in) :: input_batch(:,:)
      type(network_type) :: network, imported_network
      real(real32), allocatable :: output_ref(:,:), output_new(:,:)

      call network%add(neural_operator_layer_type( &
           num_inputs = num_inputs, &
           num_outputs = 8, &
           use_bias = .true., &
           activation = 'tanh' &
      ))
      call compile_nop_network(network)
      output_ref = network%predict(input_batch)
      call check_text_roundtrip( &
           network, input_batch, output_ref, 'neural_operator')

      call write_onnx('test_neural_operator_model.json', network)
      imported_network = read_onnx('test_neural_operator_model.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'ATHENA neural_operator round-trip changed predictions')

      call write_onnx( &
           'test_neural_operator_model_expanded.json', network, &
           format='onnx_expanded' &
      )
      imported_network = read_onnx( &
           'test_neural_operator_model_expanded.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'expanded neural_operator round-trip changed predictions')
    end subroutine check_neural_operator_roundtrip

    !-------------------------------------------------------------------------------
    subroutine check_orthogonal_nop_roundtrip(input_batch)
      real(real32), intent(in) :: input_batch(:,:)
      type(network_type) :: network, imported_network
      real(real32), allocatable :: output_ref(:,:), output_new(:,:)

      write(*,'("Checking orthogonal_nop ONNX round-trip")')

      call network%add(orthogonal_nop_block_type( &
           num_inputs = num_inputs, &
           num_outputs = 10, &
           num_basis = 5, &
           use_bias = .true., &
           activation = 'swish' &
      ))
      call compile_nop_network(network)
      output_ref = network%predict(input_batch)
      call check_text_roundtrip( &
           network, input_batch, output_ref, 'orthogonal_nop')

      call write_onnx('test_orthogonal_nop_model.json', network)
      imported_network = read_onnx('test_orthogonal_nop_model.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'ATHENA orthogonal_nop round-trip changed predictions')
    end subroutine check_orthogonal_nop_roundtrip

    !-------------------------------------------------------------------------------
    subroutine check_orthogonal_attention_roundtrip(input_batch)
      real(real32), intent(in) :: input_batch(:,:)
      type(network_type) :: network, imported_network
      type(orthogonal_attention_layer_type) :: attn_layer
      real(real32), allocatable :: output_ref(:,:), output_new(:,:)

      write(*,'("Checking orthogonal_attention ONNX round-trip")')

      attn_layer = orthogonal_attention_layer_type( &
           num_inputs = num_inputs, &
           num_outputs = 9, &
           num_basis = 4, &
           use_bias = .true., &
           activation = 'leaky_relu' &
      )
      attn_layer%params(2)%val(:,1) = &
           [0.4_real32, -0.2_real32, 0.1_real32, -0.5_real32]
      call network%add(attn_layer)
      call compile_nop_network(network)
      output_ref = network%predict(input_batch)
      call check_text_roundtrip( &
           network, input_batch, output_ref, 'orthogonal_attention')

      call write_onnx('test_orthogonal_attention_model.json', network)
      imported_network = read_onnx( &
           'test_orthogonal_attention_model.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'ATHENA orthogonal_attention round-trip changed predictions')
    end subroutine check_orthogonal_attention_roundtrip

    !-------------------------------------------------------------------------------
    subroutine check_spectral_filter_roundtrip(input_batch)
      real(real32), intent(in) :: input_batch(:,:)
      type(network_type) :: network, imported_network
      real(real32), allocatable :: output_ref(:,:), output_new(:,:)

      write(*,'("Checking spectral_filter ONNX round-trip")')

      call network%add(spectral_filter_layer_type( &
           num_inputs = num_inputs, &
           num_outputs = 11, &
           num_modes = 5, &
           use_bias = .true., &
           activation = 'sigmoid' &
      ))
      call compile_nop_network(network)
      output_ref = network%predict(input_batch)
      call check_text_roundtrip( &
           network, input_batch, output_ref, 'spectral_filter')

      call write_onnx( &
           'test_spectral_filter_model_expanded.json', network, &
           format='onnx_expanded' &
      )
      imported_network = read_onnx( &
           'test_spectral_filter_model_expanded.json', verbose=0)
      call compile_nop_network(imported_network)
      output_new = imported_network%predict(input_batch)
      call require_close(output_new, output_ref, &
           'expanded spectral_filter round-trip changed predictions')
    end subroutine check_spectral_filter_roundtrip

    !-------------------------------------------------------------------------------
    subroutine build_nop_network(net)
      type(network_type), intent(out) :: net

      call net%add(dynamic_lno_layer_type( &
           num_inputs = num_inputs, &
           num_outputs = 18, &
           num_modes = 6, &
           use_bias = .true., &
           activation = 'relu' &
      ))
      call net%add(fixed_lno_layer_type( &
           num_outputs = 12, &
           num_modes = 4, &
           use_bias = .true., &
           activation = 'relu' &
      ))
      call net%add(neural_operator_layer_type( &
           num_outputs = 8, &
           use_bias = .true., &
           activation = 'tanh' &
      ))

      call compile_nop_network(net)
    end subroutine build_nop_network

!-------------------------------------------------------------------------------
    subroutine check_text_roundtrip(net, input_batch, reference, label)
      type(network_type), intent(inout) :: net
      real(real32), intent(in) :: input_batch(:,:)
      real(real32), intent(in) :: reference(:,:)
      character(*), intent(in) :: label
      type(network_type) :: text_net
      real(real32), allocatable :: output(:,:)
      character(256) :: file
      integer :: unit

      file = "test_"//trim(label)//"_text.txt"
      call net%print(trim(file))
      call text_net%read(trim(file))
      call compile_nop_network(text_net)
      output = text_net%predict(input_batch)
      call require_close(output, reference, &
           trim(label)//' text round-trip changed predictions')
      open(newunit=unit, file=trim(file))
      close(unit, status='delete')

    end subroutine check_text_roundtrip

    subroutine compile_nop_network(net)
      type(network_type), intent(inout) :: net

      call net%compile( &
           optimiser = base_optimiser_type(learning_rate=1.e-3_real32), &
           loss_method = 'mse', &
           batch_size = batch_size, &
           verbose = 0 &
      )
      call net%set_batch_size(batch_size)
      call net%set_inference_mode()
    end subroutine compile_nop_network

!-------------------------------------------------------------------------------
    subroutine require_close(actual, expected, message)
      real(real32), intent(in) :: actual(:,:), expected(:,:)
      character(*), intent(in) :: message

      call require( &
           all(shape(actual).eq.shape(expected)), &
           trim(message) // ' (shape mismatch)' &
      )
      if(all(shape(actual).eq.shape(expected)))then
         call require(maxval(abs(actual - expected)).lt.tol, message)
      end if
    end subroutine require_close

!-------------------------------------------------------------------------------
    subroutine require(condition, message)
      logical, intent(in) :: condition
      character(*), intent(in) :: message

      if(.not.condition)then
         success = .false.
         write(0,*) trim(message)
      end if
    end subroutine require

  end subroutine run_test_onnx_nop
end module test_onnx_nop_case
