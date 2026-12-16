module test_onnx_activation_attrs_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__optimiser, only: sgd_optimiser_type
  use athena__onnx, only: write_onnx, read_onnx
  use athena__actv_layer, only: actv_layer_type
  use athena__activation_leaky_relu, only: leaky_relu_actv_type
  use athena__activation_selu, only: selu_actv_type
  use athena__activation_softplus, only: softplus_actv_type
  implicit none
  private
  public :: run_test_onnx_activation_attrs
contains
  subroutine run_test_onnx_activation_attrs()
    !! Round-trip standard and Tier 3 activation attributes through the writer.

    type(network_type) :: net, imported
    type(leaky_relu_actv_type) :: leaky
    type(selu_actv_type) :: selu
    type(softplus_actv_type) :: softplus
    real(real32) :: x(2, 1)
    real(real32), allocatable :: y_ref(:,:), y_new(:,:)
    real(real32) :: leaky_scale, leaky_alpha
    real(real32) :: selu_scale, selu_alpha, selu_lambda
    real(real32) :: softplus_scale, softplus_beta, softplus_threshold
    logical :: found_leaky, found_selu, found_softplus, success
    integer :: i

    success = .true.
    found_leaky = .false.
    found_selu = .false.
    found_softplus = .false.

    leaky = leaky_relu_actv_type(scale = 1.3_real32, alpha = 0.2_real32)
    selu = selu_actv_type( &
         scale = 1.4_real32, alpha = 1.2_real32, lambda = 0.9_real32)
    softplus = softplus_actv_type( &
         scale = 1.5_real32, beta = 2.0_real32, threshold = 1.0_real32)

    call net%add(input_layer_type(input_shape=[2]))
    call net%add(full_layer_type( &
         num_outputs = 3, &
         activation = leaky, &
         kernel_initialiser = 'ones', &
         bias_initialiser = 'zeros' &
    ))
    call net%add(full_layer_type( &
         num_outputs = 2, &
         activation = selu, &
         kernel_initialiser = 'ones', &
         bias_initialiser = 'zeros' &
    ))
    call net%add(full_layer_type( &
         num_outputs = 2, &
         activation = softplus, &
         kernel_initialiser = 'ones', &
         bias_initialiser = 'zeros' &
    ))
    call net%compile( &
         optimiser = sgd_optimiser_type(learning_rate = 0.01_real32), &
         loss_method = 'mse', &
         batch_size = 1, &
         verbose = 0 &
    )

    x(:,1) = [-2.0_real32, 1.5_real32]
    y_ref = net%predict(x)

    call write_onnx('test_onnx_activation_attrs.json', net)
    imported = read_onnx('test_onnx_activation_attrs.json', verbose=0)
    call imported%compile( &
         optimiser = sgd_optimiser_type(learning_rate = 0.01_real32), &
         loss_method = 'mse', &
         batch_size = 1, &
         verbose = 0 &
    )
    y_new = imported%predict(x)

    if(any(shape(y_new) .ne. shape(y_ref)))then
       success = .false.
       write(0,*) 'ONNX activation round-trip changed the prediction shape'
    else if(maxval(abs(y_new - y_ref)) .gt. 1.e-5_real32)then
       success = .false.
       write(0,*) 'ONNX activation round-trip changed the predictions'
    end if

    do i = 1, size(imported%model)
       select type(layer => imported%model(i)%layer)
       type is(actv_layer_type)
          select type(actv => layer%activation)
          type is(leaky_relu_actv_type)
             found_leaky = .true.
             leaky_scale = actv%scale
             leaky_alpha = actv%alpha
          type is(selu_actv_type)
             found_selu = .true.
             selu_scale = actv%scale
             selu_alpha = actv%alpha
             selu_lambda = actv%lambda
          type is(softplus_actv_type)
             found_softplus = .true.
             softplus_scale = actv%scale
             softplus_beta = actv%beta
             softplus_threshold = actv%threshold
          end select
       end select
    end do

    if(.not.found_leaky)then
       success = .false.
       write(0,*) 'ONNX import did not produce a LeakyReLU activation layer'
    else if(abs(leaky_scale - 1.3_real32) .gt. 1.e-6_real32 .or. &
         abs(leaky_alpha - 0.2_real32) .gt. 1.e-6_real32)then
       success = .false.
       write(0,*) 'ONNX import did not preserve the LeakyReLU scale/alpha'
    end if
    if(.not.found_selu)then
       success = .false.
       write(0,*) 'ONNX import did not produce a SELU activation layer'
    else if(abs(selu_scale - 1.4_real32) .gt. 1.e-6_real32 .or. &
         abs(selu_alpha - 1.2_real32) .gt. 1.e-6_real32 .or. &
         abs(selu_lambda - 0.9_real32) .gt. 1.e-6_real32)then
       success = .false.
       write(0,*) 'ONNX import did not preserve the SELU scale/alpha/lambda'
    end if
    if(.not.found_softplus)then
       success = .false.
       write(0,*) 'ONNX import did not produce a Softplus activation layer'
    else if(abs(softplus_scale - 1.5_real32) .gt. 1.e-6_real32 .or. &
         abs(softplus_beta - 2.0_real32) .gt. 1.e-6_real32 .or. &
         abs(softplus_threshold - 1.0_real32) .gt. 1.e-6_real32)then
       success = .false.
       write(0,*) 'ONNX import did not preserve the Softplus scale/beta/threshold'
    end if

    write(*,*) "----------------------------------------"
    if(success)then
       write(*,*) 'test_onnx_activation_attrs passed all tests'
    else
       write(0,*) 'test_onnx_activation_attrs failed one or more tests'
       stop 1
    end if

  end subroutine run_test_onnx_activation_attrs
end module test_onnx_activation_attrs_case
