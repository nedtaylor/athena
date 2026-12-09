program moe_router_example
  !! Train a small mixture-of-experts network with the router and combine layer
  use athena, only: &
       network_type, input_layer_type, router_layer_type, full_layer_type, &
       moe_combine_layer_type, adam_optimiser_type, random_setup
  use coreutils, only: real32
  use diffstruc, only: array_type
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none

  integer, parameter :: num_inputs = 4
  integer, parameter :: num_hidden = 10
  integer, parameter :: num_outputs = 2
  integer, parameter :: num_samples = 12
  integer, parameter :: num_experts = 3
  integer, parameter :: num_epochs = 250

  type(network_type) :: network
  type(array_type), pointer :: loss
  real(real32), dimension(num_inputs,num_samples) :: x
  real(real32), dimension(num_outputs,num_samples) :: y
  real(real32), allocatable, dimension(:,:) :: prediction
  real(real32) :: initial_mse, final_mse
  integer :: i, j, epoch

  call random_setup(20261209, restart=.true.)

!-------------------------------------------------------------------------------
! Deterministic synthetic regression data
!-------------------------------------------------------------------------------
  do j = 1, num_samples
     do i = 1, num_inputs
        x(i,j) = sin(0.7_real32*real(i*j,real32)) + &
             0.05_real32*real(i,real32)
     end do
     y(1,j) = tanh(1.2_real32*x(1,j) - 0.8_real32*x(2,j)) + &
          0.3_real32*x(3,j)
     y(2,j) = cos(1.1_real32*x(2,j)) + 0.4_real32*x(4,j) - &
          0.2_real32*x(1,j)
  end do

!-------------------------------------------------------------------------------
! Build the network. The combine layer input list follows
! [router_gates, expert_1, expert_2, expert_3].
!-------------------------------------------------------------------------------
  call network%add(input_layer_type(input_shape=[num_inputs]))

  ! Dense softmax routing. Set top_k > 0 on the router for sparse routing.
  call network%add(router_layer_type( &
       num_experts=num_experts, num_inputs=num_inputs, top_k=0), &
       input_list=[1] &
  )
  call network%add(full_layer_type( &
       num_inputs=num_inputs, num_outputs=num_hidden, &
       activation='tanh'), input_list=[1] &
  )
  call network%add(full_layer_type( &
       num_inputs=num_inputs, num_outputs=num_hidden, &
       activation='tanh'), input_list=[1] &
  )
  call network%add(full_layer_type( &
       num_inputs=num_inputs, num_outputs=num_hidden, &
       activation='tanh'), input_list=[1] &
  )
  call network%add(moe_combine_layer_type( &
       input_layer_ids=[2,3,4,5], input_rank=1), &
       input_list=[2,3,4,5] &
  )
  call network%add(full_layer_type( &
       num_inputs=num_hidden, num_outputs=num_outputs, &
       activation='none'), input_list=[6] &
  )

  call network%compile( &
       optimiser=adam_optimiser_type(learning_rate=0.01_real32), &
       loss_method='mse', &
       metrics=['loss'], &
       batch_size=1, &
       verbose=0 &
  )

!-------------------------------------------------------------------------------
! Train and report
!-------------------------------------------------------------------------------
  initial_mse = dataset_mse(network, x, y)

  allocate(network%expected_array(1,1))
  call network%expected_array(1,1)%allocate( &
       source=reshape(y(:,1), [num_outputs,1]) &
  )

  do epoch = 1, num_epochs
     do j = 1, num_samples
        call network%expected_array(1,1)%set(y(:,j))
        call network%forward(x(:,j:j))
        loss => network%loss_eval(1,1)
        call loss%grad_reverse()
        call network%update()
        call loss%nullify_graph()
        loss => null()
     end do
  end do

  final_mse = dataset_mse(network, x, y)
  prediction = network%predict(x(:,1:1))

  write(*,'("MoE router example")')
  write(*,'("  initial MSE: ",ES12.5)') initial_mse
  write(*,'("  final MSE:   ",ES12.5)') final_mse
  write(*,'("  output shape:",2(1X,I0))') shape(prediction)
  write(*,'("  sample prediction: ",*(1X,F8.4))') prediction(:,1)
  write(*,'("  sample target:     ",*(1X,F8.4))') y(:,1)

  if(.not.ieee_is_finite(initial_mse) .or. &
       .not.ieee_is_finite(final_mse) .or. &
       .not.all(ieee_is_finite(prediction)))then
     write(0,*) "moe_router: non-finite loss or prediction"
     stop 1
  end if
  if(final_mse .ge. initial_mse)then
     write(0,*) "moe_router: loss did not improve"
     stop 1
  end if

contains

!-------------------------------------------------------------------------------
  real(real32) function dataset_mse(net, inputs, targets) result(mse)
    !! Compute MSE over the full deterministic dataset
    implicit none

    type(network_type), intent(inout) :: net
    real(real32), dimension(:,:), intent(in) :: inputs, targets
    real(real32), allocatable, dimension(:,:) :: output
    integer :: sample

    mse = 0.0_real32
    do sample = 1, size(inputs, 2)
       output = net%predict(inputs(:,sample:sample))
       mse = mse + sum((output(:,1) - targets(:,sample))**2)
    end do
    mse = mse / real(size(inputs,2), real32)

  end function dataset_mse

end program moe_router_example
