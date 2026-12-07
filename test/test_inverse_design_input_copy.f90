program test_inverse_design_input_copy
  !! Check that inverse design leaves the caller's input untouched.
  use coreutils, only: real32
  use athena, only: &
       network_type, &
       full_layer_type, &
       sgd_optimiser_type
  use diffstruc, only: array_type
  implicit none

  type(network_type), target :: network
  type(array_type) :: target(1,1), x_init(1,1), x_opt(1,1)
  real(real32) :: initial_value
  logical :: success = .true.


!-------------------------------------------------------------------------------
! Build a deterministic identity network
!-------------------------------------------------------------------------------
  call network%add(full_layer_type( &
       num_inputs=1, &
       num_outputs=1, &
       activation="linear", &
       kernel_initialiser="ones", &
       bias_initialiser="zeros" &
  ))
  call network%compile( &
       optimiser=sgd_optimiser_type(learning_rate=0.1_real32), &
       loss_method="mse", &
       metrics=["loss"], &
       batch_size=1, &
       verbose=0 &
  )


!-------------------------------------------------------------------------------
! Target 2.0 from an initial input of 0.5
!-------------------------------------------------------------------------------
  call target(1,1)%allocate(array_shape=[1,1])
  call x_init(1,1)%allocate(array_shape=[1,1])
  target(1,1)%val(1,1) = 2._real32
  x_init(1,1)%val(1,1) = 0.5_real32
  initial_value = x_init(1,1)%val(1,1)


!-------------------------------------------------------------------------------
! Run one optimisation step
!-------------------------------------------------------------------------------
  x_opt = network%inverse_design( &
       target=target, &
       x_init=x_init, &
       optimiser=sgd_optimiser_type(learning_rate=0.1_real32), &
       steps=1 &
  )


!-------------------------------------------------------------------------------
! The caller's input must not be modified
!-------------------------------------------------------------------------------
  if(abs(x_init(1,1)%val(1,1) - initial_value).gt.1.E-6_real32)then
     success = .false.
     write(0,*) 'inverse_design modified x_init'
  end if


!-------------------------------------------------------------------------------
! The optimiser must have changed the returned input
!-------------------------------------------------------------------------------
  if(abs(x_opt(1,1)%val(1,1) - initial_value).le.1.E-6_real32)then
     success = .false.
     write(0,*) 'inverse_design did not update x_opt'
  end if


!-------------------------------------------------------------------------------
! Mutating the result must not affect the caller's input
!-------------------------------------------------------------------------------
  x_opt(1,1)%val(1,1) = 123._real32
  if(abs(x_init(1,1)%val(1,1) - initial_value).gt.1.E-6_real32)then
     success = .false.
     write(0,*) 'x_opt and x_init share storage'
  end if


!-------------------------------------------------------------------------------
! Report
!-------------------------------------------------------------------------------
  write(*,*) "----------------------------------------"
  if(success)then
     write(*,*) 'test_inverse_design_input_copy passed all tests'
  else
     write(0,*) 'test_inverse_design_input_copy failed one or more tests'
     stop 1
  end if

end program test_inverse_design_input_copy
