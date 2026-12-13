program pinn_burgers_example
  !! Physics-Informed Neural Network (PINN) for solving the 1D Burgers' equation
  !!
  !! This example demonstrates solving a partial differential equation using a PINN,
  !! which embeds the physics of the problem directly into the loss function.
  !!
  !! ## Problem Description
  !!
  !! The 1D Burgers' equation is a fundamental PDE in fluid mechanics:
  !!
  !! $$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}$$
  !!
  !! where:
  !! - \( u(x,t) \) is the velocity field
  !! - \( \nu \) is the kinematic viscosity coefficient
  !! - \( x \in [-1, 1] \) is the spatial coordinate
  !! - \( t \in [0, 1] \) is time
  !!
  !! ## Boundary and Initial Conditions
  !!
  !! - Initial condition: \( u(x, 0) = -\sin(\pi x) \)
  !! - Boundary conditions: Periodic at \( x = -1 \) and \( x = 1 \)
  !!
  !! ## PINN Architecture
  !!
  !! The neural network \( u_{\theta}(x,t) \) approximates the solution with:
  !! - Input: \( (x, t) \)
  !! - Hidden layers: 4 layers with 50 neurons each, tanh activation
  !! - Output: \( u(x,t) \)
  !!
  !! The loss function combines:
  !! 1. PDE residual at collocation points \( (x_f, t_f) \)
  !! 2. Initial condition at \( t = 0 \)
  !! 3. Boundary conditions at \( x = \pm 1 \)
  !!
  !! ## Reference
  !!
  !! Port of the Python example from:
  !! https://www.marktechpost.com/2025/03/28/a-step-by-step-guide-to-solve-1d-burgers-equation-with-physics-informed-neural-networks-pinns-a-pytorch-approach-using-automatic-differentiation-and-collocation-methods/
  use athena
  use coreutils, only: real32
  use constants_mnist, only: pi

  implicit none

  integer :: seed = 42
  type(network_type), target :: network
  class(base_layer_type), allocatable :: layer
  type(metric_dict_type), dimension(2) :: metric_dict
  class(clip_type), allocatable :: clip

  logical :: restart = .false.

  ! data loading and preprocessing
  character(1024) :: file, train_file

  ! training loop variables
  integer :: num_tests = 10, num_epochs = 100, batch_size = 1
  character(32) :: activation_name
  class(*), allocatable :: kernel_initialiser, bias_initialiser
  integer :: start_time, end_time, rate
  integer :: nthreads
  type(array_context_type) :: ctx

  integer :: i, j, itmp1, num_params
  real(real32), dimension(:), allocatable :: params

  integer :: x_min, x_max, t_min, t_max
  integer :: N_f, N_0, N_b, N_x, N_t
  real(real32) :: nu
  real(real32), dimension(:,:), allocatable :: u0
  real(real32), dimension(:,:), allocatable :: X_f, X_0, X_b_left, X_b_right, XT
  type(array_type), pointer :: loss
  real(real32), dimension(:,:), allocatable ::  u_pred


  !-----------------------------------------------------------------------------
  ! configure threads before any diffstruc arrays are allocated
  !-----------------------------------------------------------------------------
  call configure_threads(0, ctx, nthreads)

  !-----------------------------------------------------------------------------
  ! initialise random seed
  !-----------------------------------------------------------------------------
  call random_setup(seed, restart=.false.)


  !-----------------------------------------------------------------------------
  ! read training dataset
  !-----------------------------------------------------------------------------
  x_min = -1._real32
  x_max = 1._real32
  t_min = 0._real32
  t_max = 1._real32

  N_f = max(1, get_env_int('PINN_N_F', 1000))
  N_0 = max(2, get_env_int('PINN_N_0', 200))
  N_b = max(2, get_env_int('PINN_N_B', 200))
  num_epochs = max(1, get_env_int('PINN_EPOCHS', 100))
  write(*,'("N_f = ",I0)') N_f

  nu = 0.01_real32 / pi
  allocate(X_f(2,N_f))
  ! assign random
  call random_number(X_f)
  X_f(1,:) = x_min + (x_max - x_min) * X_f(1,:)
  X_f(2,:) = t_min + (t_max - t_min) * X_f(2,:)
  open(unit=10, file="X_f.txt", status="replace")
  do i = 1, N_f
     write(10,*) X_f(1,i), X_f(2,i)
  end do
  close(10)


  allocate(u0(1,N_0))
  allocate(X_0(2,N_0))
  ! assign random
  ! fortran version of linspace from x_min to x_max with N_0 steps
  do i = 1, N_0
     X_0(1,i) = real(i-1) * (x_max - x_min) / real(N_0 - 1) + x_min
     X_0(2,i) = 0._real32
     u0(1,i) = -sin(pi * X_0(1,i))
  end do

  allocate(X_b_left(2,N_b))
  allocate(X_b_right(2,N_b))
  ! assign random
  do i = 1, N_b
     X_b_left(1,i) = x_min
     X_b_right(1,i) = x_max
     X_b_left(2,i) = real(i-1) * (t_max - t_min) / real(N_b - 1) + t_min
     X_b_right(2,i) = real(i-1) * (t_max - t_min) / real(N_b - 1) + t_min
  end do

  !-----------------------------------------------------------------------------
  ! initialise convolutional and pooling layers
  !-----------------------------------------------------------------------------
  if(restart)then
     write(*,*) "Reading network from file..."
     call network%read(file="network.txt")
     write(*,*) "Reading finished"
  else
     write(6,*) "Initialising PINN..."
     activation_name = "tanh"
     kernel_initialiser = he_uniform_init_type(scale = 1._real32/sqrt(6._real32))
     bias_initialiser = he_uniform_init_type(scale = 1._real32/sqrt(6._real32))

     call network%add(full_layer_type( &
          num_inputs  = 2, &
          num_outputs = 50, &
          activation = activation_name, &
          kernel_initialiser = kernel_initialiser, &
          bias_initialiser = bias_initialiser &
     ))
     call network%add(full_layer_type( &
          num_outputs = 50, &
          activation = activation_name, &
          kernel_initialiser = kernel_initialiser, &
          bias_initialiser = bias_initialiser &
     ))
     call network%add(full_layer_type( &
          num_outputs = 50, &
          activation = activation_name, &
          kernel_initialiser = kernel_initialiser, &
          bias_initialiser = bias_initialiser &
     ))
     call network%add(full_layer_type( &
          num_outputs = 50, &
          activation = activation_name, &
          kernel_initialiser = kernel_initialiser, &
          bias_initialiser = bias_initialiser &
     ))
     call network%add(full_layer_type( &
          num_outputs = 1, &
          activation = "none", &
          kernel_initialiser = kernel_initialiser, &
          bias_initialiser = bias_initialiser &
     ))
  end if


  !-----------------------------------------------------------------------------
  ! compile network
  !-----------------------------------------------------------------------------
  ! allocate(clip, source=clip_type(-1.E-3_real32, 1.E-3_real32))
  ! allocate(clip, source=clip_type(clip_norm = 1.E-1_real32))
  metric_dict%active = .false.
  metric_dict(1)%key = "loss"
  metric_dict(2)%key = "accuracy"
  metric_dict%threshold = 1.E-1_real32
  call network%compile( &
       optimiser = adam_optimiser_type( &
            ! clip_dict = clip, &
            beta1 = 0.9_real32, &
            beta2 = 0.999_real32, &
            epsilon = 1.E-8_real32, &
            learning_rate = 1.E-3_real32 &
            ! lr_decay = exp_lr_decay_type(1.E-2_real32) &
            ! lr_decay = step_lr_decay_type(0.5_real32, 5) &
       ), &
       ! loss_method = burgers_loss_type(), &
       metrics = metric_dict, &
       ! batch_size = batch_size, &
       verbose = 1, &
       accuracy_method = "mse" &
  )
  params = network%get_params()
  open(unit=10, file="params.txt", status='replace')
  do i = 1, network%num_layers
     select type(layer => network%model(i)%layer)
     class is (learnable_layer_type)
        write(10,*) layer%params(1)%val(:,1)
        write(10,*) layer%params(2)%val(:,1)
     end select
  end do


  !-----------------------------------------------------------------------------
  ! print network and dataset summary
  !-----------------------------------------------------------------------------
  num_params = network%get_num_params()
  write(*,*) "NUMBER OF LAYERS",network%num_layers
  write(*,*) "Number of parameters", num_params


  !-----------------------------------------------------------------------------
  ! training loop
  !-----------------------------------------------------------------------------
  ! get time start for calculating training time
  call system_clock(start_time, rate)
  write(6,*) "Starting training..."
  ! call network%set_batch_size(batch_size)
  do i = 1, num_epochs
     ! forward pass
     loss => loss_func(network)

     ! backward pass
     call loss%grad_reverse()

     ! update learnable parameters
     call network%update()

     write(*,'("epoch: ",I0,"/",I0," loss: ",F0.5)') i, num_epochs, loss%val(1,1)

     ! clean memory
     call loss%release_expression()
     nullify(loss)
  end do
  call system_clock(end_time)
  write(6,*) "Training finished"
  write(6,'("Training time=",F0.5)') real( end_time - start_time ) / real( rate )


  !-----------------------------------------------------------------------------
  ! testing loop
  !-----------------------------------------------------------------------------
  N_x = 256
  N_t = 100
  itmp1 = 0
  allocate(XT(2, N_x * N_t))
  do i = 1, N_t
     do j = 1, N_x
        itmp1 = itmp1 + 1
        XT(1,itmp1) = (real(j-1) * (x_max - x_min) / real(N_x - 1) + x_min)
        XT(2,itmp1) = (real(i-1) * (t_max - t_min) / real(N_t - 1) + t_min)
     end do
  end do
  write(*,*) "Starting testing..."

  u_pred = network%predict(XT)
  write(*,*) "Testing finished"
  open(unit=20, file="u_pred.txt", status='replace')
  itmp1 = 0
  do i = 1, N_t
     do j = 1, N_x
        itmp1 = itmp1 + 1
        write(20,'(3F12.5)') XT(1,itmp1), XT(2,itmp1), u_pred(1,itmp1)
     end do
  end do
  close(20)

  if(.not.restart)then
     call network%print(file="network.txt")
  else
     call network%print(file="tmp.txt")
  end if

contains

  function loss_func(this) result(loss)
    class(network_type), intent(inout), target :: this
    !! Instance of the burgers network type

    type(array_type), pointer :: loss

    type(array_type), pointer :: u_i, u_xx, u_t, u_x, u_tmp(:,:)

    type(array_type), pointer :: input, u0_pred, f_pred, u_left_pred, u_right_pred, u
    type(array_type), pointer :: loss_f, loss_0, loss_b
#ifndef __INTEL_LLVM_COMPILER
    type(array_type), dimension(:), allocatable, target :: derivs
#endif

    ! Find the input layer output; it is the variable the PINN differentiates
    ! with respect to. Mark it as a variable before copying the graph so that
    ! duplicate_graph shares it instead of copying it.
    u_tmp => this%forward_eval(X_f)
    input => this%model(this%root_vertices(1))%layer%output(1,1)
    call input%set_requires_grad(.true.)
    u => u_tmp(1,1)%duplicate_graph()

    ! Compute u_t and u_x in one multi-direction forward pass (columns t, x),
    ! then differentiate u_x once more for u_xx.
#ifdef __INTEL_LLVM_COMPILER
    call input%set_direction([0._real32, 1._real32])
    call input%set_requires_grad(.true.)
    u_t => u%grad_forward(input)
    call input%set_direction([1._real32, 0._real32])
    u_x => u%grad_forward(input)
#else
    call input%set_directions(reshape([0._real32, 1._real32, &
         1._real32, 0._real32], [2, 2]))
    derivs = u%grad_forward_multi(input)
    u_t => derivs(1)
    u_x => derivs(2)
#endif
    call input%set_direction([1._real32, 0._real32])
    u_xx => u_x%grad_forward(input)

    f_pred => u_t + u * u_x - nu * u_xx
    loss_f => mean( squared(f_pred), 2 )

    ! boundary conditions
    u_tmp => this%forward_eval(X_b_left)
    u_left_pred => u_tmp(1,1)%duplicate_graph()

    u_tmp => this%forward_eval(X_b_right)
    u_right_pred => u_tmp(1,1)%duplicate_graph()
    loss_b => &
         mean( squared(u_left_pred), 2 ) + &
         mean( squared(u_right_pred), 2 )

    ! zero time condition
    u_tmp => this%forward_eval(X_0)
    u0_pred => u_tmp(1,1)
    loss_0 => mean( squared(u0_pred - u0), 2)

    loss => loss_f + loss_0 + loss_b
    loss%is_temporary = .false.

  end function loss_func

end program pinn_burgers_example
