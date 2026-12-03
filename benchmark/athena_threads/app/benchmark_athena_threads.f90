program benchmark_athena_threads
  !! Thread-scaling benchmark for athena/diffstruc.
  !!
  !! Three workloads share one explicit diffstruc context installed by
  !! `configure_threads`:
  !!
  !!   kernels - large diffstruc graph: loss = sum(squared(x*y + x))
  !!   mnist   - synthetic convolutional MNIST-shaped training epoch
  !!   pinn    - Burgers PINN, forward-over-reverse loss as in the example
  !!
  !! The kernel workload isolates the diffstruc kernels (where `team_size`
  !! parallelises large elementwise/reduction work).  The application
  !! workloads are expected to be much flatter because athena's reverse-mode
  !! traversal, conv/pool/relu partials and `network%update` are serial.
  use iso_fortran_env, only: real32, real64, int64, error_unit
  use athena, only: configure_threads, array_context_type, array_type, &
       network_type, conv2d_layer_type, maxpool2d_layer_type, full_layer_type, &
       sgd_optimiser_type, adam_optimiser_type, he_uniform_init_type, &
       random_setup, squared, sum, mean, &
       operator(+), operator(-), operator(*)
  implicit none

  type(array_context_type) :: ctx
  integer :: nthreads
  character(len=32) :: workload = "kernels"
  integer :: n = 4096
  integer :: kernel_samples = 1024
  integer :: mnist_samples = 4096
  integer :: samples_arg
  integer :: reps = 5
  integer :: n_f = 8192
  integer :: epochs = 10
  character(len=1024) :: output_path = ""

  ! PINN data shared with the program-level loss_func.
  real(real32), allocatable :: X_f(:,:), X_0(:,:), u0(:,:)
  real(real32), allocatable :: X_b_left(:,:), X_b_right(:,:)
  real(real32) :: nu
  real(real32), parameter :: pinn_pi = 3.14159265358979323846_real32

  integer :: i
  character(len=256) :: arg

#ifndef _OPENMP
  write(error_unit, '(A)') &
       "benchmark_athena_threads requires an OpenMP build (-fopenmp)"
  error stop 1
#endif

  do i = 1, command_argument_count()
     call get_command_argument(i, arg)
     if(index(trim(arg), '--workload=') == 1) then
        workload = adjustl(trim(arg(12:)))
     else if(index(trim(arg), '--n=') == 1) then
        read(arg(5:), *) n
     else if(index(trim(arg), '--samples=') == 1) then
        read(arg(11:), *) samples_arg
        kernel_samples = samples_arg
        mnist_samples = samples_arg
     else if(index(trim(arg), '--reps=') == 1) then
        read(arg(8:), *) reps
     else if(index(trim(arg), '--n-f=') == 1) then
        read(arg(7:), *) n_f
     else if(index(trim(arg), '--epochs=') == 1) then
        read(arg(10:), *) epochs
     else if(index(trim(arg), '--output=') == 1) then
        output_path = adjustl(trim(arg(10:)))
     else
        write(error_unit, '(A)') "unknown argument: " // trim(arg)
        error stop 1
     end if
  end do

  if(n < 1 .or. kernel_samples < 1 .or. mnist_samples < 1 .or. reps < 1) then
     write(error_unit, '(A)') "--n, --samples and --reps must be positive"
     error stop 1
  end if
  if(n_f < 1 .or. epochs < 1) then
     write(error_unit, '(A)') "--n-f and --epochs must be positive"
     error stop 1
  end if

  call configure_threads(0, ctx, nthreads)

  select case(trim(workload))
  case("kernels")
     call run_kernels(n, kernel_samples, reps)
  case("mnist")
     call run_mnist(mnist_samples)
  case("pinn")
     call run_pinn(n_f, epochs)
  case("all")
     call run_kernels(n, kernel_samples, reps)
     call run_mnist(mnist_samples)
     call run_pinn(n_f, epochs)
  case default
     write(error_unit, '(A)') "unknown workload: " // trim(workload)
     error stop 1
  end select

contains

!###############################################################################
  subroutine run_kernels(n, samples, reps)
    !! diffstruc-only graph; this is the workload expected to scale.
    integer, intent(in) :: n, samples, reps

    type(array_type) :: x, y
    type(array_type), pointer :: graph, loss
    real(real64), allocatable :: times(:), fwd_times(:), sum_times(:)
    real(real64), allocatable :: rev_times(:), tear_times(:)
    real(real64) :: t0, t1, t2, t3, t4, best, med
    real(real32) :: chk
    integer :: i, s, r, elements

    elements = n * samples
    call x%allocate(array_shape=[n, samples], sample_dependent=.true., &
         temporary=.false.)
    call y%allocate(array_shape=[n, samples], sample_dependent=.true., &
         temporary=.false.)
    call x%set_requires_grad(.true.)
    call y%set_requires_grad(.true.)
    do s = 1, samples
       do i = 1, n
          x%val(i,s) = real(mod(i + 3*s, 17), real32) / 17.0_real32
          y%val(i,s) = real(mod(2*i + s, 13), real32) / 13.0_real32
       end do
    end do

    allocate(times(reps), fwd_times(reps), sum_times(reps))
    allocate(rev_times(reps), tear_times(reps))
    chk = 0._real32

    ! Iteration 0 is the warm-up and is not timed.
    do r = 0, reps
       t0 = wall_clock()
       graph => squared(x*y + x)
       t1 = wall_clock()
       loss => sum(graph)
       t2 = wall_clock()
       loss%is_temporary = .false.
       call loss%grad_reverse(reset_graph=.true.)
       t3 = wall_clock()
       chk = x%grad%val(1,1) + x%grad%val(n,samples)
       call loss%nullify_graph()
       t4 = wall_clock()
       if(r > 0) then
          times(r) = t4 - t0
          fwd_times(r) = t1 - t0
          sum_times(r) = t2 - t1
          rev_times(r) = t3 - t2
          tear_times(r) = t4 - t3
       end if
    end do

    best = minval(times)
    med = median(times)
    write(*, '(A,I0,A,F0.3,A,F0.3,A,ES0.6E3)') &
         "kernels: elements=", elements, &
         " best_ms=", best*1000.0_real64, &
         " median_ms=", med*1000.0_real64, &
         " checksum=", chk
    write(*, '(A,F0.3,A,F0.3,A,F0.3,A,F0.3)') &
         "kernels phases (median ms): fwd=", median(fwd_times)*1000.0_real64, &
         " sum=", median(sum_times)*1000.0_real64, &
         " reverse=", median(rev_times)*1000.0_real64, &
         " teardown=", median(tear_times)*1000.0_real64
    call write_result("kernels", med, real(chk, real64), 0, elements, 1, reps)

    call x%deallocate(recycle=.true.)
    call y%deallocate(recycle=.true.)
  end subroutine run_kernels
!###############################################################################


!###############################################################################
  subroutine run_mnist(n_samples)
    !! Synthetic convolutional MNIST-shaped training epoch.
    integer, intent(in) :: n_samples

    type(network_type) :: net
    type(sgd_optimiser_type) :: optimiser
    real(real32), allocatable :: x4(:,:,:,:), y(:,:)
    real(real32) :: loss
    real(real64) :: seconds
    integer :: c0, c1
    integer :: rate, i, steps

    call random_setup(42, restart=.false.)
    allocate(x4(28,28,1,n_samples), y(10,n_samples))
    call random_number(x4)
    y = 0._real32
    do i = 1, n_samples
       y(mod(i-1,10)+1, i) = 1._real32
    end do

    call net%add(conv2d_layer_type( &
         input_shape = [28,28,1], num_filters = 32, kernel_size = 3, &
         padding = "same", activation = "relu" ))
    call net%add(maxpool2d_layer_type(pool_size = 2, stride = 2))
    call net%add(full_layer_type(num_outputs = 100, activation = "relu"))
    call net%add(full_layer_type(num_outputs = 10, activation = "softmax"))

    optimiser = sgd_optimiser_type( &
         learning_rate = 0.01_real32, momentum = 0.0_real32)
    call net%compile(optimiser = optimiser, loss_method = "cce", &
         batch_size = 32, verbose = -1)

    call system_clock(c0, rate)
    call net%train(x4, y, 1, 32, shuffle_batches = .false., verbose = -1)
    call system_clock(c1)
    seconds = real(c1 - c0, real64) / real(rate, real64)
    loss = net%loss_val
    steps = (n_samples + 31) / 32

    write(*, '(A,I0,A,I0,A,F0.4,A,ES0.6E3)') &
         "mnist: application-level (reverse traversal + update bound), samples=", &
         n_samples, " params=", net%get_num_params(), &
         " seconds=", seconds, " loss=", loss
    call write_result("mnist", seconds, real(loss, real64), &
         net%get_num_params(), n_samples, 32, steps)

    deallocate(x4, y)
  end subroutine run_mnist
!###############################################################################


!###############################################################################
  subroutine run_pinn(n_f, epochs)
    !! Burgers PINN with the same forward-over-reverse loss as the example.
    integer, intent(in) :: n_f, epochs

    type(network_type), target :: net
    class(*), allocatable :: kernel_initialiser, bias_initialiser
    type(array_type), pointer :: loss
    real(real32) :: last_loss
    real(real64) :: seconds
    integer :: c0, c1
    integer :: rate, i, epoch

    nu = 0.01_real32 / pinn_pi
    call random_setup(42, restart=.false.)

    allocate(X_f(2,n_f))
    call random_number(X_f)
    X_f(1,:) = -1._real32 + 2._real32 * X_f(1,:)

    allocate(u0(1,200), X_0(2,200))
    do i = 1, 200
       X_0(1,i) = real(i-1, real32) * 2._real32 / 199._real32 - 1._real32
       X_0(2,i) = 0._real32
       u0(1,i) = -sin(pinn_pi * X_0(1,i))
    end do

    allocate(X_b_left(2,200), X_b_right(2,200))
    do i = 1, 200
       X_b_left(1,i) = -1._real32
       X_b_right(1,i) = 1._real32
       X_b_left(2,i) = real(i-1, real32) / 199._real32
       X_b_right(2,i) = real(i-1, real32) / 199._real32
    end do

    kernel_initialiser = he_uniform_init_type( &
         scale = 1._real32 / sqrt(6._real32))
    bias_initialiser = he_uniform_init_type( &
         scale = 1._real32 / sqrt(6._real32))

    call net%add(full_layer_type( &
         num_inputs = 2, num_outputs = 50, activation = "tanh", &
         kernel_initialiser = kernel_initialiser, &
         bias_initialiser = bias_initialiser ))
    do i = 1, 3
       call net%add(full_layer_type( &
            num_outputs = 50, activation = "tanh", &
            kernel_initialiser = kernel_initialiser, &
            bias_initialiser = bias_initialiser ))
    end do
    call net%add(full_layer_type( &
         num_outputs = 1, activation = "none", &
         kernel_initialiser = kernel_initialiser, &
         bias_initialiser = bias_initialiser ))

    call net%compile( &
         optimiser = adam_optimiser_type( &
              beta1 = 0.9_real32, beta2 = 0.999_real32, &
              epsilon = 1.E-8_real32, learning_rate = 1.E-3_real32 ), &
         accuracy_method = "mse", verbose = 0 )

    last_loss = 0._real32
    call system_clock(c0, rate)
    do epoch = 1, epochs
       loss => loss_func(net)
       call loss%grad_reverse(reset_graph = .false.)
       call net%update()
       last_loss = loss%val(1,1)
       call loss%release_expression()
       nullify(loss)
    end do
    call system_clock(c1)
    seconds = real(c1 - c0, real64) / real(rate, real64)

    write(*, '(A,I0,A,I0,A,F0.4,A,ES0.6E3)') &
         "pinn: application-level (reverse traversal bound), N_f=", n_f, &
         " epochs=", epochs, " seconds=", seconds, " loss=", last_loss
    call write_result("pinn", seconds, real(last_loss, real64), &
         net%get_num_params(), n_f, 1, epochs)

    if(allocated(X_f)) deallocate(X_f)
    if(allocated(X_0)) deallocate(X_0)
    if(allocated(u0)) deallocate(u0)
    if(allocated(X_b_left)) deallocate(X_b_left)
    if(allocated(X_b_right)) deallocate(X_b_right)

  end subroutine run_pinn
!###############################################################################


!###############################################################################
  function loss_func(this) result(loss)
    !! PINN loss, identical in structure to example/pinn_burgers.
    class(network_type), intent(inout), target :: this
    type(array_type), pointer :: loss
    type(array_type), pointer :: u_xx, u_t, u_x, u_tmp(:,:)
    type(array_type), pointer :: input, u0_pred, f_pred
    type(array_type), pointer :: u_left_pred, u_right_pred, u
    type(array_type), pointer :: loss_f, loss_0, loss_b
    type(array_type), dimension(:), allocatable, target :: derivs

    u_tmp => this%forward_eval(X_f)
    input => this%model(this%root_vertices(1))%layer%output(1,1)
    call input%set_requires_grad(.true.)
    u => u_tmp(1,1)%duplicate_graph()

    call input%set_directions(reshape([0._real32, 1._real32, &
         1._real32, 0._real32], [2, 2]))
    derivs = u%grad_forward_multi(input)
    u_t => derivs(1)
    u_x => derivs(2)
    call input%set_direction([1._real32, 0._real32])
    u_xx => u_x%grad_forward(input)

    f_pred => u_t + u * u_x - nu * u_xx
    loss_f => mean(squared(f_pred), 2)

    u_tmp => this%forward_eval(X_b_left)
    u_left_pred => u_tmp(1,1)%duplicate_graph()
    u_tmp => this%forward_eval(X_b_right)
    u_right_pred => u_tmp(1,1)%duplicate_graph()
    loss_b => mean(squared(u_left_pred), 2) + &
         mean(squared(u_right_pred), 2)

    u_tmp => this%forward_eval(X_0)
    u0_pred => u_tmp(1,1)
    loss_0 => mean(squared(u0_pred - u0), 2)

    loss => loss_f + loss_0 + loss_b
    loss%is_temporary = .false.
  end function loss_func
!###############################################################################


!###############################################################################
  subroutine write_result(benchmark, seconds, checksum, params, samples, batch, steps)
    character(*), intent(in) :: benchmark
    real(real64), intent(in) :: seconds, checksum
    integer, intent(in) :: params, samples, batch, steps

    write(*, '(A,A,A,I0,A,F0.6,A,ES0.6E3)') &
         "RESULT benchmark=", trim(benchmark), &
         " threads=", nthreads, &
         " seconds=", seconds, &
         " checksum=", checksum
    if(len_trim(output_path) > 0) then
       call append_csv(trim(benchmark), seconds, checksum, &
            params, samples, batch, steps)
    end if
  end subroutine write_result
!###############################################################################


!###############################################################################
  subroutine append_csv(benchmark, seconds, checksum, params, samples, batch, steps)
    character(*), intent(in) :: benchmark
    real(real64), intent(in) :: seconds, checksum
    integer, intent(in) :: params, samples, batch, steps

    integer :: unit, ios
    logical :: exists
    integer(int64) :: fsize

    exists = .false.
    fsize = 0_int64
    inquire(file=trim(output_path), exist=exists, size=fsize)
    open(newunit=unit, file=trim(output_path), status='unknown', &
         position='append', action='write', iostat=ios)
    if(ios /= 0) then
       write(error_unit, '(A)') "could not open output file: " // trim(output_path)
       error stop 1
    end if
    if(.not. exists .or. fsize == 0_int64) then
       write(unit, '(A)') &
            "benchmark,threads,seconds,checksum,params,samples,batch,steps"
    end if
    write(unit, '(A,",",I0,",",F0.9,",",ES0.9E3,",",I0,",",I0,",",I0,",",I0)') &
         trim(benchmark), nthreads, seconds, checksum, &
         params, samples, batch, steps
    close(unit)
  end subroutine append_csv
!###############################################################################


!###############################################################################
  real(real64) function wall_clock() result(t)
    integer :: count, rate
    call system_clock(count, rate)
    t = real(count, real64) / real(rate, real64)
  end function wall_clock
!###############################################################################


!###############################################################################
  real(real64) function median(values) result(m)
    real(real64), dimension(:), intent(in) :: values
    real(real64), allocatable :: tmp(:)
    real(real64) :: key
    integer :: i, j

    tmp = values
    do i = 2, size(tmp)
       key = tmp(i)
       j = i - 1
       do while(j >= 1 .and. tmp(j) > key)
          tmp(j+1) = tmp(j)
          j = j - 1
       end do
       tmp(j+1) = key
    end do
    m = tmp((size(tmp)+1)/2)
  end function median
!###############################################################################

end program benchmark_athena_threads
