program benchmark_manual_scaling_neural_fortran
  !! Fully connected depth/width scaling benchmark with the batch-1 manual
  !! forward/backward/update protocol used by the simple and sine benchmarks.
  !!
  !! Identical protocol to benchmark_manual_scaling_athena: input 784 -> depth
  !! hidden dense(width, relu) layers -> dense(10, softmax), MSE, SGD without
  !! momentum, batch 1, manual_epochs full passes over the 2048 samples in
  !! fixed order (no shuffling). Only the manual step loop is timed.
  !! Neural-fortran's MSE is sum/n while athena's is mean/2, so the learning
  !! rate here is half of athena's.
  use iso_fortran_env, only: real64
  use nf, only: network, input, dense, relu, softmax, sgd, mse, layer
  use bench_scaling, only: scaling_config_type, manual_configs, &
       num_manual_configs, input_size, output_size, num_samples, &
       manual_epochs, manual_steps, num_manual_repeats, count_params, &
       generate_scaling_data, median3
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv
  implicit none

  type(scaling_config_type) :: cfg
  type(sgd) :: optimizer
  real, allocatable :: x(:,:), y(:,:)
  real(real64) :: times(num_manual_repeats), train_s
  integer :: c, r, l, seed_size
  integer, allocatable :: seed(:)
  character(len=1024) :: output_path
  integer :: csv_unit
  logical :: write_csv
  type(bench_csv_row) :: row

  allocate(x(input_size, num_samples), y(output_size, num_samples))
  call generate_scaling_data(x, y)

  call random_seed(size=seed_size)
  allocate(seed(seed_size))
  seed = 42

  optimizer = sgd(learning_rate=0.001)

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) write(*,'("Writing CSV output to ",A)') trim(output_path)
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  do c = 1, num_manual_configs
     cfg = manual_configs(c)
     do r = 1, num_manual_repeats
        call random_seed(put=seed)
        block
          type(network) :: net
          type(layer), allocatable :: layers(:)
          real :: x_step(input_size), y_step(output_size)
          real(real64) :: t0
          integer :: epoch, i

          allocate(layers(cfg%depth + 2))
          layers(1) = input(input_size)
          do l = 1, cfg%depth
             layers(1 + l) = dense(cfg%width, activation=relu())
          end do
          layers(cfg%depth + 2) = dense(output_size, activation=softmax())
          net = network(layers)
          deallocate(layers)
          net%loss = mse()

          if(net%get_num_params() /= count_params(cfg%depth, cfg%width)) &
               error stop "manual scaling: unexpected neural-fortran parameter count"

          ! Warm up optimizer allocation and layer linking before timing.
          ! Gradients are zero, so this update leaves the weights unchanged.
          call net%update(optimizer=optimizer)

          t0 = wall_time()
          do epoch = 1, manual_epochs
             do i = 1, num_samples
                x_step = x(:,i)
                y_step = y(:,i)

                call net%forward(x_step)
                call net%backward(y_step)
                call net%update(optimizer=optimizer)
             end do
          end do
          times(r) = wall_time() - t0
        end block
     end do

     train_s = median3(times(1), times(2), times(3))
     write(*,'("RESULT benchmark=manual_scaling library=neural-fortran depth=",I0, &
          & " width=",I0," params=",I0," samples=",I0," steps=",I0, &
          & " repeats=",I0," train_s=",F12.6," samples_per_s=",F12.1, &
          & " us_per_step=",F12.3)') &
     cfg%depth, cfg%width, count_params(cfg%depth, cfg%width), &
     num_samples, manual_steps, num_manual_repeats, train_s, &
     real(manual_steps, real64) / train_s, &
     1e6_real64 * train_s / real(manual_steps, real64)

     if(write_csv) then
        row%benchmark = 'manual_scaling'
        row%library = 'neural-fortran'
        row%device = 'cpu'
        row%depth = cfg%depth
        row%width = cfg%width
        row%params = count_params(cfg%depth, cfg%width)
        row%batch = 1
        row%samples = num_samples
        row%steps = manual_steps
        row%repeats = num_manual_repeats
        row%train_s = train_s
        row%samples_per_s = real(manual_steps, real64) / train_s
        row%us_per_step = 1e6_real64 * train_s / real(manual_steps, real64)
        call row%write(csv_unit)
     end if
  end do

  if(write_csv) close(csv_unit)
end program benchmark_manual_scaling_neural_fortran
