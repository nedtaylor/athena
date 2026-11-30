program benchmark_manual_scaling_neural_fortran
  !! Fully connected depth/width scaling benchmark with the batch-1 manual
  !! forward/backward/update protocol used by the simple and sine benchmarks.
  !!
  !! Identical protocol to benchmark_manual_scaling_athena: input 784 -> depth
  !! hidden dense(width, relu) layers -> dense(10, softmax), MSE, SGD without
  !! momentum, batch 1, manual_epochs full passes over the 2048 samples in
  !! fixed order (no shuffling). Only the manual step loop is timed.
  !! Neural-fortran's MSE is sum/n while Athena's is mean/2, so the learning
  !! rate here is half of Athena's.
  use iso_fortran_env, only: real64
  use nf, only: network, input, dense, relu, softmax, sgd, mse, layer
  use bench_scaling, only: scaling_config_type, manual_configs, &
       num_manual_configs, input_size, output_size, num_samples, &
       manual_epochs, manual_steps, num_manual_repeats, count_params, &
       generate_scaling_data, median3
  use bench_timer, only: wall_time
  implicit none

  type(scaling_config_type) :: cfg
  type(sgd) :: optimizer
  real, allocatable :: x(:,:), y(:,:)
  real(real64) :: times(num_manual_repeats), train_s
  integer :: c, r, l, seed_size
  integer, allocatable :: seed(:)

  allocate(x(input_size, num_samples), y(output_size, num_samples))
  call generate_scaling_data(x, y)

  call random_seed(size=seed_size)
  allocate(seed(seed_size))
  seed = 42

  optimizer = sgd(learning_rate=0.001)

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
  end do
end program benchmark_manual_scaling_neural_fortran
