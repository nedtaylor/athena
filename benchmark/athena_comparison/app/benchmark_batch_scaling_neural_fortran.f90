program benchmark_batch_scaling_neural_fortran
  !! Dense batch-size sweep using neural-fortran's batched train call.
  !!
  !! Identical architectures and data to benchmark_batch_scaling_athena:
  !! input 784 -> depth hidden dense(width, relu) layers -> dense(10, softmax),
  !! MSE, SGD without momentum, batch sizes 1, 2, 4, 8, 16 and 32.
  !! Four full passes over 2,048 samples keep the sample presentation count
  !! constant at 8,192; the optimiser step count is 8,192 / batch_size.
  use iso_fortran_env, only: real64
  use nf, only: network, input, dense, relu, softmax, sgd, mse, layer
  use bench_scaling, only: scaling_config_type, batch_configs, &
       num_batch_configs, batch_sizes, num_batch_sizes, input_size, &
       output_size, num_samples, batch_epochs, batch_samples, &
       num_batch_repeats, count_params, generate_scaling_data, median3
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv
  implicit none

  type(scaling_config_type) :: cfg
  real, allocatable :: x(:,:), y(:,:)
  real(real64) :: times(num_batch_repeats), train_s
  integer :: c, b, r, l, bs, steps, seed_size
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

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  do c = 1, num_batch_configs
     cfg = batch_configs(c)
     do b = 1, num_batch_sizes
        bs = batch_sizes(b)
        if(mod(batch_samples, bs) /= 0) &
             error stop "batch-size sweep: non-integral step count"
        steps = batch_samples / bs

        do r = 1, num_batch_repeats
           call random_seed(put=seed)
           block
             type(network) :: net
             type(layer), allocatable :: layers(:)
             type(sgd) :: optimizer
             real(real64) :: t0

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
                  error stop "batch scaling: unexpected neural-fortran parameter count"

             optimizer = sgd(learning_rate=0.001)

             ! Warm up optimizer allocation and layer linking before timing.
             ! Gradients are zero, so this update leaves the weights unchanged.
             call net%update(optimizer=optimizer, batch_size=bs)

             t0 = wall_time()
             call net%train(x, y, bs, batch_epochs, &
                  optimizer=optimizer, loss=mse())
             times(r) = wall_time() - t0
           end block
        end do

        train_s = median3(times(1), times(2), times(3))
        write(*,'("RESULT benchmark=batch_scaling library=neural-fortran depth=",I0, &
             & " width=",I0," params=",I0," batch=",I0," samples=",I0, &
             & " epochs=",I0," steps=",I0," repeats=",I0," train_s=",F12.6, &
             & " samples_per_s=",F14.1," steps_per_s=",F14.1)') &
        cfg%depth, cfg%width, count_params(cfg%depth, cfg%width), bs, &
        num_samples, batch_epochs, steps, num_batch_repeats, train_s, &
        real(batch_samples, real64) / train_s, &
        real(steps, real64) / train_s

        if(write_csv) then
           row%benchmark = 'batch_scaling'
           row%library = 'neural-fortran'
           row%device = 'cpu'
           row%depth = cfg%depth
           row%width = cfg%width
           row%params = count_params(cfg%depth, cfg%width)
           row%batch = bs
           row%samples = num_samples
           row%steps = steps
           row%repeats = num_batch_repeats
           row%train_s = train_s
           row%samples_per_s = real(batch_samples, real64) / train_s
           row%steps_per_s = real(steps, real64) / train_s
           call row%write(csv_unit)
        end if
     end do
  end do

  if(write_csv) close(csv_unit)
end program benchmark_batch_scaling_neural_fortran
