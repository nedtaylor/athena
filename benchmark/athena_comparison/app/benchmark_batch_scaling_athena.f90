program benchmark_batch_scaling_athena
  !! Dense batch-size sweep using Athena's batched train call.
  !!
  !! For each representative architecture: input 784 -> depth hidden
  !! dense(width, relu) layers -> dense(10, softmax), trained with MSE,
  !! SGD without momentum and batch sizes 1, 2, 4, 8, 16 and 32.
  !! Each configuration is run with four full passes over the 2,048 samples,
  !! so the number of sample presentations is constant (8,192) and the number
  !! of optimiser steps is 8,192 / batch_size. Only the train call is timed.
  use iso_fortran_env, only: real32, real64
  use athena, only: network_type, full_layer_type, sgd_optimiser_type
  use bench_scaling, only: scaling_config_type, batch_configs, &
       num_batch_configs, batch_sizes, num_batch_sizes, input_size, &
       output_size, num_samples, batch_epochs, batch_samples, &
       num_batch_repeats, count_params, generate_scaling_data, median3
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv
  implicit none

  type(scaling_config_type) :: cfg
  real(real32), allocatable :: x(:,:), y(:,:)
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
             type(network_type) :: net
             type(sgd_optimiser_type) :: optimiser
             real(real64) :: t0

             call net%add(full_layer_type(num_inputs=input_size, &
                  num_outputs=cfg%width, activation="relu"))
             do l = 2, cfg%depth
                call net%add(full_layer_type(num_outputs=cfg%width, &
                     activation="relu"))
             end do
             call net%add(full_layer_type(num_outputs=output_size, &
                  activation="softmax"))

             optimiser = sgd_optimiser_type(learning_rate=0.002_real32, &
                  momentum=0.0_real32)
             call net%compile(optimiser=optimiser, loss_method="mse", &
                  batch_size=bs, verbose=-1)

             if(net%get_num_params() /= count_params(cfg%depth, cfg%width)) &
                  error stop "batch scaling: unexpected Athena parameter count"

             t0 = wall_time()
             call net%train(x, y, batch_epochs, bs, &
                  shuffle_batches=.true., early_stopping=.false., verbose=-1)
             times(r) = wall_time() - t0
           end block
        end do

        train_s = median3(times(1), times(2), times(3))
        write(*,'("RESULT benchmark=batch_scaling library=athena depth=",I0, &
             & " width=",I0," params=",I0," batch=",I0," samples=",I0, &
             & " epochs=",I0," steps=",I0," repeats=",I0," train_s=",F12.6, &
             & " samples_per_s=",F14.1," steps_per_s=",F14.1)') &
        cfg%depth, cfg%width, count_params(cfg%depth, cfg%width), bs, &
        num_samples, batch_epochs, steps, num_batch_repeats, train_s, &
        real(batch_samples, real64) / train_s, &
        real(steps, real64) / train_s

        if(write_csv) then
           row%benchmark = 'batch_scaling'
           row%library = 'athena'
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
end program benchmark_batch_scaling_athena
