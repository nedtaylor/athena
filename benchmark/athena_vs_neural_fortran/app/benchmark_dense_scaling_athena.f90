program benchmark_dense_scaling_athena
  !! Fully connected depth/width scaling benchmark using Athena.
  !!
  !! For each (depth, width) configuration: input 784 -> depth hidden
  !! dense(width, relu) layers -> dense(10, softmax). MSE loss, SGD without
  !! momentum, batch 32, 4 epochs over 2048 samples (256 steps). Only the
  !! train call is timed; data generation, construction and compilation are
  !! outside the timed region. Each configuration is repeated three times with
  !! a fresh network and the median wall time is reported.
  use iso_fortran_env, only: real32, real64
  use athena, only: network_type, full_layer_type, sgd_optimiser_type
  use bench_scaling, only: scaling_config_type, configs, num_configs, &
       input_size, output_size, num_samples, batch_size, num_epochs, &
       num_steps, num_repeats, count_params, generate_scaling_data, median3
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv
  implicit none

  type(scaling_config_type) :: cfg
  real(real32), allocatable :: x(:,:), y(:,:)
  real(real64) :: times(num_repeats), train_s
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

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) write(*,'("Writing CSV output to ",A)') trim(output_path)
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  do c = 1, num_configs
     cfg = configs(c)
     do r = 1, num_repeats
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
               batch_size=batch_size, verbose=-1)

          if(net%get_num_params() /= count_params(cfg%depth, cfg%width)) &
               error stop "dense scaling: unexpected Athena parameter count"

          t0 = wall_time()
          call net%train(x, y, num_epochs, batch_size, &
               shuffle_batches=.true., early_stopping=.false., verbose=-1)
          times(r) = wall_time() - t0
        end block
     end do

     train_s = median3(times(1), times(2), times(3))
     write(*,'("RESULT benchmark=dense_scaling library=athena depth=",I0, &
          & " width=",I0," params=",I0," samples=",I0," steps=",I0, &
          & " repeats=",I0," train_s=",F10.6," samples_per_s=",F12.1)') &
     cfg%depth, cfg%width, count_params(cfg%depth, cfg%width), &
     num_samples, num_steps, num_repeats, train_s, &
     real(num_samples * num_epochs, real64) / train_s

     if(write_csv) then
        row%benchmark = 'dense_scaling'
        row%library = 'athena'
        row%device = 'cpu'
        row%depth = cfg%depth
        row%width = cfg%width
        row%params = count_params(cfg%depth, cfg%width)
        row%batch = batch_size
        row%samples = num_samples
        row%steps = num_steps
        row%repeats = num_repeats
        row%train_s = train_s
        row%samples_per_s = real(num_samples * num_epochs, real64) / train_s
        call row%write(csv_unit)
     end if
  end do

  if(write_csv) close(csv_unit)
end program benchmark_dense_scaling_athena
