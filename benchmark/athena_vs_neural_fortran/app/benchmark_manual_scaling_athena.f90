program benchmark_manual_scaling_athena
  !! Fully connected depth/width scaling benchmark with the batch-1 manual
  !! forward/backward/update protocol used by the simple and sine benchmarks.
  !!
  !! For each (depth, width) configuration: input 784 -> depth hidden
  !! dense(width, relu) layers -> dense(10, softmax). MSE loss, SGD without
  !! momentum, batch 1, manual_epochs full passes over the 2048 samples in
  !! fixed order (no shuffling). Only the manual step loop is timed; data
  !! generation, construction and compilation are outside the timed region.
  !! Each configuration is repeated three times with a fresh network and the
  !! median wall time is reported.
  use iso_fortran_env, only: real32, real64
  use athena, only: network_type, full_layer_type, sgd_optimiser_type, array_type
  use bench_scaling, only: scaling_config_type, manual_configs, &
       num_manual_configs, input_size, output_size, num_samples, &
       manual_epochs, manual_steps, num_manual_repeats, count_params, &
       generate_scaling_data, median3
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv
  implicit none

  type(scaling_config_type) :: cfg
  real(real32), allocatable :: x(:,:), y(:,:)
  type(array_type) :: y_array(1,1)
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

  ! Target buffer allocated once; only its values are rewritten per step.
  call y_array(1,1)%allocate(array_shape=[output_size, 1], temporary=.false.)

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) write(*,'("Writing CSV output to ",A)') trim(output_path)
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  do c = 1, num_manual_configs
     cfg = manual_configs(c)
     do r = 1, num_manual_repeats
        call random_seed(put=seed)
        block
          type(network_type) :: net
          type(sgd_optimiser_type) :: optimiser
          type(array_type), pointer :: loss
          real(real32) :: x_step(input_size, 1), y_step(output_size, 1)
          real(real64) :: t0
          integer :: epoch, i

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
               batch_size=1, verbose=-1)
          call net%set_batch_size(1)

          if(net%get_num_params() /= count_params(cfg%depth, cfg%width)) &
               error stop "manual scaling: unexpected Athena parameter count"

          t0 = wall_time()
          do epoch = 1, manual_epochs
             do i = 1, num_samples
                x_step(:,1) = x(:,i)
                y_step(:,1) = y(:,i)
                y_array(1,1)%val = y_step

                call net%forward(x_step)
                net%expected_array = y_array
                loss => net%loss_eval(1, 1)
                call loss%grad_reverse()
                call net%update()
                ! Release the consumed graph, as network%train does, so the
                ! loop does not accumulate expression history.
                call loss%release_expression()
                nullify(loss)
                call net%discard_forward_history()
             end do
          end do
          times(r) = wall_time() - t0
        end block
     end do

     train_s = median3(times(1), times(2), times(3))
     write(*,'("RESULT benchmark=manual_scaling library=athena depth=",I0, &
          & " width=",I0," params=",I0," samples=",I0," steps=",I0, &
          & " repeats=",I0," train_s=",F12.6," samples_per_s=",F12.1, &
          & " us_per_step=",F12.3)') &
     cfg%depth, cfg%width, count_params(cfg%depth, cfg%width), &
     num_samples, manual_steps, num_manual_repeats, train_s, &
     real(manual_steps, real64) / train_s, &
     1e6_real64 * train_s / real(manual_steps, real64)

     if(write_csv) then
        row%benchmark = 'manual_scaling'
        row%library = 'athena'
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
end program benchmark_manual_scaling_athena
