program benchmark_pinn_scaling_athena
  !! Burgers PINN depth/width scaling benchmark using athena.
  !!
  !! For each (depth, width) configuration: input (x, t) -> depth hidden
  !! tanh(width) layers -> linear output. The network is trained for 100
  !! full-batch epochs with Adam on 1,000 collocation, 200 initial and
  !! 2 x 200 boundary points; only the manual training loop is timed. Data
  !! generation, construction and compilation are outside the timed region.
  !! Each configuration is repeated three times with a fresh network and the
  !! median wall time is reported, with the final composite loss from the last
  !! repeat. neural-fortran has no PINN implementation, so there is no matched
  !! neural-fortran app.
  use iso_fortran_env, only: real32, real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use athena, only: network_type, full_layer_type, adam_optimiser_type, &
       he_uniform_init_type, array_type, mean, squared, random_setup, &
       operator(+), operator(-), operator(*)
  use bench_pinn, only: pinn_config_type, pinn_configs, num_pinn_configs, &
       pinn_n_f, pinn_n_0, pinn_n_b, pinn_num_points, pinn_epochs, &
       num_pinn_repeats, pinn_nu, count_pinn_params, generate_pinn_data
  use bench_scaling, only: median3
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv
  implicit none

  type(pinn_config_type) :: cfg
  real(real32), allocatable :: X_f(:,:), X_0(:,:), u0(:,:)
  real(real32), allocatable :: X_b_left(:,:), X_b_right(:,:)
  real(real64) :: times(num_pinn_repeats), train_s
  integer :: c, r, l, seed
  character(len=1024) :: output_path
  integer :: csv_unit
  logical :: write_csv
  type(bench_csv_row) :: row
  class(*), allocatable :: kernel_initialiser, bias_initialiser

  allocate(X_f(2, pinn_n_f))
  allocate(X_0(2, pinn_n_0), u0(1, pinn_n_0))
  allocate(X_b_left(2, pinn_n_b), X_b_right(2, pinn_n_b))
  call generate_pinn_data(X_f, X_0, u0, X_b_left, X_b_right)

  kernel_initialiser = he_uniform_init_type(scale=1._real32/sqrt(6._real32))
  bias_initialiser = he_uniform_init_type(scale=1._real32/sqrt(6._real32))

  seed = 42

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) write(*,'("Writing CSV output to ",A)') trim(output_path)
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  do c = 1, num_pinn_configs
     cfg = pinn_configs(c)
     do r = 1, num_pinn_repeats
        call random_setup(seed, restart=.true.)
        block
          type(network_type) :: net
          type(adam_optimiser_type) :: optimiser
          type(array_type), pointer :: loss
          real(real32) :: final_loss
          real(real64) :: t0
          integer :: epoch

          call net%add(full_layer_type(num_inputs=2, &
               num_outputs=cfg%width, activation="tanh", &
               kernel_initialiser=kernel_initialiser, &
               bias_initialiser=bias_initialiser))
          do l = 2, cfg%depth
             call net%add(full_layer_type(num_outputs=cfg%width, &
                  activation="tanh", &
                  kernel_initialiser=kernel_initialiser, &
                  bias_initialiser=bias_initialiser))
          end do
          call net%add(full_layer_type(num_outputs=1, activation="none", &
               kernel_initialiser=kernel_initialiser, &
               bias_initialiser=bias_initialiser))

          optimiser = adam_optimiser_type( &
               beta1=0.9_real32, beta2=0.999_real32, &
               epsilon=1e-8_real32, learning_rate=1e-3_real32)
          call net%compile(optimiser=optimiser, verbose=-1)

          if(net%get_num_params() /= &
               count_pinn_params(cfg%depth, cfg%width)) &
          error stop "pinn scaling: unexpected athena parameter count"

          t0 = wall_time()
          do epoch = 1, pinn_epochs
             loss => pinn_loss(net)
             call loss%grad_reverse(reset_graph=.false.)
             call net%update()
             final_loss = loss%val(1,1)
             call loss%release_expression()
             nullify(loss)
             ! call net%discard_forward_history() !! COMMENT THIS OUT !!!
          end do
          times(r) = wall_time() - t0

          if(.not. ieee_is_finite(final_loss)) &
               error stop "pinn scaling: non-finite final loss"
          row%test_loss = real(final_loss, real64)
        end block
     end do

     train_s = median3(times(1), times(2), times(3))
     write(*,'("RESULT benchmark=pinn_scaling library=athena depth=",I0, &
          & " width=",I0," params=",I0," batch=1 samples=",I0, &
          & " steps=",I0," repeats=",I0," train_s=",F10.6, &
          & " samples_per_s=",F12.1," test_loss=",ES12.4)') &
     cfg%depth, cfg%width, count_pinn_params(cfg%depth, cfg%width), &
     pinn_num_points, pinn_epochs, num_pinn_repeats, train_s, &
     real(pinn_num_points * pinn_epochs, real64) / train_s, &
     row%test_loss

     if(write_csv) then
        row%benchmark = 'pinn_scaling'
        row%library = 'athena'
        row%device = 'cpu'
        row%depth = cfg%depth
        row%width = cfg%width
        row%params = count_pinn_params(cfg%depth, cfg%width)
        row%batch = 1
        row%samples = pinn_num_points
        row%steps = pinn_epochs
        row%repeats = num_pinn_repeats
        row%train_s = train_s
        row%samples_per_s = real(pinn_num_points * pinn_epochs, real64) / train_s
        call row%write(csv_unit)
     end if
  end do

  if(write_csv) close(csv_unit)

contains

  function pinn_loss(this) result(loss)
    !! PINN composite loss for the Burgers equation.
    class(network_type), intent(inout), target :: this
    type(array_type), pointer :: loss

    type(array_type), pointer :: u_t, u_xx, u_x, u_tmp(:,:)
    type(array_type), pointer :: input, u0_pred, f_pred, u
    type(array_type), pointer :: u_left_pred, u_right_pred
    type(array_type), pointer :: loss_f, loss_0, loss_b
    type(array_type), dimension(:), allocatable, target :: derivs

    ! Find the input layer output; it is the variable the PINN differentiates
    ! with respect to. Mark it as a variable before copying the graph so that
    ! duplicate_graph shares it instead of copying it.
    u_tmp => this%forward_eval(X_f)
    input => this%model(this%root_vertices(1))%layer%output(1,1)
    call input%set_requires_grad(.true.)
    u => u_tmp(1,1)%duplicate_graph()

    ! Compute u_t and u_x in one multi-direction forward pass (columns t, x),
    ! then differentiate u_x once more for u_xx.
    call input%set_directions(reshape([0._real32, 1._real32, &
         1._real32, 0._real32], [2, 2]))
    derivs = u%grad_forward_multi(input)
    u_t => derivs(1)
    u_x => derivs(2)
    call input%set_direction([1._real32, 0._real32])
    u_xx => u_x%grad_forward(input)

    f_pred => u_t + u * u_x - pinn_nu * u_xx
    loss_f => mean(squared(f_pred), 2)

    ! Boundary conditions.
    u_tmp => this%forward_eval(X_b_left)
    u_left_pred => u_tmp(1,1)%duplicate_graph()
    u_tmp => this%forward_eval(X_b_right)
    u_right_pred => u_tmp(1,1)%duplicate_graph()
    loss_b => &
         mean(squared(u_left_pred), 2) + &
         mean(squared(u_right_pred), 2)

    ! Zero time condition.
    u_tmp => this%forward_eval(X_0)
    u0_pred => u_tmp(1,1)
    loss_0 => mean(squared(u0_pred - u0), 2)

    loss => loss_f + loss_0 + loss_b
    loss%is_temporary = .false.
  end function pinn_loss

end program benchmark_pinn_scaling_athena
