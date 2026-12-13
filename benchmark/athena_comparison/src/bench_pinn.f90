module bench_pinn
  !! Shared protocol and deterministic data for the Burgers PINN benchmark.
  !!
  !! Both libraries build the same input (x, t) -> depth hidden tanh(width) ->
  !! linear output network and train it with the same collocation, initial and
  !! boundary data. Only athena and PyTorch implement PINNs, so this protocol
  !! is not run under neural-fortran.
  use iso_fortran_env, only: real32, int64
  implicit none
  private
  public :: pinn_config_type, pinn_configs, num_pinn_configs
  public :: pinn_n_f, pinn_n_0, pinn_n_b, pinn_num_points
  public :: pinn_epochs, num_pinn_repeats, pinn_nu
  public :: count_pinn_params, generate_pinn_data

  integer, parameter :: pinn_n_f = 1000
  !! PDE collocation points.
  integer, parameter :: pinn_n_0 = 200
  !! Initial-condition points.
  integer, parameter :: pinn_n_b = 200
  !! Points on each boundary.
  integer, parameter :: pinn_num_points = pinn_n_f + pinn_n_0 + 2 * pinn_n_b
  !! Samples presented per full-batch epoch.
  integer, parameter :: pinn_epochs = 100
  !! Full-batch training epochs.
  integer, parameter :: num_pinn_repeats = 3
  !! Fresh-network repeats per configuration.

  real(real32), parameter :: pinn_pi = acos(-1.0_real32)
  !! Local definition so the benchmark does not depend on constants_mnist.
  real(real32), parameter :: pinn_nu = 0.01_real32 / pinn_pi
  !! Burgers viscosity.

  type :: pinn_config_type
     !! One (depth, width) point in the sweep.
     integer :: depth
     integer :: width
  end type pinn_config_type

  integer, parameter :: num_pinn_configs = 9
  !! Width sweep at depth 4, then depth sweep at width 50.
  type(pinn_config_type), parameter :: pinn_configs(num_pinn_configs) = [ &
       pinn_config_type(4, 8), &
       pinn_config_type(4, 16), &
       pinn_config_type(4, 32), &
       pinn_config_type(4, 50), &
       pinn_config_type(4, 64), &
       pinn_config_type(4, 128), &
       pinn_config_type(2, 50), &
       pinn_config_type(6, 50), &
       pinn_config_type(8, 50) &
  ]

contains

  pure integer function count_pinn_params(depth, width) result(num_params)
    !! Parameter count for input 2 -> depth hidden(width) -> output 1.
    !!
    !! First layer: (2 + 1) * width
    !! Remaining hidden layers: (depth - 1) * (width + 1) * width
    !! Output layer: (width + 1) * 1
    integer, intent(in) :: depth
    integer, intent(in) :: width

    num_params = (depth - 1) * width**2 + (depth + 3) * width + 1
  end function count_pinn_params

  subroutine generate_pinn_data(X_f, X_0, u0, X_b_left, X_b_right)
    !! Deterministic collocation, initial and boundary data.
    !!
    !! Collocation points use the same 31-bit integer LCG as bench_scaling:
    !! each point draws x then t. The initial and boundary grids follow the
    !! example's linspace formulas so both libraries see identical values.
    real(real32), intent(out) :: X_f(:,:)
    real(real32), intent(out) :: X_0(:,:)
    real(real32), intent(out) :: u0(:,:)
    real(real32), intent(out) :: X_b_left(:,:)
    real(real32), intent(out) :: X_b_right(:,:)

    integer(int64), parameter :: lcg_modulus = 2147483648_int64
    real(real32), parameter :: lcg_scale = 2147483648._real32
    integer(int64) :: state
    real(real32) :: x, t
    integer :: i

    if(size(X_f,1) /= 2 .or. size(X_f,2) /= pinn_n_f) &
         error stop "generate_pinn_data: wrong X_f shape"
    if(size(X_0,1) /= 2 .or. size(X_0,2) /= pinn_n_0) &
         error stop "generate_pinn_data: wrong X_0 shape"
    if(size(u0,1) /= 1 .or. size(u0,2) /= pinn_n_0) &
         error stop "generate_pinn_data: wrong u0 shape"
    if(size(X_b_left,1) /= 2 .or. size(X_b_left,2) /= pinn_n_b) &
         error stop "generate_pinn_data: wrong X_b_left shape"
    if(size(X_b_right,1) /= 2 .or. size(X_b_right,2) /= pinn_n_b) &
         error stop "generate_pinn_data: wrong X_b_right shape"

    state = 12345_int64
    do i = 1, pinn_n_f
       state = mod(state * 1103515245_int64 + 12345_int64, lcg_modulus)
       x = 2._real32 * real(state, real32) / lcg_scale - 1._real32
       state = mod(state * 1103515245_int64 + 12345_int64, lcg_modulus)
       t = real(state, real32) / lcg_scale
       X_f(1,i) = x
       X_f(2,i) = t
    end do

    do i = 1, pinn_n_0
       x = real(i - 1, real32) * 2._real32 / real(pinn_n_0 - 1, real32) &
            - 1._real32
       X_0(1,i) = x
       X_0(2,i) = 0._real32
       u0(1,i) = -sin(pinn_pi * x)
    end do

    do i = 1, pinn_n_b
       t = real(i - 1, real32) / real(pinn_n_b - 1, real32)
       X_b_left(1,i) = -1._real32
       X_b_left(2,i) = t
       X_b_right(1,i) = 1._real32
       X_b_right(2,i) = t
    end do
  end subroutine generate_pinn_data

end module bench_pinn
