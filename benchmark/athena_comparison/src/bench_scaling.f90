module bench_scaling
  !! Shared protocol and deterministic data for the dense scaling benchmark.
  !!
  !! Both libraries build the same input -> depth x dense(width, relu) ->
  !! dense(10, softmax) network and train on identical synthetic data.
  use iso_fortran_env, only: real32, real64, int64
  implicit none
  private
  public :: scaling_config_type, configs, num_configs
  public :: input_size, output_size, num_samples, batch_size
  public :: num_epochs, steps_per_epoch, num_steps, num_repeats
  public :: manual_epochs, manual_steps, num_manual_repeats
  public :: count_params, generate_scaling_data, median3
  public :: num_manual_configs, manual_configs
  public :: batch_sizes, num_batch_sizes, batch_configs, num_batch_configs
  public :: batch_epochs, batch_samples, num_batch_repeats

  integer, parameter :: input_size = 784
  integer, parameter :: output_size = 10
  integer, parameter :: num_samples = 2048
  integer, parameter :: batch_size = 32
  integer, parameter :: steps_per_epoch = num_samples / batch_size
  integer, parameter :: num_epochs = 4
  integer, parameter :: num_steps = steps_per_epoch * num_epochs
  integer, parameter :: num_repeats = 3

  !! Batch-1 manual-loop protocol: one optimiser step per sample.
  !! One epoch (2048 steps) keeps the largest width under ~7 s per repeat
  !! while the smallest width stays above the ~10 ms measurement floor.
  integer, parameter :: manual_epochs = 1
  integer, parameter :: manual_steps = num_samples * manual_epochs
  integer, parameter :: num_manual_repeats = 3

  !! Batch-size sweep: the batched train protocol at several batch sizes.
  integer, parameter :: batch_sizes(8) = [1, 2, 4, 8, 16, 32, 128, 256]
  integer, parameter :: num_batch_sizes = size(batch_sizes)
  integer, parameter :: batch_epochs = 4
  integer, parameter :: batch_samples = num_samples * batch_epochs
  integer, parameter :: num_batch_repeats = 3

  type :: scaling_config_type
     !! One (depth, width) point in the sweep.
     integer :: depth
     integer :: width
  end type scaling_config_type

  integer, parameter :: num_configs = 14
  !! Width sweep at depth 2, then depth sweep at width 128.
  type(scaling_config_type), parameter :: configs(num_configs) = [ &
       scaling_config_type(2, 1), &
       scaling_config_type(2, 2), &
       scaling_config_type(2, 4), &
       scaling_config_type(2, 8), &
       scaling_config_type(2, 16), &
       scaling_config_type(2, 32), &
       scaling_config_type(2, 64), &
       scaling_config_type(2, 128), &
       scaling_config_type(2, 256), &
       scaling_config_type(2, 512), &
       scaling_config_type(2, 1024), &
       scaling_config_type(1, 128), &
       scaling_config_type(4, 128), &
       scaling_config_type(8, 128) &
  ]

  integer, parameter :: num_manual_configs = num_configs + 2
  !! Batch-1 manual sweep: the batched grid plus two larger widths to probe
  !! whether the manual protocol ever overtakes neural-fortran.
  type(scaling_config_type), parameter :: &
       manual_configs(num_manual_configs) = [ &
            configs, &
            scaling_config_type(2, 2048), &
            scaling_config_type(2, 4096) &
       ]

  integer, parameter :: num_batch_configs = 4
  !! Representative architectures for the batch-size sweep: small, medium,
  !! large and deep points from the main scaling grid.
  type(scaling_config_type), parameter :: &
       batch_configs(num_batch_configs) = [ &
            scaling_config_type(2, 16), &
            scaling_config_type(2, 128), &
            scaling_config_type(2, 1024), &
            scaling_config_type(8, 128) &
       ]

contains

  pure integer function count_params(depth, width) result(num_params)
    !! Parameter count with bias in every dense layer.
    !!
    !! First dense layer: (input_size + 1) * width
    !! Remaining hidden layers: (depth - 1) * (width + 1) * width
    !! Output layer: (width + 1) * output_size
    integer, intent(in) :: depth
    integer, intent(in) :: width

    num_params = (depth - 1) * width**2 &
         + (depth + input_size + output_size) * width &
         + output_size
  end function count_params

  subroutine generate_scaling_data(x, y)
    !! Deterministic, compiler-independent inputs and one-hot targets.
    !!
    !! Inputs use a 31-bit integer LCG and are mapped to [-1, 1). Targets
    !! cycle through the ten classes so both apps see identical arrays.
    real(real32), intent(out) :: x(:,:)
    real(real32), intent(out) :: y(:,:)

    integer(int64), parameter :: lcg_modulus = 2147483648_int64
    real(real32), parameter :: lcg_scale = 2147483648._real32
    integer(int64) :: state
    integer :: i, j

    if(size(x,1) /= input_size .or. size(x,2) /= num_samples) &
         error stop "generate_scaling_data: wrong input shape"
    if(size(y,1) /= output_size .or. size(y,2) /= num_samples) &
         error stop "generate_scaling_data: wrong output shape"

    state = 12345_int64
    do j = 1, num_samples
       do i = 1, input_size
          state = mod(state * 1103515245_int64 + 12345_int64, lcg_modulus)
          x(i,j) = 2._real32 * real(state, real32) / lcg_scale - 1._real32
       end do
    end do

    y = 0._real32
    do j = 1, num_samples
       y(mod(j - 1, output_size) + 1, j) = 1._real32
    end do
  end subroutine generate_scaling_data

  pure real(real64) function median3(a, b, c) result(median)
    !! Median of three wall-clock times.
    real(real64), intent(in) :: a, b, c

    median = max(min(a, b), min(max(a, b), c))
  end function median3

end module bench_scaling
