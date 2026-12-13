program benchmark_dense_mnist_athena
  !! One-epoch fully connected MNIST benchmark using athena.
  !!
  !! Matches benchmark_dense_mnist_neural_fortran:
  !!   input 784 -> dense(100, relu) -> dense(10, softmax),
  !!   MSE loss, SGD (no momentum), batch 32, one epoch.
  !!
  !! 49,984 training rows is 1,562 batches of 32, so athena's ceil-based
  !! batching and neural-fortran's floor-based batching both take 1,562
  !! optimiser steps. athena's MSE is mean/2 while neural-fortran's is sum/n,
  !! so the athena learning rate is kept at twice neural-fortran's.
  !!
  !! With MSE through a softmax output, lower rates underfit after one epoch
  !! (the 0.02/0.01 pair measured 0.32/0.21 accuracy). The apps use 1.0 and
  !! 0.5, which preserve the 2:1 effective-gradient ratio and demonstrate
  !! learning; see the README for the measurements.
  use iso_fortran_env, only: real32, real64
  use athena, only: network_type, full_layer_type, sgd_optimiser_type
  use mnist_data, only: load_mnist
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv, &
       first_positional_argument
  implicit none

  integer, parameter :: n_train = 49984
  integer, parameter :: num_pixels = 784
  integer, parameter :: num_classes = 10
  integer, parameter :: expected_params = 79510

  type(network_type) :: net
  type(sgd_optimiser_type) :: optimiser
  real(real32), allocatable :: x_train(:,:), x_test(:,:)
  real(real32), allocatable :: y_train(:,:), y_test(:,:)
  integer, allocatable :: labels_train(:), labels_test(:)
  character(len=1024) :: dir
  integer :: i, seed_size
  integer, allocatable :: seed(:)
  real(real64) :: t0, t1, cpu0, cpu1
  character(len=1024) :: output_path
  integer :: csv_unit
  logical :: write_csv
  type(bench_csv_row) :: row

  call first_positional_argument(dir)
  if(len_trim(dir) == 0) dir = '../../../MNIST-txt'

  call load_mnist(trim(dir), n_train, x_train, labels_train, x_test, labels_test)

  allocate(y_train(num_classes, n_train), y_test(num_classes, size(x_test,2)))
  y_train = 0._real32
  y_test = 0._real32
  do i = 1, n_train
     y_train(labels_train(i) + 1, i) = 1._real32
  end do
  do i = 1, size(x_test,2)
     y_test(labels_test(i) + 1, i) = 1._real32
  end do

  ! Fixed seed immediately before construction: both libraries then start from
  ! their own deterministic (but library-specific) initialisation.
  call random_seed(size=seed_size)
  allocate(seed(seed_size))
  seed = 42
  call random_seed(put=seed)

  call net%add(full_layer_type(num_inputs=num_pixels, num_outputs=100, &
       activation="relu"))
  call net%add(full_layer_type(num_outputs=num_classes, activation="softmax"))

  optimiser = sgd_optimiser_type(learning_rate=1.0_real32, momentum=0.0_real32)
  call net%compile(optimiser=optimiser, loss_method="mse", &
       batch_size=32, verbose=-1)

  if(net%get_num_params() /= expected_params) &
       error stop "dense MNIST: unexpected athena parameter count"

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  call cpu_time(cpu0)
  t0 = wall_time()
  call net%train(x_train, y_train, 1, 32, &
       shuffle_batches=.true., early_stopping=.false., verbose=-1)
  t1 = wall_time()
  call cpu_time(cpu1)

  ! Evaluation is outside the timed region.
  call net%set_accuracy("cat")
  call net%test(x_test, y_test, verbose=-1)

  write(*,'("RESULT benchmark=dense_mnist library=athena train_s=",F10.4, &
       & " cpu_s=",F10.4," samples_per_s=",F12.1," test_acc=",F7.4, &
       & " params=",I0)') t1 - t0, cpu1 - cpu0, &
  real(n_train, real64) / (t1 - t0), net%accuracy_val, net%get_num_params()

  if(write_csv) then
     row%benchmark = 'dense_mnist'
     row%library = 'athena'
     row%device = 'cpu'
     row%params = net%get_num_params()
     row%batch = 32
     row%samples = n_train
     row%steps = 1562
     row%repeats = 1
     row%train_s = t1 - t0
     row%cpu_s = cpu1 - cpu0
     row%samples_per_s = real(n_train, real64) / (t1 - t0)
     row%test_acc = net%accuracy_val
     row%test_loss = net%loss_val
     call row%write(csv_unit)
     close(csv_unit)
  end if
end program benchmark_dense_mnist_athena
