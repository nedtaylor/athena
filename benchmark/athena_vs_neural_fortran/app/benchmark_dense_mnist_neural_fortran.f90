program benchmark_dense_mnist_neural_fortran
  !! One-epoch fully connected MNIST benchmark using neural-fortran.
  !!
  !! Same data, architecture and hyperparameters as
  !! benchmark_dense_mnist_athena. Athena uses its mean/2 MSE with learning
  !! rate 1.0; this app uses the mean MSE with learning rate 0.5 so the
  !! effective gradients stay matched. Lower rates underfit after one epoch
  !! with MSE through a softmax output (the 0.02/0.01 pair measured
  !! 0.32/0.21 accuracy), so the chosen pair is large enough to show learning.
  use iso_fortran_env, only: real32, real64
  use nf, only: network, input, dense, relu, softmax, sgd, mse, label_digits
  use mnist_data, only: load_mnist
  use bench_timer, only: wall_time
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv, &
       first_positional_argument
  implicit none

  integer, parameter :: n_train = 49984
  integer, parameter :: expected_params = 79510

  type(network) :: net
  type(sgd) :: optimizer
  real(real32), allocatable :: x_train(:,:), x_test(:,:)
  real(real32), allocatable :: y_train(:,:), y_test(:,:)
  real(real32), allocatable :: labels_train_real(:), labels_test_real(:)
  integer, allocatable :: labels_train(:), labels_test(:)
  character(len=1024) :: dir
  integer :: i, seed_size, good
  integer, allocatable :: seed(:)
  real(real64) :: t0, t1, cpu0, cpu1
  character(len=1024) :: output_path
  integer :: csv_unit
  logical :: write_csv
  type(bench_csv_row) :: row

  call first_positional_argument(dir)
  if(len_trim(dir) == 0) dir = '../../../MNIST-txt'

  call load_mnist(trim(dir), n_train, x_train, labels_train, x_test, labels_test)
  allocate(labels_train_real(n_train), labels_test_real(size(x_test,2)))
  labels_train_real = real(labels_train, real32)
  labels_test_real = real(labels_test, real32)
  y_train = label_digits(labels_train_real)
  y_test = label_digits(labels_test_real)

  ! Fixed seed immediately before construction: both libraries then start from
  ! their own deterministic (but library-specific) initialisation.
  call random_seed(size=seed_size)
  allocate(seed(seed_size))
  seed = 42
  call random_seed(put=seed)

  net = network([ &
       input(784), &
       dense(100, activation=relu()), &
       dense(10, activation=softmax()) &
  ])

  if(net%get_num_params() /= expected_params) &
       error stop "dense MNIST: unexpected neural-fortran parameter count"

  optimizer = sgd(learning_rate=0.5)

  ! Warm up optimizer allocation and layer linking before timing. Gradients are
  ! zero, so this update leaves the weights unchanged.
  call net%update(optimizer=optimizer, batch_size=32)

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  call cpu_time(cpu0)
  t0 = wall_time()
  call net%train(x_train, y_train, 32, 1, &
       optimizer=optimizer, loss=mse())
  t1 = wall_time()
  call cpu_time(cpu1)

  ! Evaluation is outside the timed region.
  good = 0
  do i = 1, size(x_test,2)
     if(all(maxloc(net%predict(x_test(:,i))) == maxloc(y_test(:,i)))) &
          good = good + 1
  end do

  write(*,'("RESULT benchmark=dense_mnist library=neural-fortran train_s=", &
       & F10.4," cpu_s=",F10.4," samples_per_s=",F12.1," test_acc=",F7.4, &
       & " params=",I0)') t1 - t0, cpu1 - cpu0, &
  real(n_train, real64) / (t1 - t0), &
  real(good, real64) / real(size(x_test,2), real64), net%get_num_params()

  if(write_csv) then
     row%benchmark = 'dense_mnist'
     row%library = 'neural-fortran'
     row%device = 'cpu'
     row%params = net%get_num_params()
     row%batch = 32
     row%samples = n_train
     row%steps = 1562
     row%repeats = 1
     row%train_s = t1 - t0
     row%cpu_s = cpu1 - cpu0
     row%samples_per_s = real(n_train, real64) / (t1 - t0)
     row%test_acc = real(good, real64) / real(size(x_test,2), real64)
     call row%write(csv_unit)
     close(csv_unit)
  end if
end program benchmark_dense_mnist_neural_fortran
