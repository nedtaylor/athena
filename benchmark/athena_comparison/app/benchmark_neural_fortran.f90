program benchmark_neural_fortran
  !! One-epoch MNIST training benchmark using neural-fortran.
  !!
  !! Same data split, architecture and hyperparameters as benchmark_athena.
  use iso_fortran_env, only: real32, real64
  use nf, only: network, input, reshape, conv, maxpool, dense, relu, &
       softmax, sgd, mse, label_digits
  use mnist_data, only: load_mnist
  use bench_output, only: bench_csv_row, parse_output_argument, open_csv, &
       first_positional_argument
  implicit none

  type(network) :: net
  real(real32), allocatable :: x_train(:,:), x_test(:,:)
  real(real32), allocatable :: y_train_digits(:,:), y_test_digits(:,:)
  integer, allocatable :: labels_train(:), labels_test(:)
  real(real32), allocatable :: labels_train_real(:), labels_test_real(:)
  character(len=1024) :: dir
  integer :: i, n_train, seed(8), good
  integer :: count0, count1, rate
  real :: t0, t1
  character(len=1024) :: output_path
  integer :: csv_unit
  logical :: write_csv
  type(bench_csv_row) :: row

  call first_positional_argument(dir)
  if(len_trim(dir) == 0) dir = '../../../MNIST-txt'
  n_train = 50000

  seed = 42
  call random_seed(put=seed)
  call load_mnist(trim(dir), n_train, x_train, labels_train, x_test, labels_test)
  allocate(labels_train_real(n_train), labels_test_real(size(x_test,2)))
  labels_train_real = real(labels_train, real32)
  labels_test_real = real(labels_test, real32)
  y_train_digits = label_digits(labels_train_real)
  y_test_digits = label_digits(labels_test_real)

  net = network([ &
       input(784), &
       reshape(1, 28, 28), &
       conv(filters=32, kernel_width=3, kernel_height=3, activation=relu()), &
       maxpool(pool_width=2, pool_height=2, stride=2), &
       dense(100, activation=relu()), &
       dense(10, activation=softmax()) &
  ])

  call parse_output_argument(output_path)
  write_csv = len_trim(output_path) > 0
  if(write_csv) call open_csv(csv_unit, trim(output_path))

  call cpu_time(t0)
  call system_clock(count0, rate)
  call net%train(x_train, y_train_digits, 32, 1, &
       optimizer=sgd(learning_rate=0.01), loss=mse())
  call system_clock(count1)
  call cpu_time(t1)

  good = 0
  do i = 1, size(x_test,2)
     if(all(maxloc(net%predict(x_test(:,i))) == maxloc(y_test_digits(:,i)))) &
          good = good + 1
  end do
  write(*,'("RESULT library=neural-fortran train_s=",F8.3," cpu_s=",F8.3, &
       &" test_acc=",F6.4)') real(count1-count0)/real(rate), t1-t0, &
  real(good)/real(size(x_test,2))

  if(write_csv) then
     row%benchmark = 'mnist'
     row%library = 'neural-fortran'
     row%device = 'cpu'
     row%params = net%get_num_params()
     row%batch = 32
     row%samples = n_train
     row%steps = 1562
     row%repeats = 1
     row%train_s = real(count1-count0, real64) / real(rate, real64)
     row%cpu_s = real(t1-t0, real64)
     row%samples_per_s = real(n_train, real64) / row%train_s
     row%test_acc = real(good, real64) / real(size(x_test,2), real64)
     call row%write(csv_unit)
     close(csv_unit)
  end if
end program benchmark_neural_fortran
