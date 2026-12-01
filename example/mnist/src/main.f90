program mnist_example
  !! Convolutional Neural Network for MNIST handwritten digit classification
  !!
  !! This example demonstrates image classification using a CNN architecture.
  !! The MNIST dataset contains 70,000 grayscale images of handwritten digits
  !! (0-9), each 28×28 pixels.
  !!
  !! ## Problem
  !!
  !! Multi-class classification:
  !! $$P(y = k | \mathbf{x}) \text{ for } k \in \{0, 1, ..., 9\}$$
  !!
  !! where \( \mathbf{x} \) is a 28×28 input image and \( y \) is the digit label.
  !!
  !! ## CNN Architecture
  !!
  !! Typical architecture includes:
  !! - **Convolutional layers**: Extract spatial features
  !!   $$\mathbf{h}_{i,j,k} = \sigma\left(\sum_c \sum_{m,n} \mathbf{W}_{k,c,m,n} \mathbf{x}_{i+m,j+n,c} + b_k\right)$$
  !! - **Pooling layers**: Reduce spatial dimensions
  !! - **Fully connected layers**: Final classification
  !! - **Softmax output**: Probability distribution over 10 classes
  !!   $$P(y=k|\mathbf{x}) = \frac{e^{z_k}}{\sum_{j=0}^{9} e^{z_j}}$$
  !!
  !! ## Training
  !!
  !! Minimizes categorical cross-entropy loss:
  !! $$\mathcal{L} = -\sum_{k=0}^{9} y_k \log(\hat{y}_k)$$
  !!
  !! where \( y_k \) is the one-hot encoded label and \( \hat{y}_k \) is the predicted probability.
  !!
  !! ## Dataset
  !!
  !! - Training: 60,000 images
  !! - Testing: 10,000 images
  !! - Format: 28×28 grayscale, normalized to [0,1]
#ifdef _OPENMP
  use omp_lib
#endif
  use athena
  use constants_mnist, only: real32
  use mnist_example_utils, only: limit_mnist_dataset
  use read_mnist, only: read_mnist_db
  use inputs
  use mnist_runtime_config, only: initialise_training_state

  implicit none

  type(network_type) :: network
  class(base_optimiser_type), allocatable :: optimiser
  type(metric_dict_type), dimension(2) :: metric_dict

  ! data loading and preoprocessing
  real(real32), allocatable, dimension(:,:,:,:) :: input_images, test_images
  integer, allocatable, dimension(:) :: labels, test_labels
  real(real32), allocatable, dimension(:,:) :: input_labels, val_labels
  character(1024) :: train_file, test_file
  integer :: start_time, end_time, rate

  ! neural network size and shape variables
  integer, parameter :: num_classes = 10    ! Number of output classes
  logical :: limit_dataset = .false.
  integer, parameter :: max_train_samples = 512
  integer, parameter :: max_test_samples = 128
  integer, parameter :: max_epochs = 1
  integer :: image_size
  integer :: input_channels

  ! training loop variables
  integer :: num_samples, num_samples_test

  integer :: i, itmp1

#ifdef _OPENMP
  integer, allocatable, dimension(:) :: label_slice
  real(real32), allocatable, dimension(:,:,:,:) :: image_slice
#endif


  !-----------------------------------------------------------------------------
  ! initialise global variables
  !-----------------------------------------------------------------------------
  call initialise_training_state( &
       "example/mnist/test_job.in", optimiser, metric_dict)
#ifdef _OPENMP
  write(*,*) "number of threads:", num_threads
  call omp_set_num_threads(num_threads)
#endif


  !-----------------------------------------------------------------------------
  ! read training dataset
  !-----------------------------------------------------------------------------
  train_file = trim(data_dir)//'/MNIST_train.txt'
  call read_mnist_db(train_file,input_images, labels, &
       maxval(cv_kernel_size), image_size, "none") !padding_method)
  input_channels = size(input_images, 3)
  num_samples = size(input_images, 4)


  !-----------------------------------------------------------------------------
  ! read testing dataset
  !-----------------------------------------------------------------------------
  test_file = trim(data_dir)//'/MNIST_test.txt'
  call read_mnist_db(test_file,test_images, test_labels, &
       maxval(cv_kernel_size), itmp1, "none") !padding_method)
  num_samples_test = size(test_images, 4)

  if(limit_dataset)then
     call limit_mnist_dataset(input_images, labels, max_train_samples)
     num_samples = size(input_images, 4)
     call limit_mnist_dataset(test_images, test_labels, max_test_samples)
     num_samples_test = size(test_images, 4)
     num_epochs = min(num_epochs, max_epochs)
  end if


  !-----------------------------------------------------------------------------
  ! initialise random seed
  !-----------------------------------------------------------------------------
  call random_setup(seed, restart=.false.)


  !-----------------------------------------------------------------------------
  ! shuffle dataset
  !-----------------------------------------------------------------------------
  if(shuffle_dataset)then
     write(6,*) "Shuffling training dataset..."
     call shuffle(input_images, labels, 4, seed)
     write(6,*) "Training dataset shuffled"
     if(verbosity.eq.-1)then
        write(6,*) "Check fort.11 and fort.12 to ensure data shuffling &
             &executed properly"
        do i=1,batch_size*2
           write(11,*) input_images(:,:,:,i)
        end do
        write(12,*) labels
     end if
  end if


  !-----------------------------------------------------------------------------
  ! initialise convolutional and pooling layers
  !-----------------------------------------------------------------------------
  if(restart)then
     write(*,*) "Reading network from file..."
     call network%read(file=input_file)
     write(*,*) "Reading finished"
  else
     write(6,*) "Initialising CNN..."

     call network%add(pad2d_layer_type( &
          input_shape = [image_size,image_size,input_channels], &
          padding = [1, 1], &
          method = padding_method &
     ))
     call network%add(conv2d_layer_type( &
          num_filters = cv_num_filters, kernel_size = 3, stride = 1, &
          padding="none", &
          activation = "relu" &
     ))
     call network%add(maxpool2d_layer_type(&
          pool_size = 2, stride = 2))
     call network%add(full_layer_type( &
          num_outputs = 100, &
          activation = "relu", &
          kernel_initialiser = "he_uniform", &
          bias_initialiser = "he_uniform" &
     ))
     call network%add(full_layer_type( &
          num_outputs = 10,&
          activation = "softmax", &
          kernel_initialiser = "glorot_uniform", &
          bias_initialiser = "glorot_uniform" &
     ))
  end if

  call network%compile(optimiser=optimiser, &
       loss_method=loss_method, accuracy_method=accuracy_method, &
       metrics=metric_dict, &
       batch_size = batch_size, verbose = verbosity)

  write(*,*) "NUMBER OF LAYERS",network%num_layers
  write(*,*) "NUMBER OF TRAINABLE PARAMETERS",network%num_params


  !-----------------------------------------------------------------------------
  ! training loop
  ! ... loops over num_epoch number of epochs
  ! ... i.e. it trains on the same datapoints num_epoch times
  !-----------------------------------------------------------------------------
  allocate(input_labels(num_classes,num_samples), source = 0._real32)
  do i=1,num_samples
     input_labels(labels(i),i) = 1._real32
  end do

  allocate(val_labels(num_classes,num_samples_test), source = 0._real32)
  do i=1,num_samples_test
     val_labels(test_labels(i),i) = 1._real32
  end do


  ! get time start for calculating training time
  call system_clock(start_time, rate)
  write(6,*) "Starting training..."
  call network%train(input_images, input_labels, num_epochs, batch_size, &
       plateau_threshold = plateau_threshold, &
       shuffle_batches = shuffle_dataset, &
       batch_print_step = batch_print_step, verbose = verbosity, &
       val_input = test_images, val_output = val_labels &
  )
  call system_clock(end_time)
  write(6,*) "Training finished"
  write(6,'("Training time=",F0.5)') real( end_time - start_time ) / real( rate )


  !-----------------------------------------------------------------------------
  ! print weights and biases of CNN to file
  !-----------------------------------------------------------------------------
  write(*,*) "Writing network to file..."
  call network%print(file=output_file)
  write(*,*) "Writing finished"


  !-----------------------------------------------------------------------------
  ! testing loop
  !-----------------------------------------------------------------------------
  deallocate(input_labels)
  allocate(input_labels(num_classes,num_samples_test), source = 0._real32)
  do i=1,num_samples_test
     input_labels(test_labels(i),i) = 1._real32
  end do

  write(*,*) "Starting testing..."
  call network%test(test_images,input_labels)
  write(*,*) "Testing finished"
  write(6,'("Overall accuracy=",F0.5)') network%accuracy_val
  write(6,'("Overall loss=",F0.5)')     network%loss_val

end program mnist_example
