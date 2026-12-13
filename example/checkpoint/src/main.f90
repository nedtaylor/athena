program checkpoint
  !! Demonstrate binary model-state and training-checkpoint round-trips
  use athena
  use coreutils, only: real32
  implicit none

  type(network_type) :: net, restored, resumed
  type(adam_optimiser_type) :: optimiser
  real(real32) :: x(2,12), y(1,12)
  real(real32), allocatable :: before(:,:), after(:,:)
  integer :: status
  character(512) :: errmsg

  call make_data(x, y)
  optimiser = adam_optimiser_type(learning_rate=0.01_real32)

  ! Initial training
  call build_network(net)
  call compile_network(net, optimiser)
  call net%train(x, y, num_epochs=30, batch_size=4, &
       shuffle_batches=.false., early_stopping=.false., verbose=-1)
  write(*,'("Initial training: epoch=",I0,", loss=",ES12.5)') &
       net%epoch, net%loss_val

  before = net%predict(x)

  ! Model-state round-trip for inference
  call net%save_model_state("checkpoint_example_model.bin", &
       status=status, errmsg=errmsg)
  call check_status(status, errmsg)

  call build_network(restored)
  call compile_network(restored, optimiser)
  call restored%load_model_state("checkpoint_example_model.bin", &
       status=status, errmsg=errmsg)
  call check_status(status, errmsg)

  after = restored%predict(x)
  write(*,'("Model-state max prediction difference: ",ES12.5)') &
       maxval(abs(before - after))

  ! Full checkpoint round-trip and resume
  call net%save_checkpoint("checkpoint_example_training.bin", &
       status=status, errmsg=errmsg)
  call check_status(status, errmsg)
  write(*,'("Saved checkpoint at epoch=",I0,", loss=",ES12.5)') &
       net%epoch, net%loss_val

  call build_network(resumed)
  call compile_network(resumed, optimiser)
  call resumed%load_checkpoint("checkpoint_example_training.bin", &
       status=status, errmsg=errmsg)
  call check_status(status, errmsg)
  write(*,'("Loaded checkpoint at epoch=",I0,", loss=",ES12.5)') &
       resumed%epoch, resumed%loss_val

  ! num_epochs is additional epochs from the loaded epoch
  call net%train(x, y, num_epochs=5, batch_size=4, &
       shuffle_batches=.false., early_stopping=.false., verbose=-1)
  call resumed%train(x, y, num_epochs=5, batch_size=4, &
       shuffle_batches=.false., early_stopping=.false., verbose=-1)

  write(*,'("Reference final epoch=",I0,", resumed final epoch=",I0)') &
       net%epoch, resumed%epoch
  write(*,'("Max parameter difference after resume: ",ES12.5)') &
       maxval(abs(net%get_params() - resumed%get_params()))
  write(*,*) "Wrote checkpoint_example_model.bin and "// &
       "checkpoint_example_training.bin"

contains

  subroutine build_network(n)
    type(network_type), intent(out) :: n

    call n%add(input_layer_type(input_shape=[2]))
    call n%add(full_layer_type(num_inputs=2, num_outputs=8, activation="tanh"))
    call n%add(full_layer_type(num_inputs=8, num_outputs=1, activation="linear"))

  end subroutine build_network

  subroutine compile_network(n, opt)
    type(network_type), intent(inout) :: n
    class(base_optimiser_type), intent(in) :: opt

    call n%compile(optimiser=opt, loss_method="mse", &
         accuracy_method="mse", metrics=["loss"], batch_size=4, verbose=0)

  end subroutine compile_network

  subroutine make_data(x, y)
    real(real32), intent(out) :: x(:,:), y(:,:)
    integer :: i

    do i = 1, size(x,2)
       x(1,i) = 0.1_real32 * real(i, real32)
       x(2,i) = 0.05_real32 * real(i, real32) - 0.2_real32
       y(1,i) = 0.8_real32 * x(1,i) - 0.3_real32 * x(2,i) + 0.05_real32
    end do

  end subroutine make_data

  subroutine check_status(status, errmsg)
    integer, intent(in) :: status
    character(*), intent(in) :: errmsg

    if(status /= ATHENA_MODEL_OK)then
       write(0,'("checkpoint example failed: ",A)') trim(errmsg)
       stop 1
    end if

  end subroutine check_status

end program checkpoint
