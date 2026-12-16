module test_optimiser_case
  use coreutils, only: real32
  use athena__optimiser
  use athena__regulariser
  use athena__learning_rate_decay
  implicit none
  private
  public :: run_test_optimiser
contains
  subroutine run_test_optimiser()
    class(base_optimiser_type), allocatable :: optimiser_var


    integer, parameter :: num_params = 10
    real, dimension(num_params) :: param = 0.E0
    real, dimension(num_params) :: gradient = 0.E0

    logical :: success = .true.


!-------------------------------------------------------------------------------
! test empty base optimiser_var
!-------------------------------------------------------------------------------
    allocate(optimiser_var, source=base_optimiser_type())


!-------------------------------------------------------------------------------
! test base optimiser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=base_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         lr_decay = base_lr_decay_type(), &
         regulariser=l1_regulariser_type() &
    ))
    select type(optimiser_var)
    type is (base_optimiser_type)
       write(*,*) "base_optimiser_type"
    class default
       write(0,*) "Failed to allocate base optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test sgd optimiser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=sgd_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         momentum = 0.9, &
         nesterov = .true., &
         lr_decay = base_lr_decay_type(), &
         regulariser=l1_regulariser_type() &
    ))
    select type(optimiser_var)
    type is (sgd_optimiser_type)
       write(*,*) "sgd_optimiser_type"
    class default
       write(0,*) "Failed to allocate sgd optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test rmsprop optimiser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=rmsprop_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         beta = 0.9, &
         epsilon = 1e-8, &
         lr_decay = base_lr_decay_type(), &
         regulariser=l1_regulariser_type() &
    ))
    select type(optimiser_var)
    type is (rmsprop_optimiser_type)
       write(*,*) "rmsprop_optimiser_type"
    class default
       write(0,*) "Failed to allocate rmsprop optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test adagrad optimiser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=adagrad_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         epsilon = 1e-8, &
         lr_decay = base_lr_decay_type(), &
         regulariser=l1_regulariser_type() &
    ))
    select type(optimiser_var)
    type is (adagrad_optimiser_type)
       write(*,*) "adagrad_optimiser_type"
    class default
       write(0,*) "Failed to allocate adagrad optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test adam optimiser with l1 regulariser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=adam_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         beta1 = 0.9, &
         beta2 = 0.999, &
         epsilon = 1e-8, &
         lr_decay = base_lr_decay_type(), &
         regulariser=l1_regulariser_type() &
    ))
    select type(optimiser_var)
    type is (adam_optimiser_type)
       write(*,*) "adam_optimiser_type"
    class default
       write(0,*) "Failed to allocate adam optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test adam optimiser with l2 regulariser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=adam_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         beta1 = 0.9, &
         beta2 = 0.999, &
         epsilon = 1e-8, &
         lr_decay = base_lr_decay_type(), &
         regulariser=l2_regulariser_type() &
    ))
    select type(optimiser_var)
    type is (adam_optimiser_type)
       write(*,*) "adam_optimiser_type"
    class default
       write(0,*) "Failed to allocate adam optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test adam optimiser with l2 decoupled regulariser
!-------------------------------------------------------------------------------
    deallocate(optimiser_var)
    allocate(optimiser_var, source=adam_optimiser_type( &
         learning_rate = 0.1, &
         num_params = num_params, &
         beta1 = 0.9, &
         beta2 = 0.999, &
         epsilon = 1e-8, &
         lr_decay = base_lr_decay_type(), &
         regulariser=l2_regulariser_type(decoupled=.false.) &
    ))
    select type(optimiser_var)
    type is (adam_optimiser_type)
       write(*,*) "adam_optimiser_type"
    class default
       write(0,*) "Failed to allocate adam optimiser"
       success = .false.
    end select
    call optimiser_var%minimise(param, gradient)


!-------------------------------------------------------------------------------
! test segment offsets (network%update applies optimiser state in slices)
!-------------------------------------------------------------------------------
    block
      class(base_optimiser_type), allocatable :: opt_full, opt_seg
      real, dimension(num_params) :: p_full, p_seg, g_full, g_seg
      integer :: i

      do i = 1, num_params
         p_full(i) = 0.1_real32 * real(i, real32)
         g_full(i) = 0.01_real32 * real(i, real32)
      end do
      p_seg = p_full
      g_seg = g_full

      allocate(opt_full, source=sgd_optimiser_type( &
           learning_rate = 0.1_real32, num_params = num_params, &
           momentum = 0.9_real32, nesterov = .true. &
      ))
      allocate(opt_seg, source=sgd_optimiser_type( &
           learning_rate = 0.1_real32, num_params = num_params, &
           momentum = 0.9_real32, nesterov = .true. &
      ))
      call opt_full%minimise(p_full, g_full)
      call opt_seg%minimise(p_seg(1:4), g_seg(1:4), offset=0)
      call opt_seg%minimise(p_seg(5:10), g_seg(5:10), offset=4)
      if(any(abs(p_full - p_seg) .gt. 1.E-6_real32))then
         write(0,*) "SGD offset update does not match the full update"
         success = .false.
      end if
      deallocate(opt_full, opt_seg)

      p_seg = 0.1_real32 * real([(i, i=1,num_params)], real32)
      g_seg = 0.01_real32 * real([(i, i=1,num_params)], real32)
      p_full = p_seg
      g_full = g_seg
      allocate(opt_full, source=adam_optimiser_type( &
           learning_rate = 0.1_real32, num_params = num_params &
      ))
      allocate(opt_seg, source=adam_optimiser_type( &
           learning_rate = 0.1_real32, num_params = num_params &
      ))
      opt_full%iter = 1
      opt_seg%iter = 1
      call opt_full%minimise(p_full, g_full)
      call opt_seg%minimise(p_seg(1:4), g_seg(1:4), offset=0)
      call opt_seg%minimise(p_seg(5:10), g_seg(5:10), offset=4)
      if(any(abs(p_full - p_seg) .gt. 1.E-6_real32))then
         write(0,*) "Adam offset update does not match the full update"
         success = .false.
      end if
      deallocate(opt_full, opt_seg)
    end block


!-------------------------------------------------------------------------------
! check for any failed tests
!-------------------------------------------------------------------------------
    write(*,*) "----------------------------------------"
    if(success)then
       write(*,*) 'test_optimiser passed all tests'
    else
       write(0,*) 'test_optimiser failed one or more tests'
       stop 1
    end if


  end subroutine run_test_optimiser
end module test_optimiser_case
