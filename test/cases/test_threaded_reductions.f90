module test_threaded_reductions_case
  use coreutils, only: real32
  use athena__diffstruc_extd, only: &
       add_bias_relu, add_bias_softmax, conv2d, softmax
  use diffstruc, only: &
       array_type, array_context_type, new_context, destroy_context, &
       set_default_context, reset_default_context
  implicit none
  private
  public :: run_test_threaded_reductions
contains
  subroutine run_test_threaded_reductions()
    !! Compares the threaded sum-reduced partials with their serial paths.
    !!
    !! The conv kernel reduction changes summation order across threads, so it is
    !! compared with a relative tolerance. ReLU and softmax reductions keep the
    !! per-output order and are compared tightly.

    type :: reduction_results
       real(real32), allocatable :: conv_kernel(:)
       real(real32), allocatable :: relu_l1_mask(:), relu_l1_nomask(:)
       real(real32), allocatable :: relu_l2_mask(:), relu_l2_nomask(:)
       real(real32), allocatable :: relu_r1_mask(:), relu_r1_nomask(:)
       real(real32), allocatable :: relu_r2_mask(:), relu_r2_nomask(:)
       real(real32), allocatable :: fsoft_l1(:), fsoft_r1(:)
       real(real32), allocatable :: soft_d1(:), soft_d2(:)
    end type reduction_results

    type(reduction_results) :: serial, threaded, threaded_repeat
    logical :: success

    success = .true.

    call compute_all(1, serial)
    call compute_all(8, threaded)
    call compute_all(8, threaded_repeat)

    call compare_all(serial, threaded, success)
    call compare_all(threaded, threaded_repeat, success)
    call compare('conv kernel repeat', threaded%conv_kernel, &
         threaded_repeat%conv_kernel, 1.0e-7_real32, success)

    write(*, '(A)') '----------------------------------------'
    if(success)then
       write(*, *) 'test_threaded_reductions passed all tests'
    else
       write(0, *) 'test_threaded_reductions failed one or more tests'
       stop 1
    end if

  contains

    subroutine compute_all(nth, results)
      integer, intent(in) :: nth
      type(reduction_results), intent(out) :: results

      type(array_context_type) :: ctx

      call new_context(ctx, n_threads=nth)
      call set_default_context(ctx)

      call conv_kernel_case(ctx, results%conv_kernel)

      call relu_case(ctx, 1, [17, 48], 17, .true., &
           results%relu_l1_mask, results%relu_r1_mask)
      call relu_case(ctx, 1, [17, 48], 17, .false., &
           results%relu_l1_nomask, results%relu_r1_nomask)
      call relu_case(ctx, 2, [2, 3, 4, 48], 3, .true., &
           results%relu_l2_mask, results%relu_r2_mask)
      call relu_case(ctx, 2, [2, 3, 4, 48], 3, .false., &
           results%relu_l2_nomask, results%relu_r2_nomask)

      call fused_softmax_case(ctx, 1, [16, 48], 16, &
           results%fsoft_l1, results%fsoft_r1)

      call softmax_case(ctx, 1, [5, 9, 7], results%soft_d1)
      call softmax_case(ctx, 2, [5, 9, 7], results%soft_d2)

      call reset_default_context()
      call destroy_context(ctx)
    end subroutine compute_all

    subroutine conv_kernel_case(ctx, grad)
      type(array_context_type), intent(in) :: ctx
      real(real32), allocatable, intent(out) :: grad(:)

#ifdef __INTEL_LLVM_COMPILER
      type(array_type), pointer :: input, kernel
#else
      type(array_type) :: input, kernel
#endif
      type(array_type), pointer :: output
      real(real32), allocatable :: upstream(:,:)
      integer, dimension(2) :: stride, dilation

#ifdef __INTEL_LLVM_COMPILER
      allocate(input)
      allocate(kernel)
#endif
      input%ctx = ctx
      kernel%ctx = ctx
      call input%allocate(array_shape=[6, 5, 2, 64], &
           sample_dependent=.true., temporary=.false.)
      call kernel%allocate(array_shape=[3, 3, 2, 4, 1], &
           sample_dependent=.false., temporary=.false.)
      call fill(input%val, 1)
      call fill(kernel%val, 2)
      call input%set_requires_grad(.true.)

      stride = [1, 1]
      dilation = [1, 1]
      output => conv2d(input, kernel, stride, dilation)
      allocate(upstream(size(output%val, 1), size(output%val, 2)))
      call fill(upstream, 3)

      allocate(grad(size(kernel%val, 1)))
      call output%get_partial_right_val_sum(upstream, grad)
#ifdef __INTEL_LLVM_COMPILER
      deallocate(kernel)
      deallocate(input)
#endif
    end subroutine conv_kernel_case

    subroutine relu_case(ctx, dim, input_shape, nchan, with_mask, left, right)
      type(array_context_type), intent(in) :: ctx
      integer, intent(in) :: dim
      integer, dimension(:), intent(in) :: input_shape
      integer, intent(in) :: nchan
      logical, intent(in) :: with_mask
      real(real32), allocatable, intent(out) :: left(:), right(:)

#ifdef __INTEL_LLVM_COMPILER
      type(array_type), pointer :: input, bias
#else
      type(array_type) :: input, bias
#endif
      type(array_type), pointer :: output
      real(real32), allocatable :: upstream(:,:)

#ifdef __INTEL_LLVM_COMPILER
      allocate(input)
      allocate(bias)
#endif
      input%ctx = ctx
      bias%ctx = ctx
      call input%allocate(array_shape=input_shape, sample_dependent=.true., &
           temporary=.false.)
      call bias%allocate(array_shape=[nchan, 1], sample_dependent=.false., &
           temporary=.false.)
      call fill(input%val, 11)
      call fill(bias%val, 12)
      call input%set_requires_grad(.true.)
      call bias%set_requires_grad(.true.)

      output => add_bias_relu(input, bias, dim)
      if(.not. with_mask) deallocate(output%mask)

      allocate(upstream(size(input%val, 1), size(input%val, 2)))
      call fill(upstream, 13)

      allocate(left(size(input%val, 1)), right(nchan))
      call output%get_partial_left_val_sum(upstream, left)
      call output%get_partial_right_val_sum(upstream, right)
#ifdef __INTEL_LLVM_COMPILER
      deallocate(bias)
      deallocate(input)
#endif
    end subroutine relu_case

    subroutine fused_softmax_case(ctx, dim, input_shape, nchan, left, right)
      type(array_context_type), intent(in) :: ctx
      integer, intent(in) :: dim
      integer, dimension(:), intent(in) :: input_shape
      integer, intent(in) :: nchan
      real(real32), allocatable, intent(out) :: left(:), right(:)

#ifdef __INTEL_LLVM_COMPILER
      type(array_type), pointer :: input, bias
#else
      type(array_type) :: input, bias
#endif
      type(array_type), pointer :: output
      real(real32), allocatable :: upstream(:,:)

#ifdef __INTEL_LLVM_COMPILER
      allocate(input)
      allocate(bias)
#endif
      input%ctx = ctx
      bias%ctx = ctx
      call input%allocate(array_shape=input_shape, sample_dependent=.true., &
           temporary=.false.)
      call bias%allocate(array_shape=[nchan, 1], sample_dependent=.false., &
           temporary=.false.)
      call fill(input%val, 21)
      call fill(bias%val, 22)
      call input%set_requires_grad(.true.)

      output => add_bias_softmax(input, bias, dim)

      allocate(upstream(size(input%val, 1), size(input%val, 2)))
      call fill(upstream, 23)

      allocate(left(size(input%val, 1)), right(nchan))
      call output%get_partial_left_val_sum(upstream, left)
      call output%get_partial_right_val_sum(upstream, right)
#ifdef __INTEL_LLVM_COMPILER
      deallocate(bias)
      deallocate(input)
#endif
    end subroutine fused_softmax_case

    subroutine softmax_case(ctx, dim, input_shape, grad)
      type(array_context_type), intent(in) :: ctx
      integer, intent(in) :: dim
      integer, dimension(:), intent(in) :: input_shape
      real(real32), allocatable, intent(out) :: grad(:)

#ifdef __INTEL_LLVM_COMPILER
      type(array_type), pointer :: input
#else
      type(array_type) :: input
#endif
      type(array_type), pointer :: output
      real(real32), allocatable :: upstream(:,:)

#ifdef __INTEL_LLVM_COMPILER
      allocate(input)
#endif
      input%ctx = ctx
      call input%allocate(array_shape=input_shape, sample_dependent=.true., &
           temporary=.false.)
      call fill(input%val, 31)
      call input%set_requires_grad(.true.)

      output => softmax(input, dim)
      allocate(upstream(size(input%val, 1), size(input%val, 2)))
      call fill(upstream, 32)

      if(dim == 1)then
         allocate(grad(size(input%val, 2)))
      else
         allocate(grad(size(input%val, 1)))
      end if
      call output%get_partial_left_val_sum(upstream, grad)
#ifdef __INTEL_LLVM_COMPILER
      deallocate(input)
#endif
    end subroutine softmax_case

    subroutine fill(values, salt)
      real(real32), dimension(:,:), intent(out) :: values
      integer, intent(in) :: salt
      integer :: i, s

      do s = 1, size(values, 2)
         do i = 1, size(values, 1)
            values(i, s) = real(mod(17*i + 29*s + 7*salt, 41), real32) / &
                 41.0_real32 - 0.5_real32
         end do
      end do
    end subroutine fill

    subroutine compare_all(reference, actual, success)
      type(reduction_results), intent(in) :: reference, actual
      logical, intent(inout) :: success

      call compare('conv kernel', reference%conv_kernel, actual%conv_kernel, &
           1.0e-5_real32, success)

      call compare('relu left 1 mask', reference%relu_l1_mask, &
           actual%relu_l1_mask, 1.0e-6_real32, success)
      call compare('relu left 1 no mask', reference%relu_l1_nomask, &
           actual%relu_l1_nomask, 1.0e-6_real32, success)
      call compare('relu left 2 mask', reference%relu_l2_mask, &
           actual%relu_l2_mask, 1.0e-6_real32, success)
      call compare('relu left 2 no mask', reference%relu_l2_nomask, &
           actual%relu_l2_nomask, 1.0e-6_real32, success)

      call compare('relu right 1 mask', reference%relu_r1_mask, &
           actual%relu_r1_mask, 1.0e-6_real32, success)
      call compare('relu right 1 no mask', reference%relu_r1_nomask, &
           actual%relu_r1_nomask, 1.0e-6_real32, success)
      call compare('relu right 2 mask', reference%relu_r2_mask, &
           actual%relu_r2_mask, 1.0e-6_real32, success)
      call compare('relu right 2 no mask', reference%relu_r2_nomask, &
           actual%relu_r2_nomask, 1.0e-6_real32, success)

      call compare('fused softmax left 1', reference%fsoft_l1, &
           actual%fsoft_l1, 1.0e-6_real32, success)
      call compare('fused softmax right 1', reference%fsoft_r1, &
           actual%fsoft_r1, 1.0e-6_real32, success)

      call compare('softmax dim 1', reference%soft_d1, actual%soft_d1, &
           1.0e-6_real32, success)
      call compare('softmax dim 2', reference%soft_d2, actual%soft_d2, &
           1.0e-6_real32, success)
    end subroutine compare_all

    subroutine compare(label, reference, actual, reltol, success)
      character(len=*), intent(in) :: label
      real(real32), intent(in) :: reference(:), actual(:)
      real(real32), intent(in) :: reltol
      logical, intent(inout) :: success
      integer :: i
      real(real32) :: difference, tolerance

      if(size(reference) /= size(actual))then
         write(0, *) 'size mismatch: ', trim(label)
         success = .false.
         return
      end if
      do i = 1, size(reference)
         difference = abs(reference(i) - actual(i))
         tolerance = max(1.0e-6_real32, &
              reltol * max(abs(reference(i)), abs(actual(i))))
         if(difference > tolerance)then
            write(0, *) 'mismatch: ', trim(label), ' index ', i
            write(0, *) 'serial/threaded difference ', difference
            write(0, *) 'values ', reference(i), actual(i)
            success = .false.
            return
         end if
      end do
    end subroutine compare

  end subroutine run_test_threaded_reductions
end module test_threaded_reductions_case
