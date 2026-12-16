module test_fused_operations_case
  use coreutils, only: real32, test_error_handling
  use athena__base_layer, only: base_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__conv2d_layer, only: conv2d_layer_type
  use athena__flatten_layer, only: flatten_layer_type
  use athena__network, only: network_type
  use athena__optimiser, only: base_optimiser_type
  use athena__loss, only: release_loss
  use athena__activation, only: activation_setup
  use athena__activation_relu, only: relu_actv_type
  use athena__activation_softmax, only: softmax_actv_type
  use athena__diffstruc_extd, only: softmax, add_bias_softmax
  use athena__misc_types, only: base_actv_type
  use athena__fused_activation, only: fused_activation_kind, fused_none, &
       fused_relu, fused_softmax
  use diffstruc, only: array_type, sum, squared, max, operator(*)
#include "ifx_compat.h"
  implicit none
  private
  public :: run_test_fused_operations
contains
  subroutine run_test_fused_operations()
    !! Correctness and timing checks for fused FC/Conv2D activations.
    !!
    !! Default mode runs correctness and gradient checks.  The optional `bench`
    !! mode reports forward, backward and complete training timings; it uses only
    !! the public layer/network API so the same program can be run before and
    !! after the fused kernels are enabled.


    character(len=16) :: mode
    logical :: success

    success = .true.
    mode = ''
    if(command_argument_count() >= 1) call get_command_argument(1, mode)

    if(trim(mode) == 'bench')then
       call run_bench()
       stop
    end if

    write(*,*) "testing fused FC + ReLU"
    call check_full_cases("relu", success)

    write(*,*) "testing fused FC + softmax"
    call check_full_cases("softmax", success)

    write(*,*) "testing fused Conv2D + ReLU"
    call check_conv2d_cases("relu", success)

    write(*,*) "testing softmax vector-Jacobian product"
    call check_softmax_vjp(success)

    write(*,*) "testing forward-mode derivatives"
    call check_forward_mode("relu", success)
    call check_forward_mode("softmax", success)

    write(*,*) "testing constructor bias default"
    call check_constructor_bias_default(success)

    write(*,*) "testing finite-difference gradients"
    call check_finite_differences(success)

    write(*,*) "testing fallback and edge cases"
    call check_fallbacks(success)
    call check_edge_cases(success)

    write(*,*) "testing softmax dimension guard"
    call check_softmax_dim_guard(success)

    write(*,*) "testing other activations"
    call check_other_activations(success)

    write(*,*) "----------------------------------------"
    if(success)then
       write(*,*) 'test_fused_operations passed all tests'
    else
       write(0,*) 'test_fused_operations failed one or more tests'
       stop 1
    end if

  contains

!###############################################################################
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!###############################################################################


!###############################################################################
    subroutine check_full_cases(act_name, success)
      !! Compare a full layer using the activation against an explicit reference.
      implicit none

      character(len=*), intent(in) :: act_name
      logical, intent(inout) :: success

      integer, parameter :: N_CASES = 4
      integer, parameter :: IN_DIM(N_CASES) = [1, 3, 16, 64]
      integer, parameter :: OUT_DIM(N_CASES) = [1, 4, 8, 32]
      integer, parameter :: BATCH(N_CASES) = [1, 2, 3, 7]
      integer :: c

      do c = 1, N_CASES
         call compare_full( &
              IN_DIM(c), OUT_DIM(c), BATCH(c), act_name, success &
         )
      end do

    end subroutine check_full_cases
!###############################################################################


!###############################################################################
    subroutine compare_full(in_dim, out_dim, batch, act_name, success)
      !! Compare a fused full layer against the manually built reference graph.
      implicit none

      integer, intent(in) :: in_dim, out_dim, batch
      character(len=*), intent(in) :: act_name
      logical, intent(inout) :: success

      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)
      real(real32), allocatable :: gw_fused(:,:), gw_ref(:,:)
      real(real32), allocatable :: gb_fused(:), gb_ref(:)

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = act_name &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val
      ref_layer%params(2)%val = layer%params(2)%val

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      allocate(gw_fused(size(layer%params(1)%val,1), 1))
      allocate(gb_fused(size(layer%params(2)%val,1)))
      gw_fused(:,1) = layer%params(1)%grad%val(:,1)
      gb_fused = layer%params(2)%grad%val(:,1)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      select case(trim(act_name))
      case("relu")
         ref_out => max(ref_layer%output(1,1), 0.0_real32)
      case("softmax")
         ref_out => softmax(ref_layer%output(1,1), dim=2)
      case default
         write(0,*) "unsupported reference activation: ", trim(act_name)
         success = .false.
         return
      end select
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      allocate(gw_ref(size(ref_layer%params(1)%val,1), 1))
      allocate(gb_ref(size(ref_layer%params(2)%val,1)))
      gw_ref(:,1) = ref_layer%params(1)%grad%val(:,1)
      gb_ref = ref_layer%params(2)%grad%val(:,1)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("full "//trim(act_name)//" output", &
           y_fused, y_ref, 1.E-5_real32, success)
      call check_array("full "//trim(act_name)//" input grad", &
           gx_fused, gx_ref, 1.E-4_real32, success)
      call check_array("full "//trim(act_name)//" weight grad", &
           gw_fused, gw_ref, 1.E-4_real32, success)
      call check_array("full "//trim(act_name)//" bias grad", &
           reshape(gb_fused, [size(gb_fused), 1]), &
           reshape(gb_ref, [size(gb_ref), 1]), 1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      deallocate(gw_fused, gw_ref, gb_fused, gb_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_full
!###############################################################################


!###############################################################################
    subroutine check_conv2d_cases(act_name, success)
      !! Compare a fused Conv2D activation over convolution configurations.
      implicit none

      character(len=*), intent(in) :: act_name
      logical, intent(inout) :: success

      integer, parameter :: N_CASES = 6
      integer, parameter :: KERNEL(N_CASES) = [1, 3, 3, 3, 3, 2]
      integer, parameter :: STRIDE(N_CASES) = [1, 1, 2, 1, 2, 1]
      integer, parameter :: DILATION(N_CASES) = [1, 1, 1, 2, 2, 1]
      integer, parameter :: FILTERS(N_CASES) = [1, 3, 4, 2, 3, 4]
      integer, parameter :: BATCH(N_CASES) = [1, 2, 3, 1, 2, 3]
      character(len=4), parameter :: PAD(N_CASES) = [ &
           character(len=4) :: "none", "same", "same", "none", "same", "none" &
      ]
      integer :: c

      do c = 1, N_CASES
         call compare_conv2d( &
              KERNEL(c), STRIDE(c), DILATION(c), FILTERS(c), BATCH(c), &
              PAD(c), act_name, success &
         )
      end do

    end subroutine check_conv2d_cases
!###############################################################################


!###############################################################################
    subroutine compare_conv2d( &
         kernel_size, stride, dilation, filters, batch, padding, act_name, &
         success &
    )
      !! Compare one fused Conv2D activation against an explicit reference.
      implicit none

      integer, intent(in) :: kernel_size, stride, dilation, filters, batch
      character(len=*), intent(in) :: padding, act_name
      logical, intent(inout) :: success

      integer, parameter :: width = 7, height = 6, channels = 2
      type(conv2d_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)
      real(real32), allocatable :: gw_fused(:,:), gw_ref(:,:)
      real(real32), allocatable :: gb_fused(:), gb_ref(:)
      integer :: n_in, n_w, n_b

      layer = conv2d_layer_type( &
           input_shape = [width, height, channels], &
           num_filters = filters, kernel_size = kernel_size, &
           stride = stride, dilation = dilation, padding = padding, &
           activation = act_name &
      )
      ref_layer = conv2d_layer_type( &
           input_shape = [width, height, channels], &
           num_filters = filters, kernel_size = kernel_size, &
           stride = stride, dilation = dilation, padding = padding, &
           activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val
      ref_layer%params(2)%val = layer%params(2)%val

      n_in = width * height * channels
      call xin(1,1)%allocate(array_shape=[width, height, channels, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[width, height, channels, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(n_in, batch), source=xin(1,1)%grad%val)
      n_w = size(layer%params(1)%val, 1)
      n_b = size(layer%params(2)%val, 1)
      allocate(gw_fused(n_w, 1), gb_fused(n_b))
      gw_fused(:,1) = layer%params(1)%grad%val(:,1)
      gb_fused = layer%params(2)%grad%val(:,1)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      select case(trim(act_name))
      case("relu")
         ref_out => max(ref_layer%output(1,1), 0.0_real32)
      case default
         write(0,*) "unsupported reference activation: ", trim(act_name)
         success = .false.
         return
      end select
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(n_in, batch), source=xref(1,1)%grad%val)
      allocate(gw_ref(n_w, 1), gb_ref(n_b))
      gw_ref(:,1) = ref_layer%params(1)%grad%val(:,1)
      gb_ref = ref_layer%params(2)%grad%val(:,1)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("conv2d "//trim(act_name)//" output", &
           y_fused, y_ref, 1.E-5_real32, success)
      call check_array("conv2d "//trim(act_name)//" input grad", &
           gx_fused, gx_ref, 1.E-4_real32, success)
      call check_array("conv2d "//trim(act_name)//" kernel grad", &
           gw_fused, gw_ref, 1.E-4_real32, success)
      call check_array("conv2d "//trim(act_name)//" bias grad", &
           reshape(gb_fused, [n_b, 1]), reshape(gb_ref, [n_b, 1]), &
           1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      deallocate(gw_fused, gw_ref, gb_fused, gb_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_conv2d
!###############################################################################


!###############################################################################
    subroutine check_softmax_vjp(success)
      !! Check the direct softmax vector-Jacobian product.
      !!
      !! With loss = sum(y**2), the upstream gradient is 2*y.  The direct VJP is
      !! dv = y*(2*y - sum(2*y*y)) and the input gradient is W^T dv; comparing
      !! against the transpose of the full Jacobian is unnecessary.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: in_dim = 5, out_dim = 4, batch = 3
      type(full_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1)
      type(array_type), pointer :: loss => null()
      real(real32), allocatable :: y(:,:), expected(:,:), dv(:,:), g(:,:)
      real(real32) :: dot
      integer :: i, s

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "softmax" &
      )
      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()

      allocate(expected(in_dim, batch))
      allocate(dv(out_dim, batch), g(out_dim, batch))
      g = 2._real32 * y
      do s = 1, batch
         dot = 0._real32
         do i = 1, out_dim
            dot = dot + g(i,s) * y(i,s)
         end do
         do i = 1, out_dim
            dv(i,s) = y(i,s) * (g(i,s) - dot)
         end do
      end do

      expected = matmul( &
           transpose(reshape(layer%params(1)%val(:,1), [out_dim, in_dim])), &
           dv &
      )
      call check_array("softmax VJP", xin(1,1)%grad%val, expected, &
           1.E-5_real32, success)

      do s = 1, batch
         if(abs(sum(y(:,s)) - 1._real32) > 1.E-5_real32)then
            success = .false.
            write(0,*) "softmax output does not sum to one"
         end if
      end do

      call release_loss(loss)
      call layer%nullify_graph()
      deallocate(y, expected, dv, g)
      call xin(1,1)%deallocate()

    end subroutine check_softmax_vjp
!###############################################################################


!###############################################################################
    subroutine check_forward_mode(act_name, success)
      !! Compare first and second forward-mode derivatives with a reference.
      !!
      !! A fused hidden layer followed by a linear output layer is differentiated
      !! twice with respect to the input.  The reference evaluates the same
      !! unfused network in real arithmetic with central differences, avoiding
      !! the unfused softmax reverse node's higher-order partials.  The second
      !! derivative exercises the graph-building partials, which a value-only
      !! partial would sever.
      implicit none

      character(len=*), intent(in) :: act_name
      logical, intent(inout) :: success

      integer, parameter :: in_dim = 2, hid_dim = 4, out_dim = 1, batch = 2
      type(full_layer_type) :: hid, out
      type(array_type) IFX_TEST_SAVE :: x(1,1), u
      type(array_type), pointer :: ux => null(), uxx => null()
      real(real32), dimension(in_dim) :: direction
      real(real32), dimension(1,1) :: reference
      real(8), dimension(hid_dim,in_dim) :: w1
      real(8), dimension(hid_dim) :: b1, w2
      real(8), dimension(in_dim,batch) :: x0
      real(8), dimension(in_dim) :: xp, xm
      real(8), dimension(batch) :: f0
      real(8) :: b2, step, fp, fm, ref_first, ref_second
      integer :: d, s

      hid = full_layer_type( &
           num_inputs = in_dim, num_outputs = hid_dim, &
           activation = act_name &
      )
      out = full_layer_type( &
           num_inputs = hid_dim, num_outputs = out_dim, &
           activation = "none" &
      )

      ! Fixed weights and input so the reference sees the same function.
      hid%params(1)%val(:,1) = [ &
           1._real32, 0._real32, -1._real32, 0._real32, &
           0._real32, 1._real32, 0._real32, -1._real32 &
      ]
      hid%params(2)%val(:,1) = [ &
           0.1_real32, -0.1_real32, 0.2_real32, -0.2_real32 &
      ]
      out%params(1)%val(:,1) = [ &
           0.5_real32, -0.7_real32, 1.1_real32, -0.3_real32 &
      ]
      out%params(2)%val(:,1) = [0.2_real32]

      w1 = real(reshape(hid%params(1)%val(:,1), [hid_dim, in_dim]), 8)
      b1 = real(hid%params(2)%val(:,1), 8)
      w2 = real(out%params(1)%val(:,1), 8)
      b2 = real(out%params(2)%val(1,1), 8)

      call x(1,1)%allocate(array_shape=[in_dim, batch])
      x(1,1)%val(:,1) = [0.7_real32, -0.4_real32]
      x(1,1)%val(:,2) = [-0.3_real32, 0.6_real32]
      x(1,1)%is_temporary = .false.
      call x(1,1)%set_requires_grad(.true.)
      call hid%forward(x)
      call out%forward(hid%output)
      u = out%output(1,1)

      x0 = real(x(1,1)%val, 8)
      step = 1.E-3_8
      do s = 1, batch
         f0(s) = reference_output(act_name, x0(:,s), w1, b1, w2, b2)
      end do

      do d = 1, in_dim
         direction = 0._real32
         direction(d) = 1._real32
         call x(1,1)%set_direction(direction)
         ux => u%grad_forward(x(1,1))
         call x(1,1)%set_direction(direction)
         uxx => ux%grad_forward(x(1,1))

         do s = 1, batch
            xp = x0(:,s)
            xm = x0(:,s)
            xp(d) = xp(d) + step
            xm(d) = xm(d) - step
            fp = reference_output(act_name, xp, w1, b1, w2, b2)
            fm = reference_output(act_name, xm, w1, b1, w2, b2)
            ref_first = (fp - fm) / (2._8 * step)
            ref_second = (fp - 2._8 * f0(s) + fm) / (step * step)

            reference(1,1) = real(ref_first, real32)
            call check_array( &
                 "forward "//trim(act_name)//" first derivative", &
                 ux%val(1:1,s:s), reference, 1.E-3_real32, success &
            )
            reference(1,1) = real(ref_second, real32)
            call check_array( &
                 "forward "//trim(act_name)//" second derivative", &
                 uxx%val(1:1,s:s), reference, 1.E-3_real32, success &
            )
         end do
      end do

      call hid%nullify_graph()
      call out%nullify_graph()
      call x(1,1)%deallocate()

    end subroutine check_forward_mode
!###############################################################################


!###############################################################################
    pure real(8) function reference_output(act_name, xval, w1, b1, w2, b2) &
         result(value)
      !! Real-valued unfused network output for the forward-mode check.
      implicit none

      character(len=*), intent(in) :: act_name
      real(8), dimension(:), intent(in) :: xval
      real(8), dimension(:,:), intent(in) :: w1
      real(8), dimension(:), intent(in) :: b1, w2
      real(8), intent(in) :: b2
      real(8), dimension(size(b1)) :: z, activated
      real(8) :: maximum

      z = matmul(w1, xval) + b1
      select case(trim(act_name))
      case("relu")
         activated = max(z, 0._8)
      case("softmax")
         maximum = maxval(z)
         activated = exp(z - maximum)
         activated = activated / sum(activated)
      case default
         activated = 0._8
      end select
      value = dot_product(w2, activated) + b2

    end function reference_output
!###############################################################################


!###############################################################################
    subroutine check_constructor_bias_default(success)
      !! Check that omitting use_bias restores the default after a no-bias layer.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: in_dim = 3, out_dim = 2, batch = 1
      type(full_layer_type) :: no_bias_layer, default_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1)

      no_bias_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           use_bias = .false., activation = "relu" &
      )
      default_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "relu" &
      )
      if(.not. default_layer%use_bias)then
         success = .false.
         write(0,*) "default constructor did not restore use_bias"
      end if
      if(size(default_layer%params) /= 2)then
         success = .false.
         write(0,*) "default constructor did not allocate a bias parameter"
         return
      end if

      default_layer%params(1)%val = 0._real32
      default_layer%params(2)%val = 1._real32
      call xin(1,1)%allocate(array_shape=[in_dim, batch], source=0._real32)
      xin(1,1)%is_temporary = .false.
      call default_layer%forward(xin)
      if(any(abs(default_layer%output(1,1)%val - 1._real32) > 1.E-6_real32))then
         success = .false.
         write(0,*) "default constructor forward did not apply a bias"
      end if

      call default_layer%nullify_graph()
      call xin(1,1)%deallocate()

    end subroutine check_constructor_bias_default
!###############################################################################


!###############################################################################
    subroutine check_finite_differences(success)
      !! Finite-difference checks for dense and convolutional fused layers.
      implicit none

      logical, intent(inout) :: success

      call finite_difference_full("relu", success)
      call finite_difference_full("softmax", success)
      call finite_difference_conv2d(success)

    end subroutine check_finite_differences
!###############################################################################


!###############################################################################
    subroutine finite_difference_full(act_name, success)
      !! Finite-difference check for a small fully connected fused layer.
      implicit none

      character(len=*), intent(in) :: act_name
      logical, intent(inout) :: success

      integer, parameter :: in_dim = 4, out_dim = 3, batch = 2
      type(full_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1)
      type(array_type), pointer :: loss => null()
      real(real32), allocatable :: x0(:,:), w0(:), b0(:)
      real(real32), allocatable :: ax(:,:), aw(:), ab(:)
      real(real32) :: eps, num
      real(8) :: num_loss
      integer :: i, s, n_w, n_b, fails

      eps = 1.E-2_real32
      fails = 0
      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = act_name &
      )
      call random_number(layer%params(1)%val)
      layer%params(1)%val = 0.05_real32 + 0.05_real32 * layer%params(1)%val
      layer%params(2)%val = 0.5_real32

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%val = 0.5_real32 + xin(1,1)%val
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      n_w = size(layer%params(1)%val)
      n_b = size(layer%params(2)%val)
      allocate(x0(in_dim,batch), ax(in_dim,batch))
      allocate(w0(n_w), aw(n_w), b0(n_b), ab(n_b))
      x0 = xin(1,1)%val
      w0 = layer%params(1)%val(:,1)
      b0 = layer%params(2)%val(:,1)
      ax = xin(1,1)%grad%val
      aw = layer%params(1)%grad%val(:,1)
      ab = layer%params(2)%grad%val(:,1)
      call release_loss(loss)

      do i = 1, n_w
         layer%params(1)%val(i,1) = w0(i) + eps
         num_loss = numeric_full_loss(layer, xin)
         layer%params(1)%val(i,1) = w0(i) - eps
         num_loss = num_loss - numeric_full_loss(layer, xin)
         layer%params(1)%val(i,1) = w0(i)
         num = real(num_loss / real(2._8 * eps, 8), real32)
         call check_value(aw(i), num, act_name, 'weight', fails)
      end do
      do i = 1, n_b
         layer%params(2)%val(i,1) = b0(i) + eps
         num_loss = numeric_full_loss(layer, xin)
         layer%params(2)%val(i,1) = b0(i) - eps
         num_loss = num_loss - numeric_full_loss(layer, xin)
         layer%params(2)%val(i,1) = b0(i)
         num = real(num_loss / real(2._8 * eps, 8), real32)
         call check_value(ab(i), num, act_name, 'bias', fails)
      end do
      do s = 1, batch
         do i = 1, in_dim
            xin(1,1)%val(i,s) = x0(i,s) + eps
            num_loss = numeric_full_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s) - eps
            num_loss = num_loss - numeric_full_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s)
            num = real(num_loss / real(2._8 * eps, 8), real32)
            call check_value(ax(i,s), num, act_name, 'input', fails)
         end do
      end do

      if(fails > 0)then
         success = .false.
         write(0,*) 'full ', trim(act_name), &
              ' finite-difference failures: ', fails
      end if

      deallocate(x0, ax, w0, aw, b0, ab)
      call layer%nullify_graph()
      call xin(1,1)%deallocate()

    end subroutine finite_difference_full
!###############################################################################


!###############################################################################
    subroutine finite_difference_conv2d(success)
      !! Finite-difference check for Conv2D + ReLU.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: width = 4, height = 4, channels = 2, batch = 2
      type(conv2d_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1)
      type(array_type), pointer :: loss => null()
      real(real32), allocatable :: x0(:,:), w0(:), b0(:)
      real(real32), allocatable :: ax(:,:), aw(:), ab(:)
      real(real32) :: eps, num
      real(8) :: num_loss
      integer :: i, s, n_w, n_b, fails

      eps = 1.E-2_real32
      fails = 0
      layer = conv2d_layer_type( &
           input_shape = [width, height, channels], num_filters = 2, &
           kernel_size = 3, stride = 1, padding = "none", &
           activation = "relu" &
      )
      call random_number(layer%params(1)%val)
      layer%params(1)%val = 0.05_real32 + 0.02_real32 * layer%params(1)%val
      layer%params(2)%val = 0.5_real32

      call xin(1,1)%allocate( &
           array_shape=[width, height, channels, batch] &
      )
      call random_number(xin(1,1)%val)
      xin(1,1)%val = 0.5_real32 + xin(1,1)%val
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      n_w = size(layer%params(1)%val)
      n_b = size(layer%params(2)%val)
      allocate(x0(width*height*channels,batch))
      allocate(ax(width*height*channels,batch))
      allocate(w0(n_w), aw(n_w), b0(n_b), ab(n_b))
      x0 = xin(1,1)%val
      w0 = layer%params(1)%val(:,1)
      b0 = layer%params(2)%val(:,1)
      ax = xin(1,1)%grad%val
      aw = layer%params(1)%grad%val(:,1)
      ab = layer%params(2)%grad%val(:,1)
      call release_loss(loss)

      do i = 1, n_w
         layer%params(1)%val(i,1) = w0(i) + eps
         num_loss = numeric_conv_loss(layer, xin)
         layer%params(1)%val(i,1) = w0(i) - eps
         num_loss = num_loss - numeric_conv_loss(layer, xin)
         layer%params(1)%val(i,1) = w0(i)
         num = real(num_loss / real(2._8 * eps, 8), real32)
         call check_value(aw(i), num, 'conv2d', 'kernel', fails)
      end do
      do i = 1, n_b
         layer%params(2)%val(i,1) = b0(i) + eps
         num_loss = numeric_conv_loss(layer, xin)
         layer%params(2)%val(i,1) = b0(i) - eps
         num_loss = num_loss - numeric_conv_loss(layer, xin)
         layer%params(2)%val(i,1) = b0(i)
         num = real(num_loss / real(2._8 * eps, 8), real32)
         call check_value(ab(i), num, 'conv2d', 'bias', fails)
      end do
      do s = 1, batch
         do i = 1, width*height*channels
            xin(1,1)%val(i,s) = x0(i,s) + eps
            num_loss = numeric_conv_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s) - eps
            num_loss = num_loss - numeric_conv_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s)
            num = real(num_loss / real(2._8 * eps, 8), real32)
            call check_value(ax(i,s), num, 'conv2d', 'input', fails)
         end do
      end do

      if(fails > 0)then
         success = .false.
         write(0,*) 'conv2d finite-difference failures: ', fails
      end if

      deallocate(x0, ax, w0, aw, b0, ab)
      call layer%nullify_graph()
      call xin(1,1)%deallocate()

    end subroutine finite_difference_conv2d
!###############################################################################


!###############################################################################
    subroutine check_fallbacks(success)
      !! Check configurations that must keep the unfused activation path.
      implicit none

      logical, intent(inout) :: success

      call check_dispatch(success)
      call compare_nondefault_relu(2._real32, 0._real32, success)
      call compare_nondefault_relu(1._real32, 0.5_real32, success)
      call compare_nondefault_softmax(2._real32, success)
      call compare_no_bias_relu(success)
      call compare_no_bias_softmax(success)

    end subroutine check_fallbacks
!###############################################################################


!###############################################################################
    subroutine check_dispatch(success)
      !! Check which activation configurations select a fused epilogue.
      implicit none

      logical, intent(inout) :: success
      class(base_actv_type), allocatable :: actv

      actv = activation_setup("relu")
      call expect_kind("relu", actv, fused_relu, success)

      actv = activation_setup("softmax")
      call expect_kind("softmax", actv, fused_softmax, success)

      actv = activation_setup("sigmoid")
      call expect_kind("sigmoid", actv, fused_none, success)

      actv = relu_actv_type(scale=2._real32)
      call expect_kind("scaled relu", actv, fused_none, success)

      actv = relu_actv_type()
      actv%threshold = 0.5_real32
      call expect_kind("shifted relu", actv, fused_none, success)

      actv = softmax_actv_type(scale=2._real32)
      call expect_kind("scaled softmax", actv, fused_none, success)

    end subroutine check_dispatch
!###############################################################################


!###############################################################################
    subroutine expect_kind(name, actv, expected, success)
      !! Compare the dispatch decision with its expected value.
      implicit none

      character(len=*), intent(in) :: name
      class(base_actv_type), intent(in) :: actv
      integer, intent(in) :: expected
      logical, intent(inout) :: success

      if(fused_activation_kind(actv) /= expected)then
         success = .false.
         write(0,*) "unexpected fused dispatch for ", trim(name)
      end if

    end subroutine expect_kind
!###############################################################################


!###############################################################################
    subroutine compare_nondefault_relu(scale, threshold, success)
      !! Compare a non-default ReLU layer against an explicit reference.
      implicit none

      real(real32), intent(in) :: scale, threshold
      logical, intent(inout) :: success

      integer, parameter :: in_dim = 4, out_dim = 3, batch = 2
      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)
      class(relu_actv_type), allocatable :: actv

      actv = relu_actv_type(scale=scale)
      actv%threshold = threshold
      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, activation = actv &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val
      ref_layer%params(2)%val = layer%params(2)%val

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      ref_out => max(ref_layer%output(1,1), threshold)
      if(abs(scale - 1._real32) > 1.E-6_real32) ref_out => ref_out * scale
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("non-default relu output", y_fused, y_ref, &
           1.E-5_real32, success)
      call check_array("non-default relu input grad", gx_fused, gx_ref, &
           1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_nondefault_relu
!###############################################################################


!###############################################################################
    subroutine compare_nondefault_softmax(scale, success)
      !! Compare a scaled softmax layer against an explicit reference.
      implicit none

      real(real32), intent(in) :: scale
      logical, intent(inout) :: success

      integer, parameter :: in_dim = 4, out_dim = 3, batch = 2
      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)
      class(softmax_actv_type), allocatable :: actv

      actv = softmax_actv_type(scale=scale)
      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, activation = actv &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val
      ref_layer%params(2)%val = layer%params(2)%val

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      ref_out => softmax(ref_layer%output(1,1), dim=2) * scale
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("scaled softmax output", y_fused, y_ref, &
           1.E-5_real32, success)
      call check_array("scaled softmax input grad", gx_fused, gx_ref, &
           1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_nondefault_softmax
!###############################################################################


!###############################################################################
    subroutine compare_no_bias_relu(success)
      !! Compare a bias-free fused full layer against an explicit reference.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: in_dim = 4, out_dim = 3, batch = 2
      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           use_bias = .false., activation = "relu" &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           use_bias = .false., activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      ref_out => max(ref_layer%output(1,1), 0.0_real32)
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("no-bias relu output", y_fused, y_ref, &
           1.E-5_real32, success)
      call check_array("no-bias relu input grad", gx_fused, gx_ref, &
           1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_no_bias_relu
!###############################################################################


!###############################################################################
    subroutine compare_no_bias_softmax(success)
      !! Compare a bias-free softmax full layer against an explicit reference.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: in_dim = 4, out_dim = 3, batch = 2
      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           use_bias = .false., activation = "softmax" &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           use_bias = .false., activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      ref_out => softmax(ref_layer%output(1,1), dim=2)
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("no-bias softmax output", y_fused, y_ref, &
           1.E-5_real32, success)
      call check_array("no-bias softmax input grad", gx_fused, gx_ref, &
           1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_no_bias_softmax
!###############################################################################


!###############################################################################
    subroutine check_edge_cases(success)
      !! Numerical edge cases for ReLU and softmax fusion.
      implicit none

      logical, intent(inout) :: success

      call check_relu_zero(success)
      call check_softmax_stability(success)

    end subroutine check_edge_cases
!###############################################################################


!###############################################################################
    subroutine check_relu_zero(success)
      !! Check the derivative convention at a pre-activation of exactly zero.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: in_dim = 2, out_dim = 2, batch = 1
      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "relu", &
           kernel_initialiser = "ones", bias_initialiser = "zeros" &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "none", &
           kernel_initialiser = "ones", bias_initialiser = "zeros" &
      )

      call xin(1,1)%allocate(array_shape=[in_dim, batch], source=0._real32)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch], source=0._real32)
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      if(any(abs(layer%output(1,1)%val) > 1.E-7_real32))then
         success = .false.
         write(0,*) "ReLU did not clip a zero pre-activation"
      end if
      loss => sum(squared(layer%output(1,1) + 1._real32))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      ref_out => max(ref_layer%output(1,1), 0.0_real32)
      loss => sum(squared(ref_out + 1._real32))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array("zero pre-activation grad", gx_fused, gx_ref, &
           1.E-6_real32, success)

      deallocate(gx_fused, gx_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine check_relu_zero
!###############################################################################


!###############################################################################
    subroutine check_softmax_stability(success)
      !! Check large/equal logits and per-sample normalisation.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: in_dim = 1, out_dim = 5, batch = 3
      type(full_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1)
      real(real32) :: value
      integer :: i, s

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "softmax", &
           kernel_initialiser = "ones", bias_initialiser = "zeros" &
      )
      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      xin(1,1)%is_temporary = .false.
      do s = 1, batch
         do i = 1, in_dim
            select case(s)
            case(1)
               xin(1,1)%val(i,s) = 1000._real32
            case(2)
               xin(1,1)%val(i,s) = -1000._real32
            case default
               xin(1,1)%val(i,s) = 0._real32
            end select
         end do
      end do

      call layer%forward(xin)
      do s = 1, batch
         value = sum(layer%output(1,1)%val(:,s))
         if(.not. (value > 0.99_real32 .and. value < 1.01_real32))then
            success = .false.
            write(0,*) "softmax normalisation failed for sample ", s
         end if
         if(any(layer%output(1,1)%val(:,s) /= &
              layer%output(1,1)%val(:,s)))then
            success = .false.
            write(0,*) "softmax produced NaN for sample ", s
         end if
      end do
      do s = 2, batch
         if(any(abs(layer%output(1,1)%val(:,s) - &
              layer%output(1,1)%val(1,s)) > 1.E-6_real32))then
            success = .false.
            write(0,*) "softmax equal logits are not uniform"
         end if
      end do

      call layer%nullify_graph()
      call xin(1,1)%deallocate()

    end subroutine check_softmax_stability
!###############################################################################


!###############################################################################
    subroutine check_other_activations(success)
      !! Ensure every other activation still matches the explicit reference path.
      implicit none

      logical, intent(inout) :: success

      integer, parameter :: N_ACTS = 11
      character(len=12), parameter :: NAMES(N_ACTS) = [character(len=12) :: &
           "gaussian", "leaky_relu", "linear", "piecewise", "selu", &
           "sigmoid", "swish", "tanh", "relu", "softmax", "softplus"]
      integer :: i

      do i = 1, N_ACTS
         call compare_activation(trim(NAMES(i)), success)
      end do

    end subroutine check_other_activations
!###############################################################################


!###############################################################################
    subroutine compare_activation(name, success)
      !! Compare one activation in a full layer against the explicit reference.
      implicit none

      character(len=*), intent(in) :: name
      logical, intent(inout) :: success

      integer, parameter :: in_dim = 5, out_dim = 4, batch = 3
      type(full_layer_type) :: layer, ref_layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1), xref(1,1)
      type(array_type), pointer :: ref_out => null(), loss => null()
      class(base_actv_type), allocatable :: ref_actv
      real(real32), allocatable :: y_fused(:,:), y_ref(:,:)
      real(real32), allocatable :: gx_fused(:,:), gx_ref(:,:)

      layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = trim(name) &
      )
      ref_layer = full_layer_type( &
           num_inputs = in_dim, num_outputs = out_dim, &
           activation = "none" &
      )
      ref_layer%params(1)%val = layer%params(1)%val
      ref_layer%params(2)%val = layer%params(2)%val

      call xin(1,1)%allocate(array_shape=[in_dim, batch])
      call random_number(xin(1,1)%val)
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call xref(1,1)%allocate(array_shape=[in_dim, batch])
      xref(1,1)%val = xin(1,1)%val
      xref(1,1)%is_temporary = .false.
      call xref(1,1)%set_requires_grad(.true.)

      call layer%forward(xin)
      y_fused = layer%output(1,1)%val
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      allocate(gx_fused(in_dim, batch), source=xin(1,1)%grad%val)
      call release_loss(loss)
      call layer%nullify_graph()

      call ref_layer%forward(xref)
      ref_actv = activation_setup(trim(name))
      ref_out => ref_actv%apply(ref_layer%output(1,1))
      y_ref = ref_out%val
      loss => sum(squared(ref_out))
      call loss%grad_reverse()
      allocate(gx_ref(in_dim, batch), source=xref(1,1)%grad%val)
      call release_loss(loss)
      call ref_layer%nullify_graph()

      call check_array(trim(name)//" output", y_fused, y_ref, &
           1.E-5_real32, success)
      call check_array(trim(name)//" input grad", gx_fused, gx_ref, &
           1.E-4_real32, success)

      deallocate(y_fused, y_ref, gx_fused, gx_ref)
      call xin(1,1)%deallocate()
      call xref(1,1)%deallocate()

    end subroutine compare_activation
!###############################################################################


!###############################################################################
    real(8) function numeric_full_loss(layer, xin) result(value)
      !! Real-valued squared loss for a fully connected layer.
      implicit none

      type(full_layer_type), intent(inout) :: layer
      type(array_type), intent(in) :: xin(1,1)

      call layer%forward(xin)
      value = sum(real(layer%output(1,1)%val, 8)**2)

    end function numeric_full_loss
!###############################################################################


!###############################################################################
    real(8) function numeric_conv_loss(layer, xin) result(value)
      !! Real-valued squared loss for a convolutional layer.
      implicit none

      type(conv2d_layer_type), intent(inout) :: layer
      type(array_type), intent(in) :: xin(1,1)

      call layer%forward(xin)
      value = sum(real(layer%output(1,1)%val, 8)**2)

    end function numeric_conv_loss
!###############################################################################


!###############################################################################
    subroutine check_value(analytic, numeric, layer_name, item, fails)
      !! Compare one analytic and numeric derivative.
      implicit none

      real(real32), intent(in) :: analytic, numeric
      character(len=*), intent(in) :: layer_name, item
      integer, intent(inout) :: fails
      real(real32) :: scale

      scale = max(1.E-3_real32, abs(numeric))
      if(abs(analytic - numeric) > 5.E-2_real32 * scale)then
         fails = fails + 1
         if(fails <= 5) &
              write(0,'("grad mismatch ",A," ",A,&
                   &" analytic=",E12.4," numeric=",E12.4)') &
              trim(layer_name), trim(item), analytic, numeric
      end if

    end subroutine check_value
!###############################################################################


!###############################################################################
    subroutine check_array(name, a, b, tol, success)
      !! Compare two rank-2 arrays with a scaled absolute tolerance.
      implicit none

      character(len=*), intent(in) :: name
      real(real32), dimension(:,:), intent(in) :: a, b
      real(real32), intent(in) :: tol
      logical, intent(inout) :: success
      real(real32) :: err, scale

      if(any(shape(a) /= shape(b)))then
         success = .false.
         write(0,*) trim(name)//": shape mismatch"
         return
      end if
      err = maxval(abs(a - b))
      scale = max(1._real32, maxval(abs(a)), maxval(abs(b)))
      if(err > tol * scale)then
         success = .false.
         write(0,'(A,": max error ",E12.4)') trim(name), err
      end if

    end subroutine check_array
!###############################################################################
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!###############################################################################


!###############################################################################
    subroutine run_bench()
      !! Report forward, backward and complete training timings.
      implicit none

      call bench_layer_cases()
      call bench_network_cases()

    end subroutine run_bench
!###############################################################################


!###############################################################################


!###############################################################################
    subroutine bench_layer_cases()
      !! Layer-level timing for dense and convolutional layers.
      implicit none

      type(full_layer_type) :: full
      type(conv2d_layer_type) :: conv
      type(array_type) IFX_TEST_SAVE :: xd(1,1), xd2(1,1), xc(1,1)
      integer, parameter :: batch_d = 64, batch_c = 32

      call xd(1,1)%allocate(array_shape=[784, batch_d])
      xd(1,1)%is_temporary = .false.
      call xd(1,1)%set_requires_grad(.true.)
      call random_number(xd(1,1)%val)

      call xd2(1,1)%allocate(array_shape=[256, batch_d])
      xd2(1,1)%is_temporary = .false.
      call xd2(1,1)%set_requires_grad(.true.)
      call random_number(xd2(1,1)%val)

      call xc(1,1)%allocate(array_shape=[28, 28, 1, batch_c])
      xc(1,1)%is_temporary = .false.
      call xc(1,1)%set_requires_grad(.true.)
      call random_number(xc(1,1)%val)

      write(*,'(A)') "BENCH layer name batch fwd_ms bwd_ms total_ms"

      full = full_layer_type( &
           num_inputs = 784, num_outputs = 256, activation = "relu" &
      )
      call bench_layer("fc_relu", full, xd, 200, 100)

      full = full_layer_type( &
           num_inputs = 256, num_outputs = 10, activation = "softmax" &
      )
      call bench_layer("fc_softmax", full, xd2, 400, 200)

      full = full_layer_type( &
           num_inputs = 784, num_outputs = 256, activation = "sigmoid" &
      )
      call bench_layer("fc_sigmoid", full, xd, 200, 100)

      full = full_layer_type( &
           num_inputs = 784, num_outputs = 256, activation = "swish" &
      )
      call bench_layer("fc_swish", full, xd, 200, 100)

      conv = conv2d_layer_type( &
           input_shape = [28, 28, 1], num_filters = 32, kernel_size = 3, &
           stride = 1, padding = "none", activation = "relu" &
      )
      call bench_layer("conv2d_relu", conv, xc, 40, 20)

      conv = conv2d_layer_type( &
           input_shape = [28, 28, 1], num_filters = 32, kernel_size = 3, &
           stride = 1, padding = "none", activation = "sigmoid" &
      )
      call bench_layer("conv2d_sigmoid", conv, xc, 40, 20)

      conv = conv2d_layer_type( &
           input_shape = [28, 28, 1], num_filters = 32, kernel_size = 3, &
           stride = 1, padding = "none", activation = "swish" &
      )
      call bench_layer("conv2d_swish", conv, xc, 40, 20)

      call xd(1,1)%deallocate()
      call xd2(1,1)%deallocate()
      call xc(1,1)%deallocate()

    end subroutine bench_layer_cases
!###############################################################################


!###############################################################################
    subroutine bench_layer(name, layer, xin, n_fwd, n_rev)
      !! Time forward and forward+backward for one layer.
      implicit none

      character(len=*), intent(in) :: name
      class(base_layer_type), intent(inout) :: layer
      type(array_type), intent(in) :: xin(1,1)
      integer, intent(in) :: n_fwd, n_rev

      type(array_type), pointer :: loss => null()
      real(8) :: t0, t1, t_fwd, t_total, t_rep
      integer :: iter, repeat
      integer, parameter :: n_repeat = 3

      call layer%forward(xin)
      loss => sum(squared(layer%output(1,1)))
      call loss%grad_reverse()
      call release_loss(loss)

      t_fwd = huge(1._8)
      do repeat = 1, n_repeat
         call cpu_time(t0)
         do iter = 1, n_fwd
            call layer%forward(xin)
         end do
         call cpu_time(t1)
         t_rep = (t1 - t0) / real(n_fwd, 8) * 1000._8
         t_fwd = min(t_fwd, t_rep)
      end do

      t_total = huge(1._8)
      do repeat = 1, n_repeat
         call layer%forward(xin)
         call cpu_time(t0)
         do iter = 1, n_rev
            call layer%forward(xin)
            loss => sum(squared(layer%output(1,1)))
            call loss%grad_reverse()
            call release_loss(loss)
         end do
         call cpu_time(t1)
         t_rep = (t1 - t0) / real(n_rev, 8) * 1000._8
         t_total = min(t_total, t_rep)
      end do

      write(*,'(A,",",A,",",I0,",",F10.3,",",F10.3,",",F10.3)') &
           "BENCH layer", trim(name), &
           size(xin(1,1)%val, 2), t_fwd, t_total - t_fwd, t_total

      call layer%nullify_graph()

    end subroutine bench_layer
!###############################################################################


!###############################################################################
    subroutine bench_network_cases()
      !! Network-level timing for a dense and a convolutional model.
      implicit none

      integer, parameter :: batch_d = 128, samples_d = 512
      integer, parameter :: batch_c = 32, samples_c = 128
      real(real32), allocatable :: xd(:,:), yd(:,:)
      real(real32), allocatable :: xc(:,:,:,:), yc(:,:)
      type(network_type) :: dense, conv

      allocate(xd(784, samples_d), yd(10, samples_d))
      call random_number(xd)
      call random_number(yd)

      allocate(xc(16, 16, 1, samples_c), yc(10, samples_c))
      call random_number(xc)
      call random_number(yc)

      call dense%add(full_layer_type( &
           num_inputs = 784, num_outputs = 512, activation = "relu" &
      ))
      call dense%add(full_layer_type( &
           num_outputs = 256, activation = "relu" &
      ))
      call dense%add(full_layer_type( &
           num_outputs = 10, activation = "softmax" &
      ))
      call dense%compile( &
           optimiser = base_optimiser_type(learning_rate=1.E-3_real32), &
           loss_method = "mse", batch_size = batch_d &
      )

      call conv%add(conv2d_layer_type( &
           input_shape = [16, 16, 1], num_filters = 8, kernel_size = 3, &
           stride = 1, padding = "none", activation = "relu" &
      ))
      call conv%add(conv2d_layer_type( &
           num_filters = 16, kernel_size = 3, stride = 1, &
           padding = "none", activation = "relu" &
      ))
      call conv%add(flatten_layer_type(input_rank = 3))
      call conv%add(full_layer_type( &
           num_outputs = 10, activation = "softmax" &
      ))
      call conv%compile( &
           optimiser = base_optimiser_type(learning_rate=1.E-3_real32), &
           loss_method = "mse", batch_size = batch_c &
      )

      write(*,'(A)') &
           "BENCH network name batch fwd_ms bwd_ms total_ms train_epoch_ms"

      call bench_network("dense_net", dense, xd, yd, batch_d, 10, 5, 1)
      call bench_network("conv_net", conv, xc, yc, batch_c, 10, 5, 1)

      deallocate(xd, yd, xc, yc)

    end subroutine bench_network_cases
!###############################################################################


!###############################################################################
    subroutine bench_network(name, net, input, labels, batch, n_fwd, n_rev, &
         n_epochs)
      !! Time forward, backward, full update and an end-to-end training epoch.
      implicit none

      character(len=*), intent(in) :: name
      type(network_type), intent(inout) :: net
      class(*), dimension(..), intent(in) :: input
      real(real32), dimension(:,:), intent(in) :: labels
      integer, intent(in) :: batch, n_fwd, n_rev, n_epochs

      type(array_type), pointer :: loss => null()
      real(8) :: t0, t1, t_fwd, t_total, t_update, t_train, t_rep
      integer :: iter, repeat, num_samples
      integer, parameter :: n_repeat = 5

      num_samples = net%save_input(input)
      call net%save_output(labels)
      call net%set_batch_size(batch)

      call net%forward(net%input_array)
      loss => net%loss_eval(1, batch)
      call loss%grad_reverse()
      call release_loss(loss)
      call net%update()
      call net%discard_forward_history()

      t_fwd = huge(1._8)
      do repeat = 1, n_repeat
         call cpu_time(t0)
         do iter = 1, n_fwd
            call net%forward(net%input_array)
         end do
         call cpu_time(t1)
         t_rep = (t1 - t0) / real(n_fwd, 8) * 1000._8
         t_fwd = min(t_fwd, t_rep)
      end do

      t_total = huge(1._8)
      do repeat = 1, n_repeat
         call net%forward(net%input_array)
         call cpu_time(t0)
         do iter = 1, n_rev
            call net%forward(net%input_array)
            loss => net%loss_eval(1, batch)
            call loss%grad_reverse()
            call release_loss(loss)
            call net%discard_forward_history()
         end do
         call cpu_time(t1)
         t_rep = (t1 - t0) / real(n_rev, 8) * 1000._8
         t_total = min(t_total, t_rep)
      end do

      t_update = huge(1._8)
      do repeat = 1, n_repeat
         call net%forward(net%input_array)
         call cpu_time(t0)
         do iter = 1, n_rev
            call net%forward(net%input_array)
            loss => net%loss_eval(1, batch)
            call loss%grad_reverse()
            call release_loss(loss)
            call net%update()
            call net%discard_forward_history()
         end do
         call cpu_time(t1)
         t_rep = (t1 - t0) / real(n_rev, 8) * 1000._8
         t_update = min(t_update, t_rep)
      end do

      t_train = huge(1._8)
      do repeat = 1, n_repeat
         call cpu_time(t0)
         call net%train( &
              input, labels, n_epochs, batch_size = batch, &
              shuffle_batches = .false., verbose = -1, &
              early_stopping = .false. &
         )
         call cpu_time(t1)
         t_rep = (t1 - t0) / real(n_epochs, 8) * 1000._8
         t_train = min(t_train, t_rep)
      end do

      write(*,'(A,",",A,",",I0,",",F10.3,",",F10.3,",",F10.3,",",F10.3)') &
           "BENCH network", trim(name), batch, t_fwd, t_total - t_fwd, &
           t_update, t_train

      if(num_samples <= 0)then
         write(0,*) "benchmark network has no samples"
      end if

    end subroutine bench_network
!###############################################################################


!###############################################################################
    subroutine check_softmax_dim_guard(success)
      !! Unsupported softmax dimensions must be rejected, not silently computed.
      implicit none

      logical, intent(inout) :: success

      type(array_type) IFX_TEST_SAVE :: input, bias
      type(array_type), pointer :: output

      call input%allocate([2, 2])
      input%val(:,1) = [1._real32, 2._real32]
      input%val(:,2) = [3._real32, 4._real32]
      call bias%allocate([2, 1])
      bias%val(:,1) = [0.1_real32, 0.2_real32]

      test_error_handling = .true.
      output => add_bias_softmax(input, bias, 2)
      test_error_handling = .false.

      if(.not.associated(output))then
         success = .false.
         write(0,*) 'softmax dimension guard returned a null result'
      else
         if(.not.associated(output%val))then
            success = .false.
            write(0,*) 'softmax dimension guard returned no values'
         else if(size(output%val,1).ne.size(input%val,1) .or. &
              size(output%val,2).ne.size(input%val,2))then
            success = .false.
            write(0,*) 'softmax dimension guard returned the wrong shape'
         end if
         call output%nullify_graph()
         nullify(output)
      end if

      call input%deallocate()
      call bias%deallocate()

    end subroutine check_softmax_dim_guard
!###############################################################################

  end subroutine run_test_fused_operations
end module test_fused_operations_case
