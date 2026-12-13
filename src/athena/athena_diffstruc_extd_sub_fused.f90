submodule (athena__diffstruc_extd) athena__diffstruc_extd_submodule_fused
  !! Submodule containing the fused bias-plus-activation epilogue operations.
  !!
  !! A layer normally builds a bias addition node followed by an activation
  !! node.  These operations combine the two into one node: the forward pass
  !! writes the activated result straight into one buffer, and the reverse
  !! pass evaluates the activation vector-Jacobian product and the bias
  !! reduction directly.  The bias is broadcast over one logical dimension in
  !! exactly the same layout as `add_bias`.
  !!
  !! The layer bias is a non-sample-dependent vector, so the sum-reduced
  !! partials written here match the convention used by `add_bias`.
  use coreutils, only: stop_program
  use diffstruc, only: sum, spread, operator(*), operator(-)
  implicit none

contains

!###############################################################################
  module function add_bias_relu(input, bias, dim) result(output)
    !! Add a bias broadcast over dimension dim and apply ReLU
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    !! Input values
    class(array_type), intent(in), target :: bias
    !! Bias values
    integer, intent(in) :: dim
    !! Logical dimension the bias applies to
    type(array_type), pointer :: output
    !! Activated output

    ! Local variables
    integer :: i, j, k, s, idx, nth
    integer :: pre, nchan, post
    real(real32) :: value

    call fused_layout(input, bias, dim, pre, nchan, post)
    nth = effective_threads(input)

    output => input%create_result()
    allocate(output%int_meta1d(1))
    output%int_meta1d(1) = dim

    if(input%requires_grad .or. bias%requires_grad)then
       allocate(output%mask(size(input%val,1), size(input%val,2)))
    end if

    if(pre == 1 .and. post == 1)then
       if(allocated(output%mask))then
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(nth > 1 .and. size(input%val, 2) > 1) private(i, value)
          do s = 1, size(input%val, 2)
             do i = 1, nchan
                value = input%val(i,s) + bias%val(i,1)
                output%val(i,s) = max(value, 0._real32)
                output%mask(i,s) = value >= 0._real32
             end do
          end do
          !$omp end parallel do
       else
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(nth > 1 .and. size(input%val, 2) > 1) private(i)
          do s = 1, size(input%val, 2)
             do i = 1, nchan
                output%val(i,s) = max(input%val(i,s) + bias%val(i,1), 0._real32)
             end do
          end do
          !$omp end parallel do
       end if
    else
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nth > 1 .and. size(input%val, 2) > 1) &
       !$omp private(k, j, i, idx, value)
       do s = 1, size(input%val, 2)
          do k = 1, post
             do j = 1, nchan
                idx = (j - 1) * pre + (k - 1) * pre * nchan
                if(allocated(output%mask))then
                   do i = 1, pre
                      value = input%val(idx+i,s) + bias%val(j,1)
                      output%val(idx+i,s) = max(value, 0._real32)
                      output%mask(idx+i,s) = value >= 0._real32
                   end do
                else
                   do i = 1, pre
                      output%val(idx+i,s) = max( &
                           input%val(idx+i,s) + bias%val(j,1), 0._real32 &
                      )
                   end do
                end if
             end do
          end do
       end do
       !$omp end parallel do
    end if

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_relu_left
    output%get_partial_right => get_partial_relu_right
    output%get_partial_left_val => get_partial_relu_left_val
    output%get_partial_right_val => get_partial_relu_right_val
    output%get_partial_left_val_sum => get_partial_relu_left_val_sum
    output%get_partial_right_val_sum => get_partial_relu_right_val_sum
    if(input%requires_grad .or. bias%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward .or. bias%is_forward
       call set_operation(output, 'add_bias_relu')
       output%left_operand => canonical(input)
       output%right_operand => canonical(bias)
    end if

  end function add_bias_relu
!###############################################################################


!###############################################################################
  module function add_bias_softmax(input, bias, dim) result(output)
    !! Add a bias broadcast over dimension 1 and apply softmax along dimension 1
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    !! Input values
    class(array_type), intent(in), target :: bias
    !! Bias values
    integer, intent(in) :: dim
    !! Logical dimension the bias applies to
    type(array_type), pointer :: output
    !! Normalised output

    ! Local variables
    integer :: i, j, k, s, idx, nth
    integer :: pre, nchan, post
    real(real32) :: maximum

    if(dim /= 1)then
       call stop_program("add_bias_softmax: only dim=1 is supported")
       output => input%create_result()
       return
    end if

    call fused_layout(input, bias, dim, pre, nchan, post)
    nth = effective_threads(input)

    output => input%create_result()
    allocate(output%int_meta1d(1))
    output%int_meta1d(1) = dim

    if(pre == 1 .and. post == 1)then
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nth > 1 .and. size(input%val, 2) > 1) private(i)
       do s = 1, size(input%val, 2)
          do i = 1, nchan
             output%val(i,s) = input%val(i,s) + bias%val(i,1)
          end do
       end do
       !$omp end parallel do
    else
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nth > 1 .and. size(input%val, 2) > 1) &
       !$omp private(k, j, i, idx)
       do s = 1, size(input%val, 2)
          do k = 1, post
             do j = 1, nchan
                idx = (j - 1) * pre + (k - 1) * pre * nchan
                do i = 1, pre
                   output%val(idx+i,s) = input%val(idx+i,s) + bias%val(j,1)
                end do
             end do
          end do
       end do
       !$omp end parallel do
    end if

    !$omp parallel do schedule(static) num_threads(nth) &
    !$omp if(nth > 1 .and. size(output%val, 2) > 1) private(maximum)
    do s = 1, size(output%val, 2)
       maximum = maxval(output%val(:,s))
       output%val(:,s) = exp(output%val(:,s) - maximum)
       output%val(:,s) = output%val(:,s) / sum(output%val(:,s))
    end do
    !$omp end parallel do

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_softmax_left
    output%get_partial_right => get_partial_softmax_right
    output%get_partial_left_val => get_partial_softmax_left_val
    output%get_partial_right_val => get_partial_softmax_right_val
    output%get_partial_left_val_sum => get_partial_softmax_left_val_sum
    output%get_partial_right_val_sum => get_partial_softmax_right_val_sum
    if(input%requires_grad .or. bias%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward .or. bias%is_forward
       call set_operation(output, 'add_bias_softmax')
       output%left_operand => canonical(input)
       output%right_operand => canonical(bias)
    end if

  end function add_bias_softmax
!###############################################################################


!###############################################################################
  subroutine fused_layout(input, bias, dim, pre, nchan, post)
    !! Validate the operands and return the bias broadcast geometry.
    implicit none

    ! Arguments
    class(array_type), intent(in) :: input
    !! Input values
    class(array_type), intent(in) :: bias
    !! Bias values
    integer, intent(in) :: dim
    !! Logical dimension the bias applies to
    integer, intent(out) :: pre
    !! Elements before the bias dimension
    integer, intent(out) :: nchan
    !! Number of bias values
    integer, intent(out) :: post
    !! Repeats of the bias block (pre)
    integer :: d

    if(dim < 1 .or. dim > size(input%shape))then
       call stop_program("fused activation: invalid bias dimension")
       return
    end if
    if(size(bias%shape) /= 1)then
       call stop_program("fused activation: bias must be a 1D array")
       return
    end if
    if(bias%is_sample_dependent)then
       call stop_program( &
            "fused activation: sample-dependent bias is not supported" &
       )
       return
    end if

    pre = 1
    do d = 1, dim - 1
       pre = pre * input%shape(d)
    end do
    nchan = input%shape(dim)
    post = 1
    do d = dim + 1, size(input%shape)
       post = post * input%shape(d)
    end do

    if(bias%shape(1) /= nchan)then
       call stop_program("fused activation: bias length does not match input")
       return
    end if
    if(pre * nchan * post /= size(input%val, 1))then
       call stop_program("fused activation: input shape is inconsistent")
       return
    end if
    if(size(bias%val, 2) < 1)then
       call stop_program("fused activation: bias has no values")
       return
    end if

  end subroutine fused_layout
!###############################################################################


!###############################################################################
  function get_partial_relu_left(this, upstream_grad) result(output)
    !! Graph-building partial of ReLU with respect to the input
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    type(array_type), pointer :: ptr

    ptr => upstream_grad * this%mask
    output = ptr

  end function get_partial_relu_left
!###############################################################################


!###############################################################################
  function get_partial_relu_right(this, upstream_grad) result(output)
    !! Graph-building partial of ReLU with respect to the bias
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    call output%allocate( &
         array_shape=[ this%right_operand%shape, 1 ], &
         sample_dependent = .false. &
    )
    call this%get_partial_right_val(upstream_grad%val, output%val)

  end function get_partial_relu_right
!###############################################################################


!###############################################################################
  subroutine get_partial_relu_left_val(this, upstream_grad, output)
    !! ReLU vector-Jacobian product with respect to the input
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: i, s, nth

    nth = effective_threads(this)
    if(nth <= 1)then
       if(allocated(this%mask))then
          output = merge(upstream_grad, 0._real32, this%mask)
       else
          output = upstream_grad
       end if
    else
       if(allocated(this%mask))then
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(size(upstream_grad, 2) > 1) private(i)
          do s = 1, size(upstream_grad, 2)
             do i = 1, size(upstream_grad, 1)
                if(this%mask(i,s))then
                   output(i,s) = upstream_grad(i,s)
                else
                   output(i,s) = 0._real32
                end if
             end do
          end do
          !$omp end parallel do
       else
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(size(upstream_grad, 2) > 1) private(i)
          do s = 1, size(upstream_grad, 2)
             do i = 1, size(upstream_grad, 1)
                output(i,s) = upstream_grad(i,s)
             end do
          end do
          !$omp end parallel do
       end if
    end if

  end subroutine get_partial_relu_left_val
!###############################################################################


!###############################################################################
  subroutine get_partial_relu_left_val_sum(this, upstream_grad, output)
    !! Sample-summed ReLU vector-Jacobian product with respect to the input
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, s, ib, iend, n_elem, nth

    output = 0._real32
    nth = effective_threads(this)
    n_elem = size(upstream_grad, 1)

    if(nth <= 1)then
       if(allocated(this%mask))then
          do s = 1, size(upstream_grad, 2)
             do i = 1, n_elem
                if(this%mask(i,s)) output(i) = output(i) + upstream_grad(i,s)
             end do
          end do
       else
          do s = 1, size(upstream_grad, 2)
             do i = 1, n_elem
                output(i) = output(i) + upstream_grad(i,s)
             end do
          end do
       end if
    else
       ! Element blocks are independent; each output keeps ascending sample
       ! order, and the inner element run is contiguous in memory.
       if(allocated(this%mask))then
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(n_elem > 1) private(ib, iend, s, i)
          do ib = 1, n_elem, 128
             iend = min(n_elem, ib + 127)
             do s = 1, size(upstream_grad, 2)
                do i = ib, iend
                   if(this%mask(i,s)) output(i) = output(i) + upstream_grad(i,s)
                end do
             end do
          end do
          !$omp end parallel do
       else
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(n_elem > 1) private(ib, iend, s, i)
          do ib = 1, n_elem, 128
             iend = min(n_elem, ib + 127)
             do s = 1, size(upstream_grad, 2)
                do i = ib, iend
                   output(i) = output(i) + upstream_grad(i,s)
                end do
             end do
          end do
          !$omp end parallel do
       end if
    end if

  end subroutine get_partial_relu_left_val_sum
!###############################################################################


!###############################################################################
  subroutine get_partial_relu_right_val(this, upstream_grad, output)
    !! ReLU partial with respect to the bias for one buffered call
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = 0._real32
    call this%get_partial_right_val_sum(upstream_grad, output(:,1))

  end subroutine get_partial_relu_right_val
!###############################################################################


!###############################################################################
  subroutine get_partial_relu_right_val_sum(this, upstream_grad, output)
    !! Sample-summed and broadcast-summed ReLU bias gradient
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, j, k, s, idx, nth
    integer :: pre, nchan, post
    real(real32) :: accumulator

    call fused_layout( &
         this%left_operand, this%right_operand, this%int_meta1d(1), &
         pre, nchan, post &
    )
    output = 0._real32
    nth = effective_threads(this)

    if(nth <= 1)then
       if(pre == 1 .and. post == 1)then
          if(allocated(this%mask))then
             do s = 1, size(upstream_grad, 2)
                do i = 1, nchan
                   if(this%mask(i,s)) output(i) = output(i) + upstream_grad(i,s)
                end do
             end do
          else
             do s = 1, size(upstream_grad, 2)
                do i = 1, nchan
                   output(i) = output(i) + upstream_grad(i,s)
                end do
             end do
          end if
       else
          do s = 1, size(upstream_grad, 2)
             do k = 1, post
                do j = 1, nchan
                   idx = (j - 1) * pre + (k - 1) * pre * nchan
                   accumulator = 0._real32
                   if(allocated(this%mask))then
                      do i = 1, pre
                         if(this%mask(idx+i,s)) &
                              accumulator = accumulator + upstream_grad(idx+i,s)
                      end do
                   else
                      do i = 1, pre
                         accumulator = accumulator + upstream_grad(idx+i,s)
                      end do
                   end if
                   output(j) = output(j) + accumulator
                end do
             end do
          end do
       end if
    else
       ! Output channels are independent; each keeps the original s/k/i order.
       if(pre == 1 .and. post == 1)then
          if(allocated(this%mask))then
             !$omp parallel do schedule(static) num_threads(nth) &
             !$omp if(nchan > 1) private(s)
             do j = 1, nchan
                do s = 1, size(upstream_grad, 2)
                   if(this%mask(j,s)) output(j) = output(j) + upstream_grad(j,s)
                end do
             end do
             !$omp end parallel do
          else
             !$omp parallel do schedule(static) num_threads(nth) &
             !$omp if(nchan > 1) private(s)
             do j = 1, nchan
                do s = 1, size(upstream_grad, 2)
                   output(j) = output(j) + upstream_grad(j,s)
                end do
             end do
             !$omp end parallel do
          end if
       else
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(nchan > 1) private(s, k, i, idx, accumulator)
          do j = 1, nchan
             accumulator = 0._real32
             do s = 1, size(upstream_grad, 2)
                do k = 1, post
                   idx = (j - 1) * pre + (k - 1) * pre * nchan
                   if(allocated(this%mask))then
                      do i = 1, pre
                         if(this%mask(idx+i,s)) &
                              accumulator = accumulator + upstream_grad(idx+i,s)
                      end do
                   else
                      do i = 1, pre
                         accumulator = accumulator + upstream_grad(idx+i,s)
                      end do
                   end if
                end do
             end do
             output(j) = accumulator
          end do
          !$omp end parallel do
       end if
    end if

  end subroutine get_partial_relu_right_val_sum
!###############################################################################


!###############################################################################
  function get_partial_softmax_left(this, upstream_grad) result(output)
    !! Graph-building partial of softmax with respect to the input
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    type(array_type), pointer :: ptr, dot

    ptr => this * upstream_grad
    dot => sum(ptr, dim=1)
    dot => spread(dot, dim=1, index=1, ncopies=size(this%val,1))
    ptr => ptr - this * dot
    output = ptr

  end function get_partial_softmax_left
!###############################################################################


!###############################################################################
  function get_partial_softmax_right(this, upstream_grad) result(output)
    !! Graph-building partial of softmax with respect to the bias
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    call output%allocate( &
         array_shape=[ this%right_operand%shape, 1 ], &
         sample_dependent = .false. &
    )
    call this%get_partial_right_val(upstream_grad%val, output%val)

  end function get_partial_softmax_right
!###############################################################################


!###############################################################################
  subroutine get_partial_softmax_left_val(this, upstream_grad, output)
    !! Softmax vector-Jacobian product with respect to the input
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: s

    output = this%val * upstream_grad
    do s = 1, size(output, 2)
       output(:,s) = output(:,s) - this%val(:,s) * sum(output(:,s))
    end do

  end subroutine get_partial_softmax_left_val
!###############################################################################


!###############################################################################
  subroutine get_partial_softmax_left_val_sum(this, upstream_grad, output)
    !! Sample-summed softmax vector-Jacobian product with respect to the input
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, s, ib, iend, nfeat, nsamp, nth
    real(real32) :: dot
    real(real32), dimension(:), allocatable :: dots

    nfeat = size(upstream_grad, 1)
    nsamp = size(upstream_grad, 2)
    nth = effective_threads(this)
    output = 0._real32

    if(nth <= 1)then
       do s = 1, nsamp
          dot = 0._real32
          do i = 1, nfeat
             dot = dot + this%val(i,s) * upstream_grad(i,s)
          end do
          do i = 1, nfeat
             output(i) = output(i) + this%val(i,s) * &
                  (upstream_grad(i,s) - dot)
          end do
       end do
    else
       allocate(dots(nsamp))
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nsamp > 1) private(dot)
       do s = 1, nsamp
          dot = 0._real32
          do i = 1, nfeat
             dot = dot + this%val(i,s) * upstream_grad(i,s)
          end do
          dots(s) = dot
       end do
       !$omp end parallel do

       ! Each feature accumulates samples in ascending order; blocks keep the
       ! inner element run contiguous.
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nfeat > 1) private(ib, iend, s, i)
       do ib = 1, nfeat, 128
          iend = min(nfeat, ib + 127)
          do s = 1, nsamp
             do i = ib, iend
                output(i) = output(i) + this%val(i,s) * &
                     (upstream_grad(i,s) - dots(s))
             end do
          end do
       end do
       !$omp end parallel do
       deallocate(dots)
    end if

  end subroutine get_partial_softmax_left_val_sum
!###############################################################################


!###############################################################################
  subroutine get_partial_softmax_right_val(this, upstream_grad, output)
    !! Softmax partial with respect to the bias for one buffered call
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = 0._real32
    call this%get_partial_right_val_sum(upstream_grad, output(:,1))

  end subroutine get_partial_softmax_right_val
!###############################################################################


!###############################################################################
  subroutine get_partial_softmax_right_val_sum(this, upstream_grad, output)
    !! Sample-summed and broadcast-summed softmax bias gradient
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, j, k, s, idx, nsamp, nth
    integer :: pre, nchan, post
    real(real32) :: dot, accumulator
    real(real32), dimension(:), allocatable :: dots

    call fused_layout( &
         this%left_operand, this%right_operand, this%int_meta1d(1), &
         pre, nchan, post &
    )
    output = 0._real32
    nth = effective_threads(this)
    nsamp = size(upstream_grad, 2)

    if(nth <= 1)then
       if(pre == 1 .and. post == 1)then
          do s = 1, nsamp
             dot = 0._real32
             do i = 1, nchan
                dot = dot + this%val(i,s) * upstream_grad(i,s)
             end do
             do i = 1, nchan
                output(i) = output(i) + this%val(i,s) * &
                     (upstream_grad(i,s) - dot)
             end do
          end do
       else
          do s = 1, nsamp
             dot = 0._real32
             do i = 1, size(upstream_grad, 1)
                dot = dot + this%val(i,s) * upstream_grad(i,s)
             end do
             do k = 1, post
                do j = 1, nchan
                   idx = (j - 1) * pre + (k - 1) * pre * nchan
                   accumulator = 0._real32
                   do i = 1, pre
                      accumulator = accumulator + this%val(idx+i,s) * &
                           (upstream_grad(idx+i,s) - dot)
                   end do
                   output(j) = output(j) + accumulator
                end do
             end do
          end do
       end if
    else
       allocate(dots(nsamp))
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nsamp > 1) private(dot)
       do s = 1, nsamp
          dot = 0._real32
          if(pre == 1 .and. post == 1)then
             do i = 1, nchan
                dot = dot + this%val(i,s) * upstream_grad(i,s)
             end do
          else
             do i = 1, size(upstream_grad, 1)
                dot = dot + this%val(i,s) * upstream_grad(i,s)
             end do
          end if
          dots(s) = dot
       end do
       !$omp end parallel do

       if(pre == 1 .and. post == 1)then
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(nchan > 1) private(s)
          do j = 1, nchan
             do s = 1, nsamp
                output(j) = output(j) + this%val(j,s) * &
                     (upstream_grad(j,s) - dots(s))
             end do
          end do
          !$omp end parallel do
       else
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(nchan > 1) private(s, k, i, idx, accumulator)
          do j = 1, nchan
             accumulator = 0._real32
             do s = 1, nsamp
                do k = 1, post
                   idx = (j - 1) * pre + (k - 1) * pre * nchan
                   do i = 1, pre
                      accumulator = accumulator + this%val(idx+i,s) * &
                           (upstream_grad(idx+i,s) - dots(s))
                   end do
                end do
             end do
             output(j) = accumulator
          end do
          !$omp end parallel do
       end if
       deallocate(dots)
    end if

  end subroutine get_partial_softmax_right_val_sum
!###############################################################################

end submodule athena__diffstruc_extd_submodule_fused
