submodule (athena__diffstruc_extd) athena__diffstruc_extd_submodule
  !! Submodule containing implementations for extended diffstruc array operations
  use coreutils, only: stop_program
  use diffstruc, only: &
       operator(+), operator(-), operator(*), concat, exp, sum, merge, tanh

contains

!###############################################################################
  module subroutine release_data(data)
    !! Release context records owned by the data.
    class(*), allocatable, dimension(:,:), intent(inout) :: data
    integer :: i, j

    select type(data)
    class is(array_type)
       do j = 1, size(data,2)
          do i = 1, size(data,1)
             if(data(i,j)%allocated) then
                call data(i,j)%deallocate(recycle=.true.)
             end if
          end do
       end do
    end select
    deallocate(data)
  end subroutine release_data
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!

!###############################################################################
  module function add_array_ptr(a, idx1, idx2) result(c)
    !! Add two autodiff arrays
    implicit none

    ! Arguments
    type(array_ptr_type), dimension(:), intent(in) :: a
    integer, intent(in) :: idx1, idx2
    type(array_type), pointer :: c

    ! Local variables
    integer :: i

    c => a(1)%array(idx1, idx2) + a(2)%array(idx1, idx2)
    do i = 3, size(a), 1
       c => c + a(i)%array(idx1, idx2)
    end do
  end function add_array_ptr
!###############################################################################


!###############################################################################
  module function concat_array_ptr(a, idx1, idx2, dim) result(c)
    !! Concatenate two autodiff arrays along a specified dimension
    implicit none

    ! Arguments
    type(array_ptr_type), dimension(:), intent(in) :: a
    integer, intent(in) :: idx1, idx2, dim
    type(array_type), pointer :: c

    ! Local variables
    integer :: i

    c => concat(a(1)%array(idx1, idx2), a(2)%array(idx1, idx2), dim)
    do i = 3, size(a), 1
       c => concat(c, a(i)%array(idx1, idx2), dim)
    end do
  end function concat_array_ptr
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module function add_bias(input, bias, dim, dim_act_on_shape) result(output)
    !! Add bias to input array along specified dimension
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    class(array_type), intent(in), target :: bias
    integer, intent(in) :: dim
    logical, intent(in), optional :: dim_act_on_shape
    type(array_type), pointer :: output

    ! Local variables
    integer :: i, j, k, s, idx, itmp1, nth
    integer :: num_elements_pre, num_elements_post, num_dims
    logical :: dim_act_on_shape_

    if(present(dim_act_on_shape))then
       dim_act_on_shape_ = dim_act_on_shape
    else
       dim_act_on_shape_ = .false.
    end if

    output => input%create_result()
    allocate(output%int_meta1d(2))
    output%int_meta1d(1) = dim
    if(dim_act_on_shape_)then
       num_dims = size(input%shape)
       if(dim .gt. num_dims)then
          call stop_program("Dimension for add_bias exceeds input dimensions")
          return
       elseif(size(bias%shape) .ne. 1)then
          call stop_program("Bias must be a 1D array")
          return
       end if
       num_elements_pre = 1
       num_elements_post = 1
       do i = 1, num_dims
          if(i .lt. dim)then
             num_elements_pre = num_elements_pre * input%shape(i)
          elseif(i .gt. dim)then
             num_elements_post = num_elements_post * input%shape(i)
          end if
       end do

       itmp1 = num_elements_pre * input%shape(dim)
       nth = 1
#ifdef _OPENMP
       nth = get_num_threads(context_of(input))
       if(nth <= 0) nth = 1
#endif
       if(num_elements_pre == 1 .and. num_elements_post == 1 .and. &
            bias%shape(1) == size(input%val, 1))then
          ! Dense bias over the leading dimension: one contiguous vector add
          ! per sample instead of one scalar slice assignment per element.
          !$omp parallel do schedule(static) num_threads(nth) &
          !$omp if(nth > 1 .and. size(input%val, 2) > 1)
          do s = 1, size(input%val, 2)
             output%val(:, s) = input%val(:, s) + bias%val(:, 1)
          end do
          !$omp end parallel do
       else
          !$omp parallel do schedule(static) private(k, j, idx) num_threads(nth) &
          !$omp if(nth > 1 .and. size(input%val, 2) > 1)
          do s = 1, size(input%val, 2)
             do k = 1, num_elements_post
                do j = 1, bias%shape(1)
                   idx = (j - 1) * num_elements_pre + (k - 1) * itmp1
                   output%val(idx+1:idx+num_elements_pre, s) = &
                        input%val(idx+1:idx+num_elements_pre, s) + bias%val(j,1)
                end do
             end do
          end do
          !$omp end parallel do
       end if
       output%int_meta1d(2) = 1
    else
       call stop_program("add_bias: dim_act_on_shape=.false. not implemented yet")
       output%int_meta1d(2) = 0
    end if

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_add
    output%get_partial_right => get_partial_add_bias
    output%get_partial_left_val => get_partial_add_val
    output%get_partial_right_val => get_partial_add_bias_val
    output%get_partial_right_val_sum => get_partial_add_bias_val_sum
    if(input%requires_grad .or. bias%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward .or. bias%is_forward
       call set_operation(output, 'add_bias')
       output%left_operand => canonical(input)
       output%right_operand => canonical(bias)
    end if

  end function add_bias
!-------------------------------------------------------------------------------
  function get_partial_add(this, upstream_grad) result(output)
    !! Get partial derivative with respect to left operand
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    output = upstream_grad
  end function get_partial_add
!-------------------------------------------------------------------------------
  pure subroutine get_partial_add_val(this, upstream_grad, output)
    !! Get partial derivative with respect to left operand
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    if(size(upstream_grad,2).ne.size(output,2))then
       if(size(output,1).eq.1)then
          output(1,1) = sum(upstream_grad)
       else
          output(:,1) = sum(upstream_grad, dim=2)
       end if
    else
       if(size(output,1).eq.1.and.size(output,1).ne.size(upstream_grad,1))then
          output(1,:) = sum(upstream_grad,1)
       else
          output = upstream_grad
       end if
    end if
  end subroutine get_partial_add_val
!-------------------------------------------------------------------------------
  function get_partial_add_bias(this, upstream_grad) result(output)
    !! Get partial derivative with respect to bias operand
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    call output%allocate(array_shape = [ this%right_operand%shape, 1 ])
    call this%get_partial_right_val(upstream_grad%val, output%val)

  end function get_partial_add_bias
!-------------------------------------------------------------------------------
  pure subroutine get_partial_add_bias_val(this, upstream_grad, output)
    !! Gradient with respect to the bias for one buffered call.
    !!
    !! Every column is defined: the reduced result goes to column one and the
    !! rest are zeroed, so a caller that sums the columns gets the exact value
    !! even when the scratch buffer was reused.
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    output = 0.0_real32
    call get_partial_add_bias_val_sum(this, upstream_grad, output(:,1))
  end subroutine get_partial_add_bias_val
!-------------------------------------------------------------------------------
  pure subroutine get_partial_add_bias_val_sum(this, upstream_grad, output)
    !! Sum-reduced bias gradient, written straight into the accumulator.
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: j, k, s, idx, itmp1
    integer :: num_elements_pre, num_elements_post, num_dims

    num_dims = size(this%left_operand%shape)
    num_elements_pre = 1
    num_elements_post = 1
    do j = 1, num_dims
       if(j .lt. this%int_meta1d(1))then
          num_elements_pre = num_elements_pre * this%left_operand%shape(j)
       elseif(j .gt. this%int_meta1d(1))then
          num_elements_post = num_elements_post * this%left_operand%shape(j)
       end if
    end do

    itmp1 = num_elements_pre * this%left_operand%shape(this%int_meta1d(1))
    output = 0._real32
    do s = 1, size(upstream_grad, 2)
       do k = 1, num_elements_post
          do j = 1, this%right_operand%shape(1)
             idx = (j - 1) * num_elements_pre + (k - 1) * itmp1
             output(j) = output(j) + &
                  sum(upstream_grad(idx+1:idx+num_elements_pre, s))
          end do
       end do
    end do
  end subroutine get_partial_add_bias_val_sum
!###############################################################################


!###############################################################################
  module function piecewise_array(input, gradient, limit) result(output)
    !! Apply piecewise activation function to input array
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    real(real32), intent(in) :: gradient
    real(real32), intent(in) :: limit
    type(array_type), pointer :: output
    type(array_type), pointer :: b_array

    output => input%create_result()
    where(input%val.ge.limit)
       output%val = gradient * (input%val - limit) + limit
    elsewhere(input%val.le.-limit)
       output%val = gradient * (input%val + limit) - limit
    elsewhere
       output%val = input%val
    end where

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_piecewise
    output%get_partial_left_val => get_partial_piecewise_val
    if(input%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward
       call set_operation(output, 'piecewise')
       output%left_operand => canonical(input)
    end if
    b_array => input%create_result([2, 1])
    b_array%is_sample_dependent = .false.
    b_array%is_scalar = .false.
    b_array%requires_grad = .false.
    b_array%val(1,1) = gradient
    b_array%val(2,1) = limit
    output%right_operand => canonical(b_array)

  end function piecewise_array
!-------------------------------------------------------------------------------
  function get_partial_piecewise(this, upstream_grad) result(output)
    !! Get partial derivative of piecewise activation
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    type(array_type), pointer :: ptr

    ptr => merge( &
         upstream_grad * this%right_operand%val(1,1), &
         upstream_grad, &
         this%left_operand%val.lt.-this%right_operand%val(2,1) .or. &
         this%left_operand%val.gt.this%right_operand%val(2,1) &
    )
    call output%assign_replacing_history(ptr)

  end function get_partial_piecewise
!-------------------------------------------------------------------------------
  pure subroutine get_partial_piecewise_val(this, upstream_grad, output)
    !! Get partial derivative of piecewise activation (in-place version)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    where(this%left_operand%val.lt.-this%right_operand%val(2,1) .or. &
         this%left_operand%val.gt.this%right_operand%val(2,1) &
    )
       output = upstream_grad * this%right_operand%val(1,1)
    elsewhere
       output = upstream_grad
    end where

  end subroutine get_partial_piecewise_val
!###############################################################################


!###############################################################################
  module function softmax_array(input, dim) result(output)
    implicit none
    class(array_type), intent(in), target :: input
    integer, intent(in) :: dim
    type(array_type), pointer :: output

    integer :: i

    output => input%create_result()
    if(dim.eq.1)then
       do i = 1, size(input%val, 1)
          output%val(i, :) = exp(input%val(i, :) - maxval(input%val(i,:)))
          output%val(i, :) = output%val(i, :) / sum(output%val(i, :))
       end do
    elseif(dim.eq.2)then
       do i = 1, size(input%val, 2)
          output%val(:, i) = exp(input%val(:, i) - maxval(input%val(:, i)))
          output%val(:, i) = output%val(:, i) / sum(output%val(:, i))
       end do
    else
       call stop_program("softmax_array: Unsupported dimension")
    end if
    allocate(output%int_meta1d(1))
    output%int_meta1d(1) = dim

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_softmax
    output%get_partial_left_val => get_partial_softmax_val
    output%get_partial_left_val_sum => get_partial_softmax_val_sum
    if(input%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward
       call set_operation(output, 'softmax')
       output%left_operand => canonical(input)
    end if

  end function softmax_array
!-------------------------------------------------------------------------------
  function get_partial_softmax(this, upstream_grad) result(output)
    !! Get partial derivative of softmax activation
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output
    type(array_type), pointer :: ptr

    integer :: dim

    if(this%int_meta1d(1).eq.1)then
       dim = 2
    else
       dim = 1
    end if
    ! ptr => this * upstream_grad
    ! ptr => ptr - this * sum(ptr, dim=dim)
    ptr => softmax_reverse_array(this, upstream_grad, this%int_meta1d(1))
    call output%assign_replacing_history(ptr)

  end function get_partial_softmax
!-------------------------------------------------------------------------------
  pure subroutine get_partial_softmax_val(this, upstream_grad, output)
    !! Get partial derivative of softmax activation (in-place version)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: s, dim

    if(this%int_meta1d(1).eq.1)then
       dim = 2
    else
       dim = 1
    end if
    output = this%val * upstream_grad
    if(dim.eq.1)then
       do s = 1, size(this%val, 2)
          output(:, s) = output(:, s) - this%val(:, s) * sum(output(:, s))
       end do
    elseif(dim.eq.2)then
       do s = 1, size(this%val, 1)
          output(s, :) = output(s, :) - this%val(s, :) * sum(output(s, :))
       end do
    end if
  end subroutine get_partial_softmax_val
!-------------------------------------------------------------------------------
  subroutine get_partial_softmax_val_sum(this, upstream_grad, output)
    !! Get partial derivative of softmax activation (in-place version, summed over samples)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: s, i, ib, iend, nfeat, nsamp, nth
    real(real32) :: dot
    real(real32), dimension(:), allocatable :: dots

    output = 0.0_real32
    nth = effective_threads(this)
    if(nth <= 1)then
       if(this%int_meta1d(1) .eq. 1)then
          nsamp = size(this%val,1)
          nfeat = size(this%val,2)
          do s = 1, nsamp
             ! compute g·y
             dot = 0.0_real32
             do i = 1, nfeat
                dot = dot + upstream_grad(s,i) * this%val(s,i)
             end do
             ! accumulate reduced gradient
             do concurrent( i = 1 : nfeat )
                output(i) = output(i) + this%val(s,i) * (upstream_grad(s,i) - dot)
             end do
          end do
       else
          nsamp = size(this%val,2)
          nfeat = size(this%val,1)
          do s = 1, nsamp
             dot = 0.0_real32
             do i = 1, nfeat
                dot = dot + upstream_grad(i,s) * this%val(i,s)
             end do
             do concurrent( i = 1 : nfeat )
                output(i) = output(i) + this%val(i,s) * (upstream_grad(i,s) - dot)
             end do
          end do
       end if
    else
       if(this%int_meta1d(1) .eq. 1)then
          nsamp = size(this%val,1)
          nfeat = size(this%val,2)
       else
          nsamp = size(this%val,2)
          nfeat = size(this%val,1)
       end if
       allocate(dots(nsamp))

       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nsamp > 1) private(dot)
       do s = 1, nsamp
          dot = 0.0_real32
          if(this%int_meta1d(1) .eq. 1)then
             do i = 1, nfeat
                dot = dot + upstream_grad(s,i) * this%val(s,i)
             end do
          else
             do i = 1, nfeat
                dot = dot + upstream_grad(i,s) * this%val(i,s)
             end do
          end if
          dots(s) = dot
       end do
       !$omp end parallel do

       ! Each feature accumulates samples in ascending order; blocks keep the
       ! inner element run contiguous.
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nfeat > 1) private(ib, iend, s, i)
       do ib = 1, nfeat, 128
          iend = min(nfeat, ib + 127)
          if(this%int_meta1d(1) .eq. 1)then
             do s = 1, nsamp
                do i = ib, iend
                   output(i) = output(i) + this%val(s,i) * &
                        (upstream_grad(s,i) - dots(s))
                end do
             end do
          else
             do s = 1, nsamp
                do i = ib, iend
                   output(i) = output(i) + this%val(i,s) * &
                        (upstream_grad(i,s) - dots(s))
                end do
             end do
          end if
       end do
       !$omp end parallel do
       deallocate(dots)
    end if
  end subroutine get_partial_softmax_val_sum
!###############################################################################


!###############################################################################
  module function topk_renorm_array(input, top_k) result(output)
    !! Keep the largest `top_k` probabilities per sample and renormalise.
    !!
    !! The forward pass stores the selection mask on the result node. The
    !! backward pass treats that mask as constant and differentiates only the
    !! selected probabilities, so gradients reach the upstream router weights.
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    !! Input probabilities, [num_experts, tokens]
    integer, intent(in) :: top_k
    !! Number of experts to keep per token
    type(array_type), pointer :: output
    !! Masked and renormalised probabilities

    ! Local variables
    integer :: s, kk, idx(1)
    !! Token index and selected expert index
    real(real32) :: total
    !! Sum of the selected probabilities

    if(top_k .lt. 1 .or. top_k .gt. size(input%val,1))then
       call stop_program( &
            "topk_renorm: top_k must be between 1 and num_experts" &
       )
       output => input%create_result()
       return
    end if

    output => input%create_result()
    allocate(output%mask(size(input%val,1), size(input%val,2)))
    output%mask = .false.

    do s = 1, size(input%val, 2)
       do kk = 1, top_k
          idx = maxloc(input%val(:,s), mask=.not.output%mask(:,s))
          output%mask(idx(1),s) = .true.
       end do
       total = sum(input%val(:,s), mask=output%mask(:,s))
       output%val(:,s) = 0._real32
       where(output%mask(:,s))
          output%val(:,s) = input%val(:,s) / total
       end where
    end do

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_topk_renorm
    output%get_partial_left_val => get_partial_topk_renorm_val
    output%get_partial_left_val_sum => get_partial_topk_renorm_val_sum
    if(input%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward
       call set_operation(output, 'topk_renorm')
       output%left_operand => canonical(input)
    end if

  end function topk_renorm_array
!-------------------------------------------------------------------------------
  function get_partial_topk_renorm(this, upstream_grad) result(output)
    !! Get partial derivative of top-k renormalisation
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    call output%allocate(array_shape=shape(this%left_operand%val))
    call get_partial_topk_renorm_val(this, upstream_grad%val, output%val)

  end function get_partial_topk_renorm
!-------------------------------------------------------------------------------
  pure subroutine get_partial_topk_renorm_val(this, upstream_grad, output)
    !! Value-level partial derivative of the top-k renormalisation
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: s
    !! Sample/token index
    real(real32) :: total, dot
    !! Sum of selected probabilities and selected upstream dot product

    output = 0._real32
    if(.not.allocated(this%mask)) return
    do s = 1, size(upstream_grad, 2)
       total = sum(this%left_operand%val(:,s), mask=this%mask(:,s))
       dot = sum( &
            upstream_grad(:,s) * this%left_operand%val(:,s), &
            mask=this%mask(:,s) &
       )
       where(this%mask(:,s))
          output(:,s) = (upstream_grad(:,s) - dot / total) / total
       end where
    end do

  end subroutine get_partial_topk_renorm_val
!-------------------------------------------------------------------------------
  pure subroutine get_partial_topk_renorm_val_sum( &
       this, upstream_grad, output &
  )
    !! Sample-summed partial derivative of the top-k renormalisation
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: e, s
    !! Element and sample/token indices
    real(real32) :: total, dot
    !! Sum of selected probabilities and selected upstream dot product

    output = 0._real32
    if(.not.allocated(this%mask)) return
    do s = 1, size(upstream_grad, 2)
       total = sum(this%left_operand%val(:,s), mask=this%mask(:,s))
       dot = sum( &
            upstream_grad(:,s) * this%left_operand%val(:,s), &
            mask=this%mask(:,s) &
       )
       do e = 1, size(this%left_operand%val, 1)
          if(this%mask(e,s))then
             output(e) = output(e) + &
                  (upstream_grad(e,s) - dot / total) / total
          end if
       end do
    end do

  end subroutine get_partial_topk_renorm_val_sum
!###############################################################################


!###############################################################################
  module function moe_combine_array( &
       gates, experts, num_experts, num_features &
  ) result(output)
    !! Mixture-of-experts weighted sum
    !!
    !! Supports both athena tensor conventions:
    !! - rank-1 logical gates `[num_experts]` with tokens in `%val` columns;
    !! - rank-2 logical gates `[num_experts, tokens]` with one sequence per
    !!   sample column.
    !!
    !! `experts` stacks the expert outputs along the first logical dimension.
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: gates
    !! Router gates
    class(array_type), intent(in), target :: experts
    !! Stacked expert outputs
    integer, intent(in) :: num_experts
    !! Number of experts
    integer, intent(in) :: num_features
    !! Number of features per expert
    type(array_type), pointer :: output
    !! Combined output

    ! Local variables
    integer :: e, f, s, t
    !! Expert, feature, token, and sample indices
    integer :: index_gate, index_expert, index_output
    !! Packed component indices
    integer :: num_tokens, num_samples
    !! Token and sample counts
    logical :: rank2
    !! Whether the operands use rank-2 logical shapes
    real(real32) :: acc
    !! Accumulated weighted sum

    rank2 = size(gates%shape) .gt. 1

    if(rank2)then
       if(size(gates%shape) .ne. 2)then
          call stop_program("moe_combine: gates must be rank 1 or 2")
          output => gates%create_result()
          return
       end if
       if(gates%shape(1) .ne. num_experts)then
          call stop_program("moe_combine: gate shape does not match num_experts")
          output => gates%create_result()
          return
       end if
       num_tokens = gates%shape(2)
       num_samples = size(gates%val, 2)
       if(size(gates%val,1) .ne. num_experts*num_tokens)then
          call stop_program("moe_combine: gate storage does not match its shape")
          output => gates%create_result()
          return
       end if
       if(size(experts%val,1) .ne. num_experts*num_features*num_tokens)then
          call stop_program( &
               "moe_combine: stacked expert shape does not match dimensions" &
          )
          output => gates%create_result()
          return
       end if
       if(size(experts%val,2) .ne. num_samples)then
          call stop_program( &
               "moe_combine: gates and experts must have the same sample count" &
          )
          output => gates%create_result()
          return
       end if

       output => gates%create_result([num_features, num_tokens, num_samples])
       allocate(output%int_meta1d(4))
       output%int_meta1d = [num_experts, num_features, num_tokens, 1]

       do s = 1, num_samples
          do t = 1, num_tokens
             do f = 1, num_features
                acc = 0._real32
                do e = 1, num_experts
                   index_gate = e + (t-1)*num_experts
                   index_expert = (e-1)*num_features*num_tokens + f + &
                        (t-1)*num_features
                   acc = acc + gates%val(index_gate,s) * &
                        experts%val(index_expert,s)
                end do
                index_output = f + (t-1)*num_features
                output%val(index_output,s) = acc
             end do
          end do
       end do
    else
       if(size(gates%val,1) .ne. num_experts)then
          call stop_program("moe_combine: gate shape does not match num_experts")
          output => gates%create_result()
          return
       end if
       num_tokens = size(gates%val,2)
       num_samples = num_tokens
       if(size(experts%val,1) .ne. num_experts*num_features)then
          call stop_program( &
               "moe_combine: stacked expert shape does not match dimensions" &
          )
          output => gates%create_result()
          return
       end if
       if(size(experts%val,2) .ne. num_samples)then
          call stop_program( &
               "moe_combine: gates and experts must have the same sample count" &
          )
          output => gates%create_result()
          return
       end if

       output => gates%create_result([num_features, num_samples])
       allocate(output%int_meta1d(4))
       output%int_meta1d = [num_experts, num_features, num_tokens, 0]

       do s = 1, num_samples
          do f = 1, num_features
             acc = 0._real32
             do e = 1, num_experts
                acc = acc + gates%val(e,s) * &
                     experts%val((e-1)*num_features + f, s)
             end do
             output%val(f,s) = acc
          end do
       end do
    end if

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_moe_combine_left
    output%get_partial_right => get_partial_moe_combine_right
    output%get_partial_left_val => get_partial_moe_combine_left_val
    output%get_partial_right_val => get_partial_moe_combine_right_val
    output%get_partial_left_val_sum => get_partial_moe_combine_left_val_sum
    output%get_partial_right_val_sum => get_partial_moe_combine_right_val_sum
    if(gates%requires_grad .or. experts%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = gates%is_forward .or. experts%is_forward
       call set_operation(output, 'moe_combine')
       output%left_operand => canonical(gates)
       output%right_operand => canonical(experts)
    end if

  end function moe_combine_array
!-------------------------------------------------------------------------------
  function get_partial_moe_combine_left(this, upstream_grad) result(output)
    !! Get partial derivative with respect to the gates
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    call output%allocate(array_shape=shape(this%left_operand%val))
    call get_partial_moe_combine_left_val(this, upstream_grad%val, output%val)

  end function get_partial_moe_combine_left
!-------------------------------------------------------------------------------
  function get_partial_moe_combine_right(this, upstream_grad) result(output)
    !! Get partial derivative with respect to the stacked expert outputs
    implicit none

    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    call output%allocate(array_shape=shape(this%right_operand%val))
    call get_partial_moe_combine_right_val(this, upstream_grad%val, output%val)

  end function get_partial_moe_combine_right
!-------------------------------------------------------------------------------
  pure subroutine get_partial_moe_combine_left_val( &
       this, upstream_grad, output &
  )
    !! Value-level partial derivative with respect to the gates
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: e, f, s, t
    integer :: index_gate, index_expert, index_output
    integer :: num_experts, num_features, num_tokens
    logical :: rank2

    num_experts = this%int_meta1d(1)
    num_features = this%int_meta1d(2)
    num_tokens = this%int_meta1d(3)
    rank2 = this%int_meta1d(4) .ne. 0
    output = 0._real32

    if(rank2)then
       do s = 1, size(upstream_grad, 2)
          do t = 1, num_tokens
             do e = 1, num_experts
                do f = 1, num_features
                   index_gate = e + (t-1)*num_experts
                   index_expert = (e-1)*num_features*num_tokens + f + &
                        (t-1)*num_features
                   index_output = f + (t-1)*num_features
                   output(index_gate,s) = output(index_gate,s) + &
                        upstream_grad(index_output,s) * &
                        this%right_operand%val(index_expert,s)
                end do
             end do
          end do
       end do
    else
       do s = 1, size(upstream_grad, 2)
          do e = 1, num_experts
             do f = 1, num_features
                output(e,s) = output(e,s) + &
                     upstream_grad(f,s) * &
                     this%right_operand%val((e-1)*num_features + f, s)
             end do
          end do
       end do
    end if

  end subroutine get_partial_moe_combine_left_val
!-------------------------------------------------------------------------------
  pure subroutine get_partial_moe_combine_right_val( &
       this, upstream_grad, output &
  )
    !! Value-level partial derivative with respect to the stacked experts
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: e, f, s, t
    integer :: index_gate, index_expert, index_output
    integer :: num_experts, num_features, num_tokens
    logical :: rank2

    num_experts = this%int_meta1d(1)
    num_features = this%int_meta1d(2)
    num_tokens = this%int_meta1d(3)
    rank2 = this%int_meta1d(4) .ne. 0
    output = 0._real32

    if(rank2)then
       do s = 1, size(upstream_grad, 2)
          do t = 1, num_tokens
             do e = 1, num_experts
                do f = 1, num_features
                   index_gate = e + (t-1)*num_experts
                   index_expert = (e-1)*num_features*num_tokens + f + &
                        (t-1)*num_features
                   index_output = f + (t-1)*num_features
                   output(index_expert,s) = &
                        this%left_operand%val(index_gate,s) * &
                        upstream_grad(index_output,s)
                end do
             end do
          end do
       end do
    else
       do s = 1, size(upstream_grad, 2)
          do e = 1, num_experts
             do f = 1, num_features
                output((e-1)*num_features + f, s) = &
                     this%left_operand%val(e,s) * upstream_grad(f,s)
             end do
          end do
       end do
    end if

  end subroutine get_partial_moe_combine_right_val
!-------------------------------------------------------------------------------
  pure subroutine get_partial_moe_combine_left_val_sum( &
       this, upstream_grad, output &
  )
    !! Sample-summed partial derivative with respect to the gates
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: e, f, s, t
    integer :: index_expert, index_output
    integer :: num_experts, num_features, num_tokens
    logical :: rank2

    num_experts = this%int_meta1d(1)
    num_features = this%int_meta1d(2)
    num_tokens = this%int_meta1d(3)
    rank2 = this%int_meta1d(4) .ne. 0
    output = 0._real32

    if(rank2)then
       do s = 1, size(upstream_grad, 2)
          do t = 1, num_tokens
             do e = 1, num_experts
                do f = 1, num_features
                   index_expert = (e-1)*num_features*num_tokens + f + &
                        (t-1)*num_features
                   index_output = f + (t-1)*num_features
                   output(e + (t-1)*num_experts) = &
                        output(e + (t-1)*num_experts) + &
                        upstream_grad(index_output,s) * &
                        this%right_operand%val(index_expert,s)
                end do
             end do
          end do
       end do
    else
       do s = 1, size(upstream_grad, 2)
          do e = 1, num_experts
             do f = 1, num_features
                output(e) = output(e) + &
                     upstream_grad(f,s) * &
                     this%right_operand%val((e-1)*num_features + f, s)
             end do
          end do
       end do
    end if

  end subroutine get_partial_moe_combine_left_val_sum
!-------------------------------------------------------------------------------
  pure subroutine get_partial_moe_combine_right_val_sum( &
       this, upstream_grad, output &
  )
    !! Sample-summed partial derivative with respect to the stacked experts
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: e, f, s, t
    integer :: index_gate, index_expert, index_output
    integer :: num_experts, num_features, num_tokens
    logical :: rank2

    num_experts = this%int_meta1d(1)
    num_features = this%int_meta1d(2)
    num_tokens = this%int_meta1d(3)
    rank2 = this%int_meta1d(4) .ne. 0
    output = 0._real32

    if(rank2)then
       do s = 1, size(upstream_grad, 2)
          do t = 1, num_tokens
             do e = 1, num_experts
                do f = 1, num_features
                   index_gate = e + (t-1)*num_experts
                   index_expert = (e-1)*num_features*num_tokens + f + &
                        (t-1)*num_features
                   index_output = f + (t-1)*num_features
                   output(index_expert) = output(index_expert) + &
                        this%left_operand%val(index_gate,s) * &
                        upstream_grad(index_output,s)
                end do
             end do
          end do
       end do
    else
       do s = 1, size(upstream_grad, 2)
          do e = 1, num_experts
             do f = 1, num_features
                output((e-1)*num_features + f) = &
                     output((e-1)*num_features + f) + &
                     this%left_operand%val(e,s) * upstream_grad(f,s)
             end do
          end do
       end do
    end if

  end subroutine get_partial_moe_combine_right_val_sum
!###############################################################################


!###############################################################################
  module function swish_array(input, beta) result(output)
    !! Swish activation function
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    real(real32), intent(in) :: beta
    type(array_type), pointer :: output
    type(array_type), pointer :: b_array

    output => input%create_result()
    output%val = input%val * (1._real32 / (1._real32 + exp(-beta * input%val)))

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_swish
    output%get_partial_left_val => get_partial_swish_val
    if(input%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward
       call set_operation(output, 'swish')
       output%left_operand => canonical(input)
    end if
    b_array => input%create_result([1, 1])
    b_array%is_sample_dependent = .false.
    b_array%is_scalar = .true.
    b_array%requires_grad = .false.
    b_array%val(1,1) = beta
    output%right_operand => canonical(b_array)

  end function swish_array
!-------------------------------------------------------------------------------
  function get_partial_swish(this, upstream_grad) result(output)
    !! Get partial derivative of swish activation
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    type(array_type), pointer :: ptr
    type(array_type), pointer :: exp_term

    exp_term => exp(this%right_operand%val(1,1) * this%left_operand)

    ptr => upstream_grad * exp_term * ( &
         this%right_operand%val(1,1) * this%left_operand + &
         exp_term + 1._real32 &
    ) / ( ( exp_term + 1._real32 )**2._real32 )

    call output%assign_replacing_history(ptr)
  end function get_partial_swish
!-------------------------------------------------------------------------------
  pure subroutine get_partial_swish_val(this, upstream_grad, output)
    !! Get partial derivative of swish activation (in-place version)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    real(real32), dimension(size(this%val,1), size(this%val,2)) :: exp_term

    exp_term = exp(this%right_operand%val(1,1) * this%left_operand%val)
    output = upstream_grad * exp_term * ( &
         this%right_operand%val(1,1) * this%left_operand%val + &
         exp_term + 1._real32 &
    ) / ( ( exp_term + 1._real32 )**2._real32 )

  end subroutine get_partial_swish_val
!###############################################################################


!###############################################################################
  module function softplus_array(input) result(output)
    !! Softplus activation function using a numerically stable formulation
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    !! Input tensor
    type(array_type), pointer :: output
    !! Softplus output tensor

    ! Local variables
    integer :: i, s
    !! Element and sample indices
    real(real32) :: x
    !! Current input value

    output => input%create_result()
    do concurrent(s = 1:size(input%val,2), i = 1:size(input%val,1))
       x = input%val(i,s)
       output%val(i,s) = max(x,0.0_real32) + log(1.0_real32 + exp(-abs(x)))
    end do

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_softplus
    output%get_partial_left_val => get_partial_softplus_val
    if(input%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward
       call set_operation(output, 'softplus')
       output%left_operand => canonical(input)
    end if

  end function softplus_array
!-------------------------------------------------------------------------------
  function get_partial_softplus(this, upstream_grad) result(output)
    !! Get partial derivative of softplus activation
    implicit none

    ! Arguments
    class(array_type), intent(inout) :: this
    !! Forward result node
    type(array_type), intent(in) :: upstream_grad
    !! Upstream gradient
    type(array_type) :: output
    !! Gradient output

    call output%allocate(array_shape=shape(this%left_operand%val))
    call get_partial_softplus_val(this, upstream_grad%val, output%val)

  end function get_partial_softplus
!-------------------------------------------------------------------------------
  pure subroutine get_partial_softplus_val(this, upstream_grad, output)
    !! Get partial derivative of softplus activation (in-place version)
    implicit none

    ! Arguments
    class(array_type), intent(in) :: this
    !! Forward result node
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    !! Upstream gradient
    real(real32), dimension(:,:), intent(out) :: output
    !! Gradient output

    output = upstream_grad * 0.5_real32 * &
         (1.0_real32 + tanh(0.5_real32*this%left_operand%val))

  end subroutine get_partial_softplus_val
!###############################################################################


!###############################################################################
  module function softplus_scaled_array(input, beta, threshold) result(output)
    !! Softplus activation with adjustable beta and a linear threshold
    !!
    !! The threshold is always applied in pre-activation units; zero is a valid
    !! cutoff that linearises the entire positive region.
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: input
    !! Input tensor
    real(real32), intent(in) :: beta, threshold
    !! Softplus beta parameter and linear-region threshold
    type(array_type), pointer :: output
    !! Softplus output tensor
    type(array_type), pointer :: b_array
    !! Scalar node holding beta for the backward pass

    ! Local variables
    integer :: i, s
    !! Element and sample indices
    real(real32) :: x
    !! Current input value

    if(beta <= 0.0_real32)then
       call stop_program("softplus: beta must be positive")
       output => input%create_result()
       return
    end if

    if(abs(beta - 1.0_real32) <= 1.0e-6_real32 .and. &
         abs(threshold - 20.0_real32) <= 1.0e-6_real32)then
       ! Default beta=1, threshold=20: the stable fast path is numerically
       ! identical in real32 and avoids the mask/allocation.
       output => softplus_array(input)
       return
    end if

    output => input%create_result()
    allocate(output%mask(size(input%val,1), size(input%val,2)))
    do concurrent(s = 1:size(input%val,2), i = 1:size(input%val,1))
       x = input%val(i,s)
       if(beta*x > threshold)then
          output%val(i,s) = x
          output%mask(i,s) = .true.
       else
          output%val(i,s) = max(x,0.0_real32) + &
               log(1.0_real32 + exp(-abs(beta*x))) / beta
          output%mask(i,s) = .false.
       end if
    end do

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_softplus_scaled
    output%get_partial_left_val => get_partial_softplus_scaled_val
    if(input%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = input%is_forward
       call set_operation(output, 'softplus')
       output%left_operand => canonical(input)
    end if
    b_array => input%create_result([1, 1])
    b_array%is_sample_dependent = .false.
    b_array%is_scalar = .true.
    b_array%requires_grad = .false.
    b_array%val(1,1) = beta
    output%right_operand => canonical(b_array)

  end function softplus_scaled_array
!-------------------------------------------------------------------------------
  function get_partial_softplus_scaled(this, upstream_grad) result(output)
    !! Get partial derivative of scaled softplus activation
    implicit none

    ! Arguments
    class(array_type), intent(inout) :: this
    !! Forward result node
    type(array_type), intent(in) :: upstream_grad
    !! Upstream gradient
    type(array_type) :: output
    !! Gradient output

    type(array_type), pointer :: sig
    !! Sigmoid gradient
    type(array_type), pointer :: ptr
    !! Selected gradient

    sig => upstream_grad * 0.5_real32 * &
         (1.0_real32 + tanh(0.5_real32 * this%right_operand%val(1,1) * &
              this%left_operand))
    if(allocated(this%mask))then
       ptr => merge(upstream_grad, sig, this%mask)
    else
       ptr => sig
    end if
    call output%assign_replacing_history(ptr)

  end function get_partial_softplus_scaled
!-------------------------------------------------------------------------------
  pure subroutine get_partial_softplus_scaled_val(this, upstream_grad, output)
    !! Get partial derivative of scaled softplus activation (in-place version)
    implicit none

    ! Arguments
    class(array_type), intent(in) :: this
    !! Forward result node
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    !! Upstream gradient
    real(real32), dimension(:,:), intent(out) :: output
    !! Gradient output

    real(real32), dimension(size(this%val,1), size(this%val,2)) :: sig
    !! Sigmoid gradient

    sig = upstream_grad * 0.5_real32 * &
         (1.0_real32 + tanh(0.5_real32 * this%right_operand%val(1,1) * &
              this%left_operand%val))
    if(allocated(this%mask))then
       output = merge(upstream_grad, sig, this%mask)
    else
       output = sig
    end if

  end subroutine get_partial_softplus_scaled_val
!###############################################################################


!###############################################################################
  function softmax_reverse_array(softmax, gradient, dim) result(output)
    !! Softmax function for reverse mode autodiff
    implicit none
    class(array_type), intent(in), target :: softmax
    class(array_type), intent(in), target :: gradient
    integer, intent(in) :: dim
    type(array_type), pointer :: output

    integer :: i
    real(real32), dimension(size(softmax%val,1), size(softmax%val,2)) :: temp_val


    output => softmax%create_result()
    temp_val = gradient%val * softmax%val
    if(dim.eq.1)then
       do concurrent(i=1:size(softmax%val,1))
          temp_val(i, :) = temp_val(i, :) - softmax%val(i, :) * sum(temp_val(i, :))
       end do
    elseif(dim.eq.2)then
       do concurrent(i=1:size(softmax%val,2))
          temp_val(:, i) = temp_val(:, i) - softmax%val(:, i) * sum(temp_val(:, i))
       end do
    else
       call stop_program("softmax_reverse_array: Unsupported dimension")
    end if
    output%val = temp_val
    output%int_meta1d = [dim]

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_softmax_reverse_left
    output%get_partial_left_val => get_partial_softmax_reverse_left_val
    output%get_partial_right => get_partial_softmax_reverse_right
    output%get_partial_right_val => get_partial_softmax_reverse_right_val
    if(softmax%requires_grad .or. gradient%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = softmax%is_forward .or. gradient%is_forward
       call set_operation(output, 'softmax_reverse')
       output%left_operand => canonical(softmax)
       output%right_operand => canonical(gradient)
    end if

  end function softmax_reverse_array
!-------------------------------------------------------------------------------
  function get_partial_softmax_reverse_left(this, upstream_grad) result(output)
    !! Get partial derivative of softmax reverse operation
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    type(array_type), pointer :: sum_yg, sum_yu
    type(array_type), pointer :: ptr

    sum_yg => sum(this%left_operand * this%right_operand, dim=this%int_meta1d(1))
    sum_yu => sum(this%left_operand * upstream_grad, dim=this%int_meta1d(1))

    ptr => upstream_grad * (this%right_operand - sum_yg) - this%right_operand * sum_yu
    call output%assign_replacing_history(ptr)

  end function get_partial_softmax_reverse_left
!-------------------------------------------------------------------------------
  function get_partial_softmax_reverse_right(this, upstream_grad) result(output)
    !! Get partial derivative of softmax reverse operation
    implicit none
    class(array_type), intent(inout) :: this
    type(array_type), intent(in) :: upstream_grad
    type(array_type) :: output

    type(array_type), pointer :: ptr

    ptr => ( &
         upstream_grad - &
         sum(this%left_operand * upstream_grad, dim=this%int_meta1d(1)) &
    ) * this%left_operand
    call output%assign_replacing_history(ptr)

  end function get_partial_softmax_reverse_right
!-------------------------------------------------------------------------------
  pure subroutine get_partial_softmax_reverse_left_val(this, upstream_grad, output)
    !! Get partial derivative of softmax reverse operation (in-place version)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: dim, i
    real(real32), dimension(size(this%val,3-this%int_meta1d(1))) :: sum_yg
    real(real32), dimension(size(this%val,3-this%int_meta1d(1))) :: sum_yu

    dim = this%int_meta1d(1)
    sum_yg = sum(this%left_operand%val * this%right_operand%val, dim=dim)
    sum_yu = sum(this%left_operand%val * upstream_grad, dim=dim)

    if(dim.eq.1)then
       do concurrent(i=1:size(this%val,2))
          output(:, i) = &
               upstream_grad(:, i) * (this%right_operand%val(:, i) - sum_yg(i)) - &
               this%right_operand%val(:, i) * sum_yu(i)
       end do
    else
       do concurrent(i=1:size(this%val,1))
          output(i, :) = &
               upstream_grad(i, :) * (this%right_operand%val(i, :) - sum_yg(i)) - &
               this%right_operand%val(i, :) * sum_yu(i)
       end do
    end if

  end subroutine get_partial_softmax_reverse_left_val
!-------------------------------------------------------------------------------
  pure subroutine get_partial_softmax_reverse_right_val(this, upstream_grad, output)
    !! Get partial derivative of softmax reverse operation (in-place version)
    implicit none
    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    integer :: dim, i
    real(real32), dimension(size(this%val,3-this%int_meta1d(1))) :: sum_yu

    dim = this%int_meta1d(1)
    if(dim.eq.1)then
       sum_yu = sum(this%left_operand%val * upstream_grad, dim=dim)
       do concurrent(i=1:size(this%val,1))
          output(i, :) = upstream_grad(i, :) - sum_yu(i) * this%left_operand%val(i, :)
       end do
    else
       sum_yu = sum(this%left_operand%val * upstream_grad, dim=dim)
       do concurrent(i=1:size(this%val,2))
          output(:, i) = upstream_grad(:, i) - sum_yu(i) * this%left_operand%val(:, i)
       end do
    end if
  end subroutine get_partial_softmax_reverse_right_val
!###############################################################################

end submodule athena__diffstruc_extd_submodule
