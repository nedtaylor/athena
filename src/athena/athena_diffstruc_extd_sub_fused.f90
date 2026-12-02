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
    integer :: i, j, k, s, idx
    integer :: block, nchan, post
    real(real32) :: value

    call fused_layout(input, bias, dim, block, nchan, post)

    output => input%create_result()
    allocate(output%indices(1))
    output%indices(1) = dim

    if(input%requires_grad .or. bias%requires_grad)then
       allocate(output%mask(size(input%val,1), size(input%val,2)))
    end if

    if(block == 1 .and. post == 1)then
       if(allocated(output%mask))then
          do s = 1, size(input%val, 2)
             do i = 1, nchan
                value = input%val(i,s) + bias%val(i,1)
                output%val(i,s) = max(value, 0._real32)
                output%mask(i,s) = value >= 0._real32
             end do
          end do
       else
          do s = 1, size(input%val, 2)
             do i = 1, nchan
                output%val(i,s) = max(input%val(i,s) + bias%val(i,1), 0._real32)
             end do
          end do
       end if
    else
       do s = 1, size(input%val, 2)
          do k = 1, post
             do j = 1, nchan
                idx = (j - 1) * block + (k - 1) * block * nchan
                if(allocated(output%mask))then
                   do i = 1, block
                      value = input%val(idx+i,s) + bias%val(j,1)
                      output%val(idx+i,s) = max(value, 0._real32)
                      output%mask(idx+i,s) = value >= 0._real32
                   end do
                else
                   do i = 1, block
                      output%val(idx+i,s) = max( &
                           input%val(idx+i,s) + bias%val(j,1), 0._real32 &
                      )
                   end do
                end if
             end do
          end do
       end do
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
    !! Add a bias broadcast over dimension dim and apply softmax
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
    integer :: i, j, k, s, idx
    integer :: block, nchan, post
    real(real32) :: maximum

    call fused_layout(input, bias, dim, block, nchan, post)

    output => input%create_result()
    allocate(output%indices(1))
    output%indices(1) = dim

    if(block == 1 .and. post == 1)then
       do s = 1, size(input%val, 2)
          do i = 1, nchan
             output%val(i,s) = input%val(i,s) + bias%val(i,1)
          end do
       end do
    else
       do s = 1, size(input%val, 2)
          do k = 1, post
             do j = 1, nchan
                idx = (j - 1) * block + (k - 1) * block * nchan
                do i = 1, block
                   output%val(idx+i,s) = input%val(idx+i,s) + bias%val(j,1)
                end do
             end do
          end do
       end do
    end if

    do s = 1, size(output%val, 2)
       maximum = maxval(output%val(:,s))
       output%val(:,s) = exp(output%val(:,s) - maximum)
       output%val(:,s) = output%val(:,s) / sum(output%val(:,s))
    end do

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
  subroutine fused_layout(input, bias, dim, block, nchan, post)
    !! Validate the operands and return the bias broadcast geometry.
    implicit none

    ! Arguments
    class(array_type), intent(in) :: input
    !! Input values
    class(array_type), intent(in) :: bias
    !! Bias values
    integer, intent(in) :: dim
    !! Logical dimension the bias applies to
    integer, intent(out) :: block
    !! Elements sharing one bias value
    integer, intent(out) :: nchan
    !! Number of bias values
    integer, intent(out) :: post
    !! Repeats of the bias block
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

    block = 1
    do d = 1, dim - 1
       block = block * input%shape(d)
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
    if(block * nchan * post /= size(input%val, 1))then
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
    real(real32), dimension(:,:), intent(in) :: upstream_grad
    real(real32), dimension(:,:), intent(out) :: output

    if(allocated(this%mask))then
       output = merge(upstream_grad, 0._real32, this%mask)
    else
       output = upstream_grad
    end if

  end subroutine get_partial_relu_left_val
!###############################################################################


!###############################################################################
  subroutine get_partial_relu_left_val_sum(this, upstream_grad, output)
    !! Sample-summed ReLU vector-Jacobian product with respect to the input
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, s

    output = 0._real32
    if(allocated(this%mask))then
       do s = 1, size(upstream_grad, 2)
          do i = 1, size(upstream_grad, 1)
             if(this%mask(i,s)) output(i) = output(i) + upstream_grad(i,s)
          end do
       end do
    else
       do s = 1, size(upstream_grad, 2)
          do i = 1, size(upstream_grad, 1)
             output(i) = output(i) + upstream_grad(i,s)
          end do
       end do
    end if

  end subroutine get_partial_relu_left_val_sum
!###############################################################################


!###############################################################################
  subroutine get_partial_relu_right_val(this, upstream_grad, output)
    !! ReLU partial with respect to the bias for one buffered call
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), intent(in) :: upstream_grad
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
    real(real32), dimension(:,:), intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, j, k, s, idx
    integer :: block, nchan, post
    real(real32) :: accumulator

    call fused_layout( &
         this%left_operand, this%right_operand, this%indices(1), &
         block, nchan, post &
    )
    output = 0._real32

    if(block == 1 .and. post == 1)then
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
                idx = (j - 1) * block + (k - 1) * block * nchan
                accumulator = 0._real32
                if(allocated(this%mask))then
                   do i = 1, block
                      if(this%mask(idx+i,s)) &
                           accumulator = accumulator + upstream_grad(idx+i,s)
                   end do
                else
                   do i = 1, block
                      accumulator = accumulator + upstream_grad(idx+i,s)
                   end do
                end if
                output(j) = output(j) + accumulator
             end do
          end do
       end do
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
    real(real32), dimension(:,:), intent(in) :: upstream_grad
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
    real(real32), dimension(:,:), intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, s
    real(real32) :: dot

    output = 0._real32
    do s = 1, size(upstream_grad, 2)
       dot = 0._real32
       do i = 1, size(upstream_grad, 1)
          dot = dot + this%val(i,s) * upstream_grad(i,s)
       end do
       do i = 1, size(upstream_grad, 1)
          output(i) = output(i) + this%val(i,s) * &
               (upstream_grad(i,s) - dot)
       end do
    end do

  end subroutine get_partial_softmax_left_val_sum
!###############################################################################


!###############################################################################
  subroutine get_partial_softmax_right_val(this, upstream_grad, output)
    !! Softmax partial with respect to the bias for one buffered call
    implicit none

    class(array_type), intent(in) :: this
    real(real32), dimension(:,:), intent(in) :: upstream_grad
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
    real(real32), dimension(:,:), intent(in) :: upstream_grad
    real(real32), dimension(:), intent(out) :: output

    integer :: i, j, k, s, idx
    integer :: block, nchan, post
    real(real32) :: dot, accumulator

    call fused_layout( &
         this%left_operand, this%right_operand, this%indices(1), &
         block, nchan, post &
    )
    output = 0._real32

    if(block == 1 .and. post == 1)then
       do s = 1, size(upstream_grad, 2)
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
       do s = 1, size(upstream_grad, 2)
          dot = 0._real32
          do i = 1, size(upstream_grad, 1)
             dot = dot + this%val(i,s) * upstream_grad(i,s)
          end do
          do k = 1, post
             do j = 1, nchan
                idx = (j - 1) * block + (k - 1) * block * nchan
                accumulator = 0._real32
                do i = 1, block
                   accumulator = accumulator + this%val(idx+i,s) * &
                        (upstream_grad(idx+i,s) - dot)
                end do
                output(j) = output(j) + accumulator
             end do
          end do
       end do
    end if

  end subroutine get_partial_softmax_right_val_sum
!###############################################################################

end submodule athena__diffstruc_extd_submodule_fused
