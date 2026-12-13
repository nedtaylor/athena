submodule (athena__diffstruc_extd) athena__diffstruc_extd_submodule_attention
  !! Submodule containing the multi-head self-attention operation
  use coreutils, only: stop_program

contains

!###############################################################################
  module function multihead_attention_array( &
       qkv, num_heads, head_dim, causal &
  ) result(output)
    !! Multi-head scaled dot-product self-attention
    !!
    !! `qkv` stores the fused Q, K and V projections for every token:
    !! rows `1:N` are Q, `N+1:2N` are K, and `2N+1:3N` are V, where
    !! `N = num_heads * head_dim`. Every column is one token.
    implicit none

    ! Arguments
    class(array_type), intent(in), target :: qkv
    !! Fused QKV tensor, [3*num_heads*head_dim, seq_len]
    integer, intent(in) :: num_heads
    !! Number of attention heads
    integer, intent(in) :: head_dim
    !! Feature dimension of each head
    logical, intent(in) :: causal
    !! Whether to apply a causal mask
    type(array_type), pointer :: output
    !! Attention result, [num_heads*head_dim, seq_len]

    ! Local variables
    integer :: num_outputs
    !! Number of output features
    integer :: seq_len
    !! Number of tokens

    if(num_heads .lt. 1 .or. head_dim .lt. 1)then
       call stop_program("multihead_attention: invalid head dimensions")
       output => qkv%create_result()
       return
    end if

    num_outputs = num_heads * head_dim
    seq_len = size(qkv%val, 2)
    if(size(qkv%val,1) .ne. 3*num_outputs)then
       call stop_program( &
            "multihead_attention: qkv first dimension does not match heads" &
       )
       output => qkv%create_result()
       return
    end if

    output => qkv%create_result([num_outputs, seq_len])
    call attention_forward( &
         qkv%val, num_heads, head_dim, causal, output%val &
    )

    allocate(output%int_meta1d(4))
    output%int_meta1d(1) = num_heads
    output%int_meta1d(2) = head_dim
    output%int_meta1d(3) = seq_len
    if(causal)then
       output%int_meta1d(4) = 1
    else
       output%int_meta1d(4) = 0
    end if

    output%value_partial_ok = .true.
    output%get_partial_left => get_partial_multihead_attention_left
    output%get_partial_left_val => get_partial_multihead_attention_left_val
    if(qkv%requires_grad)then
       output%requires_grad = .true.
       output%is_forward = qkv%is_forward
       call set_operation(output, 'multihead_attention')
       output%left_operand => canonical(qkv)
    end if

  end function multihead_attention_array
!###############################################################################


!###############################################################################
  function get_partial_multihead_attention_left( &
       this, upstream_grad &
  ) result(output)
    !! Graph-building partial of multi-head attention with respect to qkv
    implicit none

    ! Arguments
    class(array_type), intent(inout) :: this
    !! Forward result node containing the saved qkv operand and metadata
    type(array_type), intent(in) :: upstream_grad
    !! Upstream gradient
    type(array_type) :: output
    !! Gradient with respect to qkv

    call output%allocate(array_shape=shape(this%left_operand%val))
    call get_partial_multihead_attention_left_val( &
         this, upstream_grad%val, output%val &
    )

  end function get_partial_multihead_attention_left
!-------------------------------------------------------------------------------
  subroutine get_partial_multihead_attention_left_val( &
       this, upstream_grad, output &
  )
    !! Value-level partial of multi-head attention with respect to qkv
    implicit none

    ! Arguments
    class(array_type), intent(in) :: this
    !! Forward result node containing the saved qkv operand and metadata
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    !! Upstream gradient
    real(real32), dimension(:,:), intent(out) :: output
    !! Gradient with respect to qkv

    if(.not.allocated(this%int_meta1d))then
       call stop_program( &
            "multihead_attention: missing attention metadata" &
       )
       output = 0._real32
       return
    end if
    if(size(this%int_meta1d) .lt. 4)then
       call stop_program( &
            "multihead_attention: incomplete attention metadata" &
       )
       output = 0._real32
       return
    end if

    call attention_backward( &
         this%left_operand%val, upstream_grad, &
         this%int_meta1d(1), this%int_meta1d(2), &
         this%int_meta1d(4) .ne. 0, output &
    )

  end subroutine get_partial_multihead_attention_left_val
!###############################################################################


!###############################################################################
  subroutine attention_forward( &
       qkv, num_heads, head_dim, causal, output &
  )
    !! Forward scaled dot-product attention for every head and token
    implicit none

    ! Arguments
    real(real32), dimension(:,:), intent(in) :: qkv
    !! Fused QKV tensor, [3*N, seq_len]
    integer, intent(in) :: num_heads
    !! Number of heads
    integer, intent(in) :: head_dim
    !! Feature dimension per head
    logical, intent(in) :: causal
    !! Whether to apply a causal mask
    real(real32), dimension(:,:), intent(out) :: output
    !! Attention output, [N, seq_len]

    ! Local variables
    integer :: h, i, j, a
    !! Loop indices
    integer :: num_outputs, seq_len
    !! Tensor dimensions
    integer :: q_base, k_base, v_base, o_base
    !! Row offsets for each head
    real(real32) :: scale, score, max_score, total
    !! Attention scaling and softmax accumulators
    real(real32), allocatable, dimension(:) :: scores, weights
    !! Per-query scores and softmax weights

    num_outputs = num_heads * head_dim
    seq_len = size(qkv, 2)
    scale = 1.0_real32 / sqrt(real(head_dim, real32))
    allocate(scores(seq_len), weights(seq_len))
    output = 0._real32

    do h = 0, num_heads - 1
       q_base = h*head_dim
       k_base = num_outputs + h*head_dim
       v_base = 2*num_outputs + h*head_dim
       o_base = h*head_dim

       do i = 1, seq_len
          max_score = -huge(1.0_real32)
          do j = 1, seq_len
             if(causal .and. j .gt. i)then
                scores(j) = -huge(1.0_real32)
             else
                score = 0._real32
                do a = 1, head_dim
                   score = score + qkv(q_base + a, i) * &
                        qkv(k_base + a, j)
                end do
                score = score * scale
                scores(j) = score
                if(score .gt. max_score) max_score = score
             end if
          end do

          total = 0._real32
          do j = 1, seq_len
             if(causal .and. j .gt. i)then
                weights(j) = 0._real32
             else
                weights(j) = exp(scores(j) - max_score)
                total = total + weights(j)
             end if
          end do
          if(total .gt. 0._real32)then
             weights = weights / total
          else
             weights = 0._real32
          end if

          do a = 1, head_dim
             score = 0._real32
             do j = 1, seq_len
                score = score + weights(j) * qkv(v_base + a, j)
             end do
             output(o_base + a, i) = score
          end do
       end do
    end do

    deallocate(scores, weights)

  end subroutine attention_forward
!###############################################################################


!###############################################################################
  subroutine attention_backward( &
       qkv, upstream_grad, num_heads, head_dim, causal, dqkv &
  )
    !! Reverse-mode vector-Jacobian product for scaled dot-product attention
    implicit none

    ! Arguments
    real(real32), dimension(:,:), intent(in) :: qkv
    !! Fused QKV tensor from the forward pass
    real(real32), dimension(:,:), contiguous, intent(in) :: upstream_grad
    !! Upstream gradient, [N, seq_len]
    integer, intent(in) :: num_heads
    !! Number of heads
    integer, intent(in) :: head_dim
    !! Feature dimension per head
    logical, intent(in) :: causal
    !! Whether the forward pass used a causal mask
    real(real32), dimension(:,:), intent(out) :: dqkv
    !! Gradient with respect to qkv, [3*N, seq_len]

    ! Local variables
    integer :: h, i, j, a
    !! Loop indices
    integer :: num_outputs, seq_len
    !! Tensor dimensions
    integer :: q_base, k_base, v_base, o_base
    !! Row offsets for each head
    real(real32) :: scale, score, max_score, total
    !! Attention scaling and softmax accumulators
    real(real32) :: dot_weights, ds
    !! Weighted upstream dot product and score gradient
    real(real32), allocatable, dimension(:) :: scores, weights, dweights
    !! Per-query scores, softmax weights, and weight gradients
    real(real32), allocatable, dimension(:) :: dout
    !! Upstream gradient for one query token

    num_outputs = num_heads * head_dim
    seq_len = size(qkv, 2)
    scale = 1.0_real32 / sqrt(real(head_dim, real32))
    allocate(scores(seq_len), weights(seq_len), dweights(seq_len))
    allocate(dout(head_dim))
    dqkv = 0._real32

    do h = 0, num_heads - 1
       q_base = h*head_dim
       k_base = num_outputs + h*head_dim
       v_base = 2*num_outputs + h*head_dim
       o_base = h*head_dim

       do i = 1, seq_len
          ! Recompute the softmax weights for this query token
          max_score = -huge(1.0_real32)
          do j = 1, seq_len
             if(causal .and. j .gt. i)then
                scores(j) = -huge(1.0_real32)
             else
                score = 0._real32
                do a = 1, head_dim
                   score = score + qkv(q_base + a, i) * &
                        qkv(k_base + a, j)
                end do
                score = score * scale
                scores(j) = score
                if(score .gt. max_score) max_score = score
             end if
          end do

          total = 0._real32
          do j = 1, seq_len
             if(causal .and. j .gt. i)then
                weights(j) = 0._real32
             else
                weights(j) = exp(scores(j) - max_score)
                total = total + weights(j)
             end if
          end do
          if(total .gt. 0._real32)then
             weights = weights / total
          else
             weights = 0._real32
          end if

          do a = 1, head_dim
             dout(a) = upstream_grad(o_base + a, i)
          end do

          ! dA_j = dO_i . V_j and the softmax Jacobian reduction
          dot_weights = 0._real32
          do j = 1, seq_len
             if(causal .and. j .gt. i)then
                dweights(j) = 0._real32
             else
                score = 0._real32
                do a = 1, head_dim
                   score = score + dout(a) * qkv(v_base + a, j)
                end do
                dweights(j) = score
                dot_weights = dot_weights + score * weights(j)
             end if
          end do

          do j = 1, seq_len
             if(causal .and. j .gt. i) cycle
             ds = weights(j) * (dweights(j) - dot_weights)

             ! dQ_i += dS_ij K_j / sqrt(head_dim)
             do a = 1, head_dim
                dqkv(q_base + a, i) = dqkv(q_base + a, i) + &
                     ds * qkv(k_base + a, j) * scale
             end do
             ! dK_j += dS_ij Q_i / sqrt(head_dim)
             do a = 1, head_dim
                dqkv(k_base + a, j) = dqkv(k_base + a, j) + &
                     ds * qkv(q_base + a, i) * scale
             end do
             ! dV_j += A_ij dO_i
             do a = 1, head_dim
                dqkv(v_base + a, j) = dqkv(v_base + a, j) + &
                     weights(j) * dout(a)
             end do
          end do
       end do
    end do

    deallocate(scores, weights, dweights, dout)

  end subroutine attention_backward
!###############################################################################

end submodule athena__diffstruc_extd_submodule_attention
