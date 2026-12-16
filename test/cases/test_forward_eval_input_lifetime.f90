module test_forward_eval_input_lifetime_case
  use ieee_arithmetic, only: ieee_is_finite
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__full_layer, only: full_layer_type
  use athena__optimiser, only: base_optimiser_type
  use diffstruc, only: array_type, mean, squared
  implicit none
  private
  public :: run_test_forward_eval_input_lifetime
contains
  subroutine run_test_forward_eval_input_lifetime()
    !! Check that a forward pass does not release a real-valued batch input that
    !! is still referenced by a live custom-loss graph.

    type(network_type), target :: net_a, net_b
    type(array_type), pointer :: u_a(:,:), u_b(:,:)
    type(array_type), pointer :: u_a_copy, u_b_copy
    type(array_type), pointer :: loss_a, loss_b
    type(array_type), pointer :: input_a(:,:), input_b(:,:)
    real(real32), allocatable, dimension(:,:) :: x_f, x_b
    real(real32), allocatable, dimension(:) :: grad_a, grad_b

    integer :: i
    logical :: success = .true.


!-------------------------------------------------------------------------------
! Create deterministic inputs; the second forward uses a different batch size
!-------------------------------------------------------------------------------
    allocate(x_f(2,1000), x_b(2,200))
    do i = 1, size(x_f, 2)
       x_f(1,i) = real(i, real32) / real(size(x_f, 2), real32)
       x_f(2,i) = 1._real32 - real(i, real32) / real(size(x_f, 2), real32)
    end do
    do i = 1, size(x_b, 2)
       x_b(1,i) = -real(i, real32) / real(size(x_b, 2), real32)
       x_b(2,i) = real(i, real32) / (2._real32 * real(size(x_b, 2), real32))
    end do


!-------------------------------------------------------------------------------
! Two identical networks so the reference and trial gradients must match
!-------------------------------------------------------------------------------
    call build_network(net_a)
    call build_network(net_b)


!-------------------------------------------------------------------------------
! Reference: forward, duplicate the graph, build a loss, reverse it
!-------------------------------------------------------------------------------
    u_a => net_a%forward_eval(x_f)
    input_a => net_a%model(net_a%root_vertices(1))%layer%output
    call input_a(1,1)%set_requires_grad(.true.)
    u_a_copy => u_a(1,1)%duplicate_graph()
    loss_a => mean(squared(u_a_copy))
    call loss_a%grad_reverse()
    call kernel_gradients(net_a, grad_a, success)


!-------------------------------------------------------------------------------
! Trial: build the same loss, then run a second forward pass (different shape)
! before reversing it. The loss graph still references the first input record.
!-------------------------------------------------------------------------------
    u_b => net_b%forward_eval(x_f)
    input_b => net_b%model(net_b%root_vertices(1))%layer%output
    call input_b(1,1)%set_requires_grad(.true.)
    u_b_copy => u_b(1,1)%duplicate_graph()
    loss_b => mean(squared(u_b_copy))
    u_b => net_b%forward_eval(x_b)
    call loss_b%grad_reverse()
    call kernel_gradients(net_b, grad_b, success)


!-------------------------------------------------------------------------------
! Compare
!-------------------------------------------------------------------------------
    if(any(.not.ieee_is_finite(grad_a)))then
       success = .false.
       write(0,*) 'reference gradients are not finite'
    end if
    if(.not.any(abs(grad_a).gt.1.E-8_real32))then
       success = .false.
       write(0,*) 'reference gradients are all zero'
    end if
    if(any(.not.ieee_is_finite(grad_b)))then
       success = .false.
       write(0,*) 'gradients after a second forward pass are not finite'
    end if
    if(size(grad_a).ne.size(grad_b))then
       success = .false.
       write(0,*) 'gradient shapes differ after a second forward pass'
    elseif(any(abs(grad_b-grad_a).gt.1.E-5_real32*max(1._real32,abs(grad_a))))then
       success = .false.
       write(0,*) 'gradients changed after a second forward pass'
       write(0,*) 'reference: ', grad_a
       write(0,*) 'trial:     ', grad_b
    end if


!-------------------------------------------------------------------------------
! Clean up
!-------------------------------------------------------------------------------
    call release_loss_graph(loss_a, u_a_copy)
    call release_loss_graph(loss_b, u_b_copy)
    u_a => null()
    u_b => null()
    nullify(input_a)
    nullify(input_b)
    call net_a%nullify_graph()
    call net_b%nullify_graph()
    deallocate(x_f, x_b)


!-------------------------------------------------------------------------------
! Report
!-------------------------------------------------------------------------------
    write(*,*) "----------------------------------------"
    if(success)then
       write(*,*) 'test_forward_eval_input_lifetime passed all tests'
    else
       write(0,*) 'test_forward_eval_input_lifetime failed one or more tests'
       stop 1
    end if

  contains


    subroutine build_network(net)
      !! Build a deterministic 2 -> 8 (tanh) -> 1 network
      type(network_type), intent(inout) :: net

      call net%add(full_layer_type( &
           num_inputs=2, &
           num_outputs=8, &
           activation="tanh", &
           kernel_initialiser="ones", &
           bias_initialiser="zeros" &
      ))
      call net%add(full_layer_type( &
           num_outputs=1, &
           activation="linear", &
           kernel_initialiser="ones", &
           bias_initialiser="zeros" &
      ))
      call net%compile( &
           optimiser=base_optimiser_type(learning_rate=0.01), &
           loss_method="mse", &
           metrics=["loss"], &
           batch_size=1000, &
           verbose=0 &
      )

    end subroutine build_network


    subroutine kernel_gradients(net, gradients, success)
      !! Extract the gradients of the first full layer's kernel
      type(network_type), intent(in) :: net
      real(real32), allocatable, dimension(:), intent(out) :: gradients
      logical, intent(inout) :: success

      select type(layer => net%model(1)%layer)
      type is(full_layer_type)
         if(associated(layer%params(1)%grad))then
            gradients = layer%params(1)%grad%val(:,1)
         else
            success = .false.
            write(0,*) 'first layer kernel has no gradients'
         end if
      class default
         success = .false.
         write(0,*) 'first layer is not a full layer'
      end select

      if(.not.allocated(gradients)) allocate(gradients(0))

    end subroutine kernel_gradients


    subroutine release_loss_graph(loss, copy)
      !! Release a temporary loss expression that owns the duplicated graph
      type(array_type), pointer, intent(inout) :: loss, copy

      if(associated(loss))then
         call loss%release_expression()
         loss => null()
      end if
      copy => null()

    end subroutine release_loss_graph

  end subroutine run_test_forward_eval_input_lifetime
end module test_forward_eval_input_lifetime_case
