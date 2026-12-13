module athena__fused_activation
  !! Internal dispatch helpers for fused layer activations.
  !!
  !! A fused epilogue combines the bias addition of a learnable layer with
  !! its activation.  The decision is taken once, when the layer
  !! hyperparameters are set, so the forward and backward passes only need an
  !! integer comparison.  Any activation that is not in its default
  !! configuration keeps the existing unfused path.
  use coreutils, only: real32
  use athena__misc_types, only: base_actv_type
  use athena__activation_relu, only: relu_actv_type
  use athena__activation_softmax, only: softmax_actv_type
  implicit none

  private

  public :: fused_activation_kind
  public :: fused_none, fused_relu, fused_softmax

  integer, parameter :: fused_none = 0
  !! Activation is not fused
  integer, parameter :: fused_relu = 1
  !! Default ReLU epilogue
  integer, parameter :: fused_softmax = 2
  !! Default softmax epilogue

contains

!###############################################################################
  pure integer function fused_activation_kind(activation) result(kind)
    !! Return the fused epilogue corresponding to an activation function.
    !!
    !! Only canonical ReLU and softmax configurations are fused.  ReLU with a
    !! non-zero threshold or an applied scale and scaled softmax keep the
    !! existing graph path so their exact semantics are preserved.
    implicit none

    ! Arguments
    class(base_actv_type), intent(in) :: activation
    !! Activation function object

    kind = fused_none

    select type(activation)
    type is(relu_actv_type)
       if(.not. activation%apply_scaling)then
          if(activation%threshold == 0._real32)then
             kind = fused_relu
          end if
       end if
    type is(softmax_actv_type)
       if(.not. activation%apply_scaling)then
          kind = fused_softmax
       end if
    end select

  end function fused_activation_kind
!###############################################################################

end module athena__fused_activation
