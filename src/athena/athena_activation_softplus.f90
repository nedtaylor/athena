module athena__activation_softplus
  !! Module containing implementation of the softplus activation function
  !!
  !! This module implements the softplus activation function.
  !!
  !! Mathematical operation:
  !! \[ f(x) = s \frac{1}{\beta} \log(1 + e^{\beta x}) \]
  !!
  !! where \(s\) is the inherited `scale` output multiplier and \(\beta\) is
  !! the softplus inverse-temperature parameter, which must be positive.
  !! The default beta is 1.0.
  !!
  !! The `threshold` is always a cutoff in pre-activation units: when
  !! \(\beta x > \text{threshold}\), the activation returns \(x\) with
  !! derivative 1. The default threshold is 20.0, so the positive region above
  !! 20 is linear. A threshold of 0.0 makes the entire positive region
  !! (\(\beta x > 0\)) linear. To disable the linear region entirely, use a
  !! very large threshold such as `huge(1.0_real32)`.
  use coreutils, only: real32, print_warning
  use diffstruc, only: array_type, operator(*)
  use athena__diffstruc_extd, only: softplus
  use athena__misc_types, only: base_actv_type
  use athena__misc_types, only: onnx_attribute_type
  implicit none


  private

  public :: softplus_actv_type, create_from_onnx_softplus_activation



  type, extends(base_actv_type) :: softplus_actv_type
     !! Type for softplus activation function with overloaded procedures
     real(real32) :: beta = 1._real32
     !! Softplus beta parameter (inverse temperature)
   contains
     procedure, pass(this) :: apply => apply_softplus
     procedure, pass(this) :: reset => reset_softplus
     procedure, pass(this) :: apply_attributes => apply_attributes_softplus
     procedure, pass(this) :: export_attributes => export_attributes_softplus
  end type softplus_actv_type

  interface softplus_actv_type
     procedure initialise
  end interface softplus_actv_type



contains

!###############################################################################
  function initialise(scale, beta, threshold, attributes) result(activation)
    !! Initialise a softplus activation function
    implicit none

    ! Arguments
    real(real32), intent(in), optional :: scale, beta, threshold
    !! Optional parameters for softplus activation
    type(onnx_attribute_type), dimension(:), intent(in), optional :: attributes
    !! Optional array of ONNX attributes
    type(softplus_actv_type) :: activation
    !! Softplus activation type

    call activation%reset()

    if(present(scale)) activation%scale = scale
    if(abs(activation%scale-1._real32) .gt. 1.e-6_real32)then
       activation%apply_scaling = .true.
    end if
    if(present(beta)) activation%beta = beta
    if(present(threshold)) activation%threshold = threshold

    if(present(attributes))then
       call activation%apply_attributes(attributes)
    end if

  end function initialise
!-------------------------------------------------------------------------------
  pure subroutine reset_softplus(this)
    !! Reset softplus activation function attributes and variables
    implicit none

    ! Arguments
    class(softplus_actv_type), intent(inout) :: this
    !! Softplus activation type

    this%name = "softplus"
    this%scale = 1._real32
    this%beta = 1._real32
    this%threshold = 20._real32
    this%apply_scaling = .false.

  end subroutine reset_softplus
!-------------------------------------------------------------------------------
  function create_from_onnx_softplus_activation(attributes) result(activation)
    !! Create softplus activation function from ONNX attributes
    implicit none

    ! Arguments
    type(onnx_attribute_type), dimension(:), intent(in) :: attributes
    !! Array of ONNX attributes

    class(base_actv_type), allocatable :: activation
    !! Instance of activation type

    allocate(activation, source = softplus_actv_type(attributes = attributes))

  end function create_from_onnx_softplus_activation
!###############################################################################


!###############################################################################
  subroutine apply_attributes_softplus(this, attributes)
    !! Load ONNX attributes into softplus activation function
    implicit none

    ! Arguments
    class(softplus_actv_type), intent(inout) :: this
    !! softplus activation type
    type(onnx_attribute_type), dimension(:), intent(in) :: attributes
    !! Array of ONNX attributes

    ! Local variables
    integer :: i
    !! Loop variable

    ! Load provided attributes
    do i=1, size(attributes,dim=1)
       select case(trim(attributes(i)%name))
       case("scale")
          read(attributes(i)%val,*) this%scale
       case("beta")
          read(attributes(i)%val,*) this%beta
       case("threshold")
          read(attributes(i)%val,*) this%threshold
       case("name")
          if(trim(attributes(i)%val) .ne. trim(this%name))then
             call print_warning( &
                  'Softplus activation: name attribute "' // &
                  trim(attributes(i)%val) // &
                  '"" does not match expected "' // trim(this%name)//'"' &
             )

          end if
       case default
          call print_warning( &
               'Softplus activation: unknown attribute '// &
               trim(attributes(i)%name) &
          )
       end select
    end do
    this%apply_scaling = .false.
    if(abs(this%scale-1._real32) .gt. 1.e-6_real32)then
       this%apply_scaling = .true.
    end if

  end subroutine apply_attributes_softplus
!###############################################################################


!###############################################################################
  pure function export_attributes_softplus(this) result(attributes)
    !! Export softplus activation function attributes as ONNX attributes
    implicit none

    ! Arguments
    class(softplus_actv_type), intent(in) :: this
    !! Softplus activation type
    type(onnx_attribute_type), allocatable, dimension(:) :: attributes
    !! Array of ONNX attributes

    ! Local variables
    character(50) :: buffer
    !! Temporary string buffer

    allocate(attributes(4))

    write(buffer, '(A)') this%name
    attributes(1) = onnx_attribute_type( &
         "name", "string", trim(adjustl(buffer)) )

    write(buffer, '(F10.6)') this%scale
    attributes(2) = onnx_attribute_type( &
         "scale", "float", trim(adjustl(buffer)) )

    write(buffer, '(F10.6)') this%beta
    attributes(3) = onnx_attribute_type( &
         "beta", "float", trim(adjustl(buffer)) )

    write(buffer, '(F10.6)') this%threshold
    attributes(4) = onnx_attribute_type( &
         "threshold", "float", trim(adjustl(buffer)) )

  end function export_attributes_softplus
!###############################################################################


!###############################################################################
  function apply_softplus(this, val) result(output)
    !! Apply softplus activation
    !!
    !! Computes: f = scale * (1/beta) log(1 + exp(beta x))
    implicit none

    ! Arguments
    class(softplus_actv_type), intent(in) :: this
    !! Softplus activation type
    type(array_type), intent(in) :: val
    !! Input values
    type(array_type), pointer :: output
    !! Softplus output

    output => softplus(val, this%beta, this%threshold)
    if(this%apply_scaling)then
       output => output * this%scale
    end if
  end function apply_softplus
!###############################################################################

end module athena__activation_softplus
