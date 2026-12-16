module test_custom_layer_module
  !! Test-only custom layer used to verify external text IO extensibility
  use coreutils, only: real32, stop_program, to_lower, to_upper, icount
  use athena__base_layer, only: base_layer_type
  use diffstruc, only: array_type, operator(*), operator(+)
  implicit none

  private

  public :: custom_scale_layer_type
  public :: custom_scale_setup
  public :: read_custom_scale_layer

  type, extends(base_layer_type) :: custom_scale_layer_type
     !! Simple affine layer: y = scale*x + bias
     real(real32) :: scale = 1._real32
     !! Multiplicative factor
     real(real32) :: bias = 0._real32
     !! Additive offset
   contains
     procedure, pass(this) :: init => init_custom_scale
     !! Initialise layer
     procedure, pass(this) :: read => read_custom_scale
     !! Read layer from file
     procedure, pass(this) :: print_to_unit => print_to_unit_custom_scale
     !! Print layer to unit
     procedure, pass(this) :: forward => forward_custom_scale
     !! Forward pass
  end type custom_scale_layer_type

  interface custom_scale_layer_type
     module function custom_scale_setup(scale, bias) result(layer)
       !! Set up a custom affine layer
       real(real32), intent(in), optional :: scale
       !! Multiplicative factor
       real(real32), intent(in), optional :: bias
       !! Additive offset
       type(custom_scale_layer_type) :: layer
       !! Instance of the custom layer
     end function custom_scale_setup
  end interface custom_scale_layer_type

contains

  module function custom_scale_setup(scale, bias) result(layer)
    !! Set up a custom affine layer
    implicit none

    real(real32), intent(in), optional :: scale
    real(real32), intent(in), optional :: bias
    type(custom_scale_layer_type) :: layer

    layer%name = "customscale"
    layer%type = "cust"
    layer%input_rank = 1
    layer%output_rank = 1
    if(present(scale)) layer%scale = scale
    if(present(bias)) layer%bias = bias

  end function custom_scale_setup

  subroutine init_custom_scale(this, input_shape, verbose)
    !! Initialise the custom affine layer
    implicit none

    class(custom_scale_layer_type), intent(inout) :: this
    integer, dimension(:), intent(in) :: input_shape
    integer, optional, intent(in) :: verbose

    this%name = "customscale"
    this%type = "cust"
    this%input_rank = size(input_shape)
    this%output_rank = this%input_rank
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%output_shape = this%input_shape
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_custom_scale

  subroutine print_to_unit_custom_scale(this, unit)
    !! Print the custom affine layer to a unit
    implicit none

    class(custom_scale_layer_type), intent(in) :: this
    integer, intent(in) :: unit

    character(100) :: fmt

    write(fmt,'("(3X,""INPUT_SHAPE ="",",I0,"(1X,I0))")') &
         size(this%input_shape)
    write(unit,fmt) this%input_shape
    write(unit,'(3X,"SCALE = ",E16.8E2)') this%scale
    write(unit,'(3X,"BIAS = ",E16.8E2)') this%bias

  end subroutine print_to_unit_custom_scale

  subroutine read_custom_scale(this, unit, verbose)
    !! Read the custom affine layer from a file
    use athena__tools_infile, only: assign_val, assign_vec, get_val
    implicit none

    class(custom_scale_layer_type), intent(inout) :: this
    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose

    integer :: stat, itmp1
    integer, dimension(:), allocatable :: input_shape
    character(256) :: buffer, tag, err_msg
    logical :: shape_found

    this%name = "customscale"
    this%type = "cust"

    shape_found = .false.
    tag_loop: do
       read(unit,'(A)',iostat=stat) buffer
       if(stat.ne.0)then
          write(err_msg,'("file encountered error (EoF?) before END ",A)') &
               to_upper(this%name)
          call stop_program(err_msg)
          return
       end if
       if(trim(adjustl(buffer)).eq."") cycle tag_loop

       if(trim(adjustl(buffer)).eq."END "//to_upper(trim(this%name)))then
          backspace(unit)
          exit tag_loop
       end if

       tag = trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag = trim(tag(:scan(tag,"=")-1))

       select case(trim(tag))
       case("INPUT_SHAPE")
          itmp1 = icount(get_val(buffer))
          if(itmp1.lt.1)then
             call stop_program( &
                  "Invalid INPUT_SHAPE in custom layer card" &
             )
             return
          end if
          if(allocated(input_shape)) deallocate(input_shape)
          allocate(input_shape(itmp1), source=0)
          call assign_vec(buffer, input_shape, itmp1)
          shape_found = .true.
       case("SCALE")
          call assign_val(buffer, this%scale, itmp1)
       case("BIAS")
          call assign_val(buffer, this%bias, itmp1)
       case default
          if(scan(to_lower(trim(adjustl(buffer))),&
               'abcdfghijklmnopqrstuvwxyz').eq.0)then
             cycle tag_loop
          elseif(tag(:3).eq.'END')then
             cycle tag_loop
          end if
          write(err_msg,'("Unrecognised line in input file: ",A)') &
               trim(adjustl(buffer))
          call stop_program(err_msg)
          return
       end select
    end do tag_loop

    if(.not.shape_found)then
       call stop_program("INPUT_SHAPE not found in custom layer card")
       return
    end if
    call this%init(input_shape = input_shape)
    deallocate(input_shape)

    read(unit,'(A)') buffer
    if(trim(adjustl(buffer)).ne."END "//to_upper(trim(this%name)))then
       write(0,*) trim(adjustl(buffer))
       write(err_msg,'("END ",A," not where expected")') to_upper(this%name)
       call stop_program(err_msg)
       return
    end if

  end subroutine read_custom_scale

  subroutine forward_custom_scale(this, input)
    !! Forward pass for the custom affine layer
    implicit none

    class(custom_scale_layer_type), intent(inout), target :: this
    class(array_type), dimension(:,:), intent(in) :: input

    integer :: i, s
    type(array_type), pointer :: ptr

    do s = 1, size(input, 2)
       do i = 1, size(input, 1)
          ptr => this%scale*input(i,s) + this%bias
          call this%output(i,s)%assign_replacing_history(ptr)
          this%output(i,s)%is_temporary = .false.
       end do
    end do

  end subroutine forward_custom_scale

  function read_custom_scale_layer(unit, verbose) result(layer)
    !! Read a custom affine layer from a file
    implicit none

    integer, intent(in) :: unit
    integer, intent(in), optional :: verbose
    class(base_layer_type), allocatable :: layer

    allocate(layer, source=custom_scale_layer_type())
    call layer%read(unit, verbose=verbose)

  end function read_custom_scale_layer

end module test_custom_layer_module


module test_custom_layer_text_io_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__container_layer, only: register_layer_type
  use test_custom_layer_module, only: custom_scale_layer_type, &
       read_custom_scale_layer
  implicit none
  private
  public :: run_test_custom_layer_text_io
contains
  subroutine run_test_custom_layer_text_io()
    type(network_type) :: network, restored_network
    real(real32), allocatable :: predictions(:,:), restored_predictions(:,:)
    real(real32) :: input_data(2,1)
    integer :: status, unit, i
    logical :: success, found_custom, file_exists

    character(*), parameter :: filename = "test_custom_layer_text_io.dat"

    success = .true.
    found_custom = .false.

    input_data(:,1) = [1.5_real32, -2.0_real32]

    call register_layer_type( &
         "customscale", read_custom_scale_layer, status)
    if(status.ne.0)then
       write(0,*) "failed to register custom layer type, status = ", status
       stop 1
    end if

    call network%add(input_layer_type(input_shape=[2]))
    call network%add(custom_scale_layer_type( &
         scale=2._real32, bias=0.5_real32))
    call network%add(full_layer_type(num_outputs=1))
    call network%compile( &
         optimiser=base_optimiser_type(learning_rate=0.01_real32), &
         loss_method="mse" &
    )
    call network%set_batch_size(1)
    predictions = network%predict(input_data)

    call network%print(filename)
    call restored_network%read(filename)
    call restored_network%compile( &
         optimiser=base_optimiser_type(learning_rate=0.01_real32), &
         loss_method="mse" &
    )
    restored_predictions = restored_network%predict(input_data)

    if(size(restored_predictions,dim=1).ne.size(predictions,dim=1) .or. &
         size(restored_predictions,dim=2).ne.size(predictions,dim=2))then
       success = .false.
       write(0,*) "prediction shape changed after text round-trip"
    elseif(any(abs(restored_predictions-predictions).gt.1.E-5_real32))then
       success = .false.
       write(0,*) "predictions changed after text round-trip"
    end if

    do i = 1, size(restored_network%model)
       select type(layer => restored_network%model(i)%layer)
       type is(custom_scale_layer_type)
          found_custom = .true.
          if(abs(layer%scale-2._real32).gt.1.E-6_real32)then
             success = .false.
             write(0,*) "custom layer scale was not restored"
          end if
          if(abs(layer%bias-0.5_real32).gt.1.E-6_real32)then
             success = .false.
             write(0,*) "custom layer bias was not restored"
          end if
       end select
    end do
    if(.not.found_custom)then
       success = .false.
       write(0,*) "custom layer dynamic type was not restored"
    end if

    inquire(file=filename, exist=file_exists)
    if(file_exists)then
       open(newunit=unit, file=filename)
       close(unit, status="delete")
    end if

    if(success)then
       write(*,*) 'test_custom_layer_text_io passed all tests'
    else
       write(0,*) 'test_custom_layer_text_io failed one or more tests'
       stop 1
    end if

  end subroutine run_test_custom_layer_text_io
end module test_custom_layer_text_io_case
