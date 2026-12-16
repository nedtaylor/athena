module test_custom_onnx_layer_module
  !! Test-only custom layers used to verify external ONNX extensibility
  use coreutils, only: real32
  use athena__base_layer, only: base_layer_type
  use athena__misc_types, only: &
       onnx_node_type, onnx_initialiser_type, onnx_tensor_type, &
       ATHENA_ONNX_OK, ATHENA_ONNX_INVALID
  use diffstruc, only: array_type, operator(*)
  implicit none

  private

  public :: custom_mul_layer_type
  public :: custom_mul_setup
  public :: create_custom_mul_from_onnx
  public :: unexportable_layer_type
  public :: unexportable_setup

  type, extends(base_layer_type) :: custom_mul_layer_type
     !! Simple custom layer: y = scale*x exported as an ONNX Mul node
     real(real32) :: scale = 1._real32
     !! Multiplicative factor
   contains
     procedure, pass(this) :: init => init_custom_mul
     !! Initialise layer
     procedure, pass(this) :: read => read_custom_mul
     !! Read layer from file (not used by this test)
     procedure, pass(this) :: forward => forward_custom_mul
     !! Forward pass
     procedure, pass(this) :: export_onnx_layer => export_custom_mul
     !! Emit ONNX nodes for this layer
  end type custom_mul_layer_type

  interface custom_mul_layer_type
     module function custom_mul_setup(scale) result(layer)
       !! Set up a custom multiplication layer
       real(real32), intent(in), optional :: scale
       !! Multiplicative factor
       type(custom_mul_layer_type) :: layer
       !! Instance of the custom layer
     end function custom_mul_setup
  end interface custom_mul_layer_type

  type, extends(base_layer_type) :: unexportable_layer_type
     !! Custom layer without ONNX export support
   contains
     procedure, pass(this) :: init => init_unexportable
     !! Initialise layer
     procedure, pass(this) :: read => read_unexportable
     !! Read layer from file (not used by this test)
     procedure, pass(this) :: forward => forward_unexportable
     !! Forward pass
  end type unexportable_layer_type

  interface unexportable_layer_type
     module function unexportable_setup() result(layer)
       !! Set up the unsupported test layer
       type(unexportable_layer_type) :: layer
       !! Instance of the layer
     end function unexportable_setup
  end interface unexportable_layer_type

contains

  module function custom_mul_setup(scale) result(layer)
    !! Set up a custom multiplication layer
    implicit none

    real(real32), intent(in), optional :: scale
    type(custom_mul_layer_type) :: layer

    layer%name = "custommul"
    layer%type = "cuml"
    layer%input_rank = 1
    layer%output_rank = 1
    layer%onnx_exportable = .true.
    layer%serialisable = .false.
    if(present(scale)) layer%scale = scale

  end function custom_mul_setup

  module function unexportable_setup() result(layer)
    !! Set up the unsupported test layer
    implicit none

    type(unexportable_layer_type) :: layer

    layer%name = "unexportable"
    layer%type = "unex"
    layer%input_rank = 1
    layer%output_rank = 1
    layer%serialisable = .false.

  end function unexportable_setup

  subroutine init_custom_mul(this, input_shape, verbose)
    !! Initialise the custom multiplication layer
    implicit none

    class(custom_mul_layer_type), intent(inout) :: this
    integer, dimension(:), intent(in) :: input_shape
    integer, optional, intent(in) :: verbose

    this%name = "custommul"
    this%type = "cuml"
    this%input_rank = size(input_shape)
    this%output_rank = this%input_rank
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%output_shape = this%input_shape
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_custom_mul

  subroutine read_custom_mul(this, unit, verbose)
    !! Minimal text reader placeholder (not used by this test)
    implicit none

    class(custom_mul_layer_type), intent(inout) :: this
    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose

  end subroutine read_custom_mul

  subroutine forward_custom_mul(this, input)
    !! Forward pass for the custom multiplication layer
    implicit none

    class(custom_mul_layer_type), intent(inout), target :: this
    class(array_type), dimension(:,:), intent(in) :: input

    integer :: i, s
    type(array_type), pointer :: ptr

    do s = 1, size(input, 2)
       do i = 1, size(input, 1)
          ptr => this%scale*input(i,s)
          call this%output(i,s)%assign_replacing_history(ptr)
          this%output(i,s)%is_temporary = .false.
       end do
    end do

  end subroutine forward_custom_mul

  subroutine export_custom_mul( &
       this, prefix, input_names, &
       nodes, num_nodes, max_nodes, &
       inits, num_inits, max_inits, &
       status, errmsg, format, is_last_layer)
    !! Emit a Mul node with a constant initialiser
    use athena__onnx_utils, only: emit_node
    implicit none

    class(custom_mul_layer_type), intent(in) :: this
    character(*), intent(in) :: prefix
    character(*), dimension(:), intent(in) :: input_names
    type(onnx_node_type), intent(inout), dimension(:) :: nodes
    integer, intent(inout) :: num_nodes
    integer, intent(in) :: max_nodes
    type(onnx_initialiser_type), intent(inout), dimension(:) :: inits
    integer, intent(inout) :: num_inits
    integer, intent(in) :: max_inits
    integer, optional, intent(out) :: status
    character(*), optional, intent(out) :: errmsg
    integer, optional, intent(in) :: format
    logical, optional, intent(in) :: is_last_layer

    character(128) :: const_name

    if(present(status)) status = ATHENA_ONNX_OK
    if(present(errmsg)) errmsg = ''

    if(size(input_names) .lt. 1)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = 'custom Mul layer has no input tensor'
       return
    end if

    const_name = trim(prefix)//'_const'
    num_inits = num_inits + 1
    inits(num_inits)%name = trim(const_name)
    inits(num_inits)%data_type = 1
    allocate(inits(num_inits)%dims(1))
    inits(num_inits)%dims = [1]
    allocate(inits(num_inits)%data(1))
    inits(num_inits)%data = [this%scale]

    call emit_node( &
         'Mul', trim(prefix), trim(prefix)//'_output', '', &
         nodes, num_nodes, &
         in1=trim(input_names(1)), in2=trim(const_name))

  end subroutine export_custom_mul

  function create_custom_mul_from_onnx( &
       node, initialisers, value_info, verbose) result(layer)
    !! Create a custom multiplication layer from an ONNX Mul node
    implicit none

    type(onnx_node_type), intent(in) :: node
    type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
    type(onnx_tensor_type), dimension(:), intent(in) :: value_info
    integer, optional, intent(in) :: verbose
    class(base_layer_type), allocatable :: layer

    integer :: i
    real(real32) :: scale

    scale = 1._real32
    do i = 1, size(initialisers)
       if(allocated(initialisers(i)%data))then
          if(size(initialisers(i)%data) .gt. 0)then
             scale = initialisers(i)%data(1)
             exit
          end if
       end if
    end do

    allocate(layer, source=custom_mul_layer_type(scale=scale))

  end function create_custom_mul_from_onnx

  subroutine init_unexportable(this, input_shape, verbose)
    !! Initialise the unsupported test layer
    implicit none

    class(unexportable_layer_type), intent(inout) :: this
    integer, dimension(:), intent(in) :: input_shape
    integer, optional, intent(in) :: verbose

    this%name = "unexportable"
    this%type = "unex"
    this%input_rank = size(input_shape)
    this%output_rank = this%input_rank
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%output_shape = this%input_shape
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_unexportable

  subroutine read_unexportable(this, unit, verbose)
    !! Minimal text reader placeholder (not used by this test)
    implicit none

    class(unexportable_layer_type), intent(inout) :: this
    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose

  end subroutine read_unexportable

  subroutine forward_unexportable(this, input)
    !! Pass-through forward pass for the unsupported test layer
    implicit none

    class(unexportable_layer_type), intent(inout), target :: this
    class(array_type), dimension(:,:), intent(in) :: input

    integer :: i, s
    type(array_type), pointer :: ptr

    do s = 1, size(input, 2)
       do i = 1, size(input, 1)
          ptr => 1._real32*input(i,s)
          call this%output(i,s)%assign_replacing_history(ptr)
          this%output(i,s)%is_temporary = .false.
       end do
    end do

  end subroutine forward_unexportable

end module test_custom_onnx_layer_module


module test_custom_layer_onnx_io_case
  use coreutils, only: real32, test_error_handling
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__reshape_layer, only: reshape_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__container_layer, only: register_onnx_layer_creator
  use athena__onnx, only: write_onnx, read_onnx
  use athena__misc_types, only: &
       ATHENA_ONNX_OK, ATHENA_ONNX_UNSUPPORTED, ATHENA_ONNX_INVALID
  use test_custom_onnx_layer_module, only: custom_mul_layer_type, &
       create_custom_mul_from_onnx, unexportable_layer_type
  implicit none
  private
  public :: run_test_custom_layer_onnx_io
contains
  subroutine run_test_custom_layer_onnx_io()
    type(network_type) :: network, imported_network
    type(network_type) :: unexportable_network, builtin_network, empty_network
    real(real32), allocatable :: predictions(:,:), restored_predictions(:,:)
    real(real32) :: input_data(2,1)
    integer :: status, unit, i
    logical :: success, found_custom, file_exists
    character(512) :: errmsg, sentinel_text

    character(*), parameter :: filename = "test_custom_layer_onnx_io.json"
    character(*), parameter :: sentinel_file = "test_custom_layer_onnx_sentinel.txt"
    character(*), parameter :: missing_file = "test_custom_layer_onnx_missing.json"
    character(*), parameter :: builtin_file = "test_custom_layer_onnx_builtin.json"
    character(*), parameter :: text_probe = "test_custom_layer_onnx_no_text.txt"
    character(*), parameter :: empty_file = "test_custom_layer_onnx_empty.json"

    success = .true.
    found_custom = .false.
    input_data(:,1) = [1.5_real32, -2.0_real32]

    call register_onnx_layer_creator( &
         "Mul", create_custom_mul_from_onnx, status)
    if(status.ne.0)then
       write(0,*) "failed to register custom ONNX creator, status = ", status
       stop 1
    end if

    !----------------------------------------------------------------------------
    ! Custom layer round-trip
    !----------------------------------------------------------------------------
    call network%add(input_layer_type(input_shape=[2]))
    call network%add(custom_mul_layer_type(scale=2._real32))
    call network%add(full_layer_type(num_outputs=1))
    call network%compile( &
         optimiser=base_optimiser_type(learning_rate=0.01_real32), &
         loss_method="mse" &
    )
    call network%set_batch_size(1)
    predictions = network%predict(input_data)

    !----------------------------------------------------------------------------
    ! A layer without a text writer must be rejected before a file is created.
    !----------------------------------------------------------------------------
    call delete_if_exists(text_probe)
    test_error_handling = .true.
    call network%print(text_probe)
    test_error_handling = .false.
    inquire(file=text_probe, exist=file_exists)
    if(file_exists)then
       success = .false.
       write(0,*) "text print created a file for a non-serialisable layer"
       call delete_if_exists(text_probe)
    end if

    call write_onnx(filename, network, status=status, errmsg=errmsg)
    if(status.ne.ATHENA_ONNX_OK)then
       success = .false.
       write(0,*) "write_onnx failed: ", trim(errmsg)
    end if
    if(file_contains(filename, '"Unknown"'))then
       success = .false.
       write(0,*) "exported JSON contains an Unknown op"
    end if

    imported_network = read_onnx(filename, status=status, errmsg=errmsg)
    if(status.ne.ATHENA_ONNX_OK)then
       success = .false.
       write(0,*) "read_onnx failed: ", trim(errmsg)
    else
       call imported_network%compile( &
            optimiser=base_optimiser_type(learning_rate=0.01_real32), &
            loss_method="mse" &
       )
       restored_predictions = imported_network%predict(input_data)

       if(size(restored_predictions,dim=1).ne.size(predictions,dim=1) .or. &
            size(restored_predictions,dim=2).ne.size(predictions,dim=2))then
          success = .false.
          write(0,*) "prediction shape changed after ONNX round-trip"
       elseif(any(abs(restored_predictions-predictions).gt.1.E-5_real32))then
          success = .false.
          write(0,*) "predictions changed after ONNX round-trip"
       end if

       do i = 1, size(imported_network%model)
          select type(layer => imported_network%model(i)%layer)
          type is(custom_mul_layer_type)
             found_custom = .true.
             if(abs(layer%scale-2._real32).gt.1.E-6_real32)then
                success = .false.
                write(0,*) "custom layer state was not restored"
             end if
          end select
       end do
       if(.not.found_custom)then
          success = .false.
          write(0,*) "custom layer dynamic type was not restored"
       end if
    end if

    !----------------------------------------------------------------------------
    ! Unsupported custom layer must leave existing files untouched
    !----------------------------------------------------------------------------
    call unexportable_network%add(input_layer_type(input_shape=[2]))
    call unexportable_network%add(unexportable_layer_type())
    call unexportable_network%add(full_layer_type(num_outputs=1))
    call unexportable_network%compile( &
         optimiser=base_optimiser_type(learning_rate=0.01_real32), &
         loss_method="mse" &
    )

    open(newunit=unit, file=sentinel_file, status="replace")
    write(unit,'(A)') 'sentinel contents'
    close(unit)

    call write_onnx(sentinel_file, unexportable_network, &
         status=status, errmsg=errmsg)
    if(status.ne.ATHENA_ONNX_UNSUPPORTED)then
       success = .false.
       write(0,*) "unsupported custom export did not report UNSUPPORTED"
    end if
    if(len_trim(errmsg).eq.0)then
       success = .false.
       write(0,*) "unsupported custom export did not populate errmsg"
    end if

    sentinel_text = ''
    open(newunit=unit, file=sentinel_file, status="old")
    read(unit,'(A)') sentinel_text
    close(unit)
    if(trim(sentinel_text).ne.'sentinel contents')then
       success = .false.
       write(0,*) "unsupported export changed the sentinel file"
    end if

    inquire(file=missing_file, exist=file_exists)
    if(file_exists)then
       open(newunit=unit, file=missing_file)
       close(unit, status="delete")
    end if
    call write_onnx(missing_file, unexportable_network, &
         status=status, errmsg=errmsg)
    inquire(file=missing_file, exist=file_exists)
    if(status.ne.ATHENA_ONNX_UNSUPPORTED .or. file_exists)then
       success = .false.
       write(0,*) "unsupported export created a new file"
    end if

    !----------------------------------------------------------------------------
    ! Unsupported built-in layer must also fail the whole export
    !----------------------------------------------------------------------------
    call builtin_network%add(input_layer_type(input_shape=[4]))
    call builtin_network%add(reshape_layer_type(output_shape=[2,2]))
    inquire(file=builtin_file, exist=file_exists)
    if(file_exists)then
       open(newunit=unit, file=builtin_file)
       close(unit, status="delete")
    end if
    call write_onnx(builtin_file, builtin_network, &
         status=status, errmsg=errmsg)
    inquire(file=builtin_file, exist=file_exists)
    if(status.ne.ATHENA_ONNX_UNSUPPORTED .or. file_exists)then
       success = .false.
       write(0,*) "unsupported built-in export did not fail quietly"
    end if

    !----------------------------------------------------------------------------
    ! An unallocated model must fail invalid, quietly and without a file
    !----------------------------------------------------------------------------
    call delete_if_exists(empty_file)
    call write_onnx(empty_file, empty_network, &
         status=status, errmsg=errmsg)
    inquire(file=empty_file, exist=file_exists)
    if(status.ne.ATHENA_ONNX_INVALID .or. file_exists)then
       success = .false.
       write(0,*) "unallocated network export did not fail quietly"
    end if

    !----------------------------------------------------------------------------
    ! Clean up temporary files
    !----------------------------------------------------------------------------
    call delete_if_exists(filename)
    call delete_if_exists(sentinel_file)
    call delete_if_exists(missing_file)
    call delete_if_exists(builtin_file)
    call delete_if_exists(empty_file)

    if(success)then
       write(*,*) 'test_custom_layer_onnx_io passed all tests'
    else
       write(0,*) 'test_custom_layer_onnx_io failed one or more tests'
       stop 1
    end if

  contains

    logical function file_contains(path, needle)
      character(*), intent(in) :: path, needle
      integer :: funit, fstat
      character(131072) :: line

      file_contains = .false.
      open(newunit=funit, file=path, status="old", action="read")
      do
         read(funit,'(A)',iostat=fstat) line
         if(fstat.ne.0) exit
         if(index(line, needle).gt.0)then
            file_contains = .true.
            exit
         end if
      end do
      close(funit)
    end function file_contains

    subroutine delete_if_exists(path)
      character(*), intent(in) :: path
      integer :: funit
      logical :: exists

      inquire(file=path, exist=exists)
      if(exists)then
         open(newunit=funit, file=path)
         close(funit, status="delete")
      end if
    end subroutine delete_if_exists

  end subroutine run_test_custom_layer_onnx_io
end module test_custom_layer_onnx_io_case
