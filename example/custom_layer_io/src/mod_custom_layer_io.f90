module custom_layer_io_example
  !! Example custom layer with text and ONNX IO support
  use coreutils, only: real32, stop_program, to_upper, icount
  use athena
  use athena__misc_types, only: onnx_attribute_type
  use diffstruc, only: array_type, operator(*)
  implicit none

  private

  public :: custom_scale_layer_type
  public :: custom_scale_layer
  public :: read_custom_scale_layer
  public :: create_from_onnx_custom_scale

  type, extends(base_layer_type) :: custom_scale_layer_type
     !! Deterministic per-input scaling layer
     real(real32), allocatable, dimension(:) :: scales
     !! Scale for each input feature
   contains
     procedure, pass(this) :: init => init_custom_scale
     procedure, pass(this) :: read => read_custom_scale
     procedure, pass(this) :: print_to_unit => print_to_unit_custom_scale
     procedure, pass(this) :: forward => forward_custom_scale
     procedure, pass(this) :: get_attributes => get_attributes_custom_scale
     procedure, pass(this) :: export_onnx_layer => export_onnx_custom_scale
  end type custom_scale_layer_type

  interface custom_scale_layer_type
     module function custom_scale_layer(scales) result(layer)
       real(real32), dimension(:), intent(in), optional :: scales
       type(custom_scale_layer_type) :: layer
     end function custom_scale_layer
  end interface custom_scale_layer_type

contains

  module function custom_scale_layer(scales) result(layer)
    implicit none

    real(real32), dimension(:), intent(in), optional :: scales
    type(custom_scale_layer_type) :: layer

    layer%name = "customscale"
    layer%type = "csca"
    layer%input_rank = 1
    layer%output_rank = 1
    layer%onnx_exportable = .true.
    if(present(scales))then
       allocate(layer%scales(size(scales)))
       layer%scales = scales
    end if

  end function custom_scale_layer

  subroutine init_custom_scale(this, input_shape, verbose)
    implicit none

    class(custom_scale_layer_type), intent(inout) :: this
    integer, dimension(:), intent(in) :: input_shape
    integer, optional, intent(in) :: verbose

    this%name = "customscale"
    this%type = "csca"
    this%input_rank = size(input_shape)
    this%output_rank = this%input_rank
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%output_shape = this%input_shape
    if(.not.allocated(this%scales))then
       allocate(this%scales(size(this%input_shape)))
       this%scales = 1._real32
    end if
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_custom_scale

  subroutine print_to_unit_custom_scale(this, unit)
    implicit none

    class(custom_scale_layer_type), intent(in) :: this
    integer, intent(in) :: unit

    write(unit,'(3X,"INPUT_SIZE = ",I0)') size(this%scales)
    write(unit,'("SCALES")')
    write(unit,'(5(E16.8E2))') this%scales
    write(unit,'("END SCALES")')

  end subroutine print_to_unit_custom_scale

  subroutine read_custom_scale(this, unit, verbose)
    use athena__tools_infile, only: assign_val
    implicit none

    class(custom_scale_layer_type), intent(inout) :: this
    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose

    integer :: input_size, stat, c, k, j
    character(256) :: buffer, tag

    this%name = "customscale"
    this%type = "csca"
    input_size = 0

    do
       read(unit,'(A)',iostat=stat) buffer
       if(stat.ne.0) call stop_program("EOF before END CUSTOMSCALE")
       if(trim(adjustl(buffer)).eq."END "//to_upper(trim(this%name))) exit
       if(trim(adjustl(buffer)).eq."") cycle

       tag = trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag = trim(tag(:scan(tag,"=")-1))
       select case(trim(tag))
       case("INPUT_SIZE")
          call assign_val(buffer, input_size, j)
       case("SCALES")
          if(allocated(this%scales)) deallocate(this%scales)
          allocate(this%scales(input_size), source=0._real32)
          c = 1
          do while(c.le.input_size)
             read(unit,'(A)') buffer
             k = icount(buffer)
             read(buffer,*) (this%scales(j),j=c,c+k-1)
             c = c + k
          end do
          read(unit,'(A)') buffer
          if(trim(adjustl(buffer)).ne."END SCALES")then
             call stop_program("END SCALES not where expected")
          end if
       case default
          call stop_program("Unrecognised line in CUSTOMSCALE card: "// &
               trim(adjustl(buffer)))
       end select
    end do

    call this%init(input_shape=[input_size])

  end subroutine read_custom_scale

  subroutine forward_custom_scale(this, input)
    implicit none

    class(custom_scale_layer_type), intent(inout), target :: this
    class(array_type), dimension(:,:), intent(in) :: input

    integer :: i, s
    type(array_type), pointer :: ptr

    do s = 1, size(input,2)
       do i = 1, size(input,1)
          ptr => this%scales(i)*input(i,s)
          call this%output(i,s)%assign_replacing_history(ptr)
          this%output(i,s)%is_temporary = .false.
       end do
    end do

  end subroutine forward_custom_scale

  function get_attributes_custom_scale(this) result(attributes)
    implicit none

    class(custom_scale_layer_type), intent(in) :: this
    type(onnx_attribute_type), allocatable, dimension(:) :: attributes

    allocate(attributes(0))

  end function get_attributes_custom_scale

  subroutine export_onnx_custom_scale( &
       this, prefix, input_names, &
       nodes, num_nodes, max_nodes, &
       inits, num_inits, max_inits, &
       status, errmsg, format, is_last_layer)
    use athena__onnx_utils, only: emit_node
    use athena__onnx_nop_utils, only: emit_float_initialiser
    implicit none

    class(custom_scale_layer_type), intent(in) :: this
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

    if(present(status)) status = ATHENA_ONNX_OK
    if(present(errmsg)) errmsg = ''
    if(.not.allocated(this%scales))then
       if(present(status)) status = ATHENA_ONNX_UNSUPPORTED
       if(present(errmsg)) errmsg = 'custom scale layer has no scales'
       return
    end if
    if(size(input_names).lt.1)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = 'custom scale layer has no input'
       return
    end if

    call emit_float_initialiser( &
         trim(prefix)//'_scales', this%scales, [size(this%scales)], &
         inits, num_inits)
    call emit_node('Mul', trim(prefix), trim(prefix)//'_output', '', &
         nodes, num_nodes, in1=trim(input_names(1)), &
         in2=trim(prefix)//'_scales')

  end subroutine export_onnx_custom_scale

  function read_custom_scale_layer(unit, verbose) result(layer)
    implicit none

    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose
    class(base_layer_type), allocatable :: layer

    allocate(layer, source=custom_scale_layer_type())
    call layer%read(unit, verbose=verbose)

  end function read_custom_scale_layer

  function create_from_onnx_custom_scale( &
       node, initialisers, value_info, verbose) result(layer)
    implicit none

    type(onnx_node_type), intent(in) :: node
    type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
    type(onnx_tensor_type), dimension(:), intent(in) :: value_info
    integer, optional, intent(in) :: verbose
    class(base_layer_type), allocatable :: layer

    integer :: i

    do i = 1, size(initialisers)
       if(allocated(initialisers(i)%data))then
          if(size(initialisers(i)%data).gt.0)then
             allocate(layer, source=custom_scale_layer_type( &
                  scales=initialisers(i)%data))
             return
          end if
       end if
    end do
    allocate(layer, source=custom_scale_layer_type(scales=[1._real32]))

  end function create_from_onnx_custom_scale

end module custom_layer_io_example
