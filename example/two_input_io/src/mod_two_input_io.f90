module two_input_io_example
  !! Example custom two-input sum layer with text and ONNX IO
  use coreutils, only: real32, stop_program, to_upper, icount
  use athena
  use diffstruc, only: array_type, operator(+)
  implicit none

  private

  public :: sum_layer_type
  public :: sum_layer
  public :: read_sum_layer
  public :: create_from_onnx_sum_layer

  type, extends(merge_layer_type) :: sum_layer_type
     !! Two-input element-wise sum layer
   contains
     procedure, pass(this) :: set_hyperparams => set_hyperparams_sum
     procedure, pass(this) :: init => init_sum
     procedure, pass(this) :: read => read_sum
     procedure, pass(this) :: print_to_unit => print_to_unit_sum
     procedure, pass(this) :: calc_input_shape => calc_input_shape_sum
     procedure, pass(this) :: combine => combine_sum
     procedure, pass(this) :: export_onnx_layer => export_onnx_sum
  end type sum_layer_type

  interface sum_layer_type
     module function sum_layer(input_rank) result(layer)
       integer, intent(in) :: input_rank
       type(sum_layer_type) :: layer
     end function sum_layer
  end interface sum_layer_type

contains

  module function sum_layer(input_rank) result(layer)
    implicit none

    integer, intent(in) :: input_rank
    type(sum_layer_type) :: layer

    call layer%set_hyperparams(input_rank)

  end function sum_layer

  subroutine set_hyperparams_sum(this, input_rank)
    implicit none

    class(sum_layer_type), intent(inout) :: this
    integer, intent(in) :: input_rank

    this%name = "customsum"
    this%type = "merg"
    this%merge_mode = 1
    this%input_rank = input_rank
    this%output_rank = input_rank
    this%onnx_exportable = .true.
    this%input_layer_ids = [1, 2]
    this%num_input_layers = 2

  end subroutine set_hyperparams_sum

  subroutine init_sum(this, input_shape, verbose)
    implicit none

    class(sum_layer_type), intent(inout) :: this
    integer, dimension(:), intent(in) :: input_shape
    integer, optional, intent(in) :: verbose

    this%name = "customsum"
    this%type = "merg"
    this%input_rank = size(input_shape)
    this%output_rank = this%input_rank
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%output_shape = this%input_shape
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_sum

  subroutine print_to_unit_sum(this, unit)
    implicit none

    class(sum_layer_type), intent(in) :: this
    integer, intent(in) :: unit

    character(100) :: fmt

    write(unit,'(3X,"INPUT_RANK = ",I0)') this%input_rank
    write(fmt,'("(3X,""INPUT_SHAPE ="",",I0,"(1X,I0))")') &
         size(this%input_shape)
    write(unit,fmt) this%input_shape

  end subroutine print_to_unit_sum

  subroutine read_sum(this, unit, verbose)
    use athena__tools_infile, only: assign_val, assign_vec, get_val
    implicit none

    class(sum_layer_type), intent(inout) :: this
    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose

    integer :: stat, input_rank, n, found
    integer, allocatable :: input_shape(:)
    character(256) :: buffer, tag

    this%name = "customsum"
    this%type = "merg"
    input_rank = 1
    found = 0

    do
       read(unit,'(A)',iostat=stat) buffer
       if(stat.ne.0) call stop_program("EOF before END CUSTOMSUM")
       if(trim(adjustl(buffer)).eq."END "//to_upper(trim(this%name))) exit
       if(trim(adjustl(buffer)).eq."") cycle

       tag = trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag = trim(tag(:scan(tag,"=")-1))
       select case(trim(tag))
       case("INPUT_RANK")
          call assign_val(buffer, input_rank, found)
       case("INPUT_SHAPE")
          n = icount(get_val(buffer))
          if(allocated(input_shape)) deallocate(input_shape)
          allocate(input_shape(n), source=1)
          call assign_vec(buffer, input_shape, n)
       case default
          call stop_program("Unrecognised line in CUSTOMSUM card: "// &
               trim(adjustl(buffer)))
       end select
    end do

    if(.not.allocated(input_shape)) allocate(input_shape(input_rank), source=1)
    call this%init(input_shape=input_shape)

  end subroutine read_sum

  function calc_input_shape_sum(this, input_shapes) result(input_shape)
    implicit none

    class(sum_layer_type), intent(in) :: this
    integer, dimension(:,:), intent(in) :: input_shapes
    integer, allocatable, dimension(:) :: input_shape

    integer :: i

    do i = 2, size(input_shapes,2)
       if(any(input_shapes(:,1).ne.input_shapes(:,i)))then
          call stop_program("All input shapes to custom sum layer must match")
          return
       end if
    end do
    allocate(input_shape(size(input_shapes,1)))
    input_shape = input_shapes(:,1)

  end function calc_input_shape_sum

  subroutine combine_sum(this, input_list)
    implicit none

    class(sum_layer_type), intent(inout) :: this
    type(array_ptr_type), dimension(:), intent(in) :: input_list

    integer :: i, s
    type(array_type), pointer :: ptr

    if(size(input_list).lt.2)then
       call stop_program("custom sum layer requires two inputs")
       return
    end if

    if(allocated(this%output))then
       if(any(shape(this%output).ne.shape(input_list(1)%array)))then
          deallocate(this%output)
          allocate(this%output( &
               size(input_list(1)%array,1), &
               size(input_list(1)%array,2)))
       end if
    else
       allocate(this%output( &
            size(input_list(1)%array,1), &
            size(input_list(1)%array,2)))
    end if

    do s = 1, size(input_list(1)%array,2)
       do i = 1, size(input_list(1)%array,1)
          ptr => input_list(1)%array(i,s) + input_list(2)%array(i,s)
          call this%output(i,s)%zero_grad()
          call this%output(i,s)%assign_replacing_history(ptr)
          this%output(i,s)%is_temporary = .false.
       end do
    end do

  end subroutine combine_sum

  subroutine export_onnx_sum( &
       this, prefix, input_names, &
       nodes, num_nodes, max_nodes, &
       inits, num_inits, max_inits, &
       status, errmsg, format, is_last_layer)
    use athena__onnx_utils, only: emit_node
    implicit none

    class(sum_layer_type), intent(in) :: this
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
    if(size(input_names).lt.2)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = 'custom sum layer needs two inputs'
       return
    end if
    call emit_node('Sum', trim(prefix), trim(prefix)//'_output', '', &
         nodes, num_nodes, in1=trim(input_names(1)), &
         in2=trim(input_names(2)))

  end subroutine export_onnx_sum

  function read_sum_layer(unit, verbose) result(layer)
    implicit none

    integer, intent(in) :: unit
    integer, optional, intent(in) :: verbose
    class(base_layer_type), allocatable :: layer

    allocate(layer, source=sum_layer_type(input_rank=1))
    call layer%read(unit, verbose=verbose)

  end function read_sum_layer

  function create_from_onnx_sum_layer( &
       node, initialisers, value_info, verbose) result(layer)
    implicit none

    type(onnx_node_type), intent(in) :: node
    type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
    type(onnx_tensor_type), dimension(:), intent(in) :: value_info
    integer, optional, intent(in) :: verbose
    class(base_layer_type), allocatable :: layer

    allocate(layer, source=sum_layer_type(input_rank=1))

  end function create_from_onnx_sum_layer

end module two_input_io_example
