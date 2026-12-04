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


program two_input_io
  use coreutils, only: real32, stop_program
  use athena
  use two_input_io_example
  implicit none

  type(network_type) :: network, text_network, onnx_network
  type(array_type), dimension(2,1) :: x
  class(*), dimension(:,:), allocatable :: prediction
  real(real32), allocatable :: reference(:,:), text_output(:,:)
  real(real32), allocatable :: onnx_output(:,:)
  integer :: status, unit
  logical :: success, found
  character(512) :: errmsg

  character(*), parameter :: text_file = &
       "example/two_input_io/two_input_io.txt"
  character(*), parameter :: onnx_file = &
       "example/two_input_io/two_input_io.json"

  success = .true.
  found = .false.

  call x(1,1)%allocate(array_shape=[3,1])
  call x(2,1)%allocate(array_shape=[3,1])
  call x(1,1)%set(reshape([1.0_real32, 2.0_real32, 3.0_real32], [3,1]))
  call x(2,1)%set(reshape([4.0_real32, -1.0_real32, 0.5_real32], [3,1]))

  call register_layer_type("customsum", read_sum_layer, status)
  if(status.ne.0) call stop_program("failed to register custom text reader")
  call register_onnx_layer_creator( &
       "Sum", create_from_onnx_sum_layer, status)
  if(status.ne.0) call stop_program("failed to register custom ONNX creator")

  call network%add(input_layer_type(input_shape=[3], index=1))
  call network%add(input_layer_type(input_shape=[3], index=2))
  call network%add(sum_layer_type(input_rank=1), input_list=[1,2])
  call network%add(full_layer_type(num_outputs=1))
  call network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call network%set_batch_size(1)
  call network%set_inference_mode()
  prediction = network%predict(x)
  select type(prediction)
  type is(real(real32))
     allocate(reference, source=prediction)
  type is(array_type)
     allocate(reference, source=prediction(1,1)%val)
  class default
     call stop_program("unexpected prediction type")
  end select

  call network%print(text_file, verbose=1, status=status, errmsg=errmsg)
  if(status.ne.ATHENA_MODEL_OK) call stop_program(trim(errmsg))
  call text_network%read(text_file)
  call text_network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call text_network%set_batch_size(1)
  call text_network%set_inference_mode()
  text_output = evaluate_network(text_network, x)

  call write_onnx(onnx_file, network, verbose=1, status=status, &
       errmsg=errmsg)
  if(status.ne.ATHENA_ONNX_OK) call stop_program(trim(errmsg))
  onnx_network = read_onnx(onnx_file, status=status, errmsg=errmsg)
  if(status.ne.ATHENA_ONNX_OK) call stop_program(trim(errmsg))
  call onnx_network%compile( &
       optimiser=base_optimiser_type(learning_rate=0.01_real32), &
       loss_method="mse" &
  )
  call onnx_network%set_batch_size(1)
  call onnx_network%set_inference_mode()
  onnx_output = evaluate_network(onnx_network, x)

  call require_same(text_output, reference, "text", success)
  call require_same(onnx_output, reference, "ONNX", success)
  call require_sum_state(text_network, found, success)
  if(.not.found)then
     success = .false.
     write(0,*) "text round-trip lost custom sum layer"
  end if
  found = .false.
  call require_sum_state(onnx_network, found, success)
  if(.not.found)then
     success = .false.
     write(0,*) "ONNX round-trip lost custom sum layer"
  end if

  call x(1,1)%deallocate()
  call x(2,1)%deallocate()
  open(newunit=unit, file=text_file)
  close(unit, status="delete")
  open(newunit=unit, file=onnx_file)
  close(unit, status="delete")

  if(success)then
     write(*,*) 'two_input_io example passed'
  else
     write(0,*) 'two_input_io example failed'
     stop 1
  end if

contains

  function evaluate_network(net, input) result(output)
    type(network_type), intent(inout) :: net
    type(array_type), dimension(:,:), intent(in) :: input
    real(real32), allocatable :: output(:,:)
    class(*), dimension(:,:), allocatable :: prediction
    integer :: leaf_id

    prediction = net%predict(input)
    select type(prediction)
    type is(real(real32))
       allocate(output, source=prediction)
    type is(array_type)
       allocate(output, source=prediction(1,1)%val)
    class default
       call stop_program("unexpected prediction type")
       allocate(output(0,0))
    end select
  end function evaluate_network

  subroutine require_same(output, reference, label, success)
    real(real32), intent(in) :: output(:,:), reference(:,:)
    character(*), intent(in) :: label
    logical, intent(inout) :: success

    if(any(shape(output).ne.shape(reference)))then
       success = .false.
       write(0,*) trim(label)//" output shape changed"
    elseif(any(abs(output-reference).gt.1.E-5_real32))then
       success = .false.
       write(0,*) trim(label)//" output changed"
    end if
  end subroutine require_same

  subroutine require_sum_state(net, found, success)
    type(network_type), intent(in) :: net
    logical, intent(out) :: found
    logical, intent(inout) :: success
    integer :: i

    found = .false.
    do i = 1, size(net%model)
       select type(layer => net%model(i)%layer)
       type is(sum_layer_type)
          found = .true.
          if(.not.allocated(layer%input_shape))then
             success = .false.
             write(0,*) "custom sum layer lost input shape"
          elseif(any(layer%input_shape.ne.[3]))then
             success = .false.
             write(0,*) "custom sum layer state changed"
          end if
       end select
    end do
  end subroutine require_sum_state

end program two_input_io
