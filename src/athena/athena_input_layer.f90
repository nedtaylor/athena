module athena__input_layer
  !! Module containing procedures for an input layer
  !!
  !! This module implements the input layer which serves as the entry point
  !! for data into a neural network. It handles data conversion and batching.
  !!
  !! Operation: Accepts external data and converts to internal array_type format
  !!   - Validates input shape matches specified dimensions
  !!   - Handles both dense arrays and graph-structured data
  !!   - No learnable parameters (pass-through layer)
  !!
  !! Properties:
  !!   - First layer in any network architecture
  !!   - Defines expected input shape for subsequent layers
  !!   - Supports multiple input sources in multi-input networks
  use coreutils, only: real32, stop_program
  use athena__base_layer, only: base_layer_type
  use graphstruc, only: graph_type
  use athena__misc_types, only: &
       onnx_node_type, onnx_initialiser_type, onnx_tensor_type
  use diffstruc, only: array_type
  implicit none


  private

  public :: input_layer_type
  public :: read_input_layer, create_from_onnx_input_layer


  type, extends(base_layer_type) :: input_layer_type
     !! Type for an input layer
     integer :: index = 1
     !! Index of the layer
     integer :: num_outputs
     !! Number of outputs
   contains
     procedure, pass(this) :: set_hyperparams => set_hyperparams_input
     !! Set hyperparameters
     procedure, pass(this) :: init => init_input
     !! Initialise layer
     procedure, pass(this) :: print_to_unit => print_to_unit_input
     !! Print layer to unit
     procedure, pass(this) :: read => read_input
     !! Read layer from file
     procedure, pass(this) :: set_input_real
     !! Set input values
     procedure, pass(this) :: set_input_graph
     !! Set input values
     generic :: set => set_input_real, set_input_graph
     !! Generic interface for setting input values
     procedure, pass(this) :: build_from_onnx => build_from_onnx_input
     !! Build fully connected layer from ONNX node and initialiser

     procedure, pass(this) :: discard_history => discard_history_input
     !! Input outputs are non-owning views of caller data
     procedure, pass(this) :: nullify_graph => nullify_graph_input
     !! Never release the caller's input graph from an input layer

     procedure, pass(this) :: forward => forward_input
     !! Forward propagation derived type handler

  end type input_layer_type

  interface input_layer_type
     !! Interface for an input layer
     module function layer_setup( &
          input_shape, index, use_graph_input, verbose &
     ) result(layer)
       !! Set up layer
       integer, dimension(:), optional, intent(in) :: input_shape
       !! Shape of the input data
       integer, optional, intent(in) :: index
       !! Index of the layer
       logical, optional, intent(in) :: use_graph_input
       !! Use graph input
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(input_layer_type) :: layer
       !! Instance of the input layer
     end function layer_setup
  end interface input_layer_type



contains

!###############################################################################
  subroutine discard_history_input(this)
    !! Release no expression history for an input layer
    !!
    !! The input output is a non-owning view of caller data, so releasing its
    !! graph here would free records the caller still owns.
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer

  end subroutine discard_history_input
!###############################################################################


!###############################################################################
  subroutine nullify_graph_input(this)
    !! Do not release the caller's input graph from an input layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer

  end subroutine nullify_graph_input
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!

!###############################################################################
  module function layer_setup( &
       input_shape, index, use_graph_input, verbose &
  ) result(layer)
    !! Set up layer
    implicit none

    ! Arguments
    integer, dimension(:), optional, intent(in) :: input_shape
    !! Shape of the input data
    integer, optional, intent(in) :: index
    !! Index of the layer
    logical, optional, intent(in) :: use_graph_input
    !! Use graph input
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    type(input_layer_type) :: layer
    !! Instance of the input layer

    ! Local variables
    integer :: index_
    !! Index of the layer
    integer :: verbose_
    !! Verbosity level
    logical :: use_graph_input_
    !! Use graph input

    index_ = 1
    verbose_ = 0
    use_graph_input_ = .false.

    if(present(verbose)) verbose_ = verbose

    !---------------------------------------------------------------------------
    ! Set hyperparameters
    !---------------------------------------------------------------------------
    if(present(index)) index_ = index
    if(present(use_graph_input)) use_graph_input_ = use_graph_input
    call layer%set_hyperparams( &
         index = index_, &
         use_graph_input = use_graph_input_, &
         verbose = verbose_ &
    )


    !---------------------------------------------------------------------------
    ! Initialise layer shape
    !---------------------------------------------------------------------------
    if(present(input_shape)) call layer%init(input_shape=input_shape)

  end function layer_setup
!###############################################################################


!###############################################################################
  subroutine set_hyperparams_input( &
       this, &
       input_rank, &
       index, &
       use_graph_input, &
       verbose &
  )
    !! Set hyperparameters for an input layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer
    integer, optional, intent(in) :: input_rank
    !! Rank of the input data
    integer, optional, intent(in) :: index
    !! Index of the layer
    logical, optional, intent(in) :: use_graph_input
    !! Use graph input
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    this%name = "input"
    this%type = "inpt"
    this%input_rank = 0
    if(present(input_rank)) this%input_rank = input_rank
    this%output_rank = this%input_rank
    if(present(index)) this%index = index
    if(present(use_graph_input))then
       this%use_graph_input = use_graph_input
       this%use_graph_output = use_graph_input
    end if

  end subroutine set_hyperparams_input
!###############################################################################


!###############################################################################
  subroutine init_input(this, input_shape, verbose)
    !! Initialise an input layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer
    integer, dimension(:), intent(in) :: input_shape
    !! Shape of the input data
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose)) verbose_ = verbose


    !---------------------------------------------------------------------------
    ! Initialise input shape
    !---------------------------------------------------------------------------
    this%input_rank = size(input_shape, dim=1)
    this%output_rank = this%input_rank
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%output_shape = this%input_shape
    this%num_outputs = product(this%input_shape)


    !---------------------------------------------------------------------------
    ! Allocate arrays
    !---------------------------------------------------------------------------
    this%input_rank = size(this%input_shape)
    this%output_rank = this%input_rank
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_input
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  subroutine print_to_unit_input(this, unit)
    !! Print input layer to unit
    implicit none

    ! Arguments
    class(input_layer_type), intent(in) :: this
    !! Instance of the input layer
    integer, intent(in) :: unit
    !! File unit

    ! Local variables
    integer :: t
    !! Loop index
    character(100) :: fmt
    !! Format string


    ! Write initial parameters
    !---------------------------------------------------------------------------
    write(unit,'(3X,"INPUT_RANK = ",I0)') this%input_rank
    write(unit,'(3X,"INDEX = ",I0)') this%index
    write(fmt,'("(3X,""INPUT_SHAPE ="",",I0,"(1X,I0))")') size(this%input_shape)
    write(unit,fmt) this%input_shape
    write(unit,'(3X,"USE_GRAPH_INPUT = ",L1)') this%use_graph_input

  end subroutine print_to_unit_input
!###############################################################################


!###############################################################################
  subroutine read_input(this, unit, verbose)
    !! Read an input layer from a file
    use athena__tools_infile, only: assign_val, assign_vec, get_val
    use coreutils, only: to_lower, to_upper, icount
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level
    integer :: stat
    !! File status
    integer :: itmp1= 0
    !! Temporary integer

    ! Local variables
    integer :: input_rank = 0
    !! Rank of the input data
    integer :: index = 1
    !! Index of the input layer
    integer, dimension(:), allocatable :: input_shape
    !! Shape of the input data
    logical :: use_graph_input = .false.
    !! Use graph input
    character(256) :: buffer, tag, err_msg
    !! Buffer for reading lines, tag for identifying lines, error message


    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose)) verbose_ = verbose


    ! Loop over tags in layer card
    !---------------------------------------------------------------------------
    tag_loop: do

       ! Check for end of file
       !------------------------------------------------------------------------
       read(unit,'(A)',iostat=stat) buffer
       if(stat.ne.0)then
          write(err_msg,'("file encountered error (EoF?) before END ",A)') &
               to_upper(this%name)
          call stop_program(err_msg)
          return
       end if
       if(trim(adjustl(buffer)).eq."") cycle tag_loop

       ! Check for end of layer card
       !------------------------------------------------------------------------
       if(trim(adjustl(buffer)).eq."END INPUT")then
          backspace(unit)
          exit tag_loop
       end if

       tag=trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag=trim(tag(:scan(tag,"=")-1))

       ! Read parameters from save file
       !------------------------------------------------------------------------
       select case(trim(tag))
       case("INPUT_RANK")
          call assign_val(buffer, input_rank, itmp1)
       case("INDEX")
          call assign_val(buffer, index, itmp1)
       case("INPUT_SHAPE")
          itmp1 = icount(get_val(buffer))
          allocate(input_shape(itmp1))
          call assign_vec(buffer, input_shape, itmp1)
       case("USE_GRAPH_INPUT")
          call assign_val(buffer, use_graph_input, itmp1)
       case default
          ! Don't look for "e" due to scientific notation of numbers
          ! ... i.e. exponent (E+00)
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
    if(.not.allocated(input_shape))then
       write(err_msg,'("No input shape found in ",A)') to_upper(this%name)
       call stop_program(err_msg)
       return
    end if


    ! Set hyperparameters and initialise layer
    !---------------------------------------------------------------------------
    call this%set_hyperparams( &
         input_rank = input_rank, &
         index = index, &
         use_graph_input = use_graph_input, &
         verbose = verbose_ &
    )
    call this%init(input_shape = input_shape)


    ! Check for end of layer card
    !---------------------------------------------------------------------------
    read(unit,'(A)') buffer
    if(trim(adjustl(buffer)).ne."END INPUT")then
       write(0,*) trim(adjustl(buffer))
       write(err_msg,'("END ",A," not where expected")') to_upper(this%name)
       call stop_program(err_msg)
       return
    end if

  end subroutine read_input
!###############################################################################


!###############################################################################
  function read_input_layer(unit, verbose) result(layer)
    !! Read an input layer from a file
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    class(base_layer_type), allocatable :: layer
    !! Instance of the input layer

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level


    if(present(verbose)) verbose_ = verbose
    allocate(layer, source=input_layer_type())
    call layer%read(unit, verbose=verbose_)

  end function read_input_layer
!###############################################################################


!###############################################################################
  subroutine build_from_onnx_input(this, node, initialisers, value_info, verbose )
    !! Read ONNX attributes for fully connected layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the fully connected layer
    type(onnx_node_type), intent(in) :: node
    !! ONNX node information
    type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
    !! ONNX initialiser information
    type(onnx_tensor_type), dimension(:), intent(in) :: value_info
    !! ONNX value info
    integer, intent(in) :: verbose
    !! Verbosity level

  end subroutine build_from_onnx_input
!###############################################################################


!###############################################################################
  function create_from_onnx_input_layer(node, initialisers, value_info, verbose) &
       result(layer)
    !! Build fully connected layer from attributes and return layer
    implicit none

    ! Arguments
    type(onnx_node_type), intent(in) :: node
    !! ONNX node information
    type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
    !! ONNX initialiser information
    type(onnx_tensor_type), dimension(:), intent(in) :: value_info
    !! ONNX value info
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    class(base_layer_type), allocatable :: layer
    !! Instance of the 2D convolutional layer

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level

    if(present(verbose)) verbose_ = verbose
    allocate(layer, source=input_layer_type())
    call layer%build_from_onnx(node, initialisers, value_info, verbose=verbose_)

  end function create_from_onnx_input_layer
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  subroutine forward_input(this, input)
    !! Forward propagation for an input layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout), target :: this
    !! Instance of the input layer
    class(array_type), dimension(:,:), intent(in) :: input
    !! Input data

    ! Local variables
    integer :: i, j
    !! Loop indices

    if(allocated(this%output))then
       if(any(shape(this%output).ne.shape(input)))then
          deallocate(this%output)
          allocate(this%output(size(input,1),size(input,2)))
       end if
    else
       allocate(this%output(size(input,1),size(input,2)))
    end if

    do i = 1, size(input, 1)
       do j = 1, size(input, 2)
          if(.not.input(i,j)%allocated)then
             call stop_program('Input to input layer not allocated')
             return
          end if
          call this%output(i,j)%assign_shallow( input(i,j) )
          this%output(i,j)%is_temporary = .false.
       end do
    end do

  end subroutine forward_input
!###############################################################################


!###############################################################################
  subroutine set_input_real(this, input)
    !! Set input values for an input layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer
    real(real32), dimension(..), intent(in) :: input
    !! Input data

    call this%output(1,1)%set( input )
    this%output(1,1)%is_temporary = .false.

  end subroutine set_input_real
!-------------------------------------------------------------------------------
  subroutine set_input_graph(this, input, input_requires_grad)
    !! Set input values for an input layer
    implicit none

    ! Arguments
    class(input_layer_type), intent(inout) :: this
    !! Instance of the input layer
    type(graph_type), dimension(:), intent(in) :: input
    !! Input data
    logical, intent(in), optional :: input_requires_grad
    !! Boolean whether the input requires gradient. Default is .false.

    integer :: s
    logical :: input_requires_grad_ = .false.

    if(present(input_requires_grad)) input_requires_grad_ = input_requires_grad

    if(allocated(this%output))then
       if(any(shape(this%output).ne.[2,size(input)]))then
          deallocate(this%output)
          allocate(this%output(2,size(input)))
       end if
    else
       allocate(this%output(2,size(input)))
    end if

    do s = 1, size(input)
       if(this%output(1,s)%allocated) call this%output(1,s)%deallocate()
       if(this%output(2,s)%allocated) call this%output(2,s)%deallocate()
       call this%output(1,s)%allocate( &
            array_shape = [ &
                 input(s)%num_vertex_features, input(s)%num_vertices &
            ] &
       )
       call this%output(1,s)%zero_grad()
       call this%output(1,s)%set_requires_grad(input_requires_grad_)
       call this%output(1,s)%set( input(s)%vertex_features )
       this%output(1,s)%is_temporary = .false.
       if(input(s)%num_edge_features.le.0) cycle
       call this%output(2,s)%allocate( &
            array_shape = [ &
                 input(s)%num_edge_features, input(s)%num_edges &
            ] &
       )
       call this%output(2,s)%zero_grad()
       call this%output(2,s)%set_requires_grad(input_requires_grad_)
       call this%output(2,s)%set( input(s)%edge_features )
       this%output(2,s)%is_temporary = .false.
    end do

  end subroutine set_input_graph
!###############################################################################

end module athena__input_layer
