module athena__moe_combine_layer
  !! Module containing the mixture-of-experts combine layer
  !!
  !! The combine layer accepts a list of inputs ordered as
  !! `[router_gates, expert_1, ..., expert_N]` and forms
  !!
  !! \[ \mathbf{y} = \sum_{e=1}^{N} g_e \mathbf{h}_e \]
  !!
  !! where \(g_e\) is the router gate for expert \(e\) and
  !! \(\mathbf{h}_e\) is that expert's output. The operation is differentiable
  !! with respect to both the gates and every expert output.
  use coreutils, only: real32, stop_program
  use athena__base_layer, only: merge_layer_type, base_layer_type
  use athena__diffstruc_extd, only: array_ptr_type, moe_combine
  use diffstruc, only: array_type, concat, reshape
  implicit none


  private

  public :: moe_combine_layer_type
  public :: read_moe_combine_layer


  type, extends(merge_layer_type) :: moe_combine_layer_type
     !! Type for the mixture-of-experts combine layer
     integer :: num_experts = 0
     !! Number of experts (number of inputs minus the gate input)
   contains
     procedure, pass(this) :: set_hyperparams => set_hyperparams_moe_combine
     !! Set the hyperparameters for the combine layer
     procedure, pass(this) :: init => init_moe_combine
     !! Initialise the combine layer
     procedure, pass(this) :: print_to_unit => print_to_unit_moe_combine
     !! Print the layer to a file
     procedure, pass(this) :: read => read_moe_combine
     !! Read the layer from a file

     procedure, pass(this) :: calc_input_shape => calc_input_shape_moe_combine
     !! Calculate input shape based on the shapes of the input layers

     procedure, pass(this) :: combine => combine_moe
     !! Combine the router gates and expert outputs
  end type moe_combine_layer_type

  interface moe_combine_layer_type
     !! Interface for setting up the combine layer
     module function layer_setup( &
          input_layer_ids, input_rank, verbose &
     ) result(layer)
       !! Setup a mixture-of-experts combine layer
       integer, dimension(:), intent(in) :: input_layer_ids
       !! Input layer IDs, ordered as [router, expert_1, ..., expert_N]
       integer, optional, intent(in) :: input_rank
       !! Input rank
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(moe_combine_layer_type) :: layer
       !! Instance of the combine layer
     end function layer_setup
  end interface moe_combine_layer_type


contains

!###############################################################################
  module function layer_setup( &
       input_layer_ids, input_rank, verbose &
  ) result(layer)
    !! Setup a mixture-of-experts combine layer
    implicit none

    ! Arguments
    integer, dimension(:), intent(in) :: input_layer_ids
    !! Input layer IDs, ordered as [router, expert_1, ..., expert_N]
    integer, optional, intent(in) :: input_rank
    !! Input rank
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    type(moe_combine_layer_type) :: layer
    !! Instance of the combine layer

    ! Local variables
    integer :: input_rank_ = 1
    !! Input rank
    integer :: verbose_ = 0
    !! Verbosity level

    verbose_ = 0
    input_rank_ = 1
    if(present(verbose)) verbose_ = verbose
    if(present(input_rank)) input_rank_ = input_rank

    call layer%set_hyperparams( &
         input_layer_ids = input_layer_ids, &
         input_rank = input_rank_, &
         verbose = verbose_ &
    )

  end function layer_setup
!###############################################################################


!###############################################################################
  subroutine set_hyperparams_moe_combine( &
       this, input_layer_ids, input_rank, verbose &
  )
    !! Set the hyperparameters for the combine layer
    implicit none

    ! Arguments
    class(moe_combine_layer_type), intent(inout) :: this
    !! Instance of the combine layer
    integer, dimension(:), intent(in) :: input_layer_ids
    !! Input layer IDs, ordered as [router, expert_1, ..., expert_N]
    integer, intent(in) :: input_rank
    !! Input rank
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    if(size(input_layer_ids) .lt. 2)then
       call stop_program( &
            "moe_combine: at least one gate and one expert are required" &
       )
       return
    end if

    this%name = "moe_combine"
    this%type = "moec"
    ! A dedicated merge mode keeps the generic network shape checks from
    ! treating the gate and expert inputs as pointwise or concatenated.
    this%merge_mode = 0
    this%input_layer_ids = input_layer_ids
    this%num_input_layers = size(input_layer_ids)
    this%num_experts = size(input_layer_ids) - 1
    this%input_rank = input_rank
    this%output_rank = input_rank

  end subroutine set_hyperparams_moe_combine
!###############################################################################


!###############################################################################
  subroutine init_moe_combine(this, input_shape, verbose)
    !! Initialise the combine layer
    implicit none

    ! Arguments
    class(moe_combine_layer_type), intent(inout) :: this
    !! Instance of the combine layer
    integer, dimension(:), intent(in) :: input_shape
    !! Input shape (the shared expert output shape)
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%input_rank = size(this%input_shape)
    this%output_shape = this%input_shape
    this%output_rank = size(this%output_shape)

    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_moe_combine
!###############################################################################


!###############################################################################
  subroutine print_to_unit_moe_combine(this, unit)
    !! Print the combine layer to a unit
    implicit none

    ! Arguments
    class(moe_combine_layer_type), intent(in) :: this
    !! Instance of the combine layer
    integer, intent(in) :: unit
    !! File unit

    ! Local variables
    character(100) :: fmt
    !! Format string

    write(unit,'(3X,"INPUT_RANK = ",I0)') this%input_rank
    write(fmt,'("(3X,""INPUT_SHAPE ="",",I0,"(1X,I0))")') &
         size(this%input_shape)
    write(unit,fmt) this%input_shape
    write(fmt,'("(3X,""INPUT_LAYER_IDS ="",",I0,"(1X,I0))")') &
         size(this%input_layer_ids)
    write(unit,fmt) this%input_layer_ids

  end subroutine print_to_unit_moe_combine
!###############################################################################


!###############################################################################
  subroutine read_moe_combine(this, unit, verbose)
    !! Read the combine layer from a file
    use athena__tools_infile, only: assign_val, assign_vec, get_val
    use coreutils, only: to_lower, to_upper, icount
    implicit none

    ! Arguments
    class(moe_combine_layer_type), intent(inout) :: this
    !! Instance of the combine layer
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: stat, verbose_ = 0
    !! File status and verbosity level
    integer :: itmp1 = 0
    !! Temporary integer
    integer :: input_rank = 0
    !! Input rank
    integer, dimension(:), allocatable :: input_shape, input_layer_ids
    !! Input shape and IDs
    character(256) :: buffer, tag, err_msg
    !! Buffer, tag, and error message

    verbose_ = 0
    input_rank = 0
    itmp1 = 0
    if(present(verbose)) verbose_ = verbose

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
          allocate(input_shape(itmp1), source=0)
          call assign_vec(buffer, input_shape, itmp1)
       case("INPUT_RANK")
          call assign_val(buffer, input_rank, itmp1)
       case("INPUT_LAYER_IDS")
          itmp1 = icount(get_val(buffer))
          allocate(input_layer_ids(itmp1), source=0)
          call assign_vec(buffer, input_layer_ids, itmp1)
       case default
          ! Don't look for "e" due to scientific notation of numbers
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

    if(.not.allocated(input_layer_ids))then
       call stop_program("moe_combine: INPUT_LAYER_IDS not found")
       return
    end if
    if(.not.allocated(input_shape))then
       call stop_program("moe_combine: INPUT_SHAPE not found")
       return
    end if
    if(input_rank.eq.0) input_rank = size(input_shape)

    call this%set_hyperparams( &
         input_layer_ids = input_layer_ids, &
         input_rank = input_rank, &
         verbose = verbose_ &
    )
    call this%init(input_shape = input_shape)

    read(unit,'(A)') buffer
    if(trim(adjustl(buffer)).ne."END "//to_upper(trim(this%name)))then
       write(0,*) trim(adjustl(buffer))
       write(err_msg,'("END ",A," not where expected")') to_upper(this%name)
       call stop_program(err_msg)
       return
    end if

  end subroutine read_moe_combine
!###############################################################################


!###############################################################################
  function read_moe_combine_layer(unit, verbose) result(layer)
    !! Read a combine layer from a file and return it
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    class(base_layer_type), allocatable :: layer
    !! Instance of the combine layer

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    allocate(layer, source=moe_combine_layer_type( &
         input_layer_ids=[0,0], input_rank=1))
    call layer%read(unit, verbose=verbose_)

  end function read_moe_combine_layer
!###############################################################################


!###############################################################################
  function calc_input_shape_moe_combine(this, input_shapes) result(input_shape)
    !! Calculate the shared expert input shape
    implicit none

    ! Arguments
    class(moe_combine_layer_type), intent(in) :: this
    !! Instance of the combine layer
    integer, dimension(:,:), intent(in) :: input_shapes
    !! Input shapes, one column per input layer
    integer, allocatable, dimension(:) :: input_shape
    !! Calculated expert output shape

    ! Local variables
    integer :: i
    !! Input index

    if(size(input_shapes,2) .lt. 2)then
       call stop_program( &
            "moe_combine: at least one gate and one expert are required" &
       )
       allocate(input_shape(0))
       return
    end if

    if(input_shapes(1,1) .ne. size(input_shapes,2) - 1)then
       call stop_program( &
            "moe_combine: gate shape does not match the number of experts" &
       )
       allocate(input_shape(0))
       return
    end if

    input_shape = input_shapes(:,2)
    do i = 3, size(input_shapes,2)
       if(any(input_shapes(:,i) .ne. input_shape))then
          call stop_program( &
               "moe_combine: all expert outputs must have the same shape" &
          )
          return
       end if
    end do

  end function calc_input_shape_moe_combine
!###############################################################################


!###############################################################################
  subroutine combine_moe(this, input_list)
    !! Combine the router gates and expert outputs
    implicit none

    ! Arguments
    class(moe_combine_layer_type), intent(inout) :: this
    !! Instance of the combine layer
    type(array_ptr_type), dimension(:), intent(in) :: input_list
    !! Input values ordered as [router_gates, expert_1, ..., expert_N]

    ! Local variables
    integer :: i
    !! Loop index
    integer :: num_experts, num_features, num_tokens
    !! Resolved input dimensions
    logical :: token_level
    !! Whether the inputs carry a token dimension
    type(array_type), pointer :: gates
    !! Router gates
    type(array_type), pointer :: expert
    !! Current expert output
    type(array_type), pointer :: stacked
    !! Expert outputs stacked along the first dimension
    type(array_type), pointer :: ptr
    !! Combined output

    if(size(input_list) .lt. 2)then
       call stop_program( &
            "moe_combine: at least one gate and one expert are required" &
       )
       return
    end if
    if(.not.associated(input_list(1)%array))then
       call stop_program("moe_combine: router gates are not associated")
       return
    end if
    if(size(input_list(1)%array,1) .ne. 1 .or. &
         size(input_list(1)%array,2) .ne. 1)then
       call stop_program( &
            "moe_combine: gates must be supplied as one array node" &
       )
       return
    end if
    if(.not.input_list(1)%array(1,1)%allocated)then
       call stop_program("moe_combine: router gates are not allocated")
       return
    end if

    num_experts = size(input_list) - 1
    gates => input_list(1)%array(1,1)
    token_level = size(gates%shape) .gt. 1

    if(token_level)then
       if(size(gates%shape) .ne. 2)then
          call stop_program( &
               "moe_combine: rank-2 gates must have shape [num_experts, tokens]" &
          )
          return
       end if
       if(gates%shape(1) .ne. num_experts)then
          call stop_program( &
               "moe_combine: gate shape does not match the number of experts" &
          )
          return
       end if
       num_tokens = gates%shape(2)
       if(num_tokens .lt. 1)then
          call stop_program("moe_combine: token dimension must be positive")
          return
       end if
       if(size(gates%val,1) .ne. num_experts*num_tokens)then
          call stop_program( &
               "moe_combine: gate storage does not match its shape" &
          )
          return
       end if
    else
       if(size(gates%val,1) .ne. num_experts)then
          call stop_program( &
               "moe_combine: gate shape does not match the number of experts" &
          )
          return
       end if
       num_tokens = size(gates%val,2)
    end if

    num_features = 0
    do i = 2, size(input_list)
       if(.not.associated(input_list(i)%array))then
          call stop_program("moe_combine: expert output is not associated")
          return
       end if
       if(size(input_list(i)%array,1) .ne. 1 .or. &
            size(input_list(i)%array,2) .ne. 1)then
          call stop_program( &
               "moe_combine: each expert must be supplied as one array node" &
          )
          return
       end if
       expert => input_list(i)%array(1,1)
       if(.not.expert%allocated)then
          call stop_program("moe_combine: expert output is not allocated")
          return
       end if

       if(token_level)then
          if(size(expert%shape) .ne. 2)then
             call stop_program( &
                  "moe_combine: rank-2 experts must have shape "// &
                  "[num_features, tokens]" &
             )
             return
          end if
          if(expert%shape(2) .ne. num_tokens)then
             call stop_program( &
                  "moe_combine: gates and experts must have the same "// &
                  "token count" &
             )
             return
          end if
          if(num_features.eq.0)then
             num_features = expert%shape(1)
          elseif(expert%shape(1) .ne. num_features)then
             call stop_program( &
                  "moe_combine: all expert outputs must have the same shape" &
             )
             return
          end if
          if(size(expert%val,1) .ne. num_features*num_tokens)then
             call stop_program( &
                  "moe_combine: expert storage does not match its shape" &
             )
             return
          end if
       else
          if(num_features.eq.0)then
             num_features = size(expert%val,1)
          elseif(size(expert%val,1) .ne. num_features)then
             call stop_program( &
                  "moe_combine: all expert outputs must have the same shape" &
             )
             return
          end if
          if(size(expert%val,2) .ne. num_tokens)then
             call stop_program( &
                  "moe_combine: gates and experts must have the same "// &
                  "token count" &
             )
             return
          end if
       end if
    end do
    if(num_features .lt. 1)then
       call stop_program("moe_combine: expert output must be non-empty")
       return
    end if

    ! Stack the expert outputs into one differentiable array. Rank-2 experts are
    ! flattened first so concat stacks whole expert blocks instead of the last
    ! logical dimension.
    if(token_level)then
       stacked => reshape( &
            input_list(2)%array(1,1), [num_features*num_tokens] &
       )
       do i = 3, size(input_list)
          stacked => concat( &
               stacked, &
               reshape(input_list(i)%array(1,1), [num_features*num_tokens]), &
               dim=1 &
          )
       end do
    else
       stacked => input_list(2)%array(1,1)
       do i = 3, size(input_list)
          stacked => concat(stacked, input_list(i)%array(1,1), dim=1)
       end do
    end if

    ptr => moe_combine(gates, stacked, num_experts, num_features)

    if(allocated(this%output))then
       if(any(shape(this%output).ne.[1,1]))then
          deallocate(this%output)
          allocate(this%output(1,1))
       end if
    else
       allocate(this%output(1,1))
    end if
    call this%output(1,1)%assign_replacing_history(ptr)
    this%output(1,1)%is_temporary = .false.

    ! Rank-2 metadata is driven only by the logical rank of the gates. A
    ! rank-1 logical shape keeps its batch/token columns in %val and remains
    ! rank 1 metadata.
    if(token_level)then
       this%output_shape = [num_features, num_tokens]
       this%output_rank = 2
    else
       this%output_shape = [num_features]
       this%output_rank = 1
    end if

  end subroutine combine_moe
!###############################################################################

end module athena__moe_combine_layer
