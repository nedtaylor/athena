module athena__multihead_attention_layer
  !! Module containing the transformer multi-head self-attention layer
  !!
  !! The layer projects an input sequence into fused queries, keys and values,
  !! applies scaled dot-product self-attention independently per head, and
  !! projects the concatenated heads back to the output feature dimension.
  !!
  !! Tensor convention:
  !! - input shape `[num_inputs, seq_len]`
  !! - output shape `[num_outputs, seq_len]`
  !!
  !! The fused QKV projection has shape `[3*num_outputs, num_inputs]`.
  !! `num_outputs` must be divisible by `num_heads`.
  use coreutils, only: real32, stop_program
  use athena__base_layer, only: learnable_layer_type, base_layer_type
  use athena__misc_types, only: base_actv_type, base_init_type, &
       onnx_node_type, onnx_initialiser_type, &
       ATHENA_ONNX_OK, ATHENA_ONNX_INVALID
  use diffstruc, only: array_type, matmul, operator(+)
  use athena__diffstruc_extd, only: multihead_attention
  use athena__initialiser_data, only: data_init_type
  use athena__onnx_utils, only: emit_node, emit_activation_node, &
       emit_split_node
  use athena__onnx_nop_utils, only: emit_float_initialiser
  implicit none


  private

  public :: multihead_attention_layer_type
  public :: read_multihead_attention_layer


  type, extends(learnable_layer_type) :: multihead_attention_layer_type
     !! Type for a transformer multi-head self-attention layer
     integer :: num_inputs = 0
     !! Number of input features
     integer :: num_outputs = 0
     !! Number of output features
     integer :: num_heads = 1
     !! Number of attention heads
     integer :: head_dim = 0
     !! Feature dimension of each head
     logical :: causal = .false.
     !! Whether to apply a causal mask
   contains
     procedure, pass(this) :: get_num_params => get_num_params_attention
     !! Get the number of parameters for the attention layer
     procedure, pass(this) :: set_hyperparams => set_hyperparams_attention
     !! Set the hyperparameters for the attention layer
     procedure, pass(this) :: init => init_attention
     !! Initialise the attention layer
     procedure, pass(this) :: print_to_unit => print_to_unit_attention
     !! Print the layer to a file
     procedure, pass(this) :: read => read_attention
     !! Read the layer from a file

     procedure, pass(this) :: forward => forward_attention
     !! Forward propagation
     procedure, pass(this) :: export_onnx_layer => export_onnx_attention
     !! Export the attention layer to ONNX

     final :: finalise_attention
     !! Finalise the attention layer
  end type multihead_attention_layer_type

  interface multihead_attention_layer_type
     !! Interface for setting up the multi-head attention layer
     module function layer_setup( &
          num_outputs, num_heads, num_inputs, &
          causal, use_bias, activation, &
          kernel_initialiser, bias_initialiser, verbose &
     ) result(layer)
       !! Setup a multi-head self-attention layer
       integer, intent(in) :: num_outputs
       !! Number of output features
       integer, optional, intent(in) :: num_heads
       !! Number of attention heads
       integer, optional, intent(in) :: num_inputs
       !! Number of input features
       logical, optional, intent(in) :: causal
       !! Whether to apply a causal mask
       logical, optional, intent(in) :: use_bias
       !! Whether to use bias terms
       class(*), optional, intent(in) :: activation
       !! Activation function
       class(*), optional, intent(in) :: kernel_initialiser, bias_initialiser
       !! Kernel and bias initialisers
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(multihead_attention_layer_type) :: layer
       !! Instance of the attention layer
     end function layer_setup
  end interface multihead_attention_layer_type


contains

!###############################################################################
  subroutine finalise_attention(this)
    !! Finalise the attention layer
    implicit none

    ! Arguments
    type(multihead_attention_layer_type), intent(inout) :: this
    !! Instance of the attention layer

    if(allocated(this%input_shape)) deallocate(this%input_shape)
    if(allocated(this%output)) deallocate(this%output)

  end subroutine finalise_attention
!###############################################################################


!###############################################################################
  pure function get_num_params_attention(this) result(num_params)
    !! Get the number of parameters for the attention layer
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(in) :: this
    !! Instance of the attention layer
    integer :: num_params
    !! Number of parameters

    num_params = 3 * this%num_outputs * this%num_inputs + &
         this%num_outputs * this%num_outputs
    if(this%use_bias)then
       num_params = num_params + 3 * this%num_outputs + this%num_outputs
    end if

  end function get_num_params_attention
!###############################################################################


!###############################################################################
  module function layer_setup( &
       num_outputs, num_heads, num_inputs, &
       causal, use_bias, activation, &
       kernel_initialiser, bias_initialiser, verbose &
  ) result(layer)
    !! Setup a multi-head self-attention layer
    use athena__activation, only: activation_setup
    use athena__initialiser, only: initialiser_setup
    implicit none

    ! Arguments
    integer, intent(in) :: num_outputs
    !! Number of output features
    integer, optional, intent(in) :: num_heads
    !! Number of attention heads
    integer, optional, intent(in) :: num_inputs
    !! Number of input features
    logical, optional, intent(in) :: causal
    !! Whether to apply a causal mask
    logical, optional, intent(in) :: use_bias
    !! Whether to use bias terms
    class(*), optional, intent(in) :: activation
    !! Activation function
    class(*), optional, intent(in) :: kernel_initialiser, bias_initialiser
    !! Kernel and bias initialisers
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    type(multihead_attention_layer_type) :: layer
    !! Instance of the attention layer

    ! Local variables
    integer :: num_heads_ = 1
    !! Number of attention heads
    integer :: verbose_ = 0
    !! Verbosity level
    logical :: causal_ = .false.
    !! Causal mask flag
    logical :: use_bias_ = .true.
    !! Whether to use bias terms
    class(base_actv_type), allocatable :: activation_
    !! Activation function
    class(base_init_type), allocatable :: kernel_initialiser_, bias_initialiser_
    !! Kernel and bias initialisers

    num_heads_ = 1
    verbose_ = 0
    causal_ = .false.
    use_bias_ = .true.

    if(present(num_heads)) num_heads_ = num_heads
    if(present(causal)) causal_ = causal
    if(present(use_bias)) use_bias_ = use_bias
    if(present(verbose)) verbose_ = verbose

    if(present(activation))then
       activation_ = activation_setup(activation)
    else
       activation_ = activation_setup("none")
    end if
    if(present(kernel_initialiser))then
       kernel_initialiser_ = initialiser_setup(kernel_initialiser)
    end if
    if(present(bias_initialiser))then
       bias_initialiser_ = initialiser_setup(bias_initialiser)
    end if

    call layer%set_hyperparams( &
         num_outputs = num_outputs, &
         num_heads = num_heads_, &
         causal = causal_, &
         use_bias = use_bias_, &
         activation = activation_, &
         kernel_initialiser = kernel_initialiser_, &
         bias_initialiser = bias_initialiser_, &
         verbose = verbose_ &
    )

    ! A rank-2 input shape also needs the sequence length, which is not part of
    ! the constructor API. The network or a direct caller initialises the layer
    ! with the full [num_inputs, seq_len] shape. Keep the requested feature
    ! count here so a later init sees a consistent value.
    if(present(num_inputs)) layer%num_inputs = num_inputs

  end function layer_setup
!###############################################################################


!###############################################################################
  subroutine set_hyperparams_attention( &
       this, num_outputs, num_heads, &
       causal, use_bias, activation, &
       kernel_initialiser, bias_initialiser, &
       verbose &
  )
    !! Set the hyperparameters for the attention layer
    use athena__activation, only: activation_setup
    use athena__initialiser, only: get_default_initialiser, initialiser_setup
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(inout) :: this
    !! Instance of the attention layer
    integer, intent(in) :: num_outputs
    !! Number of output features
    integer, intent(in) :: num_heads
    !! Number of attention heads
    logical, intent(in) :: causal
    !! Whether to apply a causal mask
    logical, intent(in) :: use_bias
    !! Whether to use bias terms
    class(base_actv_type), allocatable, intent(in) :: activation
    !! Activation function
    class(base_init_type), allocatable, intent(in) :: &
         kernel_initialiser, bias_initialiser
    !! Kernel and bias initialisers
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    character(len=256) :: buffer
    !! Buffer for default initialiser lookup

    if(num_outputs .lt. 1)then
       call stop_program("attention: num_outputs must be positive")
       return
    end if
    if(num_heads .lt. 1)then
       call stop_program("attention: num_heads must be positive")
       return
    end if
    if(mod(num_outputs, num_heads) .ne. 0)then
       call stop_program( &
            "attention: num_outputs must be divisible by num_heads" &
       )
       return
    end if

    this%name = "attention"
    this%type = "attn"
    this%onnx_exportable = .true.
    this%input_rank = 2
    this%output_rank = 2
    this%num_outputs = num_outputs
    this%num_heads = num_heads
    this%head_dim = num_outputs / num_heads
    this%causal = causal
    this%use_bias = use_bias

    if(allocated(this%activation)) deallocate(this%activation)
    if(.not.allocated(activation))then
       this%activation = activation_setup("none")
    else
       allocate(this%activation, source=activation)
    end if

    if(allocated(this%kernel_init)) deallocate(this%kernel_init)
    if(.not.allocated(kernel_initialiser))then
       buffer = get_default_initialiser(this%activation%name)
       this%kernel_init = initialiser_setup(buffer)
    else
       select type(kernel_init_in => kernel_initialiser)
       class is(data_init_type)
          allocate(data_init_type :: this%kernel_init)
          select type(kernel_init_out => this%kernel_init)
          type is(data_init_type)
             kernel_init_out%name = kernel_init_in%name
             allocate(kernel_init_out%data(size(kernel_init_in%data)))
             kernel_init_out%data = kernel_init_in%data
          end select
       class default
          allocate(this%kernel_init, source=kernel_initialiser)
       end select
    end if

    if(allocated(this%bias_init)) deallocate(this%bias_init)
    if(.not.allocated(bias_initialiser))then
       buffer = get_default_initialiser( &
            this%activation%name, is_bias=.true. &
       )
       this%bias_init = initialiser_setup(buffer)
    else
       select type(bias_init_in => bias_initialiser)
       class is(data_init_type)
          allocate(data_init_type :: this%bias_init)
          select type(bias_init_out => this%bias_init)
          type is(data_init_type)
             bias_init_out%name = bias_init_in%name
             allocate(bias_init_out%data(size(bias_init_in%data)))
             bias_init_out%data = bias_init_in%data
          end select
       class default
          allocate(this%bias_init, source=bias_initialiser)
       end select
    end if

    if(present(verbose))then
       if(abs(verbose).gt.0)then
          write(*,'("ATTENTION output features: ",I0)') this%num_outputs
          write(*,'("ATTENTION heads: ",I0)') this%num_heads
          write(*,'("ATTENTION head dimension: ",I0)') this%head_dim
          write(*,'("ATTENTION causal: ",L1)') this%causal
          write(*,'("ATTENTION activation function: ",A)') &
               trim(this%activation%name)
       end if
    end if

  end subroutine set_hyperparams_attention
!###############################################################################


!###############################################################################
  subroutine init_attention(this, input_shape, verbose)
    !! Initialise the attention layer
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(inout) :: this
    !! Instance of the attention layer
    integer, dimension(:), intent(in) :: input_shape
    !! Input shape, [num_inputs, seq_len]
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: p_qkv, p_bqkv, p_wo, p_bo
    !! Parameter indices

    if(size(input_shape) .ne. 2)then
       call stop_program("attention: input_shape must have rank 2")
       return
    end if
    if(input_shape(1) .lt. 1 .or. input_shape(2) .lt. 1)then
       call stop_program("attention: input dimensions must be positive")
       return
    end if
    if(this%num_outputs .lt. 1 .or. this%num_heads .lt. 1)then
       call stop_program("attention: invalid output or head count")
       return
    end if
    if(mod(this%num_outputs, this%num_heads) .ne. 0)then
       call stop_program( &
            "attention: num_outputs must be divisible by num_heads" &
       )
       return
    end if

    this%input_rank = 2
    if(allocated(this%input_shape))then
       if(size(this%input_shape) .ne. 2)then
          deallocate(this%input_shape)
       else if(any(this%input_shape .ne. input_shape))then
          deallocate(this%input_shape)
       end if
    end if
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%num_inputs = input_shape(1)
    this%head_dim = this%num_outputs / this%num_heads
    this%output_shape = [this%num_outputs, input_shape(2)]
    this%output_rank = 2
    this%num_params = this%get_num_params()

    if(allocated(this%weight_shape)) deallocate(this%weight_shape)
    allocate(this%weight_shape(2,2))
    this%weight_shape(:,1) = [ 3*this%num_outputs, this%num_inputs ]
    this%weight_shape(:,2) = [ this%num_outputs, this%num_outputs ]
    this%bias_shape = [ 3*this%num_outputs ]

    if(allocated(this%params)) deallocate(this%params)
    if(this%use_bias)then
       allocate(this%params(4))
       p_qkv = 1
       p_bqkv = 2
       p_wo = 3
       p_bo = 4
    else
       allocate(this%params(2))
       p_qkv = 1
       p_bqkv = 0
       p_wo = 2
       p_bo = 0
    end if

    call this%params(p_qkv)%allocate([this%weight_shape(:,1), 1])
    call this%params(p_qkv)%set_requires_grad(.true.)
    this%params(p_qkv)%is_sample_dependent = .false.
    this%params(p_qkv)%is_temporary = .false.

    if(this%use_bias)then
       call this%params(p_bqkv)%allocate([this%bias_shape, 1])
       call this%params(p_bqkv)%set_requires_grad(.true.)
       this%params(p_bqkv)%is_sample_dependent = .false.
       this%params(p_bqkv)%is_temporary = .false.
    end if

    call this%params(p_wo)%allocate([this%weight_shape(:,2), 1])
    call this%params(p_wo)%set_requires_grad(.true.)
    this%params(p_wo)%is_sample_dependent = .false.
    this%params(p_wo)%is_temporary = .false.

    if(this%use_bias)then
       call this%params(p_bo)%allocate([this%num_outputs, 1])
       call this%params(p_bo)%set_requires_grad(.true.)
       this%params(p_bo)%is_sample_dependent = .false.
       this%params(p_bo)%is_temporary = .false.
    end if

    call this%kernel_init%initialise( &
         this%params(p_qkv)%val(:,1), &
         fan_in = this%num_inputs, fan_out = 3*this%num_outputs, &
         spacing = [ 3*this%num_outputs ] &
    )
    if(this%use_bias)then
       call this%bias_init%initialise( &
            this%params(p_bqkv)%val(:,1), &
            fan_in = this%num_inputs, fan_out = 3*this%num_outputs &
       )
    end if
    call this%kernel_init%initialise( &
         this%params(p_wo)%val(:,1), &
         fan_in = this%num_outputs, fan_out = this%num_outputs, &
         spacing = [ this%num_outputs ] &
    )
    if(this%use_bias)then
       call this%bias_init%initialise( &
            this%params(p_bo)%val(:,1), &
            fan_in = this%num_outputs, fan_out = this%num_outputs &
       )
    end if

    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_attention
!###############################################################################


!###############################################################################
  subroutine print_to_unit_attention(this, unit)
    !! Print the attention layer to a unit
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(in) :: this
    !! Instance of the attention layer
    integer, intent(in) :: unit
    !! File unit

    ! Local variables
    character(100) :: fmt
    !! Format string

    write(unit,'(3X,"NUM_INPUTS = ",I0)') this%num_inputs
    write(unit,'(3X,"NUM_OUTPUTS = ",I0)') this%num_outputs
    write(unit,'(3X,"NUM_HEADS = ",I0)') this%num_heads
    write(unit,'(3X,"CAUSAL = ",L1)') this%causal
    write(unit,'(3X,"USE_BIAS = ",L1)') this%use_bias
    write(fmt,'("(3X,""INPUT_SHAPE ="",",I0,"(1X,I0))")') &
         size(this%input_shape)
    write(unit,fmt) this%input_shape
    if(.not. this%activation%is_none)then
       call this%activation%print_to_unit(unit)
    end if
    write(unit,'(3X,"KERNEL_INITIALISER = ",A)') &
         trim(this%kernel_init%name)
    write(unit,'(3X,"BIAS_INITIALISER = ",A)') &
         trim(this%bias_init%name)

    write(unit,'("WEIGHTS")')
    write(unit,'(5(E16.8E2))') this%params(1)%val(:,1)
    if(this%use_bias)then
       write(unit,'(5(E16.8E2))') this%params(2)%val(:,1)
    end if
    write(unit,'(5(E16.8E2))') &
         this%params(merge(3,2,this%use_bias))%val(:,1)
    if(this%use_bias)then
       write(unit,'(5(E16.8E2))') this%params(4)%val(:,1)
    end if
    write(unit,'("END WEIGHTS")')

  end subroutine print_to_unit_attention
!###############################################################################


!###############################################################################
  subroutine read_attention(this, unit, verbose)
    !! Read the attention layer from a file
    use athena__tools_infile, only: assign_val, assign_vec, get_val, move
    use coreutils, only: to_lower, to_upper, icount
    use athena__activation, only: read_activation
    use athena__initialiser, only: initialiser_setup
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(inout) :: this
    !! Instance of the attention layer
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: stat
    !! Status of the read
    integer :: verbose_ = 0
    !! Verbosity level
    integer :: itmp1, iline
    !! Loop variables
    integer :: num_inputs = 0, num_outputs = 0, num_heads = 1
    !! Layer dimensions
    logical :: causal = .false.
    !! Causal mask flag
    logical :: use_bias = .true.
    !! Whether to use bias terms
    character(14) :: kernel_initialiser_name='', bias_initialiser_name=''
    !! Initialiser names
    class(base_actv_type), allocatable :: activation
    !! Activation function
    class(base_init_type), allocatable :: kernel_initialiser, bias_initialiser
    !! Initialisers
    character(256) :: buffer, tag, err_msg
    !! Buffer, tag, and error message
    integer, dimension(:), allocatable :: input_shape
    !! Input shape
    integer :: param_line, final_line
    !! Parameter line and final line numbers
    integer :: p_qkv, p_bqkv, p_wo, p_bo
    !! Parameter indices

    verbose_ = 0
    num_inputs = 0
    num_outputs = 0
    num_heads = 1
    causal = .false.
    use_bias = .true.
    kernel_initialiser_name = ''
    bias_initialiser_name = ''
    itmp1 = 0

    if(present(verbose)) verbose_ = verbose

    iline = 0
    param_line = 0
    final_line = 0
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
          final_line = iline
          backspace(unit)
          exit tag_loop
       end if
       iline = iline + 1

       tag = trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag = trim(tag(:scan(tag,"=")-1))

       select case(trim(tag))
       case("NUM_INPUTS")
          call assign_val(buffer, num_inputs, itmp1)
       case("NUM_OUTPUTS")
          call assign_val(buffer, num_outputs, itmp1)
       case("NUM_HEADS")
          call assign_val(buffer, num_heads, itmp1)
       case("CAUSAL")
          call assign_val(buffer, causal, itmp1)
       case("USE_BIAS")
          call assign_val(buffer, use_bias, itmp1)
       case("INPUT_SHAPE")
          itmp1 = icount(get_val(buffer))
          allocate(input_shape(itmp1), source=0)
          call assign_vec(buffer, input_shape, itmp1)
       case("ACTIVATION")
          iline = iline - 1
          backspace(unit)
          activation = read_activation(unit, iline)
       case("KERNEL_INITIALISER", "KERNEL_INIT", "KERNEL_INITIALIZER")
          call assign_val(buffer, kernel_initialiser_name, itmp1)
       case("BIAS_INITIALISER", "BIAS_INIT", "BIAS_INITIALIZER")
          call assign_val(buffer, bias_initialiser_name, itmp1)
       case("WEIGHTS")
          if(len_trim(kernel_initialiser_name).eq.0)then
             kernel_initialiser_name = 'zeros'
          end if
          if(len_trim(bias_initialiser_name).eq.0)then
             bias_initialiser_name = 'zeros'
          end if
          param_line = iline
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

    if(.not.allocated(input_shape))then
       if(num_inputs .lt. 1)then
          call stop_program("attention: INPUT_SHAPE or NUM_INPUTS required")
          return
       end if
       allocate(input_shape(2))
       input_shape = [num_inputs, 1]
    end if
    if(num_inputs .lt. 1) num_inputs = input_shape(1)
    if(input_shape(1) .ne. num_inputs)then
       call stop_program("attention: INPUT_SHAPE does not match NUM_INPUTS")
       return
    end if

    kernel_initialiser = initialiser_setup(kernel_initialiser_name)
    bias_initialiser = initialiser_setup(bias_initialiser_name)

    call this%set_hyperparams( &
         num_outputs = num_outputs, &
         num_heads = num_heads, &
         causal = causal, &
         use_bias = use_bias, &
         activation = activation, &
         kernel_initialiser = kernel_initialiser, &
         bias_initialiser = bias_initialiser, &
         verbose = verbose_ &
    )
    call this%init(input_shape=input_shape)

    if(this%use_bias)then
       p_qkv = 1
       p_bqkv = 2
       p_wo = 3
       p_bo = 4
    else
       p_qkv = 1
       p_bqkv = 0
       p_wo = 2
       p_bo = 0
    end if

    if(param_line.eq.0)then
       write(0,*) "WARNING: WEIGHTS card in "//to_upper(trim(this%name))// &
            " not found"
    else
       call move(unit, param_line - iline, iostat=stat)

       call read_param_block(this%params(p_qkv)%val(:,1), &
            size(this%params(p_qkv)%val(:,1)), unit, stat)
       if(use_bias)then
          call read_param_block(this%params(p_bqkv)%val(:,1), &
               size(this%params(p_bqkv)%val(:,1)), unit, stat)
       end if
       call read_param_block(this%params(p_wo)%val(:,1), &
            size(this%params(p_wo)%val(:,1)), unit, stat)
       if(use_bias)then
          call read_param_block(this%params(p_bo)%val(:,1), &
               size(this%params(p_bo)%val(:,1)), unit, stat)
       end if

       read(unit,'(A)') buffer
       if(trim(adjustl(buffer)).ne."END WEIGHTS")then
          write(0,*) trim(adjustl(buffer))
          call stop_program("END WEIGHTS not where expected")
          return
       end if
    end if

    call move(unit, final_line - iline, iostat=stat)
    read(unit,'(A)') buffer
    if(trim(adjustl(buffer)).ne."END "//to_upper(trim(this%name)))then
       write(0,*) trim(adjustl(buffer))
       write(err_msg,'("END ",A," not where expected")') to_upper(this%name)
       call stop_program(err_msg)
       return
    end if

  end subroutine read_attention
!###############################################################################
  subroutine read_param_block(data, num_values, unit, stat)
    !! Read a flattened parameter block from the current position
    use coreutils, only: icount
    implicit none

    ! Arguments
    real(real32), dimension(:), intent(out) :: data
    !! Parameter values
    integer, intent(in) :: num_values
    !! Number of values expected
    integer, intent(in) :: unit
    !! Input unit
    integer, intent(inout) :: stat
    !! I/O status

    ! Local variables
    character(256) :: buffer
    !! Input line buffer
    integer :: c, k, j
    !! Loop indices

    c = 1
    k = 1
    do while(c .le. num_values)
       read(unit,'(A)',iostat=stat) buffer
       if(stat.ne.0) exit
       k = icount(buffer)
       read(buffer,*,iostat=stat) (data(j),j=c,c+k-1)
       c = c + k
    end do

  end subroutine read_param_block
!###############################################################################


!###############################################################################
  function read_multihead_attention_layer(unit, verbose) result(layer)
    !! Read an attention layer from a file and return it
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    class(base_layer_type), allocatable :: layer
    !! Instance of the attention layer

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    allocate(layer, source=multihead_attention_layer_type(num_outputs=1))
    call layer%read(unit, verbose=verbose_)

  end function read_multihead_attention_layer
!###############################################################################


!###############################################################################
  subroutine forward_attention(this, input)
    !! Forward propagation through the multi-head attention layer
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(inout), target :: this
    !! Instance of the attention layer
    class(array_type), dimension(:,:), intent(in) :: input
    !! Input values, one [num_inputs, seq_len] sequence per grid column

    ! Local variables
    integer :: s
    !! Sequence/batch index
    integer :: p_qkv, p_bqkv, p_wo, p_bo
    !! Parameter indices
    type(array_type), pointer :: ptr
    !! Current value in the forward expression

    if(this%num_inputs .lt. 1 .or. .not.allocated(this%input_shape))then
       call stop_program("attention: layer has not been initialised")
       return
    end if

    if(this%use_bias)then
       p_qkv = 1
       p_bqkv = 2
       p_wo = 3
       p_bo = 4
    else
       p_qkv = 1
       p_bqkv = 0
       p_wo = 2
       p_bo = 0
    end if

    if(allocated(this%output))then
       if(any(shape(this%output) .ne. shape(input)))then
          deallocate(this%output)
          allocate(this%output(size(input,1), size(input,2)))
       end if
    else
       allocate(this%output(size(input,1), size(input,2)))
    end if

    do s = 1, size(input, 2)
       if(.not.input(1,s)%allocated)then
          call stop_program("attention: input is not allocated")
          return
       end if
       if(size(input(1,s)%val,1) .ne. this%num_inputs)then
          call stop_program( &
               "attention: input feature dimension does not match num_inputs" &
          )
          return
       end if
       if(size(input(1,s)%val,2) .ne. this%input_shape(2))then
          call stop_program( &
               "attention: input sequence length does not match input_shape" &
          )
          return
       end if

       ! Fused QKV projection
       ptr => matmul(this%params(p_qkv), input(1,s))
       if(this%use_bias) ptr => ptr + this%params(p_bqkv)

       ! Scaled dot-product attention over the token columns
       ptr => multihead_attention( &
            ptr, this%num_heads, this%head_dim, this%causal &
       )

       ! Output projection
       ptr => matmul(this%params(p_wo), ptr)
       if(this%use_bias) ptr => ptr + this%params(p_bo)

       if(.not.this%activation%is_none)then
          ptr => this%activation%apply(ptr)
       end if

       call this%output(1,s)%assign_replacing_history(ptr)
       this%output(1,s)%is_temporary = .false.
    end do

  end subroutine forward_attention
!###############################################################################


!###############################################################################
  subroutine export_onnx_attention( &
       this, prefix, input_names, &
       nodes, num_nodes, max_nodes, &
       inits, num_inits, max_inits, &
       status, errmsg, format, is_last_layer &
  )
    !! Export the attention layer using the ONNX Attention operator
    implicit none

    ! Arguments
    class(multihead_attention_layer_type), intent(in) :: this
    !! Instance of the attention layer
    character(*), intent(in) :: prefix
    !! Node name prefix (e.g. "node_2")
    character(*), dimension(:), intent(in) :: input_names
    !! Fully-qualified upstream tensor names
    type(onnx_node_type), intent(inout), dimension(:) :: nodes
    !! Node accumulator array
    integer, intent(inout) :: num_nodes
    !! Current number of nodes
    integer, intent(in) :: max_nodes
    !! Maximum node capacity
    type(onnx_initialiser_type), intent(inout), dimension(:) :: inits
    !! Initialiser accumulator array
    integer, intent(inout) :: num_inits
    !! Current number of initialisers
    integer, intent(in) :: max_inits
    !! Maximum initialiser capacity
    integer, optional, intent(out) :: status
    !! Export status
    character(*), optional, intent(out) :: errmsg
    !! Export error message
    integer, optional, intent(in) :: format
    !! Export format selector
    logical, optional, intent(in) :: is_last_layer
    !! Whether this is the last non-input layer

    ! Local variables
    integer :: p_qkv, p_bqkv, p_wo, p_bo
    !! Parameter indices
    integer :: f_proj
    !! Fused QKV feature count
    real(real32) :: scale
    !! Attention scale
    character(128) :: input_t, qkv_mm, qkv_b, qkv_used
    !! Main graph tensor names
    character(128) :: q_name, k_name, v_name, attn_out
    !! Attention tensor names
    character(128) :: out_mm, out_b, act_out, final_out
    !! Output projection tensor names
    character(128) :: split_outputs(3)
    !! Split output tensor names
    character(128) :: activation_name
    !! Activation name used in the output suffix
    character(256) :: buffer
    !! Numeric formatting buffer
    character(2048) :: attn_attr
    !! Attention attributes JSON
    character(2048) :: transpose_attr
    !! Transpose attributes JSON
    character(1) :: causal_value
    !! Causal attribute digit

    if(present(status)) status = ATHENA_ONNX_OK
    if(present(errmsg)) errmsg = ''

    if(this%num_inputs .lt. 1 .or. this%num_outputs .lt. 1 .or. &
         this%num_heads .lt. 1 .or. this%head_dim .lt. 1)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = 'attention export: invalid dimensions'
       return
    end if
    if(mod(this%num_outputs, this%num_heads) .ne. 0)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = &
            'attention export: num_outputs must be divisible by num_heads'
       return
    end if
    if(size(input_names) .lt. 1 .or. len_trim(input_names(1)) .eq. 0)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = 'attention export: missing input tensor'
       return
    end if
    if(num_nodes + 12 .gt. max_nodes)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = 'attention export: node capacity exceeded'
       return
    end if
    if(num_inits + 4 .gt. max_inits)then
       if(present(status)) status = ATHENA_ONNX_INVALID
       if(present(errmsg)) errmsg = &
            'attention export: initialiser capacity exceeded'
       return
    end if

    if(this%use_bias)then
       p_qkv = 1
       p_bqkv = 2
       p_wo = 3
       p_bo = 4
    else
       p_qkv = 1
       p_bqkv = 0
       p_wo = 2
       p_bo = 0
    end if
    f_proj = 3*this%num_outputs
    scale = 1.0_real32 / sqrt(real(this%head_dim, real32))

    write(input_t,'(A,"_attn_input_t")') trim(prefix)
    write(qkv_mm,'(A,"_attn_qkv_mm")') trim(prefix)
    write(qkv_b,'(A,"_attn_qkv_b")') trim(prefix)
    write(q_name,'(A,"_attn_q")') trim(prefix)
    write(k_name,'(A,"_attn_k")') trim(prefix)
    write(v_name,'(A,"_attn_v")') trim(prefix)
    write(attn_out,'(A,"_attn_context")') trim(prefix)
    write(out_mm,'(A,"_attn_out_mm")') trim(prefix)
    write(out_b,'(A,"_attn_out_b")') trim(prefix)
    write(act_out,'(A,"_attn_act")') trim(prefix)

    transpose_attr = '        "attribute": [{"name": "perm", '// &
         '"ints": ["0", "2", "1"], "type": "INTS"}]'

    ! Input [batch, features, sequence] -> [batch, sequence, features]
    call emit_node('Transpose', trim(prefix)//'_attn_input_transpose', &
         trim(input_t), trim(transpose_attr), nodes, num_nodes, &
         in1=trim(input_names(1)))

    ! Fused QKV projection. Column-major W[out,in] with dims [in,out] gives
    ! the row-major transposed matrix required by MatMul.
    call emit_float_initialiser( &
         trim(prefix)//'_attn_Wqkv', this%params(p_qkv)%val(:,1), &
         [this%num_inputs, f_proj], inits, num_inits &
    )
    call emit_node('MatMul', trim(prefix)//'_attn_qkv_matmul', &
         trim(qkv_mm), '', nodes, num_nodes, &
         in1=trim(input_t), in2=trim(prefix)//'_attn_Wqkv')
    qkv_used = qkv_mm

    if(this%use_bias)then
       call emit_float_initialiser( &
            trim(prefix)//'_attn_bqkv', this%params(p_bqkv)%val(:,1), &
            [f_proj], inits, num_inits &
       )
       call emit_node('Add', trim(prefix)//'_attn_qkv_add', &
            trim(qkv_b), '', nodes, num_nodes, &
            in1=trim(qkv_mm), in2=trim(prefix)//'_attn_bqkv')
       qkv_used = qkv_b
    end if

    split_outputs(1) = q_name
    split_outputs(2) = k_name
    split_outputs(3) = v_name
    call emit_split_node( &
         trim(prefix)//'_attn_split', trim(qkv_used), split_outputs, &
         -1, 3, nodes, num_nodes &
    )

    causal_value = '0'
    if(this%causal) causal_value = '1'
    write(buffer,'(F0.8)') scale
    attn_attr = '        "attribute": ['// &
         '{"name": "q_num_heads", "i": "'//trim(adjustl(to_int(this%num_heads)))//'", "type": "INT"}, '// &
         '{"name": "kv_num_heads", "i": "'//trim(adjustl(to_int(this%num_heads)))//'", "type": "INT"}, '// &
         '{"name": "is_causal", "i": "'//causal_value//'", "type": "INT"}, '// &
         '{"name": "scale", "f": '//trim(adjustl(buffer))//', "type": "FLOAT"}]'
    call emit_node('Attention', trim(prefix)//'_attn', &
         trim(attn_out), trim(attn_attr), nodes, num_nodes, &
         in1=trim(q_name), in2=trim(k_name), in3=trim(v_name))

    call emit_float_initialiser( &
         trim(prefix)//'_attn_Wo', this%params(p_wo)%val(:,1), &
         [this%num_outputs, this%num_outputs], inits, num_inits &
    )
    call emit_node('MatMul', trim(prefix)//'_attn_out_matmul', &
         trim(out_mm), '', nodes, num_nodes, &
         in1=trim(attn_out), in2=trim(prefix)//'_attn_Wo')
    out_b = out_mm

    if(this%use_bias)then
       call emit_float_initialiser( &
            trim(prefix)//'_attn_bo', this%params(p_bo)%val(:,1), &
            [this%num_outputs], inits, num_inits &
       )
       call emit_node('Add', trim(prefix)//'_attn_out_add', &
            trim(out_b), '', nodes, num_nodes, &
            in1=trim(out_mm), in2=trim(prefix)//'_attn_bo')
    end if

    if(.not.this%activation%is_none)then
       activation_name = trim(adjustl(this%activation%name))
       call emit_activation_node( &
            activation_name, trim(act_out), trim(out_b), &
            nodes, num_nodes, max_nodes, activation=this%activation &
       )
       final_out = trim(prefix)//'_'//trim(activation_name)//'_output'
       call emit_node('Transpose', trim(prefix)//'_attn_output_transpose', &
            trim(final_out), trim(transpose_attr), nodes, num_nodes, &
            in1=trim(act_out)//'_'//trim(activation_name)//'_output')
    else
       final_out = trim(prefix)//'_output'
       call emit_node('Transpose', trim(prefix)//'_attn_output_transpose', &
            trim(final_out), trim(transpose_attr), nodes, num_nodes, &
            in1=trim(out_b))
    end if

    if(present(status)) status = ATHENA_ONNX_OK
    if(present(errmsg)) errmsg = ''

  end subroutine export_onnx_attention
!###############################################################################
  pure function to_int(value) result(text)
    !! Convert an integer to a trimmed string
    implicit none

    integer, intent(in) :: value
    !! Value to convert
    character(32) :: text
    !! Converted text

    write(text,'(I0)') value

  end function to_int
!###############################################################################

end module athena__multihead_attention_layer
