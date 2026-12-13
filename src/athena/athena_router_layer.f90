module athena__router_layer
  !! Module containing the implementation of a mixture-of-experts router layer
  !!
  !! The router produces one gate per expert for every input token:
  !!
  !! \[ \mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \]
  !! \[ \mathbf{g} = \operatorname{softmax}(\mathbf{z} / T) \]
  !!
  !! With `top_k > 0`, only the `top_k` largest gates are kept for each token
  !! and the retained gates are renormalised. The selection is treated as a
  !! straight-through (non-differentiable) mask; gradients flow through the
  !! selected gates to the router weights.
  !!
  !! Optional Gaussian noise is added to the logits during training. Inference
  !! mode (`inference = .true.`) always disables the noise.
  !!
  !! Input rank 1 (`[num_inputs]`) and rank 2 (`[num_inputs, tokens]`) are
  !! supported. The output is `[num_experts]` or `[num_experts, tokens]`
  !! respectively.
  use coreutils, only: real32, stop_program, box_muller
  use athena__base_layer, only: learnable_layer_type, base_layer_type
  use athena__misc_types, only: base_init_type
  use diffstruc, only: array_type, matmul, operator(+), operator(/)
  use athena__diffstruc_extd, only: softmax, topk_renorm
  use athena__initialiser_data, only: data_init_type
  implicit none


  private

  public :: router_layer_type
  public :: read_router_layer


  type, extends(learnable_layer_type) :: router_layer_type
     !! Type for a mixture-of-experts router layer
     integer :: num_experts = 0
     !! Number of experts (gate outputs)
     integer :: num_inputs = 0
     !! Number of input features
     integer :: top_k = 0
     !! Number of experts retained per token (0 = dense softmax)
     real(real32) :: temperature = 1.0_real32
     !! Softmax temperature
     logical :: use_noise = .false.
     !! Whether to add Gaussian noise to the logits during training
     real(real32) :: noise_std = 1.0_real32
     !! Standard deviation of the training-time logit noise
   contains
     procedure, pass(this) :: get_num_params => get_num_params_router
     !! Get the number of parameters for the router layer
     procedure, pass(this) :: set_hyperparams => set_hyperparams_router
     !! Set the hyperparameters for the router layer
     procedure, pass(this) :: init => init_router
     !! Initialise the router layer
     procedure, pass(this) :: print_to_unit => print_to_unit_router
     !! Print the layer to a file
     procedure, pass(this) :: read => read_router
     !! Read the layer from a file

     procedure, pass(this) :: forward => forward_router
     !! Forward propagation

     final :: finalise_router
     !! Finalise the router layer
  end type router_layer_type

  interface router_layer_type
     !! Interface for setting up the router layer
     module function layer_setup( &
          num_experts, num_inputs, &
          top_k, temperature, &
          use_bias, use_noise, noise_std, &
          kernel_initialiser, bias_initialiser, verbose &
     ) result(layer)
       !! Setup a router layer
       integer, intent(in) :: num_experts
       !! Number of experts (gate outputs)
       integer, optional, intent(in) :: num_inputs
       !! Number of inputs
       integer, optional, intent(in) :: top_k
       !! Number of experts to keep per token (0 = dense softmax)
       real(real32), optional, intent(in) :: temperature
       !! Softmax temperature
       logical, optional, intent(in) :: use_bias
       !! Whether to use a bias term
       logical, optional, intent(in) :: use_noise
       !! Whether to add training-time Gaussian noise
       real(real32), optional, intent(in) :: noise_std
       !! Standard deviation of the training-time noise
       class(*), optional, intent(in) :: kernel_initialiser, bias_initialiser
       !! Kernel and bias initialisers
       integer, optional, intent(in) :: verbose
       !! Verbosity level
       type(router_layer_type) :: layer
       !! Instance of the router layer
     end function layer_setup
  end interface router_layer_type


contains

!###############################################################################
  subroutine finalise_router(this)
    !! Finalise the router layer
    implicit none

    ! Arguments
    type(router_layer_type), intent(inout) :: this
    !! Instance of the router layer

    if(allocated(this%input_shape)) deallocate(this%input_shape)
    if(allocated(this%output)) deallocate(this%output)

  end subroutine finalise_router
!###############################################################################


!###############################################################################
  pure function get_num_params_router(this) result(num_params)
    !! Get the number of parameters for the router layer
    implicit none

    ! Arguments
    class(router_layer_type), intent(in) :: this
    !! Instance of the router layer
    integer :: num_params
    !! Number of parameters

    num_params = this%num_experts * this%num_inputs
    if(this%use_bias) num_params = num_params + this%num_experts

  end function get_num_params_router
!###############################################################################


!###############################################################################
  module function layer_setup( &
       num_experts, num_inputs, &
       top_k, temperature, &
       use_bias, use_noise, noise_std, &
       kernel_initialiser, bias_initialiser, verbose &
  ) result(layer)
    !! Setup a router layer
    use athena__initialiser, only: initialiser_setup
    implicit none

    ! Arguments
    integer, intent(in) :: num_experts
    !! Number of experts (gate outputs)
    integer, optional, intent(in) :: num_inputs
    !! Number of inputs
    integer, optional, intent(in) :: top_k
    !! Number of experts to keep per token
    real(real32), optional, intent(in) :: temperature
    !! Softmax temperature
    logical, optional, intent(in) :: use_bias
    !! Whether to use a bias term
    logical, optional, intent(in) :: use_noise
    !! Whether to add training-time Gaussian noise
    real(real32), optional, intent(in) :: noise_std
    !! Standard deviation of the training-time noise
    class(*), optional, intent(in) :: kernel_initialiser, bias_initialiser
    !! Kernel and bias initialisers
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    type(router_layer_type) :: layer
    !! Instance of the router layer

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level
    integer :: top_k_ = 0
    !! Top-k value
    real(real32) :: temperature_ = 1.0_real32
    !! Temperature value
    logical :: use_bias_ = .true.
    !! Whether to use bias
    logical :: use_noise_ = .false.
    !! Whether to add noise
    real(real32) :: noise_std_ = 1.0_real32
    !! Noise standard deviation
    class(base_init_type), allocatable :: kernel_initialiser_, bias_initialiser_
    !! Kernel and bias initialisers

    verbose_ = 0
    top_k_ = 0
    temperature_ = 1.0_real32
    use_bias_ = .true.
    use_noise_ = .false.
    noise_std_ = 1.0_real32

    if(present(verbose)) verbose_ = verbose
    if(present(top_k)) top_k_ = top_k
    if(present(temperature)) temperature_ = temperature
    if(present(use_bias)) use_bias_ = use_bias
    if(present(use_noise)) use_noise_ = use_noise
    if(present(noise_std)) noise_std_ = noise_std

    if(present(kernel_initialiser))then
       kernel_initialiser_ = initialiser_setup(kernel_initialiser)
    end if
    if(present(bias_initialiser))then
       bias_initialiser_ = initialiser_setup(bias_initialiser)
    end if

    call layer%set_hyperparams( &
         num_experts = num_experts, &
         top_k = top_k_, &
         temperature = temperature_, &
         use_bias = use_bias_, &
         use_noise = use_noise_, &
         noise_std = noise_std_, &
         kernel_initialiser = kernel_initialiser_, &
         bias_initialiser = bias_initialiser_, &
         verbose = verbose_ &
    )

    if(present(num_inputs)) call layer%init(input_shape=[num_inputs])

  end function layer_setup
!###############################################################################


!###############################################################################
  subroutine set_hyperparams_router( &
       this, num_experts, &
       top_k, temperature, &
       use_bias, use_noise, noise_std, &
       kernel_initialiser, bias_initialiser, &
       verbose &
  )
    !! Set the hyperparameters for the router layer
    use athena__initialiser, only: get_default_initialiser, initialiser_setup
    implicit none

    ! Arguments
    class(router_layer_type), intent(inout) :: this
    !! Instance of the router layer
    integer, intent(in) :: num_experts
    !! Number of experts (gate outputs)
    integer, optional, intent(in) :: top_k
    !! Number of experts kept per token
    real(real32), optional, intent(in) :: temperature
    !! Softmax temperature
    logical, optional, intent(in) :: use_bias
    !! Whether to use a bias term
    logical, optional, intent(in) :: use_noise
    !! Whether to add training-time Gaussian noise
    real(real32), optional, intent(in) :: noise_std
    !! Standard deviation of the training-time noise
    class(base_init_type), allocatable, optional, intent(in) :: &
         kernel_initialiser, bias_initialiser
    !! Kernel and bias initialisers
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    character(len=256) :: buffer
    !! Buffer for default initialiser lookup

    if(num_experts .lt. 1)then
       call stop_program("router: num_experts must be positive")
       return
    end if

    this%name = "router"
    this%type = "rout"
    this%input_rank = 1
    this%output_rank = 1
    this%num_experts = num_experts

    this%top_k = 0
    if(present(top_k)) this%top_k = top_k
    this%temperature = 1.0_real32
    if(present(temperature)) this%temperature = temperature
    this%use_bias = .true.
    if(present(use_bias)) this%use_bias = use_bias
    this%use_noise = .false.
    if(present(use_noise)) this%use_noise = use_noise
    this%noise_std = 1.0_real32
    if(present(noise_std)) this%noise_std = noise_std

    if(this%top_k .lt. 0 .or. this%top_k .gt. this%num_experts)then
       call stop_program( &
            "router: top_k must be between 0 and num_experts" &
       )
       return
    end if
    if(this%temperature .le. 0.0_real32)then
       call stop_program("router: temperature must be positive")
       return
    end if
    if(this%noise_std .lt. 0.0_real32)then
       call stop_program("router: noise_std must be non-negative")
       return
    end if

    if(allocated(this%kernel_init)) deallocate(this%kernel_init)
    if(.not.allocated(kernel_initialiser))then
       buffer = get_default_initialiser("none")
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
       buffer = get_default_initialiser("none", is_bias=.true.)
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
          write(*,'("ROUTER number of experts: ",I0)') this%num_experts
          write(*,'("ROUTER top-k: ",I0)') this%top_k
          write(*,'("ROUTER temperature: ",F0.3)') this%temperature
          write(*,'("ROUTER kernel initialiser: ",A)') &
               trim(this%kernel_init%name)
          write(*,'("ROUTER bias initialiser: ",A)') &
               trim(this%bias_init%name)
       end if
    end if

  end subroutine set_hyperparams_router
!###############################################################################


!###############################################################################
  subroutine init_router(this, input_shape, verbose)
    !! Initialise the router layer
    implicit none

    ! Arguments
    class(router_layer_type), intent(inout) :: this
    !! Instance of the router layer
    integer, dimension(:), intent(in) :: input_shape
    !! Input shape
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: fan_in
    !! Fan-in used by the initialisers

    if(size(input_shape) .lt. 1 .or. size(input_shape) .gt. 2)then
       call stop_program( &
            "router: input_shape must have rank 1 or 2" &
       )
       return
    end if
    if(size(input_shape) .eq. 2)then
       if(input_shape(2) .lt. 1)then
          call stop_program("router: token dimension must be positive")
          return
       end if
    end if

    this%input_rank = size(input_shape)
    if(allocated(this%input_shape))then
       if(size(this%input_shape) .ne. size(input_shape))then
          deallocate(this%input_shape)
       else if(any(this%input_shape .ne. input_shape))then
          deallocate(this%input_shape)
       end if
    end if
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%num_inputs = input_shape(1)
    if(this%num_inputs .lt. 1)then
       call stop_program("router: num_inputs must be positive")
       return
    end if
    if(this%num_experts .lt. 1)then
       call stop_program("router: num_experts must be positive")
       return
    end if
    if(this%top_k .lt. 0 .or. this%top_k .gt. this%num_experts)then
       call stop_program( &
            "router: top_k must be between 0 and num_experts" &
       )
       return
    end if

    if(size(input_shape) .eq. 1)then
       this%output_shape = [this%num_experts]
    else
       this%output_shape = [this%num_experts, input_shape(2)]
    end if
    this%output_rank = size(this%output_shape)
    this%num_params = this%get_num_params()

    if(allocated(this%weight_shape)) deallocate(this%weight_shape)
    allocate(this%weight_shape(2,1))
    this%weight_shape(:,1) = [ this%num_experts, this%num_inputs ]
    this%bias_shape = [ this%num_experts ]

    if(allocated(this%params)) deallocate(this%params)
    if(this%use_bias)then
       allocate(this%params(2))
    else
       allocate(this%params(1))
    end if

    call this%params(1)%allocate( &
         [this%weight_shape(:,1), 1] &
    )
    call this%params(1)%set_requires_grad(.true.)
    this%params(1)%is_sample_dependent = .false.
    this%params(1)%is_temporary = .false.

    if(this%use_bias)then
       call this%params(2)%allocate([this%bias_shape, 1])
       call this%params(2)%set_requires_grad(.true.)
       this%params(2)%is_sample_dependent = .false.
       this%params(2)%is_temporary = .false.
    end if

    fan_in = this%num_inputs
    if(this%use_bias) fan_in = fan_in + 1
    call this%kernel_init%initialise( &
         this%params(1)%val(:,1), &
         fan_in = fan_in, fan_out = this%num_experts, &
         spacing = [ this%num_experts ] &
    )
    if(this%use_bias)then
       call this%bias_init%initialise( &
            this%params(2)%val(:,1), &
            fan_in = fan_in, fan_out = this%num_experts &
       )
    end if

    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_router
!###############################################################################


!###############################################################################
  subroutine print_to_unit_router(this, unit)
    !! Print the router layer to a unit
    implicit none

    ! Arguments
    class(router_layer_type), intent(in) :: this
    !! Instance of the router layer
    integer, intent(in) :: unit
    !! File unit

    ! Local variables
    character(100) :: fmt
    !! Format string

    write(unit,'(3X,"NUM_EXPERTS = ",I0)') this%num_experts
    write(unit,'(3X,"NUM_INPUTS = ",I0)') this%num_inputs
    write(unit,'(3X,"INPUT_RANK = ",I0)') this%input_rank
    write(fmt,'("(3X,""INPUT_SHAPE ="",",I0,"(1X,I0))")') &
         size(this%input_shape)
    write(unit,fmt) this%input_shape
    write(unit,'(3X,"TOP_K = ",I0)') this%top_k
    write(unit,'(3X,"TEMPERATURE = ",E16.8E2)') this%temperature
    write(unit,'(3X,"USE_BIAS = ",L1)') this%use_bias
    write(unit,'(3X,"USE_NOISE = ",L1)') this%use_noise
    write(unit,'(3X,"NOISE_STD = ",E16.8E2)') this%noise_std
    write(unit,'(3X,"KERNEL_INITIALISER = ",A)') &
         trim(this%kernel_init%name)
    write(unit,'(3X,"BIAS_INITIALISER = ",A)') &
         trim(this%bias_init%name)

    write(unit,'("WEIGHTS")')
    write(unit,'(5(E16.8E2))') this%params(1)%val(:,1)
    if(this%use_bias)then
       write(unit,'(5(E16.8E2))') this%params(2)%val(:,1)
    end if
    write(unit,'("END WEIGHTS")')

  end subroutine print_to_unit_router
!###############################################################################


!###############################################################################
  subroutine read_router(this, unit, verbose)
    !! Read the router layer from a file
    use athena__tools_infile, only: assign_val, assign_vec, get_val, move
    use coreutils, only: to_lower, to_upper, icount
    use athena__initialiser, only: initialiser_setup
    implicit none

    ! Arguments
    class(router_layer_type), intent(inout) :: this
    !! Instance of the router layer
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: stat
    !! Status of the read
    integer :: verbose_ = 0
    !! Verbosity level
    integer :: i, j, k, c, itmp1, iline
    !! Loop variables and temporary integers
    integer :: num_inputs = 0, num_experts = 0
    !! Number of inputs and experts
    integer :: input_rank = 0
    !! Rank of the stored input shape
    integer, dimension(:), allocatable :: input_shape
    !! Full input shape
    integer :: top_k = 0
    !! Top-k value
    real(real32) :: temperature = 1.0_real32
    !! Temperature
    real(real32) :: noise_std = 1.0_real32
    !! Noise standard deviation
    logical :: use_bias = .true.
    !! Whether to use bias
    logical :: use_noise = .false.
    !! Whether to add noise
    character(14) :: kernel_initialiser_name='', bias_initialiser_name=''
    !! Initialiser names
    class(base_init_type), allocatable :: kernel_initialiser, bias_initialiser
    !! Initialisers
    character(256) :: buffer, tag, err_msg
    !! Buffer, tag, and error message
    real(real32), allocatable, dimension(:) :: data_list
    !! Data list
    integer :: param_line, final_line
    !! Parameter line and final line numbers
    integer :: num_weights
    !! Number of weight values

    verbose_ = 0
    num_inputs = 0
    num_experts = 0
    input_rank = 0
    top_k = 0
    temperature = 1.0_real32
    noise_std = 1.0_real32
    use_bias = .true.
    use_noise = .false.
    itmp1 = 0
    kernel_initialiser_name = ''
    bias_initialiser_name = ''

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
       case("NUM_EXPERTS")
          call assign_val(buffer, num_experts, itmp1)
       case("NUM_INPUTS")
          call assign_val(buffer, num_inputs, itmp1)
       case("INPUT_RANK")
          call assign_val(buffer, input_rank, itmp1)
       case("INPUT_SHAPE")
          itmp1 = icount(get_val(buffer))
          allocate(input_shape(itmp1), source=0)
          call assign_vec(buffer, input_shape, itmp1)
       case("TOP_K")
          call assign_val(buffer, top_k, itmp1)
       case("TEMPERATURE")
          call assign_val(buffer, temperature, itmp1)
       case("USE_BIAS")
          call assign_val(buffer, use_bias, itmp1)
       case("USE_NOISE")
          call assign_val(buffer, use_noise, itmp1)
       case("NOISE_STD")
          call assign_val(buffer, noise_std, itmp1)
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

    if(num_experts .lt. 1)then
       call stop_program("router: NUM_EXPERTS missing or invalid")
       return
    end if
    if(allocated(input_shape))then
       if(num_inputs .lt. 1) num_inputs = input_shape(1)
       if(input_rank .eq. 0) input_rank = size(input_shape)
    else
       if(num_inputs .lt. 1)then
          call stop_program("router: NUM_INPUTS missing or invalid")
          return
       end if
       allocate(input_shape(1))
       input_shape(1) = num_inputs
       input_rank = 1
    end if
    if(input_rank .ne. size(input_shape))then
       call stop_program( &
            "router: INPUT_RANK does not match INPUT_SHAPE" &
       )
       return
    end if
    if(input_shape(1) .ne. num_inputs)then
       call stop_program( &
            "router: INPUT_SHAPE does not match NUM_INPUTS" &
       )
       return
    end if

    kernel_initialiser = initialiser_setup(kernel_initialiser_name)
    bias_initialiser = initialiser_setup(bias_initialiser_name)

    call this%set_hyperparams( &
         num_experts = num_experts, &
         top_k = top_k, &
         temperature = temperature, &
         use_bias = use_bias, &
         use_noise = use_noise, &
         noise_std = noise_std, &
         kernel_initialiser = kernel_initialiser, &
         bias_initialiser = bias_initialiser, &
         verbose = verbose_ &
    )
    call this%init(input_shape=input_shape)

    if(param_line.eq.0)then
       write(0,*) "WARNING: WEIGHTS card in "//to_upper(trim(this%name))// &
            " not found"
    else
       call move(unit, param_line - iline, iostat=stat)

       num_weights = this%num_experts * this%num_inputs
       allocate(data_list(num_weights), source=0._real32)
       c = 1
       k = 1
       data_concat_loop: do while(c.le.num_weights)
          read(unit,'(A)',iostat=stat) buffer
          if(stat.ne.0) exit data_concat_loop
          k = icount(buffer)
          read(buffer,*,iostat=stat) (data_list(j),j=c,c+k-1)
          c = c + k
       end do data_concat_loop
       this%params(1)%val(:,1) = data_list
       deallocate(data_list)

       if(use_bias)then
          allocate(data_list(this%num_experts), source=0._real32)
          c = 1
          k = 1
          data_concat_loop2: do while(c.le.this%num_experts)
             read(unit,'(A)',iostat=stat) buffer
             if(stat.ne.0) exit data_concat_loop2
             k = icount(buffer)
             read(buffer,*,iostat=stat) (data_list(j),j=c,c+k-1)
             c = c + k
          end do data_concat_loop2
          this%params(2)%val(:,1) = data_list(1:this%num_experts)
          deallocate(data_list)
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

  end subroutine read_router
!###############################################################################


!###############################################################################
  function read_router_layer(unit, verbose) result(layer)
    !! Read a router layer from a file and return it
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! Unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    class(base_layer_type), allocatable :: layer
    !! Instance of the router layer

    ! Local variables
    integer :: verbose_ = 0
    !! Verbosity level

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    allocate(layer, source=router_layer_type(num_experts=1))
    call layer%read(unit, verbose=verbose_)

  end function read_router_layer
!###############################################################################


!###############################################################################
  subroutine forward_router(this, input)
    !! Forward propagation through the router
    implicit none

    ! Arguments
    class(router_layer_type), intent(inout), target :: this
    !! Instance of the router layer
    class(array_type), dimension(:,:), intent(in) :: input
    !! Input values, [num_inputs, tokens]

    ! Local variables
    type(array_type), pointer :: ptr
    !! Current value in the forward expression
    real(real32), allocatable, dimension(:,:) :: noise
    !! Training-time Gaussian noise

    ! logits = W x + b
    ptr => matmul(this%params(1), input(1,1))
    if(this%use_bias) ptr => ptr + this%params(2)

    ! Add straight-through Gaussian noise on the logits during training
    if(this%use_noise .and. .not.this%inference)then
       allocate(noise(size(ptr%val,1), size(ptr%val,2)))
       noise = this%noise_std * box_muller(size(ptr%val,1), size(ptr%val,2))
       ptr => ptr + noise
       deallocate(noise)
    end if

    ! Temperature scaling and softmax over the expert dimension
    if(abs(this%temperature - 1.0_real32) .gt. 1.0e-6_real32)then
       ptr => ptr / this%temperature
    end if
    ptr => softmax(ptr, 2)

    ! Keep the largest top_k gates per token and renormalise
    if(this%top_k .gt. 0 .and. this%top_k .lt. this%num_experts)then
       ptr => topk_renorm(ptr, this%top_k)
    end if

    call this%output(1,1)%assign_replacing_history(ptr)
    this%output(1,1)%is_temporary = .false.

  end subroutine forward_router
!###############################################################################

end module athena__router_layer
