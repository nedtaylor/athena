module athena__orthogonal_attention_layer
  !! Module containing implementation of an Orthogonal Attention layer
  !!
  !! This module implements the Orthogonal Attention mechanism from
  !! "Improved Operator Learning by Orthogonal Attention" (Xiao et al., arXiv:2310.12487).
  !!
  !! The paper's per-mode positive gate is used rather than pairwise attention.
  !! Given input \(\mathbf{u} \in \mathbb{R}^{n_{in}}\):
  !!
  !! \[
  !!   \mathbf{c} = \mathbf{\Phi}^T\mathbf{u}, \quad
  !!   \mathbf{g} = \operatorname{softplus}(\mathbf{\mu})
  !! \]
  !!
  !! The orthogonal basis \(\mathbf{\Phi} \in \mathbb{R}^{n_{in} \times k}\)
  !! is obtained by modified Gram-Schmidt orthogonalisation of learnable
  !! weights \(\mathbf{B} \in \mathbb{R}^{n_{in} \times k}\) (a standalone
  !! analogue of the paper's `ort` of NN features).
  !!
  !! The layer output is:
  !! \[
  !!   \mathbf{v} = \sigma\!\bigl(
  !!     \mathbf{W}\,(\mathbf{\Phi}\,\operatorname{diag}(\mathbf{g})\,
  !!     \mathbf{c} + \mathbf{u}) + \mathbf{b}
  !!   \bigr)
  !! \]
  !!
  !! This layer implements the paper's orthogonal-attention update (Eq. 5) for
  !! a single-channel input: `Φ diag(softplus(μ)) Φᵀu + u`, followed by Athena's
  !! affine readout `W` and activation. The paper's pointwise LayerNorm is
  !! degenerate for one channel and is omitted; the paper's FFN is represented
  !! by the readout `W` + activation; `w_V` is a scalar for single-channel input
  !! and is absorbed into `μ`; `Φ` is obtained by Gram-Schmidt of `B` rather than
  !! the paper's EMA-covariance eigenbasis, so mode ordering/truncation can differ.
  !!
  !! Parameters (learnable):
  !!   - \(\mathbf{B}   \in \mathbb{R}^{n_{in} \times k}\)  (basis, orthogonalised)
  !!   - \(\mathbf{\mu} \in \mathbb{R}^{k}\)  (per-mode log-gain, initialised to zero)
  !!   - \(\mathbf{W}   \in \mathbb{R}^{n_{out} \times n_{in}}\)  (output projection)
  !!   - \(\mathbf{b}   \in \mathbb{R}^{n_{out}}\)  (optional bias)
  use coreutils, only: real32, stop_program
  use athena__base_layer, only: learnable_layer_type, base_layer_type
  use athena__misc_types, only: base_actv_type, base_init_type, &
       onnx_attribute_type
  use diffstruc, only: array_type, matmul, operator(+)
  use athena__diffstruc_extd, only: ono_encode, ono_decode, elem_scale, softplus
  implicit none


  private

  public :: orthogonal_attention_layer_type
  public :: read_orthogonal_attention_layer


  type, extends(learnable_layer_type) :: orthogonal_attention_layer_type
     !! Type for an Orthogonal Attention layer
     integer :: num_inputs = 0
     !! Number of input features / discretisation points
     integer :: num_outputs = 0
     !! Number of output features / discretisation points
     integer :: num_basis = 0
     !! Number of orthogonal basis functions (k)
   contains
     procedure, pass(this) :: get_num_params => get_num_params_ono_attn
     procedure, pass(this) :: set_hyperparams => set_hyperparams_ono_attn
     procedure, pass(this) :: init => init_ono_attn
     procedure, pass(this) :: print_to_unit => print_to_unit_ono_attn
     procedure, pass(this) :: read => read_ono_attn

     procedure, pass(this) :: forward => forward_ono_attn
     procedure, pass(this) :: get_bases => get_bases_ono_attn
     procedure, pass(this) :: get_attributes => get_attributes_ono_attn

     final :: finalise_ono_attn
  end type orthogonal_attention_layer_type

  interface orthogonal_attention_layer_type
     module function layer_setup( &
          num_outputs, num_basis, &
          num_inputs, use_bias, &
          activation, &
          kernel_initialiser, bias_initialiser, verbose &
     ) result(layer)
       integer, intent(in) :: num_outputs
       integer, intent(in) :: num_basis
       integer, optional, intent(in) :: num_inputs
       logical, optional, intent(in) :: use_bias
       class(*), optional, intent(in) :: activation
       class(*), optional, intent(in) :: kernel_initialiser, bias_initialiser
       integer, optional, intent(in) :: verbose
       type(orthogonal_attention_layer_type) :: layer
     end function layer_setup
  end interface orthogonal_attention_layer_type



contains

!###############################################################################
  subroutine finalise_ono_attn(this)
    !! Finalise the orthogonal attention layer
    implicit none

    ! Arguments
    type(orthogonal_attention_layer_type), intent(inout) :: this
    !! Layer instance to release

    if(allocated(this%input_shape)) deallocate(this%input_shape)
    if(allocated(this%output)) deallocate(this%output)
    ! array_type components are non-owning handles; do not release them here.

  end subroutine finalise_ono_attn
!###############################################################################


!###############################################################################
  pure function get_num_params_ono_attn(this) result(num_params)
    !! Return the number of learnable parameters for the layer
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(in) :: this
    !! Layer instance
    integer :: num_params
    !! Total number of learnable parameters

    ! B: num_inputs * num_basis  (basis weights to orthogonalise)
    ! mu: num_basis             (per-mode log-gain)
    ! W:  num_outputs * num_inputs (output projection)
    ! b:  num_outputs (optional)
    num_params = this%num_inputs * this%num_basis + &   ! B
         this%num_basis + &                              ! mu
         this%num_outputs * this%num_inputs              ! W
    if(this%use_bias) num_params = num_params + this%num_outputs

  end function get_num_params_ono_attn
!###############################################################################


!###############################################################################
  module function layer_setup( &
       num_outputs, num_basis, &
       num_inputs, use_bias, &
       activation, &
       kernel_initialiser, bias_initialiser, verbose &
  ) result(layer)
    use athena__activation, only: activation_setup
    use athena__initialiser, only: initialiser_setup
    implicit none

    ! Arguments
    integer, intent(in) :: num_outputs
    !! Number of output features
    integer, intent(in) :: num_basis
    !! Number of orthogonal basis vectors
    integer, optional, intent(in) :: num_inputs
    !! Number of input features when known at construction time
    logical, optional, intent(in) :: use_bias
    !! Whether to allocate a bias term
    class(*), optional, intent(in) :: activation
    !! Activation function specification
    class(*), optional, intent(in) :: kernel_initialiser, bias_initialiser
    !! Kernel and bias initialiser specifications
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    type(orthogonal_attention_layer_type) :: layer
    !! Constructed orthogonal attention layer

    ! Local variables
    integer :: verbose_ = 0
    !! Effective verbosity level
    logical :: use_bias_
    !! Effective bias flag
    class(base_actv_type), allocatable :: activation_
    !! Materialised activation object
    class(base_init_type), allocatable :: kernel_initialiser_, bias_initialiser_
    !! Materialised kernel and bias initialisers

    if(present(verbose)) verbose_ = verbose
    use_bias_ = .true.
    if(present(use_bias)) use_bias_ = use_bias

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
         num_basis = num_basis, &
         use_bias = use_bias_, &
         activation = activation_, &
         kernel_initialiser = kernel_initialiser_, &
         bias_initialiser = bias_initialiser_, &
         verbose = verbose_ &
    )

    if(present(num_inputs)) call layer%init(input_shape=[num_inputs])

  end function layer_setup
!###############################################################################


!###############################################################################
  subroutine set_hyperparams_ono_attn( &
       this, num_outputs, num_basis, &
       use_bias, &
       activation, &
       kernel_initialiser, bias_initialiser, &
       verbose &
  )
    use athena__activation, only: activation_setup
    use athena__initialiser, only: get_default_initialiser, initialiser_setup
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(inout) :: this
    !! Layer instance to configure
    integer, intent(in) :: num_outputs
    !! Number of output features
    integer, intent(in) :: num_basis
    !! Number of orthogonal basis vectors
    logical, intent(in) :: use_bias
    !! Whether to use a bias term
    class(base_actv_type), allocatable, intent(in) :: activation
    !! Activation function object
    class(base_init_type), allocatable, intent(in) :: &
         kernel_initialiser, bias_initialiser
    !! Kernel and bias initialiser objects
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    character(len=256) :: buffer
    !! Buffer for default initialiser lookup

    this%name = "orthogonal_attention"
    this%type = "nop"
    this%input_rank = 1
    this%output_rank = 1
    this%use_bias = use_bias
    this%num_outputs = num_outputs
    this%num_basis = num_basis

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
       allocate(this%kernel_init, source=kernel_initialiser)
    end if
    if(allocated(this%bias_init)) deallocate(this%bias_init)
    if(.not.allocated(bias_initialiser))then
       buffer = get_default_initialiser( &
            this%activation%name, &
            is_bias=.true. &
       )
       this%bias_init = initialiser_setup(buffer)
    else
       allocate(this%bias_init, source=bias_initialiser)
    end if

    if(present(verbose))then
       if(abs(verbose).gt.0)then
          write(*,'("ORTHOGONAL_ATTENTION activation: ",A)') &
               trim(this%activation%name)
       end if
    end if

  end subroutine set_hyperparams_ono_attn
!###############################################################################


!###############################################################################
  subroutine init_ono_attn(this, input_shape, verbose)
    !! Initialise parameter storage and output buffers for the layer
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(inout) :: this
    !! Layer instance to initialise
    integer, dimension(:), intent(in) :: input_shape
    !! Input shape used to infer num_inputs
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: verbose_ = 0
    !! Effective verbosity level

    if(present(verbose)) verbose_ = verbose


    !---------------------------------------------------------------------------
    ! Set shapes
    !---------------------------------------------------------------------------
    if(.not.allocated(this%input_shape)) call this%set_shape(input_shape)
    this%num_inputs = this%input_shape(1)

    if(this%num_inputs .le. 0)then
       call stop_program("orthogonal_attention: num_inputs must be positive")
       return
    end if
    if(this%num_outputs .le. 0)then
       call stop_program("orthogonal_attention: num_outputs must be positive")
       return
    end if
    if(this%num_basis .le. 0)then
       call stop_program("orthogonal_attention: num_basis must be positive")
       return
    end if
    if(this%num_basis .gt. this%num_inputs)then
       call stop_program( &
            "orthogonal_attention: num_basis must not exceed num_inputs")
       return
    end if

    this%output_shape = [this%num_outputs]
    this%num_params = this%get_num_params()


    !---------------------------------------------------------------------------
    ! Allocate learnable parameters
    !
    ! params(1): B    basis weights      [num_inputs x num_basis]
    ! params(2): mu   per-mode log-gain  [num_basis]
    ! params(3): W    output projection  [num_outputs x num_inputs]
    ! params(4): b    bias               [num_outputs]  (optional)
    !---------------------------------------------------------------------------
    allocate(this%weight_shape(2,3))
    this%weight_shape(:,1) = [ this%num_inputs, this%num_basis ]
    this%weight_shape(:,2) = [ this%num_basis, 1 ]
    this%weight_shape(:,3) = [ this%num_outputs, this%num_inputs ]

    if(this%use_bias)then
       this%bias_shape = [ this%num_outputs ]
       allocate(this%params(4))
    else
       allocate(this%params(3))
    end if

    ! B (basis weights)
    call this%params(1)%allocate([this%num_inputs, this%num_basis, 1])
    call this%params(1)%set_requires_grad(.true.)
    this%params(1)%is_sample_dependent = .false.
    this%params(1)%is_temporary = .false.

    ! mu (per-mode log-gain)
    call this%params(2)%allocate([this%num_basis, 1])
    call this%params(2)%set_requires_grad(.true.)
    this%params(2)%is_sample_dependent = .false.
    this%params(2)%is_temporary = .false.

    ! W (output projection)
    call this%params(3)%allocate([this%num_outputs, this%num_inputs, 1])
    call this%params(3)%set_requires_grad(.true.)
    this%params(3)%is_sample_dependent = .false.
    this%params(3)%is_temporary = .false.

    ! b (bias, optional)
    if(this%use_bias)then
       call this%params(4)%allocate([this%bias_shape, 1])
       call this%params(4)%set_requires_grad(.true.)
       this%params(4)%is_sample_dependent = .false.
       this%params(4)%is_temporary = .false.
    end if


    !---------------------------------------------------------------------------
    ! Initialise learnable parameters
    !---------------------------------------------------------------------------
    call this%kernel_init%initialise( &
         this%params(1)%val(:,1), &
         fan_in = this%num_inputs, fan_out = this%num_basis, &
         spacing = [ this%num_inputs ] &
    )
    this%params(2)%val(:,1) = 0.0_real32
    call this%kernel_init%initialise( &
         this%params(3)%val(:,1), &
         fan_in = this%num_inputs, fan_out = this%num_outputs, &
         spacing = [ this%num_outputs ] &
    )
    if(this%use_bias)then
       call this%bias_init%initialise( &
            this%params(4)%val(:,1), &
            fan_in = this%num_inputs, fan_out = this%num_outputs &
       )
    end if


    !---------------------------------------------------------------------------
    ! Allocate output arrays
    !---------------------------------------------------------------------------
    if(allocated(this%output)) deallocate(this%output)
    allocate(this%output(1,1))

  end subroutine init_ono_attn
!###############################################################################


!###############################################################################
  function get_bases_ono_attn(this) result(phi)
    !! Orthogonalise the basis matrix B using modified Gram-Schmidt
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(in) :: this
    !! Layer instance providing basis parameters
    type(array_type) :: phi
    !! Orthogonalised basis matrix packed in an array_type

    ! Local variables
    integer :: n, k, i, j
    !! Basis dimensions and Gram-Schmidt loop indices
    real(real32), allocatable :: B(:,:), Q(:,:)
    !! Raw basis matrix and orthogonalised copy
    real(real32) :: norm_val, proj
    !! Gram-Schmidt norm and projection scalars

    n = this%num_inputs
    k = this%num_basis

    allocate(B(n, k), Q(n, k))

    ! Reshape B from flat params(1) into [n, k]
    B = reshape(this%params(1)%val(:,1), [n, k])

    ! Modified Gram-Schmidt orthogonalisation
    Q = B
    do j = 1, k
       ! Subtract projections of previous orthogonal vectors
       do i = 1, j - 1
          proj = dot_product(Q(:,i), Q(:,j))
          Q(:,j) = Q(:,j) - proj * Q(:,i)
       end do
       ! Normalise
       norm_val = sqrt(dot_product(Q(:,j), Q(:,j)))
       if(norm_val .gt. 1.0e-12_real32)then
          Q(:,j) = Q(:,j) / norm_val
       else
          Q(:,j) = 0.0_real32
       end if
    end do

    ! Store in phi as a fixed array_type
    call phi%allocate([n, k, 1])
    phi%is_sample_dependent = .false.
    phi%requires_grad = .false.
    phi%is_temporary = .false.
    phi%val(:,1) = reshape(Q, [n * k])

    deallocate(B, Q)

  end function get_bases_ono_attn
!###############################################################################


!###############################################################################
  subroutine print_to_unit_ono_attn(this, unit)
    !! Print orthogonal attention layer settings and parameters to a unit
    use coreutils, only: to_upper
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(in) :: this
    !! Layer instance to print
    integer, intent(in) :: unit
    !! Output unit number

    write(unit,'(3X,"NUM_INPUTS = ",I0)') this%num_inputs
    write(unit,'(3X,"NUM_OUTPUTS = ",I0)') this%num_outputs
    write(unit,'(3X,"NUM_BASIS = ",I0)') this%num_basis
    write(unit,'(3X,"USE_BIAS = ",L1)') this%use_bias
    if(this%activation%name .ne. 'none')then
       call this%activation%print_to_unit(unit)
    end if

    write(unit,'("WEIGHTS")')
    write(unit,'(5(E16.8E2))') this%params(1)%val(:,1)   ! B
    write(unit,'(5(E16.8E2))') this%params(2)%val(:,1)   ! mu
    write(unit,'(5(E16.8E2))') this%params(3)%val(:,1)   ! W
    if(this%use_bias)then
       write(unit,'(5(E16.8E2))') this%params(4)%val(:,1) ! b
    end if
    write(unit,'("END WEIGHTS")')

  end subroutine print_to_unit_ono_attn
!###############################################################################


!###############################################################################
  subroutine read_ono_attn(this, unit, verbose)
    use athena__tools_infile, only: assign_val, assign_vec, move
    use coreutils, only: to_lower, to_upper, icount
    use athena__activation, only: read_activation
    use athena__initialiser, only: initialiser_setup
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(inout) :: this
    !! Layer instance to populate from file data
    integer, intent(in) :: unit
    !! Input unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: stat, verbose_ = 0
    !! I/O status and effective verbosity level
    integer :: j, k, c, itmp1, iline
    !! Loop counters and parser scratch integers
    integer :: num_inputs, num_outputs, num_basis
    !! Parsed layer dimensions
    logical :: use_bias = .true.
    !! Parsed bias flag
    character(14) :: kernel_initialiser_name='', bias_initialiser_name=''
    !! Parsed initialiser names
    class(base_actv_type), allocatable :: activation
    !! Parsed activation object
    class(base_init_type), allocatable :: kernel_initialiser, bias_initialiser
    !! Parsed initialiser objects
    character(256) :: buffer, tag, err_msg
    !! Input buffer, parsed tag and formatted error message
    real(real32), allocatable, dimension(:) :: data_list
    !! Temporary storage for flattened parameter blocks
    integer :: param_line, final_line, num_vals
    !! Weights-section line markers and current block size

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

       tag=trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag=trim(tag(:scan(tag,"=")-1))

       select case(trim(tag))
       case("NUM_INPUTS")
          call assign_val(buffer, num_inputs, itmp1)
       case("NUM_OUTPUTS")
          call assign_val(buffer, num_outputs, itmp1)
       case("NUM_BASIS")
          call assign_val(buffer, num_basis, itmp1)
       case("KEY_DIM")
          call stop_program( &
               "orthogonal_attention: KEY_DIM is not supported; this file " // &
               "predates the current parameter layout")
          return
       case("USE_BIAS")
          call assign_val(buffer, use_bias, itmp1)
       case("ACTIVATION")
          iline = iline - 1
          backspace(unit)
          activation = read_activation(unit, iline)
       case("KERNEL_INITIALISER", "KERNEL_INIT", "KERNEL_INITIALIZER")
          call assign_val(buffer, kernel_initialiser_name, itmp1)
       case("BIAS_INITIALISER", "BIAS_INIT", "BIAS_INITIALIZER")
          call assign_val(buffer, bias_initialiser_name, itmp1)
       case("WEIGHTS")
          kernel_initialiser_name = 'zeros'
          bias_initialiser_name   = 'zeros'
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
    kernel_initialiser = initialiser_setup(kernel_initialiser_name)
    bias_initialiser = initialiser_setup(bias_initialiser_name)

    call this%set_hyperparams( &
         num_outputs = num_outputs, &
         num_basis = num_basis, &
         use_bias = use_bias, &
         activation = activation, &
         kernel_initialiser = kernel_initialiser, &
         bias_initialiser = bias_initialiser, &
         verbose = verbose_ &
    )
    call this%init(input_shape=[num_inputs])

    if(param_line.eq.0)then
       write(0,*) "WARNING: WEIGHTS card in " // trim(this%name) // " not found"
    else
       call move(unit, param_line - iline, iostat=stat)

       ! Read B
       num_vals = num_inputs * num_basis
       allocate(data_list(num_vals), source=0._real32)
       c = 1; k = 1
       do while(c.le.num_vals)
          read(unit,'(A)',iostat=stat) buffer
          if(stat.ne.0) exit
          k = icount(buffer)
          read(buffer,*,iostat=stat) (data_list(j),j=c,c+k-1)
          c = c + k
       end do
       this%params(1)%val(:,1) = data_list
       deallocate(data_list)

       ! Read mu
       num_vals = num_basis
       allocate(data_list(num_vals), source=0._real32)
       c = 1; k = 1
       do while(c.le.num_vals)
          read(unit,'(A)',iostat=stat) buffer
          if(stat.ne.0) exit
          k = icount(buffer)
          read(buffer,*,iostat=stat) (data_list(j),j=c,c+k-1)
          c = c + k
       end do
       this%params(2)%val(:,1) = data_list
       deallocate(data_list)

       ! Read W
       num_vals = num_outputs * num_inputs
       allocate(data_list(num_vals), source=0._real32)
       c = 1; k = 1
       do while(c.le.num_vals)
          read(unit,'(A)',iostat=stat) buffer
          if(stat.ne.0) exit
          k = icount(buffer)
          read(buffer,*,iostat=stat) (data_list(j),j=c,c+k-1)
          c = c + k
       end do
       this%params(3)%val(:,1) = data_list
       deallocate(data_list)

       ! Read b if use_bias
       if(use_bias)then
          allocate(data_list(num_outputs), source=0._real32)
          c = 1; k = 1
          do while(c.le.num_outputs)
             read(unit,'(A)',iostat=stat) buffer
             if(stat.ne.0) exit
             k = icount(buffer)
             read(buffer,*,iostat=stat) (data_list(j),j=c,c+k-1)
             c = c + k
          end do
          this%params(4)%val(:,1) = data_list(1:num_outputs)
          deallocate(data_list)
       end if

       read(unit,'(A)') buffer
       if(trim(adjustl(buffer)).ne."END WEIGHTS")then
          call stop_program("END WEIGHTS not where expected")
          return
       end if
    end if

    call move(unit, final_line - iline, iostat=stat)
    read(unit,'(A)') buffer
    if(trim(adjustl(buffer)).ne."END "//to_upper(trim(this%name)))then
       write(err_msg,'("END ",A," not where expected")') to_upper(this%name)
       call stop_program(err_msg)
       return
    end if

  end subroutine read_ono_attn
!###############################################################################


!###############################################################################
  function read_orthogonal_attention_layer(unit, verbose) result(layer)
    !! Read an orthogonal attention layer from file and return it
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! Input unit number
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    class(base_layer_type), allocatable :: layer
    !! Allocated base-layer instance containing the result

    ! Local variables
    integer :: verbose_ = 0
    !! Effective verbosity level

    if(present(verbose)) verbose_ = verbose
    allocate(layer, source=orthogonal_attention_layer_type( &
         num_outputs=0, num_basis=1))
    call layer%read(unit, verbose=verbose_)

  end function read_orthogonal_attention_layer
!###############################################################################


!###############################################################################
  subroutine forward_ono_attn(this, input)
    !! Forward propagation for the Orthogonal Attention layer
    !!
    !! Computes the paper's per-mode positive-gain path:
    !!   c   = Q(B)^T @ u                                  [k, batch]
    !!   g   = softplus(mu)                                [k, 1]
    !!   out = sigma( W @ ( Q(B) @ (g * c) + u ) + b )     [n_out, batch]
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(inout), target :: this
    !! Layer instance to execute
    class(array_type), dimension(:,:), intent(in) :: input
    !! Input batch tensor collection

    ! Local variables
    type(array_type), pointer :: ptr, ptr_spec, ptr_gain, ptr_scaled
    !! Combined output, spectral coefficients and positive gain tensors
    type(array_type), pointer :: ptr_decoded, ptr_sum
    !! Decoded spectral path and paper residual sum

    integer :: n, nb
    !! Input size and basis count


    n = this%num_inputs
    nb = this%num_basis

    !---------------------------------------------------------------------------
    ! Per-mode positive gain in the orthogonal basis
    !---------------------------------------------------------------------------
    ptr_spec    => ono_encode(input(1,1), this%params(1), n, nb)   ! [k, batch]
    ptr_gain    => softplus(this%params(2))                        ! [k, 1]
    ptr_scaled  => elem_scale(ptr_spec, ptr_gain)                  ! [k, batch]
    ptr_decoded => ono_decode(ptr_scaled, this%params(1), n, nb)   ! [n, batch]

    ! Paper residual plus the post-residual projection
    ptr_sum     => ptr_decoded + input(1,1)                        ! [n, batch]
    ptr         => matmul(this%params(3), ptr_sum)                 ! [n_out, batch]

    ! Add bias
    if(this%use_bias)then
       ptr => ptr + this%params(4)
    end if

    ! Apply activation
    call this%output(1,1)%zero_grad()
    if(trim(this%activation%name) .eq. "none")then
       call this%output(1,1)%assign_replacing_history(ptr)
    else
       ptr => this%activation%apply(ptr)
       call this%output(1,1)%assign_replacing_history(ptr)
    end if
    this%output(1,1)%is_temporary = .false.

  end subroutine forward_ono_attn
!###############################################################################


!###############################################################################
  function get_attributes_ono_attn(this) result(attributes)
    !! Return list of orthogonal attention attributes for ONNX export
    implicit none

    ! Arguments
    class(orthogonal_attention_layer_type), intent(in) :: this
    !! Instance of the orthogonal attention layer
    type(onnx_attribute_type), allocatable, dimension(:) :: attributes
    !! List of attributes for ONNX export

    ! Local variables
    character(32) :: buffer
    !! Buffer for integer-to-string conversion

    allocate(attributes(5))

    write(buffer, '(I0)') this%num_inputs
    attributes(1) = onnx_attribute_type( &
         name='num_inputs', type='int', val=trim(buffer))
    write(buffer, '(I0)') this%num_outputs
    attributes(2) = onnx_attribute_type( &
         name='num_outputs', type='int', val=trim(buffer))
    write(buffer, '(I0)') this%num_basis
    attributes(3) = onnx_attribute_type( &
         name='num_basis', type='int', val=trim(buffer))
    if(this%use_bias)then
       buffer = '1'
    else
       buffer = '0'
    end if
    attributes(4) = onnx_attribute_type( &
         name='use_bias', type='int', val=trim(buffer))
    attributes(5) = onnx_attribute_type( &
         name='activation', type='string', val=trim(this%activation%name))

  end function get_attributes_ono_attn
!###############################################################################

end module athena__orthogonal_attention_layer
