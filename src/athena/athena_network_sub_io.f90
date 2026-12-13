submodule(athena__network) athena__network_submodule_io
  !! Submodule containing I/O implementations for the network module
  use coreutils, only: stop_program, to_lower
  use athena__tools_infile, only: parse_operator_string, operator_string
  use athena__input_layer,   only: input_layer_type
  use athena__container_layer, only: &
       list_of_layer_types, allocate_list_of_layer_types, &
       list_of_onnx_layer_creators, allocate_list_of_onnx_layer_creators

contains

!###############################################################################
  module subroutine print_summary(this)
    !! Print a summary of the network architecture
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network

    ! Local variables
    integer :: i, vertex_idx, layer_id
    !! Loop index and vertex index
    integer :: total_params
    !! Parameter counts
    integer :: layer_params
    !! Parameters in current layer
    character(len=80) :: line
    !! Line separator
    character(len=40) :: layer_name
    !! Layer name
    character(len=30) :: output_shape_str
    !! Output shape string
    character(len=20) :: param_str
    !! Parameter count string
    character(len=100) :: fmt
    !! Format string

    line = repeat('_', 80)

    ! Print header
    write(*,*)
    write(*,'(A)') line
    write(*,'(A)') 'Model Summary'
    write(*,'(A)') line
    write(*,'(A35, A25, A15)') 'Layer (type)', 'Output Shape', 'Param #'
    write(*,'(A)') repeat('=', 80)

    ! Initialise parameter count
    total_params = 0

    ! Print each layer
    do i = 1, this%num_layers
       vertex_idx = this%vertex_order(i)
       layer_id = this%auto_graph%vertex(vertex_idx)%id
       associate(layer => this%model(layer_id)%layer)
          ! Get layer name
          if(allocated(layer%name))then
             write(layer_name, '(A," (",A,")")') &
                  trim(layer%name), trim(layer%subtype)
          else
             write(layer_name, '(A,I0," (",A,")")') &
                  'layer_', i, trim(layer%subtype)
          end if

          ! Get output shape string
          if(allocated(layer%output_shape))then
             ! write the general format for output shape
             write(fmt,'("(""(""",A,"I0,"")"")")') &
                  repeat('I0,", "', size(layer%output_shape)-1)
             write(output_shape_str, fmt) layer%output_shape
          else
             output_shape_str = '(Not set)'
          end if

          ! Get parameter count
          layer_params = layer%get_num_params()
          total_params = total_params + layer_params
          if(layer_params .gt. 0)then
             write(param_str, '(I0)') layer_params
          else
             param_str = '0'
          end if

          ! Print layer information
          write(*,'(A35, A25, A15)') adjustl(trim(layer_name)), &
               adjustl(trim(output_shape_str)), adjustl(trim(param_str))
       end associate
    end do

    ! Print footer
    write(*,'(A)') repeat('=', 80)
    write(*,'(A,I0)') 'Number of input vertices: ', size(this%root_vertices)
    write(*,'(A,I0)') 'Number of output vertices: ', size(this%leaf_vertices)
    write(*,'(A,I0)') 'Total trainable params: ', total_params
    write(*,'(A)') line
    write(*,*)

  end subroutine print_summary
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!

!###############################################################################
  module subroutine print(this, file, verbose, status, errmsg)
    !! Print the network to a file
    use coreutils, only: to_upper
    use athena__io_utils, only: athena__version__
    use athena__misc_types, only: ATHENA_MODEL_OK, ATHENA_MODEL_INVALID, &
         ATHENA_MODEL_IO_ERROR
    use, intrinsic :: iso_fortran_env, only: int64
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    character(*), intent(in) :: file
    !! File to print the network to
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    integer, optional, intent(out) :: status
    !! Write status
    character(*), optional, intent(out) :: errmsg
    !! Write error message

    ! Local variables
    integer :: l, e, unit
    !! Loop index
    integer :: operator_in, operator_out
    !! Operators for the layer
    character(2) :: op_in_str, op_out_str
    !! Symbolic operators
    character(256) :: in_str, out_str, err_msg
    !! Formatted navigation lists and error message
    character(128) :: layer_name
    !! Layer label used in diagnostics
    integer, dimension(:), allocatable :: input_list, output_list
    integer :: verbose_, status_, stat, num_params, num_layers
    !! Verbosity, status, I/O status, parameter count, layer count
    character(512) :: errmsg_
    !! Internal error message
    integer(int64) :: estimated_bytes
    !! Estimated serialised size

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    status_ = ATHENA_MODEL_OK
    errmsg_ = ''

    ! Refuse lossy serialisation before opening the output file.
    if(allocated(this%model))then
       do l = 1, size(this%model, dim=1)
          if(.not.allocated(this%model(l)%layer))then
             status_ = ATHENA_MODEL_INVALID
             write(errmsg_,'("network print: layer ",I0," is not allocated")') l
             exit
          end if
          if(.not.this%model(l)%layer%is_serialisable())then
             status_ = ATHENA_MODEL_INVALID
             if(allocated(this%model(l)%layer%name))then
                layer_name = trim(this%model(l)%layer%name)
             else
                layer_name = trim(this%model(l)%layer%type)
             end if
             write(errmsg_,'("network print: layer ",I0," (",A,") &
                  &is not serialisable; custom/residual blocks have no &
                  &text reader")') l, trim(layer_name)
             exit
          end if
       end do
    end if

    ! Pre-write conservative estimate: 24 bytes per parameter plus
    ! per-layer text-card overhead. This is a size estimate only.
    if(status_ .eq. ATHENA_MODEL_OK)then
       num_params = this%get_num_params()
       num_layers = 0
       if(allocated(this%model)) num_layers = size(this%model, dim=1)
       estimated_bytes = 24_int64 * int(num_params, int64) + &
            256_int64 * int(num_layers, int64) + 256_int64
       if(verbose_ .gt. 0)then
          write(*,'("Expected model file size: ",I0, &
               &" bytes (estimate)")') estimated_bytes
       end if
    end if

    if(status_ .eq. ATHENA_MODEL_OK)then
       open(newunit=unit,file=file,status='replace',iostat=stat)
       if(stat.ne.0)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'network print: could not create file '''// &
               trim(file)//''''
       end if
    end if

    if(status_ .eq. ATHENA_MODEL_OK)then
       write(unit,'("NETWORK_SETTINGS")')
       write(unit,'(3X,"ATHENA_VERSION = ",A)') trim(adjustl(athena__version__))
       if(allocated(this%name)) write(unit,'(3X,"NAME = ",A)') trim(adjustl(this%name))
       write(unit,'(3X,"EPOCH = ",I0)') this%epoch
       write(unit,'(3X,"BATCH_SIZE = ",I0)') this%batch_size
       write(unit,'(3X,"ACCURACY = ",F0.9)') this%accuracy_val
       write(unit,'(3X,"LOSS = ",F0.9)') this%loss_val
       if(allocated(this%accuracy_method))then
          write(unit,'(3X,"ACCURACY_METHOD = ",A)') trim(adjustl(this%accuracy_method))
       end if
       if(allocated(this%loss_method))then
          write(unit,'(3X,"LOSS_METHOD = ",A)') trim(adjustl(this%loss_method))
       end if
       if(allocated(this%optimiser))then
          write(unit,'(3X,"OPTIMISER: ",A)') trim(adjustl(this%optimiser%name))
          call this%optimiser%print_to_unit(unit=unit)
          write(unit,'(3X,"END OPTIMISER")')
       end if
       write(unit,'("END NETWORK_SETTINGS")')

       do l = 1, size(this%model, dim=1)
          operator_in = -1
          operator_out = -1
          allocate(input_list(0), output_list(0))
          do e = 1, this%auto_graph%num_edges
             if(-this%auto_graph%edge(e)%index(2).eq.l)then
                if(operator_in.gt.0.and.this%auto_graph%edge(e)%id.ne.operator_in)then
                   write(0,*) "WARNING: multiple operators for layer ", l
                   write(0,*) "  using operator ", this%auto_graph%edge(e)%id
                end if
                operator_in = this%auto_graph%edge(e)%id
                input_list = [ input_list, &
                     this%auto_graph%vertex(this%auto_graph%edge(e)%index(1))%id ]
             end if
             if(this%auto_graph%edge(e)%index(1).eq.l)then
                if(operator_out.gt.0.and.this%auto_graph%edge(e)%id.ne.operator_out)then
                   write(0,*) "WARNING: multiple operators for layer ", l
                   write(0,*) "  using operator ", this%auto_graph%edge(e)%id
                end if
                operator_out = this%auto_graph%edge(e)%id
                output_list = [ output_list, &
                     this%auto_graph%vertex( &
                          abs(this%auto_graph%edge(e)%index(2)) &
                     )%id ]
             end if
          end do

          op_in_str = operator_string(operator_in)
          op_out_str = operator_string(operator_out)
          in_str = format_id_list(input_list)
          out_str = format_id_list(output_list)
          write(unit,'(A,1X,A,1X,A,1X,A,1X,A)') &
               to_upper(trim(this%model(l)%layer%name)), &
               trim(op_in_str), trim(in_str), trim(op_out_str), trim(out_str)

          call this%model(l)%layer%print(unit=unit, print_header_footer=.false.)

          write(unit,'("END ",A)') to_upper(trim(this%model(l)%layer%name))
          deallocate(input_list, output_list)
       end do
       close(unit,iostat=stat)
       if(stat.ne.0)then
          status_ = ATHENA_MODEL_IO_ERROR
          errmsg_ = 'network print: failed writing file '''// &
               trim(file)//''''
       end if
    end if

    if(status_ .ne. ATHENA_MODEL_OK)then
       if(present(status))then
          status = status_
          if(present(errmsg)) errmsg = trim(errmsg_)
       else
          call stop_program(trim(errmsg_))
       end if
       return
    end if

    if(present(status)) status = status_
    if(present(errmsg)) errmsg = ''

  end subroutine print
!-------------------------------------------------------------------------------
  function format_id_list(ids) result(text)
    !! Format a list of layer IDs as "[ id id ]" (or "[]" when empty)
    integer, dimension(:), intent(in) :: ids
    character(len=256) :: text
    character(len=32) :: tmp
    integer :: i

    if(size(ids).eq.0)then
       text = '[]'
       return
    end if
    text = '['
    do i = 1, size(ids)
       write(tmp,'(1X,I0)') ids(i)
       text = trim(text)//trim(tmp)
    end do
    text = trim(text)//' ]'
  end function format_id_list
!###############################################################################


!###############################################################################
  module subroutine read(this, file)
    !! Read the network from a file
    use coreutils, only: icount
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    character(*), intent(in) :: file
    !! File to read the network from

    ! Local type
    type :: edge_spec
       integer, allocatable, dimension(:) :: ids
       integer :: operator_id = 1
    end type edge_spec

    ! Local variables
    integer :: i, unit, stat, itmp1, num_cards
    !! Loop index and counters
    integer, dimension(:), allocatable :: input_list, output_list
    !!! List of input and output layers
    character(256) :: buffer, err_msg, input_str, output_str
    !! Buffer for reading lines from file
    character(64) :: name
    !! Name of the layer
    character(2) :: operator_in, operator_out
    !! Operator for the layer
    integer :: layer_index
    !! Index of the layer in the list of layer types
    integer :: in_op, out_op, source_pos, target_pos
    !! Parsed operators and vertex positions
    integer, dimension(0) :: empty_input
    !! Present-but-empty input list to suppress automatic sequential edges
    integer, dimension(2) :: index
    !! Index for adding edges to the graph
    logical :: use_output_edges
    !! Whether the file carries outgoing navigation
    type(edge_spec), allocatable, dimension(:) :: input_specs, output_specs
    !! Buffered navigation lists per card
    type(edge_spec), allocatable, dimension(:) :: grown

    if(.not.allocated(list_of_layer_types))then
       call allocate_list_of_layer_types()
    end if

    call this%reset()
    this%compiled = .false.
    allocate(input_specs(0), output_specs(0))
    num_cards = 0

    open(newunit=unit,file=file,action='read')
    card_loop: do
       read(unit,'(A)',iostat=stat) buffer
       if(stat.lt.0)then
          exit card_loop
       elseif(stat.gt.0)then
          call stop_program("error encountered in network read")
          return
       end if
       if(trim(adjustl(buffer)).eq."") cycle card_loop

       !! check if a tag line
       if(scan(buffer,'=').ne.0)then
          write(0,*) "WARNING: unexpected line in read file"
          write(0,*) trim(buffer)
          write(0,*) " skipping..."
          cycle card_loop
       end if

       !! check for card
       name = trim(adjustl(buffer(1:scan(buffer,' ')-1)))
       if(name.eq."NETWORK_SETTINGS")then
          call this%read_network_settings(unit)
          cycle card_loop
       end if
       buffer = trim(adjustl(buffer(scan(buffer,' ')+1:)))
       operator_in = trim(adjustl(buffer(1:scan(buffer,' ')-1)))
       buffer = trim(adjustl(buffer(scan(buffer,' ')+1:)))
       input_str = trim(adjustl(buffer(1:scan(buffer,']'))))
       if(scan(input_str,'[').ne.0)then
          input_str = &
               trim(adjustl(input_str(scan(input_str,'[')+1:scan(input_str,']')-1)))
          itmp1 = icount(input_str)
          allocate(input_list(itmp1))
          if(itmp1.gt.0) read(input_str,*) input_list
       else
          allocate(input_list(0))
       end if
       buffer = trim(adjustl(buffer(scan(buffer,']')+1:)))
       operator_out = trim(adjustl(buffer(1:scan(buffer,' ')-1)))
       buffer = trim(adjustl(buffer(scan(buffer,' ')+1:)))
       output_str = trim(adjustl(buffer(1:scan(buffer,']'))))
       if(scan(output_str,'[').ne.0)then
          output_str = &
               trim(adjustl(output_str(scan(output_str,'[')+1:scan(output_str,']')-1)))
          itmp1 = icount(output_str)
          allocate(output_list(itmp1))
          if(itmp1.gt.0) read(output_str,*) output_list
       else
          allocate(output_list(0))
       end if

       in_op = parse_operator_string(operator_in)
       out_op = parse_operator_string(operator_out)
       if(in_op.eq.0 .or. out_op.eq.0)then
          write(err_msg,'("invalid operator in card ''",A,"''")') &
               trim(adjustl(name))
          call stop_program(err_msg)
          return
       end if

       name = trim(adjustl(to_lower(name)))
       layer_index = &
            findloc( &
                 [ list_of_layer_types(:)%name ], &
                 name, &
                 dim = 1 &
            )
       if(layer_index.eq.0)then
          write(err_msg,'("unrecognised card ''",A)') trim(adjustl(name))
          call stop_program(err_msg)
          return
       end if

       call this%add( &
            list_of_layer_types(layer_index)%read_ptr(unit), &
            input_list = empty_input &
       )
       num_cards = num_cards + 1
       allocate(grown(num_cards))
       if(num_cards.gt.1)then
          grown(1:num_cards-1) = input_specs
       end if
       grown(num_cards)%ids = input_list
       grown(num_cards)%operator_id = in_op
       call move_alloc(grown, input_specs)
       allocate(grown(num_cards))
       if(num_cards.gt.1)then
          grown(1:num_cards-1) = output_specs
       end if
       grown(num_cards)%ids = output_list
       grown(num_cards)%operator_id = out_op
       call move_alloc(grown, output_specs)

       if(allocated(input_list)) deallocate(input_list)
       if(allocated(output_list)) deallocate(output_list)
    end do card_loop
    close(unit)

    if(num_cards.eq.0) return
    if(num_cards.ne.this%num_layers)then
       call stop_program("network read: card count does not match layer count")
       return
    end if

    use_output_edges = .false.
    do i = 1, num_cards
       if(size(output_specs(i)%ids).gt.0)then
          use_output_edges = .true.
          exit
       end if
    end do

    if(use_output_edges)then
       do i = 1, num_cards
          source_pos = findloc( &
               [this%auto_graph%vertex(:)%id], i, 1 &
          )
          if(source_pos.eq.0)then
             call stop_program("network read: missing source vertex")
             return
          end if
          do itmp1 = 1, size(output_specs(i)%ids)
             target_pos = findloc( &
                  [this%auto_graph%vertex(:)%id], output_specs(i)%ids(itmp1), 1 &
             )
             if(target_pos.eq.0)then
                write(err_msg,'("network read: output vertex id ",I0, &
                     &" does not exist")') output_specs(i)%ids(itmp1)
                call stop_program(err_msg)
                return
             end if
             index = [source_pos, -target_pos]
             call this%auto_graph%add_edge( &
                  index = index, &
                  feature = [1._real32], &
                  id = output_specs(i)%operator_id, &
                  update_adjacency = .true. &
             )
          end do
       end do
    else
       do i = 1, num_cards
          do itmp1 = 1, size(input_specs(i)%ids)
             source_pos = findloc( &
                  [this%auto_graph%vertex(:)%id], input_specs(i)%ids(itmp1), 1 &
             )
             if(source_pos.eq.0)then
                write(err_msg,'("network read: input vertex id ",I0, &
                     &" does not exist")') input_specs(i)%ids(itmp1)
                call stop_program(err_msg)
                return
             end if
             call this%auto_graph%add_edge( &
                  index = [source_pos, -i], &
                  feature = [1._real32], &
                  id = input_specs(i)%operator_id, &
                  update_adjacency = .true. &
             )
          end do
       end do
    end if

  end subroutine read
!###############################################################################


!###############################################################################
  module subroutine read_network_settings(this, unit)
    !! Read the network settings from a file
    use athena__tools_infile, only: assign_val, assign_vec
    use coreutils, only: to_lower, to_upper, icount
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    integer, intent(in) :: unit
    !! File unit

    ! Local variables
    integer :: stat
    !! File status
    integer :: itmp1
    !! Temporary integer
    character(20) :: accuracy_method, loss_method
    !! Methods for accuracy and loss
    character(256) :: buffer, tag, err_msg, name_
    !! Buffer for reading lines, tag for identifying lines, error message


    ! Loop over tags in layer card
    !---------------------------------------------------------------------------
    accuracy_method = ""
    loss_method = ""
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
       if(trim(adjustl(buffer)).eq."END NETWORK_SETTINGS")then
          backspace(unit)
          exit tag_loop
       end if

       tag=trim(adjustl(buffer))
       if(scan(buffer,"=").ne.0) tag=trim(tag(:scan(tag,"=")-1))
       if(scan(buffer,":").ne.0) tag=trim(tag(:scan(tag,":")-1))

       ! Read parameters from save file
       !------------------------------------------------------------------------
       select case(trim(tag))
       case("ATHENA_VERSION")
          ! Ignore this tag, it is only for information
       case("NAME")
          call assign_val(buffer, name_, itmp1)
          if(len(trim(adjustl(name_))) .gt. 0)then
             this%name = trim(adjustl(name_))
          end if
       case("EPOCH")
          call assign_val(buffer, this%epoch, itmp1)
       case("BATCH_SIZE")
          call assign_val(buffer, this%batch_size, itmp1)
       case("ACCURACY")
          call assign_val(buffer, this%accuracy_val, itmp1)
       case("LOSS")
          call assign_val(buffer, this%loss_val, itmp1)
       case("ACCURACY_METHOD")
          call assign_val(buffer, accuracy_method, itmp1)
          call this%set_accuracy(accuracy_method)
       case("LOSS_METHOD")
          call assign_val(buffer, loss_method, itmp1)
          call this%set_loss(loss_method)
       case("OPTIMISER")
          backspace(unit)
          call this%read_optimiser_settings(unit)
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


    ! Check for end of layer card
    !---------------------------------------------------------------------------
    read(unit,'(A)') buffer
    if(trim(adjustl(buffer)).ne."END NETWORK_SETTINGS")then
       write(0,*) trim(adjustl(buffer))
       write(err_msg,'("END NETWORK_SETTINGS not where expected")')
       call stop_program(err_msg)
       return
    end if

  end subroutine read_network_settings
!-------------------------------------------------------------------------------
  module subroutine read_optimiser_settings(this, unit)
    !! Read the optimiser settings from a file
    use coreutils, only: to_lower, to_upper, icount
    use athena__optimiser, only: &
         sgd_optimiser_type, adam_optimiser_type, rmsprop_optimiser_type, &
         adagrad_optimiser_type, base_optimiser_type
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    integer, intent(in) :: unit
    !! File unit

    ! Local variables
    integer :: stat
    !! File status
    character(20) :: optimiser_name
    !! Name of the optimiser
    character(256) :: buffer, err_msg, tmp
    !! Buffer for reading lines, error message

    ! Read until end of optimiser settings
    read(unit,'(A)',iostat=stat) buffer
    if(stat.ne.0)then
       write(err_msg,'("file encountered error (EoF?) before END ",A)') &
            to_upper(this%name)
       call stop_program(err_msg)
       return
    end if
    read(buffer,*) tmp, optimiser_name

    select case(trim(adjustl(to_lower(optimiser_name))))
    case("sgd")
       this%optimiser = sgd_optimiser_type()
    case("adam")
       this%optimiser = adam_optimiser_type()
    case("rmsprop")
       this%optimiser = rmsprop_optimiser_type()
    case("adagrad")
       this%optimiser = adagrad_optimiser_type()
    case("","base")
       this%optimiser = base_optimiser_type()
    case default
       write(err_msg,'("Unrecognised optimiser: ",A)') trim(adjustl(optimiser_name))
       call stop_program(err_msg)
       return
    end select
    call this%optimiser%read(unit)

  end subroutine read_optimiser_settings
!###############################################################################


!###############################################################################
  module subroutine build_from_onnx( &
       this, nodes, initialisers, inputs, value_info, verbose, &
       status, errmsg &
  )
    !! Build network from ONNX nodes and initialisers
    use coreutils, only: to_lower
    use athena__misc_types, only: ATHENA_ONNX_OK, ATHENA_ONNX_UNSUPPORTED
    use athena__onnx_utils, only: row_to_col_major_2d
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    type(onnx_node_type), dimension(:), intent(in) :: nodes
    !! Array of ONNX nodes
    type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
    !! Array of ONNX initialisers
    type(onnx_tensor_type), dimension(:), intent(in) :: inputs
    !! Array of ONNX inputs
    type(onnx_tensor_type), dimension(:), intent(in) :: value_info
    !! Array of ONNX value infos
    integer, optional, intent(in) :: verbose
    !! Verbosity level
    integer, optional, intent(out) :: status
    !! Import status (ATHENA_ONNX_* constant)
    character(*), optional, intent(out) :: errmsg
    !! Import error message

    ! Local variables
    integer :: i, j, k, j_out, layer_index
    !! Loop indices
    integer :: verbose_ = 0
    !! Verbosity level
    character(64) :: op_type
    !! op_type
    character(64) :: tmp_name
    !! Temporary name for matching
    character(256) :: err_msg
    !! Error message
    integer, dimension(:), allocatable :: input_shape
    !! Shape of input layer
    integer, dimension(:), allocatable :: input_list
    !! List of input layers
    type(onnx_initialiser_type), dimension(:), allocatable :: init_list
    !! List of initialisers for a specific node
    type(onnx_tensor_type), dimension(:), allocatable :: value_info_list
    !! List of value info tensors
    real(real32), dimension(:), allocatable :: data_tmp
    !! Temporary transposed initialiser data

    verbose_ = 0
    if(present(verbose)) verbose_ = verbose

    if(present(status)) status = ATHENA_ONNX_OK
    if(present(errmsg)) errmsg = ''


    if(.not.allocated(list_of_onnx_layer_creators))then
       call allocate_list_of_onnx_layer_creators()
    end if

    ! Pre-scan all op types so an unsupported node cannot leave a partial
    ! network behind.
    do i = 1, size(nodes)
       op_type = trim(adjustl(nodes(i)%op_type))
       layer_index = &
            findloc( &
                 [ list_of_onnx_layer_creators(:)%op_type ], &
                 op_type, &
                 dim = 1 &
            )
       if(layer_index.eq.0)then
          write(err_msg,'("unrecognised op_type ''",A,"''")') trim(op_type)
          if(present(status))then
             status = ATHENA_ONNX_UNSUPPORTED
             if(present(errmsg)) errmsg = trim(err_msg)
          else
             call stop_program(err_msg)
          end if
          return
       end if
    end do

    do i = 1, size(inputs)
       input_shape = inputs(i)%dims(2:size(inputs(i)%dims))

       call this%add( &
            input_layer_type(input_shape, index=i) &
       )
    end do

    ! Loop through nodes and create layers
    do i = 1, size(nodes)
       if(verbose_.gt.0) write(*,*) "Processing ONNX node: ", trim(nodes(i)%name), &
            " (", trim(nodes(i)%op_type), ")"
       op_type = trim(adjustl(nodes(i)%op_type))

       layer_index = &
            findloc( &
                 [ list_of_onnx_layer_creators(:)%op_type ], &
                 op_type, &
                 dim = 1 &
            )
       if(layer_index.eq.0)then
          write(err_msg,'("unrecognised op_type ''",A,"''")') trim(op_type)
          if(present(status))then
             status = ATHENA_ONNX_UNSUPPORTED
             if(present(errmsg)) errmsg = trim(err_msg)
          else
             call stop_program(err_msg)
          end if
          return
       end if

       ! find all input layers and initialisers for this node
       ! ... i.e. check over inputs for name matches
       j_out = 0
       allocate(init_list(0))
       allocate(input_list(0))
       allocate(value_info_list(0))
       do j = 1, size(nodes(i)%inputs)
          do k = 1, size(initialisers)
             if(trim(nodes(i)%inputs(j)) .eq. trim(initialisers(k)%name))then
                init_list = [ init_list, initialisers(k) ]
             end if
          end do
          do k = 1, size(inputs)
             if(trim(nodes(i)%inputs(j)) .eq. trim(inputs(k)%name))then
                input_list = [ input_list, k ]
             end if
          end do
          tmp_name = trim(nodes(i)%inputs(j))
          if(index(tmp_name, "_output").gt.0) &
               tmp_name = trim(tmp_name(:index(tmp_name, "_output")-1))
          do k = 1, size(nodes)
             if(trim(tmp_name) .eq. trim(nodes(k)%name))then
                input_list = [ input_list, k + size(inputs) ]
             end if
          end do
       end do
       do j = 1, size(nodes(i)%outputs)
          do k = 1, size(value_info)
             if(trim(nodes(i)%outputs(j)) .eq. trim(value_info(k)%name))then
                value_info_list = [ value_info_list, value_info(k) ]
             end if
          end do
       end do
       do k = 1, size(init_list)
          if(.not.allocated(init_list(k)%dims)) cycle
          if(size(init_list(k)%dims) .ne. 2) cycle
          if(.not.allocated(init_list(k)%data)) cycle
          allocate(data_tmp(size(init_list(k)%data)))
          call row_to_col_major_2d( &
               init_list(k)%data, data_tmp, &
               init_list(k)%dims(1), init_list(k)%dims(2))
          init_list(k)%data = data_tmp
          deallocate(data_tmp)
       end do

       if(size(init_list)+size(input_list).ne.size(nodes(i)%inputs))then
          if(verbose_.gt.0)then
             write(0,*) "WARNING: not all inputs found for node ", &
                  trim(nodes(i)%name)
          end if
       end if

       ! assume default operator

       call this%add( &
            list_of_onnx_layer_creators(layer_index)%create_ptr( &
                 nodes(i), init_list, value_info_list &
            ), &
            input_list = input_list &
            ! operator = operator_in &
       )
       deallocate(input_list)
       deallocate(init_list)
       deallocate(value_info_list)
    end do

    if(verbose_.gt.0) write(*,*) "ONNX model built with ", this%num_layers, " layers."

  end subroutine build_from_onnx
!###############################################################################

end submodule athena__network_submodule_io
