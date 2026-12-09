submodule(athena__onnx) athena__onnx_write_submodule
  !! Submodule containing the ONNX export procedures.
  !!
  !! This submodule contains the routines that serialise ATHENA networks
  !! to the JSON representation used for ONNX interchange.
  use athena__io_utils, only: athena__version__
  use athena__base_layer, only: base_layer_type, learnable_layer_type, &
       batch_layer_type
  use athena__onnx_nop_utils, only: emit_nop_metadata
  use athena__misc_types, only: &
       onnx_attribute_type, onnx_node_type, onnx_initialiser_type, &
       onnx_tensor_type, ATHENA_ONNX_OK, ATHENA_ONNX_UNSUPPORTED, &
       ATHENA_ONNX_INVALID, ATHENA_ONNX_IO_ERROR
  use, intrinsic :: iso_fortran_env, only: int64
  use coreutils, only: real32, to_lower, to_camel_case

  integer, parameter :: onnx_opset_import = 28
  !! ONNX opset version written to exported models

contains

!###############################################################################
  module subroutine write_onnx( &
       file, network, format, status, errmsg, verbose)
    !! Export a network to ONNX JSON format.
    !!
    !! Export fails quietly when any layer cannot be represented. The output
    !! file is only opened after the complete model has been collected.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    character(*), intent(in) :: file
    !! Output file name
    class(*), optional, intent(in) :: format
    !! Export format: 'athena_abstract' (default) or 'onnx_expanded'
    integer, optional, intent(out) :: status
    !! Export status (ATHENA_ONNX_* constant)
    character(*), optional, intent(out) :: errmsg
    !! Export error message
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    type(onnx_node_type), allocatable :: nodes(:)
    !! Exported ONNX nodes
    type(onnx_initialiser_type), allocatable :: inits(:)
    !! Exported ONNX initialisers
    type(onnx_tensor_type), allocatable :: graph_inputs(:)
    !! Graph input tensor specifications
    type(onnx_tensor_type), allocatable :: graph_outputs(:)
    !! Graph output tensor specifications
    character(4096), allocatable :: gnn_metadata(:)
    !! Metadata entries required to reconstruct ATHENA GNN layers
    integer :: num_nodes, num_inits, num_inputs, num_outputs, num_gnn_meta
    !! Numbers of populated export records
    integer :: max_nodes, max_inits
    !! Pre-allocation sizes for node and initialiser storage
    integer :: ifmt, i
    !! Integer selector for export format and layer loop index
    integer :: status_
    !! Internal status
    character(512) :: errmsg_
    !! Internal error message
    character(128) :: layer_name
    !! Layer label used in diagnostics
    integer :: verbose_
    !! Verbosity level
    integer(int64) :: estimated_bytes
    !! Estimated serialised size
    integer :: num_params, num_layers
    !! Parameter and layer counts used by the pre-write estimate


    !---------------------------------------------------------------------------
    ! Validate the export format and convert to integer selector
    !---------------------------------------------------------------------------
    status_ = ATHENA_ONNX_OK
    errmsg_ = ''
    verbose_ = 0
    if(present(verbose)) verbose_ = verbose
    ifmt = resolve_onnx_export_format(format, status_, errmsg_)


    !---------------------------------------------------------------------------
    ! Preflight every layer before touching the destination file
    !---------------------------------------------------------------------------
    if(status_ .eq. ATHENA_ONNX_OK)then
       if(.not.allocated(network%model))then
          status_ = ATHENA_ONNX_INVALID
          errmsg_ = 'write_onnx: network model is not allocated'
       else
          do i = 1, size(network%model, dim=1)
             if(.not.allocated(network%model(i)%layer))then
                status_ = ATHENA_ONNX_INVALID
                write(errmsg_, '("write_onnx: layer ",I0," is not allocated")') i
                exit
             end if
             if(trim(network%model(i)%layer%type) .eq. 'inpt') cycle
             if(.not.network%model(i)%layer%supports_onnx_export())then
                status_ = ATHENA_ONNX_UNSUPPORTED
                if(allocated(network%model(i)%layer%name))then
                   layer_name = trim(network%model(i)%layer%name)
                else
                   layer_name = trim(network%model(i)%layer%type)
                end if
                write(errmsg_, '("write_onnx: layer ",I0," (",A,") is not &
                     &ONNX-exportable")') i, trim(layer_name)
                exit
             end if
          end do
       end if
    end if


    !--------------------------------------------------------------------------
    ! Initialise export storage
    !--------------------------------------------------------------------------
    if(status_ .eq. ATHENA_ONNX_OK)then
       call initialise_export_storage( &
            network, nodes, inits, graph_inputs, graph_outputs, gnn_metadata, &
            max_nodes, max_inits)

       num_nodes = 0
       num_inits = 0
       num_inputs = 0
       num_outputs = 0
       num_gnn_meta = 0
    end if


    !--------------------------------------------------------------------------
    ! Collect graph content
    !--------------------------------------------------------------------------
    if(status_ .eq. ATHENA_ONNX_OK)then
       call collect_export_nodes( &
            network, ifmt, nodes, num_nodes, max_nodes, &
            inits, num_inits, max_inits, &
            gnn_metadata, num_gnn_meta, status_, errmsg_)
    end if


    !--------------------------------------------------------------------------
    ! Pre-write conservative estimate: base64 expansion of 4-byte parameters
    ! plus per-layer JSON overhead. This is a size estimate only and is
    ! printed before the destination file is opened.
    !--------------------------------------------------------------------------
    if(status_ .eq. ATHENA_ONNX_OK)then
       num_params = network%get_num_params()
       num_layers = 0
       if(allocated(network%model)) num_layers = size(network%model, dim=1)
       estimated_bytes = (16_int64 * int(num_params, int64) + 2_int64) / &
            3_int64 + 1024_int64 * int(num_layers, int64) + 1024_int64
       if(verbose_ .gt. 0)then
          write(*,'("Expected model file size: ",I0, &
               &" bytes (estimate)")') estimated_bytes
       end if
    end if


    !--------------------------------------------------------------------------
    ! Build graph boundaries and write the JSON model
    !--------------------------------------------------------------------------
    if(status_ .eq. ATHENA_ONNX_OK)then
       call build_graph_inputs( &
            network, ifmt, graph_inputs, num_inputs)
       call build_graph_outputs( &
            network, ifmt, graph_outputs, num_outputs)
       call write_onnx_json_file( &
            file, ifmt, nodes, num_nodes, inits, num_inits, &
            graph_inputs, num_inputs, graph_outputs, num_outputs, &
            gnn_metadata, num_gnn_meta, status_, errmsg_)
    end if

    if(present(status)) status = status_
    if(present(errmsg)) errmsg = trim(errmsg_)

  end subroutine write_onnx
!###############################################################################


!###############################################################################
  function resolve_onnx_export_format(format, status, errmsg) result(ifmt)
    !! Resolve the ONNX export format into the internal integer selector.
    implicit none

    ! Arguments
    class(*), optional, intent(in) :: format
    !! Export format as a string name or integer selector
    integer, intent(out) :: status
    !! Resolved status
    character(*), intent(out) :: errmsg
    !! Error message

    integer :: ifmt
    !! Integer selector for the export format (1=athena_abstract, 2=onnx_expanded)

    ! Local variables
    character(32) :: format_name
    !! Normalised string representation of the requested export format

    status = ATHENA_ONNX_OK
    errmsg = ''
    ifmt = 1

    if(present(format))then
       select type(format)
       type is(character(*))
          format_name = to_lower(trim(adjustl(format)))
          select case(trim(format_name))
          case('athena_abstract')
             ifmt = 1
          case('onnx_expanded')
             ifmt = 2
          case default
             status = ATHENA_ONNX_INVALID
             errmsg = 'write_onnx: unrecognised export format: ' // &
                  trim(format_name)
             ifmt = 0
             return
          end select
       type is(integer)
          ifmt = format
       class default
          status = ATHENA_ONNX_INVALID
          errmsg = 'write_onnx: unrecognised export format type'
          ifmt = 0
          return
       end select
    end if

    select case(ifmt)
    case(1, 2)
       continue
    case default
       status = ATHENA_ONNX_INVALID
       write(errmsg, '("write_onnx: unrecognised export format selector: ",I0)') ifmt
       ifmt = 0
    end select

  end function resolve_onnx_export_format
!###############################################################################


!###############################################################################
  subroutine initialise_export_storage( &
       network, nodes, inits, graph_inputs, graph_outputs, gnn_metadata, &
       max_nodes, max_inits)
    !! Allocate the working arrays used during ONNX export.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    type(onnx_node_type), allocatable, intent(out) :: nodes(:)
    !! Exported node storage
    type(onnx_initialiser_type), allocatable, intent(out) :: inits(:)
    !! Exported initialiser storage
    type(onnx_tensor_type), allocatable, intent(out) :: graph_inputs(:)
    !! Exported graph input storage
    type(onnx_tensor_type), allocatable, intent(out) :: graph_outputs(:)
    !! Exported graph output storage
    character(4096), allocatable, intent(out) :: gnn_metadata(:)
    !! Metadata storage for GNN layers
    integer, intent(out) :: max_nodes, max_inits
    !! Pre-allocation sizes

    max_nodes = network%auto_graph%num_vertices * 60
    max_inits = network%auto_graph%num_vertices * 30

    allocate(nodes(max_nodes))
    allocate(inits(max_inits))
    allocate(graph_inputs(network%auto_graph%num_vertices * 5))
    allocate(graph_outputs(network%auto_graph%num_vertices * 3))
    allocate(gnn_metadata(network%auto_graph%num_vertices))

  end subroutine initialise_export_storage
!###############################################################################


!###############################################################################
  subroutine collect_export_nodes( &
       network, ifmt, nodes, num_nodes, max_nodes, &
       inits, num_inits, max_inits, &
       gnn_metadata, num_gnn_meta, status, errmsg)
    !! Build the ONNX nodes, initialisers and GNN metadata.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    integer, intent(in) :: ifmt
    !! Export format selector
    type(onnx_node_type), intent(inout) :: nodes(:)
    !! Exported ONNX nodes
    integer, intent(inout) :: num_nodes, max_nodes
    !! Node counter and allocation limit
    type(onnx_initialiser_type), intent(inout) :: inits(:)
    !! Exported ONNX initialisers
    integer, intent(inout) :: num_inits, max_inits
    !! Initialiser counter and allocation limit
    character(4096), intent(inout) :: gnn_metadata(:)
    !! Exported GNN metadata entries
    integer, intent(inout) :: num_gnn_meta
    !! Number of metadata entries
    integer, intent(out) :: status
    !! Export status
    character(*), intent(out) :: errmsg
    !! Export error message

    ! Local variables
    integer :: i, ii, layer_id, layer_num, lid
    !! Loop index and layer identifier
    character(128) :: node_name, input_name
    !! Node name prefix and sequential input name
    character(128), allocatable :: input_names(:)
    !! Fully-qualified upstream tensor names
    logical :: is_last_layer
    !! Whether the current NOP is the last non-input layer

    status = ATHENA_ONNX_OK
    errmsg = ''

    if(ifmt .eq. 2)then
       layer_num = 0
       input_name = 'input'

       do i = 1, network%auto_graph%num_vertices
          layer_id = network%auto_graph%vertex(network%vertex_order(i))%id
          if(trim(network%model(layer_id)%layer%type) .eq. 'inpt') cycle

          if(trim(network%model(layer_id)%layer%type) .ne. 'nop')then
             status = ATHENA_ONNX_UNSUPPORTED
             errmsg = 'write_onnx: pytorch format supports NOP layers only'
             return
          end if

          layer_num = layer_num + 1
          write(node_name, '("layer",I0)') layer_num

          is_last_layer = .true.
          do ii = i + 1, network%auto_graph%num_vertices
             lid = network%auto_graph%vertex(network%vertex_order(ii))%id
             if(trim(network%model(lid)%layer%type) .ne. 'inpt')then
                is_last_layer = .false.
                exit
             end if
          end do

          call network%model(layer_id)%layer%emit_onnx_nodes( &
               trim(node_name), nodes, num_nodes, max_nodes, &
               inits, num_inits, max_inits, input_name=trim(input_name), &
               is_last_layer=is_last_layer, format=ifmt)

          call update_pytorch_prev_output( &
               network%model(layer_id)%layer, trim(node_name), &
               is_last_layer, input_name)
       end do

       return
    end if

    do i = 1, network%auto_graph%num_vertices
       layer_id = network%auto_graph%vertex(network%vertex_order(i))%id
       write(node_name, '("node_",I0)') network%model(layer_id)%layer%id

       select case(trim(network%model(layer_id)%layer%type))
       case('inpt')
          cycle
       case('msgp')
          call emit_gnn_input_renames( &
               network, layer_id, i, nodes, num_nodes)
          call network%model(layer_id)%layer%emit_onnx_nodes( &
               trim(node_name), nodes, num_nodes, max_nodes, &
               inits, num_inits, max_inits)
          call build_gnn_metadata( &
               network%model(layer_id)%layer, trim(node_name), &
               gnn_metadata, num_gnn_meta)
       case('nop')
          call emit_standard_node_json( &
               network, layer_id, i, nodes, num_nodes, max_nodes, &
               inits, num_inits, max_inits, status, errmsg)
          if(status .ne. ATHENA_ONNX_OK) return
          call emit_nop_metadata( &
               network%model(layer_id)%layer, trim(node_name), &
               gnn_metadata, num_gnn_meta)
       case('drop')
          if(index(trim(network%model(layer_id)%layer%name), &
               'dropblock') .eq. 1)then
             call build_upstream_input_names( &
                  network, layer_id, i, input_names)
             call network%model(layer_id)%layer%export_onnx_layer( &
                  trim(node_name), input_names, &
                  nodes, num_nodes, max_nodes, &
                  inits, num_inits, max_inits, &
                  status=status, errmsg=errmsg, format=ifmt)
             if(status .ne. ATHENA_ONNX_OK) return
             call emit_nop_metadata( &
                  network%model(layer_id)%layer, trim(node_name), &
                  gnn_metadata, num_gnn_meta)
          else
             call emit_standard_node_json( &
                  network, layer_id, i, nodes, num_nodes, max_nodes, &
                  inits, num_inits, max_inits, status, errmsg)
             if(status .ne. ATHENA_ONNX_OK) return
          end if
       case('full', 'conv', 'pool', 'actv', 'flat', 'batc')
          call emit_standard_node_json( &
               network, layer_id, i, nodes, num_nodes, max_nodes, &
               inits, num_inits, max_inits, status, errmsg)
          if(status .ne. ATHENA_ONNX_OK) return
       case default
          call build_upstream_input_names( &
               network, layer_id, i, input_names)
          call network%model(layer_id)%layer%export_onnx_layer( &
               trim(node_name), input_names, &
               nodes, num_nodes, max_nodes, &
               inits, num_inits, max_inits, &
               status=status, errmsg=errmsg, format=ifmt)
          if(status .ne. ATHENA_ONNX_OK) return
       end select
    end do

  end subroutine collect_export_nodes
!###############################################################################


!###############################################################################
  subroutine update_pytorch_prev_output(layer, prefix, is_last_layer, output)
    !! Resolve the downstream tensor name after emitting one PyTorch-format NOP.
    implicit none

    class(base_layer_type), intent(in) :: layer
    character(*), intent(in) :: prefix
    logical, intent(in) :: is_last_layer
    character(128), intent(inout) :: output

    if(is_last_layer)then
       output = 'output'
       return
    end if

    select type(layer)
    class is(learnable_layer_type)
       if(allocated(layer%activation))then
          if(.not. layer%activation%is_none)then
             write(output, '("/",A,"/Relu_output_0")') trim(prefix)
             return
          end if
       end if
       write(output, '("/",A,"/Transpose_1_output_0")') trim(prefix)
    class default
       write(output, '("/",A,"/Transpose_1_output_0")') trim(prefix)
    end select

  end subroutine update_pytorch_prev_output
!###############################################################################


!###############################################################################
  subroutine build_graph_inputs(network, ifmt, graph_inputs, num_inputs)
    !! Build the ONNX graph input tensor specifications.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    integer, intent(in) :: ifmt
    !! Export format selector
    type(onnx_tensor_type), intent(inout) :: graph_inputs(:)
    !! Graph input tensor specifications
    integer, intent(inout) :: num_inputs
    !! Number of graph inputs

    ! Local variables
    integer :: i, j, layer_id
    !! Loop indices and current layer identifier

    if(ifmt .eq. 2)then
       do i = 1, network%auto_graph%num_vertices
          layer_id = network%auto_graph%vertex(network%vertex_order(i))%id
          if(trim(network%model(layer_id)%layer%type) .ne. 'inpt') cycle
          num_inputs = 1
          graph_inputs(1)%name = 'input'
          graph_inputs(1)%elem_type = 1
          allocate(graph_inputs(1)%dims(2))
          graph_inputs(1)%dims = [ &
               1, network%model(layer_id)%layer%input_shape(1)]
          return
       end do
       return
    end if

    do i = 1, size(network%root_vertices, dim=1)
       layer_id = network%auto_graph%vertex(network%root_vertices(i))%id

       if(network%model(layer_id)%layer%use_graph_output)then
          num_inputs = num_inputs + 1
          write(graph_inputs(num_inputs)%name, '("input_",I0,"_vertex")') &
               network%model(layer_id)%layer%id
          graph_inputs(num_inputs)%elem_type = 1
          allocate(graph_inputs(num_inputs)%dims(2))
          allocate(graph_inputs(num_inputs)%dim_params(2))
          graph_inputs(num_inputs)%dim_params(1) = 'num_nodes'
          graph_inputs(num_inputs)%dims(1) = -1
          graph_inputs(num_inputs)%dim_params(2) = ''
          graph_inputs(num_inputs)%dims(2) = &
               network%model(layer_id)%layer%input_shape(1)

          if(network%model(layer_id)%layer%input_shape(2) .gt. 0)then
             num_inputs = num_inputs + 1
             write(graph_inputs(num_inputs)%name, '("input_",I0,"_edge")') &
                  network%model(layer_id)%layer%id
             graph_inputs(num_inputs)%elem_type = 1
             allocate(graph_inputs(num_inputs)%dims(2))
             allocate(graph_inputs(num_inputs)%dim_params(2))
             graph_inputs(num_inputs)%dim_params(1) = 'num_edges'
             graph_inputs(num_inputs)%dims(1) = -1
             graph_inputs(num_inputs)%dim_params(2) = ''
             graph_inputs(num_inputs)%dims(2) = &
                  network%model(layer_id)%layer%input_shape(2)
          end if

          num_inputs = num_inputs + 1
          write(graph_inputs(num_inputs)%name, &
               '("input_",I0,"_edge_index")') &
          network%model(layer_id)%layer%id
          graph_inputs(num_inputs)%elem_type = 7
          allocate(graph_inputs(num_inputs)%dims(2))
          allocate(graph_inputs(num_inputs)%dim_params(2))
          graph_inputs(num_inputs)%dim_params(1) = ''
          graph_inputs(num_inputs)%dims(1) = 3
          graph_inputs(num_inputs)%dim_params(2) = 'num_csr_entries'
          graph_inputs(num_inputs)%dims(2) = -1

          num_inputs = num_inputs + 1
          write(graph_inputs(num_inputs)%name, '("input_",I0,"_degree")') &
               network%model(layer_id)%layer%id
          graph_inputs(num_inputs)%elem_type = 7
          allocate(graph_inputs(num_inputs)%dims(1))
          allocate(graph_inputs(num_inputs)%dim_params(1))
          graph_inputs(num_inputs)%dim_params(1) = 'num_nodes'
          graph_inputs(num_inputs)%dims(1) = -1
       else
          num_inputs = num_inputs + 1
          write(graph_inputs(num_inputs)%name, '("input_",I0)') &
               network%model(layer_id)%layer%id
          graph_inputs(num_inputs)%elem_type = 1
          allocate(graph_inputs(num_inputs)%dims( &
               size(network%model(layer_id)%layer%input_shape) + 1))
          allocate(graph_inputs(num_inputs)%dim_params( &
               size(network%model(layer_id)%layer%input_shape) + 1))
          graph_inputs(num_inputs)%dim_params(1) = 'batch_size'
          graph_inputs(num_inputs)%dims(1) = -1

          do j = 1, size(network%model(layer_id)%layer%input_shape)
             graph_inputs(num_inputs)%dim_params(j+1) = ''
             graph_inputs(num_inputs)%dims(j+1) = &
                  network%model(layer_id)%layer%input_shape(j)
          end do
       end if
    end do

  end subroutine build_graph_inputs
!###############################################################################


!###############################################################################
  subroutine build_graph_outputs(network, ifmt, graph_outputs, num_outputs)
    !! Build the ONNX graph output tensor specifications.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    integer, intent(in) :: ifmt
    !! Export format selector
    type(onnx_tensor_type), intent(inout) :: graph_outputs(:)
    !! Graph output tensor specifications
    integer, intent(inout) :: num_outputs
    !! Number of graph outputs

    ! Local variables
    integer :: i, j, layer_id
    !! Loop indices and current layer identifier
    character(:), allocatable :: suffix
    !! Optional activation suffix for output names

    if(ifmt .eq. 2)then
       layer_id = 0
       do i = 1, network%auto_graph%num_vertices
          j = network%vertex_order(i)
          if(all(network%leaf_vertices(:) .ne. j)) cycle
          layer_id = network%auto_graph%vertex(j)%id
          exit
       end do

       if(layer_id .eq. 0) return

       num_outputs = 1
       graph_outputs(1)%name = 'output'
       graph_outputs(1)%elem_type = 1
       if(allocated(graph_outputs(1)%dims)) deallocate(graph_outputs(1)%dims)
       if(allocated(graph_outputs(1)%dim_params))then
          deallocate(graph_outputs(1)%dim_params)
       end if
       allocate(graph_outputs(1)%dims(2))
       allocate(graph_outputs(1)%dim_params(2))
       graph_outputs(1)%dim_params(1) = 'batch_size'
       graph_outputs(1)%dims(1) = -1
       graph_outputs(1)%dim_params(2) = ''
       graph_outputs(1)%dims(2) = network%model(layer_id)%layer%output_shape(1)
       return
    end if

    do i = 1, size(network%leaf_vertices, dim=1)
       layer_id = network%auto_graph%vertex(network%leaf_vertices(i))%id
       suffix = ''

       select type(layer => network%model(layer_id)%layer)
       class is(learnable_layer_type)
          if(allocated(layer%activation))then
             if(.not. layer%activation%is_none)then
                suffix = '_' // trim(adjustl(layer%activation%name))
             end if
          end if
       end select

       num_outputs = num_outputs + 1
       write(graph_outputs(num_outputs)%name, '("node_",I0,A,"_output")') &
            network%model(layer_id)%layer%id, trim(adjustl(suffix))
       graph_outputs(num_outputs)%elem_type = 1
       allocate(graph_outputs(num_outputs)%dims( &
            size(network%model(layer_id)%layer%output_shape) + 1))
       allocate(graph_outputs(num_outputs)%dim_params( &
            size(network%model(layer_id)%layer%output_shape) + 1))
       graph_outputs(num_outputs)%dim_params(1) = 'batch_size'
       graph_outputs(num_outputs)%dims(1) = -1

       do j = 1, size(network%model(layer_id)%layer%output_shape)
          graph_outputs(num_outputs)%dim_params(j+1) = ''
          graph_outputs(num_outputs)%dims(j+1) = &
               network%model(layer_id)%layer%output_shape(j)
       end do
    end do

  end subroutine build_graph_outputs
!###############################################################################


!###############################################################################
  subroutine write_onnx_json_file( &
       file, ifmt, nodes, num_nodes, inits, num_inits, &
       graph_inputs, num_inputs, graph_outputs, num_outputs, &
       gnn_metadata, num_gnn_meta, status, errmsg)
    !! Write the collected export data to disk.
    use athena__onnx_utils, only: write_json_nodes, write_json_initialisers, &
         write_json_tensors
    implicit none

    ! Arguments
    character(*), intent(in) :: file
    !! Output file name
    integer, intent(in) :: ifmt
    !! Export format selector
    type(onnx_node_type), intent(in) :: nodes(:)
    !! Exported ONNX nodes
    integer, intent(in) :: num_nodes
    !! Number of exported nodes
    type(onnx_initialiser_type), intent(in) :: inits(:)
    !! Exported ONNX initialisers
    integer, intent(in) :: num_inits
    !! Number of exported initialisers
    type(onnx_tensor_type), intent(in) :: graph_inputs(:)
    !! Graph input tensor specifications
    integer, intent(in) :: num_inputs
    !! Number of graph inputs
    type(onnx_tensor_type), intent(in) :: graph_outputs(:)
    !! Graph output tensor specifications
    integer, intent(in) :: num_outputs
    !! Number of graph outputs
    character(4096), intent(in) :: gnn_metadata(:)
    !! GNN metadata strings
    integer, intent(in) :: num_gnn_meta
    !! Number of metadata entries
    integer, intent(out) :: status
    !! Export status
    character(*), intent(out) :: errmsg
    !! Export error message

    ! Local variables
    integer :: unit, i, stat, close_stat
    !! Output unit, loop index, and I/O status
    character(512) :: line
    !! Formatted output line
    logical :: opened
    !! Whether the output unit was opened

    status = ATHENA_ONNX_OK
    errmsg = ''
    opened = .false.

    open(newunit=unit, file=file, status='replace', iostat=stat)
    if(stat .ne. 0)then
       status = ATHENA_ONNX_IO_ERROR
       errmsg = 'write_onnx: could not open output file: '//trim(file)
       return
    end if
    opened = .true.

    call write_json_line(unit, '{', stat)
    if(stat .eq. 0)then
       if(ifmt .eq. 2)then
          call write_json_line(unit, '  "irVersion": "7",', stat)
          if(stat .eq. 0) call write_json_line( &
               unit, '  "producerName": "pytorch",', stat)
          if(stat .eq. 0) call write_json_line( &
               unit, '  "producerVersion": "2.7.1",', stat)
       else
          call write_json_line(unit, '  "irVersion": "8",', stat)
          if(stat .eq. 0) call write_json_line( &
               unit, '  "producerName": "athena",', stat)
          if(stat .eq. 0)then
             write(line, '(A,A,A)') '  "producerVersion": "', &
                  trim(athena__version__), '",'
             call write_json_line(unit, trim(line), stat)
          end if
       end if
    end if
    if(stat .eq. 0) call write_json_line(unit, '  "graph": {', stat)

    if(stat .eq. 0)then
       call write_json_nodes(unit, nodes, num_nodes)
       flush(unit, iostat=stat)
    end if
    if(stat .eq. 0) call write_json_line(unit, ',', stat)
    if(stat .eq. 0)then
       if(ifmt .eq. 2)then
          call write_json_line(unit, '    "name": "main_graph",', stat)
       else
          call write_json_line(unit, '    "name": "athena_network",', stat)
       end if
    end if
    if(stat .eq. 0)then
       call write_json_initialisers(unit, inits, num_inits)
       flush(unit, iostat=stat)
    end if
    if(stat .eq. 0) call write_json_line(unit, ',', stat)
    if(stat .eq. 0)then
       call write_json_tensors(unit, 'input', graph_inputs, num_inputs)
       flush(unit, iostat=stat)
    end if
    if(stat .eq. 0) call write_json_line(unit, ',', stat)
    if(stat .eq. 0)then
       call write_json_tensors(unit, 'output', graph_outputs, num_outputs)
       flush(unit, iostat=stat)
    end if

    if(stat .eq. 0)then
       if(ifmt .ne. 2 .and. num_gnn_meta .gt. 0)then
          call write_json_line(unit, ',', stat)
          if(stat .eq. 0) call write_json_line( &
               unit, '    "metadataProps": [', stat)
          do i = 1, num_gnn_meta
             if(stat .ne. 0) exit
             if(i .gt. 1) call write_json_line(unit, ',', stat)
             if(stat .eq. 0) call write_json_line( &
                  unit, trim(gnn_metadata(i)), stat)
          end do
          if(stat .eq. 0) call write_json_line(unit, '', stat)
          if(stat .eq. 0) call write_json_line(unit, '    ]', stat)
       end if
    end if

    if(stat .eq. 0) call write_json_line(unit, '  },', stat)
    if(stat .eq. 0) call write_json_line(unit, '  "opsetImport": [', stat)
    if(stat .eq. 0) call write_json_line(unit, '    {', stat)
    if(stat .eq. 0)then
       write(line,'("      ""version"": """,I0,"""")') onnx_opset_import
       call write_json_line(unit, trim(line), stat)
    end if
    if(stat .eq. 0) call write_json_line(unit, '    }', stat)
    if(stat .eq. 0) call write_json_line(unit, '  ]', stat)
    if(stat .eq. 0) call write_json_line(unit, '}', stat)

    if(stat .ne. 0 .and. opened)then
       close(unit, status='delete', iostat=close_stat)
       status = ATHENA_ONNX_IO_ERROR
       errmsg = 'write_onnx: failed writing output file: '//trim(file)
       return
    end if

    close(unit, iostat=stat)
    if(stat .ne. 0)then
       status = ATHENA_ONNX_IO_ERROR
       errmsg = 'write_onnx: failed closing output file: '//trim(file)
    end if

  end subroutine write_onnx_json_file
!###############################################################################


!###############################################################################
  subroutine write_json_line(unit, text, stat)
    !! Write one JSON line and return the I/O status.
    implicit none

    integer, intent(in) :: unit
    !! Output unit
    character(*), intent(in) :: text
    !! Text to write
    integer, intent(out) :: stat
    !! I/O status

    write(unit, '(A)', iostat=stat) text

  end subroutine write_json_line
!###############################################################################


!###############################################################################
  subroutine build_upstream_input_names( &
       network, layer_id, vertex_idx, input_names)
    !! Build the fully-qualified upstream tensor names for a layer.
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    integer, intent(in) :: layer_id, vertex_idx
    !! Layer identifier and vertex position
    character(128), allocatable, intent(out) :: input_names(:)
    !! Upstream tensor names

    ! Local variables
    integer :: e, k, source_vertex, input_layer_id, n_inputs
    !! Loop indices, source vertex, and source layer identifier
    character(128) :: input_name, suffix
    !! Temporary tensor name and activation suffix

    ! Match text network%print ordering: incoming edges are visited in the
    ! order they were added to the graph, not by source vertex index.
    n_inputs = 0
    do e = 1, network%auto_graph%num_edges
       if(-network%auto_graph%edge(e)%index(2) .eq. layer_id)then
          n_inputs = n_inputs + 1
       end if
    end do

    allocate(input_names(n_inputs))
    k = 0
    do e = 1, network%auto_graph%num_edges
       if(-network%auto_graph%edge(e)%index(2) .ne. layer_id) cycle

       source_vertex = network%auto_graph%edge(e)%index(1)
       input_layer_id = network%auto_graph%vertex(source_vertex)%id
       if(all(network%auto_graph%adjacency(:,source_vertex) .eq. 0))then
          write(input_name, '("input_",I0)') &
               network%model(input_layer_id)%layer%id
          suffix = ''
       else
          write(input_name, '("node_",I0)') &
               network%model(input_layer_id)%layer%id
          suffix = '_output'
          select type(prev => network%model(input_layer_id)%layer)
          class is(learnable_layer_type)
             if(allocated(prev%activation))then
                if(.not. prev%activation%is_none)then
                   suffix = '_' // trim(adjustl(prev%activation%name)) // &
                        '_output'
                end if
             end if
          end select
       end if

       k = k + 1
       write(input_names(k), '(A,A)') trim(adjustl(input_name)), &
            trim(suffix)
    end do

  end subroutine build_upstream_input_names
!###############################################################################


!###############################################################################
  subroutine emit_standard_node_json( &
       network, layer_id, vertex_idx, &
       nodes, num_nodes, max_nodes, &
       inits, num_inits, max_inits, status, errmsg)
    !! Emit ONNX node records for a standard, non-GNN layer.
    use athena__onnx_utils, only: emit_initialisers, build_attributes_json, &
         emit_activation_node
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    integer, intent(in) :: layer_id, vertex_idx
    !! Layer identifier and vertex position
    type(onnx_node_type), intent(inout) :: nodes(:)
    !! Exported ONNX nodes
    integer, intent(inout) :: num_nodes, max_nodes
    !! Node counter and allocation limit
    type(onnx_initialiser_type), intent(inout) :: inits(:)
    !! Exported ONNX initialisers
    integer, intent(inout) :: num_inits, max_inits
    !! Initialiser counter and allocation limit
    integer, intent(out) :: status
    !! Export status
    character(*), intent(out) :: errmsg
    !! Export error message

    ! Local variables
    character(128) :: node_name, layer_name
    !! Temporary strings used to build node names
    integer :: j, n_inputs
    !! Loop index and input count
    character(128), allocatable :: input_list(:), param_list(:)
    !! Input tensor names and learnable parameter names
    character(4096) :: attr_json
    !! Pre-formatted JSON attributes

    status = ATHENA_ONNX_OK
    errmsg = ''
    write(node_name, '("node_", I0)') network%model(layer_id)%layer%id

    select case(trim(network%model(layer_id)%layer%type))
    case('full')
       layer_name = 'Gemm'
    case('conv')
       layer_name = 'Conv'
    case('pool')
       layer_name = to_camel_case( &
            trim(adjustl(network%model(layer_id)%layer%subtype)) // '_' // &
            trim(adjustl(network%model(layer_id)%layer%type)), &
            capitalise_first_letter = .true.)
    case('actv')
       layer_name = to_camel_case( &
            trim(adjustl(network%model(layer_id)%layer%subtype)), &
            capitalise_first_letter = .true.)
    case('flat')
       layer_name = 'Flatten'
    case('batc')
       layer_name = 'BatchNormalization'
    case('drop')
       layer_name = 'Dropout'
    case('nop')
       layer_name = to_camel_case( &
            trim(adjustl(network%model(layer_id)%layer%name)), &
            capitalise_first_letter = .true.)
    case default
       status = ATHENA_ONNX_UNSUPPORTED
       errmsg = 'write_onnx: standard emitter cannot export layer type ''' // &
            trim(network%model(layer_id)%layer%type) // ''''
       return
    end select

    call build_upstream_input_names( &
         network, layer_id, vertex_idx, input_list)
    n_inputs = size(input_list)

    if(trim(network%model(layer_id)%layer%type) .eq. 'batc')then
       allocate(param_list(4))
       do j = 1, 4
          write(param_list(j), '(A,"_param",I0)') trim(node_name), j
       end do
       input_list = [ input_list, param_list ]
       deallocate(param_list)
       n_inputs = size(input_list)
    else
       select type(layer => network%model(layer_id)%layer)
       class is(learnable_layer_type)
          if(size(layer%params) .gt. 0)then
             allocate(param_list(size(layer%params)))
             do j = 1, size(layer%params)
                write(param_list(j), '(A,"_param",I0)') trim(node_name), j
             end do
             input_list = [ input_list, param_list ]
             deallocate(param_list)
             n_inputs = size(input_list)
          end if
       end select
    end if

    call build_attributes_json( &
         network%model(layer_id)%layer, trim(layer_name), attr_json)

    num_nodes = num_nodes + 1
    nodes(num_nodes)%name = trim(node_name)
    nodes(num_nodes)%op_type = trim(layer_name)
    allocate(nodes(num_nodes)%inputs(n_inputs))
    nodes(num_nodes)%inputs = input_list(1:n_inputs)
    allocate(nodes(num_nodes)%outputs(1))
    write(nodes(num_nodes)%outputs(1), '(A,"_output")') trim(node_name)
    nodes(num_nodes)%attributes_json = attr_json

    if(trim(network%model(layer_id)%layer%type) .eq. 'batc')then
       select type(layer => network%model(layer_id)%layer)
       class is(batch_layer_type)
          call emit_batchnorm_initialisers( &
               layer, trim(node_name), inits, num_inits, max_inits)
       end select
    else
       select type(layer => network%model(layer_id)%layer)
       class is(learnable_layer_type)
          call emit_initialisers(layer, trim(node_name), inits, num_inits, &
               max_inits)
          if(allocated(layer%activation))then
             if(.not. layer%activation%is_none)then
                call emit_activation_node( &
                     layer%activation%name, trim(node_name), '', &
                     nodes, num_nodes, max_nodes, &
                     activation=layer%activation)
             end if
          end if
       end select
    end if

    deallocate(input_list)

  end subroutine emit_standard_node_json
!###############################################################################


!###############################################################################
  subroutine emit_batchnorm_initialisers( &
       layer, prefix, inits, num_inits, max_inits)
    !! Emit the four ONNX BatchNormalization initialisers in ONNX order.
    implicit none

    ! Arguments
    class(batch_layer_type), intent(in) :: layer
    !! Batch normalisation layer
    character(*), intent(in) :: prefix
    !! Node name prefix
    type(onnx_initialiser_type), intent(inout), dimension(:) :: inits
    !! Initialiser accumulator
    integer, intent(inout) :: num_inits
    !! Current number of initialisers
    integer, intent(in) :: max_inits
    !! Maximum capacity

    ! Local variables
    integer :: i, n
    !! Initialiser index and channel count

    n = layer%num_channels
    do i = 1, 4
       num_inits = num_inits + 1
       write(inits(num_inits)%name, '(A,"_param",I0)') trim(prefix), i
       inits(num_inits)%data_type = 1
       allocate(inits(num_inits)%dims(1))
       inits(num_inits)%dims = [n]
       allocate(inits(num_inits)%data(n))
       select case(i)
       case(1) ! gamma
          inits(num_inits)%data = layer%params(1)%val(1:n,1)
       case(2) ! beta
          inits(num_inits)%data = layer%params(1)%val(n+1:2*n,1)
       case(3) ! moving mean
          if(allocated(layer%mean))then
             inits(num_inits)%data = layer%mean(1:n)
          else
             inits(num_inits)%data = 0._real32
          end if
       case(4) ! moving variance
          if(allocated(layer%variance))then
             inits(num_inits)%data = layer%variance(1:n)
          else
             inits(num_inits)%data = 1._real32
          end if
       end select
    end do

  end subroutine emit_batchnorm_initialisers
!###############################################################################


!###############################################################################
  subroutine emit_gnn_input_renames( &
       network, layer_id, vertex_idx, nodes, num_nodes)
    !! Emit Identity nodes that rename GNN inputs to the expected convention.
    use athena__onnx_utils, only: emit_node
    implicit none

    ! Arguments
    class(network_type), intent(in) :: network
    !! Instance of the network
    integer, intent(in) :: layer_id, vertex_idx
    !! Layer identifier and vertex position
    type(onnx_node_type), intent(inout) :: nodes(:)
    !! Exported ONNX nodes
    integer, intent(inout) :: num_nodes
    !! Number of exported nodes

    ! Local variables
    integer :: j, input_layer_id
    !! Loop index and source layer identifier
    character(128) :: prefix, vertex_in, edge_in, edge_index_in, degree_in
    !! Temporary tensor names
    character(:), allocatable :: suffix
    !! Optional activation suffix for chained vertex inputs

    write(prefix, '("node_",I0)') network%model(layer_id)%layer%id

    vertex_in = ''
    edge_in = ''
    edge_index_in = ''
    degree_in = ''

    do j = 1, network%auto_graph%num_vertices
       input_layer_id = network%auto_graph%vertex(j)%id
       if(network%auto_graph%adjacency( &
            j, network%vertex_order(vertex_idx)) .eq. 0) cycle

       if(all(network%auto_graph%adjacency(:,j) .eq. 0))then
          write(vertex_in, '("input_",I0,"_vertex")') &
               network%model(input_layer_id)%layer%id
          write(edge_in, '("input_",I0,"_edge")') &
               network%model(input_layer_id)%layer%id
          write(edge_index_in, '("input_",I0,"_edge_index")') &
               network%model(input_layer_id)%layer%id
          write(degree_in, '("input_",I0,"_degree")') &
               network%model(input_layer_id)%layer%id
       else
          suffix = '_output'
          select type(prev => network%model(input_layer_id)%layer)
          class is(learnable_layer_type)
             if(allocated(prev%activation))then
                if(.not. prev%activation%is_none)then
                   suffix = '_' // trim(adjustl(prev%activation%name)) // &
                        '_output'
                end if
             end if
          end select
          write(vertex_in, '("node_",I0,A)') &
               network%model(input_layer_id)%layer%id, suffix
       end if
    end do

    if(len_trim(vertex_in) .gt. 0)then
       call emit_node('Identity', trim(prefix)//'_rename_vertex', &
            trim(prefix)//'_vertex_in', '', nodes, num_nodes, &
            in1=trim(vertex_in))
    end if

    if(len_trim(edge_in) .gt. 0)then
       call emit_node('Identity', trim(prefix)//'_rename_edge', &
            trim(prefix)//'_edge_in', '', nodes, num_nodes, &
            in1=trim(edge_in))
    end if

    if(len_trim(edge_index_in) .gt. 0)then
       call emit_node('Identity', trim(prefix)//'_rename_edge_index', &
            trim(prefix)//'_edge_index_in', '', nodes, num_nodes, &
            in1=trim(edge_index_in))
    end if

    if(len_trim(degree_in) .gt. 0)then
       call emit_node('Identity', trim(prefix)//'_rename_degree', &
            trim(prefix)//'_degree_in', '', nodes, num_nodes, &
            in1=trim(degree_in))
    end if

  end subroutine emit_gnn_input_renames
!###############################################################################


!###############################################################################
  subroutine build_gnn_metadata(layer, prefix, metadata, num_meta)
    !! Build the metadata entry required to reconstruct a GNN layer.
    implicit none

    ! Arguments
    class(base_layer_type), intent(in) :: layer
    !! GNN layer instance
    character(*), intent(in) :: prefix
    !! Node prefix used for this exported layer
    character(4096), intent(inout) :: metadata(:)
    !! Metadata strings to append to
    integer, intent(inout) :: num_meta
    !! Number of metadata entries

    ! Local variables
    type(onnx_attribute_type), allocatable :: attrs(:)
    !! Layer attributes returned by polymorphic dispatch
    integer :: i
    !! Loop index
    character(2048) :: value_str
    !! Semicolon-separated metadata payload

    attrs = layer%get_attributes()
    if(.not.allocated(attrs) .or. size(attrs) .eq. 0) return

    value_str = 'subtype=' // trim(adjustl(layer%name))
    do i = 1, size(attrs)
       value_str = trim(value_str) // ';' // trim(attrs(i)%name) // '=' // &
            trim(adjustl(attrs(i)%val))
    end do

    num_meta = num_meta + 1
    write(metadata(num_meta), '(A)') &
         '      {"key": "athena_gnn_' // trim(prefix) // &
         '", "value": "' // trim(value_str) // '"}'

  end subroutine build_gnn_metadata
!###############################################################################


!###############################################################################


end submodule athena__onnx_write_submodule
