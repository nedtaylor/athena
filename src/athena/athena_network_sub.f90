submodule(athena__network) athena__network_submodule
  !! Submodule containing implementations for the network module
#ifdef _OPENMP
  use omp_lib
#endif
  use iso_c_binding, only: c_loc, c_associated
  use coreutils, only: stop_program, to_string
  use athena__tools_infile, only: parse_operator_string
  use athena__base_layer, only: merge_layer_type
#if defined(GFORTRAN)
  use athena__container_layer, only: container_reduction
#endif

  ! Layer types
  use athena__flatten_layer, only: flatten_layer_type
  use athena__add_layer, only: add_layer_type
  use athena__concat_layer, only: concat_layer_type
  use athena__input_layer,   only: input_layer_type
  use athena__block_layer, only: block_layer_type

! #ifdef _OPENMP
!   !$omp declare reduction( &
!   !$omp& network_reduction : network_type:omp_out%network_reduction(omp_in)) &
!   !$omp& initialiser(omp_priv = omp_orig)
! #endif

contains

!###############################################################################
  module subroutine network_reduction(this, source)
    !! Procedure to add two networks together
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    type(network_type), intent(in) :: source
    !! Instance of network to be added to this

    ! Local variables
    integer :: i
    !! Loop index

    this%metrics(1)%val = this%metrics(1)%val + source%metrics(1)%val
    this%metrics(2)%val = this%metrics(2)%val + source%metrics(2)%val
    if(.not.allocated(this%model).or..not.allocated(source%model))then
       call stop_program("network reduce: unallocated model")
       return
    end if
    if(size(this%model).ne.size(source%model))then
       call stop_program("network reduce: incompatible model sizes")
       return
    end if
    do i=1,size(this%model)
       select type(layer_this => this%model(i)%layer)
       class is(block_layer_type)
          select type(layer_source => source%model(i)%layer)
          class is(block_layer_type)
             call layer_this%reduce(layer_source)
          class default
             call stop_program( &
                  "network reduce: block and non-block layers are incompatible" &
             )
             return
          end select
       class is(learnable_layer_type)
          select type(layer_source => source%model(i)%layer)
          class is(block_layer_type)
             call stop_program( &
                  "network reduce: block and non-block layers are incompatible" &
             )
             return
          class is(learnable_layer_type)
             call layer_this%reduce(layer_source)
          end select
       end select
    end do

  end subroutine network_reduction
!###############################################################################


!###############################################################################
  module subroutine network_copy(this, source)
    !! Procedure to copy a network
    implicit none

    ! Arguments
    class(network_type), intent(inout), target :: this
    !! Instance of network
    type(network_type), intent(in), target :: source
    !! Instance of network to be copied

    ! Local variables
    integer :: i
    !! Loop index
    class(network_type), pointer :: this_ptr
    !! Non-polymorphic handle used for the self-copy identity check
    type(network_type), pointer :: this_concrete
    !! Concrete pointer to the destination network

    ! Best-effort self-copy guard. There is no portable identity test for
    ! allocatable layers, so compare the addresses of the network objects
    ! themselves. `call net%copy(net)` aliases the same object and would
    ! otherwise release the network's runtime data and parameters before
    ! cloning from itself.
    this_ptr => this
    select type(this_ptr)
    type is(network_type)
       this_concrete => this_ptr
       if(c_associated(c_loc(this_concrete), c_loc(source))) return
    end select

    call release_runtime_data(this)
    if(this%owns_params) call release_owned_params(this)
    if(allocated(this%model)) deallocate(this%model)
    if(allocated(source%model))then
       allocate(this%model(size(source%model, dim=1)))
       do i = 1, size(source%model, dim=1)
          call clone_layer(this%model(i)%layer, source%model(i)%layer)
       end do
       this%owns_params = .true.
    else
       this%owns_params = .false.
    end if

    if(allocated(this%name)) deallocate(this%name)
    if(allocated(source%name)) then
       allocate(this%name, source=source%name)
    end if
    this%accuracy_val = source%accuracy_val
    this%loss_val = source%loss_val
    this%batch_size = source%batch_size
    this%epoch = source%epoch
    this%num_layers = source%num_layers
    this%num_outputs = source%num_outputs
    this%num_params = source%num_params
    this%compiled = source%compiled
    this%use_graph_input = source%use_graph_input
    this%use_graph_output = source%use_graph_output
    this%metrics = source%metrics
    this%optimiser = source%optimiser
    this%loss = source%loss
    this%loss_method = source%loss_method
    this%accuracy_method = source%accuracy_method
    this%get_accuracy => source%get_accuracy
    this%auto_graph = source%auto_graph
    this%vertex_order = source%vertex_order
    this%root_vertices = source%root_vertices
    this%leaf_vertices = source%leaf_vertices

    this%fwd_layer_id = source%fwd_layer_id
    this%fwd_num_inputs = source%fwd_num_inputs
    this%fwd_parent_id = source%fwd_parent_id
    this%fwd_layer_type = source%fwd_layer_type
    this%param_num_segments = source%param_num_segments
    ! Rebuild the segment layout so the cached layer pointers refer to the
    ! cloned layers rather than the source network's layers.
    if(allocated(source%param_segments))then
       call this%set_param_segments()
    else if(allocated(this%param_segments))then
       deallocate(this%param_segments)
    end if

  contains

    recursive subroutine clone_layer(dst, src)
      !! Clone one layer, recursing through blocks
      class(base_layer_type), allocatable, intent(inout) :: dst
      !! Destination layer
      class(base_layer_type), intent(in) :: src
      !! Source layer

      integer :: l, p
      type(array_type), pointer :: cloned => null()

      if(allocated(dst)) deallocate(dst)
      allocate(dst, source=src)

      select type(d => dst)
      class is(block_layer_type)
         select type(s => src)
         class is(block_layer_type)
            if(allocated(d%layers))then
               if(.not.allocated(s%layers))then
                  call stop_program( &
                       "network copy: block source has no layer list" &
                  )
                  return
               end if
               if(size(d%layers).ne.size(s%layers))then
                  call stop_program("network copy: block layout mismatch")
                  return
               end if
               do l = 1, size(d%layers)
                  call clone_layer(d%layers(l)%layer, s%layers(l)%layer)
               end do
            end if
         end select
      class is(learnable_layer_type)
         select type(dl => dst)
         class is(learnable_layer_type)
            if(allocated(dl%params))then
               do p = 1, size(dl%params)
                  if(.not.dl%params(p)%allocated) cycle
                  if(allocated(dl%params(p)%shape))then
                     cloned => dl%params(p)%create_result( &
                          array_shape=[dl%params(p)%shape, &
                               size(dl%params(p)%val,2)] &
                     )
                  else
                     cloned => dl%params(p)%create_result( &
                          array_shape=[size(dl%params(p)%val,1), &
                               size(dl%params(p)%val,2)] &
                     )
                  end if
                  cloned%val = dl%params(p)%val
                  cloned%temporary_flag = dl%params(p)%temporary_flag
                  cloned%sample_dependent_flag = &
                       dl%params(p)%sample_dependent_flag
                  cloned%rank = dl%params(p)%rank
                  cloned%size = dl%params(p)%size
                  if(allocated(dl%params(p)%shape)) &
                       cloned%shape = dl%params(p)%shape
                  call cloned%set_requires_grad(dl%params(p)%requires_grad)
                  call dl%params(p)%assign_shallow(cloned)
               end do
            end if
         end select
      end select

    end subroutine clone_layer

  end subroutine network_copy
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module subroutine build_vertex_order(this)
    !! Generate the order of the layers in the network
    !!
    !! This module contains the subroutine to generate the order of the layers
    !! in the network. The order is generated by depth first search (DFS) on the
    !! graph of the network.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: i, order_index
    !! Loop index
    logical, dimension(this%auto_graph%num_vertices) :: visited
    !! Array to store whether a vertex has been

    visited = .false.
    if(allocated(this%vertex_order)) deallocate(this%vertex_order)
    allocate(this%vertex_order(this%auto_graph%num_vertices), source=0)

    order_index = 0
    do i = this%auto_graph%num_vertices, 1, -1
       if(.not.visited(i)) call this%dfs( &
            i, visited, this%vertex_order, order_index &
       )
    end do

  end subroutine build_vertex_order
!###############################################################################


!###############################################################################
  recursive module subroutine dfs( &
       this, vertex_index, visited, order, order_index &
  )
    !! Depth first search algorithm
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    integer, intent(in) :: vertex_index
    !! Index of the vertex to start the search from
    logical, dimension(this%auto_graph%num_vertices), intent(inout) :: visited
    !! Array to store whether a vertex has been visited
    integer, dimension(this%auto_graph%num_vertices), intent(inout) :: order
    !! Array to store the order of the vertices
    integer, intent(inout) :: order_index
    !! Index of the current vertex in the order array

    ! Local variables
    integer :: i
    !! Loop index

    visited(vertex_index) = .true.
    do i = 1, this%auto_graph%num_vertices, 1
       if(this%auto_graph%adjacency(i,vertex_index).ne.0)then
          if(.not.visited(i)) call this%dfs(i, visited, order, order_index)
       end if
    end do
    order_index = order_index + 1
    order(order_index) = vertex_index

  end subroutine dfs
!###############################################################################


!###############################################################################
  module subroutine build_root_vertices(this)
    !! Calculate the root vertices of the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: i
    !! Loop index

    if(allocated(this%root_vertices)) deallocate(this%root_vertices)
    allocate(this%root_vertices(0))
    ! from = 1
    do i = 1, this%auto_graph%num_vertices
       if(all(this%auto_graph%adjacency(:,i).eq.0))then
          this%root_vertices = [this%root_vertices, i]
          ! to = from + this%model(i)layer%num_input_data - 1
          ! this%root_bounds = [ this%root_bounds, reshape([from,to], [2,1]) ]
          ! from = to + 1
       end if
    end do
  end subroutine build_root_vertices
!###############################################################################


!###############################################################################
  module subroutine build_leaf_vertices(this)
    !! Calculate the output vertices of the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: i
    !! Loop index

    if(allocated(this%leaf_vertices)) deallocate(this%leaf_vertices)
    allocate(this%leaf_vertices(0))
    do i = 1, this%auto_graph%num_vertices
       if(all(this%auto_graph%adjacency(i,:).eq.0))then
          this%leaf_vertices = [this%leaf_vertices, i]
       end if
    end do
  end subroutine build_leaf_vertices
!###############################################################################


!###############################################################################
  pure module function leaf_layer_id(this, index) result(layer_id)
    !! Resolve a leaf position to its stable layer ID
    implicit none
    class(network_type), intent(in) :: this
    integer, intent(in) :: index
    integer :: layer_id

    layer_id = this%auto_graph%vertex(this%leaf_vertices(index))%id

  end function leaf_layer_id
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module subroutine add_layer(this, layer, input_list, output_list, operator)
    !! Add a base layer to the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(base_layer_type), intent(in) :: layer
    !! Layer to add to the network
    integer, dimension(:), optional, intent(in) :: input_list
    !! List of input layers
    integer, dimension(:), optional, intent(in) :: output_list
    !! List of output layers
    class(*), optional, intent(in) :: operator
    !! Operator to use to connect the layers

    ! Local variables
    integer :: i, vertex_index, future_vertices
    !! Loop index and vertex counts
    integer :: operator_
    !! Operator to use to connect the layers
    character(256) :: err_msg
    !! Error message
    integer, dimension(2) :: vertex_indices
    !! Indices of the vertices to connect
    type(container_layer_type), allocatable, dimension(:) :: model
    !! Model to add the layer to

    if(this%compiled)then
       call stop_program( &
            "network add: cannot add layers after the network has been compiled" &
       )
       return
    end if

    ! Parse and validate the operator before mutating any state.
    operator_ = 1
    if(present(operator))then
       select type(operator)
       type is(integer)
          operator_ = operator
       type is(character(*))
          operator_ = parse_operator_string(operator)
       end select
    end if
    if(operator_.gt.2.or.operator_.lt.1)then
       call stop_program("invalid operator")
       return
    end if

    future_vertices = this%auto_graph%num_vertices + 1

    ! Validate all incoming and outgoing IDs before mutating the model/graph.
    if(present(input_list))then
       do i = 1, size(input_list)
          if(input_list(i).eq.0) cycle
          if(input_list(i).gt.0)then
             vertex_index = 0
             if(allocated(this%auto_graph%vertex))then
                vertex_index = findloc( &
                     [this%auto_graph%vertex(:)%id], input_list(i), 1 &
                )
             end if
             if(vertex_index.eq.0)then
                write(err_msg,'("input vertex id ",I0," does not exist")') &
                     input_list(i)
                call stop_program(err_msg)
                return
             end if
          else
             if(input_list(i).lt.1-future_vertices .or. input_list(i).gt.-1)then
                write(err_msg, &
                     '("input vertex index ",I0," out of range (",I0,":",I0,")")' &
                ) input_list(i), 1-future_vertices, future_vertices-1
                call stop_program(err_msg)
                return
             end if
          end if
       end do
    end if
    if(present(output_list))then
       do i = 1, size(output_list)
          if(output_list(i).le.0)then
             write(err_msg,'("output vertex id ",I0," is not valid")') &
                  output_list(i)
             call stop_program(err_msg)
             return
          end if
          vertex_index = 0
          if(allocated(this%auto_graph%vertex))then
             vertex_index = findloc( &
                  [this%auto_graph%vertex(:)%id], output_list(i), 1 &
             )
          end if
          if(vertex_index.eq.0)then
             write(err_msg,'("output vertex id ",I0," does not exist")') &
                  output_list(i)
             call stop_program(err_msg)
             return
          end if
       end do
    end if

    if(.not.allocated(this%model))then
       allocate(this%model(1))
       this%num_layers = 1
    else
       allocate(model(size(this%model,dim=1)+1))
       do i = 1, size(this%model,dim=1)
          if(allocated(this%model(i)%layer))then
             call move_alloc(this%model(i)%layer, model(i)%layer)
          end if
       end do
       call move_alloc(model, this%model)
       this%num_layers = this%num_layers + 1
    end if
    allocate(this%model(size(this%model,dim=1))%layer, source=layer)
    this%model(size(this%model,dim=1))%layer%id = this%num_layers

    ! edge_index(1) = index of the previous layer
    ! abs(edge_index(2)) = index of the current layer
    ! the -ve sign of edge_index(2) indicates that the edge goes from the
    !   previous layer to the current layer
    !   i.e. forward pass flows from positive to negative
    ! adjacency(i,:) is all of the layers that i feeds forward to
    ! adjacency(:,i) is all of the layers that feed forward to i
    !   (i.e. the backward pass)
    this%auto_graph%directed = .true.
    call this%auto_graph%add_vertex( &
         feature=[1._real32], id=this%num_layers, update_adjacency=.true. &
    )
    if(present(input_list))then
       do i = 1, size(input_list), 1
          if(input_list(i).eq.0)then
             vertex_index = 0
          elseif( &
               input_list(i).le.-this%auto_graph%num_vertices .or. &
               input_list(i).gt.this%auto_graph%num_vertices &
          )then
             write(err_msg, &
                  '("input vertex index ",I0," out of range (",I0,":",I0,")")' &
             ) &
                  input_list(i), &
                  -this%auto_graph%num_vertices +1, &
                  this%auto_graph%num_vertices
             call stop_program(err_msg)
             return
          elseif(input_list(i).lt.0)then
             vertex_index = this%auto_graph%num_vertices + input_list(i)
          else
             vertex_index = findloc( &
                  [this%auto_graph%vertex(:)%id], &
                  input_list(i), 1 &
             )
             if(vertex_index.eq.0)then
                write(err_msg,'("input vertex id ",I0," does not exist")') &
                     input_list(i)
                call stop_program(err_msg)
                return
             end if
          end if
          vertex_indices = [ vertex_index, -this%auto_graph%num_vertices ]
          call this%auto_graph%add_edge( &
               index = vertex_indices, &
               feature = [ 1._real32 ], &
               id = operator_, &
               update_adjacency = .true. &
          )
       end do
    elseif(trim(layer%type).ne."inpt".and.this%auto_graph%num_vertices.gt.1)then
       vertex_indices = [ &
            this%auto_graph%num_vertices - 1, &
            -this%auto_graph%num_vertices &
       ]
       call this%auto_graph%add_edge( &
            index = vertex_indices, &
            feature = [ 1._real32 ], &
            id = operator_, &
            update_adjacency = .true. &
       )
    end if

    if(present(output_list))then
       do i = 1, size(output_list), 1
          if(output_list(i).le.0)then
             write(err_msg,'("output vertex index ",I0," is not valid")') &
                  output_list(i)
             call stop_program(err_msg)
             return
          end if
          vertex_index = findloc( &
               [this%auto_graph%vertex(:)%id], &
               output_list(i), 1 &
          )
          if(vertex_index.eq.0)then
             write(err_msg,'("output vertex id ",I0," does not exist")') &
                  output_list(i)
             call stop_program(err_msg)
             return
          end if
          vertex_indices = [ this%auto_graph%num_vertices, -vertex_index ]
          call this%auto_graph%add_edge( &
               index = vertex_indices, &
               feature = [ 1._real32 ], &
               id = operator_, &
               update_adjacency = .true. &
          )
       end do
    end if

  end subroutine add_layer
!###############################################################################


!###############################################################################
  module subroutine add_container( &
       this, container, input_list, output_list, operator &
  )
    !! Add a container layer to the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    type(container_layer_type), intent(in) :: container
    !! Container layer to add
    integer, dimension(:), optional, intent(in) :: input_list
    !! List of input layers
    integer, dimension(:), optional, intent(in) :: output_list
    !! List of output layers
    class(*), optional, intent(in) :: operator
    !! Operator to use to connect the layers

    if(.not.allocated(container%layer))then
       call stop_program("network add_container: container layer is not allocated")
       return
    end if

    call this%add_layer( &
         container%layer, input_list=input_list, &
         output_list=output_list, operator=operator &
    )

  end subroutine add_container
!###############################################################################


!###############################################################################
  module function network_setup( &
       layers, optimiser, loss_method, accuracy_method, &
       metrics, batch_size &
  ) result(network)
    !! Setup the network
    implicit none

    ! Arguments
    type(container_layer_type), dimension(:), intent(in) :: layers
    !! Layers to add to the network
    class(base_optimiser_type), optional, intent(in) :: optimiser
    !! Optimiser to use for training
    class(*), optional, intent(in) :: loss_method
    !! Loss method
    character(*), optional, intent(in) :: accuracy_method
    !! Accuracy method
    class(*), dimension(..), optional, intent(in) :: metrics
    !! Metrics
    integer, optional, intent(in) :: batch_size
    !! Batch size

    type(network_type) :: network
    !! Network to setup

    ! Local variables
    integer :: l
    !! Loop index


    !---------------------------------------------------------------------------
    ! Handle optional arguments
    !---------------------------------------------------------------------------
    if(present(loss_method)) call network%set_loss(loss_method)
    if(present(accuracy_method)) call network%set_accuracy(accuracy_method)
    if(present(metrics)) call network%set_metrics(metrics)
    if(present(batch_size)) network%batch_size = batch_size
    network%auto_graph%directed = .true.


    !---------------------------------------------------------------------------
    ! Add layers to network
    !---------------------------------------------------------------------------
    do l = 1, size(layers)
       call network%add(layers(l)%layer)
    end do


    !---------------------------------------------------------------------------
    ! Compile network if optimiser present
    !---------------------------------------------------------------------------
    if(present(optimiser)) call network%compile(optimiser)

  end function network_setup
!###############################################################################


!###############################################################################
  module subroutine reset(this)
    !! Reset the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    call release_runtime_data(this)
    ! Parameter nodes are released only when this network owns cloned copies
    ! (see network%copy). network%add copies layer handles from the caller, so
    ! those records may still be in use outside the network and are left alone.
    if(this%owns_params) call release_owned_params(this)

    this%epoch = 0
    this%accuracy_val = 0._real32
    this%loss_val = huge(1._real32)
    this%batch_size = 0
    this%num_layers = 0
    this%num_outputs = 0
    this%num_params = 0
    this%compiled = .false.
    this%use_graph_input = .false.
    this%use_graph_output = .false.
    if(allocated(this%name)) deallocate(this%name)
    if(allocated(this%loss_method)) deallocate(this%loss_method)
    if(allocated(this%accuracy_method)) deallocate(this%accuracy_method)
    if(allocated(this%optimiser)) deallocate(this%optimiser)
    call this%set_metrics(["loss"])
    if(allocated(this%model)) deallocate(this%model)
    if(allocated(this%loss)) deallocate(this%loss)
    this%get_accuracy => null()

    if(allocated(this%vertex_order)) deallocate(this%vertex_order)
    if(allocated(this%leaf_vertices)) deallocate(this%leaf_vertices)
    if(allocated(this%root_vertices)) deallocate(this%root_vertices)
    if(allocated(this%fwd_layer_id)) deallocate(this%fwd_layer_id)
    if(allocated(this%fwd_num_inputs)) deallocate(this%fwd_num_inputs)
    if(allocated(this%fwd_parent_id)) deallocate(this%fwd_parent_id)
    if(allocated(this%fwd_layer_type)) deallocate(this%fwd_layer_type)
    if(allocated(this%param_segments)) deallocate(this%param_segments)
    this%param_num_segments = 0

    this%auto_graph = graph_type(directed=.true.)

  end subroutine reset
!###############################################################################


!###############################################################################
  module subroutine compile( &
       this, optimiser, loss_method, accuracy_method, &
       metrics, batch_size, check_shapes, verbose &
  )
    !! Compile the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(base_optimiser_type), optional, intent(in) :: optimiser
    !! Optimiser to use for training
    class(*), optional, intent(in) :: loss_method
    !! Loss method
    character(*), optional, intent(in) :: accuracy_method
    !! Accuracy method
    class(*), dimension(..), optional, intent(in) :: metrics
    !! Metrics
    integer, optional, intent(in) :: batch_size
    !! Batch size
    logical, optional, intent(in) :: check_shapes
    !! Whether to check the input shape
    integer, optional, intent(in) :: verbose
    !! Verbosity level

    ! Local variables
    integer :: i, j, k, child_id, parent_id, layer_id, num_inputs, input_rank
    !! Loop index
    integer :: parent_vertex, vertex_idx
    !! Vertex indices
    integer :: layer_rank, parent_rank, operator
    !! Ranks of layers
    integer :: verbose_ = 0
    !! Verbosity level
    logical :: check_shapes_ = .true.
    !! Whether to check the input shape
    logical :: use_graph_input = .false.
    !! Boolean whether to use graph input
    logical :: l_flatten_child, l_set_input_shape
    !! Booleans whether to flatten child or set input shape
    integer, dimension(:), allocatable :: input_shape, &
         child_vertices, parent_vertices, output_ranks, parent_ids
    !! Shapes of the input and output of the layers
    integer, dimension(:,:), allocatable :: merge_shape
    !! Shapes of the inputs to merge layers
    class(base_layer_type), allocatable :: &
         t_input_layer, t_flatten_layer, t_merge_layer
    !! Temporary input, flatten, and merge layers


    !---------------------------------------------------------------------------
    ! Initialise optional arguments
    !---------------------------------------------------------------------------
    if(present(verbose)) verbose_ = verbose
    if(present(check_shapes)) check_shapes_ = check_shapes

    ! Compilation rebuilds derived navigation and may add helper layers.
    this%compiled = .false.


    !---------------------------------------------------------------------------
    ! Initialise metrics
    !---------------------------------------------------------------------------
    if(present(metrics)) call this%set_metrics(metrics)


    !---------------------------------------------------------------------------
    ! Initialise loss and accuracy methods
    !---------------------------------------------------------------------------
    if(present(loss_method)) call this%set_loss(loss_method, verbose_)
    if(present(accuracy_method)) &
         call this%set_accuracy(accuracy_method, verbose_)


    !---------------------------------------------------------------------------
    ! Check for input layers at root vertices
    !---------------------------------------------------------------------------
    this%auto_graph%directed = .true.
    call this%build_root_vertices()
    do i = 1, size(this%root_vertices)
       layer_id = this%auto_graph%vertex(this%root_vertices(i))%id
       if(.not.allocated(this%model(layer_id)%layer%input_shape))then
          call stop_program("input_shape of first layer not defined")
          return
       end if
       use_graph_input = .false.
       select type( root => this%model(layer_id)%layer)
       class is(input_layer_type)
          cycle
       class is(learnable_layer_type)
          input_shape = root%input_shape
          use_graph_input = root%use_graph_input
       class default
          input_shape = root%input_shape
       end select
       t_input_layer = input_layer_type(&
            input_shape = input_shape, &
            index = i, &
            use_graph_input = use_graph_input, &
            verbose=verbose_ &
       )
       call this%add( &
            t_input_layer, output_list = [ this%model(layer_id)%layer%id ] &
       )
       ! NEED TO CALL layer%init?
       deallocate(input_shape)
       deallocate(t_input_layer)
       this%root_vertices(i) = this%num_layers
       if(i.eq.1)then
          do j = 1, this%auto_graph%num_edges
             if(this%auto_graph%edge(j)%index(1).eq.0) &
                  this%auto_graph%edge(j)%index(1) = this%num_layers
          end do
       end if
    end do
    call this%auto_graph%generate_adjacency()


    !---------------------------------------------------------------------------
    ! Validate root input layer indices (unique and in range)
    !---------------------------------------------------------------------------
    block
      integer :: nroots, root_index
      logical, allocatable, dimension(:) :: seen
      nroots = size(this%root_vertices)
      allocate(seen(nroots), source=.false.)
      do i = 1, nroots
         layer_id = this%auto_graph%vertex(this%root_vertices(i))%id
         select type(root_layer => this%model(layer_id)%layer)
         class is(input_layer_type)
            root_index = root_layer%index
            if(root_index.lt.1 .or. root_index.gt.nroots)then
               write(0,*) "input layer index out of range: ", root_index
               call stop_program( &
                    "input layer index is outside the number of input layers" &
               )
               return
            end if
            if(seen(root_index))then
               write(0,*) "duplicate input layer index: ", root_index
               call stop_program("input layer indices must be unique")
               return
            end if
            seen(root_index) = .true.
         class default
            call stop_program("network root layer is not an input layer")
            return
         end select
      end do
      deallocate(seen)
    end block


    !---------------------------------------------------------------------------
    ! Identify whether input is graph type
    !---------------------------------------------------------------------------
    if( &
         this%model( &
              this%auto_graph%vertex(this%root_vertices(1))%id &
         )%layer%use_graph_input &
    )then
       this%use_graph_input = .true.
    else
       this%use_graph_input = .false.
    end if


    !---------------------------------------------------------------------------
    ! Check for zero input rank layers
    !---------------------------------------------------------------------------
    do i = 1, size(this%auto_graph%vertex, dim = 1)
       layer_id = this%auto_graph%vertex(i)%id
       if(this%model(layer_id)%layer%input_rank.eq.0)then
          parent_ids = pack( &
               [ ( &
                    this%auto_graph%vertex(j)%id, &
                    j = 1, size(this%auto_graph%adjacency(:,i)) &
               ) ], &
               this%auto_graph%adjacency(:,i) .ne. 0 &
          )
          if(size(parent_ids).eq.0) cycle
          output_ranks = [ ( this%model(parent_ids(j))%layer%output_rank, &
               j=1,size(parent_ids) ) ]
          if(any(output_ranks.ne.output_ranks(1)))then
             write(0,*) output_ranks
             call stop_program( &
                  "input rank of layer "//trim(this%model(layer_id)%layer%name) // &
                  " is zero, but multiple parents with different output ranks" &
             )
             return
          end if
          input_rank = this%model(parent_ids(1))%layer%output_rank
          call this%model(layer_id)%layer%set_rank( &
               input_rank = input_rank, &
               output_rank = input_rank &
          )
       end if
    end do


    !---------------------------------------------------------------------------
    ! Check for required flatten layers
    !---------------------------------------------------------------------------
    i = 0
    flatten_loop: do
       i = i + 1
       if(i.gt.this%auto_graph%num_vertices) exit flatten_loop
       layer_id = this%auto_graph%vertex(i)%id

       ! get all child vertices
       child_vertices = pack( &
            [(j, j=1,size(this%auto_graph%adjacency(i,:)))], &
            this%auto_graph%adjacency(i,:) .ne. 0 &
       )
       child_loop: do j = 1, size(child_vertices)
          ! Get layer ID (needed for add() function's output_list parameter)
          child_id = this%auto_graph%vertex(child_vertices(j))%id
          if(trim(this%model(layer_id)%layer%type).eq."flat") cycle child_loop
          if( this%model(layer_id)%layer%output_rank .eq. &
               this%model(child_id)%layer%input_rank ) cycle child_loop
          if(this%model(layer_id)%layer%output_rank.eq.0) cycle child_loop

          ! get all parent vertices of the child vertex
          parent_vertices = pack( &
               [(k, k=1,size(this%auto_graph%adjacency(:,child_vertices(j))))], &
               this%auto_graph%adjacency(:,child_vertices(j)) .ne. 0 &
          )
          l_flatten_child = .true.
          do k = 1, size(parent_vertices)
             parent_id = this%auto_graph%vertex(parent_vertices(k))%id
             !check if ranks match, rather than input and output shapes
             if( this%model(layer_id)%layer%output_rank .ne. &
                  this%model(parent_id)%layer%input_rank &
             ) l_flatten_child = .false.
          end do
          t_flatten_layer = flatten_layer_type( &
               input_rank = this%model(layer_id)%layer%output_rank &
          )

          if(l_flatten_child)then
             ! add flatten layer in the place of the child layer
             operator = this%auto_graph%edge( &
                  this%auto_graph%adjacency(parent_vertices(1),child_vertices(j)) &
             )%id
             call this%auto_graph%remove_edges( &
                  indices = [ &
                       this%auto_graph%adjacency( &
                            parent_vertices(:),child_vertices(j) &
                       ) &
                  ] &
             )
             call this%add( &
                  t_flatten_layer, &
                  input_list=[parent_vertices(:)], output_list=[child_id], &
                  operator=operator &
             )
          else
             ! add flatten layer between the current layer and the child layer
             operator = this%auto_graph%edge( &
                  this%auto_graph%adjacency(i,child_vertices(j)) &
             )%id
             call this%auto_graph%remove_edges( &
                  indices = [this%auto_graph%adjacency(i,child_vertices(j))] &
             )
             call this%add( &
                  t_flatten_layer, input_list = [layer_id], &
                  output_list = [child_id], &
                  operator=operator &
             )
          end if
          deallocate(t_flatten_layer)
          deallocate(child_vertices)
          cycle flatten_loop
       end do child_loop
       deallocate(child_vertices)
    end do flatten_loop
    call this%build_vertex_order()


    !---------------------------------------------------------------------------
    ! Check for required merge layers
    !---------------------------------------------------------------------------
    i = 0
    merge_loop: do
       i = i + 1
       if(i.gt.this%auto_graph%num_vertices) exit merge_loop
       layer_id = this%auto_graph%vertex(i)%id
       select type(merge_layer => this%model(layer_id)%layer)
       class is(merge_layer_type)
          cycle merge_loop
       end select

       ! get all child vertices
       parent_vertices = pack( &
            [(j, j=1,size(this%auto_graph%adjacency(:,i)))], &
            this%auto_graph%adjacency(:,i) .ne. 0 &
       )
       if(size(parent_vertices).le.1) cycle merge_loop

       ! get edge id for merge layer
       operator = this%auto_graph%edge( &
            this%auto_graph%adjacency(parent_vertices(1),i) &
       )%id

       ! remove edges from parents to this layer
       do j = 1, size(parent_vertices)
          call this%auto_graph%remove_edges( &
               indices = [this%auto_graph%adjacency(parent_vertices(j),i)] &
          )
       end do
       parent_ids = &
            [ ( &
                 this%auto_graph%vertex(parent_vertices(k))%id, &
                 k = 1, size(parent_vertices) &
            ) ]
       select case(operator)
       case(1) ! concatenate
          t_merge_layer = concat_layer_type( &
               input_layer_ids = parent_ids, &
               input_rank = this%model(layer_id)%layer%input_rank &
          )
       case(2) ! add
          t_merge_layer = add_layer_type( &
               input_layer_ids = parent_ids, &
               input_rank = this%model(layer_id)%layer%input_rank &
          )
          ! case(3) ! multiply
          !    t_merge_layer = multiply_layer_type( &
          !         input_layer_ids = parent_vertices &
          !    )
       case default
          write(0,*) "invalid merge operator: ", operator
          call stop_program("invalid merge operator")
          return
       end select
       t_merge_layer%use_graph_input = this%model(layer_id)%layer%use_graph_input
       t_merge_layer%use_graph_output = t_merge_layer%use_graph_input
       call this%add( &
            t_merge_layer, &
            input_list = parent_ids, &
            output_list = [layer_id] &
       )
       deallocate(t_merge_layer)
    end do merge_loop
    call this%build_vertex_order()


    ! Update number of layers
    !---------------------------------------------------------------------------
    this%num_layers = size(this%model,dim=1)



    !---------------------------------------------------------------------------
    ! Initialise layers
    !---------------------------------------------------------------------------
    do i = 1, size(this%vertex_order, dim = 1)
       vertex_idx = this%vertex_order(i)
       layer_id = this%auto_graph%vertex(vertex_idx)%id
       if(allocated(this%model(layer_id)%layer%input_shape))then
          l_set_input_shape = .false.
       else
          l_set_input_shape = .true.
       end if
       if(l_set_input_shape)then
          layer_rank = this%model(layer_id)%layer%input_rank
          parent_rank = 0

          select type( layer => this%model(layer_id)%layer )
          class is(merge_layer_type)
             ! loop over all parent layers
             allocate( &
                  merge_shape( &
                       this%model(layer_id)%layer%input_rank, &
                       size(layer%input_layer_ids) &
                  ) &
             )
             do k = 1, size(layer%input_layer_ids)
                merge_shape(:,k) = &
                     this%model(layer%input_layer_ids(k))%layer%output_shape
             end do
             input_shape = layer%calc_input_shape(merge_shape)
             deallocate(merge_shape)
          class default

             allocate( &
                  input_shape(this%model(layer_id)%layer%input_rank), &
                  source = 0 &
             )
             do j = 1, this%auto_graph%num_vertices
                if(this%auto_graph%adjacency(j,vertex_idx).eq.0) cycle
                parent_id = this%auto_graph%vertex(j)%id
                parent_rank = this%model(parent_id)%layer%output_rank

                if(layer_rank .eq. parent_rank)then
                   input_shape(:) = input_shape(:) + &
                        this%model(parent_id)%layer%output_shape
                elseif(layer_rank .eq. 1)then
                   input_shape(1) = input_shape(1) + &
                        product( this%model(parent_id)%layer%output_shape )
                end if
             end do
          end select
          call this%model(layer_id)%layer%init( &
               input_shape = input_shape, &
               verbose = verbose_ &
          )
          deallocate(input_shape)
       end if
       if(verbose_.gt.0)then
          write(*,*) "layer: ", layer_id, this%model(layer_id)%layer%type
          write(*,*) this%model(layer_id)%layer%input_shape
          write(*,*) this%model(layer_id)%layer%output_shape
       end if
    end do


    ! Set number of outputs
    !---------------------------------------------------------------------------
    this%num_outputs = 0
    call this%build_leaf_vertices()
    do i = 1, size(this%leaf_vertices,1)
       this%num_outputs = this%num_outputs + &
            product( &
                 this%model( &
                      this%auto_graph%vertex(this%leaf_vertices(i))%id &
                 )%layer%output_shape &
            )
    end do
    if( &
         this%model( &
              this%auto_graph%vertex(this%leaf_vertices(1))%id &
         )%layer%use_graph_output &
    )then
       this%use_graph_output = .true.
    else
       this%use_graph_output = .false.
    end if


    !---------------------------------------------------------------------------
    ! Confirm input_shape of each layer matches data going into it
    !---------------------------------------------------------------------------
    if(check_shapes_)then
       do i = 1, size(this%vertex_order, dim = 1)
          vertex_idx = this%vertex_order(i)
          layer_id = this%auto_graph%vertex(vertex_idx)%id
          if(this%model(layer_id)%layer%type.eq."inpt") cycle

          ! Get all parent vertices that feed into this layer
          parent_vertices = pack( &
               [(j, j=1,size(this%auto_graph%adjacency(:,vertex_idx)))], &
               this%auto_graph%adjacency(:,vertex_idx) .ne. 0 &
          )
          if(size(parent_vertices).eq.0) cycle
          select type( layer => this%model(layer_id)%layer )
          class is(merge_layer_type)
             operator = layer%merge_mode
          class default
             if(size(parent_vertices).gt.1)then
                call stop_program( &
                     "layer "//trim(layer%name)// &
                     " is not a merge layer but has multiple inputs" &
                )
                return
             end if
          end select

          ! Calculate expected input size from parent layers
          num_inputs = 0
          do j = 1, size(parent_vertices)
             parent_vertex = parent_vertices(j)

             select case(operator)
             case(1) ! pointwise - all inputs should have same size
                if(num_inputs.eq.0)then
                   if(this%model(layer_id)%layer%use_graph_input)then
                      num_inputs = this%model(parent_vertex)%layer%output_shape(1)
                   else
                      num_inputs = product( &
                           this%model(parent_vertex)%layer%output_shape &
                      )
                   end if
                end if
             case(2) ! concatenate
                if(this%model(layer_id)%layer%use_graph_input)then
                   num_inputs = num_inputs + &
                        this%model(parent_vertex)%layer%output_shape(1)
                else
                   num_inputs = num_inputs + &
                        product(this%model(parent_vertex)%layer%output_shape)
                end if
             end select
          end do

          ! Verify calculated input size matches layer's expected input size
          if(this%model(layer_id)%layer%use_graph_input)then
             if(num_inputs.ne.this%model(layer_id)%layer%input_shape(1) .and. &
                  num_inputs.ne.0)then
                write(*,*) "Expected:", num_inputs, "Got:", &
                     this%model(layer_id)%layer%input_shape(1)
                call stop_program( &
                     "input_shape of layer "//&
                     trim(this%model(layer_id)%layer%name)// &
                     " does not match data going into it" &
                )
             end if
          else
             if(num_inputs.ne.product(this%model(layer_id)%layer%input_shape) .and. &
                  num_inputs.ne.0)then
                write(*,*) "Expected:", num_inputs, "Got:", &
                     product(this%model(layer_id)%layer%input_shape)
                call stop_program( &
                     "input_shape of layer "//&
                     trim(this%model(layer_id)%layer%name)// &
                     " does not match data going into it" &
                )
             end if
          end if
       end do
    end if


    !---------------------------------------------------------------------------
    ! Initialise optimiser
    !---------------------------------------------------------------------------
    this%num_params = this%get_num_params()
    if(present(optimiser))then
       this%optimiser = optimiser
    end if
    if(.not.allocated(this%optimiser))then
       call stop_program("No optimiser is defined for the network")
       return
    else
       call this%optimiser%init(num_params=this%num_params)
    end if


    !---------------------------------------------------------------------------
    ! Pre-compute forward pass navigation
    !---------------------------------------------------------------------------
    block
      integer :: nv, l_idx, v_idx, lid, parent_v
      nv = size(this%vertex_order, 1)
      if(allocated(this%fwd_layer_id))   deallocate(this%fwd_layer_id)
      if(allocated(this%fwd_num_inputs)) deallocate(this%fwd_num_inputs)
      if(allocated(this%fwd_parent_id))  deallocate(this%fwd_parent_id)
      if(allocated(this%fwd_layer_type)) deallocate(this%fwd_layer_type)
      allocate(this%fwd_layer_id(nv))
      allocate(this%fwd_num_inputs(nv))
      allocate(this%fwd_parent_id(nv))
      allocate(this%fwd_layer_type(nv))
      this%fwd_parent_id = 0
      do l_idx = 1, nv
         v_idx = this%vertex_order(l_idx)
         lid = this%auto_graph%vertex(v_idx)%id
         this%fwd_layer_id(l_idx) = lid
         this%fwd_num_inputs(l_idx) = &
              count(this%auto_graph%adjacency(:,v_idx).gt.0)
         if(this%fwd_num_inputs(l_idx).eq.1)then
            parent_v = maxloc( &
                 this%auto_graph%adjacency(:,v_idx), dim=1)
            this%fwd_parent_id(l_idx) = &
                 this%auto_graph%vertex(parent_v)%id
         end if
         ! Determine layer type: 0=input, 1=merge, 2=default
         select type(layer => this%model(lid)%layer)
         class is(input_layer_type)
            this%fwd_layer_type(l_idx) = 0
         class is(merge_layer_type)
            this%fwd_layer_type(l_idx) = 1
         class default
            this%fwd_layer_type(l_idx) = 2
         end select
      end do
    end block


    !---------------------------------------------------------------------------
    ! Pre-compute parameter segment layout
    !---------------------------------------------------------------------------
    call this%set_param_segments()


    !---------------------------------------------------------------------------
    ! Set batch size, if provided
    !---------------------------------------------------------------------------
    if(present(batch_size)) this%batch_size = batch_size
    this%compiled = .true.

  end subroutine compile
!-------------------------------------------------------------------------------
  recursive subroutine count_segments(container, seg_count)
    !! Count the number of parameter segments in a layer (including nested layers)
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(in) :: container
    !! Container to count segments in
    integer, intent(inout) :: seg_count
    !! Count of segments

    ! Local variables
    integer :: l_idx
    !! Loop index

    do l_idx = 1, size(container)
       select type(current => container(l_idx)%layer)
       class is(block_layer_type)
          call count_segments(current%layers, seg_count)
       class is(learnable_layer_type)
          seg_count = seg_count + size(current%params)
       end select
    end do

  end subroutine count_segments
!-------------------------------------------------------------------------------
  module subroutine set_param_segments(this)
    !! Set the parameter segment layout for a layer (including nested layers)
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: seg_count
    !! Count of segments
    integer :: e_idx
    !! End index of last segment

    if(allocated(this%param_segments)) deallocate(this%param_segments)

    seg_count = 0
    call count_segments(this%model, seg_count)
    allocate(this%param_segments(seg_count))

    seg_count = 0
    e_idx = 0
    call this%set_param_segments_container(this%model, seg_count, e_idx, 0, [0])

  end subroutine set_param_segments
!-------------------------------------------------------------------------------
  recursive module subroutine set_param_segments_container( &
       this, container, seg_count, e_idx, depth, path &
  )
    !! Recursive implementation that fills parameter segments
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(container_layer_type), dimension(:), intent(in), target :: container
    !! Container to set segments for
    integer, intent(inout) :: seg_count
    !! Count of segments
    integer, intent(inout) :: e_idx
    !! End index of last segment
    integer, intent(in) :: depth
    !! Depth of recursion
    integer, dimension(:), intent(in) :: path
    !! Path to the current layer in the container hierarchy

    ! Local variables
    integer :: l_idx, p_idx, s_idx
    !! Loop indices
    integer, allocatable :: new_path(:)
    !! New path for the current layer

    do l_idx = 1, size(container)
       ! Create extended path for this layer
       allocate(new_path(depth + 1))
       if(depth .gt. 0) new_path(1:depth) = path
       new_path(depth + 1) = l_idx

       select type(current => container(l_idx)%layer)
       class is(block_layer_type)
          call this%set_param_segments_container( &
               current%layers, seg_count, e_idx, depth + 1, new_path &
          )

       class is(learnable_layer_type)
          do p_idx = 1, size(current%params)
             seg_count = seg_count + 1
             s_idx = e_idx + 1
             e_idx = e_idx + size(current%params(p_idx)%val, 1)

             ! Store segment information
             this%param_segments(seg_count)%depth = depth + 1
             allocate(this%param_segments(seg_count)%path(depth + 1))
             this%param_segments(seg_count)%path = new_path
             this%param_segments(seg_count)%param_index = p_idx
             this%param_segments(seg_count)%start_idx = s_idx
             this%param_segments(seg_count)%end_idx = e_idx
             this%param_segments(seg_count)%layer => current

             ! Store name for debugging
             this%param_segments(seg_count)%name = &
                  trim(current%name) // &
                  "_seg" // trim(to_string(seg_count)) // &
                  "_d" // trim(to_string(depth + 1)) // &
                  "_p" // trim(to_string(p_idx))
          end do
       end select

       deallocate(new_path)
    end do

  end subroutine set_param_segments_container
!-------------------------------------------------------------------------------
  module function get_layer_by_path(this, path) result(layer_ptr)
    !! Traverse container hierarchy using path to find layer
    implicit none

    ! Arguments
    class(network_type), intent(in), target :: this
    !! Instance of network
    integer, dimension(:), intent(in) :: path
    !! Path to the layer in the container hierarchy
    class(learnable_layer_type), pointer :: layer_ptr
    !! Pointer to the learnable layer found at the end of the path

    ! Local variables
    class(container_layer_type), pointer :: current_container(:)
    !! Pointer to the current container layer during traversal
#ifdef __INTEL_LLVM_COMPILER
    class(block_layer_type), pointer :: block_ptr
    !! Pointer to the current block layer during traversal
#endif
    integer :: depth, idx
    !! Depth and index for traversal
    integer :: i
    !! Loop index

    layer_ptr => null()

    ! Start at top level
    current_container => this%model  ! Assuming this is your top-level container

    ! Traverse path
    do i = 1, size(path)
       idx = path(i)

       if (i == size(path)) then
          ! Last element - should be a learnable layer
          select type(current => current_container(idx)%layer)
          class is(learnable_layer_type)
             layer_ptr => current
             return
          class default
             call stop_program("Expected learnable layer at end of path")
             return
          end select
       else
          ! Intermediate - should be a block layer
          select type(current => current_container(idx)%layer)
          class is(block_layer_type)
#ifdef __INTEL_LLVM_COMPILER
             block_ptr => current
             current_container => block_ptr%layers
#else
             current_container => current%layers
#endif
          class default
             call stop_program("Expected block layer in path")
             return
          end select
       end if
    end do

  end function get_layer_by_path
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module function accuracy_eval(this, output, start_index, end_index) &
       result(accuracy)
    !! Get the loss for the output
    implicit none

    ! Arguments
    class(network_type), intent(in) :: this
    !! Instance of network
    class(*), dimension(:,:), intent(in) :: output
    !! Output
    integer, intent(in) :: start_index, end_index
    !! Start and end batch indices

    real(real32) :: accuracy
    !! Loss value

    ! Local variables
    integer :: s, s_idx
    !! Loop index

    accuracy = 0._real32
    select type(output)
    type is(graph_type)
       do s = start_index, end_index, 1
          s_idx = s - start_index + 1
          accuracy = accuracy + sum( this%get_accuracy( &
               this%model(this%leaf_layer_id(1))%layer%output(1,s_idx)%val, &
               output(1,s)%vertex_features &
          ) ) / output(1,s)%num_vertices
          if( &
               this%model(this%leaf_layer_id(1))%layer%output_shape(2).gt.0 &
          )then
             accuracy = accuracy + sum( this%get_accuracy( &
                  this%model(this%leaf_layer_id(1))%layer%output(2,s_idx)%val, &
                  output(1,s)%edge_features &
             ) ) / output(1,s)%num_edges
          end if
       end do
    type is(real(real32))
       accuracy = sum( &
            this%get_accuracy( &
                 this%model(this%leaf_layer_id(1))%layer%output(1,1)%val, &
                 output(:,start_index:end_index:1) &
            ))
    type is(integer)
       accuracy = sum( &
            this%get_accuracy( &
                 this%model(this%leaf_layer_id(1))%layer%output(1,1)%val, &
                 real(output(:,start_index:end_index:1),real32) &
            ))
    class is(array_type)
       accuracy = sum( &
            this%get_accuracy( &
                 this%model(this%leaf_layer_id(1))%layer%output(1,1)%val, &
                 output(1,1)%val(:,start_index:end_index:1) &
            ))
    end select
    accuracy = accuracy / real(end_index - start_index + 1, real32)

  end function accuracy_eval
!###############################################################################


!###############################################################################
  module function loss_eval(this, start_index, end_index) result(loss)
    !! Get the loss for the output
    implicit none

    ! Arguments
    class(network_type), intent(inout), target :: this
    !! Instance of network
    integer, intent(in) :: start_index, end_index
    !! Start and end batch indices

    type(array_type), pointer :: loss
    !! Loss value

    ! Local variables
    integer :: i, s
    !! Loop index
    type(array_type), pointer :: expected(:,:), predicted(:,:)


    if(this%use_graph_output)then
       expected(1:2, 1: end_index - start_index + 1) => &
            this%expected_array( :, start_index:end_index )
    else
       if(.not. allocated(this%expected_scratch)) then
          allocate(this%expected_scratch( &
               size(this%expected_array,1), size(this%expected_array,2)))
       else if(size(this%expected_scratch,1) /= size(this%expected_array,1) &
            .or. size(this%expected_scratch,2) /= size(this%expected_array,2)) then
          do s = 1, size(this%expected_scratch,2)
             do i = 1, size(this%expected_scratch,1)
                if(this%expected_scratch(i,s)%allocated) &
                     call this%expected_scratch(i,s)%deallocate(recycle=.true.)
             end do
          end do
          deallocate(this%expected_scratch)
          allocate(this%expected_scratch( &
               size(this%expected_array,1), size(this%expected_array,2)))
       end if
       expected => this%expected_scratch
       do s = 1, size(this%expected_array,2)
          do i = 1, size(this%expected_array,1)
             if(this%expected_scratch(i,s)%allocated) then
                if(size(this%expected_scratch(i,s)%val,2) /= &
                     end_index - start_index + 1) then
                   call this%expected_scratch(i,s)%deallocate(recycle=.true.)
                end if
             end if
             if(.not. this%expected_scratch(i,s)%allocated) then
                call this%expected_scratch(i,s)%allocate( &
                     array_shape = [ &
                          this%expected_array(i,s)%shape, &
                          end_index - start_index + 1 &
                     ] &
                )
                this%expected_scratch(i,s)%is_temporary = .false.
             end if
             expected(i,s)%val = this%expected_array(i,s)%val(:, &
                  start_index:end_index:1)
          end do
       end do
    end if

    predicted => this%model(this%leaf_layer_id(1))%layer%output
    loss => this%loss%compute( &
         predicted, &
         expected &
    )

  end function loss_eval
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module subroutine forward_generic2d(this, input, input_requires_grad)
    !! Forward pass for array derived type input
    implicit none

    ! Arguments
    class(network_type), intent(inout), target :: this
    !! Instance of network
    class(*), dimension(:,:), intent(in) :: input
    !! Input
    logical, intent(in), optional :: input_requires_grad
    !! Boolean whether the input requires gradient. Default is .false.

    ! Local variables
    integer :: l, i, j, vertex_idx, layer_id, parent_id
    !! Loop index and vertex index
    integer :: num_input_layers
    !! Number of input layers
    type(array_type), pointer :: input_ptr(:,:) => null()
    type(array_ptr_type), dimension(:), allocatable :: input_list
    logical :: use_precomp
    logical :: input_requires_grad_


    input_requires_grad_ = .false.
    if(present(input_requires_grad)) input_requires_grad_ = input_requires_grad

    ! Layer outputs keep their expression history alive between calls. That
    ! history has been consumed by the previous backward pass (or is about to
    ! be overwritten), so release it before this forward pass builds anew.
    ! Input records are retained, because a live custom loss graph may share
    ! them; only their expression history is discarded here.
    call this%discard_output_history()

    select type(input)
    type is(real(real32))
       if(allocated(this%root_vertices))then
          if(size(this%root_vertices).gt.1)then
             call stop_program( &
                  "real-valued input is only supported for a single input layer" &
             )
             return
          end if
       end if
    end select

    select type(input)
    type is(graph_type)
       do j = 1, this%batch_size
          if(any(input(1,j)%adj_ja(1,:).gt.input(1,j)%num_vertices))then
             call stop_program( &
                  "input graph has more vertices than expected" &
             )
          end if
       end do
    end select

    ! Use pre-computed navigation if available
    use_precomp = allocated(this%fwd_layer_id)

    ! Forward pass
    !---------------------------------------------------------------------------
    do l = 1, size(this%vertex_order,1)
       if(use_precomp)then
          layer_id = this%fwd_layer_id(l)
          num_input_layers = this%fwd_num_inputs(l)
       else
          vertex_idx = this%vertex_order(l)
          layer_id = this%auto_graph%vertex(vertex_idx)%id
          num_input_layers = count(this%auto_graph%adjacency(:,vertex_idx).gt.0)
       end if

       if(num_input_layers.eq.0)then
          select type(layer => this%model(layer_id)%layer)
          class is(input_layer_type)
             select type(input)
             type is(graph_type)
                call layer%set_input_graph( &
                     [ input(layer%index, :) ], input_requires_grad_ &
                )
                cycle
             class is(array_type)
                if(layer%use_graph_input)then
                   ! Graph feature groups (vertex and edge) are stored as
                   ! separate rows of the same caller-provided input.
                   call layer%forward(input)
                else
                   call layer%forward(input(layer%index:layer%index,:))
                end if
                do i = 1, size(layer%output,1)
                   do j = 1, size(layer%output,2)
                      call layer%output(i,j)%set_requires_grad(input_requires_grad_)
                   end do
                end do
                cycle
             type is(real(real32))
                ! Grow a list with one input record per forward pass. Records
                ! are released by discard_forward_history, nullify_graph and
                ! release_runtime_data (via reset or copy), so a record is never
                ! overwritten while a live graph can still reference it.
#ifdef __INTEL_LLVM_COMPILER
                if(.not. associated(this%batch_input)) allocate(this%batch_input(0,1))
#else
                if(.not. allocated(this%batch_input)) allocate(this%batch_input(0,1))
#endif
                this%batch_input_next = this%batch_input_next + 1
                if(this%batch_input_next.gt.size(this%batch_input,1))then
                   call grow_batch_input(this%batch_input, &
                        this%batch_input_next)
                end if
                if(this%batch_input(this%batch_input_next,1)%allocated)then
                   if(any(shape(this%batch_input( &
                        this%batch_input_next,1)%val).ne.shape(input)))then
                      call this%batch_input(this%batch_input_next,1)%deallocate( &
                           recycle=.true.)
                   end if
                end if
                if(.not. this%batch_input(this%batch_input_next,1)%allocated)then
                   call this%batch_input(this%batch_input_next,1)%allocate( &
                        shape(input))
                end if
                this%batch_input(this%batch_input_next,1)%is_temporary = .false.
                call this%batch_input(this%batch_input_next,1)%set(input)
                call layer%forward(this%batch_input( &
                     this%batch_input_next:this%batch_input_next,:))
                call layer%output(1,1)%set_requires_grad(input_requires_grad_)
                cycle
             class default
                call stop_program( &
                     "input type for layer "// &
                     trim(layer%name) // &
                     " is not supported" &
                )
             end select
          class default
             return
          end select
       elseif(num_input_layers.eq.1)then
          if(use_precomp)then
             parent_id = this%fwd_parent_id(l)
          else
             vertex_idx = this%vertex_order(l)
             j = maxloc( &
                  this%auto_graph%adjacency(:,vertex_idx), dim=1)
             parent_id = this%auto_graph%vertex(j)%id
          end if
          input_ptr => this%model(parent_id)%layer%output
          select type(input)
          type is(graph_type)
             call this%model(layer_id)%layer%set_graph( [ input(1,:) ] )
          end select
       else
          vertex_idx = this%vertex_order(l)
          allocate(input_list(num_input_layers))
          i = 0
          do j = 1, size(this%vertex_order,1)
             if(this%auto_graph%adjacency(j,vertex_idx).gt.0)then
                i = i + 1
                parent_id = this%auto_graph%vertex(j)%id
                input_list(i)%array => this%model(parent_id)%layer%output
             end if
          end do
       end if

       if(use_precomp)then
          if(this%fwd_layer_type(l).eq.1)then
             select type(layer => this%model(layer_id)%layer)
             class is(merge_layer_type)
                call layer%combine(input_list)
             end select
             deallocate(input_list)
          else
             call this%model(layer_id)%layer%forward(input_ptr)
             input_ptr => null()
          end if
       else
          select type(layer => this%model(layer_id)%layer)
          class is(merge_layer_type)
             call layer%combine(input_list)
             deallocate(input_list)
          class default
             call layer%forward(input_ptr)
             input_ptr => null()
          end select
       end if

    end do

  end subroutine forward_generic2d
!-------------------------------------------------------------------------------
  module function forward_eval(this, input, input_requires_grad) result(output)
    !! Forward pass for evaluation
    implicit none

    ! Arguments
    class(network_type), intent(inout), target :: this
    !! Instance of network
    class(*), dimension(:,:), intent(in) :: input
    !! Input
    logical, intent(in), optional :: input_requires_grad
    !! Boolean whether the input requires gradient. Default is .false.

    type(array_type), pointer :: output(:,:)
    !! Output
    logical :: input_requires_grad_

    input_requires_grad_ = .false.
    if(present(input_requires_grad)) input_requires_grad_ = input_requires_grad
    nullify(output)
    if(allocated(this%leaf_vertices))then
       if(size(this%leaf_vertices,1).gt.1)then
          call stop_program( &
               "forward_eval only supports single-output networks; use &
               &forward_eval_multi for multiple outputs" &
          )
          return
       end if
    end if
    call this%forward(input, input_requires_grad=input_requires_grad_)
    output => this%model(this%leaf_layer_id(1))%layer%output

  end function forward_eval
!-------------------------------------------------------------------------------
  module function forward_eval_multi(this, input, input_requires_grad) result(output)
    !! Forward pass for evaluation
    implicit none

    ! Arguments
    class(network_type), intent(inout), target :: this
    !! Instance of network
    class(*), dimension(:,:), intent(in) :: input
    !! Input
    logical, intent(in), optional :: input_requires_grad
    !! Boolean whether the input requires gradient. Default is .false.

    type(array_ptr_type), pointer :: output(:)
    !! Output

    ! Local variables
    integer :: l
    !! Loop index
    logical :: input_requires_grad_

    input_requires_grad_ = .false.
    if(present(input_requires_grad)) input_requires_grad_ = input_requires_grad
    call this%forward(input, input_requires_grad=input_requires_grad_)
    allocate(output(size(this%leaf_vertices,1)))
    do l = 1, size(this%leaf_vertices,1)
       output(l)%array => this%model(this%leaf_layer_id(l))%layer%output
    end do

  end function forward_eval_multi
!-------------------------------------------------------------------------------
#ifdef __INTEL_LLVM_COMPILER
  subroutine grow_batch_input(records, needed)
    !! Grow the batch input record list to hold at least `needed` entries.
    implicit none
    type(array_type), dimension(:,:), pointer, intent(inout) :: records
    integer, intent(in) :: needed
    type(array_type), dimension(:,:), pointer :: grown
    integer :: n, old_n, k

    old_n = 0
    if(associated(records)) old_n = size(records,1)
    n = max(needed, max(1, 2 * old_n))
    allocate(grown(n,1))
    if(old_n.gt.0)then
       do k = 1, old_n
          ! Element-wise copy: ifx 2026.2 miscompiles the equivalent array
          ! section defined assignment for array_type handles.
          grown(k,1) = records(k,1)
       end do
    end if
    if(associated(records)) deallocate(records)
    records => grown
  end subroutine grow_batch_input
#else
  subroutine grow_batch_input(records, needed)
    !! Grow the batch input record list to hold at least `needed` entries.
    implicit none
    type(array_type), allocatable, dimension(:,:), intent(inout) :: records
    integer, intent(in) :: needed
    type(array_type), allocatable, dimension(:,:) :: grown
    integer :: n, old_n

    old_n = 0
    if(allocated(records)) old_n = size(records,1)
    n = max(needed, max(1, 2 * old_n))
    allocate(grown(n,1))
    if(old_n.gt.0) grown(1:old_n,1) = records(1:old_n,1)
    call move_alloc(grown, records)
  end subroutine grow_batch_input
#endif
!###############################################################################


!###############################################################################
  module subroutine update(this)
    !! Update the network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: seg, start_idx, end_idx
    class(learnable_layer_type), pointer :: layer_ptr
    real(real32), dimension(:), allocatable :: params, gradients
    !! Parameters and gradients (fallback paths only)
    logical :: use_segments
    !! Whether the pre-computed parameter layout is available
    logical :: use_clipping
    !! Whether gradient clipping is enabled
    real(real32) :: clip_scale
    !! Global norm-clipping scale computed by clip_segments
    integer :: nth
    !! Threads used for the disjoint segment update


    !---------------------------------------------------------------------------
    ! Increment optimiser iteration counter
    !---------------------------------------------------------------------------
    if(this%optimiser%lr_decay%iterate_per_epoch)then
       if(this%epoch.gt.this%optimiser%epoch)then
          this%optimiser%epoch = this%epoch
          this%optimiser%iter = this%optimiser%iter + 1
       end if
    else
       this%optimiser%iter = this%optimiser%iter + 1
    end if

    use_segments = allocated(this%param_segments) .and. &
         size(this%param_segments) .gt. 0
    use_clipping = this%optimiser%clip_dict%l_min_max .or. &
         this%optimiser%clip_dict%l_norm
    clip_scale = 1._real32


    !---------------------------------------------------------------------------
    ! Update layers in place.
    !
    ! Each segment is handed straight to the optimiser using the layer's own
    ! parameter storage and its gradient accumulator.  The previous
    ! implementation copied every parameter and gradient into two full-size
    ! automatic arrays, updated those, and copied everything back.  That
    ! dominated training time for dense networks.
    !---------------------------------------------------------------------------
    if(use_segments)then

       ! Clipping is defined over the whole gradient vector, so compute the
       ! global scale first and apply elementwise clipping in place.
       if(use_clipping) call clip_segments()

       nth = 1
#ifdef _OPENMP
       nth = max(1, omp_get_max_threads())
#endif
       !$omp parallel do schedule(static) num_threads(nth) &
       !$omp if(nth > 1 .and. size(this%param_segments) > 1)
       do seg = 1, size(this%param_segments)
          block
            class(learnable_layer_type), pointer :: seg_layer
            integer :: seg_start_idx, seg_param_idx, seg_batch_size
            real(real32), allocatable :: reduced_gradient(:)

            seg_start_idx = this%param_segments(seg)%start_idx
            seg_layer => this%param_segments(seg)%layer
            if(.not. associated(seg_layer))then
               call stop_program( &
                    "Layer not found for segment " // trim(to_string(seg)) &
               )
            end if

            seg_param_idx = this%param_segments(seg)%param_index
            if(.not. associated(seg_layer%params(seg_param_idx)%grad))then
               call stop_program( &
                    "Gradient not allocated for parameters in segment " // &
                    trim(to_string(seg)) // &
                    " (" // trim(this%param_segments(seg)%name) // ")" &
               )
            end if

            seg_batch_size = size( &
                 seg_layer%params(seg_param_idx)%grad%val, 2)
            if(seg_batch_size == 1)then
               call this%optimiser%minimise( &
                    seg_layer%params(seg_param_idx)%val(:,1), &
                    seg_layer%params(seg_param_idx)%grad%val(:,1), &
                    offset = seg_start_idx - 1 &
               )
            else
               allocate(reduced_gradient( &
                    size(seg_layer%params(seg_param_idx)%grad%val,1)))
               reduced_gradient = sum( &
                    seg_layer%params(seg_param_idx)%grad%val, dim=2 &
               ) / real(seg_batch_size, real32)
               if(this%optimiser%clip_dict%l_min_max)then
                  reduced_gradient = max( &
                       this%optimiser%clip_dict%min, min( &
                            this%optimiser%clip_dict%max, reduced_gradient &
                       ) )
               end if
               if(clip_scale.lt.1._real32) reduced_gradient = &
                    reduced_gradient * clip_scale
               call this%optimiser%minimise( &
                    seg_layer%params(seg_param_idx)%val(:,1), &
                    reduced_gradient, &
                    offset = seg_start_idx - 1 &
               )
               deallocate(reduced_gradient)
            end if
          end block
       end do
       !$omp end parallel do

    else
       ! Fallback: use get_params_and_gradients method
       allocate(params(this%num_params), gradients(this%num_params))
       start_idx = 0
       end_idx = 0
       call get_params_and_gradients(this%model, params, gradients, start_idx, end_idx)
       call this%optimiser%clip_dict%apply(size(gradients), gradients)
       call this%optimiser%minimise(params, gradients)
       call this%set_params(params)
    end if

  contains

    subroutine clip_segments()
      !! Apply elementwise and global-norm gradient clipping in place.
      !!
      !! Single-column gradients (the normal case) are clipped and scaled
      !! directly in their accumulator.  Sample-dependent sections are reduced
      !! into a temporary for the global norm and are clipped again after the
      !! reduction in the update loop.
      implicit none

      integer :: iseg, iparam, ibatch
      real(real32) :: sumsq
      real(real32), dimension(:), allocatable :: reduced

      sumsq = 0._real32

      do iseg = 1, size(this%param_segments)
         layer_ptr => this%param_segments(iseg)%layer
         if(.not. associated(layer_ptr))then
            call stop_program("Layer not found for segment " // &
                 trim(to_string(iseg)))
         end if
         iparam = this%param_segments(iseg)%param_index
         if(.not. associated(layer_ptr%params(iparam)%grad))then
            call stop_program( &
                 "Gradient not allocated for parameters in segment " // &
                 trim(to_string(iseg)) // &
                 " (" // trim(this%param_segments(iseg)%name) // ")" &
            )
         end if

         ibatch = size(layer_ptr%params(iparam)%grad%val, 2)
         if(ibatch == 1)then
            if(this%optimiser%clip_dict%l_min_max)then
               layer_ptr%params(iparam)%grad%val(:,1) = max( &
                    this%optimiser%clip_dict%min, min( &
                         this%optimiser%clip_dict%max, &
                         layer_ptr%params(iparam)%grad%val(:,1) &
                    ) )
            end if
            sumsq = sumsq + dot_product( &
                 layer_ptr%params(iparam)%grad%val(:,1), &
                 layer_ptr%params(iparam)%grad%val(:,1) &
            )
         else
            allocate(reduced(size(layer_ptr%params(iparam)%grad%val,1)))
            reduced = sum(layer_ptr%params(iparam)%grad%val, dim=2) / &
                 real(ibatch, real32)
            if(this%optimiser%clip_dict%l_min_max)then
               reduced = max( &
                    this%optimiser%clip_dict%min, min( &
                         this%optimiser%clip_dict%max, reduced &
                    ) )
            end if
            sumsq = sumsq + dot_product(reduced, reduced)
            deallocate(reduced)
         end if
      end do

      if(this%optimiser%clip_dict%l_norm)then
         clip_scale = min(1._real32, &
              this%optimiser%clip_dict%norm / sqrt(sumsq))
      end if

      if(clip_scale.lt.1._real32)then
         do iseg = 1, size(this%param_segments)
            layer_ptr => this%param_segments(iseg)%layer
            iparam = this%param_segments(iseg)%param_index
            if(size(layer_ptr%params(iparam)%grad%val, 2) == 1)then
               layer_ptr%params(iparam)%grad%val(:,1) = &
                    layer_ptr%params(iparam)%grad%val(:,1) * clip_scale
            end if
         end do
      end if

    end subroutine clip_segments

  end subroutine update
!-------------------------------------------------------------------------------
  pure recursive subroutine get_params_and_gradients(container, params, &
       gradients, start_idx, end_idx &
  )
    !! Get learnable parameters and gradients from a container layer
    implicit none

    ! Arguments
    class(container_layer_type), dimension(:), intent(in) :: container
    !! Container layer
    real(real32), dimension(:), intent(out) :: params
    !! Parameters
    real(real32), dimension(:), intent(out) :: gradients
    !! Gradients
    integer, intent(inout) :: start_idx, end_idx
    !! Start and end indices of parameters/gradients

    ! Local variables
    integer :: l, i, num_params_block
    !! Loop index

    do l = 1, size(container)
       select type(current => container(l)%layer)
       class is(block_layer_type)
          call get_params_and_gradients(current%layers, params, gradients, &
               start_idx, end_idx)
       class is(learnable_layer_type)
          do i = 1, size(current%params)
             start_idx = end_idx + 1
             end_idx = end_idx + size(current%params(i)%val, 1)
             params(start_idx:end_idx) = current%params(i)%val(:,1)
             if(associated(current%params(i)%grad))then
                gradients(start_idx:end_idx) = [ &
                     sum(current%params(i)%grad%val, dim=2) / &
                     real(size(current%params(i)%grad%val, dim=2), real32) &
                ]
             else
                gradients(start_idx:end_idx) = 0._real32
             end if
          end do
       end select
    end do

  end subroutine get_params_and_gradients
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module subroutine post_epoch_hook(this, epoch, loss, accuracy)
    !! Default epoch hook — no-op.
    !! Override in a derived type to add custom per-epoch behaviour.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    integer, intent(in) :: epoch
    !! Current epoch number
    real(real32), intent(in) :: loss
    !! Mean loss over the epoch
    real(real32), intent(in) :: accuracy
    !! Mean accuracy over the epoch

  end subroutine post_epoch_hook
!###############################################################################

end submodule athena__network_submodule
