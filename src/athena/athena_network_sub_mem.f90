submodule(athena__network) athena__network_submodule_memory
  !! Submodule containing memory management implementations for the network module
  use coreutils, only: stop_program
  use athena__block_layer, only: block_layer_type

contains

!###############################################################################
  module subroutine nullify_graph(this)
    !! Nullify the input graph
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: l

    if(allocated(this%model))then
       do l = 1, size(this%model)
          if(allocated(this%model(l)%layer)) &
               call this%model(l)%layer%nullify_graph()
       end do
    end if
    call this%release_batch_input()

  end subroutine nullify_graph
!###############################################################################


!###############################################################################
  module subroutine discard_output_history(this)
    !! Release the forward expression trees held by layer outputs.
    !!
    !! Layer outputs are persistent records, so they keep their operands alive.
    !! Once a backward pass has been applied, that history is dead and can be
    !! returned to the context. Batch input records are left alone, because a
    !! live custom loss graph may still reference them.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: l

    if(allocated(this%model))then
       do l = 1, size(this%model)
          if(allocated(this%model(l)%layer)) &
               call this%model(l)%layer%discard_history()
       end do
    end if

  end subroutine discard_output_history
!###############################################################################


!###############################################################################
  module subroutine discard_forward_history(this)
    !! Discard the forward pass history and release the batch input records.
    !!
    !! Callers must invoke this only once the graph rooted at the outputs has
    !! been fully consumed, since the input records may still be referenced.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    call this%discard_output_history()
    call this%release_batch_input()

  end subroutine discard_forward_history
!###############################################################################


!###############################################################################
  module subroutine release_batch_input(this)
    !! Release the growable list of real-valued input records.
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: i

#ifdef __INTEL_LLVM_COMPILER
    if(associated(this%batch_input))then
#else
    if(allocated(this%batch_input))then
#endif
       do i = 1, size(this%batch_input,1)
          if(this%batch_input(i,1)%allocated) &
               call this%batch_input(i,1)%deallocate(recycle=.true.)
       end do
       deallocate(this%batch_input)
#ifdef __INTEL_LLVM_COMPILER
       nullify(this%batch_input)
#endif
    end if
    this%batch_input_next = 0
  end subroutine release_batch_input
!###############################################################################


!###############################################################################
  module subroutine release_runtime_data(this)
    !! Release runtime arrays and temporary forward state held by a network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    if(allocated(this%model))then
       call this%discard_forward_history()
    else
       call this%release_batch_input()
    end if

    if(allocated(this%input_array))then
       if(this%input_array_owned) call release_array_grid(this%input_array)
       deallocate(this%input_array)
    end if
    this%input_array_owned = .false.
    if(allocated(this%input_graph)) deallocate(this%input_graph)
    if(allocated(this%expected_array))then
       call release_array_grid(this%expected_array)
       deallocate(this%expected_array)
    end if
    if(allocated(this%expected_scratch))then
       call release_array_grid(this%expected_scratch)
       deallocate(this%expected_scratch)
    end if

  end subroutine release_runtime_data
!-------------------------------------------------------------------------------
  subroutine release_array_grid(grid)
    !! Release the context records owned by every handle in a grid
    type(array_type), dimension(:,:), intent(inout) :: grid
    integer :: i, j

    do j = 1, size(grid,2)
       do i = 1, size(grid,1)
          if(grid(i,j)%allocated) call grid(i,j)%deallocate(recycle=.true.)
       end do
    end do
  end subroutine release_array_grid
!###############################################################################


!###############################################################################
  module subroutine release_owned_params(this)
    !! Release parameter nodes cloned into this network by network%copy
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network

    ! Local variables
    integer :: l

    if(allocated(this%model))then
       do l = 1, size(this%model)
          if(allocated(this%model(l)%layer)) &
               call release_layer_params(this%model(l)%layer)
       end do
    end if
    this%owns_params = .false.

  end subroutine release_owned_params
!-------------------------------------------------------------------------------
  recursive subroutine release_layer_params(layer)
    !! Release clonally-owned parameter nodes of one layer or block subtree
    class(base_layer_type), intent(inout) :: layer
    integer :: i

    select type(layer)
    class is(block_layer_type)
       if(allocated(layer%layers))then
          do i = 1, size(layer%layers)
             if(allocated(layer%layers(i)%layer)) &
                  call release_layer_params(layer%layers(i)%layer)
          end do
       end if
    class is(learnable_layer_type)
       if(allocated(layer%params))then
          do i = 1, size(layer%params)
             if(.not.layer%params(i)%allocated) cycle
             if(associated(layer%params(i)%grad)) &
                  call layer%params(i)%grad%deallocate(recycle=.true.)
             call layer%params(i)%deallocate(recycle=.true.)
          end do
       end if
    end select

  end subroutine release_layer_params
!###############################################################################


!##############################################################################!
! * * * * * * * * * * * * * * * * * * *  * * * * * * * * * * * * * * * * * * * !
!##############################################################################!


!###############################################################################
  module function save_input_to_network( this, input ) result(num_samples)
    !! Save input to network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), dimension(..), intent(in) :: input
    !! Input

    integer :: num_samples
    !! Number of samples

    ! Local variables
    integer :: i, j, l, ip, input_rank, num_inputs
    !! Loop index
    integer :: num_input_layers
    !! Number of input layers
    logical :: l_valid_rank_type
    !! Boolean whether rank type is valid
    character(256) :: err_msg
    !! Error message

    num_samples = get_num_samples(this, input)
    if(num_samples.le.0) return
    num_input_layers = size(this%root_vertices, 1)

    ! Reject real multi-input before any state is discarded or allocated.
    select rank(input)
    rank(3)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
       end select
    rank(4)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
       end select
    rank(5)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
       end select
    end select

    ! Setting a new input ends the previous forward pass. Release the history
    ! it left on the layer outputs first, so no live record still points at
    ! the input records that are about to be released.
    call this%discard_forward_history()
    if(allocated(this%input_array))then
       ! Records created here from plain arrays are owned by the network and
       ! must be released; records bound to caller data are only views and
       ! must be left alone.
       if(this%input_array_owned)then
          do j = 1, size(this%input_array,2)
             do i = 1, size(this%input_array,1)
                if(this%input_array(i,j)%allocated) &
                     call this%input_array(i,j)%deallocate(recycle=.true.)
             end do
          end do
       end if
       deallocate(this%input_array)
    end if
    this%input_array_owned = .false.
    if(allocated(this%input_graph)) deallocate(this%input_graph)

    ! Determine the rank of the input
    !---------------------------------------------------------------------------
    select rank(input)
    rank(0)
    rank(1)
    rank(2)
       select type(input)
       class is(array_type)
          if(size(input,1).ne.num_input_layers)then
             call stop_program( &
                  "number of input arrays does not match expected number of &
                  &input layers" &
             )
             return
          end if
          num_inputs = size(input(1,1)%val, 1)
          allocate(this%input_array(size(input,1), size(input,2)))
          do i = 1, size(input,1)
             do j = 1, size(input,2)
                call this%input_array(i,j)%assign_shallow(input(i,j))
             end do
          end do
          return
       class default
          select type(input)
          type is(real(real32))
             if(real_multi_input()) return
          end select
          input_rank = rank(input)
          num_inputs = size(input) / num_samples
          allocate(this%input_array(1,1))
          call this%input_array(1,1)%allocate(array_shape=[num_inputs, num_samples])
          this%input_array_owned = .true.
       end select
    rank default
       input_rank = rank(input)
       num_inputs = size(input) / num_samples
       allocate(this%input_array(1,1))
       call this%input_array(1,1)%allocate(array_shape=shape(input))
       this%input_array_owned = .true.
    end select
    l_valid_rank_type = .false.


    ! Process input based on its rank
    !---------------------------------------------------------------------------
    rank_select: select rank(input)
    rank(0)
       select type(input)
       type is(real)
          if(real_multi_input()) return
          exit rank_select
       class default; l_valid_rank_type = .true.
       end select
       if(num_input_layers.ne.1)then
          call stop_program( &
               "number of input arrays does not match expected number of &
               &input layers" &
          )
          return
       end if
       select type(input)
       class is(array_type)
          allocate(this%input_array(1,1))
          call handle_array_type(input, this%input_array(1,1), num_samples)
       type is(array_ptr_type)
          allocate(this%input_array(size(input%array,1), size(input%array,2)))
          do i = 1, size(input%array,1)
             do j = 1, size(input%array,2)
                call handle_array_type( &
                     input%array(i,j), this%input_array(i,j), num_samples &
                )
             end do
          end do
       end select
    rank(1)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
          exit rank_select
       type is(graph_type)
          allocate(this%input_graph(num_input_layers, num_samples))
          this%input_graph(1,:) = input(:)
          return
       class default
          l_valid_rank_type = .true.
       end select
       if(size(input,1).ne.num_input_layers)then
          call stop_program( &
               "number of input arrays does not match expected number of &
               &input layers" &
          )
          return
       end if
       select type(input)
       class is(array_type)
          allocate(this%input_array(size(input,1),1))
          do l = 1, size(input,1)
             call handle_array_type(input(l), this%input_array(l,1), num_samples)
          end do
       type is(array_ptr_type)
          call stop_program("Use of array_ptr_type with rank 1 input not yet supported")
          return
          ! ip = 0
          ! do l = 1, size(input,1)
          !       do i = 1, size(input%array,1)
          !          ip = ip + 1
          !          do j = 1, size(input%array,2)
          !             call handle_array_type( &
          !                  input(l)%array(i,j), this%input_array(ip,j), num_samples &
          !             )
          !          end do
          !       end do
          ! end do
       end select
    rank(2)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
          this%input_array(1,1)%val = reshape(input, [num_inputs, num_samples])
          l_valid_rank_type = .true.
       type is(graph_type)
          num_samples = size(input, dim=2)
          allocate(this%input_graph(num_input_layers, num_samples))
          this%input_graph(:,:) = input(:,:)
          return
       type is(array_type)
          call stop_program("SHOULD NOT GET HERE")
          this%input_array = input
          l_valid_rank_type = .true.
       end select
    rank(3)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
          call this%input_array(1,1)%set(input)
          l_valid_rank_type = .true.
       end select
    rank(4)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
          call this%input_array(1,1)%set(input)
          l_valid_rank_type = .true.
       end select
    rank(5)
       select type(input)
       type is(real(real32))
          if(real_multi_input()) return
          call this%input_array(1,1)%set(input)
          l_valid_rank_type = .true.
       end select
    end select rank_select

    if(.not.l_valid_rank_type)then
       write(err_msg,'("Unknown input type for rank ",I0)') input_rank
       call stop_program(err_msg)
       return
    end if

  contains

    function get_num_samples(network, input) result(num_samples)
      implicit none
      !! Get the number of samples in the input

      ! Arguments
      type(network_type), intent(in) :: network
      !! Instance of network
      class(*), dimension(..), intent(in) :: input
      !! Input
      integer :: num_samples
      !! Number of samples

      ! Local variables
      integer :: layer_id
      !! Layer ID
      logical :: use_graph_input
      !! Whether to use graph input

      num_samples = 0
      layer_id = network%auto_graph%vertex(network%root_vertices(1))%id
      use_graph_input = network%model(layer_id)%layer%use_graph_input
      select rank(input)
      rank(0)
         select type(input)
         class is(array_type)
            num_samples = size(input%val, 2)
         class is(array_ptr_type)
            num_samples = size(input%array(1,1)%val, 2)
         class default
            call stop_program("Unknown input type in get_num_samples for rank 0")
            return
         end select
      rank(1)
         select type(input)
         class is(array_type)
            if(use_graph_input)then
               num_samples = size(input)
            else
               num_samples = size(input(1)%val, 2)
            end if
         class is(array_ptr_type)
            if(use_graph_input)then
               num_samples = size(input(1)%array, 2)
            else
               num_samples = size(input(1)%array(1,1)%val, 2)
            end if
         class is(graph_type)
            num_samples = size(input, dim=1)
         type is(real)
            num_samples = size(input, rank(input))
         class default
            call stop_program("Unknown input type in get_num_samples for rank 1")
            return
         end select
      rank(2)
         select type(input)
         class is(array_type)
            if(use_graph_input)then
               num_samples = size(input, 2)
            else
               num_samples = size(input(1,1)%val, 2)
            end if
         class is(graph_type)
            num_samples = size(input, dim=2)
         type is(real)
            num_samples = size(input, rank(input))
         class default
            call stop_program("Unknown input type in get_num_samples for rank 2")
            return
         end select
      rank(3)
         select type(input)
         type is(real)
            num_samples = size(input, rank(input))
         class default
            call stop_program("Unknown input type in get_num_samples for rank 3")
            return
         end select
      rank(4)
         select type(input)
         type is(real)
            num_samples = size(input, rank(input))
         class default
            call stop_program("Unknown input type in get_num_samples for rank 4")
            return
         end select
      rank(5)
         select type(input)
         type is(real)
            num_samples = size(input, rank(input))
         class default
            call stop_program("Unknown input type in get_num_samples for rank 5")
            return
         end select
      rank default
         call stop_program("Unknown input rank in get_num_samples")
         return
      end select

    end function get_num_samples


    subroutine handle_array_type(input, output, num_samples)
      !! Handle array type input

      ! Arguments
      class(array_type), intent(in) :: input
      !! Input
      type(array_type), intent(out) :: output
      !! Output
      integer, intent(in) :: num_samples
      !! Number of samples

      if(size(input%val,2).ne.num_samples)then
         call stop_program("number of samples in input arrays do not match")
         return
      end if
      call output%allocate( array_shape = &
           [ product(input%shape(1:input%rank)), num_samples ] &
      )
      output%val = input%val
    end subroutine handle_array_type

    logical function real_multi_input()
      !! Report whether a real-valued input was supplied to a multi-input network
      real_multi_input = num_input_layers.gt.1
      if(real_multi_input)then
         call stop_program( &
              "real-valued input is only supported for a single input layer" &
         )
      end if
    end function real_multi_input

  end function save_input_to_network
!-------------------------------------------------------------------------------
  module subroutine save_output_to_network( this, output )
    !! Save output to network
    implicit none

    ! Arguments
    class(network_type), intent(inout) :: this
    !! Instance of network
    class(*), dimension(:,:), intent(in) :: output
    !! Output

    ! Local variables
    integer :: i, j, s
    !! Loop indices

    if(allocated(this%expected_array))then
       do i = 1, size(this%expected_array, 1)
          do j = 1, size(this%expected_array, 2)
             call this%expected_array(i,j)%deallocate(recycle=.true.)
          end do
       end do
       deallocate(this%expected_array)
    end if

    select type(output)
    type is(graph_type)
       allocate(this%expected_array(2,size(output,2)))
       do s = 1, size(output,2)
          if(this%expected_array(1,s)%allocated) &
               call this%expected_array(1,s)%deallocate(recycle=.true.)
          if(this%expected_array(2,s)%allocated) &
               call this%expected_array(2,s)%deallocate(recycle=.true.)
          call this%expected_array(1,s)%allocate( &
               array_shape = [ &
                    output(1,s)%num_vertex_features, output(1,s)%num_vertices &
               ] &
          )
          call this%expected_array(1,s)%zero_grad()
          call this%expected_array(1,s)%set_requires_grad(.false.)
          call this%expected_array(1,s)%set( output(1,s)%vertex_features )
          this%expected_array(1,s)%is_temporary = .false.
          if(output(1,s)%num_edge_features.le.0) cycle
          call this%expected_array(2,s)%allocate( &
               array_shape = [ &
                    output(1,s)%num_edge_features, output(1,s)%num_edges &
               ] &
          )
          call this%expected_array(2,s)%set_requires_grad(.false.)
          call this%expected_array(2,s)%set( output(1,s)%edge_features )
          this%expected_array(2,s)%is_temporary = .false.
       end do
    class is(array_type)
       allocate(this%expected_array(size(output,1),size(output,2)))
       do s = 1, size(output,2)
          do i = 1, size(output,1)
             if(this%expected_array(i,s)%allocated) &
                  call this%expected_array(i,s)%deallocate()
             call this%expected_array(i,s)%allocate( &
                  array_shape = [ &
                       output(i,s)%shape, size(output(i,s)%val,2) &
                  ] &
             )
             call this%expected_array(i,s)%set_requires_grad(.false.)
             call this%expected_array(i,s)%set( output(i,s)%val )
             this%expected_array(i,s)%is_temporary = .false.
          end do
       end do
    type is(real)
       allocate(this%expected_array(1,1))
       if(this%expected_array(1,1)%allocated) &
            call this%expected_array(1,1)%deallocate()
       call this%expected_array(1,1)%allocate( &
            array_shape = [ size(output,1), size(output,2) ] &
       )
       call this%expected_array(1,1)%set_requires_grad(.false.)
       call this%expected_array(1,1)%set( output )
       this%expected_array(1,1)%is_temporary = .false.
    type is(integer)
       allocate(this%expected_array(1,1))
       if(this%expected_array(1,1)%allocated) &
            call this%expected_array(1,1)%deallocate()
       call this%expected_array(1,1)%allocate( &
            array_shape = [ size(output,1), size(output,2) ] &
       )
       call this%expected_array(1,1)%set_requires_grad(.false.)
       this%expected_array(1,1)%val = real(output, real32)
       this%expected_array(1,1)%is_temporary = .false.
    class default
       call stop_program("output type not supported in training")
    end select

  end subroutine save_output_to_network
!###############################################################################

end submodule athena__network_submodule_memory
