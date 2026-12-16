module test_io_registry_extensibility_case
  use athena__input_layer, only: input_layer_type
  use athena__container_layer, only: register_layer_type, list_of_layer_types, &
       register_onnx_layer_creator, list_of_onnx_layer_creators, &
       register_onnx_meta_layer_creator, list_of_onnx_meta_layer_creators
  use athena__base_layer, only: base_layer_type
  use athena__misc_types, only: onnx_node_type, onnx_initialiser_type, &
       onnx_tensor_type
  implicit none
  private
  public :: run_test_io_registry_extensibility
contains
  subroutine run_test_io_registry_extensibility()
    logical :: success

    success = .true.

    call test_layer_reader_registry(success)
    call test_onnx_layer_creator_registry(success)
    call test_onnx_meta_creator_registry(success)

    if(success)then
       write(*,*) 'test_io_registry_extensibility passed all tests'
    else
       write(0,*) 'test_io_registry_extensibility failed one or more tests'
       stop 1
    end if

  contains

    subroutine test_layer_reader_registry(success)
      logical, intent(inout) :: success
      integer :: status, baseline_size

      write(*,'("Testing runtime layer reader registration")')

      if(allocated(list_of_layer_types)) deallocate(list_of_layer_types)

      call register_layer_type('dummy_ext', read_dummy_layer, status)
      if(status.ne.0)then
         success = .false.
         write(0,*) 'first layer reader registration did not succeed'
         return
      end if

      if(.not. has_reader_name('full') .or. &
           .not. has_reader_name('reshape'))then
         success = .false.
         write(0,*) 'runtime registration did not install built-in readers'
      end if
      if(count_reader_name('full').ne.1)then
         success = .false.
         write(0,*) 'runtime registration duplicated a built-in reader'
      end if
      if(count_reader_name('dummy_ext').ne.1)then
         success = .false.
         write(0,*) 'runtime registration did not append the custom reader'
      end if
      if(.not. reader_names_are_unique())then
         success = .false.
         write(0,*) 'layer reader registry contains duplicate names'
      end if

      baseline_size = size(list_of_layer_types)
      call register_layer_type('dummy_ext', read_dummy_layer, status)
      if(status.ne.1)then
         success = .false.
         write(0,*) 'duplicate layer reader registration was not reported'
      end if
      if(size(list_of_layer_types).ne.baseline_size)then
         success = .false.
         write(0,*) 'duplicate layer reader registration changed the registry size'
      end if
      if(count_reader_name('dummy_ext').ne.1)then
         success = .false.
         write(0,*) 'duplicate layer reader registration appended another entry'
      end if
    end subroutine test_layer_reader_registry

    subroutine test_onnx_layer_creator_registry(success)
      logical, intent(inout) :: success
      integer :: status, baseline_size

      write(*,'("Testing runtime ONNX layer creator registration")')

      if(allocated(list_of_onnx_layer_creators))then
         deallocate(list_of_onnx_layer_creators)
      end if

      call register_onnx_layer_creator( &
           'DummyExt', create_dummy_onnx_layer, status)
      if(status.ne.0)then
         success = .false.
         write(0,*) 'first ONNX layer creator registration did not succeed'
         return
      end if

      if(.not. has_onnx_op_type('Flatten') .or. &
           .not. has_onnx_op_type('Gemm'))then
         success = .false.
         write(0,*) 'runtime registration did not install built-in ONNX creators'
      end if
      if(count_onnx_op_type('Flatten').ne.1)then
         success = .false.
         write(0,*) 'runtime registration duplicated a built-in ONNX creator'
      end if
      if(count_onnx_op_type('DummyExt').ne.1)then
         success = .false.
         write(0,*) 'runtime registration did not append the custom ONNX creator'
      end if
      if(.not. onnx_op_types_are_unique())then
         success = .false.
         write(0,*) 'ONNX layer creator registry contains duplicate names'
      end if

      baseline_size = size(list_of_onnx_layer_creators)
      call register_onnx_layer_creator( &
           'DummyExt', create_dummy_onnx_layer, status)
      if(status.ne.1)then
         success = .false.
         write(0,*) 'duplicate ONNX layer creator registration was not reported'
      end if
      if(size(list_of_onnx_layer_creators).ne.baseline_size)then
         success = .false.
         write(0,*) 'duplicate ONNX layer creator changed the registry size'
      end if
      if(count_onnx_op_type('DummyExt').ne.1)then
         success = .false.
         write(0,*) 'duplicate ONNX layer creator appended another entry'
      end if
    end subroutine test_onnx_layer_creator_registry

    subroutine test_onnx_meta_creator_registry(success)
      logical, intent(inout) :: success
      integer :: status, baseline_size

      write(*,'("Testing runtime ONNX meta-layer creator registration")')

      if(allocated(list_of_onnx_meta_layer_creators))then
         deallocate(list_of_onnx_meta_layer_creators)
      end if

      call register_onnx_meta_layer_creator( &
           'dummy_meta_ext', create_dummy_meta_layer, status)
      if(status.ne.0)then
         success = .false.
         write(0,*) 'first ONNX meta-layer registration did not succeed'
         return
      end if

      if(.not. has_meta_subtype('kipf') .or. &
           .not. has_meta_subtype('dynamic_lno'))then
         success = .false.
         write(0,*) 'runtime registration did not install built-in meta creators'
      end if
      if(count_meta_subtype('kipf').ne.1)then
         success = .false.
         write(0,*) 'runtime registration duplicated a built-in meta creator'
      end if
      if(count_meta_subtype('dummy_meta_ext').ne.1)then
         success = .false.
         write(0,*) 'runtime registration did not append the custom meta creator'
      end if
      if(.not. meta_subtypes_are_unique())then
         success = .false.
         write(0,*) 'ONNX meta-layer registry contains duplicate names'
      end if

      baseline_size = size(list_of_onnx_meta_layer_creators)
      call register_onnx_meta_layer_creator( &
           'dummy_meta_ext', create_dummy_meta_layer, status)
      if(status.ne.1)then
         success = .false.
         write(0,*) 'duplicate ONNX meta-layer registration was not reported'
      end if
      if(size(list_of_onnx_meta_layer_creators).ne.baseline_size)then
         success = .false.
         write(0,*) 'duplicate ONNX meta-layer registration changed the size'
      end if
      if(count_meta_subtype('dummy_meta_ext').ne.1)then
         success = .false.
         write(0,*) 'duplicate ONNX meta-layer registration appended an entry'
      end if
    end subroutine test_onnx_meta_creator_registry

    logical function has_reader_name(name)
      character(*), intent(in) :: name
      has_reader_name = count_reader_name(name).gt.0
    end function has_reader_name

    integer function count_reader_name(name)
      character(*), intent(in) :: name
      integer :: i

      count_reader_name = 0
      do i = 1, size(list_of_layer_types)
         if(trim(list_of_layer_types(i)%name).eq.trim(name))then
            count_reader_name = count_reader_name + 1
         end if
      end do
    end function count_reader_name

    logical function reader_names_are_unique()
      integer :: i, j

      reader_names_are_unique = .true.
      do i = 1, size(list_of_layer_types)
         do j = i + 1, size(list_of_layer_types)
            if(trim(list_of_layer_types(i)%name).eq. &
                 trim(list_of_layer_types(j)%name))then
               reader_names_are_unique = .false.
               return
            end if
         end do
      end do
    end function reader_names_are_unique

    logical function has_onnx_op_type(op_type)
      character(*), intent(in) :: op_type
      has_onnx_op_type = count_onnx_op_type(op_type).gt.0
    end function has_onnx_op_type

    integer function count_onnx_op_type(op_type)
      character(*), intent(in) :: op_type
      integer :: i

      count_onnx_op_type = 0
      do i = 1, size(list_of_onnx_layer_creators)
         if(trim(list_of_onnx_layer_creators(i)%op_type).eq. &
              trim(op_type))then
            count_onnx_op_type = count_onnx_op_type + 1
         end if
      end do
    end function count_onnx_op_type

    logical function onnx_op_types_are_unique()
      integer :: i, j

      onnx_op_types_are_unique = .true.
      do i = 1, size(list_of_onnx_layer_creators)
         do j = i + 1, size(list_of_onnx_layer_creators)
            if(trim(list_of_onnx_layer_creators(i)%op_type).eq. &
                 trim(list_of_onnx_layer_creators(j)%op_type))then
               onnx_op_types_are_unique = .false.
               return
            end if
         end do
      end do
    end function onnx_op_types_are_unique

    logical function has_meta_subtype(subtype)
      character(*), intent(in) :: subtype
      has_meta_subtype = count_meta_subtype(subtype).gt.0
    end function has_meta_subtype

    integer function count_meta_subtype(subtype)
      character(*), intent(in) :: subtype
      integer :: i

      count_meta_subtype = 0
      do i = 1, size(list_of_onnx_meta_layer_creators)
         if(trim(list_of_onnx_meta_layer_creators(i)%layer_subtype).eq. &
              trim(subtype))then
            count_meta_subtype = count_meta_subtype + 1
         end if
      end do
    end function count_meta_subtype

    logical function meta_subtypes_are_unique()
      integer :: i, j

      meta_subtypes_are_unique = .true.
      do i = 1, size(list_of_onnx_meta_layer_creators)
         do j = i + 1, size(list_of_onnx_meta_layer_creators)
            if(trim(list_of_onnx_meta_layer_creators(i)%layer_subtype).eq. &
                 trim(list_of_onnx_meta_layer_creators(j)%layer_subtype))then
               meta_subtypes_are_unique = .false.
               return
            end if
         end do
      end do
    end function meta_subtypes_are_unique

    function read_dummy_layer(unit, verbose) result(layer)
      integer, intent(in) :: unit
      integer, intent(in), optional :: verbose
      class(base_layer_type), allocatable :: layer

      allocate(layer, source=input_layer_type(input_shape=[1]))
    end function read_dummy_layer

    function create_dummy_onnx_layer( &
         nodes, initialisers, value_info, verbose) result(layer)
      type(onnx_node_type), intent(in) :: nodes
      type(onnx_initialiser_type), dimension(:), intent(in) :: initialisers
      type(onnx_tensor_type), dimension(:), intent(in) :: value_info
      integer, intent(in), optional :: verbose
      class(base_layer_type), allocatable :: layer

      allocate(layer, source=input_layer_type(input_shape=[1]))
    end function create_dummy_onnx_layer

    function create_dummy_meta_layer( &
         meta_key, meta_value, inits, verbose) result(layer)
      character(*), intent(in) :: meta_key
      character(*), intent(in) :: meta_value
      type(onnx_initialiser_type), dimension(:), intent(in) :: inits
      integer, intent(in), optional :: verbose
      class(base_layer_type), allocatable :: layer

      allocate(layer, source=input_layer_type(input_shape=[1]))
    end function create_dummy_meta_layer

  end subroutine run_test_io_registry_extensibility
end module test_io_registry_extensibility_case
