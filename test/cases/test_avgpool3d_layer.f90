module test_avgpool3d_layer_case
  use coreutils, only: real32
  use athena__base_layer, only: base_layer_type, learnable_layer_type
  use athena__avgpool3d_layer, only: read_avgpool3d_layer, avgpool3d_layer_type
  use diffstruc, only: array_type, operator(+), operator(-)
  implicit none
  private
  public :: run_test_avgpool3d_layer
contains
  subroutine run_test_avgpool3d_layer()
    class(base_layer_type), allocatable, target :: pool_layer
    class(base_layer_type), allocatable :: read_layer
    integer, parameter :: num_channels = 3, pool = 3, stride = 3, width = 9
    integer :: unit
    real, parameter :: tol = 1.E-7
    logical :: success = .true.
    type(array_type) :: input(1,1), di_compare(1,1)
    type(array_type), pointer :: output, gradient

    integer :: i, j, k, c, output_width, max_loc
    integer :: ip1, jp1, kp1
    real, parameter :: max_value = 3.0


    !! set up avgpool3d layer
    pool_layer = avgpool3d_layer_type( &
         pool_size = pool, &
         stride = stride &
    )

    !! check layer name
    if(.not. pool_layer%name .eq. 'avgpool3d')then
       success = .false.
       write(0,*) 'avgpool3d layer has wrong name'
    end if


!-------------------------------------------------------------------------------
! check layer type
!-------------------------------------------------------------------------------
    select type(pool_layer)
    type is(avgpool3d_layer_type)
       !! check pool size
       if(any(pool_layer%pool .ne. pool))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong pool size'
       end if

       !! check stride size
       if(any(pool_layer%strd .ne. stride))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong stride size'
       end if

       !! check input shape allocated
       if(allocated(pool_layer%input_shape))then
          success = .false.
          write(0,*) 'avgpool3d layer shape should not be allocated yet'
       end if
    class default
       success = .false.
       write(0,*) 'avgpool3d layer has wrong type'
    end select


!-------------------------------------------------------------------------------
! initialise width and output width
!-------------------------------------------------------------------------------
    output_width = floor( (width - pool)/real(stride)) + 1
    max_loc = floor(width / 2.0) + mod(width, 2)

    !! initialise sample input
    call input(1,1)%allocate(&
         array_shape=[width, width, width, num_channels, 1], &
         source = 0._real32)
    call input(1,1)%set_requires_grad(.true.)
    do c = 1, num_channels
       input(1,1)%val(&
            max_loc + (max_loc-1)*width + (max_loc-1)*width*width + &
            (c-1)*width*width*width, 1) = max_value
    end do
    pool_layer = avgpool3d_layer_type( &
         pool_size = pool, &
         stride = stride &
    )


!-------------------------------------------------------------------------------
! check layer input and output shape based on input layer
!-------------------------------------------------------------------------------
    call pool_layer%init(input(1,1)%shape)
    select type(pool_layer)
    type is(avgpool3d_layer_type)
       if(any(pool_layer%input_shape .ne. [width,width,width,num_channels]))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong input_shape'
       end if
       if(any(pool_layer%output_shape .ne. &
            [output_width,output_width,output_width,num_channels]))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong output shape', &
               pool_layer%output_shape
          write(0,*) 'expected', &
               [output_width,output_width,output_width,num_channels]
       end if
    end select

    !! run forward pass
    call pool_layer%forward(input)
    output => pool_layer%output(1,1)

    !! check outputs have expected value
    do i = 1, output_width
       do j = 1, output_width
          do k = 1, output_width
             if(  max_loc .ge. (i-1)*stride + 1    .and. &
                  max_loc .le. (i-1)*stride + pool .and. &
                  max_loc .ge. (j-1)*stride + 1    .and. &
                  max_loc .le. (j-1)*stride + pool .and. &
                  max_loc .ge. (k-1)*stride + 1    .and. &
                  max_loc .le. (k-1)*stride + pool )then
                if( abs( &
                     output%val(&
                          i + (j-1)*output_width + &
                          (k-1)*output_width*output_width, 1 &
                     ) - max_value / pool ** 3 &
                ) .gt. 1.E-6 )then
                   success = .false.
                   write(*,*) 'avgpool3d layer forward pass failed, &
                        &max_value/pool**3 expected'
                end if
             else if( abs( output%val(&
                  i + (j-1)*output_width + &
                  (k-1)*output_width*output_width, 1) ) .gt. 1.E-6 )then
                success = .false.
                write(*,*) 'avgpool3d layer forward pass failed, zero expected'
             end if
          end do
       end do
    end do

!-------------------------------------------------------------------------------
! run backward pass
!-------------------------------------------------------------------------------
    gradient => output
    call output%set_requires_grad(.true.)
    output%grad%val = output%val
    call gradient%grad_reverse()
    call di_compare(1,1)%allocate(&
         array_shape=[width,width,width,num_channels,1], source = 0.0)
    do c = 1, num_channels
       do i = 1, output_width
          do j = 1, output_width
             do k = 1, output_width
                do ip1 = (i-1) * stride + 1, (i-1) * stride + pool
                   do jp1 = (j-1) * stride + 1, (j-1) * stride + pool
                      do kp1 = (k-1) * stride + 1, (k-1) * stride + pool
                         di_compare(1,1)%val(&
                              ip1 + (jp1-1)*width + (kp1-1)*width*width + &
                              (c-1)*width*width*width, 1) = &
                              di_compare(1,1)%val(&
                                   ip1 + (jp1-1)*width + (kp1-1)*width*width + &
                                   (c-1)*width*width*width, 1 &
                         ) + &
                              gradient%val(&
                                   i + (j-1)*output_width + &
                                   (k-1)*output_width*output_width, 1) / &
                              real(pool**3)
                      end do
                   end do
                end do
             end do
          end do
       end do
    end do

    !! check gradient has expected value
    if(any(abs(input(1,1)%grad%val(:,1) - di_compare(1,1)%val(:,1)) .gt. &
         tol))then
       success = .false.
       write(*,*) 'avgpool3d layer backward pass failed'
       write(*,*) di_compare(1,1)%val(:,1)
       write(*,*) input(1,1)%grad%val(:,1)
    end if

    !! check backward pass recovers input (with division by pool**3)
    !! https://stats.stackexchange.com/questions/565032/
    !! cnn-upsampling-backprop-gradients-across-average-pooling-layer
    call pool_layer%forward(di_compare)
    output => pool_layer%output(1,1)

    !! check outputs have expected value
    if(any(abs(output%val(:,1) - gradient%val(:,1)) .gt. tol))then
       success = .false.
       write(*,*) 'avgpool3d layer forward pass failed'
       do i = 1, width*width*width
          write(*,'(18(1X,F7.3))') input(1,1)%val(i,1)
       end do
       write(*,*) "----------------------------------------"
       do i = 1, width*width*width
          write(*,'(18(1X,F7.3))') di_compare(1,1)%val(i,1)
       end do
       write(*,*) "----------------------------------------"
       write(*,*) "----------------------------------------"
       do i = 1, output_width*output_width*output_width
          write(*,'(3(1X,F7.5))') gradient%val(i,1)
       end do
       write(*,*) "----------------------------------------"
       do i = 1, output_width*output_width*output_width
          write(*,'(3(1X,F7.5))') output%val(i,1)
       end do

    end if

    !! check expected initialisation of pool and stride
    pool_layer = avgpool3d_layer_type( &
         pool_size = [2, 2, 2], &
         stride = [2, 2, 2] &
    )
    select type(pool_layer)
    type is (avgpool3d_layer_type)
       if(any(pool_layer%pool .ne. [2, 2, 2]))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong pool size'
       end if
       if(any(pool_layer%strd .ne. [2, 2, 2]))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong stride size'
       end if
    end select

    !! check expected initialisation of pool and stride
    pool_layer = avgpool3d_layer_type( &
         pool_size = [4], &
         stride = [4] &
    )
    select type(pool_layer)
    type is (avgpool3d_layer_type)
       if(any(pool_layer%pool .ne. 4))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong pool size'
       end if
       if(any(pool_layer%strd .ne. 4))then
          success = .false.
          write(0,*) 'avgpool3d layer has wrong stride size'
       end if
    end select


!-------------------------------------------------------------------------------
! Test padding functionality
!-------------------------------------------------------------------------------
    write(*,*) "Testing padding functionality..."

    ! Test with "constant" padding
    pool_layer = avgpool3d_layer_type( &
         pool_size = [3, 3, 3], &
         stride = [1, 1, 1], &
         padding = "constant" &
    )

    select type(pool_layer)
    type is(avgpool3d_layer_type)
       ! Check that pad_layer is allocated
       if(.not. allocated(pool_layer%pad_layer))then
          success = .false.
          write(0,*) 'avgpool3d layer pad_layer should be allocated ', &
               'with padding'
       end if
    end select

    ! Test with "valid" padding (no padding)
    pool_layer = avgpool3d_layer_type( &
         pool_size = [3, 3, 3], &
         stride = [1, 1, 1], &
         padding = "valid" &
    )

    select type(pool_layer)
    type is(avgpool3d_layer_type)
       ! Check that pad_layer is not allocated
       if(allocated(pool_layer%pad_layer))then
          success = .false.
          write(0,*) 'avgpool3d layer pad_layer should not be allocated ', &
               'with valid padding'
       end if
    end select


!-------------------------------------------------------------------------------
! Test file I/O operations
!-------------------------------------------------------------------------------
    write(*,*) "Testing file I/O operations..."
    call pool_layer%init(input(1,1)%shape)

    ! Create a temporary file for testing
    open(newunit=unit, file='test_avgpool3d_layer.tmp', &
         status='replace', action='write')

    ! Write layer to file
    write(unit,'("AVGPOOL3D")')
    call pool_layer%print_to_unit(unit)
    write(unit,'("END AVGPOOL3D")')
    close(unit)

    ! Read layer from file
    open(newunit=unit, file='test_avgpool3d_layer.tmp', &
         status='old', action='read')
    read(unit,*) ! Skip first line
    read_layer = read_avgpool3d_layer(unit)
    close(unit)

    ! Check that read layer has correct properties
    select type(read_layer)
    type is (avgpool3d_layer_type)
       if(.not. read_layer%name .eq. 'avgpool3d')then
          success = .false.
          write(0,*) 'read avgpool3d layer has wrong name'
       end if
    class default
       success = .false.
       write(0,*) 'read layer is not avgpool3d_layer_type'
    end select

    ! Clean up temporary file
    open(newunit=unit, file='test_avgpool3d_layer.tmp', status='old')
    close(unit, status='delete')


!-------------------------------------------------------------------------------
! check for any failed tests
!-------------------------------------------------------------------------------
    write(*,*) "----------------------------------------"
    if(success)then
       write(*,*) 'test_avgpool3d_layer passed all tests'
    else
       write(0,*) 'test_avgpool3d_layer failed one or more tests'
       stop 1
    end if

  end subroutine run_test_avgpool3d_layer
end module test_avgpool3d_layer_case
