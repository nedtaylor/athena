module test_batchnorm_io_state_case
  use coreutils, only: real32
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__batchnorm2d_layer, only: batchnorm2d_layer_type
  use athena__optimiser, only: base_optimiser_type
  use athena__onnx, only: write_onnx, read_onnx
  use athena__base_layer, only: batch_layer_type
  use diffstruc, only: array_type
  use athena__misc_types, only: ATHENA_ONNX_OK
  implicit none
  private
  public :: run_test_batchnorm_io_state
contains
  subroutine run_test_batchnorm_io_state()
    type(network_type) :: network, text_network, onnx_network, old_network
    real(real32) :: input_data(2,2,2,1)
    real(real32), allocatable :: reference_output(:,:), text_output(:,:)
    real(real32), allocatable :: onnx_output(:,:), old_output(:,:)
    real(real32), dimension(2) :: gamma, beta, mean_value, variance_value
    real(real32) :: zeros_value(2), ones_value(2)
    integer :: status, unit
    logical :: success, found
    character(512) :: errmsg
    type(array_type), dimension(16,1) :: live_inputs
    integer :: live_input_count = 0

    character(*), parameter :: text_file = "test_batchnorm_io_state.txt"
    character(*), parameter :: old_file = "test_batchnorm_io_state_old.txt"
    character(*), parameter :: onnx_file = "test_batchnorm_io_state.json"

    success = .true.
    gamma = [1.5_real32, -0.75_real32]
    beta = [0.25_real32, -0.5_real32]
    mean_value = [0.4_real32, -0.3_real32]
    variance_value = [1.2_real32, 0.8_real32]
    zeros_value = 0._real32
    ones_value = 1._real32

    !----------------------------------------------------------------------------
    ! Deterministic input
    !----------------------------------------------------------------------------
    input_data(:,:,:,1) = reshape( &
         [1._real32, 2._real32, 3._real32, 4._real32, &
              5._real32, 6._real32, 7._real32, 8._real32], &
         [2, 2, 2] &
    )

    !----------------------------------------------------------------------------
    ! Build and compile a 2D batchnorm network
    !----------------------------------------------------------------------------
    call network%add(input_layer_type(input_shape=[2,2,2]))
    call network%add(batchnorm2d_layer_type( &
         input_shape = [2,2,2], &
         momentum = 0._real32, &
         epsilon = 1.E-5_real32, &
         gamma_initialiser = "ones", &
         beta_initialiser = "zeros", &
         moving_mean_initialiser = "zeros", &
         moving_variance_initialiser = "ones" &
    ))
    call compile_network(network)
    call set_batchnorm_state(network, gamma, beta, mean_value, variance_value)
    call network%set_inference_mode()
    reference_output = evaluate_network(network)

    !----------------------------------------------------------------------------
    ! Text round-trip
    !----------------------------------------------------------------------------
    call network%print(text_file)
    call text_network%read(text_file)
    call compile_network(text_network)
    call text_network%set_inference_mode()
    text_output = evaluate_network(text_network)

    call require_batchnorm_state( &
         text_network, gamma, beta, mean_value, variance_value, success)
    call require_same_output( &
         text_output, reference_output, "text round-trip", success)

    !----------------------------------------------------------------------------
    ! ONNX round-trip
    !----------------------------------------------------------------------------
    call write_onnx(onnx_file, network, status=status, errmsg=errmsg)
    if(status.ne.ATHENA_ONNX_OK)then
       success = .false.
       write(0,*) "write_onnx failed: ", trim(errmsg)
    end if
    if(file_contains(onnx_file, '"Unknown"'))then
       success = .false.
       write(0,*) "exported ONNX JSON contains an Unknown op"
    end if

    onnx_network = read_onnx(onnx_file, status=status, errmsg=errmsg)
    if(status.ne.ATHENA_ONNX_OK)then
       success = .false.
       write(0,*) "read_onnx failed: ", trim(errmsg)
    else
       call compile_network(onnx_network)
       call onnx_network%set_inference_mode()
       onnx_output = evaluate_network(onnx_network)
       call require_batchnorm_state( &
            onnx_network, gamma, beta, mean_value, variance_value, success)
       call require_same_output( &
            onnx_output, reference_output, "ONNX round-trip", success)
    end if

    !----------------------------------------------------------------------------
    ! Old-format text file without MOVING_MEAN/MOVING_VARIANCE
    !----------------------------------------------------------------------------
    call strip_moving_blocks(text_file, old_file)
    call old_network%read(old_file)
    call compile_network(old_network)
    call old_network%set_inference_mode()
    old_output = evaluate_network(old_network)

    found = .false.
    call find_batchnorm_layer(old_network, found, &
         mean_check=zeros_value, variance_check=ones_value, success=success)
    if(.not.found)then
       success = .false.
       write(0,*) "old-format text read did not restore a batchnorm layer"
    end if
    if(size(old_output,dim=1).ne.size(reference_output,dim=1))then
       success = .false.
       write(0,*) "old-format text read produced an unexpected output shape"
    end if

    !----------------------------------------------------------------------------
    ! Clean up
    !----------------------------------------------------------------------------
    call delete_if_exists(text_file)
    call delete_if_exists(old_file)
    call delete_if_exists(onnx_file)

    if(success)then
       write(*,*) 'test_batchnorm_io_state passed all tests'
    else
       write(0,*) 'test_batchnorm_io_state failed one or more tests'
       stop 1
    end if

  contains

    function evaluate_network(net) result(output)
      type(network_type), intent(inout) :: net
      real(real32), allocatable :: output(:,:)
      integer :: leaf_id

      live_input_count = live_input_count + 1
      call live_inputs(live_input_count,1)%allocate(array_shape=[2,2,2,1])
      call live_inputs(live_input_count,1)%set(reshape(input_data, [2,2,2]))
      call net%forward(live_inputs(live_input_count:live_input_count,1:1))
      leaf_id = net%auto_graph%vertex(net%leaf_vertices(1))%id
      allocate(output, source=net%model(leaf_id)%layer%output(1,1)%val)

    end function evaluate_network

    subroutine compile_network(net)
      type(network_type), intent(inout) :: net

      call net%compile( &
           optimiser = base_optimiser_type(learning_rate=0.01_real32), &
           loss_method = "mse" &
      )
      call net%set_batch_size(1)

    end subroutine compile_network

    subroutine set_batchnorm_state(net, gamma, beta, mean_value, variance_value)
      type(network_type), intent(inout) :: net
      real(real32), intent(in) :: gamma(:), beta(:)
      real(real32), intent(in) :: mean_value(:), variance_value(:)
      integer :: i, nc

      do i = 1, size(net%model)
         select type(layer => net%model(i)%layer)
         class is(batch_layer_type)
            nc = layer%num_channels
            layer%params(1)%val(1:nc,1) = gamma(1:nc)
            layer%params(1)%val(nc+1:2*nc,1) = beta(1:nc)
            layer%mean(1:nc) = mean_value(1:nc)
            layer%variance(1:nc) = variance_value(1:nc)
         end select
      end do

    end subroutine set_batchnorm_state

    subroutine require_batchnorm_state(net, gamma, beta, mean_value, &
         variance_value, success)
      type(network_type), intent(inout) :: net
      real(real32), intent(in) :: gamma(:), beta(:)
      real(real32), intent(in) :: mean_value(:), variance_value(:)
      logical, intent(inout) :: success

      call find_batchnorm_layer(net, success=success, &
           gamma_check=gamma, beta_check=beta, &
           mean_check=mean_value, variance_check=variance_value)

    end subroutine require_batchnorm_state

    subroutine find_batchnorm_layer(net, found, gamma_check, beta_check, &
         mean_check, variance_check, success)
      type(network_type), intent(inout) :: net
      logical, intent(out), optional :: found
      real(real32), intent(in), optional :: gamma_check(:), beta_check(:)
      real(real32), intent(in), optional :: mean_check(:), variance_check(:)
      logical, intent(inout), optional :: success
      integer :: i, nc
      logical :: layer_found, state_ok

      layer_found = .false.
      state_ok = .true.
      do i = 1, size(net%model)
         select type(layer => net%model(i)%layer)
         class is(batch_layer_type)
            layer_found = .true.
            nc = layer%num_channels
            if(present(gamma_check))then
               if(any(abs(layer%params(1)%val(1:nc,1)-gamma_check(1:nc)) &
                    .gt.1.E-5_real32)) state_ok = .false.
            end if
            if(present(beta_check))then
               if(any(abs(layer%params(1)%val(nc+1:2*nc,1)-beta_check(1:nc)) &
                    .gt.1.E-5_real32)) state_ok = .false.
            end if
            if(present(mean_check))then
               if(any(abs(layer%mean(1:nc)-mean_check(1:nc)) &
                    .gt.1.E-5_real32)) state_ok = .false.
            end if
            if(present(variance_check))then
               if(any(abs(layer%variance(1:nc)-variance_check(1:nc)) &
                    .gt.1.E-5_real32)) state_ok = .false.
            end if
         end select
      end do

      if(present(found)) found = layer_found
      if(present(success))then
         if(.not.layer_found)then
            success = .false.
            write(0,*) "batchnorm layer not found"
         end if
         if(.not.state_ok)then
            success = .false.
            write(0,*) "batchnorm state does not match expected values"
         end if
      end if

    end subroutine find_batchnorm_layer

    subroutine require_same_output(output, reference, label, success)
      real(real32), intent(in) :: output(:,:), reference(:,:)
      character(*), intent(in) :: label
      logical, intent(inout) :: success

      if(size(output,dim=1).ne.size(reference,dim=1) .or. &
           size(output,dim=2).ne.size(reference,dim=2))then
         success = .false.
         write(0,*) trim(label), " output shape changed"
      elseif(any(abs(output-reference).gt.1.E-4_real32))then
         success = .false.
         write(0,*) trim(label), " output changed"
      end if

    end subroutine require_same_output

    subroutine strip_moving_blocks(infile, outfile)
      character(*), intent(in) :: infile, outfile
      integer :: in_unit, out_unit, stat
      character(1024) :: line
      logical :: skipping

      skipping = .false.
      open(newunit=in_unit, file=infile, status="old", action="read")
      open(newunit=out_unit, file=outfile, status="replace", action="write")
      do
         read(in_unit,'(A)',iostat=stat) line
         if(stat.ne.0) exit
         if(trim(adjustl(line)).eq."MOVING_MEAN" .or. &
              trim(adjustl(line)).eq."MOVING_VARIANCE")then
            skipping = .true.
            cycle
         end if
         if(skipping)then
            if(index(trim(adjustl(line)), "END MOVING") .eq. 1) skipping = .false.
            cycle
         end if
         write(out_unit,'(A)') trim(line)
      end do
      close(in_unit)
      close(out_unit)

    end subroutine strip_moving_blocks

    logical function file_contains(path, needle)
      character(*), intent(in) :: path, needle
      integer :: funit, fstat
      character(131072) :: line

      file_contains = .false.
      open(newunit=funit, file=path, status="old", action="read")
      do
         read(funit,'(A)',iostat=fstat) line
         if(fstat.ne.0) exit
         if(index(line, needle).gt.0)then
            file_contains = .true.
            exit
         end if
      end do
      close(funit)

    end function file_contains

    subroutine delete_if_exists(path)
      character(*), intent(in) :: path
      integer :: funit
      logical :: exists

      inquire(file=path, exist=exists)
      if(exists)then
         open(newunit=funit, file=path)
         close(funit, status="delete")
      end if

    end subroutine delete_if_exists

  end subroutine run_test_batchnorm_io_state
end module test_batchnorm_io_state_case
