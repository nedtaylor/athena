module test_orthogonal_attention_layer_case
  use athena__base_layer, only: base_layer_type
  use athena__orthogonal_attention_layer, only: read_orthogonal_attention_layer, &
       orthogonal_attention_layer_type
  use athena__diffstruc_extd, only: softplus
  use diffstruc, only: array_type, squared
  use diffstruc, only: diff_sum => sum
  use coreutils, only: real32
#include "ifx_compat.h"
  implicit none
  private
  public :: run_test_orthogonal_attention_layer
contains
  subroutine run_test_orthogonal_attention_layer()
    !! Tests for the Orthogonal Attention layer
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite


    class(base_layer_type), allocatable :: layer1, layer2, layer3
    class(base_layer_type), allocatable :: read_layer
    integer :: unit
    logical :: success = .true.


!-------------------------------------------------------------------------------
! Deterministic seed so randomised parameters and inputs are reproducible
!-------------------------------------------------------------------------------
    block
      integer :: seed_size
      integer, allocatable :: seed(:)
      call random_seed(size=seed_size)
      allocate(seed(seed_size))
      seed = 20261129
      call random_seed(put=seed)
      deallocate(seed)
    end block


!-------------------------------------------------------------------------------
! Test 1: basic layer construction
!-------------------------------------------------------------------------------
    write(*,*) "Test 1: layer construction..."
    layer1 = orthogonal_attention_layer_type( &
         num_inputs=8, num_outputs=6, num_basis=3)

    if(layer1%name .ne. 'orthogonal_attention')then
       success = .false.
       write(0,*) 'orthogonal_attention layer has wrong name: '// &
            trim(layer1%name)
    end if

    if(any(layer1%input_shape .ne. [8]))then
       success = .false.
       write(0,*) 'orthogonal_attention layer has wrong input_shape'
    end if

    if(any(layer1%output_shape .ne. [6]))then
       success = .false.
       write(0,*) 'orthogonal_attention layer has wrong output_shape'
    end if

    select type(layer1)
    type is(orthogonal_attention_layer_type)
       if(layer1%num_inputs .ne. 8)then
          success = .false.
          write(0,*) 'layer has wrong num_inputs'
       end if
       if(layer1%num_outputs .ne. 6)then
          success = .false.
          write(0,*) 'layer has wrong num_outputs'
       end if
       if(layer1%num_basis .ne. 3)then
          success = .false.
          write(0,*) 'layer has wrong num_basis'
       end if
       if(size(layer1%params) .ne. 4)then
          success = .false.
          write(0,'("layer has wrong number of params: ",I0)') &
               size(layer1%params)
       end if
       ! num_params = 8*3 + 3 + 6*8 + 6
       !            = 24 + 3 + 48 + 6 = 81
       if(layer1%num_params .ne. 81)then
          success = .false.
          write(0,'("layer has wrong num_params: ",I0)') &
               layer1%num_params
       end if
       ! Check phi basis is allocated
       block
         type(array_type) IFX_TEST_SAVE :: phi
         phi = layer1%get_bases()
         if(.not.phi%allocated)then
            success = .false.
            write(0,*) 'phi not allocated'
         end if
       end block
    class default
       success = .false.
       write(0,*) 'layer1 has wrong type'
    end select


!-------------------------------------------------------------------------------
! Test 2: orthogonality of basis
!-------------------------------------------------------------------------------
    write(*,*) "Test 2: orthogonality of basis..."

    select type(layer1)
    type is(orthogonal_attention_layer_type)
       block
         integer :: n, k, i, j
         real(real32), allocatable :: Q(:,:), QtQ(:,:)
         real(real32) :: metric, val
         type(array_type) IFX_TEST_SAVE :: phi

         n = layer1%num_inputs
         k = layer1%num_basis
         allocate(Q(n, k), QtQ(k, k))
         phi = layer1%get_bases()
         Q = reshape(phi%val(:,1), [n, k])
         QtQ = matmul(transpose(Q), Q)
         metric = 0.0_real32
         do j = 1, k
            do i = 1, k
               if(i .eq. j)then
                  val = abs(QtQ(i,j) - 1.0_real32)
               else
                  val = abs(QtQ(i,j))
               end if
               if(val .gt. metric) metric = val
            end do
         end do
         write(*,'("  Orthogonality metric max(|Q^T Q - I|) = ",ES12.5)') &
              metric
         if(metric .gt. 1.0e-5_real32)then
            success = .false.
            write(0,'("Basis not orthogonal! metric = ",ES12.5)') metric
         end if
         deallocate(Q, QtQ)
       end block
    end select


!-------------------------------------------------------------------------------
! Test 3: deferred initialisation
!-------------------------------------------------------------------------------
    write(*,*) "Test 3: deferred initialisation..."
    layer2 = orthogonal_attention_layer_type( &
         num_outputs=4, num_basis=2)
    call layer2%init(layer1%output_shape)

    if(any(layer2%input_shape .ne. [6]))then
       success = .false.
       write(0,*) 'deferred layer has wrong input_shape'
    end if
    if(any(layer2%output_shape .ne. [4]))then
       success = .false.
       write(0,*) 'deferred layer has wrong output_shape'
    end if


!-------------------------------------------------------------------------------
! Test 4: no-bias layer
!-------------------------------------------------------------------------------
    write(*,*) "Test 4: no-bias layer..."
    layer3 = orthogonal_attention_layer_type( &
         num_inputs=4, num_outputs=4, num_basis=2, use_bias=.false.)

    select type(layer3)
    type is(orthogonal_attention_layer_type)
       if(layer3%use_bias)then
          success = .false.
          write(0,*) 'no-bias layer has use_bias = T'
       end if
       if(size(layer3%params) .ne. 3)then
          success = .false.
          write(0,'("no-bias layer has wrong number of params: ",I0)') &
               size(layer3%params)
       end if
    class default
       success = .false.
       write(0,*) 'layer3 has wrong type'
    end select


!-------------------------------------------------------------------------------
! Test 5: forward pass shape correctness
!-------------------------------------------------------------------------------
    write(*,*) "Test 5: forward pass..."
    layer1 = orthogonal_attention_layer_type( &
         num_inputs=6, num_outputs=4, num_basis=3, &
         use_bias=.true., activation="none")

    block
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      call inp(1,1)%allocate([6, 1], source=1.0_real32)
      call layer1%forward(inp)
      if(any(layer1%output(1,1)%shape .ne. [4]))then
         success = .false.
         write(0,*) 'forward pass produced wrong output shape'
      end if
      call inp(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 6: forward pass with activation
!-------------------------------------------------------------------------------
    write(*,*) "Test 6: forward pass with activation..."
    layer1 = orthogonal_attention_layer_type( &
         num_inputs=6, num_outputs=4, num_basis=3, &
         use_bias=.true., activation="relu")

    block
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      call inp(1,1)%allocate([6, 2], source=0.5_real32)
      call layer1%forward(inp)
      if(any(layer1%output(1,1)%shape .ne. [4]))then
         success = .false.
         write(0,*) 'forward pass with activation produced wrong output shape'
      end if
      call inp(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 6b: per-mode positive gain and residual
!-------------------------------------------------------------------------------
    write(*,*) "Test 6b: per-mode positive gain..."

    block
      type(orthogonal_attention_layer_type) :: attn
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      real(real32) :: ln2, sp1, spm1
      real(real32) :: expected(2,2)

      attn = orthogonal_attention_layer_type( &
           num_inputs=2, num_outputs=2, num_basis=2, &
           use_bias=.true., activation='none')

      ! B = I, W = I, b = 0
      attn%params(1)%val(:,1) = &
           [1.0_real32, 0.0_real32, 0.0_real32, 1.0_real32]
      attn%params(2)%val(:,1) = 0.0_real32
      attn%params(3)%val(:,1) = &
           [1.0_real32, 0.0_real32, 0.0_real32, 1.0_real32]
      attn%params(4)%val(:,1) = 0.0_real32

      call inp(1,1)%allocate([2, 1])
      inp(1,1)%val(:,1) = [1.0_real32, 2.0_real32]

      ! mu = 0 -> g = log(2); c~ = u + log(2)*u
      call attn%forward(inp)
      ln2 = log(2.0_real32)
      if( &
           maxval(abs( &
                attn%output(1,1)%val(:,1) - &
                [1.0_real32 + ln2, 2.0_real32 + 2.0_real32*ln2] &
           )) .ge. 1.e-5_real32 &
      )then
         success = .false.
         write(0,*) 'per-mode gain (mu=0) produced wrong output'
         write(0,*) 'expected [1+ln2, 2+2ln2], got ', &
              attn%output(1,1)%val(:,1)
      end if

      ! mu = [1, -1] -> per-mode softplus gains
      attn%params(2)%val(:,1) = [1.0_real32, -1.0_real32]
      call attn%forward(inp)
      sp1 = log(1.0_real32 + exp(1.0_real32))
      spm1 = log(1.0_real32 + exp(-1.0_real32))
      if( &
           maxval(abs( &
                attn%output(1,1)%val(:,1) - &
                [1.0_real32 + sp1, 2.0_real32 + 2.0_real32*spm1] &
           )) .ge. 1.e-5_real32 &
      )then
         success = .false.
         write(0,*) 'per-mode gain (mu=[1,-1]) produced wrong output'
         write(0,*) 'expected [1+softplus(1), 2+2*softplus(-1)], got ', &
              attn%output(1,1)%val(:,1)
      end if

      ! batch=2, non-identity W: out = W((1+softplus(mu))*u)
      attn%params(3)%val(:,1) = &
           [1.0_real32, 3.0_real32, 2.0_real32, 1.0_real32]
      call inp(1,1)%deallocate()
      call inp(1,1)%allocate([2, 2])
      inp(1,1)%val(:,1) = [1.0_real32, 2.0_real32]
      inp(1,1)%val(:,2) = [3.0_real32, 4.0_real32]
      call attn%forward(inp)

      expected(1,1) = 7.5663085_real32
      expected(2,1) = 9.5663085_real32
      expected(1,2) = 17.4458787_real32
      expected(2,2) = 26.0724021_real32
      if(maxval(abs(attn%output(1,1)%val - expected)) .ge. 1.e-4_real32)then
         success = .false.
         write(0,*) 'batch=2 non-identity W produced wrong output'
         write(0,*) 'expected ', expected
         write(0,*) 'got ', attn%output(1,1)%val
      end if

      call inp(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 6c: softplus stability
!-------------------------------------------------------------------------------
    write(*,*) "Test 6c: softplus stability..."

    block
      type(array_type) IFX_TEST_SAVE :: x
      type(array_type), pointer :: y

      call x%allocate([3, 1])
      x%val(:,1) = [-100.0_real32, 0.0_real32, 100.0_real32]
      y => softplus(x)

      if(abs(y%val(1,1)) .ge. 1.e-6_real32)then
         success = .false.
         write(0,*) 'softplus(-100) is not close to zero'
      end if
      if(abs(y%val(2,1) - log(2.0_real32)) .ge. 1.e-6_real32)then
         success = .false.
         write(0,*) 'softplus(0) is not log(2)'
      end if
      if(abs(y%val(3,1) - 100.0_real32) .ge. 1.e-4_real32)then
         success = .false.
         write(0,*) 'softplus(100) is not close to 100'
      end if
      if(.not. all(ieee_is_finite(y%val)))then
         success = .false.
         write(0,*) 'softplus produced non-finite values'
      end if

      call x%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 7: file I/O
!-------------------------------------------------------------------------------
    write(*,*) "Test 7: file I/O..."

    block
      type(orthogonal_attention_layer_type) :: orig
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      real(real32), allocatable :: out_orig(:,:), out_read(:,:)
      integer :: ip

      orig = orthogonal_attention_layer_type( &
           num_inputs=5, num_outputs=3, num_basis=2, &
           activation="relu")
      orig%params(2)%val(:,1) = [0.3_real32, -0.7_real32]

      open(newunit=unit, file='test_orthogonal_attention_layer.txt', &
           status='replace', action='write')
      write(unit,'(A)') 'ORTHOGONAL_ATTENTION'
      call orig%print_to_unit(unit)
      write(unit,'(A)') 'END ORTHOGONAL_ATTENTION'
      close(unit)

      open(newunit=unit, file='test_orthogonal_attention_layer.txt', &
           status='old', action='read')
      block
        character(256) :: buffer
        read(unit,'(A)') buffer   ! Read header
      end block
      read_layer = read_orthogonal_attention_layer(unit)
      close(unit, status='delete')

      select type(rl => read_layer)
      type is(orthogonal_attention_layer_type)
         if(rl%num_inputs .ne. 5)then
            success = .false.
            write(0,*) 'read layer has wrong num_inputs'
         end if
         if(rl%num_outputs .ne. 3)then
            success = .false.
            write(0,*) 'read layer has wrong num_outputs'
         end if
         if(rl%num_basis .ne. 2)then
            success = .false.
            write(0,*) 'read layer has wrong num_basis'
         end if
         if(rl%activation%name .ne. 'relu')then
            success = .false.
            write(0,*) 'read layer has wrong activation: '//rl%activation%name
         end if
         if(size(rl%params) .ne. size(orig%params))then
            success = .false.
            write(0,*) 'read layer has wrong number of params'
         else
            do ip = 1, size(orig%params)
               if(maxval(abs(rl%params(ip)%val(:,1) - &
                    orig%params(ip)%val(:,1))) .gt. 1.e-5_real32)then
                  success = .false.
                  write(0,'("read layer has wrong params(",I0,")")') ip
               end if
            end do
         end if

         call inp(1,1)%allocate([5, 1], source=0.25_real32)
         call orig%forward(inp)
         out_orig = orig%output(1,1)%val
         call rl%forward(inp)
         out_read = rl%output(1,1)%val
         if(maxval(abs(out_orig - out_read)) .gt. 1.e-5_real32)then
            success = .false.
            write(0,*) 'read layer changed forward output'
         end if
         call inp(1,1)%deallocate()
      class default
         success = .false.
         write(0,*) 'read_layer has wrong type'
      end select
    end block


!-------------------------------------------------------------------------------
! Test 8: finite-difference gradient check
!-------------------------------------------------------------------------------
    write(*,*) "Test 8: finite-difference gradients..."
    call run_gradient_check(success)


!-------------------------------------------------------------------------------
! Final result
!-------------------------------------------------------------------------------
    write(*,*)
    if(success)then
       write(*,*) "All orthogonal_attention_layer tests passed."
    else
       write(*,*) "Some orthogonal_attention_layer tests FAILED."
       stop 1
    end if

  contains

!-------------------------------------------------------------------------------
! finite-difference check of the orthogonal attention value partials
!-------------------------------------------------------------------------------
    subroutine run_gradient_check(success)
      implicit none
      logical, intent(inout) :: success
      type(orthogonal_attention_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE :: xin(1,1)
      type(array_type), pointer :: loss
      integer, parameter :: n_in = 3, n_out = 2, k = 2, batch = 2
      real(real32), allocatable :: x0(:,:), ana_x(:,:), p0(:,:), pa(:,:)
      integer :: np(4), ip, i, s, fails
      real(real32) :: eps, num
      real(8) :: num_loss

      eps = 1.E-3_real32
      fails = 0

      layer = orthogonal_attention_layer_type( &
           num_inputs=n_in, num_outputs=n_out, num_basis=k, &
           use_bias=.true., activation="none")

      call xin(1,1)%allocate(array_shape=[n_in,batch])
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      call random_number(xin(1,1)%val)
      call random_number(layer%params(1)%val)
      layer%params(1)%val = (layer%params(1)%val - 0.5_real32) * 0.2_real32
      call random_number(layer%params(2)%val)
      layer%params(2)%val = (layer%params(2)%val - 0.5_real32) * 0.4_real32
      call random_number(layer%params(3)%val)
      layer%params(3)%val = (layer%params(3)%val - 0.5_real32) * 0.2_real32
      call random_number(layer%params(4)%val)
      layer%params(4)%val = (layer%params(4)%val - 0.5_real32) * 0.1_real32

      ! analytic gradients
      call layer%forward(xin)
      loss => diff_sum(squared(layer%output(1,1)))
      call loss%grad_reverse()

      allocate(x0(n_in,batch), ana_x(n_in,batch))
      x0 = xin(1,1)%val
      if(.not.associated(xin(1,1)%grad))then
         success = .false.
         write(0,*) 'orthogonal_attention input gradient was not accumulated'
         deallocate(x0, ana_x)
         if(associated(loss)) call loss%release_expression()
         call xin(1,1)%deallocate()
         return
      end if
      ana_x = xin(1,1)%grad%val

      np = [ size(layer%params(1)%val), size(layer%params(2)%val), &
           size(layer%params(3)%val), size(layer%params(4)%val) ]
      allocate(p0(maxval(np),4), pa(maxval(np),4))
      p0 = 0.0_real32
      pa = 0.0_real32
      do ip = 1, 4
         if(.not.associated(layer%params(ip)%grad))then
            success = .false.
            write(0,'("orthogonal_attention missing parameter gradient for ", &
                 &"params(",I0,")")') ip
            deallocate(p0, pa, x0, ana_x)
            if(associated(loss)) call loss%release_expression()
            call xin(1,1)%deallocate()
            return
         end if
         p0(1:np(ip),ip) = layer%params(ip)%val(:,1)
         pa(1:np(ip),ip) = layer%params(ip)%grad%val(:,1)
      end do
      call loss%release_expression()

      ! numeric: parameters
      do ip = 1, 4
         do i = 1, np(ip)
            layer%params(ip)%val(i,1) = p0(i,ip) + eps
            num_loss = numeric_loss(layer, xin)
            layer%params(ip)%val(i,1) = p0(i,ip) - eps
            num_loss = num_loss - numeric_loss(layer, xin)
            layer%params(ip)%val(i,1) = p0(i,ip)
            num = real(num_loss / real(2._8*eps, 8), real32)
            call check_value(pa(i,ip), num, 'parameter', ip, fails)
         end do
      end do

      ! numeric: input
      do s = 1, batch
         do i = 1, n_in
            xin(1,1)%val(i,s) = x0(i,s) + eps
            num_loss = numeric_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s) - eps
            num_loss = num_loss - numeric_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s)
            num = real(num_loss / real(2._8*eps, 8), real32)
            call check_value(ana_x(i,s), num, 'input', s, fails)
         end do
      end do

      if(fails .ne. 0)then
         success = .false.
         write(0,'("orthogonal_attention finite-difference failures: ",I0)') &
              fails
      end if

      deallocate(x0, ana_x, p0, pa)
      call xin(1,1)%deallocate()

    end subroutine run_gradient_check

!-------------------------------------------------------------------------------
    real(8) function numeric_loss(layer, xin) result(l)
      implicit none
      type(orthogonal_attention_layer_type), intent(inout) :: layer
      type(array_type), intent(in) :: xin(1,1)
      call layer%forward(xin)
      l = sum(real(layer%output(1,1)%val, 8)**2)
    end function numeric_loss

!-------------------------------------------------------------------------------
    subroutine check_value(analytic, numeric, name, case_id, fails)
      implicit none
      real(real32), intent(in) :: analytic, numeric
      character(len=*), intent(in) :: name
      integer, intent(in) :: case_id
      integer, intent(inout) :: fails
      real(real32) :: rel
      rel = abs(analytic - numeric) / max(1.E-4_real32, abs(numeric))
      if(rel > 5.E-2_real32)then
         fails = fails + 1
         if(fails <= 5) &
              write(0,'("grad mismatch case ",I0," ",A,&
                   &" analytic=",E12.4," numeric=",E12.4)') &
              case_id, name, analytic, numeric
      end if
    end subroutine check_value

  end subroutine run_test_orthogonal_attention_layer
end module test_orthogonal_attention_layer_case
