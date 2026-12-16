module test_router_layer_case
  use coreutils, only: real32
  use athena__router_layer, only: router_layer_type, read_router_layer
  use athena__base_layer, only: base_layer_type
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__optimiser, only: sgd_optimiser_type
  use athena__container_layer, only: &
       list_of_layer_types, allocate_list_of_layer_types
  use diffstruc, only: array_type, squared
  use diffstruc, only: diff_sum => sum
#include "ifx_compat.h"
  implicit none
  private
  public :: run_test_router_layer
contains
  subroutine run_test_router_layer()
    !! Tests for the mixture-of-experts router layer
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite


    logical :: success = .true.
    integer :: unit
    class(base_layer_type), allocatable :: read_layer


!-------------------------------------------------------------------------------
! Deterministic seed so randomised parameters and inputs are reproducible
!-------------------------------------------------------------------------------
    block
      integer :: seed_size
      integer, allocatable :: seed(:)
      call random_seed(size=seed_size)
      allocate(seed(seed_size))
      seed = 20261208
      call random_seed(put=seed)
      deallocate(seed)
    end block


!-------------------------------------------------------------------------------
! Test 1: construction and parameter count
!-------------------------------------------------------------------------------
    write(*,*) "Test 1: layer construction..."
    block
      type(router_layer_type) :: layer

      layer = router_layer_type(num_experts=4, num_inputs=3)

      if(trim(layer%name) .ne. 'router')then
         success = .false.
         write(0,*) 'router layer has wrong name: '//trim(layer%name)
      end if
      if(trim(layer%type) .ne. 'rout')then
         success = .false.
         write(0,*) 'router layer has wrong type'
      end if
      if(layer%num_experts .ne. 4 .or. layer%num_inputs .ne. 3)then
         success = .false.
         write(0,*) 'router layer has wrong dimensions'
      end if
      if(layer%top_k .ne. 0 .or. abs(layer%temperature - 1.0_real32) .gt. &
           1.0e-6_real32)then
         success = .false.
         write(0,*) 'router layer has wrong default hyperparameters'
      end if
      if(.not.layer%use_bias .or. layer%use_noise)then
         success = .false.
         write(0,*) 'router layer has wrong default bias/noise flags'
      end if
      if(any(layer%input_shape .ne. [3]))then
         success = .false.
         write(0,*) 'router layer has wrong input_shape'
      end if
      if(any(layer%output_shape .ne. [4]))then
         success = .false.
         write(0,*) 'router layer has wrong output_shape'
      end if
      if(layer%num_params .ne. 4*3 + 4)then
         success = .false.
         write(0,'("router layer has wrong num_params: ",I0)') layer%num_params
      end if
      if(size(layer%params) .ne. 2)then
         success = .false.
         write(0,*) 'router layer has wrong number of params'
      end if
      if(any(layer%params(1)%shape .ne. [4,3]))then
         success = .false.
         write(0,*) 'router weight shape is wrong'
      end if
      if(any(layer%params(2)%shape .ne. [4]))then
         success = .false.
         write(0,*) 'router bias shape is wrong'
      end if
    end block


!-------------------------------------------------------------------------------
! Test 1b: rank-2 token metadata
!-------------------------------------------------------------------------------
    write(*,*) "Test 1b: rank-2 token metadata..."
    block
      type(router_layer_type) :: layer
      real(real32), allocatable :: x(:,:), gates(:,:)

      layer = router_layer_type(num_experts=4)
      call layer%init(input_shape=[3,5])

      if(layer%input_rank .ne. 2)then
         success = .false.
         write(0,*) 'rank-2 router has wrong input_rank'
      end if
      if(layer%output_rank .ne. 2)then
         success = .false.
         write(0,*) 'rank-2 router has wrong output_rank'
      end if
      if(any(layer%input_shape .ne. [3,5]))then
         success = .false.
         write(0,*) 'rank-2 router has wrong input_shape'
      end if
      if(any(layer%output_shape .ne. [4,5]))then
         success = .false.
         write(0,*) 'rank-2 router has wrong output_shape'
      end if

      allocate(x(3,5))
      call random_number(x)
      call forward_router(layer, x, gates)
      if(any(shape(gates) .ne. [4,5]))then
         success = .false.
         write(0,*) 'rank-2 router forward has wrong shape'
      end if
      deallocate(x, gates)

      ! Re-initialisation from an existing rank-1 layer must update the metadata
      layer = router_layer_type(num_experts=4, num_inputs=3)
      call layer%init(input_shape=[3,5])
      if(layer%input_rank .ne. 2 .or. layer%output_rank .ne. 2 .or. &
           any(layer%output_shape .ne. [4,5]))then
         success = .false.
         write(0,*) 'rank-2 re-initialisation did not update the metadata'
      end if
    end block


!-------------------------------------------------------------------------------
! Test 2: dense softmax gates sum to one
!-------------------------------------------------------------------------------
    write(*,*) "Test 2: dense softmax gates..."
    block
      type(router_layer_type) :: layer
      real(real32), allocatable :: x(:,:), gates(:,:)
      real(real32) :: W(4,3), b(4)

      W = reshape([ &
           0.10_real32, 0.20_real32, -0.30_real32, 0.15_real32, &
           -0.25_real32, 0.05_real32, 0.30_real32, 0.10_real32, &
           -0.10_real32, 0.20_real32, 0.25_real32, -0.15_real32 &
      ], [4,3])
      b = [0.05_real32, -0.10_real32, 0.02_real32, 0.00_real32]

      layer = router_layer_type(num_experts=4, num_inputs=3)
      call layer%params(1)%set(W)
      call layer%params(2)%set(b)

      allocate(x(3,2))
      x(:,1) = [0.10_real32, 0.20_real32, -0.30_real32]
      x(:,2) = [1.00_real32, -0.50_real32, 0.25_real32]
      call forward_router(layer, x, gates)

      if(any(shape(gates) .ne. [4,2]))then
         success = .false.
         write(0,*) 'dense router output has wrong shape'
      end if
      if(any(abs(sum(gates,dim=1) - 1.0_real32) .gt. 1.0e-5_real32))then
         success = .false.
         write(0,*) 'dense router gates do not sum to one'
      end if
      if(any(gates .lt. 0.0_real32))then
         success = .false.
         write(0,*) 'dense router produced negative gates'
      end if

      deallocate(x, gates)
    end block


!-------------------------------------------------------------------------------
! Test 3: top-k selection and renormalisation
!-------------------------------------------------------------------------------
    write(*,*) "Test 3: top-k gates..."
    block
      type(router_layer_type) :: layer
      real(real32), allocatable :: x(:,:), gates(:,:)
      real(real32) :: W(4,3), b(4), logits(4)
      integer :: e, s, kk, idx(1), nonzeros
      logical :: mask(4)

      W = reshape([ &
           0.05_real32, 0.02_real32, 0.01_real32, &
           0.10_real32, 0.03_real32, 0.02_real32, &
           0.20_real32, 0.04_real32, 0.03_real32, &
           0.40_real32, 0.05_real32, 0.04_real32 &
      ], [4,3])
      b = [0.0_real32, 0.0_real32, 0.0_real32, 0.0_real32]

      layer = router_layer_type( &
           num_experts=4, num_inputs=3, top_k=2)
      call layer%params(1)%set(W)
      call layer%params(2)%set(b)

      allocate(x(3,2))
      x(:,1) = [1.0_real32, 0.5_real32, 0.25_real32]
      x(:,2) = [0.2_real32, 1.0_real32, 0.4_real32]
      call forward_router(layer, x, gates)

      do s = 1, 2
         nonzeros = count(abs(gates(:,s)) .gt. 1.0e-6_real32)
         if(nonzeros .ne. 2)then
            success = .false.
            write(0,'("top-k produced ",I0," nonzeros, expected 2")') nonzeros
         end if
         if(abs(sum(gates(:,s)) - 1.0_real32) .gt. 1.0e-5_real32)then
            success = .false.
            write(0,*) 'top-k gates do not renormalise to one'
         end if

         logits = matmul(W, x(:,s)) + b
         mask = .false.
         do kk = 1, 2
            idx = maxloc(logits, mask=.not.mask)
            mask(idx(1)) = .true.
         end do
         do e = 1, 4
            if(mask(e))then
               if(gates(e,s) .le. 1.0e-6_real32)then
                  success = .false.
                  write(0,*) 'top-k dropped a selected expert'
               end if
            else
               if(abs(gates(e,s)) .gt. 1.0e-6_real32)then
                  success = .false.
                  write(0,*) 'top-k kept a non-selected expert'
               end if
            end if
         end do
      end do

      deallocate(x, gates)
    end block


!-------------------------------------------------------------------------------
! Test 4: temperature sharpness
!-------------------------------------------------------------------------------
    write(*,*) "Test 4: temperature..."
    block
      type(router_layer_type) :: cold, warm, repeat
      real(real32), allocatable :: x(:,:), g_cold(:,:), g_warm(:,:), g_repeat(:,:)
      real(real32) :: W(4,3), b(4)

      W = reshape([ &
           0.05_real32, 0.02_real32, 0.01_real32, &
           0.10_real32, 0.03_real32, 0.02_real32, &
           0.20_real32, 0.04_real32, 0.03_real32, &
           0.40_real32, 0.05_real32, 0.04_real32 &
      ], [4,3])
      b = 0.0_real32

      cold = router_layer_type( &
           num_experts=4, num_inputs=3, temperature=0.5_real32)
      warm = router_layer_type( &
           num_experts=4, num_inputs=3, temperature=2.0_real32)
      repeat = router_layer_type( &
           num_experts=4, num_inputs=3, temperature=0.5_real32)
      call cold%params(1)%set(W)
      call cold%params(2)%set(b)
      call warm%params(1)%set(W)
      call warm%params(2)%set(b)
      call repeat%params(1)%set(W)
      call repeat%params(2)%set(b)

      allocate(x(3,1))
      x(:,1) = [1.0_real32, 0.5_real32, 0.25_real32]
      call forward_router(cold, x, g_cold)
      call forward_router(warm, x, g_warm)
      call forward_router(repeat, x, g_repeat)

      if(maxval(g_cold) .lt. maxval(g_warm) - 1.0e-6_real32)then
         success = .false.
         write(0,*) 'lower temperature did not sharpen the gates'
      end if
      if(minval(g_cold) .gt. minval(g_warm) + 1.0e-6_real32)then
         success = .false.
         write(0,*) 'lower temperature did not sharpen the low gates'
      end if
      if(maxval(abs(g_cold - g_repeat)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'temperature scaling is not deterministic'
      end if

      deallocate(x, g_cold, g_warm, g_repeat)
    end block


!-------------------------------------------------------------------------------
! Test 5: noise behaviour
!-------------------------------------------------------------------------------
    write(*,*) "Test 5: noise behaviour..."
    block
      type(router_layer_type) :: clean, noisy
      real(real32), allocatable :: x(:,:), g1(:,:), g2(:,:)
      real(real32) :: W(4,3)

      W = reshape([ &
           0.05_real32, 0.02_real32, 0.01_real32, &
           0.10_real32, 0.03_real32, 0.02_real32, &
           0.20_real32, 0.04_real32, 0.03_real32, &
           0.40_real32, 0.05_real32, 0.04_real32 &
      ], [4,3])

      clean = router_layer_type(num_experts=4, num_inputs=3)
      noisy = router_layer_type( &
           num_experts=4, num_inputs=3, use_noise=.true., noise_std=0.5_real32)
      call clean%params(1)%set(W)
      call clean%params(2)%set(0.0_real32)
      call noisy%params(1)%set(W)
      call noisy%params(2)%set(0.0_real32)

      allocate(x(3,1))
      x(:,1) = [1.0_real32, 0.5_real32, 0.25_real32]

      call forward_router(clean, x, g1)
      call forward_router(clean, x, g2)
      if(maxval(abs(g1 - g2)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'router is not deterministic when noise is disabled'
      end if

      noisy%inference = .true.
      call forward_router(noisy, x, g1)
      call forward_router(noisy, x, g2)
      if(maxval(abs(g1 - g2)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'inference mode did not disable router noise'
      end if

      noisy%inference = .false.
      call forward_router(noisy, x, g1)
      call forward_router(noisy, x, g2)
      if(maxval(abs(g1 - g2)) .lt. 1.0e-8_real32)then
         success = .false.
         write(0,*) 'training-time router noise was not applied'
      end if

      deallocate(x, g1, g2)
    end block


!-------------------------------------------------------------------------------
! Test 6: text I/O round-trip
!-------------------------------------------------------------------------------
    write(*,*) "Test 6: text I/O..."
    block
      type(router_layer_type) :: orig
      real(real32), allocatable :: x(:,:), g_orig(:,:), g_read(:,:)
      integer :: ip

      orig = router_layer_type( &
           num_experts=3, num_inputs=4, top_k=2, &
           temperature=0.7_real32, use_bias=.true., &
           use_noise=.true., noise_std=0.3_real32, &
           kernel_initialiser='ones', bias_initialiser='zeros')
      orig%params(1)%val(:,1) = [ &
           0.1_real32, 0.2_real32, 0.3_real32, 0.4_real32, &
           -0.1_real32, -0.2_real32, -0.3_real32, -0.4_real32, &
           0.5_real32, 0.6_real32, 0.7_real32, 0.8_real32 ]
      orig%params(2)%val(:,1) = [0.05_real32, -0.15_real32, 0.25_real32]

      open(newunit=unit, file='test_router_layer.txt', &
           status='replace', action='write')
      write(unit,'(A)') 'ROUTER'
      call orig%print_to_unit(unit)
      write(unit,'(A)') 'END ROUTER'
      close(unit)

      open(newunit=unit, file='test_router_layer.txt', &
           status='old', action='read')
      block
        character(256) :: buffer
        read(unit,'(A)') buffer
      end block
      read_layer = read_router_layer(unit)
      close(unit, status='delete')

      select type(rl => read_layer)
      type is(router_layer_type)
         if(rl%num_experts .ne. orig%num_experts .or. &
              rl%num_inputs .ne. orig%num_inputs)then
            success = .false.
            write(0,*) 'read router has wrong dimensions'
         end if
         if(rl%top_k .ne. orig%top_k)then
            success = .false.
            write(0,*) 'read router has wrong top_k'
         end if
         if(abs(rl%temperature - orig%temperature) .gt. 1.0e-6_real32)then
            success = .false.
            write(0,*) 'read router has wrong temperature'
         end if
         if(rl%use_bias .neqv. orig%use_bias)then
            success = .false.
            write(0,*) 'read router has wrong use_bias'
         end if
         if(rl%use_noise .neqv. orig%use_noise)then
            success = .false.
            write(0,*) 'read router has wrong use_noise'
         end if
         if(abs(rl%noise_std - orig%noise_std) .gt. 1.0e-6_real32)then
            success = .false.
            write(0,*) 'read router has wrong noise_std'
         end if
         if(trim(rl%kernel_init%name) .ne. 'ones')then
            success = .false.
            write(0,*) 'read router lost the kernel initialiser'
         end if
         if(size(rl%params) .ne. size(orig%params))then
            success = .false.
            write(0,*) 'read router has wrong number of params'
         else
            do ip = 1, size(orig%params)
               if(maxval(abs(rl%params(ip)%val(:,1) - &
                    orig%params(ip)%val(:,1))) .gt. 1.0e-5_real32)then
                  success = .false.
                  write(0,'("read router has wrong params(",I0,")")') ip
               end if
            end do
         end if

         orig%inference = .true.
         rl%inference = .true.
         allocate(x(4,2))
         x(:,1) = [0.2_real32, -0.1_real32, 0.3_real32, 0.4_real32]
         x(:,2) = [-0.2_real32, 0.5_real32, 0.1_real32, -0.3_real32]
         call forward_router(orig, x, g_orig)
         call forward_router(rl, x, g_read)
         if(maxval(abs(g_orig - g_read)) .gt. 1.0e-5_real32)then
            success = .false.
            write(0,*) 'read router changed the forward output'
         end if
         deallocate(x, g_orig, g_read)
      class default
         success = .false.
         write(0,*) 'read router returned the wrong layer type'
      end select
    end block


!-------------------------------------------------------------------------------
! Test 6b: rank-2 text I/O
!-------------------------------------------------------------------------------
    write(*,*) "Test 6b: rank-2 text I/O..."
    block
      type(router_layer_type) :: orig

      orig = router_layer_type(num_experts=3)
      call orig%init(input_shape=[4,2])

      open(newunit=unit, file='test_router_rank2.txt', &
           status='replace', action='write')
      write(unit,'(A)') 'ROUTER'
      call orig%print_to_unit(unit)
      write(unit,'(A)') 'END ROUTER'
      close(unit)

      open(newunit=unit, file='test_router_rank2.txt', &
           status='old', action='read')
      block
        character(256) :: buffer
        read(unit,'(A)') buffer
      end block
      read_layer = read_router_layer(unit)
      close(unit, status='delete')

      select type(rl => read_layer)
      type is(router_layer_type)
         if(rl%input_rank .ne. 2 .or. rl%output_rank .ne. 2)then
            success = .false.
            write(0,*) 'read rank-2 router lost its rank'
         end if
         if(any(rl%input_shape .ne. [4,2]))then
            success = .false.
            write(0,*) 'read rank-2 router lost its input shape'
         end if
         if(any(rl%output_shape .ne. [3,2]))then
            success = .false.
            write(0,*) 'read rank-2 router has wrong output shape'
         end if
      class default
         success = .false.
         write(0,*) 'read rank-2 router returned the wrong layer type'
      end select
    end block


!-------------------------------------------------------------------------------
! Test 7: registry read
!-------------------------------------------------------------------------------
    write(*,*) "Test 7: registry read..."
    block
      integer :: idx
      character(256) :: buffer

      call allocate_list_of_layer_types()
      idx = findloc([list_of_layer_types(:)%name], 'router', dim=1)
      if(idx .eq. 0)then
         success = .false.
         write(0,*) 'router is missing from the layer reader registry'
      else
         open(newunit=unit, file='test_router_registry.txt', &
              status='replace', action='write')
         write(unit,'(A)') 'ROUTER'
         write(unit,'(3X,"NUM_EXPERTS = ",I0)') 2
         write(unit,'(3X,"NUM_INPUTS = ",I0)') 2
         write(unit,'(3X,"TOP_K = ",I0)') 1
         write(unit,'(3X,"TEMPERATURE = ",E16.8E2)') 1.0_real32
         write(unit,'(3X,"USE_BIAS = ",L1)') .true.
         write(unit,'(3X,"USE_NOISE = ",L1)') .false.
         write(unit,'(3X,"NOISE_STD = ",E16.8E2)') 1.0_real32
         write(unit,'(3X,"KERNEL_INITIALISER = ",A)') 'zeros'
         write(unit,'(3X,"BIAS_INITIALISER = ",A)') 'zeros'
         write(unit,'("WEIGHTS")')
         write(unit,'(5(E16.8E2))') [1.0_real32, 0.0_real32, 0.0_real32, 1.0_real32]
         write(unit,'(5(E16.8E2))') [0.0_real32, 0.0_real32]
         write(unit,'("END WEIGHTS")')
         write(unit,'(A)') 'END ROUTER'
         close(unit)

         open(newunit=unit, file='test_router_registry.txt', &
              status='old', action='read')
         read(unit,'(A)') buffer
         read_layer = list_of_layer_types(idx)%read_ptr(unit)
         close(unit, status='delete')

         select type(rl => read_layer)
         type is(router_layer_type)
            if(rl%num_experts .ne. 2 .or. rl%num_inputs .ne. 2)then
               success = .false.
               write(0,*) 'registry router read has wrong dimensions'
            end if
         class default
            success = .false.
            write(0,*) 'registry router read returned the wrong layer type'
         end select
      end if
    end block


!-------------------------------------------------------------------------------
! Test 8: finite-difference gradients
!-------------------------------------------------------------------------------
    write(*,*) "Test 8: finite-difference gradients (dense)..."
    block
      type(router_layer_type) :: layer
      layer = router_layer_type(num_experts=4, num_inputs=3)
      call set_gradient_weights(layer)
      call run_gradient_check(layer, success, 'dense')
    end block

    write(*,*) "Test 8b: finite-difference gradients (top-k)..."
    block
      type(router_layer_type) :: layer
      layer = router_layer_type(num_experts=4, num_inputs=3, top_k=2)
      call set_gradient_weights(layer)
      call run_gradient_check(layer, success, 'top-k')
    end block


!-------------------------------------------------------------------------------
! Test 9: token-level network compile/predict
!-------------------------------------------------------------------------------
    write(*,*) "Test 9: token-level network..."
    block
      type(network_type) :: net
      type(router_layer_type) :: router
      real(real32), dimension(3,4) :: x
      real(real32), allocatable, dimension(:,:) :: prediction
      integer :: i, s

      router = router_layer_type(num_experts=2)
      call router%init(input_shape=[3,4])

      call net%add(input_layer_type(input_shape=[3,4]))
      call net%add(router, input_list=[1])
      call net%compile( &
           optimiser=sgd_optimiser_type(learning_rate=0.01_real32), &
           loss_method='mse', &
           batch_size=1, &
           verbose=0 &
      )

      do s = 1, 4
         do i = 1, 3
            x(i,s) = 0.1_real32*real(i,real32) + 0.05_real32*real(s,real32)
         end do
      end do

      prediction = net%predict(x)
      if(any(shape(prediction) .ne. [2,4]))then
         success = .false.
         write(0,*) 'token-level router network produced the wrong shape'
      end if
      if(.not.all(ieee_is_finite(prediction)))then
         success = .false.
         write(0,*) 'token-level router network produced non-finite output'
      end if
    end block


!-------------------------------------------------------------------------------
! Final result
!-------------------------------------------------------------------------------
    write(*,*)
    if(success)then
       write(*,*) "All router_layer tests passed."
    else
       write(*,*) "Some router_layer tests FAILED."
       stop 1
    end if

  contains

!-------------------------------------------------------------------------------
    subroutine forward_router(layer, x, output)
      !! Run one forward pass and return the gate values
      implicit none

      type(router_layer_type), intent(inout) :: layer
      real(real32), dimension(:,:), intent(in) :: x
      real(real32), allocatable, dimension(:,:), intent(out) :: output

      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp

      call inp(1,1)%allocate(array_shape=[size(x,1), size(x,2)])
      inp(1,1)%val = x
      call layer%forward(inp)
      output = layer%output(1,1)%val
      call inp(1,1)%deallocate()

    end subroutine forward_router

!-------------------------------------------------------------------------------
    subroutine set_gradient_weights(layer)
      !! Set small, well-separated weights so the top-k mask is stable
      implicit none

      type(router_layer_type), intent(inout) :: layer
      real(real32), allocatable :: W(:,:)
      integer :: e, i

      allocate(W(layer%num_experts,layer%num_inputs))
      do i = 1, layer%num_inputs
         do e = 1, layer%num_experts
            W(e,i) = 0.05_real32 * real(e,real32) + &
                 0.02_real32 * real(i,real32)
         end do
      end do
      call layer%params(1)%set(W)
      if(layer%use_bias) call layer%params(2)%set(0.0_real32)
      deallocate(W)

    end subroutine set_gradient_weights

!-------------------------------------------------------------------------------
    subroutine run_gradient_check(layer, success, tag)
      !! Finite-difference check of router input and parameter gradients
      implicit none

      type(router_layer_type), intent(inout) :: layer
      logical, intent(inout) :: success
      character(*), intent(in) :: tag

      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: xin
      type(array_type), pointer :: loss
      integer, parameter :: batch = 2
      real(real32), allocatable :: x0(:,:), ana_x(:,:), p0(:,:), pa(:,:)
      integer :: np(2), ip, i, s, fails
      real(real32) :: eps, num
      real(8) :: num_loss

      eps = 1.0e-3_real32
      fails = 0
      layer%inference = .true.

      call xin(1,1)%allocate(array_shape=[layer%num_inputs, batch])
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      do s = 1, batch
         do i = 1, layer%num_inputs
            xin(1,1)%val(i,s) = 0.5_real32 + 0.1_real32*real(i,real32) + &
                 0.05_real32*real(s,real32)
         end do
      end do

      ! Analytic gradients
      call layer%forward(xin)
      loss => diff_sum(squared(layer%output(1,1)))
      call loss%grad_reverse()

      allocate(x0(layer%num_inputs,batch), ana_x(layer%num_inputs,batch))
      x0 = xin(1,1)%val
      if(.not.associated(xin(1,1)%grad))then
         success = .false.
         write(0,'("router (",A,") input gradient was not accumulated")') tag
         deallocate(x0, ana_x)
         if(associated(loss)) call loss%release_expression()
         call xin(1,1)%deallocate()
         return
      end if
      ana_x = xin(1,1)%grad%val

      np = 0
      do ip = 1, size(layer%params)
         np(ip) = size(layer%params(ip)%val)
      end do
      allocate(p0(maxval(np),size(layer%params)))
      allocate(pa(maxval(np),size(layer%params)))
      p0 = 0.0_real32
      pa = 0.0_real32
      do ip = 1, size(layer%params)
         if(.not.associated(layer%params(ip)%grad))then
            success = .false.
            write(0,'("router (",A,") missing parameter gradient for ", &
                 &"params(",I0,")")') tag, ip
            deallocate(p0, pa, x0, ana_x)
            if(associated(loss)) call loss%release_expression()
            call xin(1,1)%deallocate()
            return
         end if
         p0(1:np(ip),ip) = layer%params(ip)%val(:,1)
         pa(1:np(ip),ip) = layer%params(ip)%grad%val(:,1)
      end do
      call loss%release_expression()

      ! Numeric: parameters
      do ip = 1, size(layer%params)
         do i = 1, np(ip)
            layer%params(ip)%val(i,1) = p0(i,ip) + eps
            num_loss = numeric_loss(layer, xin)
            layer%params(ip)%val(i,1) = p0(i,ip) - eps
            num_loss = num_loss - numeric_loss(layer, xin)
            layer%params(ip)%val(i,1) = p0(i,ip)
            num = real(num_loss / real(2._8*eps, 8), real32)
            call check_value(pa(i,ip), num, 'parameter', ip, tag, fails)
         end do
      end do

      ! Numeric: input
      do s = 1, batch
         do i = 1, layer%num_inputs
            xin(1,1)%val(i,s) = x0(i,s) + eps
            num_loss = numeric_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s) - eps
            num_loss = num_loss - numeric_loss(layer, xin)
            xin(1,1)%val(i,s) = x0(i,s)
            num = real(num_loss / real(2._8*eps, 8), real32)
            call check_value(ana_x(i,s), num, 'input', s, tag, fails)
         end do
      end do

      if(fails .ne. 0)then
         success = .false.
         write(0,'("router (",A,") finite-difference failures: ",I0)') &
              tag, fails
      end if

      deallocate(x0, ana_x, p0, pa)
      call xin(1,1)%deallocate()

    end subroutine run_gradient_check

!-------------------------------------------------------------------------------
    real(8) function numeric_loss(layer, xin) result(l)
      implicit none

      type(router_layer_type), intent(inout) :: layer
      type(array_type), intent(in) :: xin(1,1)

      call layer%forward(xin)
      l = sum(real(layer%output(1,1)%val, 8)**2)

    end function numeric_loss

!-------------------------------------------------------------------------------
    subroutine check_value(analytic, numeric, name, case_id, tag, fails)
      implicit none

      real(real32), intent(in) :: analytic, numeric
      character(len=*), intent(in) :: name, tag
      integer, intent(in) :: case_id
      integer, intent(inout) :: fails
      real(real32) :: rel

      rel = abs(analytic - numeric) / max(1.0e-4_real32, abs(numeric))
      if(rel .gt. 5.0e-2_real32 .and. &
           abs(analytic - numeric) .gt. 2.0e-4_real32)then
         fails = fails + 1
         if(fails .le. 5)then
            write(0,'("grad mismatch (",A,") case ",I0," ",A,&
                 &" analytic=",E12.4," numeric=",E12.4)') &
            tag, case_id, name, analytic, numeric
         end if
      end if

    end subroutine check_value

  end subroutine run_test_router_layer
end module test_router_layer_case
