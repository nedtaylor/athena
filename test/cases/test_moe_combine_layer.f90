module test_moe_combine_layer_case
  use coreutils, only: real32
  use athena__moe_combine_layer, only: moe_combine_layer_type, read_moe_combine_layer
  use athena__base_layer, only: base_layer_type
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__full_layer, only: full_layer_type
  use athena__router_layer, only: router_layer_type
  use athena__optimiser, only: sgd_optimiser_type
  use athena__onnx, only: write_onnx
  use athena__misc_types, only: ATHENA_ONNX_UNSUPPORTED
  use athena__container_layer, only: &
       list_of_layer_types, allocate_list_of_layer_types
  use athena__diffstruc_extd, only: array_ptr_type
  use diffstruc, only: array_type, squared
  use diffstruc, only: diff_sum => sum
#include "ifx_compat.h"
  implicit none
  private
  public :: run_test_moe_combine_layer
contains
  subroutine run_test_moe_combine_layer()
    !! Tests for the mixture-of-experts combine layer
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
! Test 1: construction and input shape calculation
!-------------------------------------------------------------------------------
    write(*,*) "Test 1: layer construction..."
    block
      type(moe_combine_layer_type) :: layer
      integer, dimension(1,3) :: input_shapes
      integer, allocatable :: input_shape(:)

      layer = moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=1)
      call layer%init(input_shape=[3])

      if(trim(layer%name) .ne. 'moe_combine')then
         success = .false.
         write(0,*) 'combine layer has wrong name: '//trim(layer%name)
      end if
      if(trim(layer%type) .ne. 'moec')then
         success = .false.
         write(0,*) 'combine layer has wrong type'
      end if
      if(layer%num_experts .ne. 2)then
         success = .false.
         write(0,'("combine layer has wrong num_experts: ",I0)') &
              layer%num_experts
      end if
      if(any(layer%input_shape .ne. [3]))then
         success = .false.
         write(0,*) 'combine layer has wrong input_shape'
      end if
      if(any(layer%output_shape .ne. [3]))then
         success = .false.
         write(0,*) 'combine layer has wrong output_shape'
      end if

      input_shapes = reshape([2, 3, 3], shape(input_shapes))
      input_shape = layer%calc_input_shape(input_shapes)
      if(any(input_shape .ne. [3]))then
         success = .false.
         write(0,*) 'combine layer calculated the wrong input shape'
      end if
    end block


!-------------------------------------------------------------------------------
! Test 2: hand-computed weighted sum
!-------------------------------------------------------------------------------
    write(*,*) "Test 2: forward weighted sum..."
    block
      type(moe_combine_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE, target :: gates(1,1), expert_a(1,1), expert_b(1,1)
      type(array_ptr_type) :: input_list(3)
      real(real32) :: expected(3,2), gates_val(2,2)
      real(real32) :: expert_a_val(3,2), expert_b_val(3,2)
      integer :: e, f, s

      layer = moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=1)
      call layer%init(input_shape=[3])

      gates_val = reshape([0.25_real32, 0.75_real32, 0.60_real32, 0.40_real32], &
           [2,2])
      expert_a_val = reshape([ &
           1.0_real32, 2.0_real32, 3.0_real32, &
           -1.0_real32, -2.0_real32, -3.0_real32 &
      ], [3,2])
      expert_b_val = reshape([ &
           0.5_real32, 0.25_real32, -0.5_real32, &
           2.0_real32, 1.0_real32, 0.0_real32 &
      ], [3,2])

      do f = 1, 3
         do s = 1, 2
            expected(f,s) = gates_val(1,s)*expert_a_val(f,s) + &
                 gates_val(2,s)*expert_b_val(f,s)
         end do
      end do

      call gates(1,1)%allocate(array_shape=[2,2])
      call expert_a(1,1)%allocate(array_shape=[3,2])
      call expert_b(1,1)%allocate(array_shape=[3,2])
      gates(1,1)%val = gates_val
      expert_a(1,1)%val = expert_a_val
      expert_b(1,1)%val = expert_b_val
      gates(1,1)%is_temporary = .false.
      expert_a(1,1)%is_temporary = .false.
      expert_b(1,1)%is_temporary = .false.

      input_list(1)%array => gates
      input_list(2)%array => expert_a
      input_list(3)%array => expert_b
      call layer%combine(input_list)

      if(any(shape(layer%output(1,1)%val) .ne. [3,2]))then
         success = .false.
         write(0,*) 'combine output has wrong shape'
      end if
      if(maxval(abs(layer%output(1,1)%val - expected)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'combine output does not match the weighted sum'
         write(0,*) 'expected', expected
         write(0,*) 'got', layer%output(1,1)%val
      end if
      if(layer%output_rank .ne. 1)then
         success = .false.
         write(0,'("rank-1 batch combine output_rank is ",I0)') &
              layer%output_rank
      end if
      if(any(layer%output_shape .ne. [3]))then
         success = .false.
         write(0,*) 'rank-1 batch combine has wrong output_shape'
         write(0,*) layer%output_shape
      end if

      call gates(1,1)%deallocate()
      call expert_a(1,1)%deallocate()
      call expert_b(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 2b: token-level rank-2 output metadata
!-------------------------------------------------------------------------------
    write(*,*) "Test 2b: token-level metadata..."
    block
      type(moe_combine_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE, target :: gates(1,1), expert_a(1,1), expert_b(1,1)
      type(array_ptr_type) :: input_list(3)
      real(real32) :: gates_val(2,3), expert_a_val(3,3), expert_b_val(3,3)
      real(real32) :: expected(3,3)
      integer :: f, s

      layer = moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=2)
      call layer%init(input_shape=[3,3])

      gates_val = reshape([ &
           0.2_real32, 0.8_real32, &
           0.5_real32, 0.5_real32, &
           0.7_real32, 0.3_real32 &
      ], [2,3])
      expert_a_val = reshape([ &
           1.0_real32, 2.0_real32, 3.0_real32, &
           -1.0_real32, -2.0_real32, -3.0_real32, &
           0.5_real32, 0.0_real32, -0.5_real32 &
      ], [3,3])
      expert_b_val = reshape([ &
           0.5_real32, 0.25_real32, -0.5_real32, &
           2.0_real32, 1.0_real32, 0.0_real32, &
           -1.0_real32, 0.5_real32, 1.5_real32 &
      ], [3,3])

      do s = 1, 3
         do f = 1, 3
            expected(f,s) = gates_val(1,s)*expert_a_val(f,s) + &
                 gates_val(2,s)*expert_b_val(f,s)
         end do
      end do

      call gates(1,1)%allocate(array_shape=[2,3,1])
      call expert_a(1,1)%allocate(array_shape=[3,3,1])
      call expert_b(1,1)%allocate(array_shape=[3,3,1])
      gates(1,1)%val(:,1) = reshape(gates_val, [6])
      expert_a(1,1)%val(:,1) = reshape(expert_a_val, [9])
      expert_b(1,1)%val(:,1) = reshape(expert_b_val, [9])

      input_list(1)%array => gates
      input_list(2)%array => expert_a
      input_list(3)%array => expert_b
      call layer%combine(input_list)

      if(size(layer%output(1,1)%val,1) .ne. 9)then
         success = .false.
         write(0,*) 'token-level combine output has wrong value size'
      end if
      if(layer%output_rank .ne. 2)then
         success = .false.
         write(0,'("token-level combine output_rank is ",I0)') &
              layer%output_rank
      end if
      if(any(layer%output_shape .ne. [3,3]))then
         success = .false.
         write(0,*) 'token-level combine has wrong output_shape'
         write(0,*) layer%output_shape
      end if
      if(maxval(abs(reshape(layer%output(1,1)%val(:,1), [3,3]) - &
           expected)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'token-level combine output does not match weighted sum'
         write(0,*) 'expected', expected
         write(0,*) 'got', reshape(layer%output(1,1)%val(:,1), [3,3])
      end if

      call gates(1,1)%deallocate()
      call expert_a(1,1)%deallocate()
      call expert_b(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 3: finite-difference gradients for gates and experts
!-------------------------------------------------------------------------------
    write(*,*) "Test 3: finite-difference gradients..."
    call run_combine_gradient_check(success)

    write(*,*) "Test 3b: rank-2 finite-difference gradients..."
    call run_combine_rank2_gradient_check(success)


!-------------------------------------------------------------------------------
! Test 4: text I/O round-trip
!-------------------------------------------------------------------------------
    write(*,*) "Test 4: text I/O..."
    block
      type(moe_combine_layer_type) :: orig

      orig = moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=1)
      call orig%init(input_shape=[5])

      open(newunit=unit, file='test_moe_combine_layer.txt', &
           status='replace', action='write')
      write(unit,'(A)') 'MOE_COMBINE'
      call orig%print_to_unit(unit)
      write(unit,'(A)') 'END MOE_COMBINE'
      close(unit)

      open(newunit=unit, file='test_moe_combine_layer.txt', &
           status='old', action='read')
      block
        character(256) :: buffer
        read(unit,'(A)') buffer
      end block
      read_layer = read_moe_combine_layer(unit)
      close(unit, status='delete')

      select type(rl => read_layer)
      type is(moe_combine_layer_type)
         if(rl%num_experts .ne. orig%num_experts)then
            success = .false.
            write(0,*) 'read combine has wrong num_experts'
         end if
         if(any(rl%input_layer_ids .ne. orig%input_layer_ids))then
            success = .false.
            write(0,*) 'read combine lost its input layer IDs'
         end if
         if(any(rl%input_shape .ne. orig%input_shape))then
            success = .false.
            write(0,*) 'read combine lost its input shape'
         end if
         if(any(rl%output_shape .ne. orig%output_shape))then
            success = .false.
            write(0,*) 'read combine lost its output shape'
         end if
      class default
         success = .false.
         write(0,*) 'read combine returned the wrong layer type'
      end select
    end block


!-------------------------------------------------------------------------------
! Test 5: registry read
!-------------------------------------------------------------------------------
    write(*,*) "Test 5: registry read..."
    block
      integer :: idx
      character(256) :: buffer

      call allocate_list_of_layer_types()
      idx = findloc([list_of_layer_types(:)%name], 'moe_combine', dim=1)
      if(idx .eq. 0)then
         success = .false.
         write(0,*) 'moe_combine is missing from the layer reader registry'
      else
         open(newunit=unit, file='test_moe_combine_registry.txt', &
              status='replace', action='write')
         write(unit,'(A)') 'MOE_COMBINE'
         write(unit,'(3X,"INPUT_RANK = ",I0)') 1
         write(unit,'(3X,"INPUT_SHAPE = ",I0)') 4
         write(unit,'(3X,"INPUT_LAYER_IDS = ",I0,1X,I0,1X,I0)') 2, 3, 4
         write(unit,'(A)') 'END MOE_COMBINE'
         close(unit)

         open(newunit=unit, file='test_moe_combine_registry.txt', &
              status='old', action='read')
         read(unit,'(A)') buffer
         read_layer = list_of_layer_types(idx)%read_ptr(unit)
         close(unit, status='delete')

         select type(rl => read_layer)
         type is(moe_combine_layer_type)
            if(rl%num_experts .ne. 2)then
               success = .false.
               write(0,*) 'registry combine read has wrong num_experts'
            end if
            if(any(rl%input_shape .ne. [4]))then
               success = .false.
               write(0,*) 'registry combine read has wrong input shape'
            end if
         class default
            success = .false.
            write(0,*) 'registry combine read returned the wrong layer type'
         end select
      end if
    end block


!-------------------------------------------------------------------------------
! Test 6: router + experts + combine network smoke test
!-------------------------------------------------------------------------------
    write(*,*) "Test 6: network smoke test..."
    call run_network_smoke(success)


!-------------------------------------------------------------------------------
! Final result
!-------------------------------------------------------------------------------
    write(*,*)
    if(success)then
       write(*,*) "All moe_combine_layer tests passed."
    else
       write(*,*) "Some moe_combine_layer tests FAILED."
       stop 1
    end if

  contains

!-------------------------------------------------------------------------------
    subroutine run_combine_gradient_check(success)
      !! Finite-difference check of combine gates and expert gradients
      implicit none

      logical, intent(inout) :: success

      type(moe_combine_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE, target :: gates(1,1), expert_a(1,1), expert_b(1,1)
      type(array_ptr_type) :: input_list(3)
      type(array_type), pointer :: loss
      real(real32), allocatable :: gates0(:,:), experts0(:,:,:)
      real(real32), allocatable :: ana_gates(:,:), ana_experts(:,:,:)
      integer, parameter :: num_experts = 2, num_features = 3, batch = 2
      integer :: e, f, s, i, fails
      real(real32) :: eps, num
      real(8) :: l_plus, l_minus

      eps = 1.0e-3_real32
      fails = 0

      layer = moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=1)
      call layer%init(input_shape=[num_features])

      call gates(1,1)%allocate(array_shape=[num_experts,batch])
      call expert_a(1,1)%allocate(array_shape=[num_features,batch])
      call expert_b(1,1)%allocate(array_shape=[num_features,batch])
      gates(1,1)%is_temporary = .false.
      expert_a(1,1)%is_temporary = .false.
      expert_b(1,1)%is_temporary = .false.
      call gates(1,1)%set_requires_grad(.true.)
      call expert_a(1,1)%set_requires_grad(.true.)
      call expert_b(1,1)%set_requires_grad(.true.)

      gates(1,1)%val = reshape([0.30_real32, 0.70_real32, &
           0.55_real32, 0.45_real32], [num_experts,batch])
      expert_a(1,1)%val = reshape([0.2_real32, -0.4_real32, 0.6_real32, &
           0.1_real32, 0.3_real32, -0.2_real32], [num_features,batch])
      expert_b(1,1)%val = reshape([-0.5_real32, 0.25_real32, 0.75_real32, &
           0.4_real32, -0.6_real32, 0.2_real32], [num_features,batch])

      input_list(1)%array => gates
      input_list(2)%array => expert_a
      input_list(3)%array => expert_b

      ! Analytic gradients
      call layer%combine(input_list)
      loss => diff_sum(squared(layer%output(1,1)))
      call loss%grad_reverse()

      allocate(gates0(num_experts,batch))
      allocate(experts0(num_features,batch,num_experts))
      allocate(ana_gates(num_experts,batch))
      allocate(ana_experts(num_features,batch,num_experts))
      gates0 = gates(1,1)%val
      experts0(:,:,1) = expert_a(1,1)%val
      experts0(:,:,2) = expert_b(1,1)%val

      if(.not.associated(gates(1,1)%grad))then
         success = .false.
         write(0,*) 'combine gate gradient was not accumulated'
         deallocate(gates0, experts0, ana_gates, ana_experts)
         if(associated(loss)) call loss%release_expression()
         call gates(1,1)%deallocate()
         call expert_a(1,1)%deallocate()
         call expert_b(1,1)%deallocate()
         return
      end if
      ana_gates = gates(1,1)%grad%val

      if(.not.associated(expert_a(1,1)%grad) .or. &
           .not.associated(expert_b(1,1)%grad))then
         success = .false.
         write(0,*) 'combine expert gradient was not accumulated'
         deallocate(gates0, experts0, ana_gates, ana_experts)
         if(associated(loss)) call loss%release_expression()
         call gates(1,1)%deallocate()
         call expert_a(1,1)%deallocate()
         call expert_b(1,1)%deallocate()
         return
      end if
      ana_experts(:,:,1) = expert_a(1,1)%grad%val
      ana_experts(:,:,2) = expert_b(1,1)%grad%val
      call loss%release_expression()

      ! Numeric: gates
      do s = 1, batch
         do e = 1, num_experts
            gates(1,1)%val(e,s) = gates0(e,s) + eps
            call numeric_combine_loss(layer, input_list, l_plus)
            gates(1,1)%val(e,s) = gates0(e,s) - eps
            call numeric_combine_loss(layer, input_list, l_minus)
            gates(1,1)%val(e,s) = gates0(e,s)
            num = real((l_plus - l_minus) / (2.0_8*eps), real32)
            call check_value(ana_gates(e,s), num, 'gate', e, fails)
         end do
      end do

      ! Numeric: expert features
      do i = 1, num_experts
         do s = 1, batch
            do f = 1, num_features
               if(i.eq.1)then
                  expert_a(1,1)%val(f,s) = experts0(f,s,i) + eps
               else
                  expert_b(1,1)%val(f,s) = experts0(f,s,i) + eps
               end if
               call numeric_combine_loss(layer, input_list, l_plus)
               if(i.eq.1)then
                  expert_a(1,1)%val(f,s) = experts0(f,s,i) - eps
               else
                  expert_b(1,1)%val(f,s) = experts0(f,s,i) - eps
               end if
               call numeric_combine_loss(layer, input_list, l_minus)
               if(i.eq.1)then
                  expert_a(1,1)%val(f,s) = experts0(f,s,i)
               else
                  expert_b(1,1)%val(f,s) = experts0(f,s,i)
               end if
               num = real((l_plus - l_minus) / (2.0_8*eps), real32)
               call check_value(ana_experts(f,s,i), num, 'expert', i, fails)
            end do
         end do
      end do

      if(fails .ne. 0)then
         success = .false.
         write(0,'("combine finite-difference failures: ",I0)') fails
      end if

      deallocate(gates0, experts0, ana_gates, ana_experts)
      call gates(1,1)%deallocate()
      call expert_a(1,1)%deallocate()
      call expert_b(1,1)%deallocate()

    end subroutine run_combine_gradient_check

!-------------------------------------------------------------------------------
    subroutine run_combine_rank2_gradient_check(success)
      !! Finite-difference check for rank-2 token-level combine gradients
      implicit none

      logical, intent(inout) :: success

      type(moe_combine_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE, target :: gates(1,1), expert_a(1,1), expert_b(1,1)
      type(array_ptr_type) :: input_list(3)
      type(array_type), pointer :: loss
      real(real32), allocatable :: gates0(:), a0(:), b0(:)
      real(real32), allocatable :: ana_g(:), ana_a(:), ana_b(:)
      integer, parameter :: num_experts = 2, num_features = 3, num_tokens = 2
      integer :: i, fails
      real(real32) :: eps, num
      real(8) :: l_plus, l_minus

      eps = 1.0e-3_real32
      fails = 0

      layer = moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=2)
      call layer%init(input_shape=[num_features,num_tokens])

      call gates(1,1)%allocate(array_shape=[num_experts,num_tokens,1])
      call expert_a(1,1)%allocate(array_shape=[num_features,num_tokens,1])
      call expert_b(1,1)%allocate(array_shape=[num_features,num_tokens,1])
      gates(1,1)%is_temporary = .false.
      expert_a(1,1)%is_temporary = .false.
      expert_b(1,1)%is_temporary = .false.
      call gates(1,1)%set_requires_grad(.true.)
      call expert_a(1,1)%set_requires_grad(.true.)
      call expert_b(1,1)%set_requires_grad(.true.)

      gates(1,1)%val(:,1) = [0.30_real32, 0.70_real32, 0.55_real32, 0.45_real32]
      expert_a(1,1)%val(:,1) = [ &
           0.2_real32, -0.4_real32, 0.6_real32, &
           0.1_real32, 0.3_real32, -0.2_real32 ]
      expert_b(1,1)%val(:,1) = [ &
           -0.5_real32, 0.25_real32, 0.75_real32, &
           0.4_real32, -0.6_real32, 0.2_real32 ]

      input_list(1)%array => gates
      input_list(2)%array => expert_a
      input_list(3)%array => expert_b

      call layer%combine(input_list)
      loss => diff_sum(squared(layer%output(1,1)))
      call loss%grad_reverse()

      allocate(gates0(size(gates(1,1)%val,1)))
      allocate(a0(size(expert_a(1,1)%val,1)))
      allocate(b0(size(expert_b(1,1)%val,1)))
      allocate(ana_g(size(gates(1,1)%val,1)))
      allocate(ana_a(size(expert_a(1,1)%val,1)))
      allocate(ana_b(size(expert_b(1,1)%val,1)))
      gates0 = gates(1,1)%val(:,1)
      a0 = expert_a(1,1)%val(:,1)
      b0 = expert_b(1,1)%val(:,1)

      if(.not.associated(gates(1,1)%grad) .or. &
           .not.associated(expert_a(1,1)%grad) .or. &
           .not.associated(expert_b(1,1)%grad))then
         success = .false.
         write(0,*) 'rank-2 combine gradients were not accumulated'
         deallocate(gates0, a0, b0, ana_g, ana_a, ana_b)
         if(associated(loss)) call loss%release_expression()
         call gates(1,1)%deallocate()
         call expert_a(1,1)%deallocate()
         call expert_b(1,1)%deallocate()
         return
      end if
      ana_g = gates(1,1)%grad%val(:,1)
      ana_a = expert_a(1,1)%grad%val(:,1)
      ana_b = expert_b(1,1)%grad%val(:,1)
      call loss%release_expression()

      do i = 1, size(gates0)
         gates(1,1)%val(i,1) = gates0(i) + eps
         call numeric_combine_loss(layer, input_list, l_plus)
         gates(1,1)%val(i,1) = gates0(i) - eps
         call numeric_combine_loss(layer, input_list, l_minus)
         gates(1,1)%val(i,1) = gates0(i)
         num = real((l_plus - l_minus) / (2.0_8*eps), real32)
         call check_value(ana_g(i), num, 'gate', i, fails)
      end do

      do i = 1, size(a0)
         expert_a(1,1)%val(i,1) = a0(i) + eps
         call numeric_combine_loss(layer, input_list, l_plus)
         expert_a(1,1)%val(i,1) = a0(i) - eps
         call numeric_combine_loss(layer, input_list, l_minus)
         expert_a(1,1)%val(i,1) = a0(i)
         num = real((l_plus - l_minus) / (2.0_8*eps), real32)
         call check_value(ana_a(i), num, 'expert_a', i, fails)
      end do

      do i = 1, size(b0)
         expert_b(1,1)%val(i,1) = b0(i) + eps
         call numeric_combine_loss(layer, input_list, l_plus)
         expert_b(1,1)%val(i,1) = b0(i) - eps
         call numeric_combine_loss(layer, input_list, l_minus)
         expert_b(1,1)%val(i,1) = b0(i)
         num = real((l_plus - l_minus) / (2.0_8*eps), real32)
         call check_value(ana_b(i), num, 'expert_b', i, fails)
      end do

      if(fails .ne. 0)then
         success = .false.
         write(0,'("rank-2 combine finite-difference failures: ",I0)') fails
      end if

      deallocate(gates0, a0, b0, ana_g, ana_a, ana_b)
      call gates(1,1)%deallocate()
      call expert_a(1,1)%deallocate()
      call expert_b(1,1)%deallocate()

    end subroutine run_combine_rank2_gradient_check

!-------------------------------------------------------------------------------
    subroutine numeric_combine_loss(layer, input_list, l)
      implicit none

      type(moe_combine_layer_type), intent(inout) :: layer
      type(array_ptr_type), dimension(:), intent(in) :: input_list
      real(8), intent(out) :: l

      call layer%combine(input_list)
      l = sum(real(layer%output(1,1)%val, 8)**2)

    end subroutine numeric_combine_loss

!-------------------------------------------------------------------------------
    subroutine run_network_smoke(success)
      !! Build and train a small router + two experts + combine network
      implicit none

      logical, intent(inout) :: success

      type(network_type) :: net
      type(array_type), pointer :: loss
      real(real32), dimension(3,1) :: x
      real(real32), dimension(2,1) :: y
      real(real32), allocatable, dimension(:,:) :: prediction
      real(8) :: loss_before, loss_after
      integer :: n, status, unit_tmp
      character(256) :: errmsg
      logical :: exists

      x(:,1) = [0.25_real32, -0.50_real32, 0.75_real32]
      y(:,1) = [0.30_real32, -0.20_real32]

      call net%add(input_layer_type(input_shape=[3]))
      call net%add(router_layer_type( &
           num_experts=2, num_inputs=3, top_k=0), input_list=[1])
      call net%add(full_layer_type( &
           num_inputs=3, num_outputs=2, activation='tanh'), input_list=[1])
      call net%add(full_layer_type( &
           num_inputs=3, num_outputs=2, activation='tanh'), input_list=[1])
      call net%add(moe_combine_layer_type( &
           input_layer_ids=[2,3,4], input_rank=1), input_list=[2,3,4])

      call net%compile( &
           optimiser=sgd_optimiser_type(learning_rate=0.01_real32), &
           loss_method='mse', &
           metrics=['loss'], &
           batch_size=1, &
           verbose=0 &
      )

      ! ONNX export must reject the unsupported router/combine layers cleanly
      inquire(file='test_moe_combine_unsupported.json', exist=exists)
      if(exists)then
         open(newunit=unit_tmp, file='test_moe_combine_unsupported.json', &
              status='old')
         close(unit_tmp, status='delete')
      end if
      call write_onnx('test_moe_combine_unsupported.json', net, &
           status=status, errmsg=errmsg)
      inquire(file='test_moe_combine_unsupported.json', exist=exists)
      if(status .ne. ATHENA_ONNX_UNSUPPORTED .or. exists)then
         success = .false.
         write(0,*) 'ONNX export did not reject the MoE layers cleanly'
         write(0,*) trim(errmsg)
         if(exists)then
            open(newunit=unit_tmp, file='test_moe_combine_unsupported.json', &
                 status='old')
            close(unit_tmp, status='delete')
         end if
      end if

      allocate(net%expected_array(1,1))
      call net%expected_array(1,1)%allocate(source=y)

      call net%forward(x)
      loss => net%loss_eval(1,1)
      loss_before = sum(real(loss%val, 8))
      call loss%grad_reverse()
      call net%update()
      call loss%nullify_graph()
      loss => null()

      do n = 1, 40
         call net%forward(x)
         loss => net%loss_eval(1,1)
         call loss%grad_reverse()
         call net%update()
         call loss%nullify_graph()
         loss => null()
      end do

      call net%forward(x)
      loss => net%loss_eval(1,1)
      loss_after = sum(real(loss%val, 8))
      call loss%nullify_graph()
      loss => null()

      prediction = net%predict(x)
      if(any(shape(prediction) .ne. [2,1]))then
         success = .false.
         write(0,*) 'network smoke test produced the wrong output shape'
      end if
      if(.not.all(ieee_is_finite(prediction)))then
         success = .false.
         write(0,*) 'network smoke test produced non-finite predictions'
      end if
      if(loss_after .gt. loss_before + 1.0e-4_8)then
         success = .false.
         write(0,*) 'network smoke test did not reduce the loss'
         write(0,*) 'loss_before = ', loss_before, ' loss_after = ', loss_after
      end if

    end subroutine run_network_smoke

!-------------------------------------------------------------------------------
    subroutine check_value(analytic, numeric, name, case_id, fails)
      implicit none

      real(real32), intent(in) :: analytic, numeric
      character(len=*), intent(in) :: name
      integer, intent(in) :: case_id
      integer, intent(inout) :: fails
      real(real32) :: rel

      rel = abs(analytic - numeric) / max(1.0e-4_real32, abs(numeric))
      if(rel .gt. 5.0e-2_real32)then
         fails = fails + 1
         if(fails .le. 5)then
            write(0,'("grad mismatch case ",I0," ",A,&
                 &" analytic=",E12.4," numeric=",E12.4)') &
            case_id, name, analytic, numeric
         end if
      end if

    end subroutine check_value

  end subroutine run_test_moe_combine_layer
end module test_moe_combine_layer_case
