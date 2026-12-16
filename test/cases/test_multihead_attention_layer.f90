module test_multihead_attention_layer_case
  !! Tests for the transformer multi-head self-attention layer
  use coreutils, only: real32
  use athena__multihead_attention_layer, only: multihead_attention_layer_type, &
       read_multihead_attention_layer
  use athena__orthogonal_nop_block, only: orthogonal_nop_block_type
  use athena__base_layer, only: base_layer_type
  use athena__network, only: network_type
  use athena__input_layer, only: input_layer_type
  use athena__optimiser, only: sgd_optimiser_type
  use athena__onnx, only: write_onnx
  use athena__misc_types, only: ATHENA_ONNX_OK
  use athena__container_layer, only: &
       list_of_layer_types, allocate_list_of_layer_types
  use diffstruc, only: array_type, squared
  use diffstruc, only: diff_sum => sum
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
#include "ifx_compat.h"
  implicit none
  private
  public :: run_test_multihead_attention_layer
contains
  subroutine run_test_multihead_attention_layer()

    logical :: success = .true.
    integer :: unit
    class(base_layer_type), allocatable :: read_layer


!-------------------------------------------------------------------------------
! Child-process checks for rejected configurations
!-------------------------------------------------------------------------------
    block
      integer :: nargs, status, cmdstat
      character(512) :: exe, arg

      nargs = command_argument_count()
      if(nargs .ge. 1)then
         call get_command_argument(1, arg)
         if(trim(arg) .eq. '--invalid-head-count')then
            block
              type(multihead_attention_layer_type) :: bad
              bad = multihead_attention_layer_type( &
                   num_outputs=5, num_heads=2)
            end block
            stop 0
         elseif(trim(arg) .eq. '--invalid-rank')then
            block
              type(multihead_attention_layer_type) :: bad
              bad = multihead_attention_layer_type( &
                   num_outputs=4, num_heads=2)
              call bad%init(input_shape=[3])
            end block
            stop 0
         end if
      end if

      call get_command_argument(0, exe)
      call execute_command_line( &
           '"'//trim(exe)//'" --invalid-head-count', &
           exitstat=status, cmdstat=cmdstat)
      if(status .eq. 0)then
         success = .false.
         write(0,*) 'invalid head count was not rejected'
      end if
      call execute_command_line( &
           '"'//trim(exe)//'" --invalid-rank', &
           exitstat=status, cmdstat=cmdstat)
      if(status .eq. 0)then
         success = .false.
         write(0,*) 'invalid input rank was not rejected'
      end if
    end block


!-------------------------------------------------------------------------------
! Deterministic seed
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
! Test 1: construction, shapes and parameter count
!-------------------------------------------------------------------------------
    write(*,*) "Test 1: layer construction..."
    block
      class(base_layer_type), allocatable :: layer
      integer :: init_shape(2)

      layer = multihead_attention_layer_type(num_outputs=4, num_heads=2)
      init_shape = [3,2]
      call layer%init(input_shape=init_shape)

      select type(al => layer)
      type is(multihead_attention_layer_type)
         if(trim(al%name) .ne. 'attention')then
            success = .false.
            write(0,*) 'attention layer has wrong name: '//trim(al%name)
         end if
         if(trim(al%type) .ne. 'attn')then
            success = .false.
            write(0,*) 'attention layer has wrong type'
         end if
         if(al%num_inputs .ne. 3 .or. al%num_outputs .ne. 4)then
            success = .false.
            write(0,*) 'attention layer has wrong dimensions'
         end if
         if(al%num_heads .ne. 2 .or. al%head_dim .ne. 2)then
            success = .false.
            write(0,*) 'attention layer has wrong head geometry'
         end if
         if(al%causal .or. .not.al%use_bias)then
            success = .false.
            write(0,*) 'attention layer has wrong default flags'
         end if
         if(any(al%input_shape .ne. [3,2]))then
            success = .false.
            write(0,*) 'attention layer has wrong input_shape'
         end if
         if(any(al%output_shape .ne. [4,2]))then
            success = .false.
            write(0,*) 'attention layer has wrong output_shape'
         end if
         if(al%input_rank .ne. 2 .or. al%output_rank .ne. 2)then
            success = .false.
            write(0,*) 'attention layer has wrong ranks'
         end if
         if(al%num_params .ne. 3*4*3 + 3*4 + 4*4 + 4)then
            success = .false.
            write(0,'("attention layer has wrong num_params: ",I0)') &
                 al%num_params
         end if
         if(size(al%params) .ne. 4)then
            success = .false.
            write(0,*) 'attention layer has wrong number of params'
         else
            if(any(al%params(1)%shape .ne. [12,3]))then
               success = .false.
               write(0,*) 'attention QKV weight shape is wrong'
            end if
            if(any(al%params(2)%shape .ne. [12]))then
               success = .false.
               write(0,*) 'attention QKV bias shape is wrong'
            end if
            if(any(al%params(3)%shape .ne. [4,4]))then
               success = .false.
               write(0,*) 'attention output weight shape is wrong'
            end if
            if(any(al%params(4)%shape .ne. [4]))then
               success = .false.
               write(0,*) 'attention output bias shape is wrong'
            end if
         end if
      class default
         success = .false.
         write(0,*) 'attention layer has wrong dynamic type'
      end select
    end block


!-------------------------------------------------------------------------------
! Test 2: deterministic forward reference values
!-------------------------------------------------------------------------------
    write(*,*) "Test 2: deterministic forward..."
    block
      type(multihead_attention_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      real(real32) :: wqkv(6,2), wo(2,2), a, w1, w2, expected(2,2)

      layer = multihead_attention_layer_type( &
           num_outputs=2, num_heads=1, use_bias=.false., activation='none')
      call layer%init(input_shape=[2,2])

      wqkv = 0.0_real32
      wqkv(1,1) = 1.0_real32
      wqkv(2,2) = 1.0_real32
      wqkv(3,1) = 1.0_real32
      wqkv(4,2) = 1.0_real32
      wqkv(5,1) = 1.0_real32
      wqkv(6,2) = 1.0_real32
      wo = 0.0_real32
      wo(1,1) = 1.0_real32
      wo(2,2) = 1.0_real32
      call layer%params(1)%set(wqkv)
      call layer%params(2)%set(wo)

      call inp(1,1)%allocate(array_shape=[2,2])
      inp(1,1)%val(:,1) = [1.0_real32, 0.0_real32]
      inp(1,1)%val(:,2) = [0.0_real32, 1.0_real32]
      call layer%forward(inp)

      a = 1.0_real32 / sqrt(2.0_real32)
      w1 = exp(a) / (exp(a) + 1.0_real32)
      w2 = 1.0_real32 / (exp(a) + 1.0_real32)
      expected = reshape([w1, w2, w2, w1], [2,2])

      if(any(shape(layer%output(1,1)%val) .ne. [2,2]))then
         success = .false.
         write(0,*) 'attention forward output has wrong shape'
      end if
      if(maxval(abs(layer%output(1,1)%val - expected)) .gt. 1.0e-5_real32)then
         success = .false.
         write(0,*) 'attention forward reference values are wrong'
         write(0,*) 'expected', expected
         write(0,*) 'got', layer%output(1,1)%val
      end if

      call inp(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 3: causal mask
!-------------------------------------------------------------------------------
    write(*,*) "Test 3: causal mask..."
    block
      type(multihead_attention_layer_type) :: causal_layer, dense_layer
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      real(real32) :: wqkv(6,2), wo(2,2), first_before(2), first_after(2)
      real(real32) :: dense_first(2)

      wqkv = 0.0_real32
      wqkv(1,1) = 1.0_real32
      wqkv(2,2) = 1.0_real32
      wqkv(3,1) = 1.0_real32
      wqkv(4,2) = 1.0_real32
      wqkv(5,1) = 1.0_real32
      wqkv(6,2) = 1.0_real32
      wo = 0.0_real32
      wo(1,1) = 1.0_real32
      wo(2,2) = 1.0_real32

      causal_layer = multihead_attention_layer_type( &
           num_outputs=2, num_heads=1, causal=.true., &
           use_bias=.false., activation='none')
      call causal_layer%init(input_shape=[2,2])
      call causal_layer%params(1)%set(wqkv)
      call causal_layer%params(2)%set(wo)

      dense_layer = multihead_attention_layer_type( &
           num_outputs=2, num_heads=1, causal=.false., &
           use_bias=.false., activation='none')
      call dense_layer%init(input_shape=[2,2])
      call dense_layer%params(1)%set(wqkv)
      call dense_layer%params(2)%set(wo)

      call inp(1,1)%allocate(array_shape=[2,2])
      inp(1,1)%val(:,1) = [0.3_real32, 0.7_real32]
      inp(1,1)%val(:,2) = [1.0_real32, -1.0_real32]
      call causal_layer%forward(inp)
      first_before = causal_layer%output(1,1)%val(:,1)
      call dense_layer%forward(inp)
      dense_first = dense_layer%output(1,1)%val(:,1)

      ! Causal token 0 must equal V(token 0) = input token 0
      if(maxval(abs(first_before - inp(1,1)%val(:,1))) .gt. 1.0e-5_real32)then
         success = .false.
         write(0,*) 'causal first token does not match the value of token 0'
      end if

      inp(1,1)%val(:,2) = [-0.5_real32, 0.2_real32]
      call causal_layer%forward(inp)
      first_after = causal_layer%output(1,1)%val(:,1)
      if(maxval(abs(first_after - first_before)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'causal mask allowed future tokens to affect output'
      end if

      call dense_layer%forward(inp)
      if(maxval(abs(dense_layer%output(1,1)%val(:,1) - dense_first)) .lt. &
           1.0e-6_real32)then
         success = .false.
         write(0,*) 'non-causal attention ignored future tokens'
      end if

      call inp(1,1)%deallocate()
    end block


!-------------------------------------------------------------------------------
! Test 4: batch consistency
!-------------------------------------------------------------------------------
    write(*,*) "Test 4: batch consistency..."
    block
      type(multihead_attention_layer_type) :: layer
      type(array_type) IFX_TEST_SAVE, target :: grid(1,2), single(1,1)
      real(real32), allocatable :: out_a(:,:), out_b(:,:), out_single(:,:)
      integer :: i, s

      layer = multihead_attention_layer_type( &
           num_outputs=3, num_heads=1, use_bias=.true., activation='none')
      call layer%init(input_shape=[2,3])

      call grid(1,1)%allocate(array_shape=[2,3])
      call grid(1,2)%allocate(array_shape=[2,3])
      do s = 1, 2
         do i = 1, 2
            grid(1,s)%val(i,1) = 0.1_real32*real(i+s,real32)
            grid(1,s)%val(i,2) = -0.2_real32*real(i,real32)
            grid(1,s)%val(i,3) = 0.3_real32*real(s,real32)
         end do
      end do

      call layer%forward(grid)
      out_a = layer%output(1,1)%val
      out_b = layer%output(1,2)%val

      call single(1,1)%allocate(array_shape=[2,3])
      single(1,1)%val = grid(1,1)%val
      call layer%forward(single)
      out_single = layer%output(1,1)%val
      if(maxval(abs(out_single - out_a)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'attention batch output differs from single sequence'
      end if

      call single(1,1)%deallocate()
      call single(1,1)%allocate(array_shape=[2,3])
      single(1,1)%val = grid(1,2)%val
      call layer%forward(single)
      out_single = layer%output(1,1)%val
      if(maxval(abs(out_single - out_b)) .gt. 1.0e-6_real32)then
         success = .false.
         write(0,*) 'attention second batch output differs from single sequence'
      end if

      call single(1,1)%deallocate()
      call grid(1,1)%deallocate()
      call grid(1,2)%deallocate()
      deallocate(out_a, out_b, out_single)
    end block


!-------------------------------------------------------------------------------
! Test 5: text I/O round-trip
!-------------------------------------------------------------------------------
    write(*,*) "Test 5: text I/O..."
    block
      type(multihead_attention_layer_type) :: orig
      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: inp
      real(real32), allocatable :: out_orig(:,:), out_read(:,:)
      integer :: ip

      orig = multihead_attention_layer_type( &
           num_outputs=4, num_heads=2, causal=.true., use_bias=.true., &
           activation='tanh', kernel_initialiser='ones', &
           bias_initialiser='zeros')
      call orig%init(input_shape=[3,2])

      open(newunit=unit, file='test_multihead_attention_layer.txt', &
           status='replace', action='write')
      write(unit,'(A)') 'ATTENTION'
      call orig%print_to_unit(unit)
      write(unit,'(A)') 'END ATTENTION'
      close(unit)

      open(newunit=unit, file='test_multihead_attention_layer.txt', &
           status='old', action='read')
      block
        character(256) :: buffer
        read(unit,'(A)') buffer
      end block
      read_layer = read_multihead_attention_layer(unit)
      close(unit, status='delete')

      select type(rl => read_layer)
      type is(multihead_attention_layer_type)
         if(rl%num_inputs .ne. orig%num_inputs .or. &
              rl%num_outputs .ne. orig%num_outputs)then
            success = .false.
            write(0,*) 'read attention has wrong dimensions'
         end if
         if(rl%num_heads .ne. orig%num_heads)then
            success = .false.
            write(0,*) 'read attention has wrong num_heads'
         end if
         if(rl%causal .neqv. orig%causal)then
            success = .false.
            write(0,*) 'read attention lost the causal flag'
         end if
         if(rl%use_bias .neqv. orig%use_bias)then
            success = .false.
            write(0,*) 'read attention lost use_bias'
         end if
         if(any(rl%input_shape .ne. orig%input_shape))then
            success = .false.
            write(0,*) 'read attention lost its input shape'
         end if
         if(any(rl%output_shape .ne. orig%output_shape))then
            success = .false.
            write(0,*) 'read attention lost its output shape'
         end if
         if(trim(rl%activation%name) .ne. trim(orig%activation%name))then
            success = .false.
            write(0,*) 'read attention lost its activation'
         end if
         if(size(rl%params) .ne. size(orig%params))then
            success = .false.
            write(0,*) 'read attention has wrong number of params'
         else
            do ip = 1, size(orig%params)
               if(maxval(abs(rl%params(ip)%val(:,1) - &
                    orig%params(ip)%val(:,1))) .gt. 1.0e-5_real32)then
                  success = .false.
                  write(0,'("read attention has wrong params(",I0,")")') ip
               end if
            end do
         end if

         call inp(1,1)%allocate(array_shape=[3,2])
         inp(1,1)%val(:,1) = [0.2_real32, -0.1_real32, 0.4_real32]
         inp(1,1)%val(:,2) = [-0.3_real32, 0.5_real32, 0.1_real32]
         call orig%forward(inp)
         out_orig = orig%output(1,1)%val
         call rl%forward(inp)
         out_read = rl%output(1,1)%val
         if(maxval(abs(out_orig - out_read)) .gt. 1.0e-5_real32)then
            success = .false.
            write(0,*) 'read attention changed the forward output'
         end if
         call inp(1,1)%deallocate()
         deallocate(out_orig, out_read)
      class default
         success = .false.
         write(0,*) 'read attention returned the wrong layer type'
      end select
    end block


!-------------------------------------------------------------------------------
! Test 6: registry read
!-------------------------------------------------------------------------------
    write(*,*) "Test 6: registry read..."
    block
      integer :: idx
      type(multihead_attention_layer_type) :: source
      character(256) :: buffer

      call allocate_list_of_layer_types()
      idx = findloc([list_of_layer_types(:)%name], 'attention', dim=1)
      if(idx .eq. 0)then
         success = .false.
         write(0,*) 'attention is missing from the layer reader registry'
      else
         source = multihead_attention_layer_type( &
              num_outputs=4, num_heads=2, causal=.true.)
         call source%init(input_shape=[3,2])

         open(newunit=unit, file='test_multihead_attention_registry.txt', &
              status='replace', action='write')
         write(unit,'(A)') 'ATTENTION'
         call source%print_to_unit(unit)
         write(unit,'(A)') 'END ATTENTION'
         close(unit)

         open(newunit=unit, file='test_multihead_attention_registry.txt', &
              status='old', action='read')
         read(unit,'(A)') buffer
         read_layer = list_of_layer_types(idx)%read_ptr(unit)
         close(unit, status='delete')

         select type(rl => read_layer)
         type is(multihead_attention_layer_type)
            if(rl%num_heads .ne. 2 .or. .not.rl%causal)then
               success = .false.
               write(0,*) 'registry attention read has wrong hyperparameters'
            end if
            if(any(rl%output_shape .ne. [4,2]))then
               success = .false.
               write(0,*) 'registry attention read has wrong output shape'
            end if
         class default
            success = .false.
            write(0,*) 'registry attention read returned the wrong layer type'
         end select
      end if
    end block


!-------------------------------------------------------------------------------
! Test 7: finite-difference gradients
!-------------------------------------------------------------------------------
    write(*,*) "Test 7: finite-difference gradients (dense)..."
    block
      type(multihead_attention_layer_type) :: layer
      layer = multihead_attention_layer_type( &
           num_outputs=2, num_heads=2, use_bias=.true., activation='none')
      call layer%init(input_shape=[2,2])
      call set_gradient_parameters(layer)
      call run_gradient_check(layer, success, 'dense')
    end block

    write(*,*) "Test 7b: finite-difference gradients (causal)..."
    block
      type(multihead_attention_layer_type) :: layer
      layer = multihead_attention_layer_type( &
           num_outputs=2, num_heads=2, causal=.true., &
           use_bias=.true., activation='none')
      call layer%init(input_shape=[2,2])
      call set_gradient_parameters(layer)
      call run_gradient_check(layer, success, 'causal')
    end block


!-------------------------------------------------------------------------------
! Test 8: network compile/predict and ONNX export
!-------------------------------------------------------------------------------
    write(*,*) "Test 8: network smoke test..."
    block
      type(network_type) :: net
      real(real32), dimension(3,2) :: x
      real(real32), allocatable, dimension(:,:) :: prediction
      integer :: status, unit_tmp
      character(256) :: errmsg
      logical :: exists

      call net%add(input_layer_type(input_shape=[3,2]))
      call net%add(multihead_attention_layer_type( &
           num_outputs=4, num_heads=2), input_list=[1])
      call net%compile( &
           optimiser=sgd_optimiser_type(learning_rate=0.01_real32), &
           loss_method='mse', &
           batch_size=1, &
           verbose=0 &
      )

      x(:,1) = [0.1_real32, 0.2_real32, 0.3_real32]
      x(:,2) = [-0.1_real32, 0.4_real32, -0.2_real32]
      prediction = net%predict(x)
      if(any(shape(prediction) .ne. [4,2]))then
         success = .false.
         write(0,*) 'attention network produced the wrong output shape'
      end if
      if(.not.all(ieee_is_finite(prediction)))then
         success = .false.
         write(0,*) 'attention network produced non-finite output'
      end if

      inquire(file='test_multihead_attention_onnx.json', exist=exists)
      if(exists)then
         open(newunit=unit_tmp, &
              file='test_multihead_attention_onnx.json', status='old')
         close(unit_tmp, status='delete')
      end if
      call write_onnx('test_multihead_attention_onnx.json', net, &
           status=status, errmsg=errmsg)
      inquire(file='test_multihead_attention_onnx.json', exist=exists)
      if(status .ne. ATHENA_ONNX_OK .or. .not.exists)then
         success = .false.
         write(0,*) 'ONNX export failed for the attention layer'
         write(0,*) trim(errmsg)
         if(exists)then
            open(newunit=unit_tmp, &
                 file='test_multihead_attention_onnx.json', status='old')
            close(unit_tmp, status='delete')
         end if
      else
         block
           logical :: found_opset, found_attention, found_split
           logical :: found_q_heads, found_kv_heads, found_causal, found_scale
           character(512) :: line
           integer :: ios, onnx_unit
           found_opset = .false.
           found_attention = .false.
           found_split = .false.
           found_q_heads = .false.
           found_kv_heads = .false.
           found_causal = .false.
           found_scale = .false.
           open(newunit=onnx_unit, &
                file='test_multihead_attention_onnx.json', status='old')
           do
              read(onnx_unit,'(A)',iostat=ios) line
              if(ios .ne. 0) exit
              if(index(line,'"version": "28"') .gt. 0) found_opset = .true.
              if(index(line,'"opType": "Attention"') .gt. 0) &
                   found_attention = .true.
              if(index(line,'"opType": "Split"') .gt. 0) found_split = .true.
              if(index(line,'"name": "q_num_heads"') .gt. 0) &
                   found_q_heads = .true.
              if(index(line,'"name": "kv_num_heads"') .gt. 0) &
                   found_kv_heads = .true.
              if(index(line,'"name": "is_causal"') .gt. 0) &
                   found_causal = .true.
              if(index(line,'"name": "scale"') .gt. 0) found_scale = .true.
           end do
           close(onnx_unit)
           if(.not.found_opset)then
              success = .false.
              write(0,*) 'ONNX attention export did not declare opset 28'
           end if
           if(.not.found_attention)then
              success = .false.
              write(0,*) 'ONNX attention export did not emit an Attention node'
           end if
           if(.not.found_split)then
              success = .false.
              write(0,*) 'ONNX attention export did not emit a Split node'
           end if
           if(.not.found_q_heads)then
              success = .false.
              write(0,*) 'ONNX attention export missing q_num_heads attribute'
           end if
           if(.not.found_kv_heads)then
              success = .false.
              write(0,*) 'ONNX attention export missing kv_num_heads attribute'
           end if
           if(.not.found_causal)then
              success = .false.
              write(0,*) 'ONNX attention export missing is_causal attribute'
           end if
           if(.not.found_scale)then
              success = .false.
              write(0,*) 'ONNX attention export missing scale attribute'
           end if
         end block
         open(newunit=unit_tmp, &
              file='test_multihead_attention_onnx.json', status='old')
         close(unit_tmp, status='delete')
      end if
    end block


!-------------------------------------------------------------------------------
! Final result
!-------------------------------------------------------------------------------
    write(*,*)
    if(success)then
       write(*,*) "All multihead_attention_layer tests passed."
    else
       write(*,*) "Some multihead_attention_layer tests FAILED."
       stop 1
    end if

  contains

!-------------------------------------------------------------------------------
    subroutine set_gradient_parameters(layer)
      implicit none

      type(multihead_attention_layer_type), intent(inout) :: layer
      real(real32), allocatable :: wqkv(:,:), bqkv(:), wo(:,:), bo(:)
      integer :: i, j

      allocate(wqkv(3*layer%num_outputs,layer%num_inputs))
      allocate(bqkv(3*layer%num_outputs))
      allocate(wo(layer%num_outputs,layer%num_outputs))
      allocate(bo(layer%num_outputs))

      do j = 1, layer%num_inputs
         do i = 1, 3*layer%num_outputs
            wqkv(i,j) = 0.02_real32 * real(i,real32) - &
                 0.01_real32 * real(j,real32)
         end do
      end do
      do i = 1, 3*layer%num_outputs
         bqkv(i) = 0.01_real32 * real(i,real32)
      end do
      do j = 1, layer%num_outputs
         do i = 1, layer%num_outputs
            wo(i,j) = 0.05_real32 * real(i-j,real32)
         end do
      end do
      do i = 1, layer%num_outputs
         bo(i) = -0.01_real32 * real(i,real32)
      end do

      call layer%params(1)%set(wqkv)
      call layer%params(2)%set(bqkv)
      call layer%params(3)%set(wo)
      call layer%params(4)%set(bo)

      deallocate(wqkv, bqkv, wo, bo)

    end subroutine set_gradient_parameters

!-------------------------------------------------------------------------------
    subroutine run_gradient_check(layer, success, tag)
      implicit none

      type(multihead_attention_layer_type), intent(inout) :: layer
      logical, intent(inout) :: success
      character(*), intent(in) :: tag

      type(array_type) IFX_TEST_SAVE, dimension(1,1) :: xin
      type(array_type), pointer :: loss
      real(real32), allocatable :: x0(:,:), ana_x(:,:), p0(:,:), pa(:,:)
      integer :: np(4), ip, i, s, fails
      real(real32) :: eps, num
      real(8) :: l_plus, l_minus

      eps = 1.0e-3_real32
      fails = 0

      call xin(1,1)%allocate(array_shape=[layer%num_inputs,2])
      xin(1,1)%is_temporary = .false.
      call xin(1,1)%set_requires_grad(.true.)
      do s = 1, 2
         do i = 1, layer%num_inputs
            xin(1,1)%val(i,s) = 0.2_real32*real(i,real32) - &
                 0.1_real32*real(s,real32) + 0.05_real32
         end do
      end do

      call layer%forward(xin)
      loss => diff_sum(squared(layer%output(1,1)))
      call loss%grad_reverse()

      allocate(x0(layer%num_inputs,2), ana_x(layer%num_inputs,2))
      x0 = xin(1,1)%val
      if(.not.associated(xin(1,1)%grad))then
         success = .false.
         write(0,'("attention (",A,") input gradient was not accumulated")') tag
         deallocate(x0, ana_x)
         if(associated(loss)) call loss%release_expression()
         call xin(1,1)%deallocate()
         return
      end if
      ana_x = xin(1,1)%grad%val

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
            write(0,'("attention (",A,") missing parameter gradient for ", &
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

      do ip = 1, size(layer%params)
         do i = 1, np(ip)
            layer%params(ip)%val(i,1) = p0(i,ip) + eps
            call numeric_attention_loss(layer, xin, l_plus)
            layer%params(ip)%val(i,1) = p0(i,ip) - eps
            call numeric_attention_loss(layer, xin, l_minus)
            layer%params(ip)%val(i,1) = p0(i,ip)
            num = real((l_plus - l_minus) / (2.0_8*eps), real32)
            call check_value(pa(i,ip), num, 'parameter', ip, tag, fails)
         end do
      end do

      do s = 1, 2
         do i = 1, layer%num_inputs
            xin(1,1)%val(i,s) = x0(i,s) + eps
            call numeric_attention_loss(layer, xin, l_plus)
            xin(1,1)%val(i,s) = x0(i,s) - eps
            call numeric_attention_loss(layer, xin, l_minus)
            xin(1,1)%val(i,s) = x0(i,s)
            num = real((l_plus - l_minus) / (2.0_8*eps), real32)
            call check_value(ana_x(i,s), num, 'input', s, tag, fails)
         end do
      end do

      if(fails .ne. 0)then
         success = .false.
         write(0,'("attention (",A,") finite-difference failures: ",I0)') &
              tag, fails
      end if

      deallocate(p0, pa, x0, ana_x)
      call xin(1,1)%deallocate()

    end subroutine run_gradient_check

!-------------------------------------------------------------------------------
    subroutine numeric_attention_loss(layer, xin, l)
      implicit none

      type(multihead_attention_layer_type), intent(inout) :: layer
      type(array_type), intent(in) :: xin(1,1)
      real(8), intent(out) :: l

      call layer%forward(xin)
      l = sum(real(layer%output(1,1)%val, 8)**2)

    end subroutine numeric_attention_loss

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

  end subroutine run_test_multihead_attention_layer
end module test_multihead_attention_layer_case
