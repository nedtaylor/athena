program attention_sequence_example
  !! Train a causal multi-head self-attention layer on a causal prefix-mean task
  use athena, only: &
       network_type, input_layer_type, multihead_attention_layer_type, &
       adam_optimiser_type, clip_type, random_setup
  use coreutils, only: real32
  use diffstruc, only: array_type
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none

  integer, parameter :: embed_dim = 4
  integer, parameter :: seq_len = 4
  integer, parameter :: num_heads = 2
  integer, parameter :: num_epochs = 1000

  type(network_type) :: network
  class(clip_type), allocatable :: clip
  type(array_type), pointer :: loss
  real(real32), dimension(embed_dim,seq_len) :: x
  real(real32), dimension(embed_dim,seq_len) :: target
  real(real32), allocatable, dimension(:,:) :: prediction
  real(real32) :: initial_mse, final_mse
  integer :: i, s, epoch

  call random_setup(20261209, restart=.true.)

!-------------------------------------------------------------------------------
! Deterministic synthetic sequence. The causal attention task is to produce the
! prefix mean at each position, which only needs the current and earlier tokens.
!-------------------------------------------------------------------------------
  do s = 1, seq_len
     x(1,s) = sin(0.8_real32*real(s,real32))
     x(2,s) = cos(0.5_real32*real(s,real32)) + 0.2_real32*real(s,real32)
     x(3,s) = 0.3_real32*real(s,real32) - 0.1_real32
     x(4,s) = tanh(0.4_real32*real(s,real32))
  end do
  do s = 1, seq_len
     do i = 1, embed_dim
        target(i,s) = sum(x(i,1:s)) / real(s, real32)
     end do
  end do

!-------------------------------------------------------------------------------
! Input [embed_dim, seq_len] -> causal multi-head self-attention
!-------------------------------------------------------------------------------
  call network%add(input_layer_type(input_shape=[embed_dim,seq_len]))
  call network%add(multihead_attention_layer_type( &
       num_outputs=embed_dim, num_heads=num_heads, causal=.true., &
       activation='none'), input_list=[1])

  allocate(clip, source=clip_type(-1.0_real32, 1.0_real32))
  call network%compile( &
       optimiser=adam_optimiser_type( &
            clip_dict=clip, learning_rate=5.E-3_real32), &
       loss_method='mse', &
       metrics=['loss'], &
       batch_size=1, &
       verbose=0 &
  )

!-------------------------------------------------------------------------------
! Train and report
!-------------------------------------------------------------------------------
  initial_mse = sequence_mse(network, x, target)

  allocate(network%expected_array(1,1))
  call network%expected_array(1,1)%allocate(source=target)

  do epoch = 1, num_epochs
     call network%forward(x)
     loss => network%loss_eval(1,1)
     call loss%grad_reverse()
     call network%update()
     call loss%nullify_graph()
     loss => null()
  end do

  final_mse = sequence_mse(network, x, target)
  prediction = network%predict(x)

  write(*,'("Causal multi-head attention example")')
  write(*,'("  initial MSE: ",ES12.5)') initial_mse
  write(*,'("  final MSE:   ",ES12.5)') final_mse
  write(*,'("  output shape:",2(1X,I0))') shape(prediction)
  write(*,'("  first predicted token: ",*(1X,F8.4))') prediction(:,1)
  write(*,'("  first target token:    ",*(1X,F8.4))') target(:,1)
  write(*,'("  last predicted token:  ",*(1X,F8.4))') prediction(:,seq_len)
  write(*,'("  last target token:     ",*(1X,F8.4))') target(:,seq_len)

  if(.not.ieee_is_finite(initial_mse) .or. &
       .not.ieee_is_finite(final_mse) .or. &
       .not.all(ieee_is_finite(prediction)))then
     write(0,*) "attention_sequence: non-finite loss or prediction"
     stop 1
  end if
  if(final_mse .ge. initial_mse)then
     write(0,*) "attention_sequence: loss did not improve"
     stop 1
  end if

contains

!-------------------------------------------------------------------------------
  real(real32) function sequence_mse(net, inputs, targets) result(mse)
    !! MSE for one sequence sample
    implicit none

    type(network_type), intent(inout) :: net
    real(real32), dimension(:,:), intent(in) :: inputs, targets
    real(real32), allocatable, dimension(:,:) :: output

    output = net%predict(inputs)
    mse = sum((output - targets)**2) / real(size(targets), real32)

  end function sequence_mse

end program attention_sequence_example
