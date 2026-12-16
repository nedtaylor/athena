module test_io_layer_coverage_case
  use athena__container_layer, only: list_of_layer_types, allocate_list_of_layer_types
  implicit none
  private
  public :: run_test_io_layer_coverage
contains
  subroutine run_test_io_layer_coverage()
    integer, parameter :: num_manifest = 40
    character(64), dimension(num_manifest) :: manifest_names
    character(64), dimension(num_manifest) :: manifest_tests
    logical :: success, found
    integer :: i, j

    success = .true.

    if(.not.allocated(list_of_layer_types)) call allocate_list_of_layer_types()

    manifest_names = [ character(64) :: &
         "actv", "add", &
         "avgpool1d", "avgpool2d", "avgpool3d", &
         "batchnorm0d", "batchnorm1d", "batchnorm2d", "batchnorm3d", &
         "block", "concat", &
         "conv1d", "conv2d", "conv3d", &
         "dropblock2d", "dropblock3d", "dropout", &
         "duvenaud", "dynamic_lno", "fixed_lno", &
         "flatten", "full", "graph_nop", "input", "kipf", &
         "maxpool1d", "maxpool2d", "maxpool3d", &
         "neural_operator", "orthogonal_attention", "orthogonal_nop", &
         "pad1d", "pad2d", "pad3d", "recurrent", "reshape", &
         "spectral_filter", "attention", "router", "moe_combine" ]

    manifest_tests = [ character(64) :: &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", &
         "test_onnx_duvenaud_gnn", "test_onnx_nop", "test_onnx_nop", &
         "test_io_layer_matrix", "test_io_layer_matrix", "test_gno_layer", &
         "test_io_layer_matrix", "test_onnx_gnn", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", &
         "test_onnx_nop", "test_onnx_nop", "test_onnx_nop", &
         "test_io_layer_matrix", "test_io_layer_matrix", &
         "test_io_layer_matrix", "test_recurrent_layer", &
         "test_io_layer_matrix", &
         "test_onnx_nop", "test_multihead_attention_layer", &
         "test_router_layer", "test_moe_combine_layer" ]

    if(size(manifest_names).ne.size(manifest_tests))then
       success = .false.
       write(0,*) 'manifest name/test arrays have different lengths'
    end if

    do i = 1, size(list_of_layer_types)
       if(len_trim(list_of_layer_types(i)%name).eq.0)then
          success = .false.
          write(0,*) 'registry contains an empty layer name'
       end if
       do j = i + 1, size(list_of_layer_types)
          if(trim(list_of_layer_types(i)%name).eq. &
               trim(list_of_layer_types(j)%name))then
             success = .false.
             write(0,*) 'registry contains duplicate layer name: ', &
                  trim(list_of_layer_types(i)%name)
          end if
       end do
    end do

    do i = 1, size(list_of_layer_types)
       found = .false.
       do j = 1, size(manifest_names)
          if(trim(list_of_layer_types(i)%name).eq. &
               trim(manifest_names(j)))then
             found = .true.
             exit
          end if
       end do
       if(.not.found)then
          success = .false.
          write(0,*) 'registry layer has no IO manifest entry: ', &
               trim(list_of_layer_types(i)%name)
       end if
    end do

    do i = 1, size(manifest_names)
       found = .false.
       do j = 1, size(list_of_layer_types)
          if(trim(manifest_names(i)).eq. &
               trim(list_of_layer_types(j)%name))then
             found = .true.
             exit
          end if
       end do
       if(.not.found)then
          success = .false.
          write(0,*) 'manifest entry is not registered: ', &
               trim(manifest_names(i))
       end if
    end do

    if(success)then
       write(*,*) 'test_io_layer_coverage passed all tests'
    else
       write(0,*) 'test_io_layer_coverage failed one or more tests'
       stop 1
    end if

  end subroutine run_test_io_layer_coverage
end module test_io_layer_coverage_case
