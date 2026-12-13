module athena__onnx
  !! Module containing the types and interfaces for ONNX operations
  use athena__network, only: network_type
  implicit none


  private

  public :: write_onnx
  public :: read_onnx
  public :: read_onnx_into


  interface
     module subroutine write_onnx( &
          file, network, format, status, errmsg, verbose)
       class(network_type), intent(in) :: network
       !! Instance of network
       character(*), intent(in) :: file
       !! File to export the network to
       class(*), optional, intent(in) :: format
       !! Export format: 'athena_abstract' (default) or 'onnx_expanded'
       integer, optional, intent(out) :: status
       !! Export status (ATHENA_ONNX_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Export error message
       integer, optional, intent(in) :: verbose
       !! Verbosity level
     end subroutine write_onnx

     module subroutine read_onnx_into(network, file, verbose, status, errmsg)
       type(network_type), intent(out) :: network
       !! Network instance to populate
       character(*), intent(in) :: file
       !! File to import the network from
       integer, optional, intent(in) :: verbose
       !! Verbosity level (0=quiet, 1=normal, 2=debug)
       integer, optional, intent(out) :: status
       !! Import status (ATHENA_ONNX_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Import error message
     end subroutine read_onnx_into

     module function read_onnx(file, verbose, status, errmsg) result(network)
       character(*), intent(in) :: file
       !! File to import the network from
       integer, optional, intent(in) :: verbose
       !! Verbosity level (0=quiet, 1=normal, 2=debug)
       integer, optional, intent(out) :: status
       !! Import status (ATHENA_ONNX_* constant)
       character(*), optional, intent(out) :: errmsg
       !! Import error message
       type(network_type) :: network
       !! Network instance
     end function read_onnx
  end interface

end module athena__onnx
