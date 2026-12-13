module athena__checkpoint_io
  !! Module containing binary stream helpers for model state and checkpoints
  !!
  !! This module provides the low-level primitives used by the network
  !! model-state and checkpoint readers/writers. Files use a small,
  !! architecture-independent header followed by little-endian-style scalar
  !! and array records written with unformatted stream access.
  use coreutils, only: real32
  use athena__io_utils, only: athena__version__
  use athena__misc_types, only: &
       ATHENA_MODEL_OK, ATHENA_MODEL_INVALID, ATHENA_MODEL_IO_ERROR
  use, intrinsic :: iso_fortran_env, only: int32, int64
  implicit none

  private

  public :: CHECKPOINT_MAGIC_MODEL, CHECKPOINT_MAGIC_CHECKPOINT
  public :: CHECKPOINT_FORMAT_VERSION, CHECKPOINT_ENDIAN
  public :: write_header, read_header
  public :: write_i32, read_i32
  public :: write_i64, read_i64
  public :: write_real32, read_real32
  public :: write_real32_array, read_real32_array
  public :: write_string, read_string
  public :: write_fixed, read_fixed
  public :: write_logical, read_logical

  character(len=14), parameter :: CHECKPOINT_MAGIC_MODEL = "ATHENA MODELST"
  !! Magic string for model-state files
  character(len=14), parameter :: CHECKPOINT_MAGIC_CHECKPOINT = "ATHENA CHECKPT"
  !! Magic string for full checkpoint files
  integer(int32), parameter :: CHECKPOINT_FORMAT_VERSION = 1_int32
  !! Binary format version
  integer(int32), parameter :: CHECKPOINT_ENDIAN = int(z'01020304', int32)
  !! Endianness marker


contains

!###############################################################################
  subroutine write_header(unit, magic, status)
    !! Write the common file header
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! File unit
    character(*), intent(in) :: magic
    !! Magic string identifying the file type
    integer, intent(inout) :: status
    !! Status (ATHENA_MODEL_* constant)

    character(16) :: magic_
    !! Fixed-width magic string
    character(16) :: version
    !! athena version string
    integer(int32) :: real32_size
    !! Size of a real32 in bytes
    integer :: stat
    !! I/O status

    if(status.ne.ATHENA_MODEL_OK) return

    magic_ = magic
    version = athena__version__
    real32_size = int(storage_size(0._real32) / 8, int32)

    write(unit,iostat=stat) magic_
    if(stat.eq.0) write(unit,iostat=stat) CHECKPOINT_FORMAT_VERSION
    if(stat.eq.0) write(unit,iostat=stat) CHECKPOINT_ENDIAN
    if(stat.eq.0) write(unit,iostat=stat) version
    if(stat.eq.0) write(unit,iostat=stat) real32_size
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR

  end subroutine write_header
!-------------------------------------------------------------------------------
  subroutine read_header(unit, expected_magic, status, errmsg)
    !! Read and validate the common file header
    implicit none

    ! Arguments
    integer, intent(in) :: unit
    !! File unit
    character(*), intent(in) :: expected_magic
    !! Expected magic string
    integer, intent(inout) :: status
    !! Status (ATHENA_MODEL_* constant)
    character(*), optional, intent(inout) :: errmsg
    !! Error message

    character(16) :: magic, expected
    !! Fixed-width magic strings
    character(16) :: version
    !! athena version string
    character(256) :: err_msg
    !! Internal error message
    integer(int32) :: format_version, endian, real32_size
    !! Header values
    integer :: stat
    !! I/O status

    err_msg = ''
    if(status.ne.ATHENA_MODEL_OK) return

    expected = expected_magic
    read(unit,iostat=stat) magic
    if(stat.ne.0)then
       status = ATHENA_MODEL_IO_ERROR
       err_msg = "could not read file header"
    else if(magic.ne.expected)then
       status = ATHENA_MODEL_INVALID
       err_msg = "unrecognised file type (magic mismatch)"
    end if
    if(status.eq.ATHENA_MODEL_OK)then
       read(unit,iostat=stat) format_version
       if(stat.ne.0)then
          status = ATHENA_MODEL_IO_ERROR
          err_msg = "could not read format version"
       else if(format_version.ne.CHECKPOINT_FORMAT_VERSION)then
          status = ATHENA_MODEL_INVALID
          write(err_msg,'("unsupported file format version ",I0)') &
               format_version
       end if
    end if
    if(status.eq.ATHENA_MODEL_OK)then
       read(unit,iostat=stat) endian
       if(stat.ne.0)then
          status = ATHENA_MODEL_IO_ERROR
          err_msg = "could not read endian marker"
       else if(endian.ne.CHECKPOINT_ENDIAN)then
          status = ATHENA_MODEL_INVALID
          err_msg = "file was written on an incompatible machine"
       end if
    end if
    if(status.eq.ATHENA_MODEL_OK)then
       read(unit,iostat=stat) version
       if(stat.ne.0)then
          status = ATHENA_MODEL_IO_ERROR
          err_msg = "could not read athena version"
       end if
    end if
    if(status.eq.ATHENA_MODEL_OK)then
       read(unit,iostat=stat) real32_size
       if(stat.ne.0)then
          status = ATHENA_MODEL_IO_ERROR
          err_msg = "could not read real32 size"
       else if(real32_size.ne.int(storage_size(0._real32) / 8, int32))then
          status = ATHENA_MODEL_INVALID
          err_msg = "real32 representation is incompatible"
       end if
    end if

    if(present(errmsg)) errmsg = trim(err_msg)

  end subroutine read_header
!###############################################################################


!###############################################################################
  subroutine write_i32(unit, value, status)
    !! Write a 32-bit integer
    implicit none
    integer, intent(in) :: unit
    integer(int32), intent(in) :: value
    integer, intent(inout) :: status
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    write(unit,iostat=stat) value
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine write_i32
!-------------------------------------------------------------------------------
  subroutine read_i32(unit, value, status)
    !! Read a 32-bit integer
    implicit none
    integer, intent(in) :: unit
    integer(int32), intent(out) :: value
    integer, intent(inout) :: status
    integer :: stat
    value = 0_int32
    if(status.ne.ATHENA_MODEL_OK) return
    read(unit,iostat=stat) value
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine read_i32
!-------------------------------------------------------------------------------
  subroutine write_i64(unit, value, status)
    !! Write a 64-bit integer
    implicit none
    integer, intent(in) :: unit
    integer(int64), intent(in) :: value
    integer, intent(inout) :: status
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    write(unit,iostat=stat) value
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine write_i64
!-------------------------------------------------------------------------------
  subroutine read_i64(unit, value, status)
    !! Read a 64-bit integer
    implicit none
    integer, intent(in) :: unit
    integer(int64), intent(out) :: value
    integer, intent(inout) :: status
    integer :: stat
    value = 0_int64
    if(status.ne.ATHENA_MODEL_OK) return
    read(unit,iostat=stat) value
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine read_i64
!-------------------------------------------------------------------------------
  subroutine write_real32(unit, value, status)
    !! Write a 32-bit real
    implicit none
    integer, intent(in) :: unit
    real(real32), intent(in) :: value
    integer, intent(inout) :: status
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    write(unit,iostat=stat) value
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine write_real32
!-------------------------------------------------------------------------------
  subroutine read_real32(unit, value, status)
    !! Read a 32-bit real
    implicit none
    integer, intent(in) :: unit
    real(real32), intent(out) :: value
    integer, intent(inout) :: status
    integer :: stat
    value = 0._real32
    if(status.ne.ATHENA_MODEL_OK) return
    read(unit,iostat=stat) value
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine read_real32
!-------------------------------------------------------------------------------
  subroutine write_real32_array(unit, values, status)
    !! Write a 32-bit real array
    implicit none
    integer, intent(in) :: unit
    real(real32), dimension(:), intent(in) :: values
    integer, intent(inout) :: status
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    write(unit,iostat=stat) values
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine write_real32_array
!-------------------------------------------------------------------------------
  subroutine read_real32_array(unit, values, status)
    !! Read a 32-bit real array
    implicit none
    integer, intent(in) :: unit
    real(real32), dimension(:), intent(inout) :: values
    integer, intent(inout) :: status
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    if(size(values).eq.0) return
    read(unit,iostat=stat) values
    if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
  end subroutine read_real32_array
!-------------------------------------------------------------------------------
  subroutine write_logical(unit, value, status)
    !! Write a logical as a 32-bit integer
    implicit none
    integer, intent(in) :: unit
    logical, intent(in) :: value
    integer, intent(inout) :: status
    integer(int32) :: ivalue
    if(status.ne.ATHENA_MODEL_OK) return
    ivalue = 0_int32
    if(value) ivalue = 1_int32
    call write_i32(unit, ivalue, status)
  end subroutine write_logical
!-------------------------------------------------------------------------------
  subroutine read_logical(unit, value, status)
    !! Read a logical from a 32-bit integer
    implicit none
    integer, intent(in) :: unit
    logical, intent(out) :: value
    integer, intent(inout) :: status
    integer(int32) :: ivalue
    value = .false.
    if(status.ne.ATHENA_MODEL_OK) return
    call read_i32(unit, ivalue, status)
    if(status.ne.ATHENA_MODEL_OK) return
    value = ivalue.ne.0_int32
  end subroutine read_logical
!-------------------------------------------------------------------------------
  subroutine write_string(unit, value, status)
    !! Write a length-prefixed string
    implicit none
    integer, intent(in) :: unit
    character(*), intent(in) :: value
    integer, intent(inout) :: status
    integer(int32) :: length
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    length = int(len_trim(value), int32)
    call write_i32(unit, length, status)
    if(status.ne.ATHENA_MODEL_OK) return
    if(length.gt.0)then
       write(unit,iostat=stat) value(1:length)
       if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
    end if
  end subroutine write_string
!-------------------------------------------------------------------------------
  subroutine read_string(unit, value, status)
    !! Read a length-prefixed string
    implicit none
    integer, intent(in) :: unit
    character(*), intent(out) :: value
    integer, intent(inout) :: status
    integer(int32) :: length
    integer :: stat
    value = ''
    if(status.ne.ATHENA_MODEL_OK) return
    call read_i32(unit, length, status)
    if(status.ne.ATHENA_MODEL_OK) return
    if(length.lt.0_int32 .or. length.gt.int(len(value), int32))then
       status = ATHENA_MODEL_INVALID
       return
    end if
    if(length.gt.0)then
       read(unit,iostat=stat) value(1:length)
       if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
    end if
  end subroutine read_string
!-------------------------------------------------------------------------------
  subroutine write_fixed(unit, value, length, status)
    !! Write exactly `length` characters
    implicit none
    integer, intent(in) :: unit
    character(*), intent(in) :: value
    integer, intent(in) :: length
    integer, intent(inout) :: status
    integer :: stat
    if(status.ne.ATHENA_MODEL_OK) return
    if(length.lt.0 .or. length.gt.len(value))then
       status = ATHENA_MODEL_INVALID
       return
    end if
    if(length.gt.0)then
       write(unit,iostat=stat) value(1:length)
       if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
    end if
  end subroutine write_fixed
!-------------------------------------------------------------------------------
  subroutine read_fixed(unit, value, length, status)
    !! Read exactly `length` characters
    implicit none
    integer, intent(in) :: unit
    character(*), intent(out) :: value
    integer, intent(in) :: length
    integer, intent(inout) :: status
    integer :: stat
    value = ''
    if(status.ne.ATHENA_MODEL_OK) return
    if(length.lt.0 .or. length.gt.len(value))then
       status = ATHENA_MODEL_INVALID
       return
    end if
    if(length.gt.0)then
       read(unit,iostat=stat) value(1:length)
       if(stat.ne.0) status = ATHENA_MODEL_IO_ERROR
    end if
  end subroutine read_fixed
!###############################################################################

end module athena__checkpoint_io
