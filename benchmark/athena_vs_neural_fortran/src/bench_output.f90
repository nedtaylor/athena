module bench_output
  !! Optional CSV output shared by every Fortran benchmark app.
  !!
  !! Each app parses an optional `--output=PATH`, `--output PATH` or `-o PATH`
  !! command-line argument and appends one row per reported result to that
  !! file. Missing files and empty files are created and given a header first;
  !! existing non-empty files are appended to unchanged.
  use iso_fortran_env, only: real64
  implicit none
  private

  !! Sentinel used for integer fields that were never populated.
  integer, parameter :: unset_int = -huge(1)
  !! Sentinel used for real fields that were never populated.
  real(real64), parameter :: unset_real = -huge(1.0_real64)

  character(len=*), parameter :: csv_header = &
       'benchmark,library,device,threads,depth,width,params,batch,samples,' // &
       'steps,repeats,train_s,cpu_s,samples_per_s,steps_per_s,us_per_step,' // &
       'test_acc,test_loss,test_mse,final_mse'

  type :: bench_csv_row
     !! One benchmark result. Fields left at their sentinel defaults are
     !! written as empty CSV fields, not as sentinel numbers.
     character(len=64) :: benchmark = ''
     character(len=64) :: library = ''
     character(len=16) :: device = 'cpu'
     integer :: threads = unset_int
     integer :: depth = unset_int
     integer :: width = unset_int
     integer :: params = unset_int
     integer :: batch = unset_int
     integer :: samples = unset_int
     integer :: steps = unset_int
     integer :: repeats = unset_int
     real(real64) :: train_s = unset_real
     real(real64) :: cpu_s = unset_real
     real(real64) :: samples_per_s = unset_real
     real(real64) :: steps_per_s = unset_real
     real(real64) :: us_per_step = unset_real
     real(real64) :: test_acc = unset_real
     real(real64) :: test_loss = unset_real
     real(real64) :: test_mse = unset_real
     real(real64) :: final_mse = unset_real
   contains
     procedure :: write => write_row
  end type bench_csv_row

  public :: bench_csv_row, unset_int, unset_real
  public :: parse_output_argument, open_csv, first_positional_argument
  public :: bench_threads

contains

  subroutine write_row(this, unit)
    !! Write one CSV row followed by a newline.
    class(bench_csv_row), intent(in) :: this
    integer, intent(in) :: unit

    character(len=1024) :: line
    integer :: pos, field

    pos = 0
    field = 0
    call put_text(line, pos, field, this%benchmark)
    call put_text(line, pos, field, this%library)
    call put_text(line, pos, field, this%device)
    if (this%threads == unset_int) then
       call put_int(line, pos, field, bench_threads())
    else
       call put_int(line, pos, field, this%threads)
    end if
    call put_int(line, pos, field, this%depth)
    call put_int(line, pos, field, this%width)
    call put_int(line, pos, field, this%params)
    call put_int(line, pos, field, this%batch)
    call put_int(line, pos, field, this%samples)
    call put_int(line, pos, field, this%steps)
    call put_int(line, pos, field, this%repeats)
    call put_real(line, pos, field, this%train_s)
    call put_real(line, pos, field, this%cpu_s)
    call put_real(line, pos, field, this%samples_per_s)
    call put_real(line, pos, field, this%steps_per_s)
    call put_real(line, pos, field, this%us_per_step)
    call put_real(line, pos, field, this%test_acc)
    call put_real(line, pos, field, this%test_loss)
    call put_real(line, pos, field, this%test_mse)
    call put_real(line, pos, field, this%final_mse)

    write(unit, '(a)') line(:pos)
  end subroutine write_row

  integer function bench_threads() result(threads)
    !! Configured OpenMP thread count, or 1 when built without OpenMP.
#ifdef _OPENMP
    use omp_lib, only: omp_get_max_threads
#endif

#ifdef _OPENMP
    threads = omp_get_max_threads()
#else
    threads = 1
#endif
  end function bench_threads

  subroutine parse_output_argument(path)
    !! Find the first `--output=PATH`, `--output PATH` or `-o PATH` argument.
    character(len=*), intent(out) :: path

    character(len=1024) :: argument
    integer :: i, num_args

    path = ''
    num_args = command_argument_count()
    do i = 1, num_args
       call get_command_argument(i, argument)
       if (trim(argument) == '--output') then
          if (i < num_args) call get_command_argument(i + 1, path)
          exit
       else if (index(trim(argument), '--output=') == 1) then
          path = argument(len('--output=') + 1:)
          exit
       else if (trim(argument) == '-o') then
          if (i < num_args) call get_command_argument(i + 1, path)
          exit
       end if
    end do
  end subroutine parse_output_argument

  subroutine first_positional_argument(value)
    !! First command-line argument that is not an output option or its value.
    !!
    !! Apps that also take a positional argument (the MNIST data directory)
    !! use this so `--output=PATH` may appear before or after it.
    character(len=*), intent(out) :: value

    character(len=1024) :: argument
    integer :: i, num_args
    logical :: skip_value

    value = ''
    skip_value = .false.
    num_args = command_argument_count()
    do i = 1, num_args
       call get_command_argument(i, argument)
       if (skip_value) then
          skip_value = .false.
          cycle
       end if
       if (trim(argument) == '--output' .or. trim(argument) == '-o') then
          skip_value = .true.
          cycle
       end if
       if (index(trim(argument), '--output=') == 1) cycle
       value = argument
       return
    end do
  end subroutine first_positional_argument

  subroutine open_csv(unit, path)
    !! Open `path` for appending, writing the header to a new or empty file.
    integer, intent(out) :: unit
    character(len=*), intent(in) :: path

    logical :: exists, needs_header
    integer :: file_size, status

    ! Defined even if INQUIRE cannot report a size, so that the .or. below
    ! never reads an undefined value.
    file_size = -1
    inquire(file=path, exist=exists, size=file_size, iostat=status)
    if (status /= 0) error stop "bench_output: cannot inspect '" // path // "'"

    needs_header = .not. exists .or. file_size <= 0
    if (needs_header) then
       open(newunit=unit, file=path, status='replace', action='write', &
            form='formatted', iostat=status)
    else
       open(newunit=unit, file=path, status='old', action='write', &
            form='formatted', position='append', iostat=status)
    end if
    if (status /= 0) &
         error stop "bench_output: cannot open '" // path // "' for CSV output"

    if (needs_header) then
       write(unit, '(a)') csv_header
       flush(unit)
    end if
  end subroutine open_csv

  subroutine begin_field(buffer, pos, field)
    !! Terminate the previous field with a comma.
    character(len=*), intent(inout) :: buffer
    integer, intent(inout) :: pos
    integer, intent(inout) :: field

    if (field > 0) then
       pos = pos + 1
       buffer(pos:pos) = ','
    end if
    field = field + 1
  end subroutine begin_field

  subroutine append_raw(buffer, pos, text)
    !! Append `text` to `buffer` at `pos`; empty text adds no characters.
    character(len=*), intent(inout) :: buffer
    integer, intent(inout) :: pos
    character(len=*), intent(in) :: text

    if (len(text) == 0) return
    if (pos + len(text) > len(buffer)) &
         error stop "bench_output: CSV row exceeds the line buffer"
    buffer(pos + 1:pos + len(text)) = text
    pos = pos + len(text)
  end subroutine append_raw

  subroutine put_text(buffer, pos, field, value)
    !! Write a text field, or nothing for a blank value.
    character(len=*), intent(inout) :: buffer
    integer, intent(inout) :: pos
    integer, intent(inout) :: field
    character(len=*), intent(in) :: value

    call begin_field(buffer, pos, field)
    call append_raw(buffer, pos, trim(adjustl(value)))
  end subroutine put_text

  subroutine put_int(buffer, pos, field, value)
    !! Write an integer field, or nothing for the unset sentinel.
    character(len=*), intent(inout) :: buffer
    integer, intent(inout) :: pos
    integer, intent(inout) :: field
    integer, intent(in) :: value

    character(len=32) :: text

    call begin_field(buffer, pos, field)
    if (value /= unset_int) then
       write(text, '(i0)') value
       call append_raw(buffer, pos, trim(text))
    end if
  end subroutine put_int

  subroutine put_real(buffer, pos, field, value)
    !! Write a real field, or nothing for the unset sentinel.
    character(len=*), intent(inout) :: buffer
    integer, intent(inout) :: pos
    integer, intent(inout) :: field
    real(real64), intent(in) :: value

    character(len=32) :: text

    call begin_field(buffer, pos, field)
    if (value /= unset_real) then
       write(text, '(es24.16e3)') value
       call append_raw(buffer, pos, trim(adjustl(text)))
    end if
  end subroutine put_real

end module bench_output
