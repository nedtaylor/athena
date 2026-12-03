module athena__threads
  !! Shared OpenMP thread configuration for athena examples and benchmarks.
  !!
  !! `configure_threads` selects a thread count from the environment or the
  !! caller, applies it to the OpenMP runtime, and installs an explicit
  !! diffstruc context so both diffstruc kernels and athena's own `!$omp`
  !! loops see the same count. Environment parsing lives in coreutils and
  !! per-array thread resolution in diffstruc's `effective_threads`.
  use coreutils, only: get_env_int
  use diffstruc, only: array_context_type, new_context, set_default_context
#ifdef _OPENMP
  use omp_lib, only: omp_set_num_threads, omp_get_max_threads
#endif
  implicit none
  private

  public :: configure_threads

contains

!###############################################################################
  subroutine configure_threads(config_threads, ctx, nthreads)
    !! Select and install the thread count for the current program.
    !!
    !! Precedence: `OMP_NUM_THREADS` > `config_threads` > runtime maximum
    !! (when OpenMP is available) > 1.
    integer, intent(in) :: config_threads
    !! Thread count from the program's configuration (0 = not specified)
    type(array_context_type), intent(out) :: ctx
    !! Context installed as this thread's diffstruc default
    integer, intent(out) :: nthreads
    !! Selected thread count

    integer :: n

    n = get_env_int('OMP_NUM_THREADS', 0)
    if(n <= 0) n = config_threads
    if(n <= 0) then
#ifdef _OPENMP
       n = omp_get_max_threads()
#else
       n = 1
#endif
    end if
    n = max(1, n)

#ifdef _OPENMP
    call omp_set_num_threads(n)
#endif

    ! A fresh context captures the runtime maximum and stores the requested
    ! count used by diffstruc's team_size and athena's effective_threads calls.
    call new_context(ctx, n_threads=n)
    call set_default_context(ctx)
    nthreads = n

    write(*,'("Threads: ",I0)') nthreads
  end subroutine configure_threads
!###############################################################################

end module athena__threads
