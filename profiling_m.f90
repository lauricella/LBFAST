#include "defines.h"

#define IOOUT 6
#define ZERO 0.0
module profiling_m

!***********************************************************************
!
!     LBsoft module containing subroutines for profiling code
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification July 2018
!
!***********************************************************************
!
!     Use in LBFAST: LBFAST.f90 switches the timers on (set_value_ldiagnostic) and calls
!     timer_init and startPreprocessingTime before the setup. In integrator_module every timed
!     call is enclosed by start_timing2(section,routine) and end_timing2(section,routine); the
!     sections are LB (GPU kernels, boundary conditions and halo exchanges) and IO (field output
!     and time-limit checks). After the time loop, LBFAST.f90 calls printSimulationTime, which
!     prints the total times to unit 6, and print_timing_final, which writes the summary to unit
!     6 and to time.dat. The times are measured by every rank but printed by rank 0 only, without
!     reduction over the ranks.
!
#ifdef MPI
   use mpi_template, only : myrank,nprocs
   use mpi
#endif

#ifdef CUDA
   use cudafor
#endif
#ifdef _OPENACC
   use openacc
#endif
   implicit none

#ifndef MPI
   integer, parameter :: nprocs=1
   integer, parameter :: myrank=0
#else
   !include 'mpif.h'
#endif

   integer, save :: ier

   private

#ifdef MPI
#if PRC==4
#define MPI_MYFLOAT MPI_REAL
#elif PRC==8
#define MPI_MYFLOAT MPI_DOUBLE_PRECISION
#else
   //#error "ERROR in specifying PRC"
#endif
#endif

   ! Timer storage. A routine is identified by its section and routine names. At its first
   ! start_timing it receives the global index isub (at most mxroutine), and a new section the
   ! index isec (at most mxsection). section_cum accumulates over the whole run and section_blk
   ! since the last print_timing_partial; their timer_routine arrays are indexed by isub.
   ! timer_standalone(isub) holds, for routine isub, the sum and the sum of squares of the
   ! per-call times, the minimum and maximum per-call time and the number of calls; it is the
   ! source of the routine table of print_timing_final. timing_routine(isub) holds the start
   ! time while the routine is being timed and zero otherwise.
   integer, parameter :: FUNCTION_NAME_LEN=40

   integer, save :: nsection = 0

   integer, parameter :: mxsection = 20
   integer, parameter :: mxroutine = 50

   type single_routine_timer_t
      real(kind=PRC) :: timing !< cumulated timing
      real(kind=PRC) :: sqtiming
      real(kind=PRC) :: maxtiming !< cumulated timing
      real(kind=PRC) :: mintiming !< cumulated timing
      integer :: icall !< number of calls
      character(len=FUNCTION_NAME_LEN) :: aroutine=' ' !< registered routine names
      character(len=FUNCTION_NAME_LEN) :: asection=' ' !< parent section

   end type

   type routine_timer_t
      real(kind=PRC) :: timing(mxroutine) !< cumulated timing
      real(kind=PRC) :: maxtiming(mxroutine)  !< store max section timing
      real(kind=PRC) :: mintiming(mxroutine)  !< store min section timing
      integer :: icall(mxroutine) !< number of calls
      character(len=FUNCTION_NAME_LEN) :: secname=' ' !< parent section
   end type

   type section_t
      character(len=FUNCTION_NAME_LEN) :: name_sec=' ' !< registered section name
      real(kind=PRC) :: timing             !< cumulated section timing
      integer :: icall                   !< number of section calls
      character(len=FUNCTION_NAME_LEN) :: aroutine(mxroutine)=' ' !< registered routine names
      integer :: nroutine = 0                                    !< number of routines in list
      type(routine_timer_t) :: timer_routine           !< routine timer
   end type

   type(section_t), save :: section_cum(mxsection)
   type(section_t), save :: section_blk(mxsection)

   type(single_routine_timer_t), save :: timer_standalone(mxroutine)

   integer :: nroutine_global=0
   integer :: id_routine_global(mxsection*1000)
#ifdef CUDA
   type (cudaEvent) :: timing_routine_cuda_i(mxroutine)
   type (cudaEvent) :: timing_routine_cuda_e(mxroutine)
#endif
   logical, dimension(mxroutine), save :: ltiming_routine_i=.false.
   logical, dimension(mxroutine), save :: ltiming_routine_e=.false.

   real(kind=PRC), dimension(mxroutine) :: timing_routine
   character(len=FUNCTION_NAME_LEN) :: routine_name_global(mxsection*1000)=''

   logical :: lactive_routine=.false.
   integer :: active_level = 2
   ! tstart0 and tstart: start of the setup and of the time loop. The Makefile targets do not
   ! define CUDA, so the CUDA-event branches of this module are not compiled.
#ifdef CUDA
asd
   type (cudaEvent), save :: tstart, tend, tstart0
#else
   real(kind=PRC), save :: tstart, tend, tstart0
#endif
   integer :: iotiming
   logical :: lwritetime=.true.

   integer, save ::            n_io_unit = 0  ! counter for extra units
   integer, save ::            io_unit = 14   ! starting no. for extra units

   integer, protected, public, save :: itime_start = 1                    !< start of time counter
   integer, protected, public, save :: itime_counter = 0                          !< time counter
   integer, protected, public, save :: idiagnostic = 50 !< make diagnostic every
   logical, protected, public, save :: ldiagnostic = .false.

   integer, save :: clock_max_param=0
   integer, save :: clock_rate_param=0

   real(kind=PRC), save :: clock_huge=real(0.d0,kind=PRC)
   ! C helpers of get_mem.c and get_ram.c (peak resident set size and total RAM of the node).
#ifndef CRAY
   INTERFACE
      FUNCTION get_mem ( ) bind ( C, name = "get_mem" )
         USE ISO_C_BINDING, ONLY : c_double
         REAL(kind=c_double) :: get_mem
      END FUNCTION get_mem
   END INTERFACE

   INTERFACE
      FUNCTION get_totalram ( ) bind ( C, name = "get_totalram" )
         USE ISO_C_BINDING, ONLY : c_double
         REAL(kind=c_double) :: get_totalram
      END FUNCTION get_totalram
   END INTERFACE
#endif

   public :: timer_init,startPreprocessingTime,reset_timing_partial
   public :: print_timing_partial,printSimulationTime
   public :: print_timing_final,start_timing2,end_timing2
   public :: set_value_idiagnostic,set_value_ldiagnostic,startSimulationTime
   public :: print_memory_registration
#ifdef CUDA
   public :: print_memory_registration_cuda
   public :: get_memory_cuda
#endif
   public :: get_memory
   public :: get_totram
   public :: current_time

contains

   ! Sets idiagnostic, which LBFAST.f90 passes to print_timing_final as the step interval.
   subroutine set_value_idiagnostic(itemp1)

!***********************************************************************
!
!     LBsoft subroutine for setting the nstep interval for the
!     diagnostic profiling
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      integer, intent(in) :: itemp1

      idiagnostic = itemp1

      return

   end subroutine set_value_idiagnostic

   ! Sets ldiagnostic, which switches the timers on or off.
   subroutine set_value_ldiagnostic(ltemp1)

!***********************************************************************
!
!     LBsoft subroutine for setting the nstep interval for the
!     diagnostic profiling
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      logical, intent(in) :: ltemp1

      ldiagnostic = ltemp1

      return

   end subroutine set_value_ldiagnostic


   ! Returns a new Fortran unit number: 15, 16, ... on successive calls.
   FUNCTION new_io_unit()

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      INTEGER :: new_io_unit

      n_io_unit = n_io_unit + 1
      io_unit = io_unit + 1
      new_io_unit = io_unit

   END FUNCTION new_io_unit


   ! startPreprocessingTime and startSimulationTime record the start of the setup (tstart0) and
   ! of the time loop (tstart, called by integrator_module before the loop).
   SUBROUTINE startPreprocessingTime()

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************
      integer :: istat
      !tstart0 = current_time()
#ifdef CUDA
      istat = cudaEventCreate(tstart0)
      istat = cudaEventRecord(tstart0, 0)
#else
      tstart0 = current_time()
#endif
   ENDSUBROUTINE

   SUBROUTINE startSimulationTime()

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************
      integer :: istat
      !tstart = current_time()
#ifdef CUDA
      istat = cudaEventCreate(tstart)
      istat = cudaEventRecord(tstart, 0)
#else
      tstart = current_time()
#endif
   ENDSUBROUTINE

   ! Reserves the unit of time.dat and resets the timers. time.dat itself is created by
   ! print_timing_final, when the timings are written: a run refused at start-up (for instance by
   ! the restart checks, docs/RESTART.md) leaves no file of the run directory created or changed.
   SUBROUTINE timer_init()

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      INTEGER :: isec


      iotiming = new_io_unit()

      timing_routine(:) = 0

      DO isec=1, SIZE(section_cum)

         section_cum(isec)%timer_routine%timing(:) = 0.0
         section_cum(isec)%timer_routine%maxtiming(:) = 0.0
         section_cum(isec)%timer_routine%mintiming(:) = huge(1.0)
         section_cum(isec)%timer_routine%icall(:) = 0

         section_blk(isec)%timer_routine%timing(:) = 0.0
         section_blk(isec)%timer_routine%maxtiming(:) = 0.0
         section_blk(isec)%timer_routine%mintiming(:) = huge(1.0)
         section_blk(isec)%timer_routine%icall(:) = 0

      ENDDO

      timer_standalone(1:mxroutine)%timing = 0.0
      timer_standalone(1:mxroutine)%sqtiming = 0.0
      timer_standalone(1:mxroutine)%icall = 0

   END SUBROUTINE timer_init

   ! Rank 0 prints the time elapsed since startPreprocessingTime (setup and time loop) and since
   ! startSimulationTime (time loop). A negative interval is printed as zero; with WALLCLOCK, an
   ! interval more negative than half the system_clock period is first corrected by one period.
   SUBROUTINE printSimulationTime()

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************
      integer :: istat

      REAL(kind=PRC) :: ttt0
      REAL(kind=PRC), DIMENSION(1) :: ttt1,ttt2

      !ttt = current_time()
#ifdef CUDA
      istat = cudaEventCreate(tend)
      istat = cudaEventRecord(tend, 0)

      istat = cudaEventSynchronize(tend)
      istat = cudaEventElapsedTime(ttt0, tstart0, tend)
      ttt1=ttt0/1000.0
#else
      tend=current_time()
      ttt0=tend-tstart0
      ttt1=ttt0
#endif



      IF(ttt1(1)< ZERO ) THEN
#ifdef WALLCLOCK
         if(abs(ttt1(1))>(clock_huge*0.5d0))then
            ttt1 = ttt - tstart0 + clock_huge
            if(ttt1(1)<0)ttt1 = ZERO
         else
            ttt1 = ZERO
         endif
#else
         ttt1 = ZERO
#endif
      ENDIF
#ifdef CUDA
      istat = cudaEventElapsedTime(ttt0, tstart, tend)
      ttt2=ttt0/1000.0
#else
      ttt0=tend-tstart
      ttt2=ttt0
#endif

      IF(ttt2(1)< ZERO ) THEN
#ifdef WALLCLOCK
         if(abs(ttt2(1))>(clock_huge*0.5d0))then
            ttt2 = ttt - tstart + clock_huge
            if(ttt2(1)<0)ttt2 = ZERO
         else
            ttt2 = ZERO
         endif
#else
         ttt2 = ZERO
#endif
      ENDIF



      IF(myrank==0) THEN
         WRITE(IOOUT,'(/a/)') '             --------- END OF TIME CYCLE --------- '
         WRITE(IOOUT,'(a,f16.6,1x,a)') 'TOTAL TIME (PREPARE+SIM)',ttt1(1),'Seconds'
         WRITE(IOOUT,'(a,f16.6,1x,a)') 'TOTAL TIME (SIM)        ',ttt2(1),'Seconds'
      ENDIF
   ENDSUBROUTINE

   ! Resets all sections, routines and accumulators. Not called by the current time loop.
   SUBROUTINE reset_timing_partial()

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      INTEGER :: isec

      ! reset counter and cumulators
      nsection = 0 ! number of sections called

      DO isec=1, SIZE(section_cum)

         section_cum(isec)%timing = 0
         section_cum(isec)%nroutine = 0 ! number of routines called
         section_cum(isec)%icall = 0

         section_cum(isec)%timer_routine%icall(:) = 0 ! number of routine calls
         section_cum(isec)%timer_routine%timing(:) = 0.0 ! timings of routines
         section_cum(isec)%timer_routine%maxtiming(:) = 0.0
         section_cum(isec)%timer_routine%mintiming(:) = huge(1.0)

         section_blk(isec)%timing = 0
         section_blk(isec)%nroutine = 0 ! number of routines called
         section_blk(isec)%icall = 0

         section_blk(isec)%timer_routine%icall(:) = 0 ! number of routine calls
         section_blk(isec)%timer_routine%timing(:) = 0.0 ! timings of routines
         section_blk(isec)%timer_routine%maxtiming(:) = 0.0
         section_blk(isec)%timer_routine%mintiming(:) = huge(1.0)

      ENDDO

      timer_standalone(1:mxroutine)%timing = 0.0
      timer_standalone(1:mxroutine)%sqtiming = 0.0
      timer_standalone(1:mxroutine)%icall = 0

   END SUBROUTINE reset_timing_partial

   ! Rank 0 prints the block timings accumulated in section_blk since the previous call
   ! (ifreq_l steps), per section and per routine (print_routine_timing), then section_blk is
   ! reset. Not called by the current time loop.
   SUBROUTINE print_timing_partial(ifreq_l, itime, itime_start, ioout_l)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      INTEGER,INTENT(in) :: ifreq_l, itime, itime_start, ioout_l

      CHARACTER(len=30),SAVE :: strtmp
      INTEGER,SAVE :: iotempo_partial
      LOGICAL,SAVE :: newjob=.true.
      INTEGER :: i,isec
      REAL(kind=PRC) :: total_time

      REAL(kind=PRC), parameter :: mymax=real(1.d-6,kind=PRC)

      IF(newjob) THEN
         iotempo_partial = new_io_unit()
         IF(myrank==0)WRITE(strtmp,'(a,i6)') 'tempo_',myrank
         CALL compress_blanks(strtmp)
         newjob=.false.
      ENDIF

!OPEN(iotempo_partial,FILE=strtmp)

!DO isec=1, nsection
!   WRITE(iotempo_partial,*)  TRIM(ADJUSTL(section_blk(isec)%name_sec)),section_blk(isec)%timing
!ENDDO

!CLOSE(iotempo_partial)

      IF(myrank==0) THEN
         WRITE(ioout_l,'(/a,i0,a)') '***** BLOCK TIMINGS (every ',ifreq_l,' timesteps) *****'
      ENDIF

      total_time = SUM(section_blk(1:nsection)%timing)

      DO isec=1, nsection


         IF(myrank==0) THEN

            WRITE(ioout_l,1) 100.*section_blk(isec)%timing / MAX(mymax,total_time), &
               TRIM(section_blk(isec)%name_sec), &
               section_blk(isec)%timing,' sec/call,', &
               section_blk(isec)%icall,' calls,', &
               section_blk(isec)%icall / (1.*ifreq_l),' calls/step'

1           FORMAT(/'(',f5.1,'%)',1x,a,2x,g10.3,a,1x,i0,a,1x,g10.3,a)

         ENDIF

         !
         ! print statistics for block timing

         CALL print_routine_timing(section_blk(isec),ifreq_l,ioout_l)

      ENDDO
!IF(myrank==0) THEN
!   WRITE(ioout_l,'(/a,f12.3/)') 'Sum of section timings:',SUM(section_cum(1:nsection)%timing)
!ENDIF

      DO isec=1, nsection

         ! for block timers set accumulators to zero
         section_blk(isec)%timer_routine%timing(:) = 0.0
         section_blk(isec)%timer_routine%maxtiming(:) = 0.0
         section_blk(isec)%timer_routine%mintiming(:) = huge(1.0)
         section_blk(isec)%timer_routine%icall(:) = 0
         section_blk(isec)%timing = 0
         section_blk(isec)%icall = 0

      ENDDO

   END SUBROUTINE print_timing_partial

   ! Final summary, written by rank 0 to ioout_l and, if lwritetime, to time.dat:
   ! 1) print_standalone: one row per timed routine, in decreasing order of total time, with the
   !    columns: share of the summed time of all timed routines (%), section, routine, mean time
   !    per call [s], number of calls, minimum and maximum time of a single call [s], and
   !    standard deviation of the per-call time [s]. The column header goes to ioout_l only.
   ! 2) one row per section, in decreasing order of total time: share of the summed section
   !    times (%), section name, total time of the section [s] (labelled time/call, but it is the
   !    sum over all calls), and number of timed calls in the section.
   ! 3) the sum of the section times.
   ! ifreq_l, itime, itime_start, natms_l and natms_tot_l do not affect the printed values.
   SUBROUTINE print_timing_final(ifreq_l,itime,itime_start,natms_l,natms_tot_l,ioout_l)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      INTEGER,INTENT(in) :: ifreq_l,itime,itime_start,natms_l,natms_tot_l,ioout_l
      CHARACTER(len=30),SAVE :: strtmp
      INTEGER :: nmax,nmin,nave,i,j,isec,nrout,itemp,itempa(1)
      REAL(kind=PRC) :: total_time,dtemp,dtempa(1)
      LOGICAL,SAVE :: newjob=.true.
      REAL(kind=PRC), allocatable, dimension(:) :: mytime_sec!,dtemp_temp
      INTEGER, allocatable, dimension(:) :: myorder_sec!,tot_calls
      LOGICAL :: lswapped
      LOGICAL :: ltemp
      REAL(kind=PRC), parameter :: mymax=real(1.d-6,kind=PRC)

      IF(myrank==0 .and. lwritetime)THEN
         ! time.dat: the number of MPI processes on its first line, then the summary below
         OPEN(iotiming,FILE='time.dat')
         WRITE(iotiming,*) '# Number of MPI Processes:',nprocs
      ENDIF
      IF(myrank==0) THEN
         WRITE(ioout_l,'(/a/)') '********** GLOBAL TIMINGS (full simulation) **********'
         IF(lwritetime)&
            WRITE(iotiming,'(/a/)')'********** GLOBAL TIMINGS (full simulation) **********'
      ENDIF

      total_time = 0
      nrout = 0
      DO i=1, mxroutine
         IF(timer_standalone(i)%icall<=0) CYCLE
         total_time = total_time + timer_standalone(i)%timing
         nrout = nrout + 1
      ENDDO




      CALL print_standalone(ifreq_l,ioout_l,nrout,total_time)

      total_time = SUM(section_cum(1:nsection)%timing)


      if(myrank==0)WRITE(ioout_l,*)
      if(myrank==0 .and. lwritetime)WRITE(iotiming,*)

      allocate(mytime_sec(nsection))
      allocate(myorder_sec(nsection))

      DO i=1, nsection
         mytime_sec(i)=section_cum(i)%timing
         myorder_sec(i)=i
      ENDDO



      DO j=nsection-1,1,-1
         lswapped=.false.
         DO i=1,j
            IF(mytime_sec(i)>mytime_sec(i+1))THEN
               dtemp=mytime_sec(i)
               itemp=myorder_sec(i)
               mytime_sec(i)=mytime_sec(i+1)
               mytime_sec(i+1)=dtemp
               myorder_sec(i)=myorder_sec(i+1)
               myorder_sec(i+1)=itemp
               lswapped=.true.
            ENDIF
         ENDDO
         IF(.not.lswapped)EXIT
      ENDDO


      ! mytime_sec is sorted in increasing order, so this loop prints the largest time first.
      DO i=nsection,1,-1

         isec=myorder_sec(i)

         IF(myrank==0) THEN

            WRITE(ioout_l,1) 100.*section_cum(isec)%timing / MAX(mymax,total_time), &
               TRIM(section_cum(isec)%name_sec), &
               section_cum(isec)%timing,' time/call[s],', &
               section_cum(isec)%icall,' calls'!, &
            !section_cum(isec)%icall / (real(ifreq_l,kind=PRC)),' calls/step'
            IF(lwritetime)&
               WRITE(iotiming,1) 100.*section_cum(isec)%timing / MAX(mymax,total_time), &
               TRIM(section_cum(isec)%name_sec), &
               section_cum(isec)%timing,' time/call[s],', &
               section_cum(isec)%icall,' calls'!, &
            !section_cum(isec)%icall / (real(ifreq_l,kind=PRC)),' calls/step'

1           FORMAT('(',f5.1,'%)',1x,a,2x,g10.3,a,1x,i0,a,1x,g10.3,a)
         ENDIF


         !
         ! print statistics for block timing
         !CALL print_routine_timing(section_cum(isec),itime-itime_start+1,ioout_l)

      ENDDO
      IF(myrank==0) THEN
         WRITE(ioout_l,'(/a,f12.3/)') 'Sum of section timings:',SUM(section_cum(1:nsection)%timing)
         IF(lwritetime)&
            WRITE(iotiming,'(/a,f12.3/)') 'Sum of section timings:',SUM(section_cum(1:nsection)%timing)
      ENDIF

      deallocate(mytime_sec)
      deallocate(myorder_sec)


   END SUBROUTINE print_timing_final

   ! Routine table of print_timing_final (see the columns there). total_time is the summed time
   ! of the nroutine routines with calls, which are assumed to be timer_standalone(1:nroutine).
   SUBROUTINE print_standalone(ifreq,ioout_l,nroutine,total_time)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      INTEGER,INTENT(in) :: ifreq,ioout_l,nroutine
      REAL(kind=PRC),INTENT(in) :: total_time

      REAL(kind=PRC),DIMENSION(nroutine+2) :: t_routine_max,t_routine_min,t_routine_ave
      INTEGER,DIMENSION(nroutine+2) :: ishell
      REAL(kind=PRC),DIMENSION(nroutine+2) :: tt1
      REAL(kind=PRC),DIMENSION(nroutine+2) :: tt2

      REAL(kind=PRC) :: tot_section_ave,tot_section_min
      REAL(kind=PRC) :: f,ff,tres,rate,stdev
      INTEGER :: i,j

      t_routine_max(1:nroutine) = timer_standalone(1:nroutine)%maxtiming
      t_routine_min(1:nroutine) = timer_standalone(1:nroutine)%mintiming
      t_routine_ave(1:nroutine) = timer_standalone(1:nroutine)%timing

      f = SUM(t_routine_ave(1:nroutine))

      ! residual time of untimed regions
      t_routine_max(nroutine+1) = total_time - f
      t_routine_min(nroutine+1) = total_time - f
      t_routine_ave(nroutine+1) = total_time - f

      IF(t_routine_max(nroutine+1) < 0) THEN
         write(ioout_l,*)myrank,'negative time for untimed routine',total_time,f
      ENDIF

      ! total timing
      t_routine_max(nroutine+2) = total_time
      t_routine_min(nroutine+2) = total_time
      t_routine_ave(nroutine+2) = total_time


      DO j=1,nroutine+1
         ishell(j) = j
      ENDDO
      tt2(:) = t_routine_ave(:)

      CALL shellsort_r(nroutine+1,tt2,ishell)

      IF(myrank==0) THEN

         write(ioout_l,'(a10,13x,a10,10x,a30,5x,2a12,1x,3a15)') &
            'Time Share', &
            'Section', &
            'Routine', &
            'Time/Call[s]', &
            '#Calls', &
            'MinTime[s]', &
            'MaxTime[s]','  stdev[s]'

         f = 0
         ff = 0
         ! shellsort_r sorted the times in increasing order: rows are printed from the largest.
         DO j=nroutine+1,1,-1 ! ascending order

            i=ishell(j)

            IF(timer_standalone(i)%icall==0 .OR. timer_standalone(i)%icall==0) CYCLE

            rate = timer_standalone(i)%icall/(1.*ifreq)

            IF(timer_standalone(i)%icall<0) THEN
               rate = 0
            ENDIF

            IF(timer_standalone(i)%icall>0) ff = ff + t_routine_ave(i)

            ! Population standard deviation of the N per-call times t of the routine:
            ! sqrt(N*sum(t**2) - (sum(t))**2) / N, with abs guarding against round-off.
            stdev = real(1.d0,kind=PRC)/real(timer_standalone(i)%icall,kind=PRC)* &
               sqrt(abs(real(timer_standalone(i)%icall,kind=PRC)*timer_standalone(i)%sqtiming- &
               (timer_standalone(i)%timing)**2.d0))

!        WRITE(ioout_l,1) t_routine_max(i)*100. / t_routine_max(nroutine+2), &
!                       TRIM(YELLOW(TRIM(timer_standalone(i)%asection))), &
!                       TRIM(RED(TRIM(timer_standalone(i)%aroutine))), &
!                       t_routine_max(i) / timer_standalone(i)%icall, &
!                       timer_standalone(i)%icall, &
!!                       rate, &
!                       t_routine_min(i)/timer_standalone(i)%icall, &
!                       t_routine_max(i)/timer_standalone(i)%icall
            WRITE(ioout_l,1) t_routine_ave(i)*100. / t_routine_ave(nroutine+2), &
               TRIM(timer_standalone(i)%asection), &
               TRIM(timer_standalone(i)%aroutine), &
               t_routine_ave(i) / timer_standalone(i)%icall, &
               timer_standalone(i)%icall, &
!                       rate, &
               t_routine_min(i), &
               t_routine_max(i),stdev
            IF(lwritetime)&
               WRITE(iotiming,1) t_routine_ave(i)*100. / t_routine_ave(nroutine+2), &
               TRIM(timer_standalone(i)%asection), &
               TRIM(timer_standalone(i)%aroutine), &
               t_routine_ave(i) / timer_standalone(i)%icall, &
               timer_standalone(i)%icall, &
!                       rate, &
               t_routine_min(i), &
               t_routine_max(i),stdev
         ENDDO

      ENDIF

1     FORMAT(3x,'(',f5.1,'%)',2x, &
         a20, &
         a40, 2x,&
         g15.4, &
         i12,1x, &
         g15.4, &
         g15.4, g15.4)

   END SUBROUTINE print_standalone

   ! Prints the routines of one section for print_timing_partial: share of the section time,
   ! time per call, calls, calls per step and minimum/maximum per-call time.
   SUBROUTINE print_routine_timing(section,ifreq,ioout_l)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      TYPE(section_t) :: section
      INTEGER :: ifreq,ioout_l

      REAL(kind=PRC),DIMENSION(section%nroutine+2) :: t_routine_max,t_routine_min,t_routine_ave
      INTEGER,DIMENSION(section%nroutine+2) :: ishell
      REAL(kind=PRC) :: tot_section_ave,tot_section_min
      REAL(kind=PRC) :: f,ff,tres,rate
      REAL(kind=PRC),DIMENSION(section%nroutine+2) :: tt1
      REAL(kind=PRC),DIMENSION(section%nroutine+2) :: tt2
      INTEGER :: i,j

      t_routine_max(1:section%nroutine) = &
         section%timer_routine%maxtiming(1:section%nroutine)
      t_routine_min(1:section%nroutine) = &
         section%timer_routine%mintiming(1:section%nroutine)
      t_routine_ave(1:section%nroutine) = &
         section%timer_routine%timing(1:section%nroutine)

      f = SUM(t_routine_ave(1:section%nroutine))

      t_routine_max(section%nroutine+1) = section%timing - f
      t_routine_min(section%nroutine+1) = section%timing - f
      t_routine_ave(section%nroutine+1) = section%timing - f

      t_routine_max(section%nroutine+2) = section%timing
      t_routine_min(section%nroutine+2) = section%timing
      t_routine_ave(section%nroutine+2) = section%timing


      section%aroutine(section%nroutine+1) = 'Untimed zones'
      section%timer_routine%icall(section%nroutine+1) = -1

      DO j=1,section%nroutine+1
         ishell(j) = j
      ENDDO
      tt2(:) = t_routine_ave(:)
      CALL shellsort_r(section%nroutine+1,tt2,ishell)

      IF(myrank==0) THEN

         f = 0
         ff = 0
         DO j=section%nroutine+1,1,-1 ! ascending order

            i=ishell(j)

            IF(section%timer_routine%icall(i)==0 .OR. section%icall==0) CYCLE

            section%timer_routine%icall(i) = ABS(section%timer_routine%icall(i))

            rate = section%timer_routine%icall(i)/(1.*ifreq)

            IF(section%timer_routine%icall(i)<0) THEN
               rate = 0
            ENDIF

            f = f + t_routine_ave(i)*100. / t_routine_ave(section%nroutine+2)

            IF(section%timer_routine%icall(i)>0) ff = ff + t_routine_ave(i)

            WRITE(ioout_l,1) t_routine_ave(i)*100. / t_routine_ave(section%nroutine+2), &
               section%aroutine(i), &
               t_routine_ave(i) / section%timer_routine%icall(i), &
               section%timer_routine%icall(i), &
               rate, &
               t_routine_min(i), &
               t_routine_max(i)
            IF(lwritetime)&
               WRITE(iotiming,1) t_routine_ave(i)*100. / t_routine_ave(section%nroutine+2), &
               section%aroutine(i), &
               t_routine_ave(i) / section%timer_routine%icall(i), &
               section%timer_routine%icall(i), &
               rate, &
               t_routine_min(i), &
               t_routine_max(i)
         ENDDO

      ENDIF

1     FORMAT(3x,'(',f5.1,'%)',1x, &
         a20,1x, &
         g10.3,1x,'sec/call,', &
         i10,1x,'calls,' &
         g10.3,1x,'calls/step,',1x, &
         '(min/max ',g10.3,',',g10.3,' sec)')

   END SUBROUTINE print_routine_timing

   ! Shell sort of rlist(1:n) in increasing order; ilist is permuted in the same way, so that it
   ! carries the original positions of the sorted values.
   SUBROUTINE shellsort_r(n,rlist,ilist)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      IMPLICIT NONE

      REAL(kind=PRC) :: rlist(n)
      INTEGER :: ilist(n)
      REAL(kind=PRC) :: rimax
      INTEGER :: n,nl,nn,i,ix,j,iimax

      !
      !     set up sort

      IF(n.GT.1) THEN

         !     number of lists
         nl = n/2

         !     iterate shell sort

10       DO nn = 1,nl
            !
            !     begin insertion sort on nnth list

            DO i = nn+nl,n,nl

               rimax = rlist(i)
               iimax = ilist(i)
               ix = i
               !
               !     find location for insertion

               j = i
100            j = j-nl

               IF(j.LT.1) GOTO 110

               IF (rlist(j).GT.rimax) THEN

                  ix = j

               ELSE

                  j =1

               ENDIF

               GOTO 100
110            CONTINUE

               !
               !     insert in index array

               DO j = i,ix+nl,-nl

                  rlist(j) = rlist(j-nl)
                  ilist(j) = ilist(j-nl)

               ENDDO

               rlist(ix) = rimax
               ilist(ix) = iimax

            ENDDO

         ENDDO

         nl = nl/2
         IF(nl.GT.0) GOTO 10

      ENDIF

   END SUBROUTINE shellsort_r

   ! start_timing2 and end_timing2 are the entry points used by LBFAST. They remove from subname
   ! any text starting at the first opening parenthesis; in OpenMP builds only the master thread
   ! calls the timer.
   SUBROUTINE start_timing2(secname,subname)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      CHARACTER(len=*) :: secname,subname
      INTEGER :: i,j
!$omp master
      j = INDEX(subname,'(')
      IF(j>0) THEN
         CALL start_timing(secname,subname(:j-1))
      ELSE
         CALL start_timing(secname,subname)
      ENDIF
!$omp end master
   END SUBROUTINE start_timing2

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

   SUBROUTINE end_timing2(secname,subname)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      CHARACTER(len=*) :: secname,subname
      INTEGER :: i,j
!$omp master
      j = INDEX(subname,'(')
      IF(j>0) THEN
         CALL end_timing(secname,subname(:j-1))
      ELSE
         CALL end_timing(secname,subname)
      ENDIF
!$omp end master
   END SUBROUTINE end_timing2

   ! Starts the timer of routine subname in section secname. A new section or routine is
   ! registered at its first call; routines are looked up by the concatenation of the section
   ! and routine names, truncated to FUNCTION_NAME_LEN characters. The call counters of the
   ! section are incremented and the start time is read with current_time. Starting a routine
   ! whose timer is already running stops the program.
   SUBROUTINE start_timing(secname,subname)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      CHARACTER(len=*) :: secname,subname
      INTEGER :: isub,j,isec,sec_ilenght,sub_ilenght,myend,istat
      CHARACTER(len=FUNCTION_NAME_LEN) :: reconame
      CHARACTER(len=FUNCTION_NAME_LEN) :: sec_temp,sub_temp

      sec_ilenght=LEN_TRIM(secname)
      sub_ilenght=LEN_TRIM(subname)
      sec_temp=repeat(' ',FUNCTION_NAME_LEN)
      sec_temp(1:sec_ilenght)=trim(secname)

      isec = id_timing_sec(sec_temp,nsection,section_cum)

      IF(isec<0) THEN ! section not in list. It is registered now.

         nsection = nsection + 1

         IF(nsection>mxsection) THEN
            write(IOOUT,*)'timing limit reached:'//TRIM(secname)
         ENDIF

         section_cum(nsection)%name_sec = sec_temp
         section_blk(nsection)%name_sec = sec_temp

         isec = nsection

      ENDIF

      sub_temp = repeat(' ',FUNCTION_NAME_LEN)
      sub_temp = trim(subname(1:sub_ilenght))
      myend= FUNCTION_NAME_LEN - sec_ilenght
      reconame = repeat(' ',FUNCTION_NAME_LEN)
      reconame = secname(1:sec_ilenght)//sub_temp(1:myend)

      isub = id_timing_sub(reconame)

      IF(isub<0) THEN ! routine not in list. It is registered now.

         nroutine_global = nroutine_global + 1

         section_cum(isec)%nroutine = section_cum(isec)%nroutine + 1
         section_blk(isec)%nroutine = section_blk(isec)%nroutine + 1

         IF(section_cum(isec)%nroutine>mxroutine) THEN
            write(IOOUT,*)'timing limit reached:'//TRIM(subname)
            stop
         ENDIF

         section_cum(isec)%aroutine(section_cum(isec)%nroutine) = subname
         section_blk(isec)%aroutine(section_blk(isec)%nroutine) = subname

         section_cum(isec)%timer_routine%icall(section_cum(isec)%nroutine) = 0
         section_blk(isec)%timer_routine%icall(section_blk(isec)%nroutine) = 0

         isub = nroutine_global

         id_routine_global(nroutine_global) = nroutine_global
         routine_name_global(nroutine_global) = reconame
         !write(IOOUT,'(a,i2,a,i2,3a)')'sec ',isec,' sub ',isub,' name: "', &
         ! trim(reconame),'"'

      ENDIF

      IF(timing_routine(isub)>ZERO) THEN
         write(IOOUT,*)'timer already running for routine ',TRIM(subname)
         stop
      ENDIF


      section_cum(isec)%timer_routine%icall(isub) = &
         section_cum(isec)%timer_routine%icall(isub) + 1
      section_blk(isec)%timer_routine%icall(isub) = &
         section_blk(isec)%timer_routine%icall(isub) + 1

      section_cum(isec)%icall = section_cum(isec)%icall + 1
      section_blk(isec)%icall = section_blk(isec)%icall + 1

      lactive_routine = .true.
      active_level = active_level + 1
#ifdef CUDA
      if(.not. ltiming_routine_i(isub))then
         ltiming_routine_i(isub)=.true.
         istat=cudaEventCreate(timing_routine_cuda_i(isub))
      endif

      istat = cudaEventRecord(timing_routine_cuda_i(isub), 0)
      !istat = cudaDeviceSynchronize
#else
      timing_routine(isub)=current_time()
#endif
      !timing_routine(isub)=current_time()

      RETURN

   END SUBROUTINE start_timing
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
   ! Stops the timer of routine subname in section secname and adds the time of this call to
   ! section_cum, section_blk and timer_standalone (sum, sum of squares, minimum, maximum and
   ! number of calls). A negative interval is reported and counted as zero; with WALLCLOCK, an
   ! interval more negative than half the system_clock period is first corrected by one period.
   SUBROUTINE end_timing(secname,subname)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      CHARACTER(len=*) :: secname,subname
      INTEGER :: isub,j,isec,sec_ilenght,sub_ilenght,myend
      REAL(kind=PRC) :: ttt
      CHARACTER(len=FUNCTION_NAME_LEN) :: reconame
      CHARACTER(len=FUNCTION_NAME_LEN) :: sec_temp,sub_temp

      integer :: istat


      sec_ilenght=LEN_TRIM(secname)
      sub_ilenght=LEN_TRIM(subname)
      sec_temp=repeat(' ',FUNCTION_NAME_LEN)
      sec_temp(1:sec_ilenght)=trim(secname)

      isec = id_timing_sec(sec_temp,nsection,section_cum)

      IF(isec<0) THEN
         write(IOOUT,*)'end_timing: section:'//TRIM(sec_temp)//' not started for timing'
         stop
      ENDIF

      sub_temp = repeat(' ',FUNCTION_NAME_LEN)
      sub_temp = trim(subname(1:sub_ilenght))
      myend= FUNCTION_NAME_LEN - sec_ilenght
      reconame = repeat(' ',FUNCTION_NAME_LEN)
      reconame = secname(1:sec_ilenght)//sub_temp(1:myend)

      isub = id_timing_sub(reconame)

      IF(isub<0) THEN ! should never happen that the routine is not found
         write(IOOUT,*)'end_timing: section:'//TRIM(sec_temp)// &
            ' routine not registered : '//TRIM(sub_temp)
         stop
      ENDIF

#ifdef CUDA
      if(.not. ltiming_routine_e(isub))then
         ltiming_routine_e(isub)=.true.
         istat=cudaEventCreate(timing_routine_cuda_e(isub))
      endif

      istat = cudaEventRecord(timing_routine_cuda_e(isub), 0)
      istat = cudaDeviceSynchronize
      istat = cudaEventSynchronize(timing_routine_cuda_e(isub))
      istat = cudaEventElapsedTime(ttt,timing_routine_cuda_i(isub), &
         timing_routine_cuda_e(isub))
      ttt=ttt/1000.0
#else
      ttt = current_time() - timing_routine(isub)
#endif

      IF(ttt< ZERO ) THEN
         write(IOOUT,*)'Warning. Negative timing for routine ', &
            TRIM(reconame),timing_routine(isub),ttt
#ifdef WALLCLOCK
         if(abs(ttt)>(clock_huge*0.5d0))then
            timing_routine(isub) = ttt + clock_huge
            if(timing_routine(isub)<0)timing_routine(isub) = ZERO
         else
            timing_routine(isub) = ZERO
         endif
#else
         timing_routine(isub) = ZERO
#endif
      else
         timing_routine(isub) = ttt
      ENDIF

      ! accumulate times

      section_cum(isec)%timer_routine%timing(isub) =  &
         section_cum(isec)%timer_routine%timing(isub) + timing_routine(isub)
      section_blk(isec)%timer_routine%timing(isub) =  &
         section_blk(isec)%timer_routine%timing(isub) + timing_routine(isub)

      section_cum(isec)%timer_routine%mintiming(isub) = min(timing_routine(isub), &
         section_cum(isec)%timer_routine%mintiming(isub))
      section_cum(isec)%timer_routine%maxtiming(isub) = max(timing_routine(isub), &
         section_cum(isec)%timer_routine%maxtiming(isub))
      section_blk(isec)%timer_routine%mintiming(isub) = min(timing_routine(isub), &
         section_blk(isec)%timer_routine%mintiming(isub))
      section_blk(isec)%timer_routine%maxtiming(isub) = max(timing_routine(isub), &
         section_blk(isec)%timer_routine%maxtiming(isub))

      timer_standalone(isub)%icall = timer_standalone(isub)%icall + 1
      timer_standalone(isub)%timing = timer_standalone(isub)%timing + &
         timing_routine(isub)
      timer_standalone(isub)%sqtiming = timer_standalone(isub)%sqtiming + &
         timing_routine(isub)*timing_routine(isub)
      timer_standalone(isub)%mintiming = section_cum(isec)%timer_routine%mintiming(isub)
      timer_standalone(isub)%maxtiming = section_cum(isec)%timer_routine%maxtiming(isub)
      timer_standalone(isub)%aroutine = TRIM(subname)
      timer_standalone(isub)%asection = TRIM(secname)

      section_cum(isec)%timing = section_cum(isec)%timing + timing_routine(isub)
      section_blk(isec)%timing = section_blk(isec)%timing + timing_routine(isub)


      timing_routine(isub) = ZERO ! -99.0

      lactive_routine = .false.
      active_level = active_level - 1

   END SUBROUTINE end_timing

   ! id_timing_sec and id_timing_sub return the index of the named section or routine, or -99
   ! if it is not registered.
   FUNCTION id_timing_sec(secname,n,mysection_cum)
      CHARACTER(len=FUNCTION_NAME_LEN) :: secname
      INTEGER :: n
      type(section_t), dimension(n) :: mysection_cum
      INTEGER :: id_timing_sec
      INTEGER :: i

      id_timing_sec = -99
      DO i=1, n
         IF(trim(mysection_cum(i)%name_sec)==trim(secname)) THEN
            id_timing_sec = i
            RETURN
         ENDIF
      ENDDO

   END FUNCTION id_timing_sec

   FUNCTION id_timing_sub(subname)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      CHARACTER(len=FUNCTION_NAME_LEN) :: subname
      INTEGER :: id_timing_sub
      INTEGER :: i,j,isec,isub

      isec = -99
      id_timing_sub = -99

      DO i=1, nroutine_global
         IF(trim(subname) == trim(routine_name_global(i))) THEN
            id_timing_sub = id_routine_global(i)
            RETURN
         ENDIF
      ENDDO

   END FUNCTION id_timing_sub

   ! Clock of all the timers, in seconds; integrator_module also uses it for the loop time and
   ! the time limit. It first waits for all queued asynchronous OpenACC operations (acc wait),
   ! so that the OpenACC work issued so far is included. With WALLCLOCK the clock is MPI_Wtime (MPI
   ! builds) or system_clock (wtime); otherwise it is the intrinsic CPU_TIME, which returns
   ! processor time rather than elapsed time. Neither defines.h nor the Makefile targets define
   ! WALLCLOCK. The first call stores in clock_huge the period of system_clock, used by the
   ! WALLCLOCK corrections of negative intervals.
   FUNCTION current_time() RESULT(myout)
      REAL(kind=PRC) :: myout
      REAL(kind=8) :: mytemp
      INTEGER, SAVE :: clock_start, clock_stop,c1
      LOGICAL, SAVE :: newjob=.true.

      IF(newjob) THEN

         CALL system_clock(clock_stop, clock_rate_param, clock_max_param)
         clock_huge = &
            real(clock_max_param,kind=PRC)/real(clock_rate_param,kind=PRC)
         newjob=.false.
      ENDIF

      !CALL SYSTEM_CLOCK(c1)
      !out=real(c1,kind=PRC)/real(clock_rate,kind=PRC)

      !$acc wait

#ifdef WALLCLOCK


#ifdef MPI
      mytemp=MPI_Wtime()
      myout=real(mytemp,kind=PRC)
#else
      myout=wtime()
#endif

#else


      CALL CPU_TIME(myout)
#endif


      RETURN

   END FUNCTION current_time
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

   SUBROUTINE compress_blanks(text)

!***********************************************************************
!
!     LBsoft subroutine for driving the timing services
!     originally written in MUPHY by S. Melchionna et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      ! compress all single blanks

      IMPLICIT NONE

      CHARACTER (len=*) :: text
      INTEGER :: i

      DO
         i = INDEX(TRIM(text), " ")
         IF(i==0) EXIT
         text(i:) = text(i+1:)
      ENDDO

   END SUBROUTINE compress_blanks

   function wtime()

!***********************************************************************
!
!     LBsoft subroutine for computing the wall-clock time
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification June 2018
!
!***********************************************************************

      implicit none

      integer :: clock_max
      integer :: clock_rate
      integer :: clock_reading
      real(kind=PRC) wtime

      call system_clock ( clock_reading, clock_rate, clock_max )

      wtime = real ( clock_reading, kind = PRC ) &
         / real ( clock_rate, kind = PRC )

      return

   end function wtime

   ! Rank 0 prints the two host-memory values with the labels mybanner and mybanner2, both
   ! marked as MB. LBFAST passes the results of get_memory and get_totram. On CRAY it runs
   ! free -m instead.
   subroutine print_memory_registration(iu,mybanner,mybanner2,mymemory,totmem)

!***********************************************************************
!
!     LBsoft subroutine for printing the memory registration
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      integer, intent(in) :: iu
      character(len=*), intent(in) :: mybanner,mybanner2
      real(kind=PRC), intent(in) :: mymemory,totmem

      character(len=12) :: r_char,r_char2

      character(len=*),parameter :: of='(a)'


      if(myrank/=0)return
#if defined(CRAY)
      call system("free -m")
      return
#endif 
      write (r_char,'(f12.4)')mymemory
      write (r_char2,'(f12.4)')totmem
      write(iu,of)"                                                                               "
      write(iu,of)"********************************MEMORY MONITOR*********************************"
      write(iu,of)"                                                                               "
      write(iu,'(4a)')trim(mybanner)," = ",trim(adjustl(r_char))," (MB)"
      write(iu,'(4a)')trim(mybanner2)," = ",trim(adjustl(r_char2))," (MB)"
      write(iu,of)"                                                                               "
      write(iu,of)"*******************************************************************************"
      write(iu,of)"                                                                               "

      return

   end subroutine print_memory_registration
#ifdef CUDA
   subroutine print_memory_registration_cuda(iu,mybanner,mybanner2,&
      mymemory,totmem)

!***********************************************************************
!
!     LBcuda subroutine for printing the memory registration
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification April 2022
!
!***********************************************************************

      implicit none

      integer, intent(in) :: iu
      character(len=*), intent(in) :: mybanner,mybanner2
      real(kind=PRC), intent(in) :: mymemory,totmem

      character(len=12) :: r_char,r_char2

      character(len=*),parameter :: of='(a)'



      if(myrank/=0)return
      write (r_char,'(f12.4)')mymemory
      write (r_char2,'(f12.4)')totmem
      write(iu,of)"                                                                               "
      write(iu,of)"******************************GPU MEMORY MONITOR*******************************"
      write(iu,of)"                                                                               "
      write(iu,'(4a)')trim(mybanner)," = ",trim(adjustl(r_char))," (GB)"
      write(iu,'(4a)')trim(mybanner2)," = ",trim(adjustl(r_char2))," (GB)"
      write(iu,of)"                                                                               "
      write(iu,of)"*******************************************************************************"
      write(iu,of)"                                                                               "

      return

   end subroutine print_memory_registration_cuda
#endif
#ifdef CUDA
   subroutine get_memory_cuda(fout,fout2)

!***********************************************************************
!
!     LBsoft subroutine for register the memory usage
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      real(kind=PRC), intent(out) :: fout,fout2
      real(kind=PRC) :: myd(2),myd2(2)
      integer(kind=cuda_count_kind) :: myfree, total
      integer :: istat

      istat = cudaMemGetInfo( myfree, total )
      fout = real(total-myfree,kind=PRC)/(1024.0**3.0)
      fout2 = real(total,kind=PRC)/(1024.0**3.0)

#ifdef MPI
      myd(1)=fout
      myd(2)=fout2
      call MPI_ALLREDUCE(myd,myd2,2,MPI_REAL, &
         MPI_SUM,MPI_COMM_WORLD,ier)
      fout=myd2(1)
      fout2=myd2(2)
#endif

      return

   end subroutine get_memory_cuda
#endif
   ! Peak resident set size of the process (get_mem in get_mem.c), summed over the MPI ranks.
   ! Linux reports ru_maxrss in kilobytes and get_mem divides it by 1024**2, so the value is in
   ! GiB. On CRAY it returns zero.
   subroutine get_memory(fout)

!***********************************************************************
!
!     LBsoft subroutine for register the memory usage
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      use iso_c_binding

      implicit none

      real(kind=PRC), intent(out) :: fout
      real(kind=PRC) :: myd(1),myd2(1)
#ifdef CRAY
      fout=0.0
#else
      fout = real( get_mem() ,kind=PRC)
#endif
#ifdef MPI
      if(nprocs>1)then
         myd(1)=fout
         call MPI_ALLREDUCE(myd,myd2,1,MPI_MYFLOAT, &
            MPI_SUM,MPI_COMM_WORLD,ier)
         fout=myd2(1)
      endif
#endif

      return

   end subroutine get_memory

   ! Total RAM of the node of the calling rank (get_totalram in get_ram.c, MiB when the sysinfo
   ! memory unit is one byte). The return before the MPI block makes the sum over the ranks
   ! unreachable. On CRAY it returns zero.
   subroutine get_totram(fout)

!***********************************************************************
!
!     LBsoft subroutine for register the memory usage
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     modified by: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      use iso_c_binding

      implicit none

      real(kind=PRC), intent(out) :: fout
      real(kind=PRC) :: myd(1),myd2(1)
#ifdef CRAY
      fout = 0.0
#else
      fout = real( get_totalram() ,kind=PRC)
#endif      
      return
#ifdef MPI
      if(nprocs>1)then
         myd(1)=fout
         call MPI_ALLREDUCE(myd,myd2,1,MPI_MYFLOAT, &
            MPI_SUM,MPI_COMM_WORLD,ier)
         fout=myd2(1)
      endif
#endif

      return

   end subroutine get_totram

end module profiling_m
