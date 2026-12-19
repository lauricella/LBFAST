#include "defines.h"
!------------------------------------------------------------------------------------------------
! Halo exchange of the moments (hfields) and, without FUSED_MOMENTS (EXPERIMENTAL, one component with MULTIHIT:
! the moment kernel), of the forces through the C++ backend (LBFAST_BACKEND=cuda_cpp or hip_cpp,
! docs/CUDA_CPP_BACKEND.md, "Halo exchange of the moments"). Without LBFAST_CPP_BACKEND (the default
! build, cuda_fortran) the module is empty and the integrator calls the OpenACC routines of
! mpi_module.f90 directly.
!
! Field sets. One exchange per field set, each with its own backend handle, buffers, MPI requests and state (the
! type halo_set): the moments (hfields_flip or hfields_flop: the tables b_ of setup_mpi, 10 components, tags 600+l)
! and the forces (forces: the tables c_, the boxes of b_, 3 components, tags 300+l). With ASYNCMPI both are pending
! at the same time (integrator_module.f90: the sendrecv of the moments, the sendrecv of the forces, the periodic
! copies of both, the interior tiles of the moment kernel, the wait of the moments, the wait of the forces). The
! routines halo_hfields_* serve the moments, halo_forces_* the forces (without arguments, as exchange_forces_* of
! mpi_module.f90, whose OpenACC loops would run on stale host arrays in a C++ build); the diagnostics below apply to
! both sets.
!
! Division of the work
!   mpi_module.f90 builds the decomposition and the tables of the exchange in setup_mpi (neighbour
!   ranks send_dir/recv_dir, the flags lsend_dir/lrecv_dir/lintpbc_dir/intpbc_dir, the boxes
!   b_send_extr/b_recv_extr, b_num_extr, the segment offsets b_nbuffmpi_*, the datatypes b_datampi,
!   the tags b_mpitag) and keeps its OpenACC exchange (exchange_hfields_*) for the default build.
!   This module
!   - hands the tables to the backend (lbfast_halo_create_in, from the context of the device
!     fields), which owns the send and receive buffers and does the packing, unpacking and periodic
!     copies on the GPU, and posts the MPI requests on the device addresses of the backend
!     segments, with the datatypes, tags, partners and order of exchange_hfields_sendrecv; the
!     OpenACC exchange, selectable at run time in phase 2, was retired in phase 3 (the moments are
!     device fields of the backend context, which OpenACC does not see);
!   - provides the diagnostic hooks described below.
!   The integrator calls halo_hfields_sendrecv, halo_hfields_intpbc and halo_hfields_wait under
!   the names exchange_hfields_* (use renaming), at the places and in the order of the OpenACC
!   routines, and halo_hfields_setup / halo_hfields_finalize around the time loop.
!
! Synchronization (contract of backends/lbfast_backend.h)
!   sendrecv  the packs are enqueued and lbfast_halo_send_ready waits for them: the send buffer
!             must be complete before MPI_Isend, since MPI does not see the stream; then
!             MPI_Isend/MPI_Irecv for l = 1..26;
!   intpbc    the periodic copies are enqueued and waited for;
!   wait      MPI_Waitall on all the requests, then the unpacks are enqueued and waited for.
!   The backend does not wait for other streams, so the ordering with OpenACC and CUDA Fortran
!   rests on host waits on both sides, never on the stream the OpenACC queue uses or on the
!   implicit synchronization of the default CUDA stream:
!   - before the backend reads or writes the moments, the work that wrote them is complete: they
!     are written only by the backend, the fused step (which waits for the device after the
!     launch) and the transfers of the context (which wait for their stream), no OpenACC construct
!     names them;
!   - before anything else reads the halo or the interior again, the backend work is complete:
!     every routine of this module returns only after lbfast_halo_send_ready or
!     lbfast_halo_synchronize.
!   A backend exchange is pending from the end of backend_sendrecv to the MPI_Waitall of
!   backend_wait (lpending): a second start, a completion without a start or a release while it
!   is pending stops the run, so the receive buffer is posted again only after the unpack of the
!   previous exchange has completed and the send buffer packed again only after MPI_Waitall;
!   halo_hfields_finalize frees the buffers after the last MPI_Waitall and before MPI_Finalize.
!   The moments are device fields of the backend context (backend_fields_module.f90): the routines
!   name them by identifier (lbfast_field_hfields_flip or _flop) and the exchange, created from the
!   context, finds their device memory there; nothing is copied through the host. The exchange is
!   destroyed before the context (halo_hfields_finalize, then fields_finalize).
!
! Environment variables, read once by halo_hfields_setup on every rank; every rank must set the
! same values (checked with MPI_Allreduce, a difference stops the run). Without the diagnostic
! ones the routines do no work beyond a few logical tests per call.
!   LBFAST_CUDA_CPP_HALOS=backend             the only path (openacc, of phase 2, is refused)
!   LBFAST_CUDA_CPP_HALO_PROBE=1              halo_hfields_probe (and halo_forces_probe), before the time loop: the
!       interior of the field gets values that encode the component and the global node,
!       the halo tiles a sentinel; after one exchange every node is checked on the host: interior
!       unchanged, every node of the first halo layer (26 directions, corners included) equal to
!       its periodic image, the deeper halo tiles still the sentinel; the state of the run is then
!       restored (host array and device field)
!   LBFAST_CUDA_CPP_HALO_POISON=before|after|both
!       before: before every exchange the first halo layer (and the receive buffer) is filled with
!       a NaN pattern, which the exchange must overwrite completely (counted
!       after every exchange: completeness of the exchange);
!       after: after every exchange the deeper halo tiles and the two buffers are filled with
!       another NaN pattern: regions that nothing should read before they are written again (any
!       read changes the results); with D3Q19 also the corner nodes of the first halo layer, which
!       no D3Q19 direction reads (D3Q15 and D3Q27 read them, through the directions (+-1,+-1,+-1))
!   LBFAST_CUDA_CPP_HALO_ORDER=serial         the periodic copies run after MPI_Waitall instead of
!       between the posting of the requests and MPI_Waitall (control run of the overlap measure)
!------------------------------------------------------------------------------------------------
module backend_halo

#ifdef LBFAST_CPP_BACKEND
   use iso_c_binding
   use vars, only: strdb,nx,ny,nz,lx,ly,lz,nxblock,nyblock,nzblock,nxyblock,nblocks,nhfields,nforces, &
    TILE_DIMx,TILE_DIMy,TILE_DIMz,step
   use mpi_template, only: nlinksmpi,exmpi,eympi,ezmpi,lsend_dir,lrecv_dir,lintpbc_dir, &
    intpbc_dir,b_send_extr,b_recv_extr,b_num_extr,b_nbuffmpi_send,b_nbuffmpi_recv,b_datampi, &
    b_mpitag,c_send_extr,c_recv_extr,c_num_extr,c_nbuffmpi_send,c_nbuffmpi_recv,c_datampi,c_mpitag, &
    send_dir,recv_dir,lbecomm,myrank,mydev,myoffset,doerror
   use backend_interface
   use backend_fields, only: fields_ctx,fields_upload,fields_download
   use vars, only: hfields_flip,hfields_flop,forces
#ifdef MPI
   use mpi
#endif

   implicit none

   private
   public :: halo_hfields_setup,halo_hfields_finalize,halo_hfields_sendrecv, &
    halo_hfields_intpbc,halo_hfields_wait,halo_hfields_probe
   public :: halo_forces_setup,halo_forces_finalize,halo_forces_sendrecv, &
    halo_forces_intpbc,halo_forces_wait,halo_forces_probe

   integer, parameter :: path_backend=1,path_openacc=2
   character(len=7), parameter :: path_name(2)=['backend','openacc']
   ! the field sets: the moments (tables b_) and the forces (tables c_)
   integer, parameter :: set_moments=1,set_forces=2

   ! the settings of the environment variables, read once by the first setup
   logical, save :: lenv=.false.
   integer, save :: ipath=path_backend
   logical, save :: lprobe=.false.,lpoison_before=.false.,lpoison_after=.false.,lserial=.false.

   ! State of the exchange of one field set: the handle of the backend exchange, the device addresses of the
   ! segments of each direction, the requests of the exchange in progress and their statuses (lpending: an exchange
   ! started by backend_sendrecv whose requests MPI_Waitall has not completed yet), the counts of the poisoning tests
   type :: halo_set
      character(len=8) :: name=' '
      logical :: lsetup=.false.
      integer(c_intptr_t) :: hb=0
      type(c_ptr) :: send_seg(26),recv_seg(26)
      integer :: nsend=0,nrecv=0,nperiodic=0,ncomp=0
      integer :: hreqs(2*26),nhreqs=0
      logical :: lpending=.false.
#ifdef MPI
      integer :: hstatus(MPI_STATUS_SIZE,2*26)
#endif
      integer :: npoison_before=0,npoison_after=0
   end type halo_set
   type(halo_set), save, target :: hs(2)
   ! work arrays of the halo probe (allocated and released by set_probe). Module variables rather than locals of
   ! set_probe: with these as its locals nvfortran 24.3 (-O2, -O3) stops with a signal 11 of fort2 on this module
   real(kind=strdb), allocatable, dimension(:,:,:,:,:), save :: hhost,hdev,hw

   ! Bit patterns of one stored element (integers of its width, swk; given to the real arrays by
   ! transfer between equal sizes): quiet NaNs with distinct payloads for the two poisoning tests, a
   ! finite sentinel for the halo tiles in the probe (the probe codes are finite normal numbers with
   ! exponent bits 101..110, see probe_code). Binary32 patterns as before; binary64 patterns with the
   ! same payloads in the low word and a quiet-NaN (or, for the sentinel, finite) high word.
   integer, parameter :: swk=merge(c_int64_t,c_int32_t,strdb==8)
   integer(c_int64_t), parameter :: bits_before=merge(int(z'7FF8DEAD7FC0DEAD',c_int64_t), &
    int(z'7FC0DEAD',c_int64_t),strdb==8)
   integer(c_int64_t), parameter :: bits_after=merge(int(z'7FF8BEEF7FC0BEEF',c_int64_t), &
    int(z'7FC0BEEF',c_int64_t),strdb==8)
   integer(c_int64_t), parameter :: bits_sentinel=merge(int(z'5EADBEEF5EADBEEF',c_int64_t), &
    int(z'5EADBEEF',c_int64_t),strdb==8)

#ifdef _OPENACC
   interface
      ! CUDA stream of an OpenACC queue (C API of the OpenACC runtime of the NVIDIA HPC SDK); printed
      ! by the probe only, when the OpenACC runtime is linked
      function acc_queue_cuda_stream(async) bind(C,name='acc_get_cuda_stream') result(stream)
         import :: c_long_long,c_ptr
         integer(c_long_long), value :: async
         type(c_ptr) :: stream
      end function acc_queue_cuda_stream
   end interface
#endif

contains

   ! ------------------------------------------------------------------------- the routines of the integrator

   ! Reads and checks the environment variables, creates the backend exchange of the moments from the tables of
   ! setup_mpi and gets the addresses of its segments. Called by the integrator after setup_cuda (nxblock, nyblock,
   ! nzblock) and fields_setup, and before the first exchange.
   subroutine halo_hfields_setup()
      call set_setup(set_moments)
   end subroutine halo_hfields_setup

   ! The exchange of the forces (without FUSED_MOMENTS), after halo_hfields_setup
   subroutine halo_forces_setup()
      call set_setup(set_forces)
   end subroutine halo_forces_setup

   ! Frees the backend exchanges; called by the integrator after the last exchange (and so before MPI_Finalize).
   ! Reports the poisoning tests.
   subroutine halo_hfields_finalize()
      call set_finalize(set_moments)
   end subroutine halo_hfields_finalize

   subroutine halo_forces_finalize()
      call set_finalize(set_forces)
   end subroutine halo_forces_finalize

   ! exchange_hfields_sendrecv of the integrator; field: lbfast_field_hfields_flip or _flop
   subroutine halo_hfields_sendrecv(field)
      integer(c_int), intent(in) :: field
      call set_sendrecv(set_moments,field)
   end subroutine halo_hfields_sendrecv

   ! exchange_hfields_intpbc of the integrator
   subroutine halo_hfields_intpbc(field)
      integer(c_int), intent(in) :: field
      call set_intpbc(set_moments,field)
   end subroutine halo_hfields_intpbc

   ! exchange_hfields_wait of the integrator
   subroutine halo_hfields_wait(field)
      integer(c_int), intent(in) :: field
      call set_wait(set_moments,field)
   end subroutine halo_hfields_wait

   ! exchange_forces_sendrecv, exchange_forces_intpbc, exchange_forces_wait of the integrator (the field forces)
   subroutine halo_forces_sendrecv()
      call set_sendrecv(set_forces,lbfast_field_forces)
   end subroutine halo_forces_sendrecv

   subroutine halo_forces_intpbc()
      call set_intpbc(set_forces,lbfast_field_forces)
   end subroutine halo_forces_intpbc

   subroutine halo_forces_wait()
      call set_wait(set_forces,lbfast_field_forces)
   end subroutine halo_forces_wait

   ! Halo probes (LBFAST_CUDA_CPP_HALO_PROBE=1): a moment buffer named by field, or forces
   subroutine halo_hfields_probe(field,name)
      integer(c_int), intent(in) :: field
      character(len=*), intent(in) :: name
      call set_probe(set_moments,field,name)
   end subroutine halo_hfields_probe

   subroutine halo_forces_probe()
      call set_probe(set_forces,lbfast_field_forces,'forces')
   end subroutine halo_forces_probe

   ! ------------------------------------------------------------------------- the tables of a field set

   ! Elements of direction l in the buffers (nodes of the box times the components)
   integer function num_extr(set,l)
      integer, intent(in) :: set,l
      if(set==set_moments)then
         num_extr=b_num_extr(l)
      else
         num_extr=c_num_extr(l)
      endif
   end function num_extr

   ! MPI datatype (per pair of opposite directions ll) and tag of a direction
   integer function datampi(set,ll)
      integer, intent(in) :: set,ll
      if(set==set_moments)then
         datampi=b_datampi(ll)
      else
         datampi=c_datampi(ll)
      endif
   end function datampi

   integer function mpitag(set,l)
      integer, intent(in) :: set,l
      if(set==set_moments)then
         mpitag=b_mpitag(l)
      else
         mpitag=c_mpitag(l)
      endif
   end function mpitag

   ! ------------------------------------------------------------------------- setup and release

   subroutine read_env()
      integer :: ierr,codes(4),cmin(4),cmax(4),n
      character(len=27), parameter :: names(4)=[character(len=27) :: 'LBFAST_CUDA_CPP_HALOS', &
       'LBFAST_CUDA_CPP_HALO_PROBE','LBFAST_CUDA_CPP_HALO_POISON','LBFAST_CUDA_CPP_HALO_ORDER']
      character(len=300) :: msg

      ! the same settings on every rank: the paths and hooks contain collective operations
      codes(1)=env_choice(names(1),[character(len=8) :: 'backend','openacc'])
      codes(2)=env_choice(names(2),[character(len=8) :: '0','1'])
      codes(3)=env_choice(names(3),[character(len=8) :: 'none','before','after','both'])
      codes(4)=env_choice(names(4),[character(len=8) :: 'normal','serial'])
#ifdef MPI
      call MPI_Allreduce(codes,cmin,4,MPI_INTEGER,MPI_MIN,MPI_COMM_WORLD,ierr)
      call MPI_Allreduce(codes,cmax,4,MPI_INTEGER,MPI_MAX,MPI_COMM_WORLD,ierr)
#else
      cmin=codes
      cmax=codes
#endif
      do n=1,4
         if(cmin(n)<=0)then
            write(msg,'(3a)')'ERROR: invalid value of ',trim(names(n)), &
             ' on at least one rank (docs/CUDA_CPP_BACKEND.md lists the accepted values)'
            call doerror(6,trim(msg))
         endif
         if(cmin(n)/=cmax(n))then
            write(msg,'(3a)')'ERROR: ',trim(names(n)), &
             ' differs between the MPI ranks; set the same value on every rank'
            call doerror(6,trim(msg))
         endif
      enddo
      if(codes(1)==2)call doerror(6,'ERROR: LBFAST_CUDA_CPP_HALOS=openacc was retired in phase 3: the '// &
       'moments are device fields of the backend context; the OpenACC exchange runs in the default build')
      ipath=path_backend
      lprobe=(codes(2)==2)
      lpoison_before=(codes(3)==2 .or. codes(3)==4)
      lpoison_after=(codes(3)==3 .or. codes(3)==4)
      lserial=(codes(4)==2)
      lenv=.true.
   end subroutine read_env

   ! Creates the backend exchange of a field set from the tables of setup_mpi (b_ for the moments, c_ for the
   ! forces, whose boxes are those of b_) and gets the addresses of its segments
   subroutine set_setup(set)

      integer, intent(in) :: set
      type(halo_set), pointer :: s
      type(lbfast_halo_desc) :: desc
      integer :: l
      integer(c_int) :: istat,location
      integer(c_int64_t) :: cnt
      integer(c_intptr_t) :: ctx_stream

      s=>hs(set)
      if(s%lsetup)call doerror(6,'ERROR: the setup of a halo exchange called twice')
      if(.not. lenv)call read_env()
      if(set==set_moments)then
         s%name='moments'
         s%ncomp=nhfields
      else
         s%name='forces'
         s%ncomp=nforces
      endif

      ! descriptor of the exchange, from the tables of setup_mpi
      desc%struct_bytes=int(c_sizeof(desc),c_int)
      desc%nx=nx
      desc%ny=ny
      desc%nz=nz
      desc%nxblock=nxblock
      desc%nyblock=nyblock
      desc%nzblock=nzblock
      desc%ncomp=s%ncomp
      desc%elem_bytes=int(storage_size(1.0_strdb)/8,c_int)
      desc%device=mydev
      desc%send_count=0
      desc%recv_count=0
      do l=1,nlinksmpi
         desc%send(l)=merge(1,0,lsend_dir(l))
         desc%recv(l)=merge(1,0,lrecv_dir(l))
         desc%periodic(l)=merge(1,0,lintpbc_dir(l))
         desc%wrap(1,l)=merge(1,0,intpbc_dir(1,l))
         desc%wrap(2,l)=merge(1,0,intpbc_dir(2,l))
         desc%wrap(3,l)=merge(1,0,intpbc_dir(3,l))
         if(set==set_moments)then
            desc%send_box(1:6,l)=b_send_extr(1:6,l)
            desc%recv_box(1:6,l)=b_recv_extr(1:6,l)
         else
            desc%send_box(1:6,l)=c_send_extr(1:6,l)
            desc%recv_box(1:6,l)=c_recv_extr(1:6,l)
         endif
         desc%send_offset(l)=-1
         desc%recv_offset(l)=-1
         if(lsend_dir(l))then
            if(set==set_moments)then
               desc%send_offset(l)=int(b_nbuffmpi_send(l)-1,c_int64_t)
            else
               desc%send_offset(l)=int(c_nbuffmpi_send(l)-1,c_int64_t)
            endif
            desc%send_count=max(desc%send_count,desc%send_offset(l)+int(num_extr(set,l),c_int64_t))
         endif
         if(lrecv_dir(l))then
            if(set==set_moments)then
               desc%recv_offset(l)=int(b_nbuffmpi_recv(l)-1,c_int64_t)
            else
               desc%recv_offset(l)=int(c_nbuffmpi_recv(l)-1,c_int64_t)
            endif
            desc%recv_count=max(desc%recv_count,desc%recv_offset(l)+int(num_extr(set,l),c_int64_t))
         endif
      enddo
      s%nsend=count(lsend_dir(1:nlinksmpi))
      s%nrecv=count(lrecv_dir(1:nlinksmpi))
      s%nperiodic=count(lintpbc_dir(1:nlinksmpi))

      ! a failed lbfast_halo_create leaves nothing allocated; a failure after it releases the
      ! exchange before the run stops (setup_release; no MPI request exists yet)
      istat=lbfast_halo_create_in(fields_ctx(),desc,s%hb)
      if(istat/=0)call fail_status('lbfast_halo_create',istat)
      istat=lbfast_halo_buffer_location(s%hb,location)
      if(istat/=0)call fail_status('lbfast_halo_buffer_location',istat,release=set)
      if(location/=1)then
         call setup_release(set)
         call doerror(6,'ERROR: the halo exchange of the backend needs buffers in '// &
          'device memory (GPU-aware MPI); host-staged buffers are not supported yet')
      endif
      do l=1,nlinksmpi
         s%send_seg(l)=c_null_ptr
         s%recv_seg(l)=c_null_ptr
         if(lsend_dir(l))then
            istat=lbfast_halo_segment(s%hb,0_c_int,int(l,c_int),s%send_seg(l),cnt)
            if(istat/=0)call fail_status('lbfast_halo_segment',istat,release=set)
            if(cnt/=num_extr(set,l))then
               call setup_release(set)
               call doerror(6,'ERROR: send segment of the halo exchange with a size '// &
                'different from the tables of setup_mpi')
            endif
         endif
         if(lrecv_dir(l))then
            istat=lbfast_halo_segment(s%hb,1_c_int,int(l,c_int),s%recv_seg(l),cnt)
            if(istat/=0)call fail_status('lbfast_halo_segment',istat,release=set)
            if(cnt/=num_extr(set,l))then
               call setup_release(set)
               call doerror(6,'ERROR: receive segment of the halo exchange with a size '// &
                'different from the tables of setup_mpi')
            endif
         endif
      enddo
      s%nhreqs=0
      s%lpending=.false.
      s%lsetup=.true.

      if(myrank==0)then
         if(set==set_moments)then
            write(6,'(6a,i0,a,i0,a)')lbfast_cpp_label,': halo exchange of the moments by the ', &
             trim(path_name(ipath)),' path (LBFAST_CUDA_CPP_HALOS=',trim(path_name(ipath)),'); rank 0: ', &
             s%nsend,' MPI directions, ',s%nperiodic,' periodic copies'
         else
            write(6,'(2a,i0,a,i0,a)')lbfast_cpp_label,': halo exchange of the forces (moment kernel, EXPERIMENTAL) '// &
             'by the backend path; rank 0: ',s%nsend,' MPI directions, ',s%nperiodic,' periodic copies'
         endif
         if(set==set_moments .and. (lprobe .or. lpoison_before .or. lpoison_after .or. lserial))then
            write(6,'(2a,l1,a,l1,a,l1,a,l1)')lbfast_cpp_label,': halo diagnostics: probe ',lprobe, &
             ', poisoning before ',lpoison_before,', poisoning after ',lpoison_after, &
             ', periodic copies after MPI_Waitall ',lserial
         endif
         if(lprobe .and. set==set_moments)then
            istat=lbfast_ctx_stream(fields_ctx(),ctx_stream)
#ifdef _OPENACC
            write(6,'(2a,i0,a,i0)')lbfast_cpp_label,': CUDA stream of the OpenACC synchronous queue ', &
             transfer(acc_queue_cuda_stream(-1_c_long_long),0_c_intptr_t), &
             ', stream of the backend context ',ctx_stream
#else
            write(6,'(2a,i0)')lbfast_cpp_label,': stream of the backend context ',ctx_stream
#endif
         endif
         call flush(6)
      endif

   end subroutine set_setup

   subroutine set_finalize(set)

      integer, intent(in) :: set
      type(halo_set), pointer :: s
      integer(c_int) :: istat

      s=>hs(set)
      if(.not. s%lsetup)return
      if(s%lpending .or. s%nhreqs/=0)call doerror(6,'ERROR: halo exchange of the '//trim(s%name)// &
       ' finalized with MPI requests pending')
      if(myrank==0 .and. lpoison_before)then
         if(set==set_moments)then
            write(6,'(2a,i0,a)')lbfast_cpp_label,': halo poisoning before the exchange: ',s%npoison_before, &
             ' exchanges, every node of the first halo layer written by each (rank 0)'
         else
            write(6,'(2a,i0,a)')lbfast_cpp_label,': halo poisoning before the exchange of the forces: ', &
             s%npoison_before,' exchanges, every node of the first halo layer written by each (rank 0)'
         endif
      endif
      if(myrank==0 .and. lpoison_after)then
#if LATTICE == 19
         write(6,'(4a,i0,a)')lbfast_cpp_label,': halo poisoning after the exchange',trim(merge(' of the forces', &
          repeat(' ',14),set==set_forces)),': ',s%npoison_after, &
          ' exchanges followed by the poisoning of the corners, the deeper halo tiles and the buffers'
#else
         write(6,'(4a,i0,a)')lbfast_cpp_label,': halo poisoning after the exchange',trim(merge(' of the forces', &
          repeat(' ',14),set==set_forces)),': ',s%npoison_after, &
          ' exchanges followed by the poisoning of the deeper halo tiles and the buffers (the corners are read)'
#endif
      endif
      istat=lbfast_halo_destroy(s%hb)
      if(istat/=0)call fail_status('lbfast_halo_destroy',istat)
      s%hb=0
      s%lsetup=.false.

   end subroutine set_finalize

   subroutine set_sendrecv(set,field)
      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      if(.not. hs(set)%lsetup)call doerror(6,'ERROR: halo exchange of the '//trim(hs(set)%name)// &
       ' used before its setup')
      if(lpoison_before)call poison_before(set,field)
      call backend_sendrecv(set,field)
   end subroutine set_sendrecv

   subroutine set_intpbc(set,field)
      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      if(.not. hs(set)%lsetup)call doerror(6,'ERROR: halo exchange of the '//trim(hs(set)%name)// &
       ' used before its setup')
      if(lserial)return
      call do_periodic(set,field)
   end subroutine set_intpbc

   subroutine set_wait(set,field)
      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      if(.not. hs(set)%lsetup)call doerror(6,'ERROR: halo exchange of the '//trim(hs(set)%name)// &
       ' used before its setup')
      call backend_wait(set,field)
      if(lserial)call do_periodic(set,field)
      if(lpoison_before)call check_poison_before(set,field)
      if(lpoison_after)call poison_after(set,field)
   end subroutine set_wait

   ! Backend path, as exchange_hfields_sendrecv (exchange_forces_sendrecv): pack every send direction, wait until the
   ! send buffer is complete, then post MPI_Isend and MPI_Irecv for l = 1..26 on the backend segments. Each segment is
   ! passed to MPI as a contiguous Fortran pointer of num_extr(l) elements at its device address (c_f_pointer): the
   ! address itself reaches MPI, never the c_ptr variable, and the host never reads or writes these elements.
   subroutine backend_sendrecv(set,field)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      type(halo_set), pointer :: s
      real(kind=strdb), pointer, contiguous :: seg(:)
      integer :: l,ll,mm,ierr
      integer(c_int) :: istat

      s=>hs(set)
      ! the buffers of the previous exchange are reused only after its MPI_Waitall
      if(s%lpending)call doerror(6,'ERROR: halo exchange of the '//trim(s%name)//' started again before '// &
       'MPI_Waitall completed the previous one')
#ifdef MPI
      if(s%nsend>0)then
         istat=lbfast_halo_pack_field(s%hb,field)
         if(istat/=0)call fail_status('lbfast_halo_pack_field',istat)
         istat=lbfast_halo_send_ready(s%hb)
         if(istat/=0)call fail_status('lbfast_halo_send_ready',istat)
      endif
      mm=0
      do l=1,nlinksmpi
         ll=(l+1)/2
         if(lsend_dir(l))then
            mm=mm+1
            call c_f_pointer(s%send_seg(l),seg,[num_extr(set,l)])
            call mpi_isend(seg,1,datampi(set,ll),send_dir(l),mpitag(set,l),lbecomm,s%hreqs(mm),ierr)
         endif
         if(lrecv_dir(l))then
            mm=mm+1
            call c_f_pointer(s%recv_seg(l),seg,[num_extr(set,l)])
            call mpi_irecv(seg,1,datampi(set,ll),recv_dir(l),mpitag(set,l),lbecomm,s%hreqs(mm),ierr)
         endif
      enddo
      s%nhreqs=mm
#endif
      s%lpending=.true.

   end subroutine backend_sendrecv

   ! Backend path, as exchange_hfields_wait: complete the requests, then unpack every receive
   ! direction and wait for it. No OpenACC wait: no OpenACC work exists in the C++ build.
   subroutine backend_wait(set,field)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      type(halo_set), pointer :: s
      integer :: ierr
      integer(c_int) :: istat

      s=>hs(set)
      if(.not. s%lpending)call doerror(6,'ERROR: completion of a halo exchange of the '//trim(s%name)// &
       ' that was not started')
#ifdef MPI
      ! a status array, as exchange_hfields_wait passes, rather than MPI_STATUSES_IGNORE: under the
      ! MPI trace of Nsight Systems 2024.1 (nsys -t mpi) a Fortran MPI_Waitall with
      ! MPI_STATUSES_IGNORE corrupts memory of the run (the next launch of the fused kernel fails
      ! with invalid arguments), most likely because the trace wrapper writes the statuses into the
      ! sentinel
      call mpi_waitall(s%nhreqs,s%hreqs,s%hstatus,ierr)
      if(ierr/=MPI_SUCCESS)call doerror(6,'ERROR in the halo exchange of the '//trim(s%name)//' (MPI_Waitall)')
      s%nhreqs=0
      s%lpending=.false.
      if(s%nrecv>0)then
         istat=lbfast_halo_unpack_field(s%hb,field)
         if(istat/=0)call fail_status('lbfast_halo_unpack_field',istat)
         istat=lbfast_halo_synchronize(s%hb)
         if(istat/=0)call fail_status('lbfast_halo_synchronize (unpack)',istat)
      endif
#else
      s%lpending=.false.
#endif

   end subroutine backend_wait

   ! Periodic copies of the directions whose partner is this rank
   subroutine do_periodic(set,field)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      integer(c_int) :: istat

      if(hs(set)%nperiodic>0)then
         istat=lbfast_halo_periodic_field(hs(set)%hb,field)
         if(istat/=0)call fail_status('lbfast_halo_periodic_field',istat)
         istat=lbfast_halo_synchronize(hs(set)%hb)
         if(istat/=0)call fail_status('lbfast_halo_synchronize (periodic)',istat)
      endif

   end subroutine do_periodic

   ! ------------------------------------------------------------------------- diagnostics

   ! Poisoning before the exchange: NaN in the first halo layer of the field and, on the backend
   ! path, in the receive buffer (before MPI_Irecv is posted)
   subroutine poison_before(set,field)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      integer(c_int) :: istat

      istat=lbfast_halo_poison_field(hs(set)%hb,field,lbfast_halo_region_layer,bits_before)
      if(istat==0 .and. hs(set)%nrecv>0) &
       istat=lbfast_halo_poison_field(hs(set)%hb,field,lbfast_halo_region_recvbuf,bits_before)
      if(istat/=0)call fail_status('lbfast_halo_poison_field (before)',istat)

   end subroutine poison_before

   ! After the exchange with poisoning before: no component of the first halo layer may still hold
   ! the pattern
   subroutine check_poison_before(set,field)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      integer(c_int) :: istat
      integer(c_int64_t) :: cnt
      character(len=300) :: msg

      istat=lbfast_halo_count_field(hs(set)%hb,field,lbfast_halo_region_layer,bits_before,cnt)
      if(istat/=0)call fail_status('lbfast_halo_count_field',istat)
      if(cnt/=0)then
         write(msg,'(a,i0,a,i0,a,i0,3a)')'ERROR: halo poisoning before the exchange: rank ',myrank, &
          ', step ',step,': ',cnt,' components of the first halo layer of the ',trim(hs(set)%name), &
          ' not written by the exchange'
         call doerror(6,trim(msg))
      endif
      hs(set)%npoison_before=hs(set)%npoison_before+1

   end subroutine check_poison_before

   ! Poisoning after the exchange: the halo-tile nodes beyond the first halo layer and, on the
   ! backend path, the two buffers (their contents have been used); with D3Q19 also the corner nodes
   ! of the first halo layer, which no D3Q19 direction reads (the fused kernel computes the coefficients of a
   ! corner node from its moments and its force, and no D3Q19 gather reads them). D3Q15 and D3Q27 read the corners
   ! (the directions (+-1,+-1,+-1)): poisoning them would change the results of a correct exchange.
   subroutine poison_after(set,field)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      integer(c_int) :: istat

      istat=0
#if LATTICE == 19
      istat=lbfast_halo_poison_field(hs(set)%hb,field,lbfast_halo_region_corners,bits_after)
#endif
      if(istat==0)istat=lbfast_halo_poison_field(hs(set)%hb,field,lbfast_halo_region_deep,bits_after)
      if(istat==0 .and. hs(set)%nrecv>0) &
       istat=lbfast_halo_poison_field(hs(set)%hb,field,lbfast_halo_region_recvbuf,bits_after)
      if(istat==0 .and. hs(set)%nsend>0) &
       istat=lbfast_halo_poison_field(hs(set)%hb,field,lbfast_halo_region_sendbuf,bits_after)
      if(istat/=0)call fail_status('lbfast_halo_poison_field (after)',istat)
      hs(set)%npoison_after=hs(set)%npoison_after+1

   end subroutine poison_after

   ! Halo probe (LBFAST_CUDA_CPP_HALO_PROBE=1) on one field of a set (a moment buffer, or forces); see the module
   ! header. name labels the field in the output. The probe values reach the GPU and come back through diagnostic
   ! transfers of the context. A failure on any rank stops the run.
   subroutine set_probe(set,field,name)

      integer, intent(in) :: set
      integer(c_int), intent(in) :: field
      character(len=*), intent(in) :: name
      integer(c_int64_t) :: nbad(3),ntot(3),nbad_dir(26),nbadall,nbadsum
      integer :: l,ierr
      character(len=400) :: msg

      if(.not. lprobe)return
      ! the host array as it is and the state on the GPU, both restored at the end
      call get_host(field,hhost)
      call fields_download(field,lbfast_transfer_diagnostic)
      call get_host(field,hdev)
      hw=hhost
      call probe_fill(hw)
      call set_host(field,hw)
      call fields_upload(field,lbfast_transfer_diagnostic)
      call backend_sendrecv(set,field)
      call do_periodic(set,field)
      call backend_wait(set,field)
      call fields_download(field,lbfast_transfer_diagnostic)
      call get_host(field,hw)
      call probe_check(hw,nbad,ntot,nbad_dir)
      write(msg,'(a,i0,3a,3(a,i0,a,i0,a),2a)')'halo probe rank ',myrank,' ',name,' path ', &
       'backend: interior ',nbad(1),' bad of ',ntot(1),', first halo layer ',nbad(2), &
       ' bad of ',ntot(2),', deeper halo tiles ',nbad(3),' bad of ',ntot(3),': ', &
       trim(merge('PASS','FAIL',sum(nbad)==0))
      write(6,'(a)')trim(msg)
      if(nbad(2)>0)then
         do l=1,nlinksmpi
            if(nbad_dir(l)>0)write(6,'(a,i0,a,i0,a,3i3,a,i0)')'halo probe rank ',myrank, &
             ' direction ',l,' (',exmpi(l),eympi(l),ezmpi(l),'): bad components ',nbad_dir(l)
         enddo
      endif
      nbadall=sum(nbad)
      call flush(6)
      ! restore the state of the run: device copy, then host copy
      call set_host(field,hdev)
      call fields_upload(field,lbfast_transfer_diagnostic)
      call set_host(field,hhost)
      deallocate(hhost,hdev,hw)
#ifdef MPI
      call MPI_Allreduce(nbadall,nbadsum,1,MPI_INTEGER8,MPI_SUM,MPI_COMM_WORLD,ierr)
#else
      nbadsum=nbadall
#endif
      if(myrank==0)then
         write(6,'(3a,i0,a)')'halo probe ',name,': ',nbadsum,' bad components on all ranks: '// &
          trim(merge('PASS','FAIL',nbadsum==0))
         call flush(6)
      endif
      if(nbadsum/=0)call doerror(6,'ERROR: halo probe failed')

   end subroutine set_probe

   ! a = the host array of field (a buffer of the moments, or forces)
   subroutine get_host(field,a)
      integer(c_int), intent(in) :: field
      real(kind=strdb), allocatable, dimension(:,:,:,:,:), intent(inout) :: a
      select case(field)
      case(lbfast_field_hfields_flip)
         a=hfields_flip
      case(lbfast_field_hfields_flop)
         a=hfields_flop
      case(lbfast_field_forces)
         a=forces
      case default
         call doerror(6,'ERROR: halo probe of a field that is neither a buffer of the moments nor forces')
      end select
   end subroutine get_host

   ! the host array of field = a
   subroutine set_host(field,a)
      integer(c_int), intent(in) :: field
      real(kind=strdb), allocatable, dimension(:,:,:,:,:), intent(in) :: a
      select case(field)
      case(lbfast_field_hfields_flip)
         hfields_flip=a
      case(lbfast_field_hfields_flop)
         hfields_flop=a
      case(lbfast_field_forces)
         forces=a
      case default
         call doerror(6,'ERROR: halo probe of a field that is neither a buffer of the moments nor forces')
      end select
   end subroutine set_host

   ! Probe code of component c at the global node of linear index g: a finite normal number
   ! (exponent bits c+100, mantissa g modulo 2**23) as a binary32 pattern C; with 8-byte storage C in
   ! both halves of the element, C*2**32 + C (a finite normal binary64 number)
   pure function probe_code(c,g) result(code)
      integer, intent(in) :: c
      integer(c_int64_t), intent(in) :: g
      integer(swk) :: code
      integer(c_int64_t) :: c32
      c32=ishft(int(c+100,c_int64_t),23)+modulo(g,8388608_c_int64_t)
      if(strdb==8)then
         code=int(ior(ishft(c32,32),c32),swk)
      else
         code=int(c32,swk)
      endif
   end function probe_code

   ! Linear index of the global node of the local node (i,j,k), periodic images included
   pure function probe_global(i,j,k) result(g)
      integer, intent(in) :: i,j,k
      integer(c_int64_t) :: g
      integer :: gi,gj,gk
      gi=modulo(myoffset(1)+i-1,lx)
      gj=modulo(myoffset(2)+j-1,ly)
      gk=modulo(myoffset(3)+k-1,lz)
      g=int(gi,c_int64_t)+int(lx,c_int64_t)*(int(gj,c_int64_t)+int(ly,c_int64_t)*int(gk,c_int64_t))
   end function probe_global

   ! Local node (i,j,k) of position (ii,jj,kk) of array block myb (all tiles, halo tiles included)
   pure subroutine probe_node(ii,jj,kk,myb,i,j,k)
      integer, intent(in) :: ii,jj,kk,myb
      integer, intent(out) :: i,j,k
      i=ii+(mod(myb-1,nxblock)-1)*TILE_DIMx
      j=jj+(mod((myb-1)/nxblock,nyblock)-1)*TILE_DIMy
      k=kk+((myb-1)/nxyblock-1)*TILE_DIMz
   end subroutine probe_node

   ! Interior: the codes of the global node; every other node of the array: the sentinel (every component of the
   ! array: 10 for the moments, 3 for forces)
   subroutine probe_fill(hf)

      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hf
      integer :: ii,jj,kk,myb,i,j,k,c
      integer(c_int64_t) :: g

      do myb=1,nblocks
         do kk=1,TILE_DIMz
            do jj=1,TILE_DIMy
               do ii=1,TILE_DIMx
                  call probe_node(ii,jj,kk,myb,i,j,k)
                  if(i>=1 .and. i<=nx .and. j>=1 .and. j<=ny .and. k>=1 .and. k<=nz)then
                     g=probe_global(i,j,k)
                     do c=1,size(hf,4)
                        hf(ii,jj,kk,c,myb)=transfer(probe_code(c,g),1.0_strdb)
                     enddo
                  else
                     do c=1,size(hf,4)
                        hf(ii,jj,kk,c,myb)=transfer(int(bits_sentinel,swk),1.0_strdb)
                     enddo
                  endif
               enddo
            enddo
         enddo
      enddo

   end subroutine probe_fill

   ! Counts the components that differ from their expected value: nbad(1) interior (its own code),
   ! nbad(2) first halo layer (the code of the periodic image of the node), nbad(3) deeper halo
   ! tiles (the sentinel); ntot the components checked; nbad_dir the bad components of the first
   ! layer by the direction l that fills them (the node lies on the -e_l side of the subdomain)
   subroutine probe_check(hf,nbad,ntot,nbad_dir)

      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hf
      integer(c_int64_t), intent(out) :: nbad(3),ntot(3),nbad_dir(26)
      integer :: ii,jj,kk,myb,i,j,k,c,cls,l,sx,sy,sz
      integer :: ldir(-1:1,-1:1,-1:1)
      integer(c_int64_t) :: g
      integer(swk) :: expected

      ldir=0
      do l=1,nlinksmpi
         ldir(-exmpi(l),-eympi(l),-ezmpi(l))=l
      enddo
      nbad=0
      ntot=0
      nbad_dir=0
      do myb=1,nblocks
         do kk=1,TILE_DIMz
            do jj=1,TILE_DIMy
               do ii=1,TILE_DIMx
                  call probe_node(ii,jj,kk,myb,i,j,k)
                  if(i<0 .or. i>nx+1 .or. j<0 .or. j>ny+1 .or. k<0 .or. k>nz+1)then
                     cls=3
                  elseif(i>=1 .and. i<=nx .and. j>=1 .and. j<=ny .and. k>=1 .and. k<=nz)then
                     cls=1
                  else
                     cls=2
                  endif
                  g=probe_global(i,j,k)
                  do c=1,size(hf,4)
                     if(cls==3)then
                        expected=int(bits_sentinel,swk)
                     else
                        expected=probe_code(c,g)
                     endif
                     ntot(cls)=ntot(cls)+1
                     if(transfer(hf(ii,jj,kk,c,myb),expected)/=expected)then
                        nbad(cls)=nbad(cls)+1
                        if(cls==2)then
                           sx=merge(-1,merge(1,0,i==nx+1),i==0)
                           sy=merge(-1,merge(1,0,j==ny+1),j==0)
                           sz=merge(-1,merge(1,0,k==nz+1),k==0)
                           l=ldir(sx,sy,sz)
                           if(l>0)nbad_dir(l)=nbad_dir(l)+1
                        endif
                     endif
                  enddo
               enddo
            enddo
         enddo
      enddo

   end subroutine probe_check

   ! ------------------------------------------------------------------------- helpers

   ! Index of the value of environment variable name in choices (1 when it is not set or empty),
   ! 0 for any other value
   function env_choice(name,choices) result(code)
      character(len=*), intent(in) :: name
      character(len=*), intent(in) :: choices(:)
      integer :: code
      character(len=64) :: val
      integer :: length,status,n
      call get_environment_variable(name,val,length,status)
      code=1
      if(status==1 .or. (status==0 .and. length==0))return
      code=0
      if(status/=0)return
      do n=1,size(choices)
         if(trim(val)==trim(choices(n)))code=n
      enddo
   end function env_choice

   ! Stops the run with the text of a backend status; release: a failure of the setup of the field set release
   ! after lbfast_halo_create, the exchange is released first (its text is taken before)
   subroutine fail_status(what,status,release)
      character(len=*), intent(in) :: what
      integer(c_int), intent(in) :: status
      integer, intent(in), optional :: release
      character(len=400) :: text
      character(len=600) :: msg
      integer(c_int) :: ierr
      ierr=lbfast_backend_status_text(status,text,int(len(text),c_int))
      write(msg,'(a,i0,4a)')'ERROR: rank ',myrank,': ',what,' failed: ',trim(text)
      if(present(release))call setup_release(release)
      call doerror(6,trim(msg))
   end subroutine fail_status

   ! Releases the exchange of a field set during a failed setup (no MPI request has been posted)
   subroutine setup_release(set)
      integer, intent(in) :: set
      integer(c_int) :: istat
      if(hs(set)%hb/=0)istat=lbfast_halo_destroy(hs(set)%hb)
      hs(set)%hb=0
   end subroutine setup_release
#endif

end module backend_halo
