#include "defines.h"
!------------------------------------------------------------------------------------------------
! Halo exchange of the moments (hfields) through the C++ backend (LBFAST_BACKEND=cuda_cpp,
! docs/CUDA_CPP_BACKEND.md, "Halo exchange of the moments"). Without LBFAST_CUDA_CPP (the default
! build, cuda_fortran) the module is empty and the integrator calls the OpenACC routines of
! mpi_module.f90 directly.
!
! Division of the work
!   mpi_module.f90 builds the decomposition and the tables of the exchange in setup_mpi (neighbour
!   ranks send_dir/recv_dir, the flags lsend_dir/lrecv_dir/lintpbc_dir/intpbc_dir, the boxes
!   b_send_extr/b_recv_extr, b_num_extr, the segment offsets b_nbuffmpi_*, the datatypes b_datampi,
!   the tags b_mpitag) and keeps its OpenACC exchange (exchange_hfields_*). This module
!   - selects once, identically on every rank, the path of the exchange: the backend (default) or
!     the OpenACC routines of mpi_module.f90, kept for verification (LBFAST_CUDA_CPP_HALOS below);
!   - on the backend path hands the tables to the backend (lbfast_halo_create_in, from the context
!     of the device fields), which owns the send and receive buffers and does the packing,
!     unpacking and periodic copies on the GPU, and posts
!     the MPI requests on the device addresses of the backend segments, with the datatypes, tags,
!     partners and order of exchange_hfields_sendrecv;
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
!     are written only by the fused kernel (fused_LB_cuda waits for the device after the launch)
!     and by synchronous OpenACC constructs (the code has no async clause);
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
!   LBFAST_CUDA_CPP_HALOS=backend|openacc     path of the exchange (default backend)
!   LBFAST_CUDA_CPP_HALO_PROBE=1              halo_hfields_probe, before the time loop: for each
!       path, the interior of the field gets values that encode the component and the global node,
!       the halo tiles a sentinel; after one exchange every node is checked on the host: interior
!       unchanged, every node of the first halo layer (26 directions, corners included) equal to
!       its periodic image, the deeper halo tiles still the sentinel; the two paths must give the
!       same arrays; the state of the run is then restored (host and device copies)
!   LBFAST_CUDA_CPP_HALO_POISON=before|after|both
!       before: before every exchange the first halo layer (and, on the backend path, the receive
!       buffer) is filled with a NaN pattern, which the exchange must overwrite completely (counted
!       after every exchange: completeness of the exchange);
!       after: after every exchange the corner nodes of the first halo layer, the deeper halo tiles
!       and, on the backend path, the two buffers are filled with another NaN pattern: regions that
!       nothing should read before they are written again (any read changes the results)
!   LBFAST_CUDA_CPP_HALO_ORDER=serial         the periodic copies run after MPI_Waitall instead of
!       between the posting of the requests and MPI_Waitall (control run of the overlap measure)
!------------------------------------------------------------------------------------------------
module backend_halo

#ifdef LBFAST_CUDA_CPP
   use iso_c_binding
   use vars, only: strdb,nx,ny,nz,lx,ly,lz,nxblock,nyblock,nzblock,nxyblock,nblocks,nhfields, &
    TILE_DIMx,TILE_DIMy,TILE_DIMz,step
   use mpi_template, only: nlinksmpi,exmpi,eympi,ezmpi,lsend_dir,lrecv_dir,lintpbc_dir, &
    intpbc_dir,b_send_extr,b_recv_extr,b_num_extr,b_nbuffmpi_send,b_nbuffmpi_recv,b_datampi, &
    b_mpitag,send_dir,recv_dir,lbecomm,myrank,mydev,myoffset,doerror, &
    exchange_hfields_sendrecv,exchange_hfields_intpbc,exchange_hfields_wait
   use backend_interface
   use backend_fields, only: fields_ctx,fields_upload,fields_download
   use vars, only: hfields_flip,hfields_flop
#ifdef MPI
   use mpi
#endif

   implicit none

   private
   public :: halo_hfields_setup,halo_hfields_finalize,halo_hfields_sendrecv, &
    halo_hfields_intpbc,halo_hfields_wait,halo_hfields_probe

   integer, parameter :: path_backend=1,path_openacc=2
   character(len=7), parameter :: path_name(2)=['backend','openacc']

   logical, save :: lsetup=.false.
   integer, save :: ipath=path_backend
   logical, save :: lprobe=.false.,lpoison_before=.false.,lpoison_after=.false.,lserial=.false.

   ! handle of the backend exchange, device addresses of the segments of each direction
   integer(c_intptr_t), save :: hb=0
   type(c_ptr), save :: send_seg(26),recv_seg(26)
   integer, save :: nsend=0,nrecv=0,nperiodic=0
   ! requests of the exchange in progress (backend path) and their statuses; lpending: an exchange
   ! started by backend_sendrecv whose requests MPI_Waitall has not completed yet
   integer, save :: hreqs(2*26),nhreqs=0
   logical, save :: lpending=.false.
#ifdef MPI
   integer, save :: hstatus(MPI_STATUS_SIZE,2*26)
#endif
   ! number of exchanges checked by the poisoning tests
   integer, save :: npoison_before=0,npoison_after=0

   ! Bit patterns: quiet NaNs with distinct payloads for the two poisoning tests, a finite sentinel
   ! for the halo tiles in the probe (the probe codes are finite normal numbers with exponent bits
   ! 101..110, see probe_code)
   integer(c_int32_t), parameter :: bits_before=int(z'7FC0DEAD',c_int32_t)
   integer(c_int32_t), parameter :: bits_after=int(z'7FC0BEEF',c_int32_t)
   integer(c_int32_t), parameter :: bits_sentinel=int(z'5EADBEEF',c_int32_t)

   interface
      ! CUDA stream of an OpenACC queue (C API of the NVIDIA HPC SDK); printed by the probe only
      function acc_queue_cuda_stream(async) bind(C,name='acc_get_cuda_stream') result(stream)
         import :: c_long_long,c_ptr
         integer(c_long_long), value :: async
         type(c_ptr) :: stream
      end function acc_queue_cuda_stream
   end interface

contains

   ! Reads and checks the environment variables, creates the backend exchange from the tables of
   ! setup_mpi and gets the addresses of its segments. Called by the integrator inside its OpenACC
   ! data region, after setup_cuda (nxblock, nyblock, nzblock) and before the first exchange.
   subroutine halo_hfields_setup()

      type(lbfast_halo_desc) :: desc
      integer :: l,ierr,codes(4),cmin(4),cmax(4),n
      integer(c_int) :: istat,location
      integer(c_int64_t) :: cnt
      integer(c_intptr_t) :: ctx_stream
      character(len=27), parameter :: names(4)=[character(len=27) :: 'LBFAST_CUDA_CPP_HALOS', &
       'LBFAST_CUDA_CPP_HALO_PROBE','LBFAST_CUDA_CPP_HALO_POISON','LBFAST_CUDA_CPP_HALO_ORDER']
      character(len=300) :: msg

      if(lsetup)call doerror(6,'ERROR: halo_hfields_setup called twice')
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
      ipath=codes(1)
      lprobe=(codes(2)==2)
      lpoison_before=(codes(3)==2 .or. codes(3)==4)
      lpoison_after=(codes(3)==3 .or. codes(3)==4)
      lserial=(codes(4)==2)

      ! descriptor of the exchange, from the tables of setup_mpi
      desc%struct_bytes=int(c_sizeof(desc),c_int)
      desc%nx=nx
      desc%ny=ny
      desc%nz=nz
      desc%nxblock=nxblock
      desc%nyblock=nyblock
      desc%nzblock=nzblock
      desc%ncomp=nhfields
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
         desc%send_box(1:6,l)=b_send_extr(1:6,l)
         desc%recv_box(1:6,l)=b_recv_extr(1:6,l)
         desc%send_offset(l)=-1
         desc%recv_offset(l)=-1
         if(lsend_dir(l))then
            desc%send_offset(l)=int(b_nbuffmpi_send(l)-1,c_int64_t)
            desc%send_count=max(desc%send_count,desc%send_offset(l)+int(b_num_extr(l),c_int64_t))
         endif
         if(lrecv_dir(l))then
            desc%recv_offset(l)=int(b_nbuffmpi_recv(l)-1,c_int64_t)
            desc%recv_count=max(desc%recv_count,desc%recv_offset(l)+int(b_num_extr(l),c_int64_t))
         endif
      enddo
      nsend=count(lsend_dir(1:nlinksmpi))
      nrecv=count(lrecv_dir(1:nlinksmpi))
      nperiodic=count(lintpbc_dir(1:nlinksmpi))

      ! a failed lbfast_halo_create leaves nothing allocated; a failure after it releases the
      ! exchange before the run stops (setup_release; no MPI request exists yet)
      istat=lbfast_halo_create_in(fields_ctx(),desc,hb)
      if(istat/=0)call fail_status('lbfast_halo_create',istat)
      istat=lbfast_halo_buffer_location(hb,location)
      if(istat/=0)call fail_status('lbfast_halo_buffer_location',istat,release=.true.)
      if(location/=1)then
         call setup_release()
         call doerror(6,'ERROR: the halo exchange of the backend needs buffers in '// &
          'device memory (GPU-aware MPI); host-staged buffers are not supported yet')
      endif
      do l=1,nlinksmpi
         send_seg(l)=c_null_ptr
         recv_seg(l)=c_null_ptr
         if(lsend_dir(l))then
            istat=lbfast_halo_segment(hb,0_c_int,int(l,c_int),send_seg(l),cnt)
            if(istat/=0)call fail_status('lbfast_halo_segment',istat,release=.true.)
            if(cnt/=b_num_extr(l))then
               call setup_release()
               call doerror(6,'ERROR: send segment of the halo exchange with a size '// &
                'different from b_num_extr')
            endif
         endif
         if(lrecv_dir(l))then
            istat=lbfast_halo_segment(hb,1_c_int,int(l,c_int),recv_seg(l),cnt)
            if(istat/=0)call fail_status('lbfast_halo_segment',istat,release=.true.)
            if(cnt/=b_num_extr(l))then
               call setup_release()
               call doerror(6,'ERROR: receive segment of the halo exchange with a size '// &
                'different from b_num_extr')
            endif
         endif
      enddo
      nhreqs=0
      lpending=.false.
      lsetup=.true.

      if(myrank==0)then
         write(6,'(5a,i0,a,i0,a)')'C++ CUDA backend: halo exchange of the moments by the ', &
          trim(path_name(ipath)),' path (LBFAST_CUDA_CPP_HALOS=',trim(path_name(ipath)),'); rank 0: ', &
          nsend,' MPI directions, ',nperiodic,' periodic copies'
         if(lprobe .or. lpoison_before .or. lpoison_after .or. lserial)then
            write(6,'(a,l1,a,l1,a,l1,a,l1)')'C++ CUDA backend: halo diagnostics: probe ',lprobe, &
             ', poisoning before ',lpoison_before,', poisoning after ',lpoison_after, &
             ', periodic copies after MPI_Waitall ',lserial
         endif
         if(lprobe)then
            istat=lbfast_ctx_stream(fields_ctx(),ctx_stream)
            write(6,'(a,i0,a,i0)')'C++ CUDA backend: CUDA stream of the OpenACC synchronous queue ', &
             transfer(acc_queue_cuda_stream(-1_c_long_long),0_c_intptr_t), &
             ', stream of the backend context ',ctx_stream
         endif
         call flush(6)
      endif

   end subroutine halo_hfields_setup

   ! Frees the backend exchange; called by the integrator after the last exchange, before the end
   ! of its data region (and so before MPI_Finalize). Reports the poisoning tests.
   subroutine halo_hfields_finalize()

      integer(c_int) :: istat

      if(.not. lsetup)return
      if(lpending .or. nhreqs/=0)call doerror(6,'ERROR: halo exchange of the moments finalized '// &
       'with MPI requests pending')
      if(myrank==0 .and. lpoison_before)then
         write(6,'(a,i0,a)')'C++ CUDA backend: halo poisoning before the exchange: ',npoison_before, &
          ' exchanges, every node of the first halo layer written by each (rank 0)'
      endif
      if(myrank==0 .and. lpoison_after)then
         write(6,'(a,i0,a)')'C++ CUDA backend: halo poisoning after the exchange: ',npoison_after, &
          ' exchanges followed by the poisoning of the corners, the deeper halo tiles and the buffers'
      endif
      istat=lbfast_halo_destroy(hb)
      if(istat/=0)call fail_status('lbfast_halo_destroy',istat)
      hb=0
      lsetup=.false.

   end subroutine halo_hfields_finalize

   ! exchange_hfields_sendrecv of the integrator; field: lbfast_field_hfields_flip or _flop
   subroutine halo_hfields_sendrecv(field)

      integer(c_int), intent(in) :: field

      if(.not. lsetup)call doerror(6,'ERROR: halo exchange of the moments used before halo_hfields_setup')
      if(lpoison_before)call poison_before(field)
      if(ipath==path_openacc)then
         call openacc_path(1,field)
      else
         call backend_sendrecv(field)
      endif

   end subroutine halo_hfields_sendrecv

   ! exchange_hfields_intpbc of the integrator
   subroutine halo_hfields_intpbc(field)

      integer(c_int), intent(in) :: field

      if(.not. lsetup)call doerror(6,'ERROR: halo exchange of the moments used before halo_hfields_setup')
      if(lserial)return
      call do_periodic(field,ipath)

   end subroutine halo_hfields_intpbc

   ! exchange_hfields_wait of the integrator
   subroutine halo_hfields_wait(field)

      integer(c_int), intent(in) :: field

      if(.not. lsetup)call doerror(6,'ERROR: halo exchange of the moments used before halo_hfields_setup')
      if(ipath==path_openacc)then
         call openacc_path(3,field)
      else
         call backend_wait(field)
      endif
      if(lserial)call do_periodic(field,ipath)
      if(lpoison_before)call check_poison_before(field)
      if(lpoison_after)call poison_after(field)

   end subroutine halo_hfields_wait

   ! OpenACC path: the routines of mpi_module.f90 on the host array of field, which the transitional
   ! mapping of backend_fields_module.f90 associates with the device allocation of the context.
   ! op: 1 sendrecv, 2 intpbc, 3 wait
   subroutine openacc_path(op,field)

      integer, intent(in) :: op
      integer(c_int), intent(in) :: field

      select case(field)
      case(lbfast_field_hfields_flip)
         select case(op)
         case(1)
            call exchange_hfields_sendrecv(hfields_flip)
         case(2)
            call exchange_hfields_intpbc(hfields_flip)
         case(3)
            call exchange_hfields_wait(hfields_flip)
         end select
      case(lbfast_field_hfields_flop)
         select case(op)
         case(1)
            call exchange_hfields_sendrecv(hfields_flop)
         case(2)
            call exchange_hfields_intpbc(hfields_flop)
         case(3)
            call exchange_hfields_wait(hfields_flop)
         end select
      case default
         call doerror(6,'ERROR: halo exchange of a field that is not a buffer of the moments')
      end select

   end subroutine openacc_path

   ! Backend path, as exchange_hfields_sendrecv: pack every send direction, wait until the send
   ! buffer is complete, then post MPI_Isend and MPI_Irecv for l = 1..26 on the backend segments.
   ! Each segment is passed to MPI as a contiguous Fortran pointer of b_num_extr(l) elements at its
   ! device address (c_f_pointer): the address itself reaches MPI, never the c_ptr variable, and
   ! the host never reads or writes these elements.
   subroutine backend_sendrecv(field)

      integer(c_int), intent(in) :: field
      real(kind=strdb), pointer, contiguous :: seg(:)
      integer :: l,ll,mm,ierr
      integer(c_int) :: istat

      ! the buffers of the previous exchange are reused only after its MPI_Waitall
      if(lpending)call doerror(6,'ERROR: halo exchange of the moments started again before '// &
       'MPI_Waitall completed the previous one')
#ifdef MPI
      if(nsend>0)then
         istat=lbfast_halo_pack_field(hb,field)
         if(istat/=0)call fail_status('lbfast_halo_pack_field',istat)
         istat=lbfast_halo_send_ready(hb)
         if(istat/=0)call fail_status('lbfast_halo_send_ready',istat)
      endif
      mm=0
      do l=1,nlinksmpi
         ll=(l+1)/2
         if(lsend_dir(l))then
            mm=mm+1
            call c_f_pointer(send_seg(l),seg,[b_num_extr(l)])
            call mpi_isend(seg,1,b_datampi(ll),send_dir(l),b_mpitag(l),lbecomm,hreqs(mm),ierr)
         endif
         if(lrecv_dir(l))then
            mm=mm+1
            call c_f_pointer(recv_seg(l),seg,[b_num_extr(l)])
            call mpi_irecv(seg,1,b_datampi(ll),recv_dir(l),b_mpitag(l),lbecomm,hreqs(mm),ierr)
         endif
      enddo
      nhreqs=mm
#endif
      lpending=.true.

   end subroutine backend_sendrecv

   ! Backend path, as exchange_hfields_wait: complete the requests, then unpack every receive
   ! direction and wait for it. The OpenACC waits around MPI_Waitall are those of
   ! exchange_hfields_wait (no asynchronous OpenACC work exists: they are kept, not needed).
   subroutine backend_wait(field)

      integer(c_int), intent(in) :: field
      integer :: ierr
      integer(c_int) :: istat

      if(.not. lpending)call doerror(6,'ERROR: completion of a halo exchange of the moments '// &
       'that was not started')
#ifdef MPI
      ! a status array, as exchange_hfields_wait passes, rather than MPI_STATUSES_IGNORE: under the
      ! MPI trace of Nsight Systems 2024.1 (nsys -t mpi) a Fortran MPI_Waitall with
      ! MPI_STATUSES_IGNORE corrupts memory of the run (the next launch of the fused kernel fails
      ! with invalid arguments), most likely because the trace wrapper writes the statuses into the
      ! sentinel
      !$acc wait
      call mpi_waitall(nhreqs,hreqs,hstatus,ierr)
      !$acc wait
      if(ierr/=MPI_SUCCESS)call doerror(6,'ERROR in the halo exchange of the moments (MPI_Waitall)')
      nhreqs=0
      lpending=.false.
      if(nrecv>0)then
         istat=lbfast_halo_unpack_field(hb,field)
         if(istat/=0)call fail_status('lbfast_halo_unpack_field',istat)
         istat=lbfast_halo_synchronize(hb)
         if(istat/=0)call fail_status('lbfast_halo_synchronize (unpack)',istat)
      endif
#else
      lpending=.false.
#endif

   end subroutine backend_wait

   ! Periodic copies of the directions whose partner is this rank, on path p
   subroutine do_periodic(field,p)

      integer(c_int), intent(in) :: field
      integer, intent(in) :: p
      integer(c_int) :: istat

      if(p==path_openacc)then
         call openacc_path(2,field)
      elseif(nperiodic>0)then
         istat=lbfast_halo_periodic_field(hb,field)
         if(istat/=0)call fail_status('lbfast_halo_periodic_field',istat)
         istat=lbfast_halo_synchronize(hb)
         if(istat/=0)call fail_status('lbfast_halo_synchronize (periodic)',istat)
      endif

   end subroutine do_periodic

   ! ------------------------------------------------------------------------- diagnostics

   ! Poisoning before the exchange: NaN in the first halo layer of the field and, on the backend
   ! path, in the receive buffer (before MPI_Irecv is posted)
   subroutine poison_before(field)

      integer(c_int), intent(in) :: field
      integer(c_int) :: istat

      istat=lbfast_halo_poison_field(hb,field,lbfast_halo_region_layer,bits_before)
      if(istat==0 .and. ipath==path_backend .and. nrecv>0) &
       istat=lbfast_halo_poison_field(hb,field,lbfast_halo_region_recvbuf,bits_before)
      if(istat/=0)call fail_status('lbfast_halo_poison_field (before)',istat)

   end subroutine poison_before

   ! After the exchange with poisoning before: no component of the first halo layer may still hold
   ! the pattern
   subroutine check_poison_before(field)

      integer(c_int), intent(in) :: field
      integer(c_int) :: istat
      integer(c_int64_t) :: cnt
      character(len=300) :: msg

      istat=lbfast_halo_count_field(hb,field,lbfast_halo_region_layer,bits_before,cnt)
      if(istat/=0)call fail_status('lbfast_halo_count_field',istat)
      if(cnt/=0)then
         write(msg,'(a,i0,a,i0,a,i0,a)')'ERROR: halo poisoning before the exchange: rank ',myrank, &
          ', step ',step,': ',cnt,' components of the first halo layer not written by the exchange'
         call doerror(6,trim(msg))
      endif
      npoison_before=npoison_before+1

   end subroutine check_poison_before

   ! Poisoning after the exchange: the corner nodes of the first halo layer, the halo-tile nodes
   ! beyond it and, on the backend path, the two buffers (their contents have been used)
   subroutine poison_after(field)

      integer(c_int), intent(in) :: field
      integer(c_int) :: istat

      istat=lbfast_halo_poison_field(hb,field,lbfast_halo_region_corners,bits_after)
      if(istat==0)istat=lbfast_halo_poison_field(hb,field,lbfast_halo_region_deep,bits_after)
      if(istat==0 .and. ipath==path_backend .and. nrecv>0) &
       istat=lbfast_halo_poison_field(hb,field,lbfast_halo_region_recvbuf,bits_after)
      if(istat==0 .and. ipath==path_backend .and. nsend>0) &
       istat=lbfast_halo_poison_field(hb,field,lbfast_halo_region_sendbuf,bits_after)
      if(istat/=0)call fail_status('lbfast_halo_poison_field (after)',istat)
      npoison_after=npoison_after+1

   end subroutine poison_after

   ! Halo probe (LBFAST_CUDA_CPP_HALO_PROBE=1) on one of the moment buffers (field); see the module
   ! header. name labels the buffer in the output. The probe values reach the GPU and come back
   ! through diagnostic transfers of the context. A failure on any rank stops the run.
   subroutine halo_hfields_probe(field,name)

      integer(c_int), intent(in) :: field
      character(len=*), intent(in) :: name
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hhost,hdev,hfirst,hw
      integer(c_int64_t) :: nbad(3),ntot(3),nbad_dir(26),ndiff,nbadall,nbadsum
      integer :: p,l,ierr
      character(len=400) :: msg

      if(.not. lprobe)return
      ! the host array as it is and the state on the GPU, both restored at the end
      call get_host(field,hhost)
      call fields_download(field,lbfast_transfer_diagnostic)
      call get_host(field,hdev)
      nbadall=0
      do p=1,2
         hw=hhost
         call probe_fill(hw)
         call set_host(field,hw)
         call fields_upload(field,lbfast_transfer_diagnostic)
         if(p==path_backend)then
            call backend_sendrecv(field)
            call do_periodic(field,path_backend)
            call backend_wait(field)
         else
            call openacc_path(1,field)
            call openacc_path(2,field)
            call openacc_path(3,field)
         endif
         call fields_download(field,lbfast_transfer_diagnostic)
         call get_host(field,hw)
         call probe_check(hw,nbad,ntot,nbad_dir)
         if(p==1)then
            hfirst=hw
            ndiff=0
         else
            ndiff=count(hfirst/=hw)
         endif
         write(msg,'(a,i0,4a,3(a,i0,a,i0),a,i0,2a)')'halo probe rank ',myrank,' ',name,' path ', &
          trim(path_name(p)),': interior ',nbad(1),' bad of ',ntot(1),', first halo layer ',nbad(2), &
          ' bad of ',ntot(2),', deeper halo tiles ',nbad(3),' bad of ',ntot(3), &
          ', differences with the backend path ',ndiff,': ',trim(merge('PASS','FAIL', &
          sum(nbad)==0 .and. ndiff==0))
         write(6,'(a)')trim(msg)
         if(nbad(2)>0)then
            do l=1,nlinksmpi
               if(nbad_dir(l)>0)write(6,'(a,i0,a,i0,a,3i3,a,i0)')'halo probe rank ',myrank, &
                ' direction ',l,' (',exmpi(l),eympi(l),ezmpi(l),'): bad components ',nbad_dir(l)
            enddo
         endif
         nbadall=nbadall+sum(nbad)+ndiff
      enddo
      call flush(6)
      ! restore the state of the run: device copy, then host copy
      call set_host(field,hdev)
      call fields_upload(field,lbfast_transfer_diagnostic)
      call set_host(field,hhost)
      deallocate(hhost,hdev,hfirst,hw)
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

   end subroutine halo_hfields_probe

   ! a = the host array of the moment buffer field
   subroutine get_host(field,a)
      integer(c_int), intent(in) :: field
      real(kind=strdb), allocatable, dimension(:,:,:,:,:), intent(inout) :: a
      select case(field)
      case(lbfast_field_hfields_flip)
         a=hfields_flip
      case(lbfast_field_hfields_flop)
         a=hfields_flop
      case default
         call doerror(6,'ERROR: halo probe of a field that is not a buffer of the moments')
      end select
   end subroutine get_host

   ! the host array of the moment buffer field = a
   subroutine set_host(field,a)
      integer(c_int), intent(in) :: field
      real(kind=strdb), allocatable, dimension(:,:,:,:,:), intent(in) :: a
      select case(field)
      case(lbfast_field_hfields_flip)
         hfields_flip=a
      case(lbfast_field_hfields_flop)
         hfields_flop=a
      case default
         call doerror(6,'ERROR: halo probe of a field that is not a buffer of the moments')
      end select
   end subroutine set_host

   ! Probe code of component c at the global node of linear index g: a finite normal number
   ! (exponent bits c+100, mantissa g modulo 2**23)
   pure function probe_code(c,g) result(code)
      integer, intent(in) :: c
      integer(c_int64_t), intent(in) :: g
      integer(c_int32_t) :: code
      code=int(ishft(c+100,23),c_int32_t)+int(modulo(g,8388608_c_int64_t),c_int32_t)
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

   ! Interior: the codes of the global node; every other node of the array: the sentinel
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
                     do c=1,nhfields
                        hf(ii,jj,kk,c,myb)=transfer(probe_code(c,g),1.0_strdb)
                     enddo
                  else
                     do c=1,nhfields
                        hf(ii,jj,kk,c,myb)=transfer(bits_sentinel,1.0_strdb)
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
      integer(c_int32_t) :: expected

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
                  do c=1,nhfields
                     if(cls==3)then
                        expected=bits_sentinel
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

   ! Stops the run with the text of a backend status; release: a failure of halo_hfields_setup
   ! after lbfast_halo_create, the exchange is released first (its text is taken before)
   subroutine fail_status(what,status,release)
      character(len=*), intent(in) :: what
      integer(c_int), intent(in) :: status
      logical, intent(in), optional :: release
      character(len=400) :: text
      character(len=600) :: msg
      integer(c_int) :: ierr
      ierr=lbfast_backend_status_text(status,text,int(len(text),c_int))
      write(msg,'(a,i0,4a)')'ERROR: rank ',myrank,': ',what,' failed: ',trim(text)
      if(present(release))then
         if(release)call setup_release()
      endif
      call doerror(6,trim(msg))
   end subroutine fail_status

   ! Releases the exchange during a failed halo_hfields_setup (no MPI request has been posted)
   subroutine setup_release()
      integer(c_int) :: istat
      if(hb/=0)istat=lbfast_halo_destroy(hb)
      hb=0
   end subroutine setup_release
#endif

end module backend_halo
