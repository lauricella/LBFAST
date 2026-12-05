#include "defines.h"
!------------------------------------------------------------------------------------------------
! Device fields of the C++ backend (LBFAST_BACKEND=cuda_cpp, docs/CUDA_CPP_BACKEND.md, "Device
! fields"). Without LBFAST_CUDA_CPP (the default build, cuda_fortran) the module is empty and the
! OpenACC data region of the integrator holds the fields.
!
! Ownership. A backend context (backends/lbfast_backend.h, "Context and device fields") is the only
! owner of the device allocations of the fields: the two buffers of the moments hfields_flip and
! hfields_flop, isfluid, forces and, with output, the output arrays rhoprint and velprint (computed
! on the GPU by fields_print, copy_print). Fortran keeps the host arrays (vars_module.f90), which are the
! data of the initialization, of the input and output and of the restart; they leave the OpenACC
! data region of the integrator. Data move only through whole-field transfers by field identifier
! (lbfast_field_*, the same values in C and Fortran, compared at the setup), each counted by the
! context per field, direction and kind (productive or diagnostic).
!
! Life cycle (integrator_module.f90):
!   fields_setup      before the OpenACC data region, after the initial condition, the isfluid
!                     halo and the allocation of the output arrays: creates the context on the
!                     rank's GPU, allocates the fields (forces zero-filled: FUSED_MOMENTS never
!                     writes it), uploads hfields_flip, hfields_flop and isfluid (the bytes the data
!                     region used to copy in), and maps them into OpenACC (below);
!   fields_loop_mark  at the start and at the end of the time loop: the transfers between the two
!                     marks are the transfers of the time steps (report below);
!   fields_finalize   after halo_hfields_finalize (the halo exchange created from the context is
!                     destroyed first) and before the end of the data region: unmaps the fields,
!                     destroys the context, which frees every device allocation once. Nothing is
!                     copied back to the host at the end of the run.
!
! Transitional mapping into OpenACC (until the OpenACC operations on the fields are ported). Each
! field is associated with its backend allocation through acc_map_data, so that the OpenACC
! constructs that still name the host array (present, update, host_data) act on the backend memory.
! Rules: the array is not present before the mapping (checked: no concurrent OpenACC allocation),
! it appears in no data clause, enter/exit data, declare, acc_delete or acc_free; the mapped device
! address must remain the backend's (checked at the mapping and at the start of the time loop);
! acc_unmap_data, which frees nothing, comes after every OpenACC operation and before the context
! is destroyed; afterwards the array is no longer present (checked). The backend frees the memory,
! once.
!
! Scope (D3 of the plan): LBFAST_BACKEND=cuda_cpp accepts no solid node (isfluid = 0, for instance
! from isfluid.raw in a build without DOBENCHMARK): the run stops at the setup. The fused kernel
! reads forces only at such nodes; the body force fx, fy, fz is applied from its arguments.
!
! Environment variables, read once on every rank, the same on all of them (MPI_Allreduce):
!   LBFAST_CUDA_CPP_FIELDS_PROBE=0|1    layout probe at the setup: the host arrays get codes of their
!       Fortran indices (lbfast_backend.h), which the GPU checks over every element after the upload
!       and which come back unchanged by a download; field sizes, element sizes, memory type, GPU;
!       then the state is restored (diagnostic transfers)
!   LBFAST_CUDA_CPP_FIELDS_POISON=none|host|device|both
!       host: after the uploads the host arrays of the moments and of forces hold a NaN pattern,
!       which no result, output or restart may show (no host read without a download);
!       device: forces holds a NaN pattern on the GPU (no read of forces in the scope)
!   LBFAST_CUDA_CPP_FIELDS_REPORT=0|1   device memory at the setup and at the end of the loop, and
!       the transfers of every field (setup, time loop, total; productive and diagnostic)
!------------------------------------------------------------------------------------------------
module backend_fields

#ifdef LBFAST_CUDA_CPP
   use iso_c_binding
   use vars, only: nx,ny,nz,nxblock,nyblock,nzblock,strdb,isf,printdb,lprint, &
    nxskip,nyskip,nzskip,stepskip,hfields_flip,hfields_flop,isfluid,forces
   use vars, only: nhfields,nforces,rhoprint,velprint,fx,fy,fz
   use mpi_template, only: myrank,mydev,nbuff,doerror
   use backend_interface
#ifdef MPI
   use mpi
#endif

   implicit none

   private
   public :: fields_setup,fields_finalize,fields_loop_mark,fields_ctx,fields_upload,fields_download, &
    fields_print,fields_poison_host_again

   ! the context and its state
   integer(c_intptr_t), save :: ctx=0
   logical, save :: lsetup=.false.
   ! transitional mapping into OpenACC, per field
   logical, parameter :: lscaffold=.true.
   logical, save :: lmapped(lbfast_nfields)=.false.
   type(c_ptr), save :: mapped_addr(lbfast_nfields)
   ! diagnostics
   logical, save :: lprobe=.false.,lpoison_host=.false.,lpoison_device=.false.,lreport=.false.
   ! transfer counters at the start and at the end of the time loop: (counter, field, kind)
   integer(c_int64_t), save :: mark_counts(4,lbfast_nfields,0:1,2)=0
   logical, save :: lmarked(2)=.false.
   character(len=12), parameter :: field_label(lbfast_nfields)=[character(len=12) :: &
    'hfields_flip','hfields_flop','isfluid','forces','rhoprint','velprint']

   ! quiet-NaN pattern of the poisoning
   integer(c_int32_t), parameter :: bits_poison=int(z'7FC0F1E1',c_int32_t)

#ifdef _OPENACC
   ! C functions of the OpenACC runtime (NVIDIA HPC SDK), for the transitional mapping
   interface
      subroutine acc_map_data_c(host,device,bytes) bind(C,name='acc_map_data')
         import :: c_ptr,c_size_t
         type(*), dimension(*) :: host
         type(c_ptr), value :: device
         integer(c_size_t), value :: bytes
      end subroutine acc_map_data_c
      subroutine acc_unmap_data_c(host) bind(C,name='acc_unmap_data')
         type(*), dimension(*) :: host
      end subroutine acc_unmap_data_c
      function acc_is_present_c(host,bytes) bind(C,name='acc_is_present') result(present)
         import :: c_size_t,c_int
         type(*), dimension(*) :: host
         integer(c_size_t), value :: bytes
         integer(c_int) :: present
      end function acc_is_present_c
      function acc_deviceptr_c(host) bind(C,name='acc_deviceptr') result(device)
         import :: c_ptr
         type(*), dimension(*) :: host
         type(c_ptr) :: device
      end function acc_deviceptr_c
   end interface
#endif

contains

   ! The context handle (0 before fields_setup and after fields_finalize)
   function fields_ctx() result(c)
      integer(c_intptr_t) :: c
      c=ctx
   end function fields_ctx

   ! Creates the context and the fields, uploads the host state; stream: the stream of the
   ! context (stream mode 0: the caller's stream)
   subroutine fields_setup(stream)

      integer(c_intptr_t), intent(in) :: stream
      type(lbfast_ctx_desc) :: desc
      integer(c_int) :: istat,ids(lbfast_nfields)
      integer :: codes(3),cmin(3),cmax(3),n,ierr
      integer(c_int64_t) :: nsolid,nsolid_all
      character(len=29), parameter :: names(3)=[character(len=29) :: 'LBFAST_CUDA_CPP_FIELDS_PROBE', &
       'LBFAST_CUDA_CPP_FIELDS_POISON','LBFAST_CUDA_CPP_FIELDS_REPORT']
      character(len=300) :: msg

      if(lsetup)call doerror(6,'ERROR: fields_setup called twice')
      ! the same settings on every rank: the diagnostics contain collective operations
      codes(1)=env_choice(names(1),[character(len=8) :: '0','1'])
      codes(2)=env_choice(names(2),[character(len=8) :: 'none','host','device','both'])
      codes(3)=env_choice(names(3),[character(len=8) :: '0','1'])
#ifdef MPI
      call MPI_Allreduce(codes,cmin,3,MPI_INTEGER,MPI_MIN,MPI_COMM_WORLD,ierr)
      call MPI_Allreduce(codes,cmax,3,MPI_INTEGER,MPI_MAX,MPI_COMM_WORLD,ierr)
#else
      cmin=codes
      cmax=codes
#endif
      do n=1,3
         if(cmin(n)<=0)then
            write(msg,'(3a)')'ERROR: invalid value of ',trim(names(n)), &
             ' on at least one rank (docs/CUDA_CPP_BACKEND.md lists the accepted values)'
            call doerror(6,trim(msg))
         endif
         if(cmin(n)/=cmax(n))then
            write(msg,'(3a)')'ERROR: ',trim(names(n)),' differs between the MPI ranks; set the same '// &
             'value on every rank'
            call doerror(6,trim(msg))
         endif
      enddo
      lprobe=(codes(1)==2)
      lpoison_host=(codes(2)==2 .or. codes(2)==4)
      lpoison_device=(codes(2)==3 .or. codes(2)==4)
      lreport=(codes(3)==2)

      ! scope: no solid node (the interior of every rank; the halo holds copies of interiors)
      nsolid=count(isfluid(1:nx,1:ny,1:nz)==0,kind=c_int64_t)
#ifdef MPI
      call MPI_Allreduce(nsolid,nsolid_all,1,MPI_INTEGER8,MPI_SUM,MPI_COMM_WORLD,ierr)
#else
      nsolid_all=nsolid
#endif
      if(nsolid_all>0)then
         write(msg,'(a,i0,a)')'ERROR: LBFAST_BACKEND=cuda_cpp supports no solid node (isfluid = 0); ', &
          nsolid_all,' found (for instance in isfluid.raw): use the default backend'
         call doerror(6,trim(msg))
      endif

      ! the identifiers of the C interface are those of backend_interface_module.f90
      istat=lbfast_field_id_table(lbfast_nfields,ids)
      if(istat/=0)call fail_status('lbfast_field_id_table',istat)
      if(any(ids/=[lbfast_field_hfields_flip,lbfast_field_hfields_flop,lbfast_field_isfluid, &
       lbfast_field_forces,lbfast_field_rhoprint,lbfast_field_velprint]))call doerror(6, &
       'ERROR: the field identifiers of the C++ backend differ from those of backend_interface_module.f90')

      desc%struct_bytes=int(c_sizeof(desc),c_int)
      desc%device=mydev
      desc%nx=nx
      desc%ny=ny
      desc%nz=nz
      desc%nbuff=nbuff
      desc%nxblock=nxblock
      desc%nyblock=nyblock
      desc%nzblock=nzblock
      desc%nhfields=nhfields
      desc%nforces=nforces
      desc%elem_bytes=int(storage_size(hfields_flip)/8,c_int)
      desc%isf_bytes=int(storage_size(isfluid)/8,c_int)
      desc%print_bytes=int(storage_size(1.0_printdb)/8,c_int)
      desc%nxskip=0
      desc%nyskip=0
      desc%nzskip=0
      if(lprint)then
         desc%nxskip=nxskip
         desc%nyskip=nyskip
         desc%nzskip=nzskip
      endif
      desc%stepskip=stepskip
      desc%stream_mode=0
      desc%stream=stream
      istat=lbfast_ctx_create(desc,ctx)
      if(istat/=0)call fail_status('lbfast_ctx_create',istat)

      ! allocations: forces zero-filled (NaN with the device poisoning), the others are uploaded
      call alloc(lbfast_field_hfields_flip,0_c_int)
      call alloc(lbfast_field_hfields_flop,0_c_int)
      call alloc(lbfast_field_isfluid,0_c_int)
      if(lpoison_device)then
         istat=lbfast_field_alloc(ctx,lbfast_field_forces,2_c_int,bits_poison)
      else
         istat=lbfast_field_alloc(ctx,lbfast_field_forces,1_c_int,0_c_int32_t)
      endif
      if(istat/=0)call fail_status('lbfast_field_alloc (forces)',istat,release=.true.)
      ! the output arrays (with output): written on the GPU by the output kernel, then downloaded
      if(lprint)then
         call alloc(lbfast_field_rhoprint,1_c_int)
         call alloc(lbfast_field_velprint,1_c_int)
      endif

      if(lprobe)call layout_probe()

      call fields_upload(lbfast_field_hfields_flip,lbfast_transfer_productive)
      call fields_upload(lbfast_field_hfields_flop,lbfast_transfer_productive)
      call fields_upload(lbfast_field_isfluid,lbfast_transfer_productive)

      if(lscaffold)then
         call map(lbfast_field_hfields_flip)
         call map(lbfast_field_hfields_flop)
         call map(lbfast_field_isfluid)
         call map(lbfast_field_forces)
      endif

      ! host poisoning: from here on the host arrays of the moments and of forces must not be read
      ! before a download
      if(lpoison_host)then
         hfields_flip=transfer(bits_poison,1.0_strdb)
         hfields_flop=transfer(bits_poison,1.0_strdb)
         forces=transfer(bits_poison,1.0_strdb)
      endif
      lsetup=.true.

      if(myrank==0)then
         write(6,'(a,l1,a)')'C++ CUDA backend: device fields owned by the backend context (hfields_flip, '// &
          'hfields_flop, isfluid, forces zero-filled); transitional mapping into OpenACC: ',lscaffold
         if(lprobe .or. lpoison_host .or. lpoison_device .or. lreport)then
            write(6,'(a,l1,a,l1,a,l1,a,l1)')'C++ CUDA backend: fields diagnostics: probe ',lprobe, &
             ', poisoning of the host arrays ',lpoison_host,', poisoning of forces on the GPU ', &
             lpoison_device,', report ',lreport
         endif
         call flush(6)
      endif
      if(lreport)call report_memory('after the setup')

   end subroutine fields_setup

   ! With LBFAST_CUDA_CPP_FIELDS_POISON=host or both: the host arrays of the moments and of forces
   ! poisoned again (after a probe that downloaded them)
   subroutine fields_poison_host_again()
      if(.not. lpoison_host)return
      hfields_flip=transfer(bits_poison,1.0_strdb)
      hfields_flop=transfer(bits_poison,1.0_strdb)
      forces=transfer(bits_poison,1.0_strdb)
   end subroutine fields_poison_host_again

   ! Allocation of a field (fill mode 0: an upload follows), released on failure
   subroutine alloc(field,fill)
      integer(c_int), intent(in) :: field,fill
      integer(c_int) :: istat
      istat=lbfast_field_alloc(ctx,field,fill,0_c_int32_t)
      if(istat/=0)call fail_status('lbfast_field_alloc ('//trim(field_label(field))//')',istat,release=.true.)
   end subroutine alloc

   ! Whole-field upload of the host array of field
   subroutine fields_upload(field,kind)
      integer(c_int), intent(in) :: field,kind
      integer(c_int) :: istat
      select case(field)
      case(lbfast_field_hfields_flip)
         istat=lbfast_field_upload(ctx,field,hfields_flip,nbytes_r(size(hfields_flip,kind=c_int64_t)), &
          int(storage_size(hfields_flip)/8,c_int),kind)
      case(lbfast_field_hfields_flop)
         istat=lbfast_field_upload(ctx,field,hfields_flop,nbytes_r(size(hfields_flop,kind=c_int64_t)), &
          int(storage_size(hfields_flop)/8,c_int),kind)
      case(lbfast_field_isfluid)
         istat=lbfast_field_upload(ctx,field,isfluid,size(isfluid,kind=c_int64_t)*(storage_size(isfluid)/8), &
          int(storage_size(isfluid)/8,c_int),kind)
      case(lbfast_field_forces)
         istat=lbfast_field_upload(ctx,field,forces,nbytes_r(size(forces,kind=c_int64_t)), &
          int(storage_size(forces)/8,c_int),kind)
      case(lbfast_field_rhoprint)
         istat=lbfast_field_upload(ctx,field,rhoprint,nbytes_p(size(rhoprint,kind=c_int64_t)), &
          int(storage_size(rhoprint)/8,c_int),kind)
      case(lbfast_field_velprint)
         istat=lbfast_field_upload(ctx,field,velprint,nbytes_p(size(velprint,kind=c_int64_t)), &
          int(storage_size(velprint)/8,c_int),kind)
      case default
         call doerror(6,'ERROR: fields_upload of a field without a host array')
      end select
      if(istat/=0)call fail_status('lbfast_field_upload ('//trim(field_label(field))//')',istat)
   end subroutine fields_upload

   ! Whole-field download into the host array of field
   subroutine fields_download(field,kind)
      integer(c_int), intent(in) :: field,kind
      integer(c_int) :: istat
      select case(field)
      case(lbfast_field_hfields_flip)
         istat=lbfast_field_download(ctx,field,hfields_flip,nbytes_r(size(hfields_flip,kind=c_int64_t)), &
          int(storage_size(hfields_flip)/8,c_int),kind)
      case(lbfast_field_hfields_flop)
         istat=lbfast_field_download(ctx,field,hfields_flop,nbytes_r(size(hfields_flop,kind=c_int64_t)), &
          int(storage_size(hfields_flop)/8,c_int),kind)
      case(lbfast_field_isfluid)
         istat=lbfast_field_download(ctx,field,isfluid,size(isfluid,kind=c_int64_t)*(storage_size(isfluid)/8), &
          int(storage_size(isfluid)/8,c_int),kind)
      case(lbfast_field_forces)
         istat=lbfast_field_download(ctx,field,forces,nbytes_r(size(forces,kind=c_int64_t)), &
          int(storage_size(forces)/8,c_int),kind)
      case(lbfast_field_rhoprint)
         istat=lbfast_field_download(ctx,field,rhoprint,nbytes_p(size(rhoprint,kind=c_int64_t)), &
          int(storage_size(rhoprint)/8,c_int),kind)
      case(lbfast_field_velprint)
         istat=lbfast_field_download(ctx,field,velprint,nbytes_p(size(velprint,kind=c_int64_t)), &
          int(storage_size(velprint)/8,c_int),kind)
      case default
         call doerror(6,'ERROR: fields_download of a field without a host array')
      end select
      if(istat/=0)call fail_status('lbfast_field_download ('//trim(field_label(field))//')',istat)
   end subroutine fields_download

   ! Bytes of n storage reals
   pure function nbytes_r(n) result(b)
      integer(c_int64_t), intent(in) :: n
      integer(c_int64_t) :: b
      b=n*int(storage_size(1.0_strdb)/8,c_int64_t)
   end function nbytes_r

   ! Bytes of n output reals
   pure function nbytes_p(n) result(b)
      integer(c_int64_t), intent(in) :: n
      integer(c_int64_t) :: b
      b=n*int(storage_size(1.0_printdb)/8,c_int64_t)
   end function nbytes_p

   ! copy_print of print_module.f90: the output arrays rhoprint and velprint from the buffer of the
   ! moments field (an identifier), computed on the GPU and downloaded (productive transfers); lupd:
   ! the velocity after the moment update at the fluid nodes (lprint_moments_update)
   subroutine fields_print(field,lupd)
      integer, intent(in) :: field
      logical, intent(in) :: lupd
      integer(c_int) :: istat
      if(.not. lsetup)call doerror(6,'ERROR: fields_print before fields_setup')
      istat=lbfast_print_moments(ctx,int(field,c_int),merge(1_c_int,0_c_int,lupd),real(fx,c_float), &
       real(fy,c_float),real(fz,c_float),rhoprint,nbytes_p(size(rhoprint,kind=c_int64_t)),velprint, &
       nbytes_p(size(velprint,kind=c_int64_t)))
      if(istat/=0)call fail_status('lbfast_print_moments',istat)
   end subroutine fields_print

   ! Transitional mapping of a field into OpenACC (see the module header)
   subroutine map(field)
      integer(c_int), intent(in) :: field
#ifdef _OPENACC
      type(c_ptr) :: dev,seen
      integer(c_int) :: istat,elem,mtype,mdev
      integer(c_int64_t) :: bytes
      istat=lbfast_field_device_address(ctx,field,dev)
      if(istat==0)istat=lbfast_field_info(ctx,field,bytes,elem,mtype,mdev)
      if(istat/=0)call fail_status('lbfast_field_device_address',istat,release=.true.)
      select case(field)
      case(lbfast_field_hfields_flip)
         if(acc_is_present_c(hfields_flip,int(bytes,c_size_t))/=0)call map_fail(field,'already present')
         call acc_map_data_c(hfields_flip,dev,int(bytes,c_size_t))
         seen=acc_deviceptr_c(hfields_flip)
      case(lbfast_field_hfields_flop)
         if(acc_is_present_c(hfields_flop,int(bytes,c_size_t))/=0)call map_fail(field,'already present')
         call acc_map_data_c(hfields_flop,dev,int(bytes,c_size_t))
         seen=acc_deviceptr_c(hfields_flop)
      case(lbfast_field_isfluid)
         if(acc_is_present_c(isfluid,int(bytes,c_size_t))/=0)call map_fail(field,'already present')
         call acc_map_data_c(isfluid,dev,int(bytes,c_size_t))
         seen=acc_deviceptr_c(isfluid)
      case(lbfast_field_forces)
         if(acc_is_present_c(forces,int(bytes,c_size_t))/=0)call map_fail(field,'already present')
         call acc_map_data_c(forces,dev,int(bytes,c_size_t))
         seen=acc_deviceptr_c(forces)
      end select
      lmapped(field)=.true.
      mapped_addr(field)=dev
      if(.not. c_associated(seen,dev))call map_fail(field,'mapped to another device address')
#endif
   end subroutine map

   ! The mapped device address of every mapped field is still the backend's (called inside the
   ! data region of the integrator: the region created no copy of its own)
   subroutine check_mapping(where)
      character(len=*), intent(in) :: where
#ifdef _OPENACC
      type(c_ptr) :: seen
      integer(c_int) :: f
      do f=1,lbfast_nfields
         if(.not. lmapped(f))cycle
         select case(f)
         case(lbfast_field_hfields_flip)
            seen=acc_deviceptr_c(hfields_flip)
         case(lbfast_field_hfields_flop)
            seen=acc_deviceptr_c(hfields_flop)
         case(lbfast_field_isfluid)
            seen=acc_deviceptr_c(isfluid)
         case(lbfast_field_forces)
            seen=acc_deviceptr_c(forces)
         end select
         if(.not. c_associated(seen,mapped_addr(f)))call map_fail(f,'no longer mapped to the backend '// &
          'allocation '//where)
      enddo
#endif
   end subroutine check_mapping

   ! Removes the mapping of every mapped field; afterwards none is present
   subroutine unmap_all()
#ifdef _OPENACC
      integer(c_int) :: f,istat,elem,mtype,mdev
      integer(c_int64_t) :: bytes
      integer(c_int) :: present
      do f=lbfast_nfields,1,-1
         if(.not. lmapped(f))cycle
         istat=lbfast_field_info(ctx,f,bytes,elem,mtype,mdev)
         select case(f)
         case(lbfast_field_hfields_flip)
            call acc_unmap_data_c(hfields_flip)
            present=acc_is_present_c(hfields_flip,int(bytes,c_size_t))
         case(lbfast_field_hfields_flop)
            call acc_unmap_data_c(hfields_flop)
            present=acc_is_present_c(hfields_flop,int(bytes,c_size_t))
         case(lbfast_field_isfluid)
            call acc_unmap_data_c(isfluid)
            present=acc_is_present_c(isfluid,int(bytes,c_size_t))
         case(lbfast_field_forces)
            call acc_unmap_data_c(forces)
            present=acc_is_present_c(forces,int(bytes,c_size_t))
         case default
            present=0
         end select
         lmapped(f)=.false.
         if(present/=0)call map_fail(f,'still present after acc_unmap_data')
      enddo
#endif
   end subroutine unmap_all

   subroutine map_fail(field,what)
      integer(c_int), intent(in) :: field
      character(len=*), intent(in) :: what
      character(len=300) :: msg
      write(msg,'(a,i0,5a)')'ERROR: rank ',myrank,': transitional OpenACC mapping of ', &
       trim(field_label(field)),': ',what,' (backend_fields_module.f90)'
      call doerror(6,trim(msg))
   end subroutine map_fail

   ! Marks the start (1) and the end (2) of the time loop: transfer counters and, with the report,
   ! the device memory during the run
   subroutine fields_loop_mark(which)
      integer, intent(in) :: which
      integer(c_int) :: f,k,istat
      if(.not. lsetup)return
      do f=1,lbfast_nfields
         do k=0,1
            istat=lbfast_field_transfers(ctx,f,k,mark_counts(:,f,k,which))
            if(istat/=0)call fail_status('lbfast_field_transfers',istat)
         enddo
      enddo
      lmarked(which)=.true.
      if(lscaffold .and. which==1)call check_mapping('at the start of the time loop')
      if(lreport .and. which==2)call report_memory('at the end of the time loop')
   end subroutine fields_loop_mark

   ! Waits for the GPU, unmaps the fields, reports and destroys the context (which frees every
   ! device allocation); called after halo_hfields_finalize
   subroutine fields_finalize()
      integer(c_int) :: istat
      if(.not. lsetup)return
      !$acc wait
      istat=lbfast_ctx_synchronize(ctx,1_c_int)
      if(istat/=0)call fail_status('lbfast_ctx_synchronize',istat)
      call unmap_all()
      if(lreport)call report_transfers()
      istat=lbfast_ctx_destroy(ctx)
      if(istat/=0)call fail_status('lbfast_ctx_destroy',istat)
      ctx=0
      lsetup=.false.
   end subroutine fields_finalize

   ! Device memory of the fields and of the GPU, rank 0
   subroutine report_memory(when)
      character(len=*), intent(in) :: when
      integer(c_int64_t) :: fb,fr,tot
      integer(c_int) :: istat
      istat=lbfast_ctx_memory(ctx,fb,fr,tot)
      if(istat/=0)call fail_status('lbfast_ctx_memory',istat)
      if(myrank==0)then
         write(6,'(3a,f10.2,a,f10.2,a,f10.2,a)')'C++ CUDA backend: device memory ',when,': fields ', &
          real(fb,8)/2.0d0**20,' MiB, GPU in use ',real(tot-fr,8)/2.0d0**20,' MiB of ', &
          real(tot,8)/2.0d0**20,' MiB (rank 0)'
         call flush(6)
      endif
   end subroutine report_memory

   ! Transfers per field and kind (rank 0): from the setup to the start of the loop, in the loop
   ! (between the marks), after the loop; counts and MiB
   subroutine report_transfers()
      integer(c_int64_t) :: now(4),a(4),b(4),c(4)
      integer(c_int) :: f,k,istat
      character(len=10), parameter :: kname(0:1)=['productive','diagnostic']
      if(myrank/=0)return
      do f=1,lbfast_nfields
         do k=0,1
            istat=lbfast_field_transfers(ctx,f,k,now)
            if(istat/=0)cycle
            a=0
            b=0
            if(lmarked(1))a=mark_counts(:,f,k,1)
            if(lmarked(2))b=mark_counts(:,f,k,2)-a
            c=now-a-b
            if(.not. lmarked(2))c=now-a
            if(all(now==0))cycle
            write(6,'(5a,3(a,i0,a,f0.2,a,i0,a,f0.2,a))')'C++ CUDA backend: transfers of ', &
             trim(field_label(f)),' (',kname(k),'):', &
             ' setup H2D ',a(1),' (',real(a(2),8)/2.0d0**20,' MiB) D2H ',a(3),' (',real(a(4),8)/2.0d0**20,' MiB);', &
             ' time loop H2D ',b(1),' (',real(b(2),8)/2.0d0**20,' MiB) D2H ',b(3),' (',real(b(4),8)/2.0d0**20,' MiB);', &
             ' after H2D ',c(1),' (',real(c(2),8)/2.0d0**20,' MiB) D2H ',c(3),' (',real(c(4),8)/2.0d0**20,' MiB)'
         enddo
      enddo
      call flush(6)
   end subroutine report_transfers

   ! Layout probe (LBFAST_CUDA_CPP_FIELDS_PROBE=1): codes of the Fortran indices, checked on the GPU
   ! over every element after the upload and compared with a download; the host arrays are saved
   ! and restored (the uploads of the setup follow). A failure on any rank stops the run.
   subroutine layout_probe()
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: save5
      integer(kind=isf), allocatable, dimension(:,:,:) :: savei
      integer(c_int) :: f,istat,elem,mtype,mdev
      integer(c_int64_t) :: bytes,bad,bad_down,nbad,nbadall
      integer :: ierr
      character(len=300) :: msg
      nbad=0
      do f=1,lbfast_nfields
         if((f==lbfast_field_rhoprint .or. f==lbfast_field_velprint) .and. .not. lprint)cycle
         istat=lbfast_field_info(ctx,f,bytes,elem,mtype,mdev)
         if(istat/=0)call fail_status('lbfast_field_info',istat,release=.true.)
         bad=0
         bad_down=0
         select case(f)
         case(lbfast_field_hfields_flip)
            allocate(save5,source=hfields_flip)
            call codes_tiled(hfields_flip,f)
            if(bytes/=nbytes_r(size(hfields_flip,kind=c_int64_t)))bad=bad+1
         case(lbfast_field_hfields_flop)
            allocate(save5,source=hfields_flop)
            call codes_tiled(hfields_flop,f)
            if(bytes/=nbytes_r(size(hfields_flop,kind=c_int64_t)))bad=bad+1
         case(lbfast_field_isfluid)
            allocate(savei,source=isfluid)
            call codes_isf(isfluid)
            if(bytes/=size(isfluid,kind=c_int64_t))bad=bad+1
         case(lbfast_field_forces)
            allocate(save5,source=forces)
            call codes_tiled(forces,f)
            if(bytes/=nbytes_r(size(forces,kind=c_int64_t)))bad=bad+1
         case(lbfast_field_rhoprint)
            call codes_rho(rhoprint)
            if(bytes/=nbytes_p(size(rhoprint,kind=c_int64_t)))bad=bad+1
         case(lbfast_field_velprint)
            call codes_vel(velprint)
            if(bytes/=nbytes_p(size(velprint,kind=c_int64_t)))bad=bad+1
         end select
         if(mtype/=2 .or. mdev/=mydev)bad=bad+1
         call fields_upload(f,lbfast_transfer_diagnostic)
         istat=lbfast_field_check_codes(ctx,f,bad_down)
         if(istat/=0)call fail_status('lbfast_field_check_codes',istat,release=.true.)
         bad=bad+bad_down
         ! the download must bring back the codes: a second check on the host
         select case(f)
         case(lbfast_field_hfields_flip)
            hfields_flip=0
            call fields_download(f,lbfast_transfer_diagnostic)
            bad_down=count_bad_tiled(hfields_flip,f)
            hfields_flip=save5
         case(lbfast_field_hfields_flop)
            hfields_flop=0
            call fields_download(f,lbfast_transfer_diagnostic)
            bad_down=count_bad_tiled(hfields_flop,f)
            hfields_flop=save5
         case(lbfast_field_isfluid)
            isfluid=0
            call fields_download(f,lbfast_transfer_diagnostic)
            bad_down=count_bad_isf(isfluid)
            isfluid=savei
         case(lbfast_field_forces)
            forces=0
            call fields_download(f,lbfast_transfer_diagnostic)
            bad_down=count_bad_tiled(forces,f)
            forces=save5
         case(lbfast_field_rhoprint)
            rhoprint=0
            call fields_download(f,lbfast_transfer_diagnostic)
            bad_down=count_bad_rho(rhoprint)
            rhoprint=0
         case(lbfast_field_velprint)
            velprint=0
            call fields_download(f,lbfast_transfer_diagnostic)
            bad_down=count_bad_vel(velprint)
            velprint=0
         end select
         bad=bad+bad_down
         if(allocated(save5))deallocate(save5)
         if(allocated(savei))deallocate(savei)
         write(msg,'(a,i0,4a,i0,a,i0,a)')'fields probe rank ',myrank,' ',trim(field_label(f)),': ', &
          'bytes, memory type, GPU, codes on the GPU and after a download: ',bad,' bad of ', &
          bytes/max(1,elem),' elements'
         write(6,'(a)')trim(msg)
         nbad=nbad+bad
      enddo
      ! the output arrays zero again on the GPU (as at the allocation; the host arrays were zero)
      if(lprint)then
         istat=lbfast_field_fill(ctx,lbfast_field_rhoprint,0_c_int32_t)
         if(istat==0)istat=lbfast_field_fill(ctx,lbfast_field_velprint,0_c_int32_t)
         if(istat/=0)call fail_status('lbfast_field_fill',istat,release=.true.)
      endif
      ! forces again zero-filled (or poisoned) on the GPU
      if(lpoison_device)then
         istat=lbfast_field_fill(ctx,lbfast_field_forces,bits_poison)
      else
         istat=lbfast_field_fill(ctx,lbfast_field_forces,0_c_int32_t)
      endif
      if(istat/=0)call fail_status('lbfast_field_fill',istat,release=.true.)
#ifdef MPI
      call MPI_Allreduce(nbad,nbadall,1,MPI_INTEGER8,MPI_SUM,MPI_COMM_WORLD,ierr)
#else
      nbadall=nbad
#endif
      if(myrank==0)then
         write(6,'(a,i0,2a)')'fields probe: ',nbadall,' bad elements on all ranks: ', &
          trim(merge('PASS','FAIL',nbadall==0))
         call flush(6)
      endif
      if(nbadall/=0)call doerror(6,'ERROR: fields probe failed')
   end subroutine layout_probe

   ! Code of element (ii,jj,kk,c,b) of a tiled field (lbfast_backend.h)
   pure function code_tiled(f,ii,jj,kk,c,b) result(v)
      integer(c_int), intent(in) :: f
      integer, intent(in) :: ii,jj,kk,c,b
      integer(c_int32_t) :: v
      v=int((64_c_int64_t+f)*8388608_c_int64_t+modulo(int(ii,c_int64_t)+37_c_int64_t*jj+1369_c_int64_t*kk+ &
       50653_c_int64_t*c+1874161_c_int64_t*b,8388608_c_int64_t),c_int32_t)
   end function code_tiled

   subroutine codes_tiled(a,f)
      real(kind=strdb), dimension(:,:,:,:,:), intent(out) :: a
      integer(c_int), intent(in) :: f
      integer :: ii,jj,kk,c,b
      do b=1,size(a,5)
         do c=1,size(a,4)
            do kk=1,size(a,3)
               do jj=1,size(a,2)
                  do ii=1,size(a,1)
                     a(ii,jj,kk,c,b)=transfer(code_tiled(f,ii,jj,kk,c,b),1.0_strdb)
                  enddo
               enddo
            enddo
         enddo
      enddo
   end subroutine codes_tiled

   function count_bad_tiled(a,f) result(nb)
      real(kind=strdb), dimension(:,:,:,:,:), intent(in) :: a
      integer(c_int), intent(in) :: f
      integer(c_int64_t) :: nb
      integer :: ii,jj,kk,c,b
      nb=0
      do b=1,size(a,5)
         do c=1,size(a,4)
            do kk=1,size(a,3)
               do jj=1,size(a,2)
                  do ii=1,size(a,1)
                     if(transfer(a(ii,jj,kk,c,b),0_c_int32_t)/=code_tiled(f,ii,jj,kk,c,b))nb=nb+1
                  enddo
               enddo
            enddo
         enddo
      enddo
   end function count_bad_tiled

   ! rhoprint(i,j,k): 69*2**23 + modulo(i + 37*j + 1369*k, 2**23)
   pure function code_rho(i,j,k) result(v)
      integer, intent(in) :: i,j,k
      integer(c_int32_t) :: v
      v=int(69_c_int64_t*8388608_c_int64_t+modulo(int(i,c_int64_t)+37_c_int64_t*j+1369_c_int64_t*k, &
       8388608_c_int64_t),c_int32_t)
   end function code_rho

   ! velprint(c,i,j,k): 70*2**23 + modulo(c + 37*i + 1369*j + 50653*k, 2**23)
   pure function code_vel(c,i,j,k) result(v)
      integer, intent(in) :: c,i,j,k
      integer(c_int32_t) :: v
      v=int(70_c_int64_t*8388608_c_int64_t+modulo(int(c,c_int64_t)+37_c_int64_t*i+1369_c_int64_t*j+ &
       50653_c_int64_t*k,8388608_c_int64_t),c_int32_t)
   end function code_vel

   subroutine codes_rho(a)
      real(kind=printdb), dimension(:,:,:), intent(out) :: a
      integer :: i,j,k
      do k=1,size(a,3)
         do j=1,size(a,2)
            do i=1,size(a,1)
               a(i,j,k)=transfer(code_rho(i,j,k),1.0_printdb)
            enddo
         enddo
      enddo
   end subroutine codes_rho

   function count_bad_rho(a) result(nb)
      real(kind=printdb), dimension(:,:,:), intent(in) :: a
      integer(c_int64_t) :: nb
      integer :: i,j,k
      nb=0
      do k=1,size(a,3)
         do j=1,size(a,2)
            do i=1,size(a,1)
               if(transfer(a(i,j,k),0_c_int32_t)/=code_rho(i,j,k))nb=nb+1
            enddo
         enddo
      enddo
   end function count_bad_rho

   subroutine codes_vel(a)
      real(kind=printdb), dimension(:,:,:,:), intent(out) :: a
      integer :: c,i,j,k
      do k=1,size(a,4)
         do j=1,size(a,3)
            do i=1,size(a,2)
               do c=1,size(a,1)
                  a(c,i,j,k)=transfer(code_vel(c,i,j,k),1.0_printdb)
               enddo
            enddo
         enddo
      enddo
   end subroutine codes_vel

   function count_bad_vel(a) result(nb)
      real(kind=printdb), dimension(:,:,:,:), intent(in) :: a
      integer(c_int64_t) :: nb
      integer :: c,i,j,k
      nb=0
      do k=1,size(a,4)
         do j=1,size(a,3)
            do i=1,size(a,2)
               do c=1,size(a,1)
                  if(transfer(a(c,i,j,k),0_c_int32_t)/=code_vel(c,i,j,k))nb=nb+1
               enddo
            enddo
         enddo
      enddo
   end function count_bad_vel

   ! isfluid(i,j,k), i from 1-nbuff: mod(i+nbuff + 3*(j+nbuff) + 7*(k+nbuff), 200) - 100
   subroutine codes_isf(a)
      integer(kind=isf), dimension(1-nbuff:,1-nbuff:,1-nbuff:), intent(out) :: a
      integer :: i,j,k
      do k=lbound(a,3),ubound(a,3)
         do j=lbound(a,2),ubound(a,2)
            do i=lbound(a,1),ubound(a,1)
               a(i,j,k)=int(mod((i+nbuff)+3*(j+nbuff)+7*(k+nbuff),200)-100,kind=isf)
            enddo
         enddo
      enddo
   end subroutine codes_isf

   function count_bad_isf(a) result(nb)
      integer(kind=isf), dimension(1-nbuff:,1-nbuff:,1-nbuff:), intent(in) :: a
      integer(c_int64_t) :: nb
      integer :: i,j,k
      nb=0
      do k=lbound(a,3),ubound(a,3)
         do j=lbound(a,2),ubound(a,2)
            do i=lbound(a,1),ubound(a,1)
               if(a(i,j,k)/=int(mod((i+nbuff)+3*(j+nbuff)+7*(k+nbuff),200)-100,kind=isf))nb=nb+1
            enddo
         enddo
      enddo
   end function count_bad_isf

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

   ! Stops the run with the text of a backend status; release: a failure during fields_setup, the
   ! mapped fields are unmapped and the context destroyed first (its text is taken before)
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
         if(release .and. ctx/=0)then
            call unmap_all()
            ierr=lbfast_ctx_destroy(ctx)
            ctx=0
         endif
      endif
      call doerror(6,trim(msg))
   end subroutine fail_status
#endif

end module backend_fields
