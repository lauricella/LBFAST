#include "defines.h"
#ifdef LBFAST_CPP_BACKEND
#include "backends/lbfast_backend_check.h"
#endif
!------------------------------------------------------------------------------------------------
! Host side of the GPU time step of the C++ backend (LBFAST_BACKEND=cuda_cpp,
! docs/CUDA_CPP_BACKEND.md), in standard Fortran: no CUDA Fortran, no OpenACC. Without
! LBFAST_CUDA_CPP (the default build, cuda_fortran) the module is empty and lb_cuda_driver_module.f90
! provides setup_cuda and fused_LB_cuda.
!   setup_tiles       the part of setup_cuda that does not depend on the GPU language: the checks of
!                     the tile sizes, the number of array blocks (nxblock, nyblock, nzblock, nxyblock,
!                     nblocks) and the printouts of rank 0, the GPU described by the device interface
!                     of the backend (the GPU of the rank is selected in start_mpi);
!   fused_LB_backend  one step of the fused collide-and-stream kernel of the backend on the fields of
!                     its context (the C++ branch of fused_LB_cuda);
!   moments_LB_backend, moments_LB_backend_int, moments_LB_backend_ext
!                     without FUSED_MOMENTS (EXPERIMENTAL, one component: MULTIHIT), the moment kernel of the
!                     backend on the fields of its context, every interior tile or the ranges of ASYNCMPI (the C++
!                     branches of moments_LB_cuda, moments_LB_cuda_int, moments_LB_cuda_ext);
!   cuda_cpp_probe    the interface probe (LBFAST_CUDA_CPP_PROBE=1).
! The main program and the integrator import them under the names of lb_cuda_driver (setup_cuda,
! fused_lb_cuda, moments_LB_cuda, moments_LB_cuda_int, moments_LB_cuda_ext), so their calls are the same in both
! backends.
!------------------------------------------------------------------------------------------------
module backend_driver

#ifdef LBFAST_CPP_BACKEND
   use vars
   use iso_c_binding
#ifdef MPI
   use mpi
#endif
#ifdef _NVML
   use nvml_interface
#endif
   use mpi_template, only: coords,dostop,doerror,mydev,myrank,nprocs,nbuff,nbuffbvec,pbc_x,pbc_y,pbc_z
   ! C++ CUDA backend: the fused kernel is the one of backends/cuda/lbfast_fused_cuda.cu, called
   ! through the bind(C) interfaces of backend_interface_module.f90 (C prototypes in
   ! backends/lbfast_backend.h) on the device fields of the backend context (backend_fields_module.f90),
   ! named by identifier; scalars are passed by value. No device address of a field reaches the
   ! Fortran code but in the interface probe.
   use backend_interface, only: lbfast_cpp_name,lbfast_cpp_label,lbfast_cpp_runtime, &
    lbfast_backend_versions,lbfast_fused_lb_setup,lbfast_fused_lb_default_variant,lbfast_fused_lb_geometry, &
    lbfast_fused_lb_device_shared_limit,lbfast_fused_s,lbfast_fused_tp,lbfast_fused_s_grouped, &
    lbfast_fused_tp_grouped, &
    lbfast_fused_lb_last_pointers,lbfast_fused_lb_last_scalars,lbfast_fused_lb_step, &
    lbfast_backend_status_text,lbfast_ctx_synchronize,lbfast_field_info,lbfast_field_device_address, &
    lbfast_field_probe_read,lbfast_field_probe_write,lbfast_field_hfields_flip,lbfast_field_hfields_flop, &
    lbfast_field_isfluid,lbfast_field_forces,lbfast_transfer_diagnostic,lbfast_device_info, &
    lbfast_device_current,lbfast_device_query
#ifndef FUSED_MOMENTS
   use backend_interface, only: lbfast_moments_lb_step,lbfast_moments_all,lbfast_moments_int,lbfast_moments_ext
#endif
   use backend_fields, only: fields_ctx,fields_download,fields_poison_host_again

   implicit none

   private
   public :: setup_tiles,fused_LB_backend,cuda_cpp_probe
#ifndef FUSED_MOMENTS
   public :: moments_LB_backend,moments_LB_backend_int,moments_LB_backend_ext
#endif

   ! integer kind of the width of a stored real (strdb): the probe compares the bit patterns of stored
   ! values through it (transfer between equal sizes, no conversion of a value)
   integer, parameter :: swk=merge(c_int64_t,c_int32_t,strdb==8)

   ! set by cuda_cpp_probe when the environment variable LBFAST_CUDA_CPP_PROBE is 1:
   ! fused_LB_backend then also checks the addresses received by the launcher at its first call
   ! against cpp_probe_addr, the device addresses of isfluid, hfields_flip, hfields_flop and forces
   ! received by the probe, and prints the bits of the scalars the launcher received
   logical, save :: lcpp_probe=.false.
   integer(c_intptr_t), save :: cpp_probe_addr(4)=0

contains

   ! setup_tiles: as setup_cuda (lb_cuda_driver_module.f90) without its CUDA Fortran part: checks the
   ! tile sizes (nonzero, at most 1024 threads per tile, nx, ny, nz multiples of the tile sizes),
   ! computes the number of array blocks along each direction, nxblock = nx/TILE_DIMx + 2 (one halo
   ! tile on each side), and nblocks, and prints on rank 0 the description of the GPU and the same
   ! lines as setup_cuda. The GPU of the rank is the one selected in start_mpi; the launch
   ! configuration of the fused kernel is computed by the backend from the context.
   subroutine setup_tiles
      implicit none

      integer :: nxb,nyb,nzb
      logical :: ldodimGridInt,ldodimGridx,ldodimGridy
      type(lbfast_device_info) :: info
      integer(c_int) :: ierr_c,cur
      character(len=400) :: stext

      ierr_c = lbfast_device_current(cur)
      if(ierr_c==0)then
        info%struct_bytes=int(c_sizeof(info),c_int)
        ierr_c = lbfast_device_query(cur,info)
      endif
      if(ierr_c/=0)then
        ! a failure here concerns this rank only: doerror (MPI_Abort of every rank), not dostop
        ierr_c = lbfast_backend_status_text(ierr_c,stext,int(len(stext),c_int))
        call doerror(6,'ERROR: description of the GPU of the rank: '//trim(stext))
      endif

      if(myrank==0)call print_device_properties(info,6,mydev)

      if(TILE_DIMx==0 .or. TILE_DIMy==0 .or. TILE_DIMz==0 .or. TILE_DIM==0)then
        call doerror(6,'one of TILE_DIM values is zero')
      endif

      ! --- Check that the product of the TILE_DIMs does not exceed 1024 ---
      if (TILE_DIMx * TILE_DIMy * TILE_DIMz > 1024) then
        if(myrank==0) then
          write(6,*) 'ERROR: TILE_DIMx*TILE_DIMy*TILE_DIMz =',TILE_DIMx*TILE_DIMy*TILE_DIMz,' > 1024'
          write(6,*) 'Decrease at least one of the TILE_DIM values!'
        endif
        call doerror(6,'TILE_DIM product exceeds 1024')
      endif

      ! The local sizes are multiples of the tile: check_input refuses any other decomposition
      ! (O14, 2026-12), so these checks only guard the layout; doerror ends every rank with exit
      ! status 6 (they used dostop, exit status 0).
      if (mod(nx, TILE_DIMx)/= 0) then
        if(myrank==0)write(6,'(a,i4)') 'nx must be a multiple of TILE_DIMx=',TILE_DIMx
        call doerror(6)
      end if
      if (mod(ny, TILE_DIMy) /= 0) then
        if(myrank==0)write(6,'(a,i4)') 'ny must be a multiple of TILE_DIMy=',TILE_DIMy
        call doerror(6)
      end if
      if (mod(nz, TILE_DIMz) /= 0) then
        if(myrank==0)write(6,'(a,i4)') 'nz must be a multiple of TILE_DIMz=',TILE_DIMz
        call doerror(6)
      end if

      nxb = nx / TILE_DIMx
      nyb = ny / TILE_DIMy
      nzb = nz / TILE_DIMz

      ! the flags that setup_cuda prints: the grids of the interior tiles and of the x and y faces
      ! have tiles (the backend has no such grids; only the printout is kept)
      ldodimGridInt=.true.
      if(nxb-2<=0)ldodimGridInt=.false.
      if(nyb-2<=0)ldodimGridInt=.false.
      if(nzb-2<=0)ldodimGridInt=.false.
      ldodimGridy=.true.
      if(nzb-2<=0)ldodimGridy=.false.
      ldodimGridx=.true.
      if(nyb-2<=0)ldodimGridx=.false.
      if(nzb-2<=0)ldodimGridx=.false.

      !plus 2 for the halo forward and backward
      nxblock=nx/TILE_DIMx +2
      nyblock=ny/TILE_DIMy +2
      nzblock=nz/TILE_DIMz +2

      nxyblock=nxblock*nyblock
      nblocks=nxblock*nyblock*nzblock

      if(myrank==0)then
        write(6,*)'nx,ny,nz',nx,ny,nz
        write(6,*)'TILE_DIMx,TILE_DIMy,TILE_DIMz',TILE_DIMx,TILE_DIMy,TILE_DIMz
        write(6,*)'nxblock,nyblock,nzblock',nxblock,nyblock,nzblock
        write(6,*)'nblocks',nblocks
#ifdef ASYNCMPI
        write(6,*)'ldodimGridInt',ldodimGridInt
        write(6,*)'ldodimGridx',ldodimGridx
        write(6,*)'ldodimGridy',ldodimGridy
#endif
      endif

   end subroutine setup_tiles

   ! The lines of printDeviceProperties (lb_cuda_driver_module.f90) from the description of the GPU
   ! given by the backend (lbfast_device_info).
   subroutine print_device_properties(info,iu,num)

      implicit none

      type(lbfast_device_info), intent(in) :: info
      integer,intent(in) :: iu,num
      real(kind=db), parameter :: convG=1024.0_db*1024.0_db*1024.0_db
      character(len=256) :: dname
      integer :: k

      dname=' '
      do k=1,size(info%name)
         if(info%name(k)==c_null_char)exit
         dname(k:k)=info%name(k)
      enddo

      write(iu,907)"                                                                               "
      write(iu,907)"*****************************GPU FEATURE MONITOR*******************************"
      write(iu,907)"                                                                               "

      write (iu,900) "Device Number: "      ,num
      write (iu,901) "Device Name: "        ,trim(dname)
      write (iu,903) "Total Global Memory: ",real(info%total_memory)/convG," Gbytes"
      write (iu,902) "sharedMemPerBlock: "  ,info%shared_per_block," bytes"
      write (iu,900) "regsPerBlock: "       ,info%regs_per_block
      write (iu,900) "warpSize: "           ,info%warp_size
      write (iu,900) "maxThreadsPerBlock: " ,info%max_threads_per_block
      write (iu,904) "maxThreadsDim: "      ,info%max_threads_dim
      write (iu,904) "maxGridSize: "        ,info%max_grid_size
      write (iu,903) "ClockRate: "          ,real(info%clock_khz)/1e6," GHz"
      write (iu,902) "Total Const Memory: " ,info%const_memory," bytes"
      write (iu,905) "Compute Capability Revision: ",info%cc_major,info%cc_minor
      write (iu,902) "TextureAlignment: "   ,info%texture_alignment," bytes"
      ! the five properties below are 0 or 1; printDeviceProperties of the default build writes the
      ! integers of cudaDeviceProp with an L edit descriptor, which nvfortran prints as the integer:
      ! i0 gives the same text with every compiler
      write (iu,900) "deviceOverlap: "      ,info%concurrent_copy
      write (iu,900) "multiProcessorCount: ",info%multiprocessors
      write (iu,900) "integrated: "         ,info%integrated
      write (iu,900) "canMapHostMemory: "   ,info%can_map_host
      write (iu,900) "ECCEnabled: "         ,info%ecc
      write (iu,900) "UnifiedAddressing: "  ,info%unified_addressing
      write (iu,900) "L2 Cache Size: "      ,info%l2_cache_bytes
      write (iu,900) "maxThreadsPerSMP: "   ,info%max_threads_per_multiprocessor

      write(iu,907)"                                                                               "
      write(iu,907)"*******************************************************************************"
      write(iu,907)"                                                                               "

      900 format (a,i0)
      901 format (a,a)
      902 format (a,i0,a)
      903 format (a,f16.8,a)
      904 format (a,2(i0,1x,'x',1x),i0)
      905 format (a,i0,'.',i0)
      907 format (a)

   end subroutine print_device_properties

   ! One step of the fused collide-and-stream kernel of the backend (docs/FUSED_KERNELS.md), the C++
   ! branch of fused_LB_cuda: at the first call, the CUDA version of the backend against the runtime
   ! linked, the run-time scope (fully periodic domains only so far) and the setup of the shared
   ! memory and of the carveout; then one launch on the fields of the context (moments in and out by
   ! identifier, isfluid, forces), on the stream of the context, which waits for the whole device
   ! before and after the launch and returns the status of the launch or of the synchronization.
   subroutine fused_LB_backend(hfields_in,hfields_out)

      implicit none

      ! identifiers of the input and output buffers of the moments in the backend context
      ! (lbfast_field_hfields_flip, lbfast_field_hfields_flop)
      integer(c_int), intent(in) :: hfields_in,hfields_out
      ! the post-collision Hermite coefficients of the compute tile and its halo in dynamic shared
      ! memory (ten per node; at high order 19 with every slot resident, 10 with the grouped buffer);
      ! nbytesf is in bytes, the kind db being the size of a real of the arithmetic
      integer :: nbytesf
      logical, save :: lfused_set=.false.
      integer(c_int) :: istat,ierr_cpp,cver,rver,ierr_text
      integer(c_intptr_t), save :: probe_addr(4)
      real(c_double) :: scalars(4)
      integer(c_int) :: nbytes_be,ivar,ctz,nthr,nlimit,idef,ilay
      integer :: nslots
      logical, save :: lfirst_launch=.true.
      character(len=400) :: cpp_text

      if(.not. lfused_set)then
        istat = lbfast_backend_versions(cver,rver)
        if(myrank==0)then
          write(6,'(6a,i0,3a,i0)')lbfast_cpp_label,' (LBFAST_BACKEND=',lbfast_cpp_name,'): compiled with ', &
           lbfast_cpp_runtime,' ',cver,', ',lbfast_cpp_runtime,' runtime ',rver
          call flush(6)
        endif
        if(istat /= 0 .or. rver < cver)call doerror(6,'the '//lbfast_cpp_label//' was compiled '// &
         'with a newer '//lbfast_cpp_runtime//' toolkit than the '//lbfast_cpp_runtime//' runtime linked')
        if(pbc_x /= 1 .or. pbc_y /= 1 .or. pbc_z /= 1)call doerror(6,'LBFAST_BACKEND='//lbfast_cpp_name//' is '// &
         'verified only on fully periodic domains (pbc_x = pbc_y = pbc_z = 1); use the default backend')
        ! the compute geometry (EXPERIMENTAL): LBFAST_FUSED_TILE unset or empty gives the default of
        ! the build and platform, 8x8x8 the variant S, 8x8x4 the variant Tp; the same on every rank.
        ! HIGHORDER (EXPERIMENTAL, branch cpp-highorder): LBFAST_FUSED_HO_SLOTS unset or empty gives the
        ! layout of the default variant, 19 every slot of the high-order kernel resident (the layout of
        ! CUDA Fortran), 10 the grouped buffer of ten slots; the variant code is the compute tile (0 S,
        ! 1 Tp) plus 2 for the grouped buffer
        istat = lbfast_fused_lb_default_variant(idef)
        ivar = fused_variant_from_env()
        if(ivar < 0)ivar = mod(idef,2)
        ilay = fused_ho_layout_from_env()
        if(ilay < 0)ilay = idef/2
        ivar = ivar+2*ilay
        istat = lbfast_fused_lb_geometry(ivar,ctz,nthr,nbytes_be)
        if(istat /= 0)call doerror(6,'ERROR: unknown compute geometry of the fused kernel')
        ! the shared memory of the kernel as the backend computes it (its arithmetic kind) must be the
        ! one of this host (db) for the same compute tile: ten coefficients per node at second order;
        ! at high order 19 with every slot resident, 10 with the grouped buffer
#if defined(HIGHORDER) && (LATTICE == 27)
        nslots=merge(10,19,ilay==1)
#else
        nslots=10
#endif
        nbytesf=nslots*(TILE_DIMx+2)*(TILE_DIMy+2)*(ctz+2)*db
        if(nbytes_be /= nbytesf)then
          write(cpp_text,'(a,i0,a,i0,a,i0,a)')'ERROR: the fused kernel of the backend needs ',nbytes_be, &
           ' bytes of shared memory per block, this host computes ',nbytesf,' (',nslots,' coefficients in kind db)'
          call doerror(6,trim(cpp_text))
        endif
        ! no fallback to another geometry or precision: a kernel that does not fit stops the run
        istat = lbfast_fused_lb_device_shared_limit(nlimit)
        if(istat /= 0 .or. nbytes_be > nlimit)then
#if defined(HIGHORDER) && (LATTICE == 27)
          ! high order: the layout of the shared buffer changes the bytes too (AMD: the default Tg fits in every
          ! precision; with 8-byte arithmetic every other layout is refused, in single precision S19)
          write(cpp_text,'(3a,i0,a,i0,a)')'ERROR: the fused kernel ',trim(fused_variant_name(ivar)), &
           ' needs ',nbytes_be,' bytes of shared memory per block, this GPU provides ',nlimit, &
           ': choose another compute geometry with LBFAST_FUSED_TILE or the grouped buffer with '// &
           'LBFAST_FUSED_HO_SLOTS=10 (docs/CUDA_CPP_BACKEND.md)'
#else
          write(cpp_text,'(3a,i0,a,i0,a)')'ERROR: the fused kernel ',trim(fused_variant_name(ivar)), &
           ' needs ',nbytes_be,' bytes of shared memory per block, this GPU provides ',nlimit, &
           ': choose another compute geometry with LBFAST_FUSED_TILE (docs/CUDA_CPP_BACKEND.md)'
#endif
          call doerror(6,trim(cpp_text))
        endif
        istat = lbfast_fused_lb_setup(ivar,nbytes_be)
        if(istat /= 0)call doerror(6,'the fused collide-and-stream kernel needs more shared '// &
         'memory per block than this GPU provides')
        if(myrank==0)then
          write(6,'(4a,i0,a,i0,a,i0,a,i0,a,i0,a)')lbfast_cpp_label,': fused kernel ', &
           trim(fused_variant_name(ivar)),' (compute tile 8 x 8 x ',ctz,' in the 8 x 8 x 8 storage tiles, ', &
           nthr,' threads, ',nbytes_be,' bytes of shared memory per block; arithmetic ',db, &
           '-byte reals, storage ',strdb,'-byte reals)'
#if defined(HIGHORDER) && (LATTICE == 27)
          if(ilay==1)then
            write(6,'(2a)')lbfast_cpp_label,': high-order D3Q27 kernel (EXPERIMENTAL): grouped buffer of 10 '// &
             'slots, the coefficients of orders three to six in two groups'
          else
            write(6,'(2a)')lbfast_cpp_label,': high-order D3Q27 kernel (EXPERIMENTAL): 19 slots resident (the '// &
             'layout of CUDA Fortran)'
          endif
#endif
          call flush(6)
        endif
        lfused_set=.true.
      endif

      ierr_cpp = lbfast_fused_lb_step(fields_ctx(),hfields_in,hfields_out,real(omega,c_double), &
       real(fx,c_double),real(fy,c_double),real(fz,c_double))
      ! The GPU power is sampled once every stamp_term steps; integrator integrates it over time.
#if defined(_NVML) && defined(GETPOWER)
      if(mod(step-1,stamp_term).eq.0)then
        p_mw = get_gpu_power_index(mydev_c)
      endif
#endif

      if(ierr_cpp /= 0)then
        ierr_text = lbfast_backend_status_text(ierr_cpp,cpp_text,int(len(cpp_text),c_int))
        call doerror(6,'ERROR in fused_LB_backend (C++ backend): '//trim(cpp_text))
      endif

      ! interface probe (cuda_cpp_probe): the addresses received by the launcher at its first call
      ! must be those that the probe received for the same arrays; the bits of the scalars it
      ! received are printed
      if(lcpp_probe .and. lfirst_launch)then
        istat = lbfast_fused_lb_last_pointers(probe_addr)
        call cuda_cpp_probe_launch(probe_addr)
        istat = lbfast_fused_lb_last_scalars(scalars)
        ! the bits of the arithmetic type: 4-byte reals as before, 8-byte reals in full
        if(db==8)then
          write(6,'(a,i0,a,4(1x,z16.16))')lbfast_cpp_name//' probe rank ',myrank, &
           ': scalars received by the launcher (omega, fx, fy, fz; bits)', &
           transfer(scalars,0_c_int64_t,4)
        else
          write(6,'(a,i0,a,4(1x,z8.8))')lbfast_cpp_name//' probe rank ',myrank, &
           ': scalars received by the launcher (omega, fx, fy, fz; bits)', &
           transfer(real(scalars,c_float),0_c_int32_t,4)
        endif
        call flush(6)
      endif
      lfirst_launch=.false.

   end subroutine fused_LB_backend

   ! The compute geometry asked by LBFAST_FUSED_TILE (EXPERIMENTAL): -1 when the variable is not set or
   ! empty (the default of the build), lbfast_fused_s for 8x8x8 or S, lbfast_fused_tp for 8x8x4 or Tp;
   ! any other value, or values that differ between ranks, stop the run.
#ifndef FUSED_MOMENTS
   ! The moment kernel of the backend (moments_LB_kernel; EXPERIMENTAL, one component without FUSED_MOMENTS, that is
   ! MULTIHIT) on the fields of the context, by identifier: hfields_old the other buffer of the moments, hfields_in the
   ! buffer it updates in place (lbfast_field_hfields_flop and _flip, or the reverse), as the arguments of
   ! moments_LB_cuda; the backend waits for the whole device before and after the launches, as the CUDA Fortran
   ! wrappers do. The ranges: every interior tile; with ASYNCMPI the interior tiles (_int) and the six faces (_ext),
   ! which partition them exactly (the update in place is not idempotent).
   subroutine moments_LB_backend(hfields_old,hfields_in)
      integer(c_int), intent(in) :: hfields_old,hfields_in
      call moments_step(hfields_old,hfields_in,lbfast_moments_all)
   end subroutine moments_LB_backend

   subroutine moments_LB_backend_int(hfields_old,hfields_in)
      integer(c_int), intent(in) :: hfields_old,hfields_in
      call moments_step(hfields_old,hfields_in,lbfast_moments_int)
   end subroutine moments_LB_backend_int

   subroutine moments_LB_backend_ext(hfields_old,hfields_in)
      integer(c_int), intent(in) :: hfields_old,hfields_in
      call moments_step(hfields_old,hfields_in,lbfast_moments_ext)
   end subroutine moments_LB_backend_ext

   subroutine moments_step(hfields_old,hfields_in,range)
      integer(c_int), intent(in) :: hfields_old,hfields_in,range
      integer(c_int) :: istat,ierr_text
      logical, save :: lfirst=.true.
      character(len=400) :: cpp_text
      if(lfirst .and. myrank==0)then
         write(6,'(2a,i0,a,i0,a)')lbfast_cpp_label,': moment kernel (moments_LB_kernel, one component without '// &
          'FUSED_MOMENTS: MULTIHIT; EXPERIMENTAL; arithmetic ',db,'-byte reals, storage ',strdb,'-byte reals)'
         call flush(6)
      endif
      lfirst=.false.
      istat=lbfast_moments_lb_step(fields_ctx(),hfields_old,hfields_in,range,real(fx,c_double),real(fy,c_double), &
       real(fz,c_double))
      if(istat/=0)then
         ierr_text=lbfast_backend_status_text(istat,cpp_text,int(len(cpp_text),c_int))
         call doerror(6,'ERROR in moments_LB_backend (C++ backend): '//trim(cpp_text))
      endif
   end subroutine moments_step
#endif

   function fused_variant_from_env() result(ivar)
      integer(c_int) :: ivar
      character(len=32) :: val
      integer :: length,status,code(1),cmin(1),cmax(1),ierr
      call get_environment_variable('LBFAST_FUSED_TILE',val,length,status)
      if(status==1 .or. (status==0 .and. length==0))then
        code(1)=1
      elseif(status==0 .and. (trim(val)=='8x8x8' .or. trim(val)=='S'))then
        code(1)=2
      elseif(status==0 .and. (trim(val)=='8x8x4' .or. trim(val)=='Tp'))then
        code(1)=3
      else
        code(1)=0
      endif
#ifdef MPI
      call MPI_Allreduce(code,cmin,1,MPI_INTEGER,MPI_MIN,MPI_COMM_WORLD,ierr)
      call MPI_Allreduce(code,cmax,1,MPI_INTEGER,MPI_MAX,MPI_COMM_WORLD,ierr)
#else
      cmin=code
      cmax=code
#endif
      if(cmin(1)<=0)call doerror(6,'ERROR: invalid value of LBFAST_FUSED_TILE on at least one rank '// &
       '(accepted: 8x8x8 or S, 8x8x4 or Tp; unset for the default)')
      if(cmin(1)/=cmax(1))call doerror(6,'ERROR: LBFAST_FUSED_TILE differs between ranks')
      select case(cmin(1))
      case(2)
        ivar=lbfast_fused_s
      case(3)
        ivar=lbfast_fused_tp
      case default
        ivar=-1
      end select
   end function fused_variant_from_env

   ! The layout of the high-order kernel asked by LBFAST_FUSED_HO_SLOTS (EXPERIMENTAL, HIGHORDER builds): -1 when
   ! the variable is not set or empty (the layout of the default variant), 0 for 19 (every slot resident), 1 for
   ! 10 (the grouped buffer); any other value, values that differ between ranks, or the variable set in a build
   ! of the second-order kernel stop the run.
   function fused_ho_layout_from_env() result(ilay)
      integer(c_int) :: ilay
      character(len=32) :: val
      integer :: length,status,code(1),cmin(1),cmax(1),ierr
      call get_environment_variable('LBFAST_FUSED_HO_SLOTS',val,length,status)
      if(status==1 .or. (status==0 .and. length==0))then
        code(1)=1
#if defined(HIGHORDER) && (LATTICE == 27)
      elseif(status==0 .and. trim(val)=='19')then
        code(1)=2
      elseif(status==0 .and. trim(val)=='10')then
        code(1)=3
#endif
      else
        code(1)=0
      endif
#ifdef MPI
      call MPI_Allreduce(code,cmin,1,MPI_INTEGER,MPI_MIN,MPI_COMM_WORLD,ierr)
      call MPI_Allreduce(code,cmax,1,MPI_INTEGER,MPI_MAX,MPI_COMM_WORLD,ierr)
#else
      cmin=code
      cmax=code
#endif
#if defined(HIGHORDER) && (LATTICE == 27)
      if(cmin(1)<=0)call doerror(6,'ERROR: invalid value of LBFAST_FUSED_HO_SLOTS on at least one rank '// &
       '(accepted: 19 or 10; unset for the default)')
#else
      if(cmin(1)<=0)call doerror(6,'ERROR: LBFAST_FUSED_HO_SLOTS is set, but this build has the second-order '// &
       'kernel (the variable selects the layout of the HIGHORDER kernel)')
#endif
      if(cmin(1)/=cmax(1))call doerror(6,'ERROR: LBFAST_FUSED_HO_SLOTS differs between ranks')
      select case(cmin(1))
      case(2)
        ilay=0
      case(3)
        ilay=1
      case default
        ilay=-1
      end select
   end function fused_ho_layout_from_env

   function fused_variant_name(ivar) result(name)
      integer(c_int), intent(in) :: ivar
      character(len=16) :: name
      if(ivar==lbfast_fused_s)then
        name='S'
      elseif(ivar==lbfast_fused_tp)then
        name='Tp'
      elseif(ivar==lbfast_fused_s_grouped)then
        name='S grouped'
      elseif(ivar==lbfast_fused_tp_grouped)then
        name='Tp grouped'
      else
        name='unknown'
      endif
   end function fused_variant_name

   ! Interface probe of the C++ backend (docs/CUDA_CPP_BACKEND.md), run once before the time loop
   ! when the environment variable LBFAST_CUDA_CPP_PROBE is 1; without it the routine returns at
   ! once. The fields are the device fields of the backend context (backend_fields_module.f90):
   ! hfields_flip (a), hfields_flop (b), isfluid and forces. At eight nodes of the subdomain,
   ! interior and halo (corner tiles included), it checks with sentinel values that the backend
   ! addresses them with the Fortran layout and that data move only through the transfers of the
   ! context:
   !   1. the four fields are device memory of this rank's GPU, at addresses different from those of
   !      the host arrays;
   !   2. reads: the values that a GPU kernel of the backend reads, with the index functions of the
   !      fused kernel, at all components of the eight nodes of hfields_flip, hfields_flop, forces
   !      and isfluid equal bit for bit the values of the host arrays (after a download) indexed in
   !      Fortran;
   !   3. writes: distinct sentinels written by the backend into hfields_flop, forces and isfluid on
   !      the GPU leave the host arrays unchanged, appear at the same Fortran indices after a
   !      download, and change no other element;
   !   4. the original values are written back on the GPU and read back by the backend;
   !   5. at the first step fused_LB_backend checks that the launcher received the addresses of point 1
   !      (isfluid, hfields_flip in, hfields_flop out, forces; cuda_cpp_probe_launch).
   ! Every transfer of the probe is a diagnostic transfer of the context. The host arrays of the
   ! moments end equal to the GPU (or poisoned again, with LBFAST_CUDA_CPP_FIELDS_POISON=host).
   ! Each rank prints its results; a failure on any rank stops the run.
   subroutine cuda_cpp_probe()
      implicit none
      integer, parameter :: nnod=8, nph=nnod*nhfields, npf=nnod*nforces
      integer(c_int), parameter :: fa=lbfast_field_hfields_flip, fb=lbfast_field_hfields_flop
      integer :: nodes(3,nnod)
      integer(c_int) :: posh(4,nph),posf(4,npf),posi(4,nnod)
      ! values in the storage kind of the fields (the backend checks their size)
      real(kind=strdb) :: va(nph),vb(nph),vf(npf),sh(nph),sf(npf),dumf(nph)
      real(kind=strdb) :: origb(nph),origf(npf)
      integer(c_int8_t) :: iva(nph),ivb(nph),ivf(npf),ivi(nnod),sisi(nnod),origi(nnod),dumi(nph)
      integer(c_intptr_t) :: addr(4),hostaddr(4)
      integer(c_int) :: mtype(4),mdev(4),ierr(16),elem
      integer(c_int64_t) :: bytes
      type(c_ptr) :: dptr
      integer(c_int), parameter :: fid(4)=[lbfast_field_isfluid,lbfast_field_hfields_flip, &
       lbfast_field_hfields_flop,lbfast_field_forces]
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: saveb,savef
      integer(kind=isf), allocatable, dimension(:,:,:) :: savei
      character(len=16) :: envval
      integer :: n,m,f,ilen,istatus,myblock,ii,jj,kk
      integer :: naddr,nra,nrb,nrf,nri,nhost,nsent,nstray,nrest
      integer(c_intptr_t) :: ctx
      logical :: lok
      envval=' '
      call get_environment_variable('LBFAST_CUDA_CPP_PROBE',envval,ilen,istatus)
      if(istatus /= 0 .or. trim(envval) /= '1')return
      lcpp_probe=.true.
      ctx=fields_ctx()
      ierr=0
      ! eight nodes (i,j,k) of the subdomain, 0 <= i <= nx+1: interior, faces, edges, corners
      nodes(:,1)=(/1,1,1/)
      nodes(:,2)=(/nx,ny,nz/)
      nodes(:,3)=(/0,0,0/)
      nodes(:,4)=(/nx+1,ny+1,nz+1/)
      nodes(:,5)=(/0,ny/2,nz+1/)
      nodes(:,6)=(/nx/2+3,1,nz/)
      nodes(:,7)=(/nx-1,ny+1,2/)
      nodes(:,8)=(/5,ny/2+1,nz/2/)
      do n=1,nnod
        do f=1,nhfields
          m=(n-1)*nhfields+f
          posh(:,m)=(/nodes(1,n),nodes(2,n),nodes(3,n),f/)
          sh(m)=-real(1000+m,kind=strdb)
        enddo
        do f=1,nforces
          m=(n-1)*nforces+f
          posf(:,m)=(/nodes(1,n),nodes(2,n),nodes(3,n),f/)
          sf(m)=-real(5000+m,kind=strdb)
        enddo
        posi(:,n)=(/nodes(1,n),nodes(2,n),nodes(3,n),1/)
        sisi(n)=int(10+n,kind=c_int8_t)
      enddo
      ierr(16)=lbfast_ctx_synchronize(ctx,1_c_int)
      ! host copies of the moments and of forces from the GPU
      call fields_download(fa,lbfast_transfer_diagnostic)
      call fields_download(fb,lbfast_transfer_diagnostic)
      call fields_download(lbfast_field_forces,lbfast_transfer_diagnostic)
      ! 1. the fields of the context
      do n=1,4
        ierr(n)=lbfast_field_info(ctx,fid(n),bytes,elem,mtype(n),mdev(n))
        if(ierr(n)==0)ierr(n)=lbfast_field_device_address(ctx,fid(n),dptr)
        addr(n)=transfer(dptr,0_c_intptr_t)
      enddo
      hostaddr(1)=int(loc(isfluid),kind=c_intptr_t)
      hostaddr(2)=int(loc(hfields_flip),kind=c_intptr_t)
      hostaddr(3)=int(loc(hfields_flop),kind=c_intptr_t)
      hostaddr(4)=int(loc(forces),kind=c_intptr_t)
      cpp_probe_addr=addr
      naddr=0
      do n=1,4
        ! cudaMemoryTypeDevice = 2
        if(ierr(n) == 0 .and. mtype(n) == 2 .and. mdev(n) == mydev .and. addr(n) /= hostaddr(n))naddr=naddr+1
      enddo
      write(6,'(a,i0,a,i0,a,4(1x,z16),a,4(1x,z16),a,4(1x,i0),a,4(1x,i0))')lbfast_cpp_name//' probe rank ',myrank, &
       ': fields of the context on GPU device memory of this rank ',naddr,'/4; device',addr,'; host', &
       hostaddr,'; memory type',mtype,'; device',mdev
      ! 2. reads by the backend against the host copies indexed in Fortran
      ierr(5)=lbfast_field_probe_read(ctx,fa,nph,posh,va,int(storage_size(va)/8,c_int),iva)
      ierr(6)=lbfast_field_probe_read(ctx,fb,nph,posh,vb,int(storage_size(vb)/8,c_int),ivb)
      ierr(7)=lbfast_field_probe_read(ctx,lbfast_field_forces,npf,posf,vf,int(storage_size(vf)/8,c_int),ivf)
      nra=0
      nrb=0
      nrf=0
      nri=0
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        if(same4(va(m),hfields_flip(ii,jj,kk,posh(4,m),myblock)))nra=nra+1
        if(same4(vb(m),hfields_flop(ii,jj,kk,posh(4,m),myblock)))nrb=nrb+1
      enddo
      do m=1,npf
        call probe_tile(posf(:,m),myblock,ii,jj,kk)
        if(same4(vf(m),forces(ii,jj,kk,posf(4,m),myblock)))nrf=nrf+1
      enddo
      do n=1,nnod
        ivi(n)=iva((n-1)*nhfields+1)
        if(ivi(n) == isfluid(nodes(1,n),nodes(2,n),nodes(3,n)))nri=nri+1
      enddo
      ! values on the GPU before the writes, restored at point 4
      origb=vb
      origf=vf
      origi=ivi
      write(6,'(a,i0,a,8(i0,a))')lbfast_cpp_name//' probe rank ',myrank, &
       ': reads by the backend equal to the host copies: hfields_flip ',nra,'/',nph, &
       ', hfields_flop ',nrb,'/',nph,', forces ',nrf,'/',npf,', isfluid ',nri,'/',nnod
      ! 3. sentinel writes by the backend on the GPU: hfields_flop and forces at all components of
      ! the eight nodes, isfluid at the eight nodes
      allocate(saveb,source=hfields_flop)
      allocate(savef,source=forces)
      allocate(savei,source=isfluid)
      dumf=0.0_strdb
      dumi=0_c_int8_t
      ierr(8)=lbfast_field_probe_write(ctx,1_c_int,fb,nph,posh,sh,int(storage_size(sh)/8,c_int),dumi)
      ierr(9)=lbfast_field_probe_write(ctx,1_c_int,lbfast_field_forces,npf,posf,sf,int(storage_size(sf)/8,c_int),dumi)
      ierr(10)=lbfast_field_probe_write(ctx,2_c_int,lbfast_field_forces,nnod,posi,dumf,int(storage_size(dumf)/8,c_int),sisi)
      ! the host copies must still hold their values: the writes went to device memory only
      nhost=0
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        if(same4(hfields_flop(ii,jj,kk,posh(4,m),myblock),saveb(ii,jj,kk,posh(4,m),myblock)))nhost=nhost+1
      enddo
      do m=1,npf
        call probe_tile(posf(:,m),myblock,ii,jj,kk)
        if(same4(forces(ii,jj,kk,posf(4,m),myblock),savef(ii,jj,kk,posf(4,m),myblock)))nhost=nhost+1
      enddo
      do n=1,nnod
        if(isfluid(nodes(1,n),nodes(2,n),nodes(3,n)) == savei(nodes(1,n),nodes(2,n),nodes(3,n)))nhost=nhost+1
      enddo
      ! after a download the sentinels must be at the Fortran indices of the positions
      call fields_download(fb,lbfast_transfer_diagnostic)
      call fields_download(lbfast_field_forces,lbfast_transfer_diagnostic)
      call fields_download(lbfast_field_isfluid,lbfast_transfer_diagnostic)
      nsent=0
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        if(same4(hfields_flop(ii,jj,kk,posh(4,m),myblock),sh(m)))nsent=nsent+1
        saveb(ii,jj,kk,posh(4,m),myblock)=sh(m)
      enddo
      do m=1,npf
        call probe_tile(posf(:,m),myblock,ii,jj,kk)
        if(same4(forces(ii,jj,kk,posf(4,m),myblock),sf(m)))nsent=nsent+1
        savef(ii,jj,kk,posf(4,m),myblock)=sf(m)
      enddo
      do n=1,nnod
        if(isfluid(nodes(1,n),nodes(2,n),nodes(3,n)) == sisi(n))nsent=nsent+1
        savei(nodes(1,n),nodes(2,n),nodes(3,n))=sisi(n)
      enddo
      ! and nowhere else: the whole arrays against the saved ones with the sentinels put in
      nstray=count(transfer(hfields_flop,0_swk,size(hfields_flop)) /= &
       transfer(saveb,0_swk,size(saveb)))
      nstray=nstray+count(transfer(forces,0_swk,size(forces)) /= transfer(savef,0_swk,size(savef)))
      nstray=nstray+count(isfluid /= savei)
      write(6,'(a,i0,5(a,i0),a)')lbfast_cpp_name//' probe rank ',myrank, &
       ': writes by the backend on the GPU: host copies unchanged before the download ',nhost,'/', &
       nph+npf+nnod,', sentinels at the Fortran indices after the download ',nsent,'/',nph+npf+nnod, &
       ', other elements changed ',nstray,' (whole arrays)'
      ! 4. original values back on the GPU through the backend, then read back by the backend; host
      ! copies: forces and isfluid as before the probe, hfields_flop equal to the GPU
      ierr(11)=lbfast_field_probe_write(ctx,1_c_int,fb,nph,posh,origb,int(storage_size(origb)/8,c_int),dumi)
      ierr(12)=lbfast_field_probe_write(ctx,1_c_int,lbfast_field_forces,npf,posf,origf,int(storage_size(origf)/8,c_int),dumi)
      ierr(13)=lbfast_field_probe_write(ctx,2_c_int,lbfast_field_forces,nnod,posi,dumf,int(storage_size(dumf)/8,c_int),origi)
      ierr(14)=lbfast_field_probe_read(ctx,fb,nph,posh,vb,int(storage_size(vb)/8,c_int),ivb)
      ierr(15)=lbfast_field_probe_read(ctx,lbfast_field_forces,npf,posf,vf,int(storage_size(vf)/8,c_int),ivf)
      nrest=0
      do m=1,nph
        if(same4(vb(m),origb(m)))nrest=nrest+1
      enddo
      do m=1,npf
        if(same4(vf(m),origf(m)))nrest=nrest+1
      enddo
      do n=1,nnod
        if(ivb((n-1)*nhfields+1) == origi(n))nrest=nrest+1
      enddo
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        hfields_flop(ii,jj,kk,posh(4,m),myblock)=origb(m)
      enddo
      do m=1,npf
        call probe_tile(posf(:,m),myblock,ii,jj,kk)
        savef(ii,jj,kk,posf(4,m),myblock)=origf(m)
      enddo
      do n=1,nnod
        savei(nodes(1,n),nodes(2,n),nodes(3,n))=origi(n)
      enddo
      forces=savef
      isfluid=savei
      deallocate(saveb,savef,savei)
      call fields_poison_host_again()
      write(6,'(a,i0,a,i0,a,i0,a,16(1x,i0))')lbfast_cpp_name//' probe rank ',myrank, &
       ': original values back on the GPU ',nrest,'/',nph+npf+nnod,'; status of the C calls',ierr
      lok=naddr == 4 .and. nra == nph .and. nrb == nph .and. nrf == npf .and. nri == nnod .and. &
       nhost == nph+npf+nnod .and. nsent == nph+npf+nnod .and. nstray == 0 .and. &
       nrest == nph+npf+nnod .and. all(ierr == 0)
      write(6,'(a,i0,a,a)')lbfast_cpp_name//' probe rank ',myrank,': interface before the time loop ', &
       merge('PASS','FAIL',lok)
      call flush(6)
      if(.not. lok)call doerror(6,lbfast_cpp_name//' probe failed (see the lines above)')
   contains
      ! array block and local indices of the node pos(1:3), as the fused kernel computes them
      subroutine probe_tile(pos,myblock,ii,jj,kk)
         integer(c_int), intent(in) :: pos(4)
         integer, intent(out) :: myblock,ii,jj,kk
         integer :: xblock,yblock,zblock
         xblock=(pos(1)+2*TILE_DIMx-1)/TILE_DIMx
         yblock=(pos(2)+2*TILE_DIMy-1)/TILE_DIMy
         zblock=(pos(3)+2*TILE_DIMz-1)/TILE_DIMz
         myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
         ii=pos(1)-xblock*TILE_DIMx+2*TILE_DIMx
         jj=pos(2)-yblock*TILE_DIMy+2*TILE_DIMy
         kk=pos(3)-zblock*TILE_DIMz+2*TILE_DIMz
      end subroutine probe_tile
      ! bit-for-bit equality of two stored reals
      logical function same4(x,y)
         real(kind=strdb), intent(in) :: x,y
         same4=transfer(x,0_swk) == transfer(y,0_swk)
      end function same4
   end subroutine cuda_cpp_probe

   ! Point 5 of cuda_cpp_probe: the addresses received by the launcher at its first call
   ! (isfluid, hfields_in, hfields_out, forces) against those received by the probe (isfluid,
   ! hfields_flip, hfields_flop, forces).
   subroutine cuda_cpp_probe_launch(addr)

      implicit none
      integer(c_intptr_t), intent(in) :: addr(4)
      integer :: nsame

      nsame=count(addr == cpp_probe_addr)
      write(6,'(a,i0,a,i0,a,a)')lbfast_cpp_name//' probe rank ',myrank,': launcher received the probe addresses ', &
       nsame,'/4 at its first call: ',merge('PASS','FAIL',nsame == 4)
      call flush(6)
      if(nsame /= 4)call doerror(6,lbfast_cpp_name//' probe failed: the launcher received other addresses')

   end subroutine cuda_cpp_probe_launch
#endif

end module backend_driver
