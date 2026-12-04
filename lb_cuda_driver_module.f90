#include "defines.h"
#if !defined(_OPENACC)  
#error "To use this module the macros _OPENACC should be defined."
#endif
#ifdef LBFAST_CUDA_CPP
#include "backends/lbfast_backend_check.h"
#endif


!------------------------------------------------------------------------------------------------
! Host wrappers that launch the CUDA Fortran kernels of the time step, and setup_cuda, which sets
! the launch configuration.
!
! Tiles and grids: the local subdomain is split into tiles of TILE_DIMx x TILE_DIMy x TILE_DIMz
! nodes (8x8x8 by default), and the field arrays hold one extra layer of halo tiles on each side
! (see allocate_module.f90). dimBlock has one thread per node of a tile and dimGrid one block per
! tile; the CUDA block (bx,by,bz) of dimGrid works on the array block (bx+1,by+1,bz+1). For the
! overlap of computation and communication (ASYNCMPI) the tiles are split into disjoint sets:
!   dimGridInt  interior tiles, which do not touch a face of the subdomain (_int wrappers);
!   dimGridz    tiles of the two z faces, including edges and corners;
!   dimGridy    tiles of the two y faces, without those of the z faces;
!   dimGridx    tiles of the two x faces, without those of the y and z faces.
! The _ext wrappers launch the minus and plus kernels of the z, y and x faces; together with the
! _int kernel every tile is processed once. dimBlockshared, (TILE_DIMx+2) x (TILE_DIMy+2) x
! (TILE_DIMz+2) = 10x10x10 threads for a tile and its one-node halo, and dimGridhalo/dimBlockhalo
! are used only by the test kernels of this module.
!
! The wrappers wait for the OpenACC queues and synchronize the device before the launch, and pass
! the device addresses of the arrays through the OpenACC host_data use_device construct. Kernel
! launches are asynchronous: after the launch, cudaGetLastError reports launch errors (for
! instance an invalid configuration or too much shared memory), and cudaDeviceSynchronize waits
! for the kernel to finish (most wrappers also check its status, which reports errors raised
! during the execution). The results are therefore complete before the host continues with
! OpenACC loops, MPI calls on device buffers or output, and an error is reported by the wrapper
! that launched the failing kernel.
!------------------------------------------------------------------------------------------------
module lb_cuda_driver

   use vars
   use iso_c_binding
   use cudafor
#ifdef _NVML
   use nvml_interface
#endif
   use mpi_template, only: coords,dostop,doerror,mydev,myrank,nprocs,nbuff,nbuffbvec
   use lb_cuda_vars
#ifdef TWOCOMPONENT
   use lb_cuda_auxfields, only: compute_norm_interface_kernel,compute_div_theta_n_kernel, &
#ifdef CSF
    compute_csf_force_kernel, &
#endif
    compute_norm_interface_kernel_int,compute_norm_interface_kernel_ext, &
    compute_norm_interface_kernel_xminus,compute_norm_interface_kernel_xplus, &
    compute_norm_interface_kernel_yminus,compute_norm_interface_kernel_yplus, &
    compute_norm_interface_kernel_zminus,compute_norm_interface_kernel_zplus
   use lb_cuda_auxfields, only: phase_link_closure_kernel
   use lb_cuda_repulsive, only: thinfilm_scan_mark_kernel,repulsive_flux_normal_kernel
#endif
   use lb_cuda_moments, only: moments_LB_kernel,moments_LB_kernel_int, &
    moments_LB_kernel_xminus,moments_LB_kernel_xplus, &
    moments_LB_kernel_yminus,moments_LB_kernel_yplus, &
    moments_LB_kernel_zminus,moments_LB_kernel_zplus
#if defined(HIGHORDER) && (LATTICE == 27)
   use lb_cuda_fused, only: fused_LB_kernel_h,fused_LB_kernel_bb_h
#else
   use lb_cuda_fused, only: fused_LB_kernel,fused_LB_kernel_bb
#endif
#ifdef TWOCOMPONENT
   use lb_cuda_update_phi, only: update_phifields_kernel,update_phifields_kernel_int, &
    update_phifields_kernel_xminus,update_phifields_kernel_xplus, &
    update_phifields_kernel_yminus,update_phifields_kernel_yplus, &
    update_phifields_kernel_zminus,update_phifields_kernel_zplus
#endif
   use lb_cuda_boundary, only: LB_int_boundary_kernel,PHI_int_boundary_kernel, &
    apply_lagrangian_phi_kernel
#ifdef TWOCOMPONENT
   use lb_cuda_boundary, only: face_wall_phi_ghost_kernel,face_wall_aux_ghost_kernel, &
    face_wall_n_ghost_kernel
#endif
#ifdef LBFAST_CUDA_CPP
   use mpi_template, only: pbc_x,pbc_y,pbc_z
#endif

   implicit none
   
#ifdef LBFAST_CUDA_CPP
   ! C++ CUDA backend (LBFAST_BACKEND=cuda_cpp, docs/CUDA_CPP_BACKEND.md): the fused kernel is the
   ! one of backends/cuda/lbfast_fused_cuda.cu, called through the C interface of
   ! backends/lbfast_backend.h. Arrays are passed by reference inside host_data use_device, so the
   ! C functions receive the device addresses of the Fortran arrays; scalars are passed by value.
   ! The dummies that receive device arrays are assumed-type, type(*), dimension(*) (their element
   ! type is that of the C prototype): inside host_data the actual arguments carry the device
   ! attribute of CUDA Fortran, which a typed dummy without it would refuse.
   interface
      function lbfast_backend_versions(compiled_version,runtime_version) &
       bind(C,name='lbfast_backend_versions') result(ierr)
         import :: c_int
         integer(c_int) :: compiled_version,runtime_version
         integer(c_int) :: ierr
      end function lbfast_backend_versions
      function lbfast_fused_lb_setup(nbytes_shared) bind(C,name='lbfast_fused_lb_setup') result(ierr)
         import :: c_int
         integer(c_int), value :: nbytes_shared
         integer(c_int) :: ierr
      end function lbfast_fused_lb_setup
      function lbfast_fused_lb_launch(isfluid,hfields_in,hfields_out,forces,omega,fx,fy,fz, &
       nx,ny,nz,nbuff,nxblock,nyblock,nzblock,gridx,gridy,gridz,blockx,blocky,blockz, &
       nbytes_shared,stream) bind(C,name='lbfast_fused_lb_launch') result(ierr)
         import :: c_int,c_float,c_intptr_t
         type(*), dimension(*), intent(in) :: isfluid,hfields_in,forces
         type(*), dimension(*) :: hfields_out
         real(c_float), value :: omega,fx,fy,fz
         integer(c_int), value :: nx,ny,nz,nbuff,nxblock,nyblock,nzblock
         integer(c_int), value :: gridx,gridy,gridz,blockx,blocky,blockz,nbytes_shared
         integer(c_intptr_t), value :: stream
         integer(c_int) :: ierr
      end function lbfast_fused_lb_launch
      function lbfast_fused_lb_last_pointers(addresses) bind(C,name='lbfast_fused_lb_last_pointers') &
       result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), dimension(4) :: addresses
         integer(c_int) :: ierr
      end function lbfast_fused_lb_last_pointers
      function lbfast_backend_pointer_info(pointer,address,memory_type,device) &
       bind(C,name='lbfast_backend_pointer_info') result(ierr)
         import :: c_int,c_intptr_t
         type(*), dimension(*) :: pointer
         integer(c_intptr_t) :: address
         integer(c_int) :: memory_type,device
         integer(c_int) :: ierr
      end function lbfast_backend_pointer_info
      function lbfast_backend_probe_read(field,nfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npos,pos,values,isfluid_values,stream) bind(C,name='lbfast_backend_probe_read') &
       result(ierr)
         import :: c_int,c_int8_t,c_float,c_intptr_t
         type(*), dimension(*), intent(in) :: field,isfluid
         integer(c_int), value :: nfields,nx,ny,nz,nbuff,nxblock,nyblock,nzblock,npos
         integer(c_int), dimension(*), intent(in) :: pos
         real(c_float), dimension(*) :: values
         integer(c_int8_t), dimension(*) :: isfluid_values
         integer(c_intptr_t), value :: stream
         integer(c_int) :: ierr
      end function lbfast_backend_probe_read
      function lbfast_backend_probe_write(what,field,nfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npos,pos,values,isfluid_values,stream) bind(C,name='lbfast_backend_probe_write') &
       result(ierr)
         import :: c_int,c_int8_t,c_float,c_intptr_t
         type(*), dimension(*) :: field,isfluid
         integer(c_int), value :: what,nfields,nx,ny,nz,nbuff,nxblock,nyblock,nzblock,npos
         integer(c_int), dimension(*), intent(in) :: pos
         real(c_float), dimension(*), intent(in) :: values
         integer(c_int8_t), dimension(*), intent(in) :: isfluid_values
         integer(c_intptr_t), value :: stream
         integer(c_int) :: ierr
      end function lbfast_backend_probe_write
   end interface
   ! set by cuda_cpp_probe when the environment variable LBFAST_CUDA_CPP_PROBE is 1: fused_LB_cuda
   ! then also checks the addresses received by the launcher at its first call against
   ! cpp_probe_addr, the device addresses of isfluid, hfields_flip, hfields_flop and forces received
   ! by the probe
   logical, save :: lcpp_probe=.false.
   integer(c_intptr_t), save :: cpp_probe_addr(4)=0
#endif

contains

   ! setup_cuda: selects the GPU of the rank, checks the tile sizes (nonzero, at most 1024 threads
   ! per tile, nx, ny, nz multiples of the tile sizes), copies the sizes to constant memory, sets
   ! the launch configurations, and computes the number of array blocks along each direction,
   ! nxblock = nx/TILE_DIMx + 2 (one halo tile on each side), and nblocks.
   subroutine setup_cuda
      implicit none
      
      integer :: nxb,nyb,nzb
      character(len=256) :: errmsg_setdev
      
      istat = cudaSetDevice(mydev)
      if (istat/=0) then
        ! A failure here concerns this rank only (its device may be missing or taken), so stop
        ! through doerror (MPI_Abort of every rank) and never through the collective dostop: one
        ! rank in dostop's barrier and the others in the halo exchanges would hang the job.
        write(errmsg_setdev,'(a,i0,a,i0,2a)') 'ERROR: rank ',myrank,': cudaSetDevice(',mydev, &
         ') failed: ',trim(cudaGetErrorString(istat))
        call doerror(6,trim(errmsg_setdev))
      endif
      
      istat = cudaGetDeviceProperties(prop, mydev)
	
      mshared = prop%sharedMemPerBlock
    
	  if(myrank==0)call printDeviceProperties(prop,6, mydev)
        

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
      
      lx_d=lx
      ly_d=ly
      lz_d=lz
      nx_d=nx
      ny_d=ny
      nz_d=nz
      
      if (mod(nx, TILE_DIMx)/= 0) then
        if(myrank==0)write(6,'(a,i4)') 'nx must be a multiple of TILE_DIMx=',TILE_DIMx
        call dostop
      end if
      if (mod(ny, TILE_DIMy) /= 0) then
        if(myrank==0)write(6,'(a,i4)') 'ny must be a multiple of TILE_DIMy=',TILE_DIMy
        call dostop
      end if
      if (mod(nz, TILE_DIMz) /= 0) then
        if(myrank==0)write(6,'(a,i4)') 'nz must be a multiple of TILE_DIMz=',TILE_DIMz
        call dostop
      end if
      
      nxb = nx / TILE_DIMx
      nyb = ny / TILE_DIMy
      nzb = nz / TILE_DIMz
      
      dimGrid  = dim3(nxb,nyb,nzb)
      dimBlock = dim3(TILE_DIMx, TILE_DIMy, TILE_DIMz)
      
      
      dimGridInt = dim3(nxb -2,nyb -2,nzb -2)
      ldodimGridInt=.true.
      if(nxb-2<=0)ldodimGridInt=.false.
      if(nyb-2<=0)ldodimGridInt=.false.
      if(nzb-2<=0)ldodimGridInt=.false.
      

      
      dimGridhalo  = dim3(nxb +2,nyb +2,nzb +2)
      dimBlockhalo = dim3(TILE_DIMx, TILE_DIMy, TILE_DIMz)
      
      dimBlockshared = dim3(TILE_DIMx +2, TILE_DIMy +2, TILE_DIMz +2)
      
      dimGridz  = dim3(nxb,nyb,1)    !xy faces also doing edges xz yz and corners
      
      dimGridy  = dim3(nxb,1,nzb-2)  !xz faces also doing edge xy
      ldodimGridy=.true.
      if(nzb-2<=0)ldodimGridy=.false.
      
      dimGridx  = dim3(1,nyb-2,nzb-2) !only yz faces
      ldodimGridx=.true.
      if(nyb-2<=0)ldodimGridx=.false.
      if(nzb-2<=0)ldodimGridx=.false.
      
      ! With a single tile along a direction, the minus face kernel covers it and the plus face
      ! kernel is not launched.
      ldodimGridx_twice=.true.
      ldodimGridy_twice=.true.
      ldodimGridz_twice=.true.
      
      if(nxb<2)ldodimGridx_twice=.false.
      if(nyb<2)ldodimGridy_twice=.false.
      if(nzb<2)ldodimGridz_twice=.false.
      
      
      
      dimBlock2 = dim3(TILE_DIM, TILE_DIM, 1)
      !plus 2 for the halo forward and backward
      nxblock=nx/TILE_DIMx +2
      nyblock=ny/TILE_DIMy +2
      nzblock=nz/TILE_DIMz +2
      
      nxyblock=nxblock*nyblock
      nblocks=nxblock*nyblock*nzblock
      
      nxblock_d=nxblock
      nyblock_d=nyblock
      nzblock_d=nzblock
      
      nxyblock_d=nxyblock
      nblocks_d=nblocks

#if 1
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
#endif
      
   
   endsubroutine setup_cuda
   
   ! Debug helper: launches one of the test kernels below, which print the indices of selected
   ! nodes to check the mapping between threads, nodes and tiles. It is not called during a run.
   subroutine test_LB_cuda

   implicit none
      
!  if(myrank==0)write(6,*)'step ',step, __LINE__ , __FILE__
   !$acc wait
   istat = cudaDeviceSynchronize
       
   !$acc host_data use_device(myrank,nx,ny,nz,coords)
   !call test_LB_kernel_shared_x<<<dimGridx, dimBlockshared>>>(myrank,nx,ny,nz,coords)
   !call test_LB_kernel_shared_y<<<dimGridy, dimBlockshared>>>(myrank,nx,ny,nz,coords)
   !call test_LB_kernel_shared_z<<<dimGridz, dimBlockshared>>>(myrank,nx,ny,nz,coords)
   call  test_LB_kernel_shared_internal<<<dimGridInt, dimBlockshared>>>(myrank,nx,ny,nz,coords)
   !call test_LB_kernel_shared<<<dimGrid, dimBlockshared>>>(myrank,nx,ny,nz,coords)
   !call test_LB_kernel_halo<<<dimGridhalo,dimBlockhalo>>>(myrank,nx,ny,nz,coords)
   !$acc end host_data
   
   end subroutine test_LB_cuda
   
    
   subroutine printDeviceProperties(prop,iu,num)
      
          use cudafor
          type(cudadeviceprop) :: prop
          integer,intent(in) :: iu,num 
          real(kind=db), parameter :: convG=1024.0_db*1024.0_db*1024.0_db
          
          write(iu,907)"                                                                               "
          write(iu,907)"*****************************GPU FEATURE MONITOR*******************************"
          write(iu,907)"                                                                               "
          
          write (iu,900) "Device Number: "      ,num
          write (iu,901) "Device Name: "        ,trim(prop%name)
          write (iu,903) "Total Global Memory: ",real(prop%totalGlobalMem)/convG," Gbytes"
          write (iu,902) "sharedMemPerBlock: "  ,prop%sharedMemPerBlock," bytes"
          write (iu,900) "regsPerBlock: "       ,prop%regsPerBlock
          write (iu,900) "warpSize: "           ,prop%warpSize
          write (iu,900) "maxThreadsPerBlock: " ,prop%maxThreadsPerBlock
          write (iu,904) "maxThreadsDim: "      ,prop%maxThreadsDim
          write (iu,904) "maxGridSize: "        ,prop%maxGridSize
          write (iu,903) "ClockRate: "          ,real(prop%clockRate)/1e6," GHz"
          write (iu,902) "Total Const Memory: " ,prop%totalConstMem," bytes"
          write (iu,905) "Compute Capability Revision: ",prop%major,prop%minor
          write (iu,902) "TextureAlignment: "   ,prop%textureAlignment," bytes"
          write (iu,906) "deviceOverlap: "      ,prop%deviceOverlap
          write (iu,900) "multiProcessorCount: ",prop%multiProcessorCount
          write (iu,906) "integrated: "         ,prop%integrated
          write (iu,906) "canMapHostMemory: "   ,prop%canMapHostMemory
          write (iu,906) "ECCEnabled: "         ,prop%ECCEnabled
          write (iu,906) "UnifiedAddressing: "  ,prop%unifiedAddressing
          write (iu,900) "L2 Cache Size: "      ,prop%l2CacheSize
          write (iu,900) "maxThreadsPerSMP: "   ,prop%maxThreadsPerMultiProcessor
          
          write(iu,907)"                                                                               "
          write(iu,907)"*******************************************************************************"
          write(iu,907)"                                                                               "
          
          900 format (a,i0)
          901 format (a,a)
          902 format (a,i0,a)
          903 format (a,f16.8,a)
          904 format (a,2(i0,1x,'x',1x),i0)
          905 format (a,i0,'.',i0)
          906 format (a,l0)
          907 format (a)
          
          return
      
  end subroutine printDeviceProperties
   



   !****************************************************************************!


 attributes(global) subroutine test_LB_kernel(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock

      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      
      myblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==1 .and. gj==1 .and. gk==31)then
        write(*,*)'i',gi,gj,gk,myblock,myrank
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
     
      
 end subroutine test_LB_kernel
 
 attributes(global) subroutine test_LB_kernel_shared(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock
      integer :: li,lj,lk
      integer :: xblock,yblock,zblock
      
      li = threadIdx%x-1
      lj = threadIdx%y-1
      lk = threadIdx%z-1

      i = (blockIdx%x-1) * TILE_DIMx + li
      j = (blockIdx%y-1) * TILE_DIMy + lj
      k = (blockIdx%z-1) * TILE_DIMz + lk
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      
      xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
	  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==1 .and. gj==1 .and. gk==36)then
        write(*,*)'i',gi,gj,gk,myrank,lk
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
     
      
 end subroutine test_LB_kernel_shared 
 
 attributes(global) subroutine test_LB_kernel_shared_internal(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock
      integer :: li,lj,lk
      integer :: xblock,yblock,zblock
      
      li = threadIdx%x-1
      lj = threadIdx%y-1
      lk = threadIdx%z-1

      i = (blockIdx%x) * TILE_DIMx + li
      j = (blockIdx%y) * TILE_DIMy + lj
      k = (blockIdx%z) * TILE_DIMz + lk
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      
      xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
	  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      
      !if(myblock<344)then
      if(gi==17 .and. gj==17 .and. gk==17)then
        write(*,*)'i',li,lj,lk,myrank
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
     
      
 end subroutine test_LB_kernel_shared_internal 
 
 attributes(global) subroutine test_LB_kernel_shared_z(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock
      integer :: li,lj,lk
      integer :: xblock,yblock,zblock
      
      li = threadIdx%x-1
      lj = threadIdx%y-1
      lk = threadIdx%z-1

      i = (blockIdx%x-1) * TILE_DIMx + li
      j = (blockIdx%y-1) * TILE_DIMy + lj
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      
      xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
	  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
	  
	  
	  k = lk
	  gk=nz*coords(3)+k
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==1 .and. gj==1 .and. gk==38)then
        write(*,*)'asd',gi,gj,gk,myrank,lk
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
     
      k = ((nzblock_d-2)-1) * TILE_DIMz + lk
	  gk=nz*coords(3)+k
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==1 .and. gj==1 .and. gk==36)then
        write(*,*)'asf',gi,gj,gk,myrank,lk
      endif
      
 end subroutine test_LB_kernel_shared_z 
 
 attributes(global) subroutine test_LB_kernel_shared_y(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock
      integer :: li,lj,lk
      integer :: xblock,yblock,zblock
      
      li = threadIdx%x-1
      lj = threadIdx%y-1
      lk = threadIdx%z-1

      i = (blockIdx%x-1) * TILE_DIMx + li + TILE_DIMx
      k = (blockIdx%z-1) * TILE_DIMz + lk
      
      gi=nx*coords(1)+i
      gk=nz*coords(3)+k
      
      xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
	  
	  
      j = lj
      gj=ny*coords(2)+j
      yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==8 .and. gj==6 .and. gk==1)then
        write(*,*)'i',gi,gj,gk,myrank,li
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
 
      j = ((nyblock_d-2)-1) * TILE_DIMy + lj
      gj=ny*coords(2)+j
      yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==5 .and. gj==5 .and. gk==1)then
        write(*,*)'ii',gi,gj,gk,myrank,lj
      endif     
      
 end subroutine test_LB_kernel_shared_y
 
 attributes(global) subroutine test_LB_kernel_shared_x(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock
      integer :: li,lj,lk
      integer :: xblock,yblock,zblock
      
      li = threadIdx%x-1
      lj = threadIdx%y-1
      lk = threadIdx%z-1

      
      j = (blockIdx%y-1) * TILE_DIMy + lj + TILE_DIMy
      k = (blockIdx%z-1) * TILE_DIMz + lk + TILE_DIMz
      !if(myrank==0)write(*,*)'debug',j
      
     
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      
      
	  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
	  
	  i = li
	  gi=nx*coords(1)+i
	  xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==1 .and. gj==8 .and. gk==8)then
        write(*,*)'i',gi,gj,gk,lj,lk
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
 
	  i = ((nxblock_d-2)-1) * TILE_DIMx + li
	  gi=nx*coords(1)+i
	  xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock<344)then
      if(gi==1 .and. gj==1 .and. gk==36)then
        write(*,*)'i',gi,gj,gk,myrank,lk
      endif     
      
 end subroutine test_LB_kernel_shared_x 
 
 attributes(global) subroutine test_LB_kernel_halo(myrank,nx,ny,nz,coords)
      implicit none
      
      integer :: myrank,nx,ny,nz
      integer, dimension(3) :: coords
      
      integer :: i,j,k,gi,gj,gk,myblock
      integer :: xblock,yblock,zblock

      i = (blockIdx%x-2) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-2) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-2) * TILE_DIMz + threadIdx%z
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      
      xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
	  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
	  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
      
      myblock=(xblock-1)+(yblock-1)*nxblock_d+(zblock-1)*nxyblock_d+1
      
      !if(myblock==20 .and. myrank==1)then
      !if(blockIdx%x==1 .and. blockIdx%y==1 .and. blockIdx%z==1)then
      if(gi==1 .and. gj==1 .and. gk==31)then
        write(*,*)'e',gi,gj,gk,myblock,myrank
      endif
     !if(gi==1) write(*,*)'debug',i,j,k,phi(i,j,k)
     
     !phi_old(i,j,k)=phi(i,j,k)
     
      
 end subroutine test_LB_kernel_halo
 
 ! Interface geometry (TWOCOMPONENT; otherwise the wrappers do nothing). The kernels read phi from
 ! phifields_s, including the halo, and store the unit normal n, |grad phi| and phi (1-phi) n in
 ! auxfields (fields 1-3, 4 and 5-7) and the Laplacian of phi in locauxfields (field 1).
 ! compute_norm_interface_cuda processes all tiles; the _int and _ext variants process the
 ! interior and the face tiles, so that the halo exchange of auxfields can overlap the interior
 ! computation (ASYNCMPI).
 subroutine compute_norm_interface_cuda(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(step &
       !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
       !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       call compute_norm_interface_kernel<<<dimGrid, dimBlock>>>(step, &
        iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
        ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       !$acc end host_data
         
      
       istat = cudaGetLastError()
       if (istat/= cudaSuccess) then
         if(myrank==0) then
           write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
           write(6,*) cudaGetErrorString(istat)
         endif
         call doerror(6,'ERROR in compute_norm_interface_cuda (launch)')
       endif
      
       istat = cudaDeviceSynchronize()
       if (istat /= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in compute_norm_interface_cuda (sync)')
       endif
       !$acc wait 
#endif
      
      return
      
 endsubroutine compute_norm_interface_cuda
 
 subroutine compute_norm_interface_cuda_int(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize
      if(ldodimGridInt)then
!$acc host_data use_device(step &
       !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
       !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
	   call compute_norm_interface_kernel_int<<<dimGridInt, dimBlock>>>(step, &
        iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
        ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       !$acc end host_data
        
       istat = cudaGetLastError()
       if (istat/= cudaSuccess) then
         if(myrank==0) then
           write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
           write(6,*) cudaGetErrorString(istat)
         endif
         call doerror(6,'ERROR in compute_norm_interface_cuda_int (launch)')
       endif
      
       istat = cudaDeviceSynchronize()
       if (istat /= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in compute_norm_interface_cuda_int (sync)')
       endif
       !$acc wait  
       endif
#endif
      
      return
      
 endsubroutine compute_norm_interface_cuda_int
 
 subroutine compute_norm_interface_cuda_ext(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

       !$acc host_data use_device(step &
       !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
       !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
	   call compute_norm_interface_kernel_zminus<<<dimGridz, dimBlock>>>(step, &
        iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
        ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       !$acc end host_data
          
        
       istat = cudaGetLastError()
       if(istat/= cudaSuccess) then
         if(myrank==0) then
           write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
           write(6,*) cudaGetErrorString(istat)
         endif
         call doerror(6,'ERROR in compute_norm_interface_kernel_zminus (launch)')
       endif
      
       istat = cudaDeviceSynchronize()
       if(istat /= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in compute_norm_interface_kernel_zminus (sync)')
       endif
       !$acc wait
       if(ldodimGridz_twice)then
       !$acc host_data use_device(step &
       !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
       !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       call compute_norm_interface_kernel_zplus<<<dimGridz, dimBlock>>>(step, &
        iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
        ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       !$acc end host_data
       
          
       istat = cudaGetLastError()
       if(istat/= cudaSuccess) then
         if(myrank==0) then
           write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
           write(6,*) cudaGetErrorString(istat)
         endif
         call doerror(6,'ERROR in compute_norm_interface_kernel_zplus (launch)')
       endif
      
       istat = cudaDeviceSynchronize()
       if(istat /= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in compute_norm_interface_kernel_zplus (sync)')
       endif
       !$acc wait 
       endif
       
	   if(ldodimGridy)then
         !$acc host_data use_device(step &
         !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
         !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)	    
	     call compute_norm_interface_kernel_yminus<<<dimGridy, dimBlock>>>(step, &
          iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
          ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
         !$acc end host_data
             

         istat = cudaGetLastError()
         if(istat/= cudaSuccess) then
           if(myrank==0) then
             write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
             write(6,*) cudaGetErrorString(istat)
           endif
           call doerror(6,'ERROR in compute_norm_interface_kernel_yminus (launch)')
         endif
      
         istat = cudaDeviceSynchronize()
         if(istat /= cudaSuccess) then
          if(myrank==0) then
            write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
            write(6,*) cudaGetErrorString(istat)
          endif
          call doerror(6,'ERROR in compute_norm_interface_kernel_yminus (sync)')
         endif
         !$acc wait
       endif
              
       if(ldodimGridy .and. ldodimGridy_twice)then
         !$acc host_data use_device(step &
         !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
         !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
         call compute_norm_interface_kernel_yplus<<<dimGridy, dimBlock>>>(step, &
          iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
          ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
         !$acc end host_data
            

         istat = cudaGetLastError()
         if(istat/= cudaSuccess) then
           if(myrank==0) then
             write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
             write(6,*) cudaGetErrorString(istat)
           endif
           call doerror(6,'ERROR in compute_norm_interface_kernel_yplus (launch)')
         endif
         
         istat = cudaDeviceSynchronize()
         if(istat /= cudaSuccess) then
          if(myrank==0) then
            write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
            write(6,*) cudaGetErrorString(istat)
          endif
          call doerror(6,'ERROR in compute_norm_interface_kernel_yplus (sync)')
         endif
         !$acc wait 
       endif
              
	   if(ldodimGridx)then
         !$acc host_data use_device(step &
         !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
         !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
	     call compute_norm_interface_kernel_xminus<<<dimGridx, dimBlock>>>(step, &
          iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
          ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
         !$acc end host_data
            

         istat = cudaGetLastError()
         if(istat/= cudaSuccess) then
           if(myrank==0) then
             write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
             write(6,*) cudaGetErrorString(istat)
           endif
           call doerror(6,'ERROR in compute_norm_interface_kernel_xminus (launch)')
         endif
      
         istat = cudaDeviceSynchronize()
         if(istat /= cudaSuccess) then
          if(myrank==0) then
            write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
            write(6,*) cudaGetErrorString(istat)
          endif
          call doerror(6,'ERROR in compute_norm_interface_kernel_xminus (sync)')
         endif
         !$acc wait 
       endif
              
       if(ldodimGridx .and. ldodimGridx_twice)then
         !$acc host_data use_device(step &
         !$acc& ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b &
         !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
         call compute_norm_interface_kernel_xplus<<<dimGridx, dimBlock>>>(step, &
          iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid,rho_r,rho_b, &
          ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
         !$acc end host_data
             

         istat = cudaGetLastError()
         if(istat/= cudaSuccess) then
           if(myrank==0) then
             write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
             write(6,*) cudaGetErrorString(istat)
           endif
           call doerror(6,'ERROR in compute_norm_interface_kernel_xplus (launch)')
         endif
      
         istat = cudaDeviceSynchronize()
         if(istat /= cudaSuccess) then
          if(myrank==0) then
            write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
            write(6,*) cudaGetErrorString(istat)
          endif
          call doerror(6,'ERROR in compute_norm_interface_kernel_xplus (sync)')
         endif
         !$acc wait
       endif       
    
#endif
      
      return
      
 endsubroutine compute_norm_interface_cuda_ext
   
 ! div(phi (1-phi) n), computed from auxfields 5-7 and stored in locauxfields field 2
 ! (TWOCOMPONENT only).
 subroutine compute_div_theta_n(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s

      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(flop,nx,ny,nz,coords,isfluid &
#ifndef CSF
       !$acc& ,lapmu &
#endif
       !$acc& ,rho_r,rho_b,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       call compute_div_theta_n_kernel<<<dimGrid, dimBlock>>>(flop,nx,ny,nz,coords,isfluid, &
        rho_r,rho_b,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields &
#ifndef CSF
        ,lapmu,merge(1,0,lplc) &
#endif
        )
!$acc end host_data
      istat = cudaDeviceSynchronize
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in compute_div_theta_n')
      endif
      !$acc wait        
#endif
      
      return
      
   endsubroutine compute_div_theta_n 

   ! phase_link_closure_cuda (link-closure path, lplc): launches phase_link_closure_kernel on the
   ! nplc listed fluid nodes next to a non-fluid node (one thread per node, 128 per block), after
   ! compute_div_theta_n and before the kernels that read locauxfields 1-2. Nothing is launched on
   ! a rank without such nodes, nor on the previous-closure path (nplc = 0).
   subroutine phase_link_closure_cuda(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#ifdef TWOCOMPONENT
      integer :: nthr,nblk

      if(.not. lplc .or. nplc<=0)return
      nthr=128
      nblk=(nplc+nthr-1)/nthr
      !$acc wait
      istat = cudaDeviceSynchronize
!$acc host_data use_device(plc_node,phifields_s,auxfields,locauxfields)
      call phase_link_closure_kernel<<<nblk,nthr>>>(nplc,plc_node,phifields_s,auxfields,locauxfields)
!$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in phase_link_closure_cuda')
      endif
      istat = cudaDeviceSynchronize
      if (istat/= cudaSuccess) call doerror(6,'ERROR in phase_link_closure_cuda (execution)')
      !$acc wait
#endif
      return
   endsubroutine phase_link_closure_cuda

   ! CSF surface tension: curvature from the normals in auxfields, and force
   ! sigma * curvature * n * |grad phi| stored in forces; moments_LB_kernel adds it to the force.
#ifdef CSF
   subroutine compute_csf_force

      implicit none
      !$acc wait
      istat=cudaDeviceSynchronize()
      !$acc host_data use_device(nx,ny,nz,isfluid,sigma,ntotauxfields,ntotforces,auxfields,forces)
      call compute_csf_force_kernel<<<dimGrid,dimBlock>>>(nx,ny,nz,isfluid,sigma, &
       ntotauxfields,ntotforces,auxfields,forces)
      !$acc end host_data
      istat=cudaDeviceSynchronize()
      istat=cudaGetLastError()
      if(istat /= cudaSuccess)then
         if(myrank==0)write(6,*)cudaGetErrorString(istat)
         call doerror(6,'ERROR in compute_csf_force')
      endif
      !$acc wait
   endsubroutine compute_csf_force
#endif
      
   ! REPULSIVE_FLUX (TWOCOMPONENT only): thinfilm_scan_mark_kernel and repulsive_flux_normal_kernel,
   ! see lb_cuda_repulsive_module.f90. Without REPULSIVE_FLUX these wrappers do nothing.
   subroutine thinfilm_scan_mark_cuda(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
 
   
#if defined(TWOCOMPONENT) && defined(REPULSIVE_FLUX)
      !$acc wait
      istat = cudaDeviceSynchronize


!$acc host_data use_device(flop,nx,ny,nz,coords,q_th,win,cosOppT,pwr,A_rep,isfluid,rep_mask &
       !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       call thinfilm_scan_mark_kernel<<<dimGrid, dimBlock>>>(flop,nx,ny,nz,coords,q_th,win,cosOppT,pwr,A_rep,isfluid, &
        rep_mask,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
!$acc end host_data
      istat = cudaDeviceSynchronize
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in thinfilm_scan_mark_cuda')
      endif
      !$acc wait        
#endif

   
      return
      
   endsubroutine thinfilm_scan_mark_cuda
   
   subroutine repulsive_flux_normal_cuda(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
 
   
#if defined(TWOCOMPONENT) && defined(REPULSIVE_FLUX)
      !$acc wait
      istat = cudaDeviceSynchronize


!$acc host_data use_device(flop,nx,ny,nz,coords,width,q_th,win,cosOppT,pwr,A_rep,isfluid,rep_mask &
       !$acc& ,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
       call repulsive_flux_normal_kernel<<<dimGrid, dimBlock>>>(flop,nx,ny,nz,coords,width,q_th,win,cosOppT,pwr,A_rep,isfluid, &
        rep_mask,ntotphifields,ntotauxfields,ntotlocauxfields,phifields_s,auxfields,locauxfields)
!$acc end host_data
      istat = cudaDeviceSynchronize
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in repulsive_flux_normal_cuda')
      endif
      !$acc wait        
#endif

   
      return
      
   endsubroutine repulsive_flux_normal_cuda
 
 ! Moment update before the collision (not used with FUSED_MOMENTS). moments_LB_kernel computes
 ! the force on every fluid node (body force and the model-dependent terms of TWOCOMPONENT
 ! and MULTIHIT), adds half the force per unit density to the velocity and
 ! (u F + F u)/(2 rho) to the second-order moments of hfields_s in place, and stores in forces the
 ! force used by the fused kernel. hfields_old is the other buffer: only its velocity, the
 ! velocity of the previous time step, is read (DENSRATIO viscous term).
 ! moments_LB_cuda processes all tiles; moments_LB_cuda_int and moments_LB_cuda_ext launch the
 ! interior and face variants used with ASYNCMPI (see the module header).
 subroutine moments_LB_cuda(hfields_old,hfields_s &
#ifdef TWOCOMPONENT    
  ,phifields_s &
#endif 
 )

      implicit none
      
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_old,hfields_s
#ifdef TWOCOMPONENT          
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif 

!      if(myrank==0)write(6,*)'step ',step, __LINE__ , __FILE__
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)
       call moments_LB_kernel<<<dimGrid, dimBlock>>>(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
!$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_int (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_int (sync)')
      endif
      
      !$acc wait        
      
   endsubroutine moments_LB_cuda
   
   subroutine moments_LB_cuda_int(hfields_old,hfields_s &
#ifdef TWOCOMPONENT    
  ,phifields_s &
#endif 
 )

      implicit none
      
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_old,hfields_s
#ifdef TWOCOMPONENT          
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif 

!      if(myrank==0)write(6,*)'step ',step, __LINE__ , __FILE__
      !$acc wait
      istat = cudaDeviceSynchronize
      if(ldodimGridInt)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)
       
       call moments_LB_kernel_int<<<dimGridInt, dimBlock>>>(step &
        ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	    ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
        ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
        ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	    ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	    ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
	   !$acc end host_data
      endif
      
            
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_int (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_int (sync)')
      endif
      !$acc wait        
      
   endsubroutine moments_LB_cuda_int
   
   subroutine moments_LB_cuda_ext(hfields_old,hfields_s &
#ifdef TWOCOMPONENT    
  ,phifields_s &
#endif 
 )

      implicit none
      
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_old,hfields_s
#ifdef TWOCOMPONENT          
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif 

!      if(myrank==0)write(6,*)'step ',step, __LINE__ , __FILE__
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)
       
       call moments_LB_kernel_zminus<<<dimGridz, dimBlock>>>(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_zminus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_zminus (sync)')
      endif
      !$acc wait  
      
      if(ldodimGridz_twice)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)      
      call moments_LB_kernel_zplus<<<dimGridz, dimBlock>>>(step &
       ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_zplus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_zplus (sync)')
      endif
      !$acc wait  
      endif
      
	  if(ldodimGridy)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)  
	    call moments_LB_kernel_yminus<<<dimGridy, dimBlock>>>(step &
	   ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_yminus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_yminus (sync)')
      endif
      !$acc wait  
      endif
      
      if(ldodimGridy .and. ldodimGridy_twice)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)  
        call moments_LB_kernel_yplus<<<dimGridy, dimBlock>>>(step &
       ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
      !$acc end host_data
            
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_yplus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_yplus (sync)')
      endif
      !$acc wait  
      endif
      
      if(ldodimGridx)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)  
        call moments_LB_kernel_xminus<<<dimGridx, dimBlock>>>(step &
	   ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_xminus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_xminus (sync)')
      endif
      !$acc wait  
      endif
      
      if(ldodimGridx .and. ldodimGridx_twice)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
       !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &
#endif   
       !$acc& ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
#if defined(TWOCOMPONENT) && !defined(CSF)
       !$acc& ,lapmu &
#endif
       !$acc& ,hfields_old,hfields_s,auxfields,locauxfields,forces)  
        call moments_LB_kernel_xplus<<<dimGridx, dimBlock>>>(step &
       ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &   
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,beta,kapp,sigma,sharp_c,tau_diff,phifields_s &       
#endif  
	   ,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_old,hfields_s &
#ifdef TWOCOMPONENT 	   
	   ,auxfields,locauxfields &
#ifndef CSF
	   ,lapmu,merge(1,0,lplc) &
#endif
#endif
	   ,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in moments_LB_cuda_xplus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in moments_LB_cuda_xplus (sync)')
      endif
      !$acc wait  
      endif

        
      
   endsubroutine moments_LB_cuda_ext

   ! Fused collide-and-stream step (docs/FUSED_KERNELS.md): the kernel reads the moments of
   ! hfields_in on each tile and its one-node halo, and writes the post-streaming moments of the
   ! tile nodes into hfields_out. The kernel is chosen at compile time: fused_LB_kernel_h or
   ! fused_LB_kernel_bb_h for high-order D3Q27, fused_LB_kernel or fused_LB_kernel_bb otherwise,
   ! the _bb variants with BOUNCE_BACK. It runs one block of TILE_DIMx*TILE_DIMy*TILE_DIMz threads
   ! per tile (dimGrid, dimBlock) with nbytesf bytes of dynamic shared memory. More than 48 KB per
   ! block must be requested explicitly, so at the first call the limit is raised to nbytesf with
   ! cudaFuncSetAttribute and the largest shared-memory carveout is preferred; the run stops if
   ! the GPU cannot provide the memory. With FUSED_MOMENTS the kernel also applies the moment
   ! update of moments_LB_kernel.
   subroutine fused_LB_cuda(hfields_in,hfields_out &
#ifdef TWOCOMPONENT    
   ,phifields_s &
#endif   
   )

      implicit none
      
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_in,hfields_out
#ifdef TWOCOMPONENT       
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif
      ! nbytesf is in bytes: the kind db (4 or 8) is used as the size of a real of the arithmetic
      ! precision.
#if defined(HIGHORDER) && (LATTICE == 27)
      ! ten second-order coefficients, u and (1-omega) Pi_neq of the tile and its halo in dynamic
      ! shared memory, later reused for the seventeen high-order coefficients
      integer, parameter :: nbytesf=19*(TILE_DIMx+2)*(TILE_DIMy+2)*(TILE_DIMz+2)*db
#else
      ! the ten post-collision Hermite coefficients of the tile and its halo in dynamic shared memory
      integer, parameter :: nbytesf=10*(TILE_DIMx+2)*(TILE_DIMy+2)*(TILE_DIMz+2)*db
#endif
      logical, save :: lfused_set=.false.
#ifdef LBFAST_CUDA_CPP
      integer(c_int) :: ierr_cpp,cver,rver
      integer(c_intptr_t), save :: probe_addr(4)
      logical, save :: lfirst_launch=.true.
#endif
      
!      if(myrank==0)write(6,*)'step ',step, __LINE__ , __FILE__
      !$acc wait
      istat = cudaDeviceSynchronize
#ifdef LBFAST_CUDA_CPP
      ! C++ backend: at the first call, the CUDA version of the backend against the runtime linked by
      ! nvfortran, the run-time scope (fully periodic domains only so far), then the same setup of
      ! the shared memory and of the carveout in the backend
      if(.not. lfused_set)then
        istat = lbfast_backend_versions(cver,rver)
        if(myrank==0)then
          write(6,'(a,i0,a,i0)')'C++ CUDA backend (LBFAST_BACKEND=cuda_cpp): compiled with CUDA ',cver, &
           ', CUDA runtime ',rver
          call flush(6)
        endif
        if(istat /= cudaSuccess .or. rver < cver)call doerror(6,'the C++ CUDA backend was compiled '// &
         'with a newer CUDA toolkit than the CUDA runtime linked by nvfortran')
        if(pbc_x /= 1 .or. pbc_y /= 1 .or. pbc_z /= 1)call doerror(6,'LBFAST_BACKEND=cuda_cpp is '// &
         'verified only on fully periodic domains (pbc_x = pbc_y = pbc_z = 1); use the default backend')
        istat = lbfast_fused_lb_setup(int(nbytesf,c_int))
        if(istat /= cudaSuccess)call doerror(6,'the fused collide-and-stream kernel needs more shared '// &
         'memory per block than this GPU provides')
        lfused_set=.true.
      endif
#else
      if(.not. lfused_set)then
        ! allow more than 48 KB of dynamic shared memory and prefer the largest shared carveout
#if defined(HIGHORDER) && (LATTICE == 27) && defined(BOUNCE_BACK)
        istat = cudaFuncSetAttribute(fused_LB_kernel_bb_h,cudaFuncAttributeMaxDynamicSharedMemorySize,nbytesf)
#elif defined(HIGHORDER) && (LATTICE == 27)
        istat = cudaFuncSetAttribute(fused_LB_kernel_h,cudaFuncAttributeMaxDynamicSharedMemorySize,nbytesf)
#elif defined(BOUNCE_BACK)
        istat = cudaFuncSetAttribute(fused_LB_kernel_bb,cudaFuncAttributeMaxDynamicSharedMemorySize,nbytesf)
#else
        istat = cudaFuncSetAttribute(fused_LB_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,nbytesf)
#endif
        if(istat /= cudaSuccess)call doerror(6,'the fused collide-and-stream kernel needs more shared '// &
         'memory per block than this GPU provides')
#if defined(HIGHORDER) && (LATTICE == 27) && defined(BOUNCE_BACK)
        istat = cudaFuncSetAttribute(fused_LB_kernel_bb_h,cudaFuncAttributePreferredSharedMemoryCarveout,100)
#elif defined(HIGHORDER) && (LATTICE == 27)
        istat = cudaFuncSetAttribute(fused_LB_kernel_h,cudaFuncAttributePreferredSharedMemoryCarveout,100)
#elif defined(BOUNCE_BACK)
        istat = cudaFuncSetAttribute(fused_LB_kernel_bb,cudaFuncAttributePreferredSharedMemoryCarveout,100)
#else
        istat = cudaFuncSetAttribute(fused_LB_kernel,cudaFuncAttributePreferredSharedMemoryCarveout,100)
#endif
        lfused_set=.true.
      endif
#endif

#ifdef LBFAST_CUDA_CPP
      ! C++ backend: the launcher receives the device addresses of the same arrays and the same launch
      ! configuration, and launches on the default stream of CUDA Fortran; it returns the status of
      ! cudaGetLastError after the launch
      !$acc host_data use_device(isfluid,hfields_in,hfields_out,forces)
      ierr_cpp = lbfast_fused_lb_launch(isfluid,hfields_in,hfields_out,forces,omega,fx,fy,fz, &
       nx,ny,nz,nbuff,nxblock,nyblock,nzblock,dimGrid%x,dimGrid%y,dimGrid%z, &
       dimBlock%x,dimBlock%y,dimBlock%z,int(nbytesf,c_int), &
       int(cudaforGetDefaultStream(),kind=c_intptr_t))
      !$acc end host_data
#else
!$acc host_data use_device(step,iprobe,jprobe,kprobe,flip,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
	   !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma,phifields_s &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif   
       !$acc& ,visc1,omega,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       !$acc& ,hfields_in,hfields_out,auxfields,locauxfields,forces)
#if defined(HIGHORDER) && (LATTICE == 27) && defined(BOUNCE_BACK)
      call fused_LB_kernel_bb_h<<<dimGrid,dimBlock,nbytesf>>>(step &
#elif defined(HIGHORDER) && (LATTICE == 27)
      call fused_LB_kernel_h<<<dimGrid,dimBlock,nbytesf>>>(step &
#elif defined(BOUNCE_BACK)
      call fused_LB_kernel_bb<<<dimGrid,dimBlock,nbytesf>>>(step &
#else
      call fused_LB_kernel<<<dimGrid,dimBlock,nbytesf>>>(step &
#endif
       ,iprobe,jprobe,kprobe,flip,flop,nx,ny,nz,coords,isfluid &  
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma,phifields_s &
#ifdef MONOD
	   ,mu_max,Ks &
#endif
#endif   
       ,visc1,omega,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_in,hfields_out, &
#ifdef TWOCOMPONENT 
	   auxfields,locauxfields, &
#endif   
	   forces)

      !$acc end host_data
#endif
      ! The GPU power is sampled while the kernel runs (before the synchronization below), once every
      ! stamp_term steps; integrator integrates it over time.
#if defined(_NVML) && defined(GETPOWER)
      if(mod(step-1,stamp_term).eq.0)then 
        p_mw = get_gpu_power_index(mydev_c)
      endif
#endif

      
#ifdef LBFAST_CUDA_CPP
      istat = ierr_cpp
#else
      istat = cudaGetLastError()         ! or cudaPeekAtLastError
#endif
      if (istat /= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'launch error at ', __LINE__, ' file ', __FILE__
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in fused_LB_cuda (launch)')
      endif
    
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in fused_LB_cuda (sync)')
      endif
      !$acc wait
      
#ifdef LBFAST_CUDA_CPP
      ! interface probe (cuda_cpp_probe): the addresses received by the launcher at its first call
      ! must be those that the probe received for the same arrays
      if(lcpp_probe .and. lfirst_launch)then
        istat = lbfast_fused_lb_last_pointers(probe_addr)
        call cuda_cpp_probe_launch(probe_addr)
      endif
      lfirst_launch=.false.
#endif

      
   end subroutine fused_LB_cuda

#ifdef LBFAST_CUDA_CPP
   ! Interface probe of the C++ backend (docs/CUDA_CPP_BACKEND.md), run once before the time loop
   ! when the environment variable LBFAST_CUDA_CPP_PROBE is 1; without it the routine returns at
   ! once. hfields_a and hfields_b are hfields_flip and hfields_flop, as the integrator passes them
   ! to fused_LB_cuda at the first step. At eight nodes of the subdomain, interior and halo (corner
   ! tiles included), it checks with sentinel values that the C functions of the backend receive
   ! the device addresses of the existing arrays and address them with the Fortran layout, and that
   ! no field goes through the host:
   !   1. inside host_data use_device the four arrays (isfluid, hfields_a, hfields_b, forces) reach C
   !      as device memory of this rank's GPU, at addresses different from the host copies;
   !   2. reads: the values that a GPU kernel of the backend reads, with the index functions of the
   !      fused kernel, at all components of the eight nodes of hfields_a, hfields_b, forces and
   !      isfluid equal bit for bit the values of the host copies (hfields after update host)
   !      indexed in Fortran;
   !   3. writes: distinct sentinels written by the backend into hfields_b, forces and isfluid on
   !      the GPU leave the host copies unchanged, appear at the same Fortran indices after update
   !      host, and nowhere else (whole arrays compared);
   !   4. the original values are written back on the GPU by the backend and read back, and the
   !      host copies of forces and isfluid are restored, so the run continues from its state;
   !   5. at its first call, the launcher of the fused kernel receives the addresses of point 1
   !      (cuda_cpp_probe_launch, called by fused_LB_cuda).
   ! Every rank prints one line per check set; a failure stops the run.
   subroutine cuda_cpp_probe(hfields_a,hfields_b)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_a,hfields_b
      integer, parameter :: nnod=8, nph=nnod*nhfields, npf=nnod*nforces
      integer :: nodes(3,nnod)
      integer(c_int) :: posh(4,nph),posf(4,npf),posi(4,nnod)
      real(c_float) :: va(nph),vb(nph),vf(npf),sh(nph),sf(npf),dumf(nph)
      real(c_float) :: origb(nph),origf(npf)
      integer(c_int8_t) :: iva(nph),ivb(nph),ivf(npf),ivi(nnod),sisi(nnod),origi(nnod),dumi(nph)
      integer(c_intptr_t) :: addr(4),hostaddr(4),stream
      integer(c_int) :: mtype(4),mdev(4),ierr(16)
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: saveb,savef
      integer(kind=isf), allocatable, dimension(:,:,:) :: savei
      character(len=16) :: envval
      integer :: n,m,f,ilen,istatus,myblock,ii,jj,kk
      integer :: naddr,nra,nrb,nrf,nri,nhost,nsent,nstray,nrest
      logical :: lok

      envval=' '
      call get_environment_variable('LBFAST_CUDA_CPP_PROBE',envval,ilen,istatus)
      if(istatus /= 0 .or. trim(envval) /= '1')return
      lcpp_probe=.true.
      stream=int(cudaforGetDefaultStream(),kind=c_intptr_t)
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
          sh(m)=-real(1000+m,kind=c_float)
        enddo
        do f=1,nforces
          m=(n-1)*nforces+f
          posf(:,m)=(/nodes(1,n),nodes(2,n),nodes(3,n),f/)
          sf(m)=-real(5000+m,kind=c_float)
        enddo
        posi(:,n)=(/nodes(1,n),nodes(2,n),nodes(3,n),1/)
        sisi(n)=int(10+n,kind=c_int8_t)
      enddo

      !$acc wait
      istat=cudaDeviceSynchronize()
      ! host copies of the moments from the GPU (they are not used on the host during the run)
      !$acc update host(hfields_a,hfields_b)

      ! 1. addresses received by C inside host_data use_device
      !$acc host_data use_device(isfluid,hfields_a,hfields_b,forces)
      ierr(1)=lbfast_backend_pointer_info(isfluid,addr(1),mtype(1),mdev(1))
      ierr(2)=lbfast_backend_pointer_info(hfields_a,addr(2),mtype(2),mdev(2))
      ierr(3)=lbfast_backend_pointer_info(hfields_b,addr(3),mtype(3),mdev(3))
      ierr(4)=lbfast_backend_pointer_info(forces,addr(4),mtype(4),mdev(4))
      !$acc end host_data
      hostaddr(1)=int(loc(isfluid),kind=c_intptr_t)
      hostaddr(2)=int(loc(hfields_a),kind=c_intptr_t)
      hostaddr(3)=int(loc(hfields_b),kind=c_intptr_t)
      hostaddr(4)=int(loc(forces),kind=c_intptr_t)
      cpp_probe_addr=addr
      naddr=0
      do n=1,4
        ! cudaMemoryTypeDevice = 2
        if(ierr(n) == 0 .and. mtype(n) == 2 .and. mdev(n) == mydev .and. addr(n) /= hostaddr(n))naddr=naddr+1
      enddo
      write(6,'(a,i0,a,i0,a,4(1x,z16),a,4(1x,z16),a,4(1x,i0),a,4(1x,i0))')'cuda_cpp probe rank ',myrank, &
       ': addresses on GPU device memory of this rank ',naddr,'/4; device',addr,'; host',hostaddr, &
       '; memory type',mtype,'; device',mdev

      ! 2. reads by the backend against the host copies indexed in Fortran
      !$acc host_data use_device(isfluid,hfields_a,hfields_b,forces)
      ierr(5)=lbfast_backend_probe_read(hfields_a,nhfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nph,posh,va,iva,stream)
      ierr(6)=lbfast_backend_probe_read(hfields_b,nhfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nph,posh,vb,ivb,stream)
      ierr(7)=lbfast_backend_probe_read(forces,nforces,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npf,posf,vf,ivf,stream)
      !$acc end host_data
      nra=0
      nrb=0
      nrf=0
      nri=0
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        if(same4(va(m),hfields_a(ii,jj,kk,posh(4,m),myblock)))nra=nra+1
        if(same4(vb(m),hfields_b(ii,jj,kk,posh(4,m),myblock)))nrb=nrb+1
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
      write(6,'(a,i0,a,8(i0,a))')'cuda_cpp probe rank ',myrank, &
       ': reads by the backend equal to the host copies: hfields_flip ',nra,'/',nph, &
       ', hfields_flop ',nrb,'/',nph,', forces ',nrf,'/',npf,', isfluid ',nri,'/',nnod

      ! 3. sentinel writes by the backend on the GPU: hfields_b and forces at all components of the
      ! eight nodes, isfluid at the eight nodes
      allocate(saveb,source=hfields_b)
      allocate(savef,source=forces)
      allocate(savei,source=isfluid)
      dumf=0.0_c_float
      dumi=0_c_int8_t
      !$acc host_data use_device(isfluid,hfields_b,forces)
      ierr(8)=lbfast_backend_probe_write(1,hfields_b,nhfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nph,posh,sh,dumi,stream)
      ierr(9)=lbfast_backend_probe_write(1,forces,nforces,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npf,posf,sf,dumi,stream)
      ierr(10)=lbfast_backend_probe_write(2,forces,nforces,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nnod,posi,dumf,sisi,stream)
      !$acc end host_data
      ! the host copies must still hold their values: the writes went to device memory only
      nhost=0
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        if(same4(hfields_b(ii,jj,kk,posh(4,m),myblock),saveb(ii,jj,kk,posh(4,m),myblock)))nhost=nhost+1
      enddo
      do m=1,npf
        call probe_tile(posf(:,m),myblock,ii,jj,kk)
        if(same4(forces(ii,jj,kk,posf(4,m),myblock),savef(ii,jj,kk,posf(4,m),myblock)))nhost=nhost+1
      enddo
      do n=1,nnod
        if(isfluid(nodes(1,n),nodes(2,n),nodes(3,n)) == savei(nodes(1,n),nodes(2,n),nodes(3,n)))nhost=nhost+1
      enddo
      ! after update host the sentinels must be at the Fortran indices of the positions
      !$acc update host(hfields_b,forces,isfluid)
      nsent=0
      do m=1,nph
        call probe_tile(posh(:,m),myblock,ii,jj,kk)
        if(same4(hfields_b(ii,jj,kk,posh(4,m),myblock),sh(m)))nsent=nsent+1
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
      nstray=count(transfer(hfields_b,0_c_int32_t,size(hfields_b)) /= transfer(saveb,0_c_int32_t,size(saveb)))
      nstray=nstray+count(transfer(forces,0_c_int32_t,size(forces)) /= transfer(savef,0_c_int32_t,size(savef)))
      nstray=nstray+count(isfluid /= savei)
      write(6,'(a,i0,5(a,i0),a)')'cuda_cpp probe rank ',myrank, &
       ': writes by the backend on the GPU: host copies unchanged before update host ',nhost,'/', &
       nph+npf+nnod,', sentinels at the Fortran indices after update host ',nsent,'/',nph+npf+nnod, &
       ', other elements changed ',nstray,' (whole arrays)'

      ! 4. original values back on the GPU through the backend, then read back by the backend; host
      ! copies: forces and isfluid as before the probe, hfields_b equal to the GPU
      !$acc host_data use_device(isfluid,hfields_b,forces)
      ierr(11)=lbfast_backend_probe_write(1,hfields_b,nhfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nph,posh,origb,dumi,stream)
      ierr(12)=lbfast_backend_probe_write(1,forces,nforces,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npf,posf,origf,dumi,stream)
      ierr(13)=lbfast_backend_probe_write(2,forces,nforces,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nnod,posi,dumf,origi,stream)
      ierr(14)=lbfast_backend_probe_read(hfields_b,nhfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,nph,posh,vb,ivb,stream)
      ierr(15)=lbfast_backend_probe_read(forces,nforces,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npf,posf,vf,ivf,stream)
      !$acc end host_data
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
        hfields_b(ii,jj,kk,posh(4,m),myblock)=origb(m)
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
      write(6,'(a,i0,a,i0,a,i0,a,16(1x,i0))')'cuda_cpp probe rank ',myrank, &
       ': original values back on the GPU ',nrest,'/',nph+npf+nnod,'; status of the C calls',ierr
      lok=naddr == 4 .and. nra == nph .and. nrb == nph .and. nrf == npf .and. nri == nnod .and. &
       nhost == nph+npf+nnod .and. nsent == nph+npf+nnod .and. nstray == 0 .and. &
       nrest == nph+npf+nnod .and. all(ierr == 0)
      write(6,'(a,i0,a,a)')'cuda_cpp probe rank ',myrank,': interface before the time loop ', &
       merge('PASS','FAIL',lok)
      call flush(6)
      if(.not. lok)call doerror(6,'cuda_cpp probe failed (see the lines above)')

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

      ! bit-for-bit equality of two 4-byte reals
      logical function same4(x,y)
         real(c_float), intent(in) :: x,y
         same4=transfer(x,0_c_int32_t) == transfer(y,0_c_int32_t)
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
      write(6,'(a,i0,a,i0,a,a)')'cuda_cpp probe rank ',myrank,': launcher received the probe addresses ', &
       nsame,'/4 at its first call: ',merge('PASS','FAIL',nsame == 4)
      call flush(6)
      if(nsame /= 4)call doerror(6,'cuda_cpp probe failed: the launcher received other addresses')

   end subroutine cuda_cpp_probe_launch
#endif
   
   ! Phase-field update (TWOCOMPONENT only): explicit step of the phase-field equation,
   !   phi_out = phi_in - u.grad(phi) + tau_diff lap(phi) - sharp_c div(phi (1-phi) n),
   ! with the velocity of hfields_s and the fields in auxfields and locauxfields (MONOD adds a
   ! source term). update_phifields processes all tiles; update_phifields_int and
   ! update_phifields_ext process the interior and the face tiles (ASYNCMPI).
   subroutine update_phifields(hfields_s,phifields_in,phifields_out)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s,phifields_in,phifields_out
 
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
       call update_phifields_kernel<<<dimGrid, dimBlock>>>(step &
        ,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
        ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	    ,mu_max,Ks &
#endif   
#endif   
        ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	    ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields (sync)')
      endif

      !$acc wait        
#endif
      
      return
      
   endsubroutine update_phifields
   
   subroutine update_phifields_int(hfields_s,phifields_in,phifields_out)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s,phifields_in,phifields_out
 
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize
      if(ldodimGridInt)then
!$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
       call update_phifields_kernel_int<<<dimGridInt, dimBlock>>>(step &
        ,iprobe,jprobe,kprobe,flop &
        ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
        ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	    ,mu_max,Ks &
#endif   
#endif   
        ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	    ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_int (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_int (sync)')
      endif
      !$acc wait   
      endif     
#endif
      
      return
      
   endsubroutine update_phifields_int
   
   subroutine update_phifields_ext(hfields_s,phifields_in,phifields_out)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s,phifields_in,phifields_out
 
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
	   
       call update_phifields_kernel_zminus<<<dimGridz, dimBlock>>>(step &
        ,iprobe,jprobe,kprobe,flop &
        ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
        ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	    ,mu_max,Ks &
#endif   
#endif   
        ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	    ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_kernel_zminus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_kernel_zminus (sync)')
      endif
      !$acc wait  
      if(ldodimGridz_twice)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      call update_phifields_kernel_zplus<<<dimGridz, dimBlock>>>(step &
       ,iprobe,jprobe,kprobe,flop &
       ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   ,mu_max,Ks &
#endif   
#endif   
       ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_kernel_zplus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_kernel_zplus (sync)')
      endif
      !$acc wait  
      endif
      
       if(ldodimGridy)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
         call update_phifields_kernel_yminus<<<dimGridy, dimBlock>>>(step &
        ,iprobe,jprobe,kprobe,flop &
        ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
        ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	    ,mu_max,Ks &
#endif   
#endif   
        ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	    ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_kernel_yminus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_kernel_yminus (sync)')
      endif
      !$acc wait  
      endif
      
      if(ldodimGridy .and. ldodimGridy_twice)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
        call update_phifields_kernel_yplus<<<dimGridy, dimBlock>>>(step &
       ,iprobe,jprobe,kprobe,flop &
       ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   ,mu_max,Ks &
#endif   
#endif   
       ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_kernel_yplus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_kernel_yplus (sync)')
      endif
      !$acc wait  
      endif
      
       if(ldodimGridx)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
         call update_phifields_kernel_xminus<<<dimGridx, dimBlock>>>(step &
        ,iprobe,jprobe,kprobe,flop &
        ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
        ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	    ,mu_max,Ks &
#endif   
#endif   
        ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	    ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_kernel_xminus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_kernel_xminus (sync)')
      endif
      !$acc wait  
      endif
      
      if(ldodimGridx .and. ldodimGridx_twice)then
      !$acc host_data use_device(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
        call update_phifields_kernel_xplus<<<dimGridx, dimBlock>>>(step &
       ,iprobe,jprobe,kprobe,flop &
       ,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT           
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD
	   ,mu_max,Ks &
#endif   
#endif   
       ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_s,phifields_in,phifields_out,auxfields,locauxfields,forces)
      !$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0) then
          write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
          write(6,*) cudaGetErrorString(istat)
        endif
        call doerror(6,'ERROR in update_phifields_kernel_xplus (launch)')
      endif
      
      istat = cudaDeviceSynchronize()
      if (istat /= cudaSuccess) then
       if(myrank==0) then
         write(6,*) 'sync error at ', __LINE__, ' file ', __FILE__
         write(6,*) cudaGetErrorString(istat)
       endif
       call doerror(6,'ERROR in update_phifields_kernel_xplus (sync)')
      endif
      !$acc wait  
      endif
      

      
#endif
      
      return
      
   endsubroutine update_phifields_ext
   
   ! Boundary condition at internal obstacles, called by bcs_mesoscopic_hfields when BOUNCE_BACK is
   ! not defined: corrects the moments in hfields_out of the fluid nodes next to a solid node
   ! (isfluid = -1), using also the moments in hfields_in.
   subroutine LB_int_boundary_cuda(hfields_in,hfields_out &
#ifdef TWOCOMPONENT	       
     ,phifields_s &
#endif     
     )

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_in,hfields_out
#ifdef TWOCOMPONENT	       
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif     
      
!      if(myrank==0)write(6,*)'step ',step, __LINE__ , __FILE__
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(flip,flop,nx,ny,nz,coords,isfluid & 
#ifdef MULTIHIT
	   !$acc& ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       !$acc& ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       !$acc& ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma,phifields_s &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
#endif   
       !$acc& ,visc1,omega,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       !$acc& ,hfields_in,hfields_out,auxfields,locauxfields,forces)
      call LB_int_boundary_kernel<<<dimGrid,dimBlock>>>(flip,flop,nx,ny,nz,coords,isfluid &    
#ifdef MULTIHIT
	   ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma,phifields_s &
#ifdef MONOD
	   ,mu_max,Ks &
#endif
#endif   
       ,visc1,omega,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_in,hfields_out, &
#ifdef TWOCOMPONENT 
	   auxfields,locauxfields, &
#endif   
	   forces)
!$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in LB_int_boundary_cuda')
      endif
      istat = cudaDeviceSynchronize
      !$acc wait

      
   end subroutine LB_int_boundary_cuda
   
   ! Phase-field boundary condition at internal obstacles (called by bcs_mesoscopic_phifields).
   subroutine PHI_int_boundary_cuda(hfields_s,phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s,phifields_s
 
      
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(flop,nx,ny,nz,coords,isfluid &
       !$acc& ,visc1,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
       !$acc& ,wettab_r,wettab_b &
#ifdef MONOD
	   !$acc& ,mu_max,Ks &
#endif
       !$acc& ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   !$acc& ,hfields_s,phifields_s,auxfields,locauxfields,forces)
       call PHI_int_boundary_kernel<<<dimGrid, dimBlock>>>(flop,nx,ny,nz,coords,isfluid &
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
       ,wettab_r,wettab_b &
#ifdef MONOD
	   ,mu_max,Ks &
#endif      
       ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
	   ,hfields_s,phifields_s,auxfields,locauxfields,forces,wetclosure_bits,lx,ly,lz)
!$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in PHI_int_boundary_cuda')
      endif
      istat = cudaDeviceSynchronize
      !$acc wait        
#endif
      
      return
      
   endsubroutine PHI_int_boundary_cuda 

   ! face_wall_phi_ghost_cuda: launches face_wall_phi_ghost_kernel on phifields_s (the phi ghost
   ! of the face-wall nodes of the closure, wetclosure_bits) and returns in
   ! ninvalid_h the number of face-wall nodes of this rank that violated the donor/topology
   ! contract (device counter). The by-value scalars are host variables.
   subroutine face_wall_phi_ghost_cuda(phifields_s,ninvalid_h)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
      integer, intent(out) :: ninvalid_h
#ifdef TWOCOMPONENT
      integer, device :: ninvalid_d

      ninvalid_d=0
      !$acc wait
      istat = cudaDeviceSynchronize
!$acc host_data use_device(nx,ny,nz,coords,isfluid,phifields_s)
      call face_wall_phi_ghost_kernel<<<dimGrid, dimBlock>>>(nx,ny,nz,coords,isfluid, &
       phifields_s,wetclosure_bits,lx,ly,lz,iwet_neutral,wet_cot,ninvalid_d)
!$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in face_wall_phi_ghost_cuda')
      endif
      istat = cudaDeviceSynchronize
      if (istat/= cudaSuccess) call doerror(6,'ERROR in face_wall_phi_ghost_cuda (execution)')
      ninvalid_h=ninvalid_d
      !$acc wait
#else
      ninvalid_h=0
#endif
      return
   endsubroutine face_wall_phi_ghost_cuda

   ! face_wall_aux_ghost_cuda: ghosts of the face-wall nodes, from the donor values of auxfields
   ! and the phi of phifields_s. One launch per call: face_wall_n_ghost_kernel (n only) on the
   ! link-closure path (lplc), face_wall_aux_ghost_kernel (n and theta) otherwise.
   subroutine face_wall_aux_ghost_cuda(phifields_s)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize
!$acc host_data use_device(nx,ny,nz,coords,isfluid,phifields_s,auxfields)
      if(lplc)then
        call face_wall_n_ghost_kernel<<<dimGrid, dimBlock>>>(nx,ny,nz,coords,isfluid, &
         auxfields,wetclosure_bits,lx,ly,lz,wet_sin,wet_cos)
      else
        call face_wall_aux_ghost_kernel<<<dimGrid, dimBlock>>>(nx,ny,nz,coords,isfluid, &
         phifields_s,auxfields,wetclosure_bits,lx,ly,lz,wet_sin,wet_cos,wet_cflux)
      endif
!$acc end host_data
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in face_wall_aux_ghost_cuda')
      endif
      istat = cudaDeviceSynchronize
      if (istat/= cudaSuccess) call doerror(6,'ERROR in face_wall_aux_ghost_cuda (execution)')
      !$acc wait
#endif
      return
   endsubroutine face_wall_aux_ghost_cuda
   
   ! apply_lagrangian_phi_cuda: launches apply_lagrangian_phi_kernel, phi <- phi + lambda
   ! max(0, phi(1-phi)) on the fluid nodes of phifields_s, with the multiplier lambda computed by
   ! bcs3D phase_mass_correction from the real64 global sums (passed by value).
   subroutine apply_lagrangian_phi_cuda(phifields_s,lambda)

      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
      real(kind=c_double), intent(in) :: lambda
 
#ifdef TWOCOMPONENT
      !$acc wait
      istat = cudaDeviceSynchronize

!$acc host_data use_device(nx,ny,nz,coords,isfluid,phifields_s)
       call apply_lagrangian_phi_kernel<<<dimGrid, dimBlock>>>(nx,ny,nz,coords,isfluid, &
        phifields_s,lambda)
!$acc end host_data
      
      istat = cudaGetLastError()
      if (istat/= cudaSuccess) then
        if(myrank==0)write(6,*) 'status after at ', __LINE__ ,' of file ', __FILE__ ,' :'
        if(myrank==0)write(6,*) cudaGetErrorString(istat)
        call doerror(6,'ERROR in apply_lagrangian_phi_cuda')
      endif
      istat = cudaDeviceSynchronize
      !$acc wait        
#endif
      
      return
      
   endsubroutine apply_lagrangian_phi_cuda 
   

endmodule lb_cuda_driver
