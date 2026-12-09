#include "defines.h"
!-----------------------------------------------------------------------------------------------
! LBFAST main program: moment-based (regularized, Hermite) lattice Boltzmann solver for single-
! and two-component flows on one or more GPUs.
!
! Program flow:
!  1. start_mpi initializes MPI and selects the GPU of every rank (node-local rank modulo the
!     number of GPUs of the node).
!  2. The decomposition proc_x, proc_y, proc_z (MPI builds) and the name of the input file are
!     read from the command line; the namelists simulation and fluid are read from the input
!     file, and the relaxation parameters are derived from them.
!  3. setup_mpi computes the local subdomain nx x ny x nz and the halo-exchange pattern;
!     setup_cuda checks the GPU tiles and sets the CUDA grids and the number of tiles per rank;
!     allocate_struct allocates the tiled field arrays.
!  4. The geometry isfluid is set and its halo exchanged; fluid nodes next to a non-fluid node
!     are marked with -1.
!  5. initial_conditions_all sets the initial fields, which are read from RAW files instead
!     when lreadinit is true.
!  6. The configuration is printed, and integrator runs the time loop on the GPU.
!  7. Timing, throughput (GLUPS), energy (with _NVML) and memory are reported, and
!     compare_benchmark compares the selected benchmark with its reference solution.
!-----------------------------------------------------------------------------------------------
program threadsafeLB
   use mpi_template, only : myrank,proc_x,proc_y,proc_z,pbc_x,pbc_y,pbc_z, &
    coords,start_mpi,setup_mpi,exchange_isf_sendrecv,exchange_isf_intpbc, &
    exchange_isf_wait,dostop,print_version_code,nprocs,minmax_world_real64, &
    doerror,barrier_world,sum_world_i8arr
#ifdef LBFAST_DEVICE_API
   use mpi_template, only : ndev,device_report
#endif
#ifdef _OPENACC
   use openacc
#endif
#if defined(LBFAST_CPP_BACKEND)
   ! tile checks and number of array blocks of the C++ backend, in standard Fortran
   use backend_driver, only : setup_cuda=>setup_tiles
#elif defined(LBFAST_CUDA_FORTRAN)
   ! tile checks, launch configuration and number of array blocks of the GPU build
   use lb_cuda_driver, only : setup_cuda
#endif
   use prints, only : intstr,copystring,driver_read_isfluid_raw, &
    driver_read_init_raw,restart_geometry_id
   use vars
   use allocate_arrays, only : allocate_struct
   use integrator_module, only : integrator
   use profiling_m, only : ldiagnostic,idiagnostic,itime_start,itime_counter, &
    set_value_ldiagnostic,set_value_idiagnostic,get_memory,print_memory_registration, &
    timer_init,startpreprocessingtime,printsimulationtime,print_timing_final, &
    get_totram
   
   use initial_condts, only: initial_conditions_all,radius_ic,radius_run,width_ic,radius_use
#ifdef MULTIHIT
   use initial_condts, only: setup_abc_forcing
#endif
   use bcs3D, only: setup_face_conditions,set_face_wetting,check_wall_geometry, &
    setup_phase_link_closure,record_face_geometry,setup_link_ownership
   use stat_module, only: compare_benchmark
   implicit none
   
   logical :: lexist
   integer, parameter :: inputio=24
   real(kind=db) :: dist,tot_time,Glups
   real(kind=kind(1.d0)) :: t_loop_min,t_loop_max
   integer :: nsteps_run
   ! problems found in the input by check_input; nodes of isfluid.raw that are neither 0 nor 1
   integer :: ninput_errors=0
   integer(int64), dimension(1) :: nbad_isfluid
   character(len=200) :: line_input
#ifdef _NVML
   real(kind=db) :: Pavg=ZERO,eff_glups_per_w,E_tot,J_per_LUP
#endif
   ! Input namelists (see README.md): simulation holds domain size, time stepping, output, restart,
   ! boundary and probe settings; fluid holds the physical parameters of the flow.
   namelist /simulation/ nsteps,stamp,stamp2D,stepskip,lreadisfluid, &
    lreadinit,lx,ly,lz,lprint,lvtk,lraw,lrestart,pbc_x,pbc_y,pbc_z,openbc,lasync, &
    iprobe,jprobe,kprobe,openbc_type_x,openbc_type_y,openbc_type_z, &
    openbc_press_x,openbc_press_y,openbc_press_z, &
    openbc_u_x,openbc_u_y,openbc_u_z,openbc_v_x,openbc_v_y,openbc_v_z, &
    openbc_w_x,openbc_w_y,openbc_w_z,&
    nplanes,stamp_term,time_limit,every_time_check,lwriterestart,lweakscaling, &
    lrestart_exact,lrestart_full
    
   namelist /fluid/ fx,fy,fz,visc1, &
    radius,width,center, &
#ifdef MULTIHIT
    abc_ampl,abc_a,abc_b,abc_c,abc_mode, &
#endif
#ifdef TWOCOMPONENT
    tau_diff,sigma,wettab_r,wettab_b,llagrange,lagrange_every,phase_link_closure,visc2, &
#ifdef MONOD	
	mu_max,Ks, &
#endif
#ifdef DENSRATIO
    rho_r,rho_b, &
#endif
#endif    
#ifdef IMPOSED_PRESSURE_GRADIENT
    rhoIN,rhoOUT,&
#endif 
#ifdef REPULSIVE_FLUX
	A_rep,cosOppT,q_th &
#endif
    uwall,npoint,ndir


#ifdef _OPENACC
   devType = acc_get_device_type()
#endif

   ! MPI must determine the node-local rank before the OpenACC runtime creates
   ! a device context.  start_mpi selects the rank-local GPU with
   ! acc_set_device_num; only then is it safe to query the current device.
   call start_mpi

#ifdef LBFAST_DEVICE_API
   ! GPUs visible to the rank, counted by the backend in start_mpi
   ngpus=ndev
#elif defined(_OPENACC)
   devNum=acc_get_device_num(devType)
   ngpus=acc_get_num_devices(devType)
#else
   ngpus=0
#endif

   ! Default: no domain decomposition; with MPI the values are read from the command line below.
   proc_x=1
   proc_y=1
   proc_z=1

#ifdef MPI
   !read the domain decomposition from the command line
   narg = command_argument_count()
   if (narg /= 3 .and. (.not. lreadinput)) then
      if(myrank==0)then
        write(6,*) 'error!'
        write(6,*) 'the command line should be'
        write(6,*) '[executable] [proc_x] [proc_y] [proc_z]'
        write(6,*) 'proc_x = decomposition along x'
        write(6,*) 'proc_y = decomposition along y'
        write(6,*) 'proc_z = decomposition along z'
        write(6,*) 'STOP!'
      endif
      call doerror(6)
   endif
   
   if (narg /= 4 .and. lreadinput) then
      if(myrank==0)then 
        write(6,*) 'error!'
        write(6,*) 'the command line should be'
        write(6,*) '[executable] [proc_x] [proc_y] [proc_z] [input]'
        write(6,*) 'proc_x = decomposition along x'
        write(6,*) 'proc_y = decomposition along y'
        write(6,*) 'proc_z = decomposition along z'
        write(6,*) 'input  = name of input file'
        write(6,*) 'STOP!'
      endif
      call doerror(6)
   endif

   do i = 1, narg
      arg=repeat(' ',mxln)
      call getarg(i, arg)
      if(i==1)then
         call copystring(arg,directive,mxln)
         proc_x=intstr(directive,mxln,inumchar)
         if(myrank==0)write(6,'(a,i8)') 'proc_x  = ',proc_x
      elseif(i==2)then
         call copystring(arg,directive,mxln)
         proc_y=intstr(directive,mxln,inumchar)
         if(myrank==0)write(6,'(a,i8)') 'proc_y  = ',proc_y
      elseif(i==3)then
         call copystring(arg,directive,mxln)
         proc_z=intstr(directive,mxln,inumchar)
         if(myrank==0)write(6,'(a,i8)') 'proc_z  = ',proc_z
      elseif(i==4 .and. lreadinput)then
         inipFile=repeat(' ',mxln)
         inipFile=trim(arg)
         if(myrank==0)write(6,'(2a)') 'file  = ',trim(inipFile)
      endif
   enddo
#else
   !read the domain decomposition from the command line
   narg = command_argument_count()
   if(lreadinput)then
     if(narg /= 1)then
        if(myrank==0)then 
          write(6,*) 'error!'
          write(6,*) 'the command line should be'
          write(6,*) '[executable] [input]'
          write(6,*) 'input  = name of input file'
          write(6,*) 'STOP!'
        endif
        call doerror(6)
     endif
     
     do i = 1, narg
        arg=repeat(' ',mxln)
        call getarg(i, arg)
        if(i==1)then
          inipFile=repeat(' ',mxln)
          inipFile=trim(arg)
          if(myrank==0)write(6,*) 'file  = ',trim(inipFile)
        endif
     enddo
   endif
#endif

   ! MYSIDE is the side of the cubic subdomain of each rank in weak-scaling mode (lweakscaling,
   ! below). Its default, 512, holds in every build, with or without DOBENCHMARK; a definition
   ! given to the compiler or in defines.h takes precedence.
#ifndef MYSIDE
#define MYSIDE 512
#endif

   ! With DOBENCHMARK (defined in the default defines.h), default parameters are set here. Since
   ! lreadinput is .true., the namelists read below override them.
#ifdef DOBENCHMARK
   nsteps=100
   stamp=100
   stamp2D=10
   stepskip=1
   lreadisfluid=.false.
   lreadinit=.false.
   lx=MYSIDE
   ly=MYSIDE
   lz=MYSIDE
   if(lweakscaling)then
     !lz=MYSIDE*proc_x*proc_y*proc_z !weakscaling 1D
     lx = MYSIDE * proc_x
     ly = MYSIDE * proc_y
     lz = MYSIDE * proc_z
   endif
   radius=lx/4
   uwall=-0.0e0
   lprint=.true.
   lvtk=.false.
   lraw=.true.
   lasync=.false.
   lrestart=.false. !set to true to restart from a restart file
   pbc_x=1  !(0=false 1=true)
   pbc_y=1
   pbc_z=1
   fx=0.0e0
   fy=0.0e0
   fz=0.0e0
#endif

   ! contact angle at the internal obstacles in degrees (fluid namelist); 90 = neutral wetting
   wettab_r=90.0_db
   wettab_b=1.0_db

   if(lreadinput)then
    
     inquire(file=trim(inipFile),exist=lexist)
      if(.not. lexist)then
        if(myrank==0)then
          write(6,*)'ERROR: file ',trim(inipFile),' does not exist!'
          write(6,*) 'STOP!'
        endif
        call doerror(6)
      endif
      open(unit=inputio,file=trim(inipFile),status='old')
      read(inputio,nml=simulation)
      
      if(allocated(ndir))deallocate(ndir)
      if(allocated(npoint))deallocate(npoint)
      allocate(ndir(nplanes),npoint(nplanes))
      ! 0 = not given: check_input requires ndir and npoint for each of the nplanes planes
      ndir=0
      npoint=0

      read(inputio,nml=fluid)
      close(inputio)
      ! Stop on a missing or invalid parameter before anything is derived from the input
      ! (check_input, below).
      call check_input
      ! Derived parameters: relaxation time tau1 = visc1/cs^2 + 1/2 and frequency omega = 1/tau1.
      ! TWOCOMPONENT: beta and kapp are the coefficients of the chemical potential
      ! 4 beta phi (phi-1) (phi-1/2) - kapp lap(phi), sharp_c multiplies the sharpening term
      ! -div(phi (1-phi) n) of the phase-field equation, and tau2 is the relaxation time of fluid 2.
      tau1=visc1*invcssq + 0.5_db
      omega=1.0_db/tau1      
#ifdef TWOCOMPONENT      
      beta=12.0_db*sigma/width 
      kapp=1.5_db*sigma*width 
      sharp_c=4.0_db*tau_diff/width
      !visc2= 1.0_db*visc1 
      tau2=visc2*invcssq + 0.5_db
#ifdef REPULSIVE_FLUX
      win=3 
	  !q_th=0.125
      !cosOppT=-0.8	   
#endif 
#endif    
      ! Weak scaling: each rank gets a cubic subdomain of side MYSIDE, and lx, ly, lz from the input
      ! are overridden.
      if(lweakscaling)then
        !lz=lz*proc_x*proc_y*proc_z
        lx = MYSIDE * proc_x
        ly = MYSIDE * proc_y
        lz = MYSIDE * proc_z
      endif  
   endif

   ! check the face inputs (openbc) and echo the open faces
   call setup_face_conditions
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
   ! wetting faces of the phase field (facewall_bits: the non-periodic faces with openbc = 0) and
   ! the checks and constants of the face-wall closure
   call set_face_wetting
#endif
#ifdef SMAGORINSKI
   ! SMAGORINSKI admission. Open faces are refused, as ASTER-LB refuses its strain-dependent viscosity with open
   ! boundaries: bcs3D rebuilds the face populations with the molecular relaxation rate. With DENSRATIO only
   ! rho_r = rho_b is admitted (an LBFAST rule; ASTER-LB admits unit densities only): the interfacial viscous
   ! force of the moment kernels uses the molecular viscosity and is proportional to rho_r - rho_b, so it
   ! vanishes; smago_c2 = 0 is the molecular closure itself.
   if(openbc/=0)call doerror(6,'ERROR: SMAGORINSKI is not available with openbc=1')
#ifdef DENSRATIO
   if(smago_c2/=ZERO .and. rho_r/=rho_b)call doerror(6, &
    'ERROR: SMAGORINSKI with DENSRATIO requires rho_r = rho_b')
#endif
#endif
     

   ! start diagnostic if requested
   mydiagnostic=.true.
   tdiagnostic=1
   call set_value_ldiagnostic(mydiagnostic)
   call set_value_idiagnostic(tdiagnostic)
   if(ldiagnostic)then
      call timer_init()
      call startPreprocessingTime()
   endif
      
   !!!!!!!SETUP MPI!!!!!!!!!!!!!!!!!!!
   ! setup_mpi: local sizes nx = lx/proc_x (and so on), Cartesian communicator and halo-exchange
   ! pattern. setup_cuda (GPU builds): tile checks, CUDA launch grids and the number of array
   ! blocks (nxblock, nyblock, nzblock, nblocks) needed by allocate_struct.
   call setup_mpi()
   
#ifdef LBFAST_GPU
   call setup_cuda
#endif

   call allocate_struct
    
   !ex=(/0, 1, -1, 0,  0,  0,  0,  1,  -1,  1,  -1,  0,   0,  0,   0,  1,  -1,  -1,   1/)
   !ey=(/0, 0,  0, 1, -1,  0,  0,  1,  -1, -1,   1,  1,  -1,  1,  -1,  0,   0,   0,   0/)
   !ez=(/0, 0,  0, 0,  0,  1, -1,  0,   0,  0,   0,  1,  -1, -1,   1,  1,  -1,   1,  -1/)
   !*****************************geometry************************************************
   ! isfluid: 1 = fluid node, 0 = solid node; -1 (set below) = fluid node next to a non-fluid node.
   isfluid=1
   
   if(lreadisfluid)then
     call check_input_file('isfluid.raw','lreadisfluid')
     if(myrank==0)write(6,'(a)') 'Reading initialization isfluid file.....'
     call driver_read_isfluid_raw(0)
     ! Every value must be 0 (solid) or 1 (fluid): the readers convert with int(), which would turn
     ! 0.5 into a solid node and 2 into a node that is neither.
     nbad_isfluid(1)=count(arr_3d(1:nx,1:ny,1:nz)/=0.0 .and. arr_3d(1:nx,1:ny,1:nz)/=1.0)
     call sum_world_i8arr(1,nbad_isfluid)
     if(nbad_isfluid(1)>0)then
       write(line_input,'(i0,a)')nbad_isfluid(1),' values of isfluid.raw are neither 0 (solid) '// &
        'nor 1 (fluid)'
       call stop_input(trim(line_input))
     endif
     if(myrank==0)write(6,'(a)') 'Completed!'
   endif
   
  
#if defined(INTERNAL_OBSTACLES)
   ! O12: with open faces, where the geometry (isfluid.raw) marks the face planes solid, recorded
   ! before the loop below makes the whole planes solid: the links from those nodes belong to the
   ! geometry walls too (bcs3D setup_link_ownership). The halo of isfluid is exchanged first, so the
   ! rows of the neighbouring ranks and the periodic images are known.
   if(openbc==1)then
     call exchange_isf_sendrecv
     call exchange_isf_intpbc
     call exchange_isf_wait
   endif
   call record_face_geometry
#endif

   ! INTERNAL_OBSTACLES: the first and last global planes of every non-periodic direction are solid
   ! walls. With KARMANN, a cylinder of radius 8 along z centred at (lx/4, ly/2) is added (after
   ! record_face_geometry: its nodes on the face planes would not count as geometry there).
#if defined(INTERNAL_OBSTACLES)
	   do k=1,nz
	      gk=nz*coords(3)+k
	      do j=1,ny
	         gj=ny*coords(2)+j
	         do i=1,nx
	            gi=nx*coords(1)+i
	             !*****some isfluid def
	             if(pbc_x==0)then
	               if(gi==1)isfluid(i,j,k)=0
	               if(gi==lx)isfluid(i,j,k)=0
	             endif
	             if(pbc_y==0)then
	               if(gj==1)isfluid(i,j,k)=0
	               if(gj==ly)isfluid(i,j,k)=0
	             endif
	             if(pbc_z==0)then
	               if(gk==1)isfluid(i,j,k)=0
	               if(gk==lz)isfluid(i,j,k)=0
	             endif
#define noKARMANN
#ifdef KARMANN
	             !dist=sqrt((float(gi)-lx/TWO)**TWO + (float(gj)-ly/TWO)**TWO+(float(gk)-(lz/TWO))**TWO)
	             dist=sqrt((float(gi)-lx/FOUR)**TWO + (float(gj)-ly/TWO)**TWO)
	             if(int(dist)<=8)isfluid(i,j,k)=0
#endif
	         enddo
	      enddo
	   enddo
#endif   
   
   ! Benchmark builds without internal obstacles are all fluid; this also overrides isfluid.raw.
#if defined(DOBENCHMARK) && !defined(INTERNAL_OBSTACLES)
   isfluid=1
#endif

   ! The solid set of the interior is final: its size is part of the restart identity (scalar
   ! id 5 of output/restart.raw; the mask itself is compared at the restart).
   if(lrestart .or. lwriterestart .or. time_limit>ZERO)call restart_geometry_id

   !setup domain decomposition among MPI process
   !******************************(only once at the beginning)************************
   ! Exchange the halo of isfluid with the neighbouring ranks and the periodic images, so that the
   ! neighbour test below also sees the nodes of the adjacent subdomains.
   call exchange_isf_sendrecv
   call exchange_isf_intpbc
   call exchange_isf_wait

!  identify fluid nodes close to the boundary
!  abs() is used because the neighbours already marked -1 are fluid nodes. The halo is exchanged
!  again afterwards, so that the -1 marks are also known in the halo.
   do k=1,nz
      gk=nz*coords(3)+k
      do j=1,ny
         gj=ny*coords(2)+j
         do i=1,nx
            gi=nx*coords(1)+i
            if(isfluid(i,j,k).eq.1)then
              do l=1,nlinks
                !if the fluid node is close to a boundary put -1
			    if(abs(isfluid(i+ex(l),j+ey(l),k+ez(l))).ne.1)then
			      isfluid(i,j,k)=-1
			    endif
			  enddo 
            endif
         enddo
      enddo
    enddo
   call exchange_isf_sendrecv
   call exchange_isf_intpbc
   call exchange_isf_wait

#if defined(INTERNAL_OBSTACLES)
   ! The halo layers beyond a non-periodic outer face are filled by no exchange: they are
   ! outside the domain, no routine writes their fields, and they would keep isfluid = 1. Mark
   ! them solid, tangential halo columns included (ASTER-LB wall_wetting_m::mark_exterior_solid),
   ! beyond wall faces (openbc = 0) and open faces (openbc = 1) alike. Left fluid, beyond a wall
   ! face they would cancel the wall normal of the face nodes (opposite links) and the
   ! contact-angle ghost would never be written there; beyond an open face they were taken as
   ! fluid neighbours: the ghost of phi of PHI_int_boundary_kernel read its donor there (never
   ! written memory, O8b) and the fused kernel pulled their fields into the face planes. Solid,
   ! the halo is never a donor and the fused kernel zeroes it like any solid neighbour; at an open
   ! face the normal of the face-plane nodes points out of the domain, their ghost comes from an
   ! interior donor, and the zero-gradient copy of phi (bcs_mesoscopic_phifields) replaces it on
   ! the rows it covers. Only the global faces are concerned (coords at the ends of a
   ! non-periodic axis): the halos at internal MPI boundaries and the periodic images keep the
   ! exchanged values. The -1 marks above are unaffected: the face plane itself is already solid.
   if(pbc_x==0)then
     if(coords(1)==0)        isfluid(lbound(isfluid,1):0,:,:)=0
     if(coords(1)==proc_x-1) isfluid(nx+1:ubound(isfluid,1),:,:)=0
   endif
   if(pbc_y==0)then
     if(coords(2)==0)        isfluid(:,lbound(isfluid,2):0,:)=0
     if(coords(2)==proc_y-1) isfluid(:,ny+1:ubound(isfluid,2),:)=0
   endif
   if(pbc_z==0)then
     if(coords(3)==0)        isfluid(:,:,lbound(isfluid,3):0)=0
     if(coords(3)==proc_z-1) isfluid(:,:,nz+1:ubound(isfluid,3))=0
   endif
   ! O12: the closure of each class of missing links of the open faces (owners: the face planes and
   ! the geometry of the upwind node) and the refusal of the classes that occur without a
   ! well-defined closure (openbc = 1)
   call setup_link_ownership
#endif
#ifdef TWOCOMPONENT
   ! closure of diffusion and sharpening at the solids: the path (phase_link_closure, automatic by
   ! default: the link closure in a closed domain with solids) and, on the link-closure path, the
   ! list of the fluid nodes next to a non-fluid node over the D3Q27 links, with their masks
   ! (docs/PHASE_WALLS.md section 3b)
   call setup_phase_link_closure
#endif
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
   ! fail-closed check of the wall normals and donors of the solid boundary nodes (ASTER-LB
   ! solid_geometry_m): stops if a face-wall node has a degenerate normal or no fluid donor
   call check_wall_geometry
#endif

   !*************************************initial conditions ************************
   ! flip and flop are set for step 0 because driver_read_init_raw uses them to choose the buffer
   ! it reads into. On exit, hfields_flip and hfields_flop (and the phi buffers) hold the same
   ! initial state.
   step=0

   flip=mod(step,2)+1     
   flop = 3 - flip
   call initial_conditions_all
#ifdef MULTIHIT
   ! the ABC forcing (static): before the data region of the integrator copies it to the device
   call setup_abc_forcing
#endif
   if(lreadinit)then
     call check_input_file('rho.raw','lreadinit')
     call check_input_file('u.raw','lreadinit')
     call check_input_file('v.raw','lreadinit')
     call check_input_file('w.raw','lreadinit')
#ifdef TWOCOMPONENT
     call check_input_file('phi.raw','lreadinit')
#endif
     if(myrank==0)write(6,'(a)') 'Reading initialization files.....'
     call driver_read_init_raw(0)
     if(myrank==0)write(6,'(a)') 'Completed!'
   endif
   
   !*************************************check data ************************
   if(myrank==0)then
      call print_version_code
#ifdef LBFAST_GPU
      write(6,'(a)') 'GPU VERSION COMPILED'
#endif
      write(6,'(a)') '*******************LB type*****************'
#if LATTICE == 27
#ifdef HIGHORDER
      write(6,'(a)') 'Using D3Q27 lattice with HIGH-ORDER'
#else
      write(6,'(a)') 'Using D3Q27 lattice'
#endif
#elif LATTICE == 19
      write(6,'(a)') 'Using D3Q19 lattice'
#elif LATTICE == 15
      write(6,'(a)') 'Using D3Q15 lattice'
#endif
#ifdef TWOCOMPONENT
      write(6,'(a)') 'Compiled for two components'
#else
      write(6,'(a)') 'Compiled for single component'
#endif
#ifdef MIXEDPRC
      write(6,'(a)') 'Compiled with mixed precision'
#endif
#if PRC==4
      write(6,'(a)') 'Compiled in single precision'
#elif PRC==8
      write(6,'(a)') 'Compiled in double precision'
#endif
#ifdef MIXEDPRC
#if STRPRC==2
      write(6,'(a)') 'Compiled in half precision for storaing'
#elif STRPRC==4
      write(6,'(a)') 'Compiled in single precision for storaing'
#elif STRPRC==8
      write(6,'(a)') 'Compiled in double precision for storaing'
#endif
#endif
#ifdef PRINTHALF
      write(6,'(a)') 'File written in half precision'
#else
      write(6,'(a)') 'File written in single precision'
#endif
      write(6,'(a)') '*******************LB data*****************'
      write(6,'(a,g16.8)') 'tau1',tau1
	  write(6,'(a,g16.8)') 'visc',visc1
	  write(6,'(a,g16.8)') 'omega',omega
#ifdef TWOCOMPONENT
      write(6,'(a,g16.8)') 'tau2',tau2
	  write(6,'(a,g16.8)') 'visc',visc2
	  write(6,'(a,g16.8)') 'diff',tau_diff
	  write(6,'(a,g16.8)') 'sharp_c',sharp_c
	  write(6,'(a,g16.8)') 'beta',beta
	  write(6,'(a,g16.8)') 'kapp',kapp
      write(6,'(a,g16.8)') 'sigma',sigma
#endif
      write(6,'(a,g16.8)') 'radius',radius
#ifdef MULTIHIT
      write(6,'(a,g16.8)') 'abc_ampl',abc_ampl
      write(6,'(a,3g16.8)') 'abc_a abc_b abc_c',abc_a,abc_b,abc_c
      write(6,'(a,i0)') 'abc_mode ',abc_mode
#endif
      write(6,'(a,g16.8)') 'width',width
      write(6,'(a,3g16.8)')'center',center
#ifdef REPULSIVE_FLUX
	  write(6,'(a,g16.8)') 'A_Rep', A_rep
	  write(6,'(a,g16.8)') 'qth', q_th
	  write(6,'(a,g16.8)') 'cosoppT', cosOppT
#endif
      write(6,'(a,g16.8)') 'fx',fx
      write(6,'(a,g16.8)') 'fy',fy
      write(6,'(a,g16.8)') 'fz',fz
      write(6,'(a,g16.8)') 'cssq',cssq
#ifdef SMAGORINSKI
      write(6,'(a,g16.8)') 'smago_c2',smago_c2
      write(6,'(a,g16.8)') 'C_s',sqrt(smago_c2)
#endif
      
      write(6,'(a,g16.8)') 'rho_r',rho_r
      write(6,'(a,g16.8)') 'rho_b',rho_b
#if defined(TAYLORGREEN) && !defined(TWOCOMPONENT)    
      write(6,'(a,g16.8)') 'u0tg',uwall 
      write(6,*) 'Reynolds = ', uwall*(real(lx,kind=db)/(TWO*acos(-ONE)))/visc1
      write(6,*) 'Lchar = ', real(lx,kind=db)/(TWO*acos(-ONE))
#else  
      write(6,'(a,g16.8)') 'uwall',uwall
#endif
      write(6,'(a)') '*******************INPUT data*****************'
      write(6,'(a,i8)') 'lx',lx
      write(6,'(a,i8)') 'ly',ly
      write(6,'(a,i8)') 'lz',lz
      write(6,'(a,3i4)') 'pbc',pbc_x,pbc_y,pbc_z
      write(6,'(a,i4)') 'openbc',openbc
      write(6,'(a,2i4)') 'openbc_type_x',openbc_type_x
      write(6,'(a,2i4)') 'openbc_type_y',openbc_type_y
      write(6,'(a,2i4)') 'openbc_type_z',openbc_type_z
      write(6,'(a,2g16.8)') 'openbc_press_x',openbc_press_x
      write(6,'(a,2g16.8)') 'openbc_press_y',openbc_press_y
      write(6,'(a,2g16.8)') 'openbc_press_z',openbc_press_z
      write(6,'(a,2g16.8)') 'openbc_u_x',openbc_u_x
      write(6,'(a,2g16.8)') 'openbc_u_y',openbc_u_y
      write(6,'(a,2g16.8)') 'openbc_u_z',openbc_u_z
      write(6,'(a,2g16.8)') 'openbc_v_x',openbc_v_x
      write(6,'(a,2g16.8)') 'openbc_v_y',openbc_v_y
      write(6,'(a,2g16.8)') 'openbc_v_z',openbc_v_z
      write(6,'(a,2g16.8)') 'openbc_w_x',openbc_w_x
      write(6,'(a,2g16.8)') 'openbc_w_y',openbc_w_y
      write(6,'(a,2g16.8)') 'openbc_w_z',openbc_w_z
      write(6,'(a,3i4)') 'probe',iprobe,jprobe,kprobe
      write(6,'(a,l8)') 'lprint',lprint
      write(6,'(a,l8)') 'lvtk',lvtk
      write(6,'(a,l8)') 'lraw',lraw
      write(6,'(a,l8)') 'lrestart',lrestart
      write(6,'(a,l8)') 'lreadisfluid',lreadisfluid
      write(6,'(a,l8)') 'lreadinit',lreadinit
      write(6,'(a,l8)') 'lreadinput',lreadinput
      write(6,'(a,l8)') 'lwriterestart',lwriterestart
      write(6,'(a,l8)') 'lrestart_exact',lrestart_exact
      write(6,'(a,l8)') 'lrestart_full',lrestart_full
#ifdef IMPOSED_PRESSURE_GRADIENT
	  write(6,'(a,g16.8)') 'rhoIN', rhoIN
	  write(6,'(a,g16.8)') 'rhoIN', rhoOUT
#endif
      if(lweakscaling)write(6,'(a,l8)') 'lweakscaling',lweakscaling
      write(6,'(a,i16)') 'nsteps',nsteps
      if(time_limit>ZERO)then
      write(6,'(a,g16.8)') 'time_limit',time_limit
      write(6,'(a,i16)') 'every_time_check', every_time_check
      endif
      write(6,'(a,i16)') 'stamp',stamp
      write(6,'(a,i16)') 'stamp_term',stamp_term
      write(6,'(a,i16)') 'stamp2D',stamp2D
      write(6,'(a,i8)') 'nplanes',nplanes
      do i=1,nplanes
        write(6,'(a,3i8)') '    nplanes : ',i,ndir(i),npoint(i)
      enddo
#ifdef LBFAST_GPU
      write(6,'(a,i8)') 'TILE_DIMx',TILE_DIMx
      write(6,'(a,i8)') 'TILE_DIMy',TILE_DIMy
      write(6,'(a,i8)') 'TILE_DIMz',TILE_DIMz
      write(6,'(a,i8)') 'TILE_DIM',TILE_DIM
#endif
      write(6,'(a)') '*******************************************'
      ! info gpu
!      call get_memory_gpu(mymemory,totmemory)
!      call print_memory_registration_gpu(6,'DEVICE memory occupied at the start', &
!         'total DEVICE memory',mymemory,totmemory)
      call flush(6)
   endif
   !*************************************time loop************************
   ! integrator moves the data to the GPU, runs the time loop, and sets ts1 and ts2 around it.
   call integrator


   if(ldiagnostic)then
      call printSimulationTime()
      call print_timing_final(idiagnostic,itime_counter, &
         itime_start,1,1,6)
      call get_memory(smemory)
      call get_totram(sram)
      call print_memory_registration(6,&
         'Occupied memory after setup MPI','Total memory',smemory,sram)
   endif


   
   ! Throughput in GLUPS = lx*ly*lz*nsteps_run / tot_time / 1e9.
   !  - nsteps_run = step - step0: the steps this run executed. That is nsteps, plus one when nsteps
   !    is odd (the loop advances two steps per iteration), or fewer at a time-limit exit; after a
   !    restart step0 is the step of the restart file.
   !  - tot_time: the maximum over the ranks of the local duration of the time loop (ts2 - ts1,
   !    wall-clock, profiling_m.f90), so the slowest rank sets the throughput; the minimum is
   !    printed too.
   ! With _NVML, step_energy (computed in integrator) is the energy per executed step summed over
   ! all ranks.
   nsteps_run=step-step0
   t_loop_min=ts2-ts1
   t_loop_max=t_loop_min
   call minmax_world_real64(t_loop_min,t_loop_max)
   tot_time=real(t_loop_max,kind=db)
   Glups = real(lx,db)*real(ly,db)*real(lz,db)*real(nsteps_run,db)/tot_time*1.e-9_db
#ifdef _NVML
   Pavg=step_energy*real(nsteps_run,db)/tot_time
   if (Pavg > ZERO) eff_glups_per_w = Glups / Pavg
   E_tot = step_energy * real(nsteps_run,db)
   J_per_LUP = step_energy / ( real(lx,db)*real(ly,db)*real(lz,db) )
#endif

   if(myrank==0)then
      write(6,'(a,i0,a,i0,a,i0)') ' steps executed: ',nsteps_run,' (from step ',step0, &
       ' to step ',step
      write(6,'(a,es16.8,a,es16.8)') ' time loop over the ranks, min: ',t_loop_min, &
       ' s, max: ',t_loop_max
      write(6,*) 'time elapsed: ', tot_time, ' s of your life time'
      write(6,*) 'glups: ',  Glups
#ifdef _NVML    
      write(6,*) 'Pavg: ',  Pavg
      write(6,*) 'eff_glups_per_w: ',  eff_glups_per_w
      write(6,*) 'J_per_LUP: ',  J_per_LUP
      write(6,*) 'E_tot: ',  E_tot
      write(6,*) 'E_tot_per_rank: ',  E_tot / real(nprocs,db)
      write(6,*) 'step_energy: ',  step_energy
      write(6,*) 'step_energy_per_rank: ', step_energy / real(nprocs,db)
#endif
   endif  

   call get_memory(smemory)
   call get_totram(sram)
   call print_memory_registration(6,&
      'Occupied memory on HOST at the end','Total HOST memory',smemory,sram)

!   call get_memory_gpu(mymemory,totmemory)
!   call print_memory_registration_gpu(6,'DEVICE memory occupied at the end', &
!      'total DEVICE memory',mymemory,totmemory)
   ! compare_benchmark compares the result of the selected benchmark (POISEUILLE, TAYLORGREEN, ...)
   ! with its theoretical solution.
   call compare_benchmark
#ifdef LBFAST_DEVICE_API
   ! the GPU binding at the end of the run (LBFAST_CUDA_CPP_DEVICE_REPORT=1)
   call device_report('at the end of the run')
#endif
   call dostop('program correctly closed')

contains

   ! check_input: the parameters of the simulation and fluid namelists, as read. Every rank reads the
   ! same input and applies the same rules, so all ranks reach the same verdict: rank 0 prints one
   ! line "ERROR: input: ..." per problem, then all ranks stop together (barrier, then doerror with
   ! code 6), before the setup and the time loop. A required parameter starts at a value that no
   ! valid input gives (vars_module.f90), so a missing one and an invalid one are reported alike. The
   ! checks on optional parameters are those whose violation would divide by zero or index outside
   ! an array later.
   subroutine check_input
      integer :: l,lext,lxe,lye,lze
      character(len=200) :: line
      ninput_errors=0
      lxe=lx
      lye=ly
      lze=lz
      if(lweakscaling)then
        ! lx, ly, lz are set below from MYSIDE and the decomposition
        if(MYSIDE<=0)call input_error('MYSIDE (compile-time macro) must be > 0 with lweakscaling')
        lxe=MYSIDE*proc_x
        lye=MYSIDE*proc_y
        lze=MYSIDE*proc_z
      elseif(lx<=0 .or. ly<=0 .or. lz<=0)then
        call input_error('lx, ly, lz (simulation) are required and must be > 0')
      endif
      ! The decomposition of the command line on the global box (O14, 2026-12): every rank owns an
      ! equal subdomain of lx/proc_x x ly/proc_y x lz/proc_z nodes, cut into tiles of
      ! TILE_DIMx x TILE_DIMy x TILE_DIMz nodes (GPUTILEX/Y/Z: the layout of allocate_module.f90
      ! and the launch grids of setup_cuda), so each local size must be a multiple of the tile.
      ! Every rank has the same numbers, so all reach the same verdict here, before the setup and
      ! before any output. (Until 2026-12 the tile check was made later, in setup_cuda and in the
      ! cuda_cpp driver, with dostop: every rank stopped with exit status 0 and no output.)
      call check_decomposition('x',lxe,proc_x,TILE_DIMx,'GPUTILEX')
      call check_decomposition('y',lye,proc_y,TILE_DIMy,'GPUTILEY')
      call check_decomposition('z',lze,proc_z,TILE_DIMz,'GPUTILEZ')
      ! the decomposition needs exactly proc_x*proc_y*proc_z ranks (setup_mpi; there it ended
      ! with dostop, exit status 0, until O14)
      if(proc_x>=1 .and. proc_y>=1 .and. proc_z>=1)then
        if(proc_x*proc_y*proc_z/=nprocs)then
          write(line,'(a,i0,a,i0,a,i0,a,i0,a,i0)')'the decomposition ',proc_x,' x ',proc_y,' x ', &
           proc_z,' of the command line needs ',proc_x*proc_y*proc_z,' MPI ranks; the run has ',nprocs
          call input_error(trim(line))
        endif
      endif
      if(nsteps<0)call input_error('nsteps (simulation) is required and must be >= 0')
      if(stepskip<1)call input_error('stepskip (simulation) must be >= 1')
      if(stamp_term<1)call input_error('stamp_term (simulation) must be >= 1')
      if(lprint .and. (stamp<1 .or. stamp2D<1))call input_error( &
       'stamp and stamp2D (simulation) must be >= 1 when lprint is .true.')
      if(time_limit>ZERO .and. every_time_check<1)call input_error( &
       'every_time_check (simulation) must be >= 1 when time_limit > 0')
      if(pbc_x/=0 .and. pbc_x/=1 .or. pbc_y/=0 .and. pbc_y/=1 .or. pbc_z/=0 .and. pbc_z/=1) &
       call input_error('pbc_x, pbc_y, pbc_z (simulation) must be 0 or 1')
#ifndef INTERNAL_OBSTACLES
      ! A non-periodic axis has a boundary model only with INTERNAL_OBSTACLES (solid face planes,
      ! the walls of LB_int_boundary and the open faces of openbc = 1). Without it nothing fills
      ! the halo beyond such a face, and the kernels read whatever memory it holds (O8a).
      if(pbc_x==0 .or. pbc_y==0 .or. pbc_z==0)call input_error( &
       'pbc_x, pbc_y, pbc_z (simulation) must be 1 in a build without INTERNAL_OBSTACLES: a '// &
       'non-periodic face has no boundary condition without it')
#endif
      if(nplanes<0)call input_error('nplanes (simulation) must be >= 0')
      do l=1,nplanes
        select case(ndir(l))
        case(1)
          lext=lxe
        case(2)
          lext=lye
        case(3)
          lext=lze
        case default
          write(line,'(a,i0,a)')'ndir(',l,') (fluid) is required for each of the nplanes planes '// &
           'and must be 1, 2 or 3'
          call input_error(trim(line))
          cycle
        end select
        if(npoint(l)<1 .or. npoint(l)>lext)then
          write(line,'(a,i0,a,i0,a)')'npoint(',l,') (fluid) is required for each of the nplanes '// &
           'planes and must be between 1 and ',lext,', the size along ndir'
          call input_error(trim(line))
        endif
      enddo
      if(.not.(visc1>ZERO))call input_error('visc1 (fluid) is required and must be > 0')
#ifdef TWOCOMPONENT
      if(.not.(visc2>ZERO))call input_error('visc2 (fluid) is required and must be > 0')
      if(.not.(tau_diff>ZERO))call input_error('tau_diff (fluid) is required and must be > 0')
      if(.not.(width>ZERO))call input_error('width (fluid) is required and must be > 0')
      if(.not.(sigma>=ZERO))call input_error('sigma (fluid) is required and must be >= 0')
#endif
#ifdef MULTIHIT
      ! the ABC forcing (setup_abc_forcing): a finite amplitude (0 switches the forcing off),
      ! finite coefficients, a mode resolved on the smallest side, a triperiodic box (the field is
      ! periodic with the box and the forcing is defined for homogeneous turbulence)
      if(.not.(abc_ampl>=ZERO .and. abc_ampl<huge(ONE)))call input_error( &
       'abc_ampl (fluid) is required with MULTIHIT and must be finite and >= 0: the amplitude '// &
       'of the ABC acceleration')
      if(.not.(abs(abc_a)<huge(ONE) .and. abs(abc_b)<huge(ONE) .and. abs(abc_c)<huge(ONE))) &
       call input_error('abc_a, abc_b, abc_c (fluid) must be finite')
      if(abc_mode<1 .or. 2*abc_mode>min(lxe,lye,lze))call input_error( &
       'abc_mode (fluid) must be >= 1 and at most half of the smallest of lx, ly, lz')
      if(pbc_x/=1 .or. pbc_y/=1 .or. pbc_z/=1)call input_error( &
       'MULTIHIT needs pbc_x = pbc_y = pbc_z = 1: the ABC forcing is defined on a triperiodic box')
#endif
#ifdef REPULSIVE_FLUX
      if(A_rep==REPULSIVE_UNSET .or. cosOppT==REPULSIVE_UNSET .or. q_th==REPULSIVE_UNSET) &
       call input_error('A_rep, cosOppT and q_th (fluid) are required with REPULSIVE_FLUX')
#endif
      ! radius (and, for the one-component benchmark sphere, width): a positive finite length
      ! wherever something that survives is computed from it (initial_condts radius_ic,
      ! radius_run, width_ic; O13, 2026-12). The analytic initial condition runs in every build and
      ! start mode, before the RAW files of lreadinit are read and before restart_load: it is the
      ! initial state only when neither is used. With lreadinit the files set p*, u, v, w and
      ! phi, and the second-order moments are set to the equilibrium of the velocity read
      ! (driver_read_init_raw, O10-B); at a restart restart_load replaces every field the
      ! condition sets (the ten moments and phi of the newest state, both buffers), and the
      ! benchmark references then taken from the condition are either recomputed from the loaded
      ! state (Laplace and Lamb diagnostics) or do not use radius (Taylor-Green). Nothing the
      ! condition computes from radius survives in those runs, so radius is not required there
      ! (O7, c6048a3), and the condition computes nothing from an invalid radius
      ! (init_conditions_module.f90). LAMBTEST and CAPILLARYWAVE use radius also in a diagnostic of
      ! every run, so there it is required whatever the initial state. Without DOBENCHMARK radius
      ! has no default; with DOBENCHMARK it defaults to lx/4, so only an explicit value is refused.
      if(radius_run .or. (radius_ic .and. .not.lrestart .and. .not.lreadinit))then
        if(.not.positive_finite(radius))then
#ifndef DOBENCHMARK
          call input_error('radius (fluid) is required and must be > 0 and finite: it is '// &
           radius_use//' (no DOBENCHMARK, lreadinit = .false., lrestart = .false.)')
#else
          if(radius_run)then
            call input_error('radius (fluid) must be > 0 and finite: it is '//radius_use// &
             ' (in every run, also with lrestart or lreadinit)')
          else
            call input_error('radius (fluid) must be > 0 and finite: it is '//radius_use// &
             ' of the initial state (lreadinit = .false., lrestart = .false.)')
          endif
#endif
        endif
      endif
      if(width_ic .and. .not.lrestart .and. .not.lreadinit .and. .not.positive_finite(width)) &
       call input_error('width (fluid) is required and must be > 0 and finite: it is the '// &
       'interface width of the one-component benchmark sphere of the initial state (lreadinit = '// &
       '.false., lrestart = .false.)')
      if(ninput_errors>0)then
        if(myrank==0)then
          write(6,'(a,i0,a)')'ERROR: input: ',ninput_errors,' problem(s) in the input file, stop'
          call flush(6)
        endif
        call barrier_world
        call doerror(6)
      endif
   end subroutine check_input

   ! check_decomposition (check_input): the global size lext along an axis, split by the nproc
   ! ranks of the command line, must give equal local subdomains (setup_mpi: nx = lx/proc_x),
   ! whose size must be a multiple of the tile of that axis and of stepskip (the subsampled
   ! output; then the global size is one too).
   subroutine check_decomposition(axis,lext,nproc,tile,macro)
      character(len=1), intent(in) :: axis
      integer, intent(in) :: lext,nproc,tile
      character(len=*), intent(in) :: macro
      character(len=300) :: line
      if(lext<=0 .or. tile<1)return
      if(nproc<1)then
        write(line,'(3a,i0,a)')'proc_',axis,' = ',nproc,' (command line) must be >= 1'
        call input_error(trim(line))
        return
      endif
      if(mod(lext,nproc)/=0)then
        write(line,'(3a,i0,3a,i0,a)')'the size along ',axis,', ',lext,', is not a multiple of proc_', &
         axis,' = ',nproc,' (command line): the subdomains of the ranks must be equal'
        call input_error(trim(line))
        return
      endif
      if(stepskip>=1)then
        if(mod(lext/nproc,stepskip)/=0)then
          write(line,'(5a,i0,a,i0,a,i0,a,i0,a)')'the subdomain size along ',axis,', l',axis,' = ', &
           lext,' split by ',nproc,' ranks = ',lext/nproc,', must be a multiple of stepskip = ', &
           stepskip,' (simulation; the subsampled output)'
          call input_error(trim(line))
        endif
      endif
      if(mod(lext/nproc,tile)/=0)then
        write(line,'(5a,i0,a,i0,a,i0,3a,i0,3a)')'the subdomain size along ',axis,', l',axis,' = ', &
         lext,' split by ',nproc,' ranks = ',lext/nproc,', must be a multiple of the tile TILE_DIM', &
         axis,' = ',tile,' (',macro,' in defines.h): change the size or the decomposition of '// &
         'the command line'
        call input_error(trim(line))
      endif
   end subroutine check_decomposition

   subroutine input_error(text)
      character(len=*), intent(in) :: text
      ninput_errors=ninput_errors+1
      if(myrank==0)write(6,'(2a)')'ERROR: input: ',text
   end subroutine input_error

   ! Stop every rank on a problem of the input that every rank has found: rank 0 prints the line,
   ! then barrier and doerror with code 6, as check_input.
   subroutine stop_input(text)
      character(len=*), intent(in) :: text
      if(myrank==0)then
        write(6,'(2a)')'ERROR: input: ',text
        call flush(6)
      endif
      call barrier_world
      call doerror(6)
   end subroutine stop_input

   ! A RAW file read at the start (isfluid.raw with lreadisfluid; rho.raw, u.raw, v.raw, w.raw and
   ! phi.raw with lreadinit) must exist and hold lx*ly*lz 4-byte reals: a shorter file would end
   ! the serial read with a run-time error, or leave part of the array of the parallel read
   ! unset. Every rank inquires the same file, so all ranks stop together.
   subroutine check_input_file(name,option)
      character(len=*), intent(in) :: name,option
      logical :: exists
      integer(int64) :: fsize,expected
      inquire(file=name,exist=exists,size=fsize)
      expected=4_int64*int(lx,int64)*int(ly,int64)*int(lz,int64)
      if(.not.exists)then
        call stop_input(name//' (read with '//option//' = .true.) does not exist')
      elseif(fsize/=expected)then
        write(line_input,'(a,i0,a,i0,a,i0,a,i0,a,i0,a)')' has ',fsize,' bytes; ',lx,'x',ly,'x',lz, &
         ' 4-byte reals are ',expected,' bytes'
        call stop_input(name//' (read with '//option//' = .true.)'//trim(line_input))
      endif
   end subroutine check_input_file

end program
