#include "defines.h"
module prints
   !
   ! Output, initial-state input and restart files of LBFAST.
   !
   ! Printed fields. copy_print extracts on the GPU the printed fields from the tiled moment
   ! arrays into rhoprint, velprint and, with TWOCOMPONENT and WRITEPRESS, pressprint, at every
   ! stepskip-th node, and copies them to the host. These arrays have kind printdb: 4-byte reals,
   ! or 2-byte reals with PRINTHALF. The writers store them in the directory output/ as
   !    out_<var>_<NNNNNN>.raw, .vti, .xdmf    3D fields, var = rho, vel, press
   !    out_isfluid_<NNNNNN>.raw, .xdmf        node flags isfluid
   !    out_<d>_<p>_<var>_<NNNNNN>.raw, .xdmf  2D plane normal to axis d (1=x, 2=y, 3=z) through
   !                                           the global node p
   ! where NNNNNN is the six-digit frame number (iframe for 3D fields, iframe2D for planes).
   ! A .raw file contains only the array, in Fortran order (x index fastest; for vel the three
   ! components of a node are contiguous). With DOXDMF, an .xdmf file next to each .raw file
   ! describes grid and data type; XDMF lists the dimensions slowest first, so the variables
   ! strx, stry and strz below hold the z, y and x sizes. A .vti file is a VTK XML ImageData
   ! file with the array appended as raw binary data (header_vtk, footer_vtk).
   !
   ! Serial and parallel I/O. Each driver_* routine calls the serial writer of this module when
   ! nprocs==1 and the parallel writer of mpi_template otherwise. The parallel writers use MPI-IO
   ! and produce the same single global file; with AVOIDMPIIO the raw writers instead write one
   ! file per rank (name suffix _p followed by the six-digit rank).
   !
   ! Restart file output/restart.raw (format 2): see the comment before set_dir_out and
   ! docs/RESTART.md.

   use vars
   use, intrinsic :: iso_c_binding, only : c_int, c_char, c_null_char
   use, intrinsic :: iso_fortran_env, only : int32
   use, intrinsic :: ieee_arithmetic, only : ieee_is_finite
   use mpi_template, only : myrank,nprocs,mpid,coords,myoffset,gsizes,dostop, &
    doerror,write_file_vtk_par,write_file_raw_par,io_comm2d,myoffset_plane2d, &
#ifdef MPI
    mpi_comm_world,check_mpiio,restart_mpiio_delete,restart_mpiio_open, &
    restart_mpiio_r4,restart_mpiio_r8,restart_mpiio_i1,restart_mpiio_close, &
#endif
    setup_io_comm2d,write_file_raw_par2D,or_world_larr,lnoparallel2d, &
    sum_world_iarr,log_plane2d,or_world_l,lsizes_plane2d,lsizes_3d, &
    myoffset_3d,write_file_raw_par2D_nompiio,write_file_raw_par_nompiio, &
    lsizes,skip_lsizes,skip_myoffset,skip_gsizes,read_isfluid_parallel, &
    write_file_raw_par_isfluid,read_init_parallel,bcast_world_iarr,barrier_world, &
    restart_abort,sum_world_i8arr,min_world_i8,pbc_x,pbc_y,pbc_z,proc_x,proc_y,proc_z
#ifdef LBFAST_CPP_BACKEND
   ! C++ backend: the output arrays are computed by the backend from its device fields
   use backend_fields, only : fields_print,fields_print_adds_update
#endif

   implicit none

   ! libc mkdir and rename (make_dir_out, restart_rename): no shell is forked from an MPI rank
   interface
      integer(c_int) function c_mkdir(path,mode) bind(c,name='mkdir')
         import :: c_int, c_char
         character(kind=c_char), dimension(*) :: path
         integer(c_int), value :: mode
      end function c_mkdir
      integer(c_int) function c_rename(oldpath,newpath) bind(c,name='rename')
         import :: c_int, c_char
         character(kind=c_char), dimension(*) :: oldpath,newpath
      end function c_rename
   end interface

   ! state of the restart reader, set by restart_validate on every rank and used by
   ! restart_load: layout (0 = format 2, 1..3 = v1.1.2 L1..L3), bytes per real, arrays and
   ! scalars of the file, counters and step, mask kind and offset, and whether the checks
   ! proved the continuation exact
   integer, save, private :: rst_layout=-1,rst_rb=4,rst_narr=0,rst_nscal=0,rst_step=0
   integer, save, private :: rst_iframe=0,rst_iframe2D=0,rst_mask_kind=0
   integer(int64), save, private :: rst_d0=0
   integer, dimension(RESTART_MAX_NARR), save, private :: rst_ids=0
   integer, dimension(RESTART_MAX_NSCAL), save, private :: rst_sids=0
   real(real64), dimension(RESTART_MAX_NSCAL), save, private :: rst_svals=0.0_real64
   logical, save, private :: rst_exact=.true.
#ifdef FUSED_MOMENTS
   ! true once the time loop has started: from then on the stored moments lack the update of
   ! moments_LB_kernel, which copy_print applies to the printed velocity
   logical, save :: lprint_moments_update = .false.
#endif

contains

   ! Builds in mystring500 the header of a .vti file (VTK XML ImageData) for one variable: the
   ! XML declaration, VTKFile with the byte order of this machine, ImageData and Piece with the
   ! extent, PointData with one DataArray (Float32, or UnsignedShort with PRINTHALF) of ncomps
   ! components in appended format at offset 0, and the AppendedData tag followed by the
   ! underscore that precedes the binary data. iend returns the header length, new_myoffset is
   ! myoffset plus the header size in bytes, and indent tracks the XML indentation.
   ! Each piece has the fixed length nele, which assumes the 41-character extent built in
   ! init_output (six numbers of six characters and five blanks) and the 8-character namevar.
   ! nxs, nys and nzs are not used.
   subroutine header_vtk(nxs,nys,nzs,mystring500,namevar,extent,ncomps,iinisub,iend,myoffset, &
      new_myoffset,indent)

      implicit none

      integer, intent(in) :: nxs,nys,nzs
      character(len=8),intent(in) :: namevar
      character(len=120),intent(in) :: extent
      integer, intent(in) :: ncomps,iinisub,myoffset
      integer, intent(out) :: iend,new_myoffset
      integer, intent(inout) :: indent

      !namevar='density1'

      character(len=500), intent(out) :: mystring500
      ! End-character for binary-record finalize.
      character(1), parameter:: end_rec = char(10)
      character(1) :: string1
      character(len=*),parameter :: topology='ImageData'
      integer :: ioffset,nele,bytechar,byteint,byter2,byter4,byter8,iini

      iini=iinisub
      bytechar=kind(end_rec)
      byteint=kind(iini)
      byter2  = 2
      byter4  = 4
      byter8  = 8

      mystring500=repeat(' ',500)

      iend=iini

      iini=iend+1
      nele=22
      iend=iend+nele
      mystring500(iini:iend)='<?xml version="1.0"?>'//end_rec

      new_myoffset=myoffset
      new_myoffset = new_myoffset + nele * bytechar


      iini=iend+1
      nele=67
      iend=iend+nele
      if(lelittle)then
         mystring500(iini:iend) = '<VTKFile type="'//trim(topology)// &
            '" version="0.1" byte_order="LittleEndian">'//end_rec
      else
         mystring500(iini:iend) = '<VTKFile type="'//trim(topology)// &
            '" version="0.1" byte_order="BigEndian">   '//end_rec
      endif

      new_myoffset = new_myoffset + 67 * bytechar


      indent = indent + 2
      iini=iend+1
      nele=70
      iend=iend+nele
      mystring500(iini:iend) = repeat(' ',indent)//'<'//trim(topology)//' WholeExtent="'//&
         trim(extent)//'">'//end_rec


      new_myoffset = new_myoffset + 70 * bytechar


      indent = indent + 2
      iini=iend+1
      nele=63
      iend=iend+nele
      mystring500(iini:iend) = repeat(' ',indent)//'<Piece Extent="'//trim(extent)//'">'//end_rec

      new_myoffset = new_myoffset + 63 * bytechar


      ! initializing offset pointer
      ioffset = 0

      indent = indent + 2
      iini=iend+1
      nele=18
      iend=iend+nele
      mystring500(iini:iend)=repeat(' ',indent)//'<PointData>'//end_rec

      new_myoffset = new_myoffset + 18 * bytechar

      indent = indent + 2
      iini=iend+1
#ifdef PRINTHALF
      nele=121
      iend=iend+nele

      if(ncomps/=1 .and. ncomps/=3)then
         write(6,'(a)')'ERROR in header_vtk'
         stop
      endif
      write(string1,'(i1)')ncomps
      mystring500(iini:iend)=repeat(' ',indent)//'<DataArray type="UnsignedShort" Name="'// &
         namevar//'" NumberOfComponents="'//string1// '" '//&
         'format="appended" offset="'//space_fmtnumb12(ioffset)//'"/>'//end_rec

      new_myoffset = new_myoffset + 121 * bytechar
#else      
      nele=115
      iend=iend+nele

      if(ncomps/=1 .and. ncomps/=3)then
         write(6,'(a)')'ERROR in header_vtk'
         stop
      endif
      write(string1,'(i1)')ncomps
      mystring500(iini:iend)=repeat(' ',indent)//'<DataArray type="Float32" Name="'// &
         namevar//'" NumberOfComponents="'//string1// '" '//&
         'format="appended" offset="'//space_fmtnumb12(ioffset)//'"/>'//end_rec

      new_myoffset = new_myoffset + 115 * bytechar
#endif

      indent = indent - 2
      iini=iend+1
      nele=19
      iend=iend+nele
      mystring500(iini:iend)=repeat(' ',indent)//'</PointData>'//end_rec

      new_myoffset = new_myoffset + 19 * bytechar


      indent = indent - 2
      iini=iend+1
      nele=13
      iend=iend+nele
      mystring500(iini:iend)=repeat(' ',indent)//'</Piece>'//end_rec


      new_myoffset = new_myoffset + 13 * bytechar


      indent = indent - 2
      iini=iend+1
      nele=15
      iend=iend+nele
      mystring500(iini:iend)=repeat(' ',indent)//'</'//trim(topology)//'>'//end_rec

      new_myoffset = new_myoffset + 15 * bytechar


      iini=iend+1
      nele=32
      iend=iend+nele
      mystring500(iini:iend)=repeat(' ',indent)//'<AppendedData encoding="raw">'//end_rec

      new_myoffset = new_myoffset + 32 * bytechar

      iini=iend+1
      nele=1
      iend=iend+nele
      mystring500(iini:iend)='_'

      new_myoffset = new_myoffset + 1 * bytechar

      return

   end subroutine header_vtk

   ! Builds in mystring30 the 30-character footer of a .vti file: a newline after the binary
   ! data, the closing AppendedData tag (indented by indent) and the closing VTKFile tag.
   subroutine footer_vtk(nxs,nys,nzs,mystring30,iinisub,iend,myoffset, &
      new_myoffset,indent)

      implicit none

      integer, intent(in) :: nxs,nys,nzs
      integer, intent(in) :: iinisub,myoffset
      integer, intent(out) :: iend,new_myoffset
      integer, intent(inout) :: indent


      character(len=30), intent(out) :: mystring30
      ! End-character for binary-record finalize.
      character(1), parameter:: end_rec = char(10)
      character(1) :: string1
      character(len=*),parameter :: topology='ImageData'
      integer :: ioffset,nele,bytechar,byteint,byter2,byter4,byter8,iini

      iini=iinisub
      bytechar=kind(end_rec)
      byteint=kind(iini)
      byter2  = 2
      byter4  = 4
      byter8  = 8

      mystring30=repeat(' ',30)

      iend=iini

      iini=iend+1
      nele=1
      iend=iend+nele
      mystring30(iini:iend)=end_rec

      new_myoffset = myoffset
      new_myoffset = new_myoffset + 1 * bytechar



      iini=iend+1
      nele=18
      iend=iend+nele
      mystring30(iini:iend)=repeat(' ',indent)//'</AppendedData>'//end_rec

      new_myoffset = new_myoffset + 18 * bytechar

      iini=iend+1
      nele=11
      iend=iend+nele
      mystring30(iini:iend)='</VTKFile>'//end_rec

      if(iend/=30)then
         write(6,'(a)')'ERROR in footer_vtk'
         stop
      endif

      return

   end subroutine footer_vtk

   subroutine test_little_endian(ltest)

      !***********************************************************************
      !
      !     LBsoft subroutine for checking if the computing architecture
      !     is working in little-endian or big-endian
      !
      !     licensed under Open Software License v. 3.0 (OSL-3.0)
      !     author: M. Lauricella
      !     last modification October 2019
      !
      !***********************************************************************

      implicit none
      integer, parameter :: ik1 = selected_int_kind(2)
      integer, parameter :: ik4 = selected_int_kind(9)

      logical, intent(out) :: ltest

      if(btest(transfer(int((/1,0,0,0/),ik1),1_ik4),0)) then
         !it is little endian
         ltest=.true.
      else
         !it is big endian
         ltest=.false.
      end if

      return

   end subroutine test_little_endian

   ! Prepares the output; returns at once if lvtk, lraw and lprint are all false. It detects the
   ! byte order, sets dir_out to output/ (created by rank 0 if missing and lvtk or lraw is true),
   ! selects the printed variables (rho and vel, plus press with TWOCOMPONENT and WRITEPRESS),
   ! builds the .vti headers and footers for the global subsampled grid lxskip x lyskip x lzskip,
   ! gathers the subsampled local sizes and offsets of all ranks (lsizes_3d, myoffset_3d) and
   ! prepares the 2D planes (init_output_2D). ncomp is not used.
   subroutine init_output(ncomp,lvtk,lraw,nplanes,ndir,npoint)

      !***********************************************************************
      !
      !     LBsoft subroutine for creating the folders containing the files
      !     in image VTK legacy binary format in parallel IO
      !
      !     licensed under Open Software License v. 3.0 (OSL-3.0)
      !     author: M. Lauricella
      !     last modification October 2018
      !
      !***********************************************************************


      implicit none

      integer, intent(in) :: ncomp
      logical, intent(in) :: lvtk,lraw
      integer, intent(in) :: nplanes
      integer, dimension(nplanes), intent(in) :: ndir,npoint
      character(len=255) :: path,makedirectory
      logical :: lexist

      integer :: i,j,k,nn,indent,temp_offset,new_myoffset,iend
      integer, parameter :: byter2=2
      integer, parameter :: byter4=4
      integer, parameter :: byteint=4
      integer, dimension(3) :: printlistvtk
      integer, parameter :: ioxyz=54
      character(len=*), parameter :: filexyz='isfluid.xyz'
      character(len=120) :: mystring120

      if((.not. lvtk) .and. (.not. lraw) .and. (.not. lprint))return

      call test_little_endian(lelittle)

      sevt1=repeat(' ',mxln)
      sevt2=repeat(' ',mxln)

      path = repeat(' ',255)
      call getcwd(path)

      !call get_environment_variable('DELIMITER',delimiter)
      path = trim(path)
      delimiter = path(1:1)
      if (delimiter==' ') delimiter='/'



      makedirectory=repeat(' ',255)
      makedirectory = 'output'//delimiter
      dir_out=trim(makedirectory)
#ifdef _INTEL
      inquire(directory=trim(makedirectory),exist=lexist)
#else
      inquire(file=trim(makedirectory),exist=lexist)
#endif

      if(.not. lexist)then
         makedirectory=repeat(' ',255)
         makedirectory = 'mkdir output'
         if(lvtk .or. lraw)then
           if(myrank==0)call system(makedirectory)
         endif
      endif
      mystring120=repeat(' ',120)


      makedirectory=repeat(' ',255)
      makedirectory=trim(path)//delimiter//'output'//delimiter

      extentvtk =  space_fmtnumb(1) // ' ' // space_fmtnumb(lxskip) // ' ' &
         // space_fmtnumb(1) // ' ' // space_fmtnumb(lyskip) // ' ' &
         // space_fmtnumb(1) // ' ' // space_fmtnumb(lzskip)


#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
       nfilevtk=3
#else
       nfilevtk=2
#endif

      do i=1,nfilevtk
         printlistvtk(i)=i
      enddo

      allocate(varlistvtk(nfilevtk))
      allocate(namevarvtk(nfilevtk))
      allocate(ndimvtk(nfilevtk))
      allocate(headervtk(nfilevtk))
      allocate(footervtk(nfilevtk))
      allocate(nheadervtk(nfilevtk))
      allocate(vtkoffset(nfilevtk))
      allocate(ndatavtk(nfilevtk))
      varlistvtk(1:nfilevtk)=printlistvtk(1:nfilevtk)

#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
       do i=1,nfilevtk
          select case(printlistvtk(i))
           case(1)
             namevarvtk(i)='rho     '
             ndimvtk(i)=1
           case(2)
             namevarvtk(i)='vel     '
             ndimvtk(i)=3
           case(3)
             namevarvtk(i)='press   '
             ndimvtk(i)=1
           case default
             write(6,'(a)')'ERROR in init_output'
             stop
          end select
       enddo
#else
       do i=1,nfilevtk
          select case(printlistvtk(i))
           case(1)
             namevarvtk(i)='rho     '
             ndimvtk(i)=1
           case(2)
             namevarvtk(i)='vel     '
             ndimvtk(i)=3
           case default
             write(6,'(a)')'ERROR in init_output'
             stop
          end select
       enddo
#endif

      ! For each variable, vtkoffset is the header size in bytes and ndatavtk the size in bytes of
      ! the data block: ndimvtk components of 4 bytes (2 with PRINTHALF) per node of the grid.
      nn=lxskip*lyskip*lzskip

      do i=1,nfilevtk
         temp_offset=0
         indent=0
         call header_vtk(lxskip,lyskip,lzskip,headervtk(i),namevarvtk(i),extentvtk,ndimvtk(i),0,iend,temp_offset, &
            new_myoffset,indent)
         vtkoffset(i)=new_myoffset
#ifdef PRINTHALF
         temp_offset=new_myoffset+byteint+ndimvtk(i)*nn*byter2
         ndatavtk(i)=ndimvtk(i)*nn*byter2
#else
         temp_offset=new_myoffset+byteint+ndimvtk(i)*nn*byter4
         ndatavtk(i)=ndimvtk(i)*nn*byter4
#endif
         nheadervtk(i)=iend
         call footer_vtk(lxskip,lyskip,lzskip,footervtk(i),0,iend,temp_offset, &
            new_myoffset,indent)
      enddo
      
      ! Each rank fills its own column; the sum over the ranks gives every rank all the columns.
      allocate(lsizes_3d(mpid,0:nprocs-1))
      lsizes_3d=0
      
      lsizes_3d(1:mpid,myrank)=skip_lsizes
      iend=mpid*nprocs
      call sum_world_iarr(iend,lsizes_3d)
      
      allocate(myoffset_3d(mpid,0:nprocs-1))
      myoffset_3d=0
      myoffset_3d(1:mpid,myrank)=skip_myoffset
      
      call sum_world_iarr(iend,myoffset_3d)
      
      call  init_output_2D(nplanes,ndir,npoint,skip_npoint)

      return

   end subroutine init_output


   ! Device memory of the calling rank in GiB (1024**3 bytes): fout is the memory in use, total
   ! minus free memory of the current device as reported by the OpenACC runtime, so it also
   ! counts memory used by other contexts on the same GPU; fout2 is the total device memory.
   ! The values are not reduced over the MPI ranks. The Makefile builds compile with OpenACC
   ! and do not define CUDA, so the CUDA branch is not compiled. With LBFAST_DEVICE_API the
   ! backend reports the memory of the GPU selected for the rank (backends/lbfast_backend.h,
   ! "Devices"; also counted: every context on that GPU).
   subroutine get_memory_gpu(fout,fout2)

      !***********************************************************************
      !
      !     LBsoft subroutine for register the memory usage
      !
      !     licensed under the 3-Clause BSD License (BSD-3-Clause)
      !     modified by: M. Lauricella
      !     last modification July 2018
      !
      !***********************************************************************
#if defined(LBFAST_DEVICE_API)
      use iso_c_binding
      use backend_interface, only: lbfast_device_memory
#elif defined(_OPENACC)
!      use openacc
#if defined(_OPENACC) && !defined(CRAY)
      use accel_lib
#endif
      use iso_c_binding
#elif defined(CUDA)
      use cudafor
#endif

      implicit none

      real(kind=db), intent(out) :: fout,fout2
      real(kind=db) :: myd(2),myd2(2)
      integer :: istat
#if defined(LBFAST_DEVICE_API)
      integer(c_int64_t) :: myfree, total
#elif defined(_OPENACC)
      integer(c_size_t) :: myfree, total
#elif defined(CUDA)
      integer(kind=cuda_count_kind) :: myfree, total
#else
      integer :: myfree, total
#endif

#if defined(LBFAST_DEVICE_API)
      if(lbfast_device_memory(myfree,total)/=0)then
        myfree=0
        total=0
      endif
#elif defined(_OPENACC) && !defined(CRAY)
      myfree=acc_get_free_memory()
      total=acc_get_memory()
#elif defined(CUDA)
      istat = cudaMemGetInfo( myfree, total )
#else
      myfree=0
      total=0
#endif
      fout = real(total-myfree,kind=4)/(1024.0**3.0)
      fout2 = real(total,kind=4)/(1024.0**3.0)

      return

   end subroutine get_memory_gpu

   ! Rank 0 prints the two device-memory values (from get_memory_gpu, in GB) with the labels
   ! mybanner and mybanner2. On CRAY with OpenACC it runs rocm-smi instead.
   subroutine print_memory_registration_gpu(iu,mybanner,mybanner2,&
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
      real(kind=db), intent(in) :: mymemory,totmem

      character(len=12) :: r_char,r_char2

      character(len=*),parameter :: of='(a)'



      if(myrank/=0)return
#if defined(CRAY) && defined(_OPENACC)
      call system("rocm-smi --showmeminfo all -d 0")
      return
#endif      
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

   end subroutine print_memory_registration_gpu
   ! Disabled copy: LBFAST uses print_memory_registration of profiling_m.
#if 0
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
      write (r_char,'(f12.4)')mymemory
      write (r_char2,'(f12.4)')totmem/real(1024.0,kind=db)
      write(iu,of)"                                                                               "
      write(iu,of)"********************************MEMORY MONITOR*********************************"
      write(iu,of)"                                                                               "
      write(iu,'(4a)')trim(mybanner)," = ",trim(adjustl(r_char))," (MB)"
      write(iu,'(4a)')trim(mybanner2)," = ",trim(adjustl(r_char2))," (GB)"
      write(iu,of)"                                                                               "
      write(iu,of)"*******************************************************************************"
      write(iu,of)"                                                                               "

      return

   end subroutine print_memory_registration
#endif
   !******************************************************************************************************!
#ifdef _OPENACC
   ! Rank 0 prints ngpus (GPUs per node) and the name, global memory (GiB), vendor and driver of
   ! the OpenACC device dev_Num. On CRAY with OpenACC it runs rocm-smi instead.
   subroutine printDeviceProperties(ngpus,dev_Num,dev_Type,iu)


      use openacc
      use iso_c_binding

      integer :: ngpus,dev_Num
      integer(acc_device_kind) :: dev_Type

      integer,intent(in) :: iu
      integer(c_size_t) :: tot_mem
      character(len=255) :: myname,myvendor,mydriver
#if !defined(CRAY) && defined(_OPENACC) 
      call acc_get_property_string(dev_num,dev_Type,acc_property_name,myname)
      tot_mem = acc_get_property(dev_num,dev_Type,acc_property_memory)
      call acc_get_property_string(dev_num,dev_Type,acc_property_vendor,myvendor)
      call acc_get_property_string(dev_num,dev_Type,acc_property_driver,mydriver)
#else
      myname=repeat(' ',255)
      myvendor=repeat(' ',255)
      mydriver=repeat(' ',255)
      tot_mem=int(0,kind=c_size_t)
#endif
      if(myrank/=0)return
#if defined(CRAY) && defined(_OPENACC)      
      call system("rocm-smi --showproductname -d 0")
      return
#endif
      write(iu,907)"                                                                               "
      write(iu,907)"*****************************GPU FEATURE MONITOR*******************************"
      write(iu,907)"                                                                               "

      write (iu,900) "Device Number: "      ,ngpus,' per node'
      write (iu,901) "Device Name: "        ,trim(strip_null(myname))
      write (iu,903) "Total Global Memory: ",real(tot_mem)/(1024.0**3.0)," Gbytes"
      write (iu,901) "Vendor: "        ,trim(strip_null(myvendor))
      write (iu,901) "Driver: "        ,trim(strip_null(mydriver))

      write(iu,907)"                                                                               "
      write(iu,907)"*******************************************************************************"
      write(iu,907)"                                                                               "

900   format (a,i0,a)
901   format (a,a)
902   format (a,i0,a)
903   format (a,f16.8,a)
904   format (a,2(i0,1x,'x',1x),i0)
905   format (a,i0,'.',i0)
906   format (a,l0)
907   format (a)

      return

   end subroutine printDeviceProperties
#endif
#ifdef LBFAST_DEVICE_API
   ! Rank 0 prints ngpus (GPUs per node) and the name, global memory (GiB), vendor and driver of
   ! the GPU selected for the rank, from the device interface of the backend: the lines of
   ! printDeviceProperties without OpenACC.
   subroutine print_device_info(ngpus,iu)

      use iso_c_binding
      use backend_interface, only: lbfast_device_info,lbfast_device_query,lbfast_device_current

      integer, intent(in) :: ngpus,iu
      type(lbfast_device_info) :: info
      integer(c_int) :: dev
      character(len=255) :: myname,myvendor,mydriver

      if(myrank/=0)return
      myname=' '
      myvendor=' '
      mydriver=' '
      info%struct_bytes=int(c_sizeof(info),c_int)
      info%total_memory=0
      if(lbfast_device_current(dev)==0)then
        if(lbfast_device_query(dev,info)==0)then
          myname=ctext(info%name)
          myvendor=ctext(info%vendor)
          write(mydriver,'(i0)')info%driver_version
        endif
      endif
      write(iu,907)"                                                                               "
      write(iu,907)"*****************************GPU FEATURE MONITOR*******************************"
      write(iu,907)"                                                                               "

      write (iu,900) "Device Number: "      ,ngpus,' per node'
      write (iu,901) "Device Name: "        ,trim(myname)
      write (iu,903) "Total Global Memory: ",real(info%total_memory)/(1024.0**3.0)," Gbytes"
      write (iu,901) "Vendor: "        ,trim(myvendor)
      write (iu,901) "Driver: "        ,trim(mydriver)

      write(iu,907)"                                                                               "
      write(iu,907)"*******************************************************************************"
      write(iu,907)"                                                                               "

900   format (a,i0,a)
901   format (a,a)
903   format (a,f16.8,a)
907   format (a)

   contains

      ! a zero-terminated C text as a Fortran character variable
      function ctext(c) result(s)
         character(kind=c_char), dimension(:), intent(in) :: c
         character(len=255) :: s
         integer :: k
         s=' '
         do k=1,min(size(c),len(s))
            if(c(k)==c_null_char)exit
            s(k:k)=c(k)
         enddo
      end function ctext

   end subroutine print_device_info
#endif

   ! Fills on the GPU the printed arrays from the moments at the nodes (i*stepskip, j*stepskip,
   ! k*stepskip), converting them to kind printdb, and then updates them on the host:
   !   rhoprint:   with TWOCOMPONENT, phifields component 1 (the phase field phi) if PRINTPHI is
   !               defined or DENSRATIO is not, otherwise the density rho_r*phi + (1-phi)*rho_b;
   !               without TWOCOMPONENT, hfields component 1;
   !   pressprint: hfields component 1 (two-component flows with WRITEPRESS);
   !   velprint:   hfields components 2 to 4, the velocity.
   ! The moment arrays are stored in tiles of TILE_DIMx x TILE_DIMy x TILE_DIMz nodes, and the
   ! first and last tiles along each axis hold halo nodes. Node ii is therefore in tile
   ! xblock = (ii+2*TILE_DIMx-1)/TILE_DIMx, at the local index iii = ii - (xblock-2)*TILE_DIMx
   ! (likewise along y and z); myblock is the linear tile index. iframe is not used.
   subroutine copy_print(iframe,hfields_s &
#ifdef TWOCOMPONENT
    ,phifields_s &
#endif    
    )

      implicit none
      
      integer, intent(in) :: iframe
#ifdef LBFAST_CPP_BACKEND
      ! C++ backend: the identifier of a buffer of the moments in the backend context
      integer, intent(in) :: hfields_s
#else
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s
#endif
#ifdef TWOCOMPONENT
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif    
      integer :: ii,jj,kk
      integer :: iii,jjj,kkk
      integer :: xblock,yblock,zblock,myblock
      
      real(kind=db) :: rhophi_loc
#if defined(FUSED_MOMENTS) || defined(LBFAST_CPP_BACKEND)
      logical :: lupd
#endif

#ifdef FUSED_MOMENTS
      lupd=lprint_moments_update
#endif
#ifdef LBFAST_CPP_BACKEND
      ! C++ backend: rhoprint and velprint computed on the GPU (lbfast_print_moments) from the buffer hfields_s
      if(.not. fields_print_adds_update)lupd=.false.  ! MULTIHIT: the stored velocity is already updated
      call fields_print(hfields_s,lupd)
#else
#ifdef ACCNOKERNELS
#if defined(DENSRATIO) && defined(TWOCOMPONENT)
#ifdef WRITEPRESS
         !$acc parallel loop independent collapse(3) present(rhoprint,velprint,pressprint, &
         !$acc& hfields_s,phifields_s,isfluid) &
         !$acc& private(i,j,k,ii,jj,kk,iii,jjj,kkk,xblock,yblock,zblock,myblock,rhophi_loc)
#else
         !$acc parallel loop independent collapse(3) present(rhoprint,velprint, &
         !$acc& hfields_s,phifields_s,isfluid) &
         !$acc& private(i,j,k,ii,jj,kk,iii,jjj,kkk,xblock,yblock,zblock,myblock,rhophi_loc)
#endif
#endif

#if defined(TWOCOMPONENT) && !defined(DENSRATIO)
#ifdef WRITEPRESS
		 !$acc parallel loop independent collapse(3) present(rhoprint,velprint,pressprint, &
		 !$acc& hfields_s,phifields_s,isfluid) &
		 !$acc& private(i,j,k,ii,jj,kk,iii,jjj,kkk,xblock,yblock,zblock,myblock,rhophi_loc)
#else
         !$acc parallel loop independent collapse(3) present(rhoprint,velprint, &
         !$acc& hfields_s,phifields_s,isfluid) &
         !$acc& private(i,j,k,ii,jj,kk,iii,jjj,kkk,xblock,yblock,zblock,myblock,rhophi_loc)
#endif 
#endif    
             
#ifndef TWOCOMPONENT 
         !$acc parallel loop independent collapse(3) present(rhoprint,velprint, &
         !$acc& hfields_s,isfluid) &
         !$acc& private(i,j,k,ii,jj,kk,iii,jjj,kkk,xblock,yblock,zblock,myblock,rhophi_loc)
#endif         
#else

#if defined(DENSRATIO) && defined(TWOCOMPONENT)
#ifdef WRITEPRESS
         !$acc kernels present(rhoprint,velprint,pressprint,isfluid, &
         !$acc& hfields_s,phifields_s)
#else
         !$acc kernels present(rhoprint,velprint,isfluid, &
         !$acc& hfields_s,phifields_s)
#endif
#endif

#if defined(TWOCOMPONENT) && !defined(DENSRATIO)
#ifdef WRITEPRESS
		 !$acc kernels present(rhoprint,velprint,pressprint,isfluid, &
		 !$acc& hfields_s,phifields_s)
#else
         !$acc kernels present(rhoprint,velprint,isfluid, &
         !$acc& hfields_s,phifields_s)
#endif
#endif

#ifndef TWOCOMPONENT
         !$acc kernels present(rhoprint,velprint,hfields_s, &
         !$acc& isfluid)
#endif
         !$acc loop independent collapse(3)  private(i,j,k,ii,jj,kk,iii,jjj,kkk, &
         !$acc& xblock,yblock,zblock,myblock,rhophi_loc)
#endif
         do k=1,nzskip
            do j=1,nyskip
               do i=1,nxskip
                  ii=i*stepskip
                  jj=j*stepskip
                  kk=k*stepskip
#ifdef INTERNAL_OBSTACLES
                  !if(isfluid(ii,jj,kk) == 0)cycle
#endif
                  xblock=(ii+2*TILE_DIMx-1)/TILE_DIMx   
                  yblock=(jj+2*TILE_DIMy-1)/TILE_DIMy     
                  zblock=(kk+2*TILE_DIMz-1)/TILE_DIMz   
                  
                  myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                  iii=ii-xblock*TILE_DIMx+2*TILE_DIMx
                  jjj=jj-yblock*TILE_DIMy+2*TILE_DIMy
                  kkk=kk-zblock*TILE_DIMz+2*TILE_DIMz                            
                  
#if defined(DENSRATIO) && defined(TWOCOMPONENT)

#ifdef PRINTPHI
                  rhophi_loc=real(phifields_s(iii,jjj,kkk,1,myblock),kind=db)
                  rhoprint(i,j,k)=real(rhophi_loc,kind=printdb)
#else
                  rhophi_loc=real(phifields_s(iii,jjj,kkk,1,myblock),kind=db)
                  rhophi_loc=rho_r*rhophi_loc+(ONE-rhophi_loc)*rho_b
                  rhoprint(i,j,k)=real(rhophi_loc,kind=printdb)
#endif                  
#ifdef WRITEPRESS                 
                  pressprint(i,j,k)=real(hfields_s(iii,jjj,kkk,1,myblock),kind=printdb)
#endif
#endif

#if defined(TWOCOMPONENT) && !defined(DENSRATIO)
                  rhoprint(i,j,k)=real(phifields_s(iii,jjj,kkk,1,myblock),kind=printdb)
#ifdef WRITEPRESS               
                  pressprint(i,j,k)=real(hfields_s(iii,jjj,kkk,1,myblock),kind=printdb)				  
#endif
#endif
#ifndef TWOCOMPONENT
				  rhoprint(i,j,k)=real(hfields_s(iii,jjj,kkk,1,myblock),kind=printdb)
#endif
#ifdef FUSED_MOMENTS
                  ! moments_LB_kernel is not called: print the velocity it would have stored
                  ! Only fluid nodes (isfluid = 1 or -1) are updated. The sum is rounded to the
                  ! storage kind strdb, as the stored moments are, and then to printdb.
                  if(lupd .and. abs(isfluid(ii,jj,kk)) == 1)then
                    velprint(1,i,j,k)=real(real(real(hfields_s(iii,jjj,kkk,2,myblock),kind=db) + &
                     0.5_db*fx/ONE,kind=strdb),kind=printdb)
                    velprint(2,i,j,k)=real(real(real(hfields_s(iii,jjj,kkk,3,myblock),kind=db) + &
                     0.5_db*fy/ONE,kind=strdb),kind=printdb)
                    velprint(3,i,j,k)=real(real(real(hfields_s(iii,jjj,kkk,4,myblock),kind=db) + &
                     0.5_db*fz/ONE,kind=strdb),kind=printdb)
                  else
                    velprint(1,i,j,k)=real(hfields_s(iii,jjj,kkk,2,myblock),kind=printdb)
                    velprint(2,i,j,k)=real(hfields_s(iii,jjj,kkk,3,myblock),kind=printdb)
                    velprint(3,i,j,k)=real(hfields_s(iii,jjj,kkk,4,myblock),kind=printdb)
                  endif
#else
				  velprint(1,i,j,k)=real(hfields_s(iii,jjj,kkk,2,myblock),kind=printdb)
				  velprint(2,i,j,k)=real(hfields_s(iii,jjj,kkk,3,myblock),kind=printdb)
				  velprint(3,i,j,k)=real(hfields_s(iii,jjj,kkk,4,myblock),kind=printdb)
#endif
               enddo
            enddo
         enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
#if defined(WRITEPRESS)
         !$acc update host(rhoprint,velprint,pressprint)
#else
         !$acc update host(rhoprint,velprint)
#endif
         !$acc wait
#endif

   end subroutine copy_print

   ! Reads the node flags isfluid from isfluid.raw in the working directory: lx*ly*lz 4-byte
   ! reals in Fortran order, converted to integer kind isf. With one rank read_isfluid_serial
   ! reads the file, otherwise read_isfluid_parallel of mpi_template.
   subroutine driver_read_isfluid_raw(iframe)

      implicit none

      integer, intent(in) :: iframe
      integer :: e_io

      if(nprocs==1)then
         call read_isfluid_serial(iframe)
      else
         call read_isfluid_parallel(iframe,e_io)
      endif

   end subroutine driver_read_isfluid_raw
   
   ! Reads an initial state from rho.raw, u.raw, v.raw, w.raw and, with TWOCOMPONENT, phi.raw in
   ! the working directory (each lx*ly*lz 4-byte reals in Fortran order) into hfields components
   ! 1 to 4 and phifields component 1 of hfields_flip and phifields_flip (flop==1) or of the flop
   ! arrays, sets components 5 to 10 (second-order moments) to the equilibrium of the velocity read
   ! (equilibrium_second_moments), then copies them to the other pair. With one rank
   ! read_init_serial reads the files, otherwise read_init_parallel. lreadinit is therefore a start
   ! from macroscopic fields at equilibrium, not an exact restart: the files hold no
   ! non-equilibrium part of the moments (README.md, lreadinit).
   subroutine driver_read_init_raw(iframe)

      implicit none

      integer, intent(in) :: iframe
      integer :: e_io
      real(kind=db) :: fneq1,feq, rhophi_loc

      if(nprocs==1)then
        if(flop==1)then
           call read_init_serial(iframe,hfields_flip,phifields_flip)
        else
           call read_init_serial(iframe,hfields_flop,phifields_flop)
        endif
      else
        if(flop==1)then
          call read_init_parallel(iframe,e_io,hfields_flip,phifields_flip)
        else
          call read_init_parallel(iframe,e_io,hfields_flop,phifields_flop)
        endif
      endif
      
      ! the second-order moments of the fields read (until 2026-12, O10-B, they kept the values of
      ! the analytic initial condition of the build, unrelated to the files)
      if(flop==1)then
        call equilibrium_second_moments(hfields_flip)
      else
        call equilibrium_second_moments(hfields_flop)
      endif

      ! the phase field exists (is allocated) only with TWOCOMPONENT; an unallocated array must not
      ! be referenced (gfortran stops in this assignment, nvfortran skips it)
      if(flop==1)then
        hfields_flop=hfields_flip
#ifdef TWOCOMPONENT
        phifields_flop=phifields_flip
#endif
      else
        hfields_flip=hfields_flop
#ifdef TWOCOMPONENT
        phifields_flip=phifields_flop
#endif
      endif


   end subroutine driver_read_init_raw

   ! Second-order moments at equilibrium on every owned node of the buffer hfields_s: the stored
   ! moments 5-10 are the Hermite coefficients a2_ab = sum_l (c_la c_lb - cs^2 delta_ab) f_l, whose
   ! equilibrium is u_a u_b (no p* term), computed from the stored components 2-4 (the velocity
   ! as read, rounded to the storage kind). The halo is filled later by the exchanges.
   subroutine equilibrium_second_moments(hfields_s)
      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s
      integer :: ii,jj,kk,xblock,yblock,zblock,myblock
      real(kind=db) :: u,v,w
      do k=1,nz
        zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
        do j=1,ny
          yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
          do i=1,nx
            xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
            myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
            ii=i-xblock*TILE_DIMx+2*TILE_DIMx
            jj=j-yblock*TILE_DIMy+2*TILE_DIMy
            kk=k-zblock*TILE_DIMz+2*TILE_DIMz
            u=real(hfields_s(ii,jj,kk,2,myblock),kind=db)
            v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
            w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)
            hfields_s(ii,jj,kk,5,myblock)=real(u*u,kind=strdb)
            hfields_s(ii,jj,kk,6,myblock)=real(v*v,kind=strdb)
            hfields_s(ii,jj,kk,7,myblock)=real(w*w,kind=strdb)
            hfields_s(ii,jj,kk,8,myblock)=real(u*v,kind=strdb)
            hfields_s(ii,jj,kk,9,myblock)=real(u*w,kind=strdb)
            hfields_s(ii,jj,kk,10,myblock)=real(v*w,kind=strdb)
          enddo
        enddo
      enddo
   end subroutine equilibrium_second_moments
   
   subroutine read_isfluid_serial(iframe)

      implicit none

      integer, intent(in) :: iframe
      logical :: file_exists

      sevt1 = 'isfluid.raw'
      
      inquire(file=trim(sevt1), exist=file_exists)
      if (.not. file_exists) then
         call doerror(6,'ERROR: unable to find the file: '//trim(sevt1))
      end if    
      
      open(unit=345,file=trim(sevt1), &
         status='old',action='read',access='stream',form='unformatted')

      read(345)arr_3d
      isfluid(1:nx,1:ny,1:nz)= int(arr_3d(1:nx,1:ny,1:nz),kind=isf) 

      close(345)

   end subroutine read_isfluid_serial
   
   subroutine read_init_serial(iframe,hfields_s,phifields_s)

      implicit none

      integer, intent(in) :: iframe
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s,phifields_s
      logical :: file_exists
      integer :: ii,jj,kk,myblock,xblock,yblock,zblock
      
      sevt1 = 'rho.raw'
      
      inquire(file=trim(sevt1), exist=file_exists)
      if (.not. file_exists) then
         call doerror(6,'ERROR: unable to find the file: '//trim(sevt1))
      end if    
      
      open(unit=345,file=trim(sevt1), &
         status='old',action='read',access='stream',form='unformatted')

      read(345)arr_3d
      
      do k=1,nz
  	     zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
         do j=1,ny
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            do i=1,nx
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz  
               hfields_s(ii,jj,kk,1,myblock)=real(arr_3d(i,j,k),kind=strdb)  
             enddo
         enddo
      enddo 

      close(345)
      
      sevt1 = 'u.raw'
      
      inquire(file=trim(sevt1), exist=file_exists)
      if (.not. file_exists) then
         call doerror(6,'ERROR: unable to find the file: '//trim(sevt1))
      end if    
      
      open(unit=345,file=trim(sevt1), &
         status='old',action='read',access='stream',form='unformatted')

      read(345)arr_3d
      
      do k=1,nz
  	     zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
         do j=1,ny
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            do i=1,nx
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz  
               hfields_s(ii,jj,kk,2,myblock)=real(arr_3d(i,j,k),kind=strdb)  
             enddo
         enddo
      enddo 
      
      close(345)      
      
      sevt1 = 'v.raw'
      
      inquire(file=trim(sevt1), exist=file_exists)
      if (.not. file_exists) then
         call doerror(6,'ERROR: unable to find the file: '//trim(sevt1))
      end if    
      
      open(unit=345,file=trim(sevt1), &
         status='old',action='read',access='stream',form='unformatted')

      read(345)arr_3d
      
      do k=1,nz
  	     zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
         do j=1,ny
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            do i=1,nx
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz  
               hfields_s(ii,jj,kk,3,myblock)=real(arr_3d(i,j,k),kind=strdb)  
             enddo
         enddo
      enddo 

      close(345)   
      
      sevt1 = 'w.raw'
      
      inquire(file=trim(sevt1), exist=file_exists)
      if (.not. file_exists) then
         call doerror(6,'ERROR: unable to find the file: '//trim(sevt1))
      end if    
      
      open(unit=345,file=trim(sevt1), &
         status='old',action='read',access='stream',form='unformatted')

      read(345)arr_3d
      
      do k=1,nz
  	     zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
         do j=1,ny
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            do i=1,nx
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz  
               hfields_s(ii,jj,kk,4,myblock)=real(arr_3d(i,j,k),kind=strdb)  
             enddo
         enddo
      enddo 
      
      close(345)      

#ifdef TWOCOMPONENT
      sevt1 = 'phi.raw'
      
      inquire(file=trim(sevt1), exist=file_exists)
      if (.not. file_exists) then
         call doerror(6,'ERROR: unable to find the file: '//trim(sevt1))
      end if    
      
      open(unit=345,file=trim(sevt1), &
         status='old',action='read',access='stream',form='unformatted')

      read(345)arr_3d
      
      do k=1,nz
  	     zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
         do j=1,ny
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            do i=1,nx
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz   
               phifields_s(ii,jj,kk,1,myblock)=real(arr_3d(i,j,k),kind=strdb)  
             enddo
         enddo
      enddo 

      close(345)
             
#endif         

   end subroutine read_init_serial

   !---------------------------------------------------------------------------------------------
   ! Restart file output/restart.raw, format version 2 (docs/RESTART.md).
   ! Layout: [0, D0) data region, NARR global arrays of lx*ly*lz reals of RB = max(strdb,4) bytes, Fortran order,
   ! interior nodes (solid included, no halo); array a at byte (a-1)*N*RB, N = lx*ly*lz. [D0, D) the solid mask:
   ! mask_kind 1 = one bit per node (bit mod(gi-1,8), least significant first, of byte (gi-1)/8 of the line (gj,gk);
   ! lines of ceil(lx/8) bytes in global order), mask_kind 2 = one byte per node (written when the local size nx is
   ! not a multiple of 8, so that no byte is shared by two ranks). [D, S) the trailer of T bytes, int32 words: the
   ! fixed part (104 bytes: iframe, iframe2D, step, version, T, RB, lx, ly, lz, NARR, NSCAL, build bits, lattice,
   ! strdb, db, periodicity bits, openbc and the six open-face types, llagrange, lagrange_every, mask_kind), the
   ! array directory (NARR ids, padded to an even number of words), NSCAL scalar records (int32 id, int32 0, real64
   ! value) and the tail (T, magic 'LBRS'). Array ids: 100*role + component; role 1 newest hfields, 2 other hfields,
   ! 3 newest phi, 4 other phi. The writer saves the newest buffers and the parts of the other buffers that the next
   ! steps read: the previous-step velocity (202-204) without FUSED_MOMENTS and with DENSRATIO, the other phi buffer
   ! (401) with TWOCOMPONENT and INTERNAL_OBSTACLES (the obstacle ghosts of phi have memory); lrestart_full writes
   ! both buffers whole. Scalar ids: 1 phase-mass target, 2 BCPHIFLUX inflow, 3 wettab_r (TWOCOMPONENT and
   ! INTERNAL_OBSTACLES); 4 smago_c2 (SMAGORINSKI); 5 number of solid interior nodes; 11-34 open-boundary values
   ! (INTERNAL_OBSTACLES, openbc = 1); 41-60 the physical parameters read in the time step (visc1, fx, fy, fz; visc2,
   ! tau_diff, sigma, width; rho_r, rho_b; A_rep, cosOppT, q_th; mu_max, Ks; abc_ampl, abc_a, abc_b, abc_c, abc_mode);
   ! 61 the fingerprint of the ABC field (MULTIHIT, forcing revision 2; known to MULTIHIT builds only, through the
   ! macros below, which leave the other builds as they were). Sequence: restart_validate (before anything in the run
   ! directory is created or changed: format checks F1-F17, exactness checks X1-X17, refusal unless lrestart_exact =
   ! .false.), then restart_load; write_restart at the end of the run. v1.1.2 files: a declared migration only.
#ifdef MULTIHIT
#define RST_LAST_SCALAR 61
#define RST_ABC_F17 ;call rst_abc_f17(sids(a),svals(a),found)
#define RST_ABC_X17 ;call rst_abc_x17(nscal,sids,svals,line);if(len_trim(line)>0)call notexact(trim(line))
#else
#define RST_LAST_SCALAR 60
#define RST_ABC_F17
#define RST_ABC_X17
#endif
   !---------------------------------------------------------------------------------------------

   ! dir_out = 'output' plus the path delimiter (the rule of init_output); no file-system access.
   subroutine set_dir_out()

      implicit none

      character(len=255) :: path

      path=repeat(' ',255)
      call getcwd(path)
      delimiter=path(1:1)
      if(delimiter==' ')delimiter='/'
      dir_out='output'//delimiter

   end subroutine set_dir_out

   ! Create output/ (rank 0, libc mkdir, no shell) when the run writes frames or a restart file.
   ! A failed mkdir is accepted if the directory exists afterwards (another process may have
   ! created it); otherwise every rank stops.
   subroutine make_dir_out()

      implicit none

      logical :: lex
      integer(c_int) :: ret
      integer :: ios
      character(len=256) :: msg

      if(.not.((lprint .and. (lvtk .or. lraw)) .or. lwriterestart .or. time_limit>ZERO))return
      if(myrank==0)then
        inquire(file=trim(dir_out),exist=lex,iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail('output','inquire',msg)
        if(.not. lex)then
          ret=c_mkdir('output'//c_null_char,int(o'755',c_int))
          if(ret/=0)then
            inquire(file=trim(dir_out),exist=lex,iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail('output','inquire',msg)
            if(.not. lex)then
              write(msg,'(a,i0)')'return value ',ret
              call restart_fail('output','mkdir',msg)
            endif
          endif
        endif
      endif
      call barrier_world()

   end subroutine make_dir_out

   ! Number of solid interior nodes (isfluid == 0) of the whole domain, scalar id 5; collective.
   subroutine restart_geometry_id()

      implicit none

      integer(int64), dimension(1) :: cnt
      integer :: ii,jj,kk

      cnt(1)=0_int64
      do kk=1,nz
        do jj=1,ny
          do ii=1,nx
            if(isfluid(ii,jj,kk)==0)cnt(1)=cnt(1)+1_int64
          enddo
        enddo
      enddo
      call sum_world_i8arr(1,cnt)
      restart_geo_nsolid=cnt(1)

   end subroutine restart_geometry_id

   ! F16: an I/O operation on the restart file failed on this rank; stop every rank. The message
   ! is cut at a NUL character (the iomsg text of the runtime may carry one).
   subroutine restart_fail(fname,what,msg)

      implicit none

      character(len=*), intent(in) :: fname,what,msg
      integer :: k

      k=index(msg,achar(0))-1
      if(k<0)k=len(msg)
      write(6,'(a,i0,a)')'RESTART ERROR: '//trim(fname)//': '//trim(what)//' failed: '// &
       trim(msg(1:k))//' (rank ',myrank,')'
      call restart_abort()

   end subroutine restart_fail

   ! Close a unit of the restart file; a failure is F16.
   subroutine restart_close(u,fname)

      implicit none

      integer, intent(in) :: u
      character(len=*), intent(in) :: fname
      integer :: ios
      character(len=256) :: msg

      close(u,iostat=ios,iomsg=msg)
      if(ios/=0)call restart_fail(fname,'close',msg)

   end subroutine restart_close

   ! libc rename of the temporary file onto the restart file (atomic within one directory).
   subroutine restart_rename(from,to)

      implicit none

      character(len=*), intent(in) :: from,to
      integer(c_int) :: ret
      character(len=mxln+40) :: msg

      ret=c_rename(trim(from)//c_null_char,trim(to)//c_null_char)
      if(ret/=0)then
        write(msg,'(a,i0,a)')'return value ',ret,', target '//trim(to)
        call restart_fail(from,'rename',msg)
      endif

   end subroutine restart_rename

   function rst_r2s(x) result(s)

      implicit none

      real(real64), intent(in) :: x
      character(len=:), allocatable :: s
      character(len=40) :: b

      write(b,'(es24.16)')x
      s=trim(adjustl(b))

   end function rst_r2s

   function rst_i2s(n) result(s)

      implicit none

      integer(int64), intent(in) :: n
      character(len=:), allocatable :: s
      character(len=24) :: b

      write(b,'(i0)')n
      s=trim(b)

   end function rst_i2s

   ! Build bits of the trailer (one bit per macro that changes the arithmetic or the state).
   integer function restart_build_bits()

      implicit none

      restart_build_bits=0
#ifdef TWOCOMPONENT
      restart_build_bits=ibset(restart_build_bits,0)
#endif
#ifdef DENSRATIO
      restart_build_bits=ibset(restart_build_bits,1)
#endif
#ifdef CSF
      restart_build_bits=ibset(restart_build_bits,2)
#endif
#ifdef INTERNAL_OBSTACLES
      restart_build_bits=ibset(restart_build_bits,3)
#endif
#ifdef FUSED_MOMENTS
      restart_build_bits=ibset(restart_build_bits,4)
#endif
#ifdef BOUNCE_BACK
      restart_build_bits=ibset(restart_build_bits,5)
#endif
#ifdef SMAGORINSKI
      restart_build_bits=ibset(restart_build_bits,6)
#endif
#ifdef REPULSIVE_FLUX
      restart_build_bits=ibset(restart_build_bits,7)
#endif
#ifdef MONOD
      restart_build_bits=ibset(restart_build_bits,8)
#endif
#ifdef MULTIHIT
      restart_build_bits=ibset(restart_build_bits,9)
#endif
#ifdef BCPHIFLUX
      restart_build_bits=ibset(restart_build_bits,10)
#endif
#ifdef HIGHORDER
      restart_build_bits=ibset(restart_build_bits,11)
#endif
#ifdef BUOYANCY_FORCING
      restart_build_bits=ibset(restart_build_bits,12)
#endif
#ifdef IMPOSED_PRESSURE_GRADIENT
      restart_build_bits=ibset(restart_build_bits,13)
#endif
#ifdef WETTABILITY
      restart_build_bits=ibset(restart_build_bits,14)
#endif
#ifdef TWOCOMPONENT
      ! bit 15: the closure of diffusion and sharpening at the solids in use (lplc, resolved from
      ! phase_link_closure by setup_phase_link_closure before any restart file is read or
      ! written): the link closure changes the phase update next to the solids, so a continuation
      ! across a switch of the path is not exact. Files written before the selection at run time
      ! have the bit set only if their build had the PHASE_LINK_CLOSURE macro (link closure), so
      ! the bit keeps its meaning.
      if(lplc)restart_build_bits=ibset(restart_build_bits,15)
#endif
#ifdef LBFAST_CPP_BACKEND
      ! bits 16-19: the code of the GPU backend of the fused collide-and-stream kernel (decision H1,
      ! 2026-12-09; docs/RESTART.md): 0 CUDA Fortran (the default build, and every file written
      ! before the C++ backends existed), 1 CUDA C++ (LBFAST_BACKEND=cuda_cpp; written as bit 16
      ! since 2026-12-04, so codes 0 and 1 are the bits of every earlier file), 2 HIP C++
      ! (LBFAST_BACKEND=hip_cpp); 3 OpenCL, 4 SYCL, 5 CPU C++ named for future backends, 6-15
      ! unassigned. Bit 20, with code 2 only: the platform of HIP, 0 AMD, 1 NVIDIA. Bits 21-23
      ! reserved. The backends give the same operations rounded differently (each compiler
      ! contracts multiply-adds in its own way), so a continuation across backends, or across the
      ! platforms of HIP, is not exact.
#if defined(LBFAST_HIP_CPP)
      restart_build_bits=ior(restart_build_bits,ishft(2,16))
#if defined(LBFAST_HIP_NVIDIA)
      restart_build_bits=ibset(restart_build_bits,20)
#endif
#else
      restart_build_bits=ibset(restart_build_bits,16)
#endif
#endif
#if defined(HIGHORDER) && defined(LBFAST_CPP_BACKEND)
      ! bit 24: the numerical revision of the high-order kernel of the C++ backends (cuda_cpp and hip_cpp on
      ! either platform; EXPERIMENTAL, docs/RESTART.md). Set: the revision of 2026-12-18 (cpp-highorder
      ! 7b577f0: gather accumulators pinned before the barriers, the coefficients of orders three to six in one
      ! pass in every layout, no contraction of multiply-adds in the per-node blocks on AMD), the first that
      ! records itself. Clear in every other file: CUDA Fortran, the second order, and the high-order files of
      ! the C++ backends written up to 7b577f0, whose arithmetic is not identified (b92050d and earlier round
      ! differently), so their exact continuation is refused here (a warm start is admitted). Not the layout
      ! of the shared buffer nor the compute tile (equivalent bit for bit). No version before this one set a
      ! bit above 20 in a file, and every reader of format 2 compares the whole build word, so an earlier
      ! reader refuses the exact continuation of such a file too.
      restart_build_bits=ibset(restart_build_bits,24)
#endif

   end function restart_build_bits

   ! Array ids this run writes, in file order.
   subroutine restart_id_list(narr,ids)

      implicit none

      integer, intent(out) :: narr
      integer, dimension(RESTART_MAX_NARR), intent(out) :: ids
      integer, dimension(10), parameter :: horder=(/1,2,3,4,5,8,9,6,10,7/)
      logical :: lold,lphi
      integer :: c

      ids=0
      narr=0
      do c=1,10
        narr=narr+1
        ids(narr)=100+horder(c)
      enddo
#ifdef TWOCOMPONENT
      narr=narr+1
      ids(narr)=301
#endif
      lold=lrestart_full
#if !defined(FUSED_MOMENTS) && defined(DENSRATIO)
      lold=.true.
#endif
      if(lold)then
        do c=2,4
          narr=narr+1
          ids(narr)=200+c
        enddo
      endif
      if(lrestart_full)then
        do c=1,10
          if(horder(c)>=2 .and. horder(c)<=4)cycle
          narr=narr+1
          ids(narr)=200+horder(c)
        enddo
      endif
#ifdef TWOCOMPONENT
      lphi=lrestart_full
#ifdef INTERNAL_OBSTACLES
      lphi=.true.
#endif
      if(lphi)then
        narr=narr+1
        ids(narr)=401
      endif
#endif

   end subroutine restart_id_list
#ifdef LBFAST_CPP_BACKEND

   ! C++ backend: true when the restart file this run writes holds arrays of the other buffer of the
   ! moments (ids 2xx, with lrestart_full), whose host copy write_restart then needs
   logical function restart_other_buffer()
      implicit none
      integer :: narr
      integer, dimension(RESTART_MAX_NARR) :: ids
      call restart_id_list(narr,ids)
      restart_other_buffer=any(ids(1:narr)/100==2)
   end function restart_other_buffer
#endif

   ! Scalar records this run writes, ascending ids, values widened exactly to real64.
   subroutine restart_scalar_list(nscal,sids,svals)

      implicit none

      integer, intent(out) :: nscal
      integer, dimension(RESTART_MAX_NSCAL), intent(out) :: sids
      real(real64), dimension(RESTART_MAX_NSCAL), intent(out) :: svals
      real(real64), dimension(4,6) :: obv
      integer :: f,q

      sids=0
      svals=0.0_real64
      nscal=0
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      call add(1,real(global_phi_sum_ini,real64))
      call add(2,real(global_phi_change,real64))
      call add(3,real(wettab_r,real64))
#endif
#ifdef SMAGORINSKI
      ! the Smagorinsky constant (C_s Delta)^2, a compile-time parameter
      call add(4,real(smago_c2,real64))
#endif
      call add(5,real(restart_geo_nsolid,real64))
#ifdef INTERNAL_OBSTACLES
      if(openbc==1)then
        obv(1,1:2)=real(openbc_press_x,real64)
        obv(2,1:2)=real(openbc_u_x,real64)
        obv(3,1:2)=real(openbc_v_x,real64)
        obv(4,1:2)=real(openbc_w_x,real64)
        obv(1,3:4)=real(openbc_press_y,real64)
        obv(2,3:4)=real(openbc_u_y,real64)
        obv(3,3:4)=real(openbc_v_y,real64)
        obv(4,3:4)=real(openbc_w_y,real64)
        obv(1,5:6)=real(openbc_press_z,real64)
        obv(2,5:6)=real(openbc_u_z,real64)
        obv(3,5:6)=real(openbc_v_z,real64)
        obv(4,5:6)=real(openbc_w_z,real64)
        do f=1,6
          do q=1,4
            call add(10+4*(f-1)+q,obv(q,f))
          enddo
        enddo
      endif
#endif
      call add(41,real(visc1,real64))
      call add(42,real(fx,real64))
      call add(43,real(fy,real64))
      call add(44,real(fz,real64))
#ifdef TWOCOMPONENT
      call add(45,real(visc2,real64))
      call add(46,real(tau_diff,real64))
      call add(47,real(sigma,real64))
      call add(48,real(width,real64))
#endif
#ifdef DENSRATIO
      call add(49,real(rho_r,real64))
      call add(50,real(rho_b,real64))
#endif
#ifdef REPULSIVE_FLUX
      call add(51,real(A_rep,real64))
      call add(52,real(cosOppT,real64))
      call add(53,real(q_th,real64))
#endif
#ifdef MONOD
      call add(54,real(mu_max,real64))
      call add(55,real(Ks,real64))
#endif
#ifdef MULTIHIT
      ! the ABC forcing (setup_abc_forcing), set from these inputs at every start; 61 its fingerprint
      call add(56,real(abc_ampl,real64))
      call add(57,real(abc_a,real64))
      call add(58,real(abc_b,real64))
      call add(59,real(abc_c,real64))
      call add(60,real(abc_mode,real64));call add(61,real(abc_fp52,real64))
#endif

   contains

      subroutine add(ident,val)
         integer, intent(in) :: ident
         real(real64), intent(in) :: val
         nscal=nscal+1
         sids(nscal)=ident
         svals(nscal)=val
      end subroutine add

   end subroutine restart_scalar_list

   ! Name of a physical-parameter scalar id (41-60).
   function restart_phys_name(ident) result(s)

      implicit none

      integer, intent(in) :: ident
      character(len=:), allocatable :: s
      character(len=8), dimension(41:60), parameter :: names=(/'visc1   ','fx      ', &
       'fy      ','fz      ','visc2   ','tau_diff','sigma   ','width   ','rho_r   ', &
       'rho_b   ','A_rep   ','cosOppT ','q_th    ','mu_max  ','Ks      ','abc_ampl', &
       'abc_a   ','abc_b   ','abc_c   ','abc_mode'/)

      s=trim(names(ident))

   end function restart_phys_name

   ! The fixed trailer words this run writes (indices 1..26 = byte offsets 0..100), apart from
   ! the counters, the step, the version, T, NARR and NSCAL, which the callers set.
   subroutine restart_fixed_words(w)

      implicit none

      integer, dimension(26), intent(out) :: w

      w=0
      w(6)=max(strdb,4)
      w(7)=lx
      w(8)=ly
      w(9)=lz
      w(12)=restart_build_bits()
      w(13)=LATTICE
      w(14)=strdb
      w(15)=db
      w(16)=pbc_x+2*pbc_y+4*pbc_z
#ifdef INTERNAL_OBSTACLES
      w(17)=openbc
      if(openbc==1)then
        w(18:19)=openbc_type_x(1:2)
        w(20:21)=openbc_type_y(1:2)
        w(22:23)=openbc_type_z(1:2)
      endif
#endif
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      if(llagrange)w(24)=1
      w(25)=lagrange_every
#endif
      if(mod(nx,8)==0)then
        w(26)=1
      else
        w(26)=2
      endif

   end subroutine restart_fixed_words

   ! Bytes of the solid mask of kind mk for the global grid.
   function restart_mask_bytes(mk) result(mb)

      implicit none

      integer, intent(in) :: mk
      integer(int64) :: mb

      if(mk==1)then
        mb=int(ly,int64)*int(lz,int64)*int((lx+7)/8,int64)
      elseif(mk==2)then
        mb=int(lx,int64)*int(ly,int64)*int(lz,int64)
      else
        mb=-1_int64
      endif

   end function restart_mask_bytes

   ! The whole trailer (T/4 int32 words) of a file with the given counters, ids and scalars.
   subroutine restart_build_trailer(iframew,iframe2Dw,stepw,narr,ids,nscal,sids,svals,tr)

      implicit none

      integer, intent(in) :: iframew,iframe2Dw,stepw,narr,nscal
      integer, dimension(RESTART_MAX_NARR), intent(in) :: ids
      integer, dimension(RESTART_MAX_NSCAL), intent(in) :: sids
      real(real64), dimension(RESTART_MAX_NSCAL), intent(in) :: svals
      integer(int32), allocatable, dimension(:), intent(out) :: tr
      integer :: t,nw,base,s
      integer, dimension(26) :: w

      t=RESTART_FIXED_BYTES+4*(narr+mod(narr,2))+16*nscal+8
      nw=t/4
      allocate(tr(nw))
      tr=0
      call restart_fixed_words(w)
      w(1)=iframew
      w(2)=iframe2Dw
      w(3)=stepw
      w(4)=RESTART_VERSION
      w(5)=t
      w(10)=narr
      w(11)=nscal
      tr(1:26)=int(w,int32)
      tr(27:26+narr)=int(ids(1:narr),int32)
      base=26+narr+mod(narr,2)
      do s=1,nscal
        tr(base+4*(s-1)+1)=int(sids(s),int32)
        tr(base+4*(s-1)+2)=0_int32
        tr(base+4*(s-1)+3:base+4*(s-1)+4)=transfer(svals(s),tr(1:2))
      enddo
      tr(nw-1)=int(t,int32)
      tr(nw)=int(RESTART_MAGIC,int32)

   end subroutine restart_build_trailer

   ! Component c of the interior of the tiled array src (hfields or phifields) into arr_3d
   ! (rb = 4) or buf8 (rb = 8), widened exactly to the kind of the file.
   subroutine restart_pack(src,c,rb,buf8)

      implicit none

      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: src
      integer, intent(in) :: c,rb
      real(kind=8), allocatable, dimension(:,:,:) :: buf8
      integer :: ii,jj,kk,i1,j1,k1,xb,yb,zb,mb

      do kk=1,nz
        zb=(kk+2*TILE_DIMz-1)/TILE_DIMz
        k1=kk-zb*TILE_DIMz+2*TILE_DIMz
        do jj=1,ny
          yb=(jj+2*TILE_DIMy-1)/TILE_DIMy
          j1=jj-yb*TILE_DIMy+2*TILE_DIMy
          do ii=1,nx
            xb=(ii+2*TILE_DIMx-1)/TILE_DIMx
            i1=ii-xb*TILE_DIMx+2*TILE_DIMx
            mb=(xb-1)+(yb-1)*nxblock+(zb-1)*nxyblock+1
            if(rb==4)then
              arr_3d(ii,jj,kk)=real(src(i1,j1,k1,c,mb),kind=4)
            else
              buf8(ii,jj,kk)=real(src(i1,j1,k1,c,mb),kind=8)
            endif
          enddo
        enddo
      enddo

   end subroutine restart_pack

   ! Inverse of restart_pack: arr_3d or buf8 into component c of the interior of dst.
   subroutine restart_unpack(dst,c,rb,buf8)

      implicit none

      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: dst
      integer, intent(in) :: c,rb
      real(kind=8), allocatable, dimension(:,:,:) :: buf8
      integer :: ii,jj,kk,i1,j1,k1,xb,yb,zb,mb

      do kk=1,nz
        zb=(kk+2*TILE_DIMz-1)/TILE_DIMz
        k1=kk-zb*TILE_DIMz+2*TILE_DIMz
        do jj=1,ny
          yb=(jj+2*TILE_DIMy-1)/TILE_DIMy
          j1=jj-yb*TILE_DIMy+2*TILE_DIMy
          do ii=1,nx
            xb=(ii+2*TILE_DIMx-1)/TILE_DIMx
            i1=ii-xb*TILE_DIMx+2*TILE_DIMx
            mb=(xb-1)+(yb-1)*nxblock+(zb-1)*nxyblock+1
            if(rb==4)then
              dst(i1,j1,k1,c,mb)=real(arr_3d(ii,jj,kk),kind=strdb)
            else
              dst(i1,j1,k1,c,mb)=real(buf8(ii,jj,kk),kind=strdb)
            endif
          enddo
        enddo
      enddo

   end subroutine restart_unpack

   ! write_restart: writes output/restart.raw from the newest buffers hnew (and phinew) and the
   ! other buffers hold (and phiold), on the host after an update from the device. The file is
   ! written to output/restart.raw.tmp, checked for its size and renamed; any failure stops the
   ! run before the rename (F16), so the previous restart.raw is kept. One rank: Fortran stream
   ! I/O; several ranks: collective MPI-IO for the arrays and the mask, then rank 0 appends the
   ! trailer. stepw is the global step of the state.
   subroutine write_restart(iframew,iframe2Dw,stepw,hnew,hold &
#ifdef TWOCOMPONENT
    ,phinew,phiold &
#endif
    )

      implicit none

      integer, intent(in) :: iframew,iframe2Dw,stepw
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hnew,hold
#ifdef TWOCOMPONENT
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phinew,phiold
#endif
      integer :: narr,nscal,a,rb,u,ios,mk,role,c,nbx,ii,jj,kk,ib,bit,iv
      integer, dimension(RESTART_MAX_NARR) :: ids
      integer, dimension(RESTART_MAX_NSCAL) :: sids
      real(real64), dimension(RESTART_MAX_NSCAL) :: svals
      integer(int32), allocatable, dimension(:) :: tr
      real(kind=8), allocatable, dimension(:,:,:) :: buf8
      integer(kind=1), allocatable, dimension(:,:,:) :: mbuf
      integer(int64) :: n,d0,dtot,sz,disp
      integer, dimension(3) :: gs,ls,st
      character(len=mxln) :: tmp,fin
      character(len=256) :: msg
      logical :: lex
#ifdef MPI
      integer :: fh
#endif

      tmp=trim(dir_out)//'restart.raw.tmp'
      fin=trim(dir_out)//'restart.raw'
      call restart_id_list(narr,ids)
      call restart_scalar_list(nscal,sids,svals)
      rb=max(strdb,4)
      if(mod(nx,8)==0)then
        mk=1
        nbx=nx/8
      else
        mk=2
        nbx=nx
      endif
      call restart_build_trailer(iframew,iframe2Dw,stepw,narr,ids,nscal,sids,svals,tr)
      n=int(lx,int64)*int(ly,int64)*int(lz,int64)
      d0=n*int(rb,int64)*int(narr,int64)
      dtot=d0+restart_mask_bytes(mk)
      if(rb==8)allocate(buf8(nx,ny,nz))

      ! host copies of the buffers the file holds
#ifdef LBFAST_CPP_BACKEND
      ! C++ backend: hnew and hold are already host copies: the integrator downloads them from the
      ! device fields before this call (restart_other_buffer tells whether hold is written)
#else
      !$acc update host(hnew)
      if(any(ids(1:narr)/100==2))then
        !$acc update host(hold)
      endif
#endif
#ifdef TWOCOMPONENT
      !$acc update host(phinew)
      if(any(ids(1:narr)==401))then
        !$acc update host(phiold)
      endif
#endif
      !$acc wait

      ! solid mask of this subdomain
      allocate(mbuf(nbx,ny,nz))
      do kk=1,nz
        do jj=1,ny
          if(mk==1)then
            do ib=1,nbx
              iv=0
              do bit=0,7
                ii=8*(ib-1)+bit+1
                if(isfluid(ii,jj,kk)==0)iv=ibset(iv,bit)
              enddo
              if(iv>127)iv=iv-256
              mbuf(ib,jj,kk)=int(iv,kind=1)
            enddo
          else
            do ii=1,nx
              if(isfluid(ii,jj,kk)==0)then
                mbuf(ii,jj,kk)=1_1
              else
                mbuf(ii,jj,kk)=0_1
              endif
            enddo
          endif
        enddo
      enddo

      if(nprocs==1)then
        open(newunit=u,file=trim(tmp),status='replace',access='stream',form='unformatted', &
         action='write',iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(tmp,'open',msg)
        do a=1,narr
          call restart_pick(ids(a),role,c)
          call restart_pack_role(role,c)
          if(rb==4)then
            write(u,iostat=ios,iomsg=msg)arr_3d
          else
            write(u,iostat=ios,iomsg=msg)buf8
          endif
          if(ios/=0)call restart_fail(tmp,'write',msg)
        enddo
        write(u,iostat=ios,iomsg=msg)mbuf
        if(ios/=0)call restart_fail(tmp,'write',msg)
        write(u,iostat=ios,iomsg=msg)tr
        if(ios/=0)call restart_fail(tmp,'write',msg)
        close(u,iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(tmp,'close',msg)
#ifdef MPI
      else
        if(myrank==0)then
          inquire(file=trim(tmp),exist=lex,iostat=ios,iomsg=msg)
          if(ios/=0)call restart_fail(tmp,'inquire',msg)
          if(lex)call restart_mpiio_delete(tmp)
        endif
        call barrier_world()
        call restart_mpiio_open(tmp,.true.,fh)
        do a=1,narr
          call restart_pick(ids(a),role,c)
          call restart_pack_role(role,c)
          disp=int(a-1,int64)*n*int(rb,int64)
          if(rb==4)then
            call restart_mpiio_r4(fh,.true.,disp,arr_3d,tmp)
          else
            call restart_mpiio_r8(fh,.true.,disp,buf8,tmp)
          endif
        enddo
        if(mk==1)then
          gs=(/(lx+7)/8,ly,lz/)
          st=(/nx*coords(1)/8,ny*coords(2),nz*coords(3)/)
        else
          gs=(/lx,ly,lz/)
          st=(/nx*coords(1),ny*coords(2),nz*coords(3)/)
        endif
        ls=(/nbx,ny,nz/)
        call restart_mpiio_i1(fh,.true.,d0,gs,ls,st,mbuf,tmp)
        call restart_mpiio_close(fh,tmp,.true.)
        call barrier_world()
        if(myrank==0)then
          open(newunit=u,file=trim(tmp),status='old',access='stream',form='unformatted', &
           action='write',iostat=ios,iomsg=msg)
          if(ios/=0)call restart_fail(tmp,'open',msg)
          write(u,pos=dtot+1_int64,iostat=ios,iomsg=msg)tr
          if(ios/=0)call restart_fail(tmp,'write',msg)
          close(u,iostat=ios,iomsg=msg)
          if(ios/=0)call restart_fail(tmp,'close',msg)
        endif
#endif
      endif

      if(myrank==0)then
        sz=-1_int64
        inquire(file=trim(tmp),size=sz,iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(tmp,'size',msg)
        if(sz/=dtot+int(size(tr),int64)*4_int64)then
          write(msg,'(a,i0,a,i0)')'size ',sz,', expected ',dtot+int(size(tr),int64)*4_int64
          call restart_fail(tmp,'size',msg)
        endif
        call restart_rename(tmp,fin)
        write(6,'(a,i0,a,i0,a,i0,a,i0,a)')'restart written: '//trim(fin)//', step ',stepw,', ', &
         narr,' arrays of ',rb,'-byte reals, ',dtot+int(size(tr),int64)*4_int64,' bytes'
        call flush(6)
      endif
      call barrier_world()
      deallocate(mbuf,tr)
      if(allocated(buf8))deallocate(buf8)

   contains

      subroutine restart_pack_role(rl,cc)
         integer, intent(in) :: rl,cc
         select case(rl)
         case(1)
           call restart_pack(hnew,cc,rb,buf8)
         case(2)
           call restart_pack(hold,cc,rb,buf8)
#ifdef TWOCOMPONENT
         case(3)
           call restart_pack(phinew,1,rb,buf8)
         case(4)
           call restart_pack(phiold,1,rb,buf8)
#endif
         end select
      end subroutine restart_pack_role

   end subroutine write_restart

   ! Role and component of an array id.
   subroutine restart_pick(ident,role,c)

      implicit none

      integer, intent(in) :: ident
      integer, intent(out) :: role,c

      role=ident/100
      c=mod(ident,100)

   end subroutine restart_pick

   ! restart_validate: checks output/restart.raw before anything in the run directory is created
   ! or changed. Rank 0 reads the size and the trailer with Fortran stream I/O and runs the
   ! format checks (F1-F17, always fatal) and the exactness checks X1-X12, X13 (count), X15,
   ! X16, X17 (MULTIHIT), printing every failing line; it broadcasts the status and the trailer, which
   ! every rank parses into the module state of the reader; then the collective comparison of the
   ! packed solid mask with this run's solid nodes (X13). If any X check failed, the run stops
   ! (F14) unless lrestart_exact=.false. (warning W2: a declared warm start). Finally rank 0
   ! prints a warning for every build option and setting without a restart test (Q lines).
   ! Changes no run variable and no file.
   subroutine restart_validate()

      implicit none

      integer, dimension(4) :: hdr
      integer, allocatable, dimension(:) :: words
      integer(int64) :: ndiff,gfirst,gg,n
      integer :: nw,nxfail,gi1,gj1,gk1
      character(len=mxln) :: fin
      character(len=400) :: line

      fin=trim(dir_out)//'restart.raw'
      hdr=0
      nw=0
      if(myrank==0)then
        call restart_check_file(fin,hdr(1),hdr(2),hdr(3),words,nw)
        hdr(4)=nw
      endif
      call bcast_world_iarr(4,hdr)
      if(hdr(1)/=0)then
        call barrier_world()
        call restart_abort()
      endif
      if(myrank/=0)allocate(words(hdr(4)))
      call bcast_world_iarr(hdr(4),words)
      call restart_parse_trailer(words,hdr(2))
      deallocate(words)
      nxfail=hdr(3)

      ! X13, collective: the packed mask against this run's solid nodes
      if(rst_layout==0)then
        call restart_check_mask(fin,ndiff,gfirst)
        if(ndiff>0)then
          nxfail=nxfail+1
          if(myrank==0)then
            n=int(lx,int64)*int(ly,int64)
            gk1=int(gfirst/n)+1
            gg=gfirst-int(gk1-1,int64)*n
            gj1=int(gg/int(lx,int64))+1
            gi1=int(gg-int(gj1-1,int64)*int(lx,int64))+1
            write(line,'(a,i0,a,i0,a,i0,a,i0,a)')'RESTART NOT EXACT: geometry: ',ndiff, &
             ' nodes differ from the file (first at ',gi1,',',gj1,',',gk1,')'
            write(6,'(a)')trim(line)
          endif
        endif
      endif

      rst_exact=(nxfail==0)
      if(.not. rst_exact)then
        if(lrestart_exact)then
          if(myrank==0)then
            write(6,'(a)')'RESTART ERROR: '//trim(fin)//': the continuation would not be exact; '// &
             'set lrestart_exact=.false. to continue anyway'
            call flush(6)
          endif
          call barrier_world()
          call restart_abort()
        endif
        if(myrank==0)then
          write(6,'(a)')'WARNING: continuing a restart that is not exact (lrestart_exact=.false.)'
          if(rst_layout>0)call restart_legacy_warnings(fin)
        endif
      endif
      if(myrank==0)then
        call restart_q_lines()
        call flush(6)
      endif

   end subroutine restart_validate

   ! Rank 0: format checks and exactness checks of the file fin (restart_validate). ifatal = 1
   ! after a format refusal (its line printed); layout = 0 (v2) or 1..3 (v1.1.2 L1..L3);
   ! nxfail = number of failed exactness checks; words(1:nw) the trailer (for a legacy file a
   ! synthetic trailer: 4-byte reals, the v1.1.2 ids, no scalars, step 0, its counters).
   subroutine restart_check_file(fin,ifatal,layout,nxfail,words,nw)

      implicit none

      character(len=*), intent(in) :: fin
      integer, intent(out) :: ifatal,layout,nxfail,nw
      integer, allocatable, dimension(:), intent(out) :: words
      integer(int32), dimension(2) :: tail
      integer(int32), allocatable, dimension(:) :: w32
      integer(int64) :: s,d,n,nf,l1,l2,l3,mb
      integer :: u,ios,t,rb,narr,nscal,mk,a,b,base,ident,bits,ebits,cnt(2)
      integer :: fcode,bcode,fplat,bplat
      integer :: enarr,enscal,k
      integer, dimension(RESTART_MAX_NARR) :: ids,eids
      integer, dimension(RESTART_MAX_NSCAL) :: sids,esids
      real(real64), dimension(RESTART_MAX_NSCAL) :: svals,esvals
      integer, dimension(26) :: ew
      logical :: lex,found,needold,needphi,needtarget
      character(len=256) :: msg
      character(len=600) :: line
      character(len=:), allocatable :: pre,nex
      character(len=26), dimension(0:16), parameter :: bitnames=(/ &
       'TWOCOMPONENT              ','DENSRATIO                 ','CSF                       ', &
       'INTERNAL_OBSTACLES        ','FUSED_MOMENTS             ','BOUNCE_BACK               ', &
       'SMAGORINSKI               ','REPULSIVE_FLUX            ','MONOD                     ', &
       'MULTIHIT                  ','BCPHIFLUX                 ','HIGHORDER                 ', &
       'BUOYANCY_FORCING          ','IMPOSED_PRESSURE_GRADIENT ','WETTABILITY               ', &
       'link-closure path (bit 15)','C++ CUDA backend (bit 16) '/)

      ifatal=0
      layout=-1
      nxfail=0
      nw=0
      pre='RESTART ERROR: '//trim(fin)//': '
      nex='RESTART NOT EXACT: '

      inquire(file=trim(fin),exist=lex,iostat=ios,iomsg=msg)
      if(ios/=0)call restart_fail(fin,'inquire',msg)
      if(.not. lex)then
        call refuse('file not found')
        return
      endif
      inquire(file=trim(fin)//'.tmp',exist=lex,iostat=ios,iomsg=msg)
      if(ios/=0)call restart_fail(trim(fin)//'.tmp','inquire',msg)
      if(lex)write(6,'(a)')'WARNING: '//trim(fin)//'.tmp exists: a previous restart write did '// &
       'not complete; '//trim(fin)//' is the last complete restart file'
      open(newunit=u,file=trim(fin),access='stream',form='unformatted',action='read', &
       status='old',iostat=ios,iomsg=msg)
      if(ios/=0)call restart_fail(fin,'open',msg)
      s=-1_int64
      inquire(unit=u,size=s,iostat=ios,iomsg=msg)
      if(ios/=0)call restart_fail(fin,'size',msg)
      n=int(lx,int64)*int(ly,int64)*int(lz,int64)
#ifdef TWOCOMPONENT
      nf=11
#else
      nf=10
#endif
      l1=4_int64*nf*n+8_int64
      l2=8_int64*nf*n+8_int64
      l3=4_int64*nf*n
      tail=0
      if(s>=8)then
        read(u,pos=s-7_int64,iostat=ios,iomsg=msg)tail
        if(ios/=0)call restart_fail(fin,'read',msg)
      endif

      if(s>=8 .and. tail(2)==int(RESTART_MAGIC_SWAPPED,int32))then
        call refuse('written with the other byte order')
        call restart_close(u,fin)
        return
      endif

      if(s<8 .or. tail(2)/=int(RESTART_MAGIC,int32))then
        ! not a v2 file: one of the three v1.1.2 layouts, or unrecognised (F15)
        if(s==l1)then
          layout=1
        elseif(s==l2)then
          layout=2
        elseif(s==l3)then
          layout=3
        else
          write(line,'(a,i0,a,i0,1x,i0,1x,i0,a)')'unrecognised layout, size ',s, &
           ' bytes (a v2 file ends with LBRS; v1.1.2 sizes for this build: ',l1,l2,l3,')'
          call refuse(trim(line))
          call restart_close(u,fin)
          return
        endif
        cnt=0
        if(layout==1)then
          read(u,pos=4_int64*nf*n+1_int64,iostat=ios,iomsg=msg)cnt
          if(ios/=0)call restart_fail(fin,'read',msg)
        elseif(layout==2)then
          read(u,pos=8_int64*nf*n+1_int64,iostat=ios,iomsg=msg)cnt
          if(ios/=0)call restart_fail(fin,'read',msg)
        endif
        call restart_close(u,fin)
        write(line,'(a,i0,a)')'v1.1.2 layout L',layout, &
         ': no identity, no step counter and no previous-step state'
        call notexact(trim(line))
        ! synthetic trailer: v1.1.2 ids, 4-byte reals, no scalars, no mask
        narr=int(nf)
        ids=0
        ids(1:10)=(/101,102,103,104,105,108,109,106,110,107/)
        if(nf==11)ids(11)=301
        sids=0
        svals=0.0_real64
        call restart_build_trailer(cnt(1),cnt(2),0,narr,ids,0,sids,svals,w32)
        w32(6)=4_int32
        w32(26)=0_int32
        nw=size(w32)
        allocate(words(nw))
        words=int(w32)
        return
      endif

      ! v2: format checks in the order of docs/RESTART.md
      t=tail(1)
      ! T is bounded by the largest legal trailer before anything is allocated
      if(t<RESTART_FIXED_BYTES+8 .or. int(t,int64)>s .or. mod(t,8)/=0 .or. &
       t>RESTART_FIXED_BYTES+4*(RESTART_MAX_NARR+mod(RESTART_MAX_NARR,2))+16*RESTART_MAX_NSCAL+8)then
        write(line,'(a,i0,a)')'trailer length ',t,' is invalid'
        call refuse(trim(line))
        call restart_close(u,fin)
        return
      endif
      d=s-int(t,int64)
      allocate(w32(t/4))
      read(u,pos=d+1_int64,iostat=ios,iomsg=msg)w32
      if(ios/=0)call restart_fail(fin,'read',msg)
      call restart_close(u,fin)
      if(w32(5)/=t)then
        write(line,'(a,i0,a)')'trailer length ',t,' is invalid'
        call refuse(trim(line))
        return
      endif
      if(w32(4)/=RESTART_VERSION)then
        write(line,'(a,i0,a)')'format version ',w32(4), &
         ' is not supported (this build reads version 2 and v1.1.2 files)'
        call refuse(trim(line))
        return
      endif
      rb=w32(6)
      if(rb/=4 .and. rb/=8)then
        write(line,'(a,i0,a)')'bytes per real ',rb,' is not 4 or 8'
        call refuse(trim(line))
        return
      endif
      if(w32(7)/=lx .or. w32(8)/=ly .or. w32(9)/=lz)then
        write(line,'(a,3(i0,1x),a,i0,1x,i0,1x,i0)')'grid ',w32(7:9), &
         'differs from the input grid ',lx,ly,lz
        call refuse(trim(line))
        return
      endif
      narr=w32(10)
      nscal=w32(11)
      mk=w32(26)
      mb=restart_mask_bytes(mk)
      if(narr<1 .or. narr>RESTART_MAX_NARR .or. nscal<0 .or. nscal>RESTART_MAX_NSCAL .or. mb<0)then
        call bad_sizes()
        return
      endif
      if(t/=RESTART_FIXED_BYTES+4*(narr+mod(narr,2))+16*nscal+8 .or. &
       d/=n*int(rb,int64)*int(narr,int64)+mb)then
        call bad_sizes()
        return
      endif
      if(w32(1)<0 .or. w32(2)<0 .or. w32(3)<0)then
        write(line,'(a,i0,1x,i0,1x,i0,a)')'negative step or frame counter (',w32(3),w32(1),w32(2),')'
        call refuse(trim(line))
        return
      endif
      do a=1,narr
        ident=w32(26+a)
        found=(ident>=101 .and. ident<=110) .or. (ident>=201 .and. ident<=210) .or. &
         ident==301 .or. ident==401
        do b=1,a-1
          if(ids(b)==ident)found=.false.
        enddo
        if(.not. found)then
          write(line,'(a,i0,a)')'array id ',ident,' is unknown or repeated'
          call refuse(trim(line))
          return
        endif
        ids(a)=ident
      enddo
      do a=101,110
        if(.not. any(ids(1:narr)==a))then
          write(line,'(a,i0,a)')'required array id ',a,' is missing'
          call refuse(trim(line))
          return
        endif
      enddo
      base=26+narr+mod(narr,2)
      do a=1,nscal
        ident=w32(base+4*(a-1)+1)
        found=(ident>=1 .and. ident<=5) .or. (ident>=11 .and. ident<=34) .or. &
         (ident>=41 .and. ident<=RST_LAST_SCALAR)
        do b=1,a-1
          if(sids(b)==ident)found=.false.
        enddo
        if(.not. found)then
          write(line,'(a,i0,a)')'scalar id ',ident,' is unknown or repeated'
          call refuse(trim(line))
          return
        endif
        sids(a)=ident
        svals(a)=transfer(w32(base+4*(a-1)+3:base+4*(a-1)+4),1.0_real64)
      enddo
#ifdef TWOCOMPONENT
      if(.not. any(ids(1:narr)==301))then
        call refuse('the file has no phase field (array id 301) but the build is two-component')
        return
      endif
#else
      if(any(ids(1:narr)==301))then
        call refuse('the file has a phase field (array id 301) but the build is one-component')
        return
      endif
#endif
      do a=1,nscal
        found=ieee_is_finite(svals(a))
        if((sids(a)==1 .or. sids(a)==4) .and. svals(a)<0.0_real64)found=.false. RST_ABC_F17
        if(sids(a)==5)then
          if(found)then
            if(svals(a)<0.0_real64 .or. svals(a)>real(n,real64) .or. &
             svals(a)/=aint(svals(a)))found=.false.
          endif
        endif
        if(.not. found)then
          write(line,'(a,i0,a)')'scalar id ',sids(a),' has an invalid value'
          call refuse(trim(line)//' '//rst_r2s(svals(a)))
          return
        endif
      enddo

      ! exactness checks against the values this run would write
      layout=0
      call restart_fixed_words(ew)
      call restart_id_list(enarr,eids)
      call restart_scalar_list(enscal,esids,esvals)
      if(rb/=ew(6))then
        write(line,'(a,i0,a,i0)')'bytes per real: file ',rb,', this build ',ew(6)
        call notexact(trim(line))
      endif
      if(w32(14)/=ew(14))then
        write(line,'(a,i0,a,i0)')'storage kind strdb: file ',w32(14),', this build ',ew(14)
        call notexact(trim(line))
      endif
      if(w32(15)/=ew(15))then
        write(line,'(a,i0,a,i0)')'compute kind db: file ',w32(15),', this build ',ew(15)
        call notexact(trim(line))
      endif
      bits=w32(12)
      ebits=ew(12)
      ! bit 15, the phase closure path at the solids (phase_link_closure): its own message, with
      ! the input value that selects the path the file was written with
      if(btest(bits,15) .neqv. btest(ebits,15))then
        write(line,'(a,i0,a,i0,a,i0,a)')'phase closure path at the solids (1 link closure, '// &
         '0 previous closure): file ',merge(1,0,btest(bits,15)),', this run ', &
         merge(1,0,btest(ebits,15)),'; set phase_link_closure = ',merge(1,0,btest(bits,15)), &
         ' in the fluid namelist to continue exactly'
        call notexact(trim(line))
      endif
      bits=ibclr(bits,15)
      ebits=ibclr(ebits,15)
      ! bits 16-19, the code of the GPU backend of the fused kernel, and bit 20, the platform of HIP
      ! (with code 2 only): their own message, with the backend that continues the file exactly. No
      ! pair of different backends (or platforms) is proven bitwise equivalent, so every difference
      ! is a continuation that is not exact (refused unless lrestart_exact = .false.). A bit 20 with
      ! another code is a reserved bit and is compared below as any other build bit.
      fcode=ibits(bits,16,4)
      bcode=ibits(ebits,16,4)
      fplat=-1
      bplat=-1
      if(fcode==2)fplat=merge(1,0,btest(bits,20))
      if(bcode==2)bplat=merge(1,0,btest(ebits,20))
      if(fcode/=bcode .or. fplat/=bplat)then
        line='GPU backend of the fused kernel: file '//backend_code_name(fcode,fplat)//', this build '// &
         backend_code_name(bcode,bplat)//'; different backends round differently and no pair is '// &
         'proven bitwise equivalent (docs/RESTART.md): '//backend_code_hint(fcode,fplat)
        call notexact(trim(line))
      endif
      do k=16,19
        bits=ibclr(bits,k)
        ebits=ibclr(ebits,k)
      enddo
      if(fplat>=0)bits=ibclr(bits,20)
      if(bplat>=0)ebits=ibclr(ebits,20)
      ! bit 24, the numerical revision of the high-order kernel of the C++ backends: its own message. A file
      ! without it was written by another kernel (CUDA Fortran, the second order: other lines name that) or by
      ! an experimental revision of the C++ high order up to cpp-highorder 7b577f0, whose arithmetic is not
      ! identified: never continued exactly by a build with the bit, and the reverse
      if(btest(bits,24) .neqv. btest(ebits,24))then
        write(line,'(a,i0,a,i0,a)')'numerical revision of the high-order kernel of the C++ backends (build '// &
         'bit 24): file ',merge(1,0,btest(bits,24)),', this build ',merge(1,0,btest(ebits,24)),'; 1 = the '// &
         'revision of 2026-12-18, 0 = another kernel or an experimental revision up to cpp-highorder 7b577f0, '// &
         'whose arithmetic differs or is not identified (docs/RESTART.md)'
        call notexact(trim(line))
      endif
      bits=ibclr(bits,24)
      ebits=ibclr(ebits,24)
      if(bits/=ebits)then
        line='build options differ:'
        ! bits this build does not know (written by a later version) are named by their number
        do b=0,30
          if(btest(bits,b) .neqv. btest(ebits,b))then
            if(b <= 16)then
              write(line(len_trim(line)+1:),'(1x,a,a,i0,a,i0,a)')trim(bitnames(b)),' (file ', &
               merge(1,0,btest(bits,b)),', build ',merge(1,0,btest(ebits,b)),'),'
            else
              write(line(len_trim(line)+1:),'(1x,a,i0,a,i0,a,i0,a)')'build bit ',b,' (file ', &
               merge(1,0,btest(bits,b)),', build ',merge(1,0,btest(ebits,b)),'),'
            endif
          endif
        enddo
        k=len_trim(line)
        if(line(k:k)==',')line(k:k)=' '
        call notexact(trim(line))
      endif
      if(w32(13)/=ew(13))then
        write(line,'(a,i0,a,i0)')'lattice: file ',w32(13),', this build ',ew(13)
        call notexact(trim(line))
      endif
      if(w32(16)/=ew(16))then
        write(line,'(a,3(1x,i0),a,3(1x,i0))')'periodicity pbc_x pbc_y pbc_z: file', &
         iand(w32(16),1),iand(ishft(w32(16),-1),1),iand(ishft(w32(16),-2),1),', input',pbc_x,pbc_y,pbc_z
        call notexact(trim(line))
      endif
      if(w32(17)/=ew(17))then
        write(line,'(a,i0,a,i0)')'openbc: file ',w32(17),', input ',ew(17)
        call notexact(trim(line))
      endif
      do b=18,23
        if(w32(b)/=ew(b))then
          write(line,'(a,a,a,i0,a,i0,a,i0)')'openbc_type_',achar(iachar('x')+(b-18)/2),'(', &
           mod(b-18,2)+1,'): file ',w32(b),', input ',ew(b)
          call notexact(trim(line))
        endif
      enddo
      do a=1,enscal
        ident=esids(a)
        if(ident<11 .or. ident>34)cycle
        k=sfind(ident)
        if(k==0)then
          write(line,'(a,i0,a)')'open-boundary value (scalar id ',ident,') is not in the file'
          call notexact(trim(line))
        elseif(differ(svals(k),esvals(a)))then
          write(line,'(a,i0,a)')'open-boundary value (scalar id ',ident,'): file '
          line=trim(line)//' '//rst_r2s(svals(k))//', input '//rst_r2s(esvals(a))
          call notexact(trim(line))
        endif
      enddo
      if(w32(24)/=ew(24))then
        write(line,'(a,i0,a,i0)')'llagrange: file ',w32(24),', input ',ew(24)
        call notexact(trim(line))
      endif
      if(w32(25)/=ew(25))then
        write(line,'(a,i0,a,i0)')'lagrange_every: file ',w32(25),', input ',ew(25)
        call notexact(trim(line))
      endif
      do a=1,enscal
        if(esids(a)/=3)cycle
        k=sfind(3)
        if(k==0)then
          call notexact('wettab_r (scalar id 3) is not in the file')
        elseif(differ(svals(k),esvals(a)))then
          call notexact('wettab_r: file '//rst_r2s(svals(k))//', input '//rst_r2s(esvals(a)))
        endif
      enddo
      ! X14: the Smagorinsky constant, required only by a SMAGORINSKI build (a file of another
      ! build differs in the build bits, X4)
      do a=1,enscal
        if(esids(a)/=4)cycle
        k=sfind(4)
        if(k==0)then
          call notexact('smago_c2 (scalar id 4) is not in the file')
        elseif(differ(svals(k),esvals(a)))then
          call notexact('smago_c2: file '//rst_r2s(svals(k))//', this build '//rst_r2s(esvals(a)))
        endif
      enddo
      needold=.false.
      needphi=.false.
      needtarget=.false.
#if !defined(FUSED_MOMENTS) && defined(DENSRATIO)
      needold=.true.
#endif
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      needphi=.true.
      needtarget=.true.
#endif
      if(needold .and. .not.(any(ids(1:narr)==202) .and. any(ids(1:narr)==203) .and. &
       any(ids(1:narr)==204)))call notexact('previous-step velocity (array ids 202-204) is not in the file')
      if(needphi .and. .not. any(ids(1:narr)==401)) &
       call notexact('other phase-field buffer (array id 401) is not in the file')
      if(needtarget .and. (sfind(1)==0 .or. sfind(2)==0)) &
       call notexact('Lagrange target (scalar ids 1-2) is not in the file')
      k=sfind(5)
      if(k==0)then
        call notexact('geometry (scalar id 5) is not in the file')
      elseif(svals(k)/=real(restart_geo_nsolid,real64))then
        write(line,'(a,i0,a,i0)')'geometry: file ',nint(svals(k),int64),' solid nodes, this run ', &
         restart_geo_nsolid
        call notexact(trim(line))
      endif
      do a=1,enscal
        ident=esids(a)
        if(ident<41 .or. ident>60)cycle
        k=sfind(ident)
        if(k==0)then
          call notexact('physical parameter '//restart_phys_name(ident)//' is not in the file')
        elseif(differ(svals(k),esvals(a)))then
          call notexact('physical parameter '//restart_phys_name(ident)//': file '// &
           rst_r2s(svals(k))//', this run '//rst_r2s(esvals(a)))
        endif
      enddo RST_ABC_X17
      nw=size(w32)
      allocate(words(nw))
      words=int(w32)

   contains

      subroutine refuse(text)
         character(len=*), intent(in) :: text
         write(6,'(a)')pre//text
         call flush(6)
         ifatal=1
      end subroutine refuse

      subroutine notexact(text)
         character(len=*), intent(in) :: text
         write(6,'(a)')nex//text
         nxfail=nxfail+1
      end subroutine notexact

      subroutine bad_sizes()
         character(len=200) :: txt
         write(txt,'(i0,a,i0,a,i0,a,i0)')narr,' arrays and ',nscal, &
          ' scalars do not match the trailer length ',t,' and the file size ',s
         call refuse(trim(txt))
      end subroutine bad_sizes

      integer function sfind(idq)
         integer, intent(in) :: idq
         integer :: q
         sfind=0
         do q=1,nscal
           if(sids(q)==idq)sfind=q
         enddo
      end function sfind

      logical function differ(x,y)
         real(real64), intent(in) :: x,y
         differ=transfer(x,0_int64)/=transfer(y,0_int64)
      end function differ

   end subroutine restart_check_file

   ! Every rank: the module state of the reader from the trailer words.
   subroutine restart_parse_trailer(words,layout)

      implicit none

      integer, dimension(:), intent(in) :: words
      integer, intent(in) :: layout
      integer :: a,base
      integer(int32), dimension(2) :: v

      rst_layout=layout
      rst_iframe=words(1)
      rst_iframe2D=words(2)
      rst_step=words(3)
      rst_rb=words(6)
      rst_narr=words(10)
      rst_nscal=words(11)
      rst_mask_kind=words(26)
      rst_ids=0
      rst_ids(1:rst_narr)=words(27:26+rst_narr)
      base=26+rst_narr+mod(rst_narr,2)
      rst_sids=0
      rst_svals=0.0_real64
      do a=1,rst_nscal
        rst_sids(a)=words(base+4*(a-1)+1)
        v=int(words(base+4*(a-1)+3:base+4*(a-1)+4),int32)
        rst_svals(a)=transfer(v,1.0_real64)
      enddo
      rst_d0=int(lx,int64)*int(ly,int64)*int(lz,int64)*int(rst_rb,int64)*int(rst_narr,int64)

   end subroutine restart_parse_trailer

   ! Collective X13: every rank reads the mask bytes that cover its x-range on each of its lines
   ! and counts the nodes whose solid flag differs from isfluid == 0. ndiff: global count;
   ! gfirst: smallest global linear index (0-based, x fastest) of a differing node.
   subroutine restart_check_mask(fin,ndiff,gfirst)

      implicit none

      character(len=*), intent(in) :: fin
      integer(int64), intent(out) :: ndiff,gfirst
      integer(kind=1), allocatable, dimension(:,:,:) :: rbuf
      integer(int64), dimension(1) :: nd
      integer :: mk,lb,b0,b1,cnt,ox,oy,oz,ii,jj,kk,gi1,iv,u,ios
      logical :: lsol
      character(len=256) :: msg
#ifdef MPI
      integer :: fh
#endif

      mk=rst_mask_kind
      ox=nx*coords(1)
      oy=ny*coords(2)
      oz=nz*coords(3)
      if(mk==1)then
        lb=(lx+7)/8
        b0=ox/8
        b1=(ox+nx-1)/8
      else
        lb=lx
        b0=ox
        b1=ox+nx-1
      endif
      cnt=b1-b0+1
      allocate(rbuf(cnt,ny,nz))
      if(nprocs==1)then
        open(newunit=u,file=trim(fin),access='stream',form='unformatted',action='read', &
         status='old',iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(fin,'open',msg)
        read(u,pos=rst_d0+1_int64,iostat=ios,iomsg=msg)rbuf
        if(ios/=0)call restart_fail(fin,'read',msg)
        call restart_close(u,fin)
#ifdef MPI
      else
        call restart_mpiio_open(fin,.false.,fh)
        call restart_mpiio_i1(fh,.false.,rst_d0,(/lb,ly,lz/),(/cnt,ny,nz/),(/b0,oy,oz/),rbuf,fin)
        call restart_mpiio_close(fh,fin,.false.)
#endif
      endif
      nd(1)=0_int64
      gfirst=huge(1_int64)
      do kk=1,nz
        do jj=1,ny
          do ii=1,nx
            gi1=ox+ii
            if(mk==1)then
              iv=int(rbuf((gi1-1)/8-b0+1,jj,kk))
              if(iv<0)iv=iv+256
              lsol=btest(iv,mod(gi1-1,8))
            else
              lsol=rbuf(gi1-b0,jj,kk)/=0_1
            endif
            if(lsol .neqv. (isfluid(ii,jj,kk)==0))then
              nd(1)=nd(1)+1_int64
              gfirst=min(gfirst,int(oz+kk-1,int64)*int(ly,int64)*int(lx,int64)+ &
               int(oy+jj-1,int64)*int(lx,int64)+int(gi1-1,int64))
            endif
          enddo
        enddo
      enddo
      deallocate(rbuf)
      call sum_world_i8arr(1,nd)
      call min_world_i8(gfirst)
      ndiff=nd(1)

   end subroutine restart_check_mask

   ! Rank 0, after W2: the warnings of a v1.1.2 file read as a declared migration.
   subroutine restart_legacy_warnings(fin)

      implicit none

      character(len=*), intent(in) :: fin
      integer(int64) :: n,nf,w,dbw
      integer :: idb

      n=int(lx,int64)*int(ly,int64)*int(lz,int64)
      nf=int(rst_narr,int64)
      write(6,'(a,i0,a)')'WARNING: '//trim(fin)//' is a v1.1.2 restart file (layout L',rst_layout, &
       ', 4-byte reals)'
      write(6,'(a)')'WARNING: it holds the step before the one the writing run reached and, '// &
       'without FUSED_MOMENTS, moments that already carry the force update of the next step'
      write(6,'(a)')'WARNING: the step counter restarts at 0 and the previous-step buffers are '// &
       'copies of the restart state'
      if(rst_layout==3)then
        write(6,'(a)')'WARNING: layout L3 has no frame counters: iframe = iframe2D = 0'
        do idb=1,2
          dbw=4_int64*int(idb,int64)
          w=modulo(n*nf*dbw,4294967296_int64)
          if(w>=2147483648_int64)w=w-4294967296_int64
          if(w>=0_int64 .and. w<=4_int64*nf*n-8_int64)then
            write(6,'(a,i0,a,i0,a)')'WARNING: the 8 bytes at offset ',w,' (array ', &
             w/(4_int64*n)+1_int64,') may hold frame counters written there by the v1.1.2 '// &
             'parallel writer'
          endif
        enddo
      endif

   end subroutine restart_legacy_warnings

   ! Rank 0: one warning for every build option or setting without a restart test (admission
   ! limits of docs/RESTART.md): the run continues.
   ! Name of a GPU backend code of the restart trailer (bits 16-19 of the build word) and, for HIP
   ! (code 2), of its platform (bit 20: 0 AMD, 1 NVIDIA; plat < 0 for the other codes)
   function backend_code_name(code,plat) result(name)
      implicit none
      integer, intent(in) :: code,plat
      character(len=:), allocatable :: name
      character(len=12) :: num
      select case(code)
      case(0)
        name='cuda_fortran (code 0)'
      case(1)
        name='cuda_cpp (code 1)'
      case(2)
        if(plat==1)then
          name='hip_cpp on NVIDIA (code 2, platform bit 1)'
        else
          name='hip_cpp on AMD (code 2, platform bit 0)'
        endif
      case(3)
        name='OpenCL (code 3, no such backend in this version)'
      case(4)
        name='SYCL (code 4, no such backend in this version)'
      case(5)
        name='CPU C++ (code 5, no such backend in this version)'
      case default
        write(num,'(i0)')code
        name='unknown backend code '//trim(num)
      end select
   end function backend_code_name

   ! How to continue a file of backend code (and platform) exactly
   function backend_code_hint(code,plat) result(hint)
      implicit none
      integer, intent(in) :: code,plat
      character(len=:), allocatable :: hint
      select case(code)
      case(0)
        hint='build with LBFAST_BACKEND=cuda_fortran to continue exactly'
      case(1)
        hint='build with LBFAST_BACKEND=cuda_cpp to continue exactly'
      case(2)
        if(plat==1)then
          hint='build with LBFAST_BACKEND=hip_cpp LBFAST_HIP_PLATFORM=nvidia to continue exactly'
        else
          hint='build with LBFAST_BACKEND=hip_cpp (AMD) to continue exactly'
        endif
      case default
        hint='no backend of this version continues the file exactly'
      end select
   end function backend_code_hint

   subroutine restart_q_lines()

      implicit none

      integer :: bits,b,qmask
      character(len=26), dimension(0:16), parameter :: bitnames=(/ &
       'TWOCOMPONENT              ','DENSRATIO                 ','CSF                       ', &
       'INTERNAL_OBSTACLES        ','FUSED_MOMENTS             ','BOUNCE_BACK               ', &
       'SMAGORINSKI               ','REPULSIVE_FLUX            ','MONOD                     ', &
       'MULTIHIT                  ','BCPHIFLUX                 ','HIGHORDER                 ', &
       'BUOYANCY_FORCING          ','IMPOSED_PRESSURE_GRADIENT ','WETTABILITY               ', &
       'link-closure path (bit 15)','C++ CUDA backend (bit 16) '/)

      bits=restart_build_bits()
      qmask=0
      qmask=ibset(qmask,0)
      qmask=ibset(qmask,1)
      qmask=ibset(qmask,2)
      qmask=ibset(qmask,3)
      qmask=ibset(qmask,4)
      qmask=ibset(qmask,11)
      ! SMAGORINSKI: Taylor-Green split runs qualified (constant checked by X14)
      qmask=ibset(qmask,6)
      ! bit 15, the link-closure path: split runs of an obstacle deck qualified, 1 and 2 ranks (no
      ! state of its own: the node list is rebuilt from the geometry at start-up)
      qmask=ibset(qmask,15)
      ! bit 16 (backend code 1), the C++ CUDA backend: Taylor-Green split runs qualified, 1 and 2 ranks
      ! (no state of its own: the backend reads and writes the moment buffers of the file)
      qmask=ibset(qmask,16)
      ! bit 9, MULTIHIT (D-M6, 2026-12-19), in the extent qualified only: one component, no internal obstacles.
      ! CUDA Fortran: second order, split runs, changes of the process grid (O9, 2026-12-07), odd checkpoints; high
      ! order (HM2, 2027-01-01; A30, one node, PRC 4, 8, 8/4): split runs, odd checkpoints, 1 -> 2x2x2 -> 1x1x8. The
      ! C++ moment kernel (EXPERIMENTAL): NVIDIA (A30, D3Q15/19/27, PRC 4, 8, 8/4) split runs, 1 -> 2x2x2, odd
      ! checkpoints, with the high order the line below; AMD: the lines of hip_cpp, with the high order the q line.
#if !defined(TWOCOMPONENT)&&!defined(INTERNAL_OBSTACLES)&&(!defined(HIGHORDER)||(defined(MULTIHIT)&&(!defined(LBFAST_HIP_CPP)||defined(LBFAST_HIP_NVIDIA))))
      qmask=ibset(qmask,9)
#endif
      do b=0,16
        if(btest(bits,b) .and. .not. btest(qmask,b))call q(trim(bitnames(b)))
      enddo
      ! backend code 2, the C++ HIP backend. On AMD GPUs (MI250X, ROCm 6.3.4, LUMI) one-component Taylor-Green runs
      ! of the second-order kernel are exact in single precision and with 8-byte arithmetic (tile Tp; the extents and
      ! the jobs are in docs/RESTART.md, section 7): the lines state the extent of the lattice of this build and, with
      ! MULTIHIT, of the moment kernel. HIP for NVIDIA (decision H5): A30 GPUs within one node. A message only: the
      ! backend code and the platform are checked by restart_check_file (X4c).
#if defined(LBFAST_HIP_CPP) && defined(HIGHORDER)
      ! the high-order kernel of hip_cpp (EXPERIMENTAL): the restart tests above are of the second-order kernel;
      ! the line of the high order below states its own (A30 only)
#elif defined(LBFAST_HIP_CPP) && !defined(LBFAST_HIP_NVIDIA)
      if(ibits(bits,16,4)==2)then
        if(LATTICE==15)then
          write(6,'(a)')'WARNING: restart: the C++ HIP backend on AMD GPUs (backend code 2) has restart '// &
           'tests only for one-component Taylor-Green runs of D3Q15 on MI250X GPUs with ROCm 6.3.4, in single '// &
           'precision and with 8-byte arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4; compute tile Tp): '// &
           'split runs, odd checkpoints and changes of the process grid within one node (1 to 8 GCDs); bitwise '// &
           'continuation of other runs, across nodes included, is still to be qualified (docs/RESTART.md, '// &
           'admission limits)'
        else
          write(6,'(a,i0,a)')'WARNING: restart: the C++ HIP backend on AMD GPUs (backend code 2) has '// &
           'restart tests only for one-component Taylor-Green runs of D3Q',LATTICE,' on MI250X GPUs with ROCm '// &
           '6.3.4, in single precision and with 8-byte arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4; '// &
           'compute tile Tp): split runs, odd checkpoints and changes of the process grid within one node (1 to '// &
           '8 GCDs) and between 1 GCD and 16 GCDs on two nodes (2x2x4); bitwise continuation of other runs is '// &
           'still to be qualified (docs/RESTART.md, admission limits)'
        endif
        if(btest(bits,9).and.btest(qmask,9))write(6,'(a)')'WARNING: restart: MULTIHIT on AMD GPUs (the moment '// &
         'kernel, EXPERIMENTAL) has restart tests only for one-component Taylor-Green 64^3 runs on MI250X GPUs, ROCm '// &
         '6.3.4, GNU host: split runs of D3Q15, D3Q19, D3Q27 (PRC 4, 8, 8/4); for D3Q19 odd checkpoints, 1 <-> 2x2x2 and '// &
         '2x2x2 -> 1x1x8 GCDs and, in PRC 4 and 8 only, 1 <-> 2x2x4 and 2x2x4 -> 4x2x2 GCDs on two nodes; bitwise '// &
         'continuation of other runs is still to be qualified (docs/RESTART.md, admission limits)'
      endif
#elif defined(LBFAST_HIP_CPP)
      if(ibits(bits,16,4)==2)then
        write(6,'(a,i0,a)')'WARNING: restart: HIP for NVIDIA (backend code 2, a verification build) has '// &
         'restart tests only for one-component Taylor-Green runs of D3Q',LATTICE,' on A30 GPUs within one '// &
         'node, in single precision and with 8-byte arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4): '// &
         'split runs, odd checkpoints, changes of the process grid and of the compute tile (S, Tp); bitwise '// &
         'continuation of other runs is still to be qualified (docs/RESTART.md, admission limits)'
      endif
#else
      if(ibits(bits,16,4)==2)call q('the C++ HIP backend (backend code 2)')
#endif
      ! the lattice. The restart tests of the second-order kernel (D3Q15, D3Q19, D3Q27 without
      ! HIGHORDER, which needs LATTICE 27) are one-component Taylor-Green runs with FUSED_MOMENTS:
      ! in single precision (CUDA Fortran, the C++ CUDA backend with the nvfortran and the gfortran
      ! hosts and HIP for NVIDIA on A30 GPUs; the C++ HIP backend on AMD GPUs, line above), with
      ! 8-byte arithmetic, PRC 8 with and without MIXEDPRC STRPRC 4 (the same backends and hosts, 2026-12:
      ! pt_V3, pi_V3; on AMD lumi_fp64), and, for D3Q19, the 2-byte storage runs of CUDA Fortran; the
      ! other restart tests use D3Q27 with HIGHORDER. Until 2026-12-16 the line named single precision
      ! only, and until 2026-12-15 it was 'LATTICE /= 27' (none for D3Q27 without HIGHORDER). A message only.
#ifndef HIGHORDER
      if(LATTICE==19)then
        write(6,'(a)')'WARNING: restart: D3Q19 (second order) has restart tests only for one-component '// &
         'Taylor-Green runs with FUSED_MOMENTS in single precision, with 8-byte arithmetic (PRC 8, with and '// &
         'without MIXEDPRC STRPRC 4) and with 2-byte storage: bitwise continuation of other runs is still to '// &
         'be qualified (docs/RESTART.md, admission limits)'
      else
        write(6,'(a,i0,a)')'WARNING: restart: D3Q',LATTICE,' (second order) has restart tests only for '// &
         'one-component Taylor-Green runs with FUSED_MOMENTS in single precision and with 8-byte arithmetic '// &
         '(PRC 8, with and without MIXEDPRC STRPRC 4): bitwise continuation of other runs is still to be '// &
         'qualified (docs/RESTART.md, admission limits)'
      endif
#endif
      ! EXPERIMENTAL: the high-order D3Q27 kernel of the C++ backends, numerical revision of 2026-12-18 (bit 24,
      ! checked by restart_check_file): restart tests of one-component Taylor-Green runs, PRC 4, 8, 8/4, on A30 GPUs
      ! (r2_V3 1374354, 1374358, 1374362) and on MI250X, ROCm 6.3.4 (lumi_ho2 24607713, 24607938). With MULTIHIT
      ! (2027-01): on NVIDIA the first line (highorder_multihit_port_2027-01), on AMD the q line until lumi_homh.
#if defined(HIGHORDER)&&defined(MULTIHIT)&&defined(LBFAST_CPP_BACKEND)&&!(defined(LBFAST_HIP_CPP)&&!defined(LBFAST_HIP_NVIDIA))
      write(6,'(a)')'WARNING: restart: MULTIHIT with the high-order D3Q27 kernel in the C++ backends on NVIDIA GPUs '// &
       '(EXPERIMENTAL) has restart tests only for one-component Taylor-Green runs with the ABC forcing on A30 GPUs '// &
       'within one node, in single precision and with 8-byte arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4): '// &
       'split runs, odd checkpoints, changes of the process grid, of the host compiler and of the layout of the '// &
       'shared buffer; bitwise continuation of other runs is still to be qualified (docs/RESTART.md, admission limits)'
#endif
#if defined(HIGHORDER) && defined(LBFAST_HIP_CPP) && !defined(LBFAST_HIP_NVIDIA)
      write(6,'(a)')'WARNING: restart: the high-order D3Q27 kernel in the C++ HIP backend on AMD GPUs '// &
       '(EXPERIMENTAL; numerical revision of 2026-12-18, build bit 24) has restart tests only for one-component '// &
       'Taylor-Green runs on MI250X GPUs with ROCm 6.3.4, in single precision and with 8-byte arithmetic (PRC 8, '// &
       'with and without MIXEDPRC STRPRC 4): split runs, odd checkpoints and changes of the process grid within '// &
       'one node (1 to 8 GCDs) and to, from and within 16 GCDs on two nodes, and in single precision changes '// &
       'of the layout of the shared buffer among T19, Tg and Sg; bitwise continuation of other runs is still to '// &
       'be qualified (docs/RESTART.md, admission limits)'
#elif defined(HIGHORDER) && defined(LBFAST_CPP_BACKEND)
      write(6,'(a)')'WARNING: restart: the high-order D3Q27 kernel in the C++ backends on NVIDIA GPUs '// &
       '(EXPERIMENTAL; numerical revision of 2026-12-18, build bit 24) has restart tests only for one-component '// &
       'Taylor-Green runs on A30 GPUs within one node, in single precision and with 8-byte arithmetic (PRC 8, '// &
       'with and without MIXEDPRC STRPRC 4): split runs, odd checkpoints and changes of the process grid, of '// &
       'the compute tile and of the layout of the shared buffer (LBFAST_FUSED_HO_SLOTS); bitwise continuation '// &
       'of other runs is still to be qualified (docs/RESTART.md, admission limits)'
#endif
      if(strdb==2)call q('STRPRC 2')
#ifndef ASYNCMPI
      call q('a build without ASYNCMPI')
#endif
#ifdef INTERNAL_OBSTACLES
      if(openbc==1)call q('openbc = 1')
#endif

   contains

      subroutine q(name)
         character(len=*), intent(in) :: name
         write(6,'(a)')'WARNING: restart: '//name//' has no restart test: bitwise continuation '// &
          'is still to be qualified (docs/RESTART.md, admission limits)'
      end subroutine q

   end subroutine restart_q_lines

   ! restart_load: reads the arrays of the validated file into the buffers: the newest roles
   ! (1, 3) into the flip buffers, which are then copied whole (halos included) into the flop
   ! buffers, and the other roles (2, 4) into the flop buffers; so an array the file does not
   ! hold is a copy of the newest one. Sets the frame counters and step0 from the trailer and,
   ! with TWOCOMPONENT and INTERNAL_OBSTACLES, the phase-mass target and the BCPHIFLUX inflow
   ! (the target then counts as seeded, phase_mass_target_ready); copies the fields to the
   ! device. Called after the benchmark references have been taken from the initial condition
   ! and before any file of the run directory has been opened, so a read failure (F16) leaves
   ! every file as it was.
   subroutine restart_load(iframer,iframe2Dr,step0r,hflip,hflop &
#ifdef TWOCOMPONENT
    ,phiflip,phiflop &
#endif
    )

      implicit none

      integer, intent(out) :: iframer,iframe2Dr,step0r
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hflip,hflop
#ifdef TWOCOMPONENT
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phiflip,phiflop
#endif
      real(kind=8), allocatable, dimension(:,:,:) :: buf8
      integer(int64) :: n,disp
      integer :: u,ios,pass,a,role,c,nread,s
      character(len=mxln) :: fin
      character(len=256) :: msg
      character(len=600) :: line
#ifdef MPI
      integer :: fh
#endif

      fin=trim(dir_out)//'restart.raw'
      n=int(lx,int64)*int(ly,int64)*int(lz,int64)
      if(rst_rb==8)allocate(buf8(nx,ny,nz))
      u=-1
      if(nprocs==1)then
        open(newunit=u,file=trim(fin),access='stream',form='unformatted',action='read', &
         status='old',iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(fin,'open',msg)
#ifdef MPI
      else
        call restart_mpiio_open(fin,.false.,fh)
#endif
      endif
      nread=0
      do pass=1,2
        do a=1,rst_narr
          call restart_pick(rst_ids(a),role,c)
          if(pass==1 .and. role/=1 .and. role/=3)cycle
          if(pass==2 .and. role/=2 .and. role/=4)cycle
          disp=int(a-1,int64)*n*int(rst_rb,int64)
          if(nprocs==1)then
            if(rst_rb==4)then
              read(u,pos=disp+1_int64,iostat=ios,iomsg=msg)arr_3d
            else
              read(u,pos=disp+1_int64,iostat=ios,iomsg=msg)buf8
            endif
            if(ios/=0)call restart_fail(fin,'read',msg)
#ifdef MPI
          else
            if(rst_rb==4)then
              call restart_mpiio_r4(fh,.false.,disp,arr_3d,fin)
            else
              call restart_mpiio_r8(fh,.false.,disp,buf8,fin)
            endif
#endif
          endif
          nread=nread+1
          select case(role)
          case(1)
            call restart_unpack(hflip,c,rst_rb,buf8)
          case(2)
            call restart_unpack(hflop,c,rst_rb,buf8)
#ifdef TWOCOMPONENT
          case(3)
            call restart_unpack(phiflip,1,rst_rb,buf8)
          case(4)
            call restart_unpack(phiflop,1,rst_rb,buf8)
#endif
          end select
        enddo
        if(pass==1)then
          hflop=hflip
#ifdef TWOCOMPONENT
          phiflop=phiflip
#endif
        endif
      enddo
      if(nprocs==1)then
        close(u,iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(fin,'close',msg)
#ifdef MPI
      else
        call restart_mpiio_close(fh,fin,.false.)
#endif
      endif
      if(allocated(buf8))deallocate(buf8)

      iframer=rst_iframe
      iframe2Dr=rst_iframe2D
      step0r=rst_step
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      ! the stored target is authority (never recomputed); without it (a declared warm start)
      ! phase_mass_seed adopts the mass of the loaded field
      do s=1,rst_nscal
        if(rst_sids(s)==1)then
          global_phi_sum_ini=real(rst_svals(s),kind=kind(global_phi_sum_ini))
          phase_mass_target_ready=.true.
        elseif(rst_sids(s)==2)then
          global_phi_change=real(rst_svals(s),kind=kind(global_phi_change))
        endif
      enddo
#endif
#ifndef LBFAST_CPP_BACKEND
      ! (C++ backend: the integrator uploads hflip and hflop to the device fields after this call)
      !$acc update device(hflip,hflop)
#endif
#ifdef TWOCOMPONENT
      !$acc update device(phiflip,phiflop)
      !$acc update device(global_phi_sum_ini,global_phi_change)
#endif
      !$acc wait

      if(myrank==0)then
        if(rst_layout==0)then
          write(line,'(a,i0,a,i0,a,i0,a,i0,1x,i0,a,i0,a,i0,a,i0,a)')'restart: '//trim(fin)// &
           ', format 2, ',rst_rb,'-byte reals, ',rst_narr,' arrays, step ',rst_step,', frames ', &
           rst_iframe,rst_iframe2D,', read by ',proc_x,' x ',proc_y,' x ',proc_z,' ranks, '
        else
          write(line,'(a,i0,a,i0,a,i0,1x,i0,a,i0,a,i0,a,i0,a)')'restart: '//trim(fin)// &
           ', v1.1.2 layout L',rst_layout,', 4-byte reals, ',rst_narr,' arrays, step 0, frames ', &
           rst_iframe,rst_iframe2D,', read by ',proc_x,' x ',proc_y,' x ',proc_z,' ranks, '
        endif
        if(rst_exact)then
          write(6,'(a)')trim(line)//' exact'
        else
          write(6,'(a)')trim(line)//' NOT exact'
        endif
        call flush(6)
      endif

   end subroutine restart_load

   ! At a restart, after the load, rank 0: every diagnostic file that the run appends to is cut
   ! after its last row of a step at or before step0. This removes the rows that a run which
   ! started from the same restart file wrote past it before it stopped without writing a new
   ! one (otherwise appended twice), an incomplete last line, and the summary block that
   ! compare_benchmark appends to laplace.dat; the file then continues exactly as the
   ! uninterrupted run wrote it.
   subroutine restart_cut_diagnostics()

      implicit none

      if(myrank/=0)return
#if defined(TAYLORGREEN) && !defined(TWOCOMPONENT)
      call restart_cut_rows('taylorgreen.dat')
#endif
#if defined(LAMBTEST) && defined(TWOCOMPONENT)
      call restart_cut_rows('lamb.dat')
#endif
#ifdef LAPLACE
      call restart_cut_rows('laplace.dat')
#endif
#ifdef CAPILLARYWAVE
      call restart_cut_rows('capillary_wave.dat')
#endif
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      call restart_cut_rows('phase_mass.dat')
#endif

   end subroutine restart_cut_diagnostics

   ! Rank 0: keep the bytes of fname before the first line that is either a row (first token an
   ! integer, the step) of a step after step0, or any other line after the first row (the
   ! summary block of laplace.dat), or an incomplete last line; the header lines before the first
   ! row are kept. The kept bytes are written to fname.tmp, which is renamed onto fname (libc
   ! rename): the file is never left truncated. The file is a diagnostic: a failure prints a
   ! warning and leaves it as it is.
   subroutine restart_cut_rows(fname)

      implicit none

      character(len=*), intent(in) :: fname
      character(len=:), allocatable :: buf
      character(len=40) :: tok
      integer(int64) :: sz
      integer :: u,ios,p,q,e,cut,ival,k
      logical :: lex,lrow,lseen
      integer(c_int) :: ret
      character(len=256) :: msg

      inquire(file=fname,exist=lex,size=sz,iostat=ios,iomsg=msg)
      if(ios/=0)then
        call warn('inquire')
        return
      endif
      if(.not. lex .or. sz<=0_int64)return
      if(sz>int(huge(1)-1,int64))return
      allocate(character(len=int(sz)) :: buf)
      open(newunit=u,file=fname,access='stream',form='unformatted',action='read',status='old', &
       iostat=ios,iomsg=msg)
      if(ios/=0)then
        call warn('open')
        return
      endif
      read(u,iostat=ios,iomsg=msg)buf
      if(ios/=0)then
        call warn('read')
        close(u,iostat=ios)
        return
      endif
      close(u,iostat=ios,iomsg=msg)
      if(ios/=0)then
        call warn('close')
        return
      endif
      cut=0
      lseen=.false.
      p=1
      do while(p<=len(buf))
        e=index(buf(p:),achar(10))
        if(e==0)then
          cut=p
          exit
        endif
        e=p+e-1
        ! first token of the line
        q=p
        do while(q<e)
          if(buf(q:q)/=' ')exit
          q=q+1
        enddo
        k=q
        do while(k<e)
          if(buf(k:k)==' ')exit
          k=k+1
        enddo
        tok=' '
        if(k>q .and. k-q<=len(tok))tok=buf(q:k-1)
        lrow=len_trim(tok)>0 .and. verify(trim(tok),'+-0123456789')==0 .and. &
         scan(trim(tok),'0123456789')>0
        if(lrow)then
          read(tok,*,iostat=ios)ival
          if(ios/=0)lrow=.false.
        endif
        if(lrow)then
          if(ival>step0)then
            cut=p
            exit
          endif
          lseen=.true.
        elseif(lseen)then
          cut=p
          exit
        endif
        p=e+1
      enddo
      if(cut==0)return
      open(newunit=u,file=fname//'.tmp',access='stream',form='unformatted',action='write', &
       status='replace',iostat=ios,iomsg=msg)
      if(ios/=0)then
        call warn('open')
        return
      endif
      if(cut>1)write(u,iostat=ios,iomsg=msg)buf(1:cut-1)
      if(ios/=0)then
        call warn('write')
        close(u,iostat=ios)
        return
      endif
      close(u,iostat=ios,iomsg=msg)
      if(ios/=0)then
        call warn('close')
        return
      endif
      ret=c_rename(fname//'.tmp'//c_null_char,fname//c_null_char)
      if(ret/=0)then
        write(msg,'(a,i0)')'return value ',ret
        call warn('rename')
        return
      endif
      write(6,'(a,i0,a,i0,a)')'restart: '//fname//' continues after its rows up to step ',step0, &
       ' (',len(buf)-cut+1,' bytes after them removed)'

   contains

      subroutine warn(what)
         character(len=*), intent(in) :: what
         integer :: kk
         kk=index(msg,achar(0))-1
         if(kk<0)kk=len(msg)
         write(6,'(a)')'WARNING: '//fname//': '//what//' failed: '//trim(msg(1:kk))// &
          ' (the file is left as it is)'
      end subroutine warn

   end subroutine restart_cut_rows

   ! At a restart with lraw: write the isfluid frame 0 only if it is missing (after the load).
   subroutine restart_isfluid_frame()

      implicit none

      logical :: lmissing
      integer :: ios
      character(len=256) :: msg

      lmissing=.false.
      if(myrank==0)then
        inquire(file=trim(dir_out)//trim(filenamevtk)//'_isfluid_'//trim(write_fmtnumb(0))// &
         '.raw',exist=lmissing,iostat=ios,iomsg=msg)
        if(ios/=0)call restart_fail(trim(dir_out),'inquire',msg)
        lmissing=.not. lmissing
      endif
      call or_world_l(lmissing)
      if(lmissing)call driver_print_raw_isfluid(0)

   end subroutine restart_isfluid_frame
   
   ! Writes the node flags isfluid, subsampled with stepskip, to out_isfluid_<NNNNNN>.raw (and an
   ! .xdmf file with DOXDMF). print_raw_isfluid uses rhoprint as a buffer and overwrites it.
   ! With several ranks write_file_raw_par_isfluid of mpi_template writes the file.
   subroutine driver_print_raw_isfluid(iframe)

      implicit none

      integer, intent(in) :: iframe

      if(nprocs==1)then
         call print_raw_isfluid(iframe)
      else
         call print_parraw_isfluid(iframe)
      endif

   end subroutine driver_print_raw_isfluid
   
   subroutine print_raw_isfluid(iframe)

      implicit none

      integer, intent(in) :: iframe
      character(len=8) :: namevarvtk_sub='isfluid '
      logical :: lexit,lexist
#ifdef DOXDMF      
      integer, parameter :: xml_file=734
      character(len=32) :: strx,stry,strz,bitorder
      bitorder=repeat(' ',32)
      bitorder='Big'
      if(lelittle)then
        bitorder='Little'
      endif
#endif
      sevt1 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk_sub)// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
#ifdef DOXDMF
      write(strx, '(I0)') skip_gsizes(3)
      write(stry, '(I0)') skip_gsizes(2)
      write(strz, '(I0)') skip_gsizes(1)
        
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk_sub)// &
         '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt2), status="replace", action="write")
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(filenamevtk)//'_'//trim(namevarvtk_sub)// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="ScalarField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' // &
       trim(adjustl(strx)) // ' ' // trim(adjustl(stry)) // ' ' // trim(adjustl(strz)) // '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Scalar field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="'//trim(namevarvtk_sub)//'" AttributeType="Scalar" Center="Node">'
      write(xml_file,'(7a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' // &
       trim(adjustl(strx)) // ' ' // trim(adjustl(stry)) // ' ' // trim(adjustl(strz)) // '" Endian="' // &
       trim(merge('Little','Big   ',lelittle)) // '">'
      write(xml_file,'(2a)') '          ',trim(sevt2)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)     
#endif      

      ! isfluid does not change: an existing .raw file is not rewritten.
      lexit=.false.
      if (myrank == 0) then
        inquire(file=trim(sevt1), exist=lexist)
        if (lexist) then
          lexit=.true.
        endif
      endif
      call or_world_l(lexit)
      if(lexit)return
      
      do k=1,nzskip
        do j=1,nyskip
          do i=1,nxskip
            rhoprint(i,j,k)=real(isfluid(i*stepskip,j*stepskip,k*stepskip),kind=printdb)
          enddo
        enddo
      enddo
      
      open(unit=345,file=trim(sevt1), &
         status='replace',action='write',access='stream',form='unformatted')
      write(345)rhoprint
      close(345)

   end subroutine print_raw_isfluid

   ! Writes the 3D fields of frame iframe as .raw files (rho, vel and, with TWOCOMPONENT and
   ! WRITEPRESS, press), with .xdmf files when DOXDMF is defined, from the host arrays filled by
   ! copy_print. With one rank print_raw_sync writes them; otherwise print_parraw_sync calls
   ! write_file_raw_par (MPI-IO, one global file per variable) or, with AVOIDMPIIO,
   ! write_file_raw_par_nompiio (one file per rank).
   subroutine driver_print_raw_sync(iframe)

      implicit none

      integer, intent(in) :: iframe

      if(nprocs==1)then
         call print_raw_sync(iframe)
      else
         call print_parraw_sync(iframe)
      endif

   end subroutine driver_print_raw_sync


   subroutine print_raw_sync(iframe)

      implicit none

      integer, intent(in) :: iframe
#ifdef DOXDMF      
      integer, parameter :: xml_file=734
      character(len=32) :: strx,stry,strz,bitorder
      bitorder=repeat(' ',32)
      bitorder='Big'
      if(lelittle)then
        bitorder='Little'
      endif
#endif
      sevt1 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
#ifdef DOXDMF
      write(strx, '(I0)') skip_gsizes(3)
      write(stry, '(I0)') skip_gsizes(2)
      write(strz, '(I0)') skip_gsizes(1)
        
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt2), status="replace", action="write")
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(filenamevtk)//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="ScalarField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Scalar field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="',trim(namevarvtk(1)),'" AttributeType="Scalar" Center="Node">'
#ifdef PRINTHALF
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="UInt" Precision="2" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '" Endian="',trim(adjustl(bitorder)),'">'
#else
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '" Endian="',trim(adjustl(bitorder)),'">'
#endif
      write(xml_file,'(2a)') '          ',trim(sevt2)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)     
#endif      
      open(unit=345,file=trim(sevt1), &
         status='replace',action='write',access='stream',form='unformatted')
      write(345)rhoprint
      close(345)
      
      sevt2 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
#ifdef DOXDMF
      sevt1=repeat(' ',mxln)
      sevt1 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(2))// &
       '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt1), status="replace", action="write")
      sevt1=repeat(' ',mxln)
      sevt1 =  trim(filenamevtk)//'_'//trim(namevarvtk(2))// &
       '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="VelocityField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Vector field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="',trim(namevarvtk(2)),'" AttributeType="Vector" Center="Node">'
#ifdef PRINTHALF
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="UInt" Precision="2" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),' 3" Endian="',trim(adjustl(bitorder)),'">'
#else
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),' 3" Endian="',trim(adjustl(bitorder)),'">'
#endif
      write(xml_file,'(2a)') '          ',trim(sevt1)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)
#endif

      open(unit=346,file=trim(sevt2), &
         status='replace',action='write',access='stream',form='unformatted')
      write(346) velprint
      close(346)
      
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)

      sevt3 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
#ifdef DOXDMF
      write(strx, '(I0)') skip_gsizes(3)
      write(stry, '(I0)') skip_gsizes(2)
      write(strz, '(I0)') skip_gsizes(1)
        
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt2), status="replace", action="write")
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(filenamevtk)//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="ScalarField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Scalar field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="',trim(namevarvtk(3)),'" AttributeType="Scalar" Center="Node">'
#ifdef PRINTHALF
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="UInt" Precision="2" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '" Endian="',trim(adjustl(bitorder)),'">'
#else
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '" Endian="',trim(adjustl(bitorder)),'">'
#endif
      write(xml_file,'(2a)') '          ',trim(sevt2)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)     
#endif      
      open(unit=347,file=trim(sevt3), &
         status='replace',action='write',access='stream',form='unformatted')
      write(347)pressprint
      close(347)      
#endif      

   end subroutine print_raw_sync

   subroutine print_parraw_sync(iframe)

      implicit none

      integer, intent(in) :: iframe
      integer :: e_io

#ifdef AVOIDMPIIO
      call write_file_raw_par_nompiio(iframe,e_io)
#else
      call write_file_raw_par(iframe,e_io)
#endif
   end subroutine print_parraw_sync
   
   subroutine print_parraw_isfluid(iframe)

      implicit none

      integer, intent(in) :: iframe
      integer :: e_io

      call write_file_raw_par_isfluid(iframe,e_io)

   end subroutine print_parraw_isfluid
   
   ! Prepares the output of the 2D planes. Plane l is normal to axis ndir(l) and passes through
   ! the global node npoint(l). With several ranks, it records for each plane and rank whether
   ! the rank owns nodes of the plane (log_plane2d) and the subsampled offset and local size of
   ! its part (myoffset_plane2d, lsizes_plane2d); each rank fills its own entries and the global
   ! sums give every rank all of them. If a single rank owns the whole plane (the domain is split
   ! only along the normal axis), lnoparallel2d(l) is true and that rank writes the plane
   ! serially; otherwise setup_io_comm2d creates the communicator io_comm2d(l) of the owning
   ! ranks, used by the MPI-IO writer.
   subroutine init_output_2D(nplanes,ndir,npoint,skip_npoint)

      implicit none

      integer, intent(in) :: nplanes
      integer, dimension(nplanes), intent(in) :: ndir,npoint,skip_npoint
      integer :: subchords(3),gi,gj,gk,ierr,nele
      integer, dimension(mpid) :: myoffset_plane,lsizes_plane,gsizes_plane
      logical :: ldoserial,ldowrite,lnoparallel
      

      allocate(io_comm2d(nplanes))
      allocate(lnoparallel2d(nplanes))
      allocate(myoffset_plane2d(mpid,0:nprocs-1,nplanes))
      myoffset_plane2d=0 
      
      allocate(lsizes_plane2d(mpid,0:nprocs-1,nplanes))
      lsizes_plane2d=0
      
      allocate(log_plane2d(0:nprocs-1,nplanes))
      log_plane2d=.false.

      if(nprocs.ne.1)then
         !this is the tricky MPI case
         !find which processes own the plane and exclude the others
         !only the right processes load the data into the arrays service1 and service3
         do l=1,nplanes
            ldoserial=.false.
            ldowrite=.false.
            select case(ndir(l))
             case(1)
               !plane normal to x
               !find which processes own the nodes of the plane gi=npoint(l)
               gi=npoint(l)
               subchords(1)=(gi-1)/nx
               !all processes with subchords(1)==coords(1) are selected
               !loop over all the others so that they start working on the next file
               if(subchords(1).ne.coords(1))goto 240
               !myoffset(1) is the x offset of this MPI subdomain and gives back the value of i in the subdomain
               i=gi-myoffset(1)
               !set useful variables, in particular for MPI-IO
               !offset of each MPI process in global coordinates
               myoffset_plane = [ 0, coords(2)*nyskip, coords(3)*nzskip ]
               lsizes_plane=[ 1, nyskip, nzskip ]
               gsizes_plane=[ 1, lyskip, lzskip ]
               !if the local and global sizes along y and z are the same
               !then a single process owns the plane, so the output is written serially
               ldoserial=(ny==ly .and. nz==lz)
               ldowrite=.true.
             case(2)
               !plane normal to y
               gj=npoint(l)
               subchords(2)=(gj-1)/ny
               if(subchords(2).ne.coords(2))goto 240
               j=gj-myoffset(2)
               myoffset_plane = [ coords(1)*nxskip, 0, coords(3)*nzskip ]
               lsizes_plane=[ nxskip, 1, nzskip ]
               gsizes_plane=[ lxskip, 1, lzskip ]
               !if the local and global sizes along x and z are the same
               !then a single process owns the plane, so the output is written serially
               ldoserial=(nx==lx .and. nz==lz)
               ldowrite=.true.
             case(3)
               !plane normal to z
               gk=npoint(l)
               subchords(3)=(gk-1)/nz
               if(subchords(3).ne.coords(3))goto 240 
               k=gk-myoffset(3)
               myoffset_plane = [ coords(1)*nxskip, coords(2)*nyskip, 0 ]
               lsizes_plane=[ nxskip, nyskip, 1 ]
               gsizes_plane=[ lxskip, lyskip, 1 ]
               !if the local and global sizes along x and y are the same
               !then a single process owns the plane, so the output is written serially
               ldoserial=(nx==lx .and. ny==ly)
               ldowrite=.true.
             case default
               call dostop('wrong argument in ndir for 2d plane print: only 1 to 3 is permitted')
            end select
240         continue
            myoffset_plane2d(1:mpid,myrank,l) = myoffset_plane
            lsizes_plane2d(1:mpid,myrank,l) = lsizes_plane
            log_plane2d(myrank,l)=ldowrite
            lnoparallel=ldoserial
            call or_world_l(lnoparallel)
            lnoparallel2d(l)=lnoparallel
            if(.not. lnoparallel2d(l))then
                call setup_io_comm2d(ldowrite,l)
            endif
         enddo
      endif
      
      nele=mpid*nprocs*nplanes
      call sum_world_iarr(nele,myoffset_plane2d)
      call sum_world_iarr(nele,lsizes_plane2d)
      
      nele=nprocs*nplanes
      call or_world_larr(nele,log_plane2d)

   end subroutine init_output_2D   
   
   ! Writes the 2D planes of frame iframe (iframe2D in the time loop). For each plane l, the
   ! ranks that own it copy their part of rhoprint, velprint and pressprint into the 4-byte real
   ! arrays service1, service3 and service2; skip_npoint(l) is the index of the plane in the
   ! subsampled grid. Then:
   !  - one rank: print_raw_sync2D writes the plane;
   !  - several ranks, plane owned by one rank (lnoparallel2d): that rank calls print_raw_sync2D;
   !  - otherwise all ranks call print_parraw_sync2D, where the owners (ldowrite) write their
   !    parts with MPI-IO on io_comm2d(l), or one file per rank with AVOIDMPIIO.
   subroutine driver_print_raw_sync2D(iframe,nplanes,ndir,npoint)

      implicit none

      integer, intent(in) :: iframe,nplanes
      integer, dimension(nplanes), intent(in) :: ndir,npoint
      real(4), dimension(:,:,:), allocatable :: service1
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
      real(4), dimension(:,:,:), allocatable :: service2
#endif
      real(4), dimension(:,:,:,:), allocatable :: service3
      integer :: subchords(3),gi,gj,gk,ierr
      integer, dimension(mpid) :: myoffset_plane,lsizes_plane,gsizes_plane
      logical :: ldoserial,ldowrite,lnoparallel
      

      if(nprocs==1)then
         do l=1,nplanes
            select case(ndir(l))
             case(1)
               gsizes_plane=[ 1, lyskip, lzskip ]
               allocate(service1(1,1:nyskip,1:nzskip))
               do k=1,nzskip
                  do j=1,nyskip
                     service1(1,j,k)=rhoprint(skip_npoint(l),j,k)
                  enddo
               enddo
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               allocate(service2(1,1:nyskip,1:nzskip))
               do k=1,nzskip
                  do j=1,nyskip
                     service2(1,j,k)=pressprint(skip_npoint(l),j,k)
                  enddo
               enddo
#endif
               allocate(service3(3,1,1:nyskip,1:nzskip))
               do k=1,nzskip
                  do j=1,nyskip
                     service3(1:3,1,j,k)=velprint(1:3,skip_npoint(l),j,k)
                  enddo
               enddo
             case(2)
               gsizes_plane=[ lxskip, 1, lzskip ]
               allocate(service1(1:nxskip,1,1:nzskip))
               do k=1,nzskip
                  do i=1,nxskip
                     service1(i,1,k)=rhoprint(i,skip_npoint(l),k)
                  enddo
               enddo
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               allocate(service2(1:nxskip,1,1:nzskip))
               do k=1,nzskip
                  do i=1,nxskip
                     service2(i,1,k)=pressprint(i,skip_npoint(l),k)
                  enddo
               enddo
#endif
               allocate(service3(3,1:nxskip,1,1:nzskip))
               do k=1,nzskip
                  do i=1,nxskip
                     service3(1:3,i,1,k)=velprint(1:3,i,skip_npoint(l),k)
                  enddo
               enddo
             case(3)
               gsizes_plane=[ lxskip, lyskip, 1 ]
               allocate(service1(1:nxskip,1:nyskip,1))
               do j=1,nyskip
                  do i=1,nxskip
                     service1(i,j,1)=rhoprint(i,j,skip_npoint(l))
                  enddo
               enddo
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               allocate(service2(1:nxskip,1:nyskip,1))
               do j=1,nyskip
                  do i=1,nxskip
                     service2(i,j,1)=pressprint(i,j,skip_npoint(l))
                  enddo
               enddo
#endif
               allocate(service3(3,1:nxskip,1:nyskip,1))
               do j=1,nyskip
                  do i=1,nxskip
                     service3(1:3,i,j,1)=velprint(1:3,i,j,skip_npoint(l))
                  enddo
               enddo
             case default
               call dostop('wrong argument in ndir for 2d plane print: only 1 to 3 is permitted')
            end select
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
            call print_raw_sync2D(iframe,ndir(l),npoint(l),gsizes_plane,service1,service3,service2)
            deallocate(service2)
#else   
            call print_raw_sync2D(iframe,ndir(l),npoint(l),gsizes_plane,service1,service3)
#endif
            deallocate(service1,service3)
         enddo
      else
         !this is the tricky MPI case
         !find which processes own the plane and exclude the others
         !only the right processes load the data into the arrays service1 and service3
         do l=1,nplanes
            ldoserial=.false.
            ldowrite=.false.
            select case(ndir(l))
             case(1)
               !plane normal to x
               !find which processes own the nodes of the plane gi=npoint(l)
               gi=npoint(l)
               ! global size of the plane, on every rank: rank 0 writes the .xdmf of the plane also
               ! when it holds no part of it (set only on the ranks below, rank 0 wrote 0 0 0)
               gsizes_plane=[ 1, lyskip, lzskip ]
               subchords(1)=(gi-1)/nx
               !all processes with subchords(1)==coords(1) are selected
               !loop over all the others so that they start working on the next file
               if(subchords(1).ne.coords(1))goto 240
               !myoffset(1) is the x offset of this MPI subdomain and gives back the value of i in the subdomain
               i=skip_npoint(l)-skip_myoffset(1)
               !set useful variables, in particular for MPI-IO
               !offset of each MPI process in global coordinates
               myoffset_plane = [ 0, coords(2)*nyskip, coords(3)*nzskip ]
               lsizes_plane=[ 1, nyskip, nzskip ]
               allocate(service1(1,1:nyskip,1:nzskip))
               do k=1,nzskip
                  do j=1,nyskip
                     service1(1,j,k)=rhoprint(i,j,k)
                  enddo
               enddo
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               allocate(service2(1,1:nyskip,1:nzskip))
               do k=1,nzskip
                  do j=1,nyskip
                     service2(1,j,k)=pressprint(i,j,k)
                  enddo
               enddo
#endif
               allocate(service3(3,1,1:nyskip,1:nzskip))
               do k=1,nzskip
                  do j=1,nyskip
                     service3(1:3,1,j,k)=velprint(1:3,i,j,k)
                  enddo
               enddo
               !if the local and global sizes along y and z are the same
               !then a single process owns the plane, so the output is written serially
               ldoserial=(ny==ly .and. nz==lz)
               ldowrite=.true.
             case(2)

               !plane normal to y
               gj=npoint(l)
               gsizes_plane=[ lxskip, 1, lzskip ]
               subchords(2)=(gj-1)/ny
               if(subchords(2).ne.coords(2))goto 240
               j=skip_npoint(l)-skip_myoffset(2)
               myoffset_plane = [ coords(1)*nxskip, 0, coords(3)*nzskip ]
               lsizes_plane=[ nxskip, 1, nzskip ]
               allocate(service1(1:nxskip,1,1:nzskip))
               do k=1,nzskip
                  do i=1,nxskip
                     service1(i,1,k)=rhoprint(i,j,k)
                  enddo
               enddo
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               allocate(service2(1:nxskip,1,1:nzskip))
               do k=1,nzskip
                  do i=1,nxskip
                     service2(i,1,k)=pressprint(i,j,k)
                  enddo
               enddo
#endif
               allocate(service3(3,1:nxskip,1,1:nzskip))
               do k=1,nzskip
                  do i=1,nxskip
                     service3(1:3,i,1,k)=velprint(1:3,i,j,k)
                  enddo
               enddo
               !if the local and global sizes along x and z are the same
               !then a single process owns the plane, so the output is written serially
               ldoserial=(nx==lx .and. nz==lz)
               ldowrite=.true.
             case(3)
               !plane normal to z
               gk=npoint(l)
               gsizes_plane=[ lxskip, lyskip, 1 ]
               subchords(3)=(gk-1)/nz
               if(subchords(3).ne.coords(3))goto 240 
               k=skip_npoint(l)-skip_myoffset(3)
               myoffset_plane = [ coords(1)*nxskip, coords(2)*nyskip, 0 ]
               lsizes_plane=[ nxskip, nyskip, 1 ]
               allocate(service1(1:nxskip,1:nyskip,1))
               do j=1,nyskip
                  do i=1,nxskip
                     service1(i,j,1)=rhoprint(i,j,k)
                  enddo
               enddo
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               allocate(service2(1:nxskip,1:nyskip,1))
               do j=1,nyskip
                  do i=1,nxskip
                     service2(i,j,1)=pressprint(i,j,k)
                  enddo
               enddo
#endif
               allocate(service3(3,1:nxskip,1:nyskip,1))
               do j=1,nyskip
                  do i=1,nxskip
                     service3(1:3,i,j,1)=velprint(1:3,i,j,k)
                  enddo
               enddo
               !if the local and global sizes along x and y are the same
               !then a single process owns the plane, so the output is written serially
               ldoserial=(nx==lx .and. ny==ly)
               ldowrite=.true.
             case default
               call dostop('wrong argument in ndir for 2d plane print: only 1 to 3 is permitted')
            end select
240         continue
            if(lnoparallel2d(l))then
              if(ldoserial)then
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
                call print_raw_sync2D(iframe,ndir(l),npoint(l),gsizes_plane,service1,service3,service2)
#else   
                call print_raw_sync2D(iframe,ndir(l),npoint(l),gsizes_plane,service1,service3)
#endif
              endif
            else
               !ldowrite is true only in the selected processes 
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
               call print_parraw_sync2D(ldowrite,iframe,l,ndir(l),npoint(l),service1,service3, &
                  myoffset_plane,lsizes_plane,gsizes_plane,service2)
#else
               call print_parraw_sync2D(ldowrite,iframe,l,ndir(l),npoint(l),service1,service3, &
                  myoffset_plane,lsizes_plane,gsizes_plane)
#endif
            endif
            if(ldowrite)then
              deallocate(service1,service3)
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
              deallocate(service2)
#endif
            endif
         enddo
      endif

   end subroutine driver_print_raw_sync2D

   ! Serial writer of one plane: service1 (rho), service3 (vel) and, with TWOCOMPONENT and
   ! WRITEPRESS, service2 (press) to out_<mydir>_<mypoint>_<var>_<NNNNNN>.raw, with .xdmf files
   ! when DOXDMF is defined. gsizes_plane is the plane size, 1 along the normal axis.
   subroutine print_raw_sync2D(iframe,mydir,mypoint,gsizes_plane,service1,service3,service2)

      implicit none

      integer, intent(in) :: iframe,mydir,mypoint
      integer, intent(in), dimension(mpid) :: gsizes_plane
      real(4), dimension(:,:,:), allocatable :: service1
      real(4), dimension(:,:,:,:), allocatable :: service3

      real(4), dimension(:,:,:), allocatable, optional :: service2

#ifdef DOXDMF      
      integer, parameter :: xml_file=734
      character(len=32) :: strx,stry,strz,bitorder
      bitorder=repeat(' ',32)
      bitorder='Big'
      if(lelittle)then
        bitorder='Little'
      endif
#endif

      sevt1 = trim(dir_out) // trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      
#ifdef DOXDMF
      write(strx, '(I0)') gsizes_plane(3)
      write(stry, '(I0)') gsizes_plane(2)
      write(strz, '(I0)') gsizes_plane(1)
        
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt2), status="replace", action="write")
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="ScalarField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Scalar field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="',trim(namevarvtk(1)),'" AttributeType="Scalar" Center="Node">'
#ifdef PRINTHALF
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="UInt" Precision="2" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),'" Endian="',trim(adjustl(bitorder)),'">'
#else
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),'" Endian="',trim(adjustl(bitorder)),'">'
#endif
      write(xml_file,'(2a)') '          ',trim(sevt2)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)     
#endif      
      open(unit=345,file=trim(sevt1), &
         status='replace',action='write',access='stream',form='unformatted')
      write(345)service1
      close(345)
      
      sevt2 = trim(dir_out) // trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
#ifdef DOXDMF
      sevt1=repeat(' ',mxln)
      sevt1 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt1), status="replace", action="write")
      sevt1=repeat(' ',mxln)
      sevt1 =  trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="VelocityField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Vector field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="',trim(namevarvtk(2)),'" AttributeType="Vector" Center="Node">'
#ifdef PRINTHALF
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="UInt" Precision="2" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),' 3" Endian="',trim(adjustl(bitorder)),'">'
#else
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),' 3" Endian="',trim(adjustl(bitorder)),'">'
#endif
      write(xml_file,'(2a)') '          ',trim(sevt1)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)
#endif
      open(unit=346,file=trim(sevt2), &
         status='replace',action='write',access='stream',form='unformatted')
      write(346)service3
      close(346)
      
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
            sevt3 = trim(dir_out) // trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      
#ifdef DOXDMF
      write(strx, '(I0)') gsizes_plane(3)
      write(stry, '(I0)') gsizes_plane(2)
      write(strz, '(I0)') gsizes_plane(1)
        
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(dir_out) // trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.xdmf'
      open(unit=xml_file, file=trim(sevt2), status="replace", action="write")
      sevt2=repeat(' ',mxln)
      sevt2 =  trim(filenamevtk)//'_'//trim(adjustl(space_fmtnumb(mydir)))// &
         '_'//trim(adjustl(space_fmtnumb(mypoint)))//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      write(xml_file,'(a)') '<?xml version="1.0" ?>'
      write(xml_file,'(a)') '<Xdmf Version="3.0">'
      write(xml_file,'(a)') '  <Domain>'
      write(xml_file,'(a)') '    <!-- Uniform Grid -->'
      write(xml_file,'(a)') '    <Grid Name="ScalarField" GridType="Uniform">'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Topology: 3D grid -->'
      write(xml_file,'(7a)') '      <Topology TopologyType="3DCoRectMesh" Dimensions="' , &
       trim(adjustl(strx)) , ' ' , trim(adjustl(stry)) , ' ' , trim(adjustl(strz)) , '"/>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Geometry: origin and spacing (dx, dy, dz) -->'
      write(xml_file,'(a)') '      <Geometry GeometryType="ORIGIN_DXDYDZ">'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">0.0 0.0 0.0</DataItem>'
      write(xml_file,'(a)') '        <DataItem Dimensions="3" Format="XML" Precision="4">1.0 1.0 1.0</DataItem>'
      write(xml_file,'(a)') '      </Geometry>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '      <!-- Scalar field associated with the grid -->'
      write(xml_file,'(3a)') '      <Attribute Name="',trim(namevarvtk(3)),'" AttributeType="Scalar" Center="Node">'
#ifdef PRINTHALF
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="UInt" Precision="2" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),'" Endian="',trim(adjustl(bitorder)),'">'
#else
      write(xml_file,'(9a)') '        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="' , &
       trim(adjustl(strx)),' ',trim(adjustl(stry)),' ',trim(adjustl(strz)),'" Endian="',trim(adjustl(bitorder)),'">'
#endif
      write(xml_file,'(2a)') '          ',trim(sevt2)
      write(xml_file,'(a)') '        </DataItem>'
      write(xml_file,'(a)') '      </Attribute>'
      write(xml_file,'(a)') ''
      write(xml_file,'(a)') '    </Grid>'
      write(xml_file,'(a)') '  </Domain>'
      write(xml_file,'(a)') '</Xdmf>'
      close(xml_file)     
#endif      
      open(unit=347,file=trim(sevt3), &
         status='replace',action='write',access='stream',form='unformatted')
      write(347)service2
      close(347)
#endif

   end subroutine print_raw_sync2D
   

   subroutine print_parraw_sync2D(ldowrite,iframe,myid,mydir,mypoint,service1,service3,&
      myoffset_plane,lsizes_plane,gsizes_plane,service2)

      implicit none
      
      logical, intent(in) :: ldowrite
      integer, intent(in) :: iframe,myid,mydir,mypoint
      real(4), dimension(:,:,:), allocatable :: service1
      real(4), dimension(:,:,:,:), allocatable :: service3
      integer, dimension(mpid), intent(in) :: myoffset_plane,lsizes_plane,gsizes_plane
      real(4), dimension(:,:,:), allocatable, optional :: service2
      integer :: e_io
      
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
#ifdef AVOIDMPIIO
      call write_file_raw_par2D_nompiio(ldowrite,iframe,myid,mydir,mypoint,service1,service3, &
         myoffset_plane,lsizes_plane,gsizes_plane,e_io,service2)
#else
      call write_file_raw_par2D(ldowrite,iframe,myid,mydir,mypoint,service1,service3, &
         myoffset_plane,lsizes_plane,gsizes_plane,e_io,service2)
#endif
#else
#ifdef AVOIDMPIIO
      call write_file_raw_par2D_nompiio(ldowrite,iframe,myid,mydir,mypoint,service1,service3, &
         myoffset_plane,lsizes_plane,gsizes_plane,e_io)
#else
      call write_file_raw_par2D(ldowrite,iframe,myid,mydir,mypoint,service1,service3, &
         myoffset_plane,lsizes_plane,gsizes_plane,e_io)
#endif
#endif

   end subroutine print_parraw_sync2D

   ! Writes the 3D fields of frame iframe as .vti files (rho, vel and, with TWOCOMPONENT and
   ! WRITEPRESS, press). Each file contains the header built by init_output (head1, head2, head3,
   ! ending with the underscore that starts the appended data), the integer byte count ndatavtk,
   ! the array and the footer. With one rank print_vtk_sync writes the files, otherwise
   ! write_file_vtk_par of mpi_template (MPI-IO).
   subroutine driver_print_vtk_sync(iframe)

      implicit none

      integer, intent(in) :: iframe

      if(nprocs==1)then
         call print_vtk_sync(iframe)
      else
         call print_parvtk_sync(iframe)
      endif

   end subroutine driver_print_vtk_sync

   subroutine print_vtk_sync(iframe)
      implicit none

      integer, intent(in) :: iframe

      sevt1 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.vti'
      sevt2 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.vti'
      open(unit=345,file=trim(sevt1), &
         status='replace',action='write',access='stream',form='unformatted')
      write(345)head1,ndatavtk(1),rhoprint,footervtk(1)
      close(345)
      open(unit=346,file=trim(sevt2), &
         status='replace',action='write',access='stream',form='unformatted')
      write(346)head2,ndatavtk(2),velprint,footervtk(2)
      close(346)
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
      sevt3 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.vti'
      open(unit=347,file=trim(sevt3), &
         status='replace',action='write',access='stream',form='unformatted')
      write(347)head3,ndatavtk(3),pressprint,footervtk(3)
      close(347)
#endif
   end subroutine print_vtk_sync

   subroutine print_parvtk_sync(iframe)
      implicit none

      integer, intent(in) :: iframe

      integer :: e_io

      call write_file_vtk_par(iframe,e_io)

   end subroutine print_parvtk_sync

   ! Single-rank variants of the raw and .vti writers with Fortran asynchronous I/O;
   ! close_print_async waits for the pending writes, appends the .vti footers and closes the
   ! files. These routines are not called by the time loop.
   subroutine print_raw_async(iframe)

      implicit none

      integer, intent(in) :: iframe

      sevt1 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      sevt2 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      open(unit=345,file=trim(sevt1), &
         status='replace',action='write',access='stream',form='unformatted',&
         asynchronous='yes')
      write(345,asynchronous='yes')rhoprint

      open(unit=346,file=trim(sevt2), &
         status='replace',action='write',access='stream',form='unformatted',&
         asynchronous='yes')
      write(346,asynchronous='yes')velprint
      
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
      sevt3 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.raw'
      open(unit=37,file=trim(sevt3), &
         status='replace',action='write',access='stream',form='unformatted',&
         asynchronous='yes')
      write(347,asynchronous='yes')pressprint
#endif
   end subroutine print_raw_async

   subroutine print_vtk_async(iframe)
      implicit none

      integer, intent(in) :: iframe

      sevt1 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(1))// &
         '_'//trim(write_fmtnumb(iframe)) // '.vti'
      sevt2 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(2))// &
         '_'//trim(write_fmtnumb(iframe)) // '.vti'

      open(unit=345,file=trim(sevt1), &
         status='replace',action='write',access='stream',form='unformatted',&
         asynchronous='yes')
      write(345,asynchronous='yes')head1,ndatavtk(1),rhoprint


      open(unit=780,file=trim(sevt2), &
         status='replace',action='write',access='stream',form='unformatted',&
         asynchronous='yes')
      write(780,asynchronous='yes')head2,ndatavtk(2),velprint

#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
      sevt3 = trim(dir_out) // trim(filenamevtk)//'_'//trim(namevarvtk(3))// &
         '_'//trim(write_fmtnumb(iframe)) // '.vti'

      open(unit=347,file=trim(sevt3), &
         status='replace',action='write',access='stream',form='unformatted',&
         asynchronous='yes')
      write(347,asynchronous='yes')head3,ndatavtk(3),pressprint
#endif
   end subroutine print_vtk_async

   subroutine close_print_async(lvtk)

      implicit none
      logical, intent(in) :: lvtk

      wait(345)
      if(lvtk)write(345)footervtk(1)
      close(345)


      wait(780)
      if(lvtk)write(780)footervtk(2)
      close(780)
      
#if defined(TWOCOMPONENT) && defined(WRITEPRESS)
      wait(347)
      if(lvtk)write(347)footervtk(3)
      close(347)
#endif      

   end subroutine close_print_async

   subroutine copystring(oldstring,newstring,lenstring)

!***********************************************************************
!
!     LBsoft subroutine to copy one character string into another
!     originally written in JETSPIN by M. Lauricella et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      character(len=*), intent(in) :: oldstring
      character(len=*), intent(out) :: newstring
      integer, intent(in) :: lenstring

      integer :: i

      do i=1,lenstring
         newstring(i:i)=oldstring(i:i)
      enddo

      return

   end subroutine copystring

   ! Returns the first integer in string, negative if a minus sign precedes it. On return,
   ! string is shifted left to start at the character that ended the number, and laststring is
   ! the position of that character in the original string.
   function intstr(string,lenstring,laststring)

!***********************************************************************
!
!     LBsoft subroutine for extracting integers from a character
!     string
!     originally written in JETSPIN by M. Lauricella et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      character(len=*), intent(inout) :: string
      integer, intent(in) :: lenstring
      integer, intent(out) :: laststring

      integer :: intstr

      integer :: j,isn
      character*1, parameter, dimension(0:9) :: &
         n=(/'0','1','2','3','4','5','6','7','8','9'/)
      logical :: flag,lcount,final
      character*1 :: ksn
      character*1, dimension(lenstring) :: word

      do j=1,lenstring
         word(j)=string(j:j)
      enddo

      isn=1
      laststring=0
      ksn='+'
      intstr=0
      flag=.false.
      final=.false.
      lcount=.false.


      do while(laststring<lenstring.and.(.not.final))

         laststring=laststring+1
         flag=.false.

         do j=0,9

            if(n(j)==word(laststring))then

               intstr=10*intstr+j
               lcount=.true.
               flag=.true.

            endif

         enddo

         if(lcount.and.(.not.flag))final=.true.
         if(flag .and. ksn=='-')isn=-1
         ksn=word(laststring)

      enddo

      intstr=isn*intstr

      do j=laststring,lenstring
         word(j-laststring+1)=word(j)
      enddo
      do j=lenstring-laststring+2,lenstring
         word(j)=' '
      enddo

      do j=1,lenstring
         string(j:j)=word(j)
      enddo

      return

   end function intstr

   ! Real-number analogue of intstr: reads digits, a decimal point and an exponent introduced by
   ! d, D, e or E, and shifts string past the number in the same way.
   function dblstr(string,lenstring,laststring)

!***********************************************************************
!
!     LBsoft subroutine for extracting double precisions from a
!     character string
!     originally written in JETSPIN by M. Lauricella et al.
!
!     licensed under the 3-Clause BSD License (BSD-3-Clause)
!     author: M. Lauricella
!     last modification July 2018
!
!***********************************************************************

      implicit none

      character(len=*), intent(inout) :: string
      integer, intent(in) :: lenstring
      integer, intent(out) :: laststring

      real(kind=db) :: dblstr

      logical :: flag,ldot,start,final
      integer :: iexp,idum,i,j,fail
      real(kind=db) :: sn,sten,sone

      character*1, parameter, dimension(0:9) :: &
         n=(/'0','1','2','3','4','5','6','7','8','9'/)
      character*1, parameter :: dot='.'
      character*1, parameter :: d='d'
      character*1, parameter :: e='e'

      character*1 :: ksn
      character*1, dimension(lenstring) :: word
      character(len=lenstring) :: work

      do j=1,lenstring
         word(j)=string(j:j)
      enddo

      laststring=0
      sn= ONE
      ksn='+'
      sten= TEN
      sone= ONE

      dblstr = ZERO
      iexp=0
      idum=0
      start=.false.
      ldot=.false.
      final=.false.

      do while(laststring<lenstring .and. (.not.final))

         laststring=laststring+1
         flag=.false.

         do j=0,9

            if(n(j)==word(laststring))then

               dblstr=sten*dblstr+sone*real(j,kind=db)
               flag=.true.
               start=.true.
            endif

         enddo


         if(dot==word(laststring))then

            flag=.true.
            sten= ONE
            ldot=.true.
            start=.true.

         endif

         if(flag .and. ksn=='-') sn=- ONE
         if(ldot)sone= real(sone,kind=db)/ TEN
         ksn=word(laststring)
         if(ksn=="D")ksn="d"
         if(ksn=="E")ksn="e"

         if(start)then
            if(d==ksn .or. e==ksn)then
               do i=1,lenstring-laststring
                  work(i:i)=word(i+laststring)
               enddo
               iexp=intstr(work,lenstring-laststring,idum)
               final=.true.
            endif
            if(.not.flag)final=.true.
         endif
      enddo

      dblstr=sn*dblstr*( TEN ** iexp)
      laststring=laststring+idum

      do j=laststring,lenstring
         word(j-laststring+1)=word(j)
      enddo
      do j=lenstring-laststring+2,lenstring
         word(j)=' '
      enddo

      do j=1,lenstring
         string(j:j)=word(j)
      enddo

      return

   end function dblstr

   ! Returns s up to the first NUL character (acc_get_property_string returns C strings), or
   ! trim(s) if s contains none.
   pure function strip_null(s) result(r)

      implicit none
      character(len=*), intent(in) :: s
      character(len=len(s)) :: r
      integer :: i
      i = index(s, char(0))
      if (i > 0) then
        r = s(:i-1)
      else
        r = trim(s)
      end if
end function strip_null

#ifdef MULTIHIT

   ! Scalar id 61 (MULTIHIT, forcing revision 2; docs/RESTART.md): the fingerprint of the ABC field of the writer, an
   ! integer in [0, 2**52) stored exactly as a real64. F17 when it is not, as for the other scalar ids (a format error,
   ! always fatal).
   subroutine rst_abc_f17(ident,val,ok)
      integer, intent(in) :: ident
      real(real64), intent(in) :: val
      logical, intent(inout) :: ok
      if(ident/=61 .or. .not. ok)return
      ok=val>=0.0_real64 .and. val<4503599627370496.0_real64 .and. val==aint(val)
   end subroutine rst_abc_f17

   ! X17 (MULTIHIT): the ABC field of this run against the field the file was written with, through their fingerprints
   ! (scalar id 61). Checked only when the five inputs of the field (ids 56-60) are in the file and equal to those of
   ! this run; otherwise X16 names the input that differs. line is blank when the check passes. A fingerprint is not
   ! free of collisions: equal values mean equal fields up to a probability of about 2**-52 for differences that are
   ! not chosen to collide.
   subroutine rst_abc_x17(nscal,sids,svals,line)
      integer, intent(in) :: nscal
      integer, dimension(:), intent(in) :: sids
      real(real64), dimension(:), intent(in) :: svals
      character(len=*), intent(out) :: line
      real(real64), dimension(56:60) :: inp
      integer :: id,k,q
      line=''
      inp=(/real(abc_ampl,real64),real(abc_a,real64),real(abc_b,real64),real(abc_c,real64),real(abc_mode,real64)/)
      do id=56,61
        k=0
        do q=1,nscal
          if(sids(q)==id)k=q
        enddo
        if(id==61)exit
        if(k==0)return
        if(transfer(svals(k),0_int64)/=transfer(inp(id),0_int64))return
      enddo
      if(k==0)then
        line='ABC field fingerprint (scalar id 61) is not in the file: a MULTIHIT file of forcing revision 1 (written '// &
         'up to 955c3c8), whose ABC field depends on the host compiler; this run computes revision 2 (docs/RESTART.md)'
      elseif(nint(svals(k),int64)/=abc_fp52)then
        write(line,'(a,z13.13,a,z13.13,a)')'ABC field: fingerprint of the file ',nint(svals(k),int64),', this run ', &
         abc_fp52,'; the ABC field of this run is not the field the file was written with (docs/RESTART.md)'
      endif
   end subroutine rst_abc_x17
#endif

endmodule
