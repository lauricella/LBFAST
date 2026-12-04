#include "defines.h"
!------------------------------------------------------------------------------------------------
! Fortran interfaces (ISO_C_BINDING, bind(C)) of the C functions of the GPU backends declared in
! backends/lbfast_backend.h (docs/CUDA_CPP_BACKEND.md). The module holds only interfaces and the
! interoperable descriptor of the halo exchange; it depends on no other LBFAST module, so that both
! lb_cuda_driver_module.f90 (fused kernel) and backend_halo_module.f90 (halo exchange) can use it.
! Without LBFAST_CUDA_CPP (the default build, cuda_fortran) the module is empty.
!
! Conventions of the interfaces:
! - every function returns 0 on success or a nonzero status of the GPU runtime, whose text
!   lbfast_backend_status_text gives;
! - arrays that live on the GPU are passed inside the OpenACC construct host_data use_device, so the
!   C functions receive their device addresses; the dummies are assumed-type, type(*),
!   dimension(*) (their element type is that of the C prototype): inside host_data the actual
!   arguments of a CUDA Fortran source carry the device attribute, which a typed dummy without it
!   would refuse (NVFORTRAN-S-0528);
! - scalars are passed by value, streams and handles as integer(c_intptr_t).
!------------------------------------------------------------------------------------------------
module backend_interface

#ifdef LBFAST_CUDA_CPP
   use iso_c_binding

   implicit none

   ! Number of neighbour directions of the halo exchange (mpi_module.f90: nlinksmpi)
   integer, parameter :: lbfast_halo_ndir=26

   ! Descriptor of the halo exchange of one tiled field set (C: lbfast_halo_desc). Boxes are
   ! imin,imax,jmin,jmax,kmin,kmax in local node indices (Fortran values), offsets and counts are
   ! in elements and start from 0; send, recv and periodic are 0 or 1. struct_bytes must be
   ! c_sizeof of the descriptor: the backend compares it with the size of its C structure.
   type, bind(C) :: lbfast_halo_desc
      integer(c_int64_t) :: send_offset(lbfast_halo_ndir),recv_offset(lbfast_halo_ndir)
      integer(c_int64_t) :: send_count,recv_count
      integer(c_int) :: struct_bytes
      integer(c_int) :: nx,ny,nz,nxblock,nyblock,nzblock
      integer(c_int) :: ncomp,elem_bytes,device
      integer(c_int) :: send(lbfast_halo_ndir),recv(lbfast_halo_ndir),periodic(lbfast_halo_ndir)
      integer(c_int) :: wrap(3,lbfast_halo_ndir)
      integer(c_int) :: send_box(6,lbfast_halo_ndir),recv_box(6,lbfast_halo_ndir)
   end type lbfast_halo_desc

   ! Regions of the test functions lbfast_halo_poison and lbfast_halo_count
   integer(c_int), parameter :: lbfast_halo_region_layer=1    ! first halo layer, all 26 directions
   integer(c_int), parameter :: lbfast_halo_region_corners=2  ! the 8 corner nodes of that layer
   integer(c_int), parameter :: lbfast_halo_region_deep=3     ! halo-tile nodes beyond that layer
   integer(c_int), parameter :: lbfast_halo_region_recvbuf=4  ! receive buffer
   integer(c_int), parameter :: lbfast_halo_region_sendbuf=5  ! send buffer

   interface

      ! ------------------------------------------------------------- common and fused kernel

      function lbfast_backend_versions(compiled_version,runtime_version) &
       bind(C,name='lbfast_backend_versions') result(ierr)
         import :: c_int
         integer(c_int) :: compiled_version,runtime_version
         integer(c_int) :: ierr
      end function lbfast_backend_versions

      function lbfast_backend_status_text(status,text,length) &
       bind(C,name='lbfast_backend_status_text') result(ierr)
         import :: c_int,c_char
         integer(c_int), value :: status,length
         character(kind=c_char), dimension(*) :: text
         integer(c_int) :: ierr
      end function lbfast_backend_status_text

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

      ! ------------------------------------------------------------- halo exchange

      function lbfast_halo_create(desc,stream,handle) bind(C,name='lbfast_halo_create') result(ierr)
         import :: lbfast_halo_desc,c_int,c_intptr_t
         type(lbfast_halo_desc), intent(in) :: desc
         integer(c_intptr_t), value :: stream
         integer(c_intptr_t) :: handle
         integer(c_int) :: ierr
      end function lbfast_halo_create

      function lbfast_halo_buffer_location(handle,location) bind(C,name='lbfast_halo_buffer_location') &
       result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int) :: location
         integer(c_int) :: ierr
      end function lbfast_halo_buffer_location

      function lbfast_halo_segment(handle,which,l,address,count) bind(C,name='lbfast_halo_segment') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int64_t,c_ptr
         integer(c_intptr_t), value :: handle
         integer(c_int), value :: which,l
         type(c_ptr) :: address
         integer(c_int64_t) :: count
         integer(c_int) :: ierr
      end function lbfast_halo_segment

      function lbfast_halo_pack(handle,field) bind(C,name='lbfast_halo_pack') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*), intent(in) :: field
         integer(c_int) :: ierr
      end function lbfast_halo_pack

      function lbfast_halo_send_ready(handle) bind(C,name='lbfast_halo_send_ready') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int) :: ierr
      end function lbfast_halo_send_ready

      function lbfast_halo_periodic(handle,field) bind(C,name='lbfast_halo_periodic') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*) :: field
         integer(c_int) :: ierr
      end function lbfast_halo_periodic

      function lbfast_halo_unpack(handle,field) bind(C,name='lbfast_halo_unpack') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*) :: field
         integer(c_int) :: ierr
      end function lbfast_halo_unpack

      function lbfast_halo_synchronize(handle) bind(C,name='lbfast_halo_synchronize') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int) :: ierr
      end function lbfast_halo_synchronize

      function lbfast_halo_destroy(handle) bind(C,name='lbfast_halo_destroy') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int) :: ierr
      end function lbfast_halo_destroy

      ! tests only (backend_halo_module.f90: halo probe and poisoning)
      function lbfast_halo_poison(handle,field,region,bits) bind(C,name='lbfast_halo_poison') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int32_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*) :: field
         integer(c_int), value :: region
         integer(c_int32_t), value :: bits
         integer(c_int) :: ierr
      end function lbfast_halo_poison

      function lbfast_halo_count(handle,field,region,bits,count) bind(C,name='lbfast_halo_count') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int32_t,c_int64_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*), intent(in) :: field
         integer(c_int), value :: region
         integer(c_int32_t), value :: bits
         integer(c_int64_t) :: count
         integer(c_int) :: ierr
      end function lbfast_halo_count

   end interface
#endif

end module backend_interface
