#include "defines.h"
!------------------------------------------------------------------------------------------------
! Fortran interfaces (ISO_C_BINDING, bind(C)) of the C functions of the GPU backends declared in
! backends/lbfast_backend.h (docs/CUDA_CPP_BACKEND.md). The module holds only interfaces; it
! depends on no other LBFAST module, so that any module can use it (lb_cuda_driver_module.f90 for
! the fused kernel).
! Without LBFAST_CUDA_CPP (the default build, cuda_fortran) the module is empty.
!
! Conventions of the interfaces:
! - every function returns 0 on success or a nonzero status of the GPU runtime;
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
#endif

end module backend_interface
