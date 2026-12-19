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
! - the dummies of arrays are assumed-type, type(*), dimension(*) (their element type is that of
!   the C prototype): an actual argument inside the OpenACC construct host_data use_device of a
!   CUDA Fortran source carries the device attribute, which a typed dummy without it would refuse
!   (NVFORTRAN-S-0528); since phase 3 no field is passed that way;
! - scalars are passed by value, streams and handles as integer(c_intptr_t);
! - the functions of the context and the device fields take host arrays (type(*), dimension(*),
!   outside host_data: their host addresses) and field identifiers (lbfast_field_*).
!------------------------------------------------------------------------------------------------
module backend_interface

#ifdef LBFAST_CPP_BACKEND
   use iso_c_binding

   implicit none

   ! Names of the C++ backend in the messages of the host code: the build option, the label of its
   ! printouts and the runtime whose versions lbfast_backend_versions returns (the CUDA runtime also
   ! for HIP on the NVIDIA platform, where HIP is a layer over it)
#if defined(LBFAST_HIP_CPP)
   character(len=*), parameter :: lbfast_cpp_name='hip_cpp', lbfast_cpp_label='C++ HIP backend'
#if defined(LBFAST_HIP_NVIDIA)
   character(len=*), parameter :: lbfast_cpp_runtime='CUDA'
#else
   character(len=*), parameter :: lbfast_cpp_runtime='HIP'
#endif
#else
   character(len=*), parameter :: lbfast_cpp_name='cuda_cpp', lbfast_cpp_label='C++ CUDA backend'
   character(len=*), parameter :: lbfast_cpp_runtime='CUDA'
#endif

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

   ! Identifiers of the device fields of a backend context (C: LBFAST_FIELD_*; the same values,
   ! compared at the creation of the context through lbfast_field_id_table)
   integer(c_int), parameter :: lbfast_field_hfields_flip=1
   integer(c_int), parameter :: lbfast_field_hfields_flop=2
   integer(c_int), parameter :: lbfast_field_isfluid=3
   integer(c_int), parameter :: lbfast_field_forces=4
   integer(c_int), parameter :: lbfast_field_rhoprint=5
   integer(c_int), parameter :: lbfast_field_velprint=6
   ! the ABC acceleration of MULTIHIT (EXPERIMENTAL): (nx,ny,nz), not tiled, in the arithmetic kind db
   integer(c_int), parameter :: lbfast_field_abcx=7
   integer(c_int), parameter :: lbfast_field_abcy=8
   integer(c_int), parameter :: lbfast_field_abcz=9
   integer(c_int), parameter :: lbfast_nfields=9
   ! Kinds of transfer: productive (setup, restart, output) and diagnostic (probes, tests)
   integer(c_int), parameter :: lbfast_transfer_productive=0
   integer(c_int), parameter :: lbfast_transfer_diagnostic=1

   ! Version of the C interface this host is built for (C: LBFAST_ABI_VERSION); compared with the
   ! backend's by lbfast_backend_precision and passed in lbfast_ctx_desc%abi_version
   integer(c_int), parameter :: lbfast_abi_version=2
   ! compute geometries of the fused kernel (backends/lbfast_backend.h: LBFAST_FUSED_S, LBFAST_FUSED_TP; with
   ! HIGHORDER also the grouped buffer of the high-order kernel, LBFAST_FUSED_S_GROUPED, LBFAST_FUSED_TP_GROUPED)
   integer(c_int), parameter :: lbfast_fused_s=0,lbfast_fused_tp=1
   integer(c_int), parameter :: lbfast_fused_s_grouped=2,lbfast_fused_tp_grouped=3
   ! ranges of the moment kernel (C: LBFAST_MOMENTS_ALL, _INT, _EXT): every interior tile, the tiles that do not touch
   ! the subdomain boundary, the six faces (moments_LB_cuda, moments_LB_cuda_int, moments_LB_cuda_ext)
   integer(c_int), parameter :: lbfast_moments_all=0,lbfast_moments_int=1,lbfast_moments_ext=2

   ! Descriptor of a backend context (C: lbfast_ctx_desc); struct_bytes = c_sizeof(desc)
   type, bind(C) :: lbfast_ctx_desc
      integer(c_int) :: struct_bytes,device,nx,ny,nz,nbuff,nxblock,nyblock,nzblock
      integer(c_int) :: nhfields,nforces,elem_bytes,isf_bytes,print_bytes
      integer(c_int) :: nxskip,nyskip,nzskip,stepskip,stream_mode
      integer(c_int) :: abi_version,real_bytes,host_elem_bytes
      integer(c_intptr_t) :: stream
   end type lbfast_ctx_desc

   ! Description of a device (C: lbfast_device_info, backends/lbfast_backend.h "Devices"); the
   ! caller sets struct_bytes = c_sizeof(info), which the backend compares with its structure. The
   ! texts are zero-terminated (strip them with the first c_null_char).
   integer, parameter :: lbfast_device_name_len=256
   integer, parameter :: lbfast_device_uuid_len=48
   integer, parameter :: lbfast_device_vendor_len=32
   type, bind(C) :: lbfast_device_info
      integer(c_int) :: struct_bytes,device,pci_domain,pci_bus,pci_device,cc_major,cc_minor
      integer(c_int) :: multiprocessors,warp_size,max_threads_per_block,regs_per_block
      integer(c_int) :: max_threads_dim(3),max_grid_size(3)
      integer(c_int) :: clock_khz,l2_cache_bytes,max_threads_per_multiprocessor
      integer(c_int) :: ecc,unified_addressing,integrated,can_map_host,concurrent_copy
      integer(c_int) :: driver_version,runtime_version,reserved
      integer(c_int64_t) :: total_memory,shared_per_block,shared_per_block_optin,const_memory, &
       texture_alignment
      character(kind=c_char) :: name(lbfast_device_name_len)
      character(kind=c_char) :: uuid(lbfast_device_uuid_len)
      character(kind=c_char) :: vendor(lbfast_device_vendor_len)
   end type lbfast_device_info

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

      ! ------------------------------------------------------------- devices (no context needed
      ! by count, info, contexts and driver_mapped; current and memory refused before select)

      function lbfast_device_count(count) bind(C,name='lbfast_device_count') result(ierr)
         import :: c_int
         integer(c_int) :: count
         integer(c_int) :: ierr
      end function lbfast_device_count

      function lbfast_device_select(device) bind(C,name='lbfast_device_select') result(ierr)
         import :: c_int
         integer(c_int), value :: device
         integer(c_int) :: ierr
      end function lbfast_device_select

      function lbfast_device_current(device) bind(C,name='lbfast_device_current') result(ierr)
         import :: c_int
         integer(c_int) :: device
         integer(c_int) :: ierr
      end function lbfast_device_current

      function lbfast_device_query(device,info) bind(C,name='lbfast_device_query') result(ierr)
         import :: c_int,lbfast_device_info
         integer(c_int), value :: device
         type(lbfast_device_info) :: info
         integer(c_int) :: ierr
      end function lbfast_device_query

      function lbfast_device_memory(free_bytes,total_bytes) bind(C,name='lbfast_device_memory') result(ierr)
         import :: c_int,c_int64_t
         integer(c_int64_t) :: free_bytes,total_bytes
         integer(c_int) :: ierr
      end function lbfast_device_memory

      function lbfast_device_contexts(n,active) bind(C,name='lbfast_device_contexts') result(ierr)
         import :: c_int
         integer(c_int), value :: n
         integer(c_int), dimension(*) :: active
         integer(c_int) :: ierr
      end function lbfast_device_contexts

      function lbfast_device_driver_mapped(mapped) bind(C,name='lbfast_device_driver_mapped') result(ierr)
         import :: c_int
         integer(c_int) :: mapped
         integer(c_int) :: ierr
      end function lbfast_device_driver_mapped

      ! ------------------------------------------------------------- fused kernel

      ! the compute geometry (variant: lbfast_fused_s, lbfast_fused_tp; in a HIGHORDER build also
      ! lbfast_fused_s_grouped, lbfast_fused_tp_grouped) of the following launches and
      ! its dynamic shared memory
      function lbfast_fused_lb_setup(variant,nbytes_shared) bind(C,name='lbfast_fused_lb_setup') result(ierr)
         import :: c_int
         integer(c_int), value :: variant,nbytes_shared
         integer(c_int) :: ierr
      end function lbfast_fused_lb_setup

      ! the default variant of the build and platform
      function lbfast_fused_lb_default_variant(variant) bind(C,name='lbfast_fused_lb_default_variant') &
       result(ierr)
         import :: c_int
         integer(c_int) :: variant
         integer(c_int) :: ierr
      end function lbfast_fused_lb_default_variant

      ! compute extent along z, threads per block and dynamic shared memory of a variant
      function lbfast_fused_lb_geometry(variant,compute_tz,threads,nbytes_shared) &
       bind(C,name='lbfast_fused_lb_geometry') result(ierr)
         import :: c_int
         integer(c_int), value :: variant
         integer(c_int) :: compute_tz,threads,nbytes_shared
         integer(c_int) :: ierr
      end function lbfast_fused_lb_geometry

      ! the largest dynamic shared memory per block of the current device
      function lbfast_fused_lb_device_shared_limit(nbytes) bind(C,name='lbfast_fused_lb_device_shared_limit') &
       result(ierr)
         import :: c_int
         integer(c_int) :: nbytes
         integer(c_int) :: ierr
      end function lbfast_fused_lb_device_shared_limit

      ! the kinds of the backend (bytes of an arithmetic and of a stored real) and the version of its
      ! C interface
      function lbfast_backend_precision(real_bytes,store_bytes,abi_version) &
       bind(C,name='lbfast_backend_precision') result(ierr)
         import :: c_int
         integer(c_int) :: real_bytes,store_bytes,abi_version
         integer(c_int) :: ierr
      end function lbfast_backend_precision

      function lbfast_fused_lb_launch(isfluid,hfields_in,hfields_out,forces,elem_bytes,omega,fx,fy,fz, &
       nx,ny,nz,nbuff,nxblock,nyblock,nzblock,gridx,gridy,gridz,blockx,blocky,blockz, &
       nbytes_shared,stream) bind(C,name='lbfast_fused_lb_launch') result(ierr)
         import :: c_int,c_double,c_intptr_t
         type(*), dimension(*), intent(in) :: isfluid,hfields_in,forces
         type(*), dimension(*) :: hfields_out
         integer(c_int), value :: elem_bytes
         real(c_double), value :: omega,fx,fy,fz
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

      function lbfast_fused_lb_last_scalars(scalars) bind(C,name='lbfast_fused_lb_last_scalars') &
       result(ierr)
         import :: c_int,c_double
         real(c_double), dimension(4) :: scalars
         integer(c_int) :: ierr
      end function lbfast_fused_lb_last_scalars

      function lbfast_backend_pointer_info(pointer,address,memory_type,device) &
       bind(C,name='lbfast_backend_pointer_info') result(ierr)
         import :: c_int,c_intptr_t
         type(*), dimension(*) :: pointer
         integer(c_intptr_t) :: address
         integer(c_int) :: memory_type,device
         integer(c_int) :: ierr
      end function lbfast_backend_pointer_info

      function lbfast_backend_probe_read(field,elem_bytes,nfields,isfluid,nx,ny,nz,nbuff,nxblock,nyblock, &
       nzblock,npos,pos,values,isfluid_values,stream) bind(C,name='lbfast_backend_probe_read') &
       result(ierr)
         import :: c_int,c_int8_t,c_intptr_t
         type(*), dimension(*), intent(in) :: field,isfluid
         integer(c_int), value :: elem_bytes,nfields,nx,ny,nz,nbuff,nxblock,nyblock,nzblock,npos
         integer(c_int), dimension(*), intent(in) :: pos
         type(*), dimension(*) :: values
         integer(c_int8_t), dimension(*) :: isfluid_values
         integer(c_intptr_t), value :: stream
         integer(c_int) :: ierr
      end function lbfast_backend_probe_read

      function lbfast_backend_probe_write(what,field,elem_bytes,nfields,isfluid,nx,ny,nz,nbuff,nxblock, &
       nyblock,nzblock,npos,pos,values,isfluid_values,stream) bind(C,name='lbfast_backend_probe_write') &
       result(ierr)
         import :: c_int,c_int8_t,c_intptr_t
         type(*), dimension(*) :: field,isfluid
         integer(c_int), value :: what,elem_bytes,nfields,nx,ny,nz,nbuff,nxblock,nyblock,nzblock,npos
         integer(c_int), dimension(*), intent(in) :: pos
         type(*), dimension(*), intent(in) :: values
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
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*) :: field
         integer(c_int), value :: region
         integer(c_int64_t), value :: bits
         integer(c_int) :: ierr
      end function lbfast_halo_poison

      function lbfast_halo_count(handle,field,region,bits,count) bind(C,name='lbfast_halo_count') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int32_t,c_int64_t
         integer(c_intptr_t), value :: handle
         type(*), dimension(*), intent(in) :: field
         integer(c_int), value :: region
         integer(c_int64_t), value :: bits
         integer(c_int64_t) :: count
         integer(c_int) :: ierr
      end function lbfast_halo_count

      ! ------------------------------------------------------------- context and device fields

      function lbfast_ctx_create(desc,ctx) bind(C,name='lbfast_ctx_create') result(ierr)
         import :: lbfast_ctx_desc,c_int,c_intptr_t
         type(lbfast_ctx_desc), intent(in) :: desc
         integer(c_intptr_t) :: ctx
         integer(c_int) :: ierr
      end function lbfast_ctx_create

      function lbfast_ctx_destroy(ctx) bind(C,name='lbfast_ctx_destroy') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: ctx
         integer(c_int) :: ierr
      end function lbfast_ctx_destroy

      function lbfast_ctx_synchronize(ctx,device_wide) bind(C,name='lbfast_ctx_synchronize') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: device_wide
         integer(c_int) :: ierr
      end function lbfast_ctx_synchronize

      function lbfast_ctx_stream(ctx,stream) bind(C,name='lbfast_ctx_stream') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: ctx
         integer(c_intptr_t) :: stream
         integer(c_int) :: ierr
      end function lbfast_ctx_stream

      function lbfast_ctx_memory(ctx,field_bytes,free_bytes,total_bytes) bind(C,name='lbfast_ctx_memory') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int64_t) :: field_bytes,free_bytes,total_bytes
         integer(c_int) :: ierr
      end function lbfast_ctx_memory

      function lbfast_field_id_table(n,ids) bind(C,name='lbfast_field_id_table') result(ierr)
         import :: c_int
         integer(c_int), value :: n
         integer(c_int), dimension(*) :: ids
         integer(c_int) :: ierr
      end function lbfast_field_id_table

      function lbfast_field_alloc(ctx,field,fill,bits) bind(C,name='lbfast_field_alloc') result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field,fill
         integer(c_int64_t), value :: bits
         integer(c_int) :: ierr
      end function lbfast_field_alloc

      function lbfast_field_free(ctx,field) bind(C,name='lbfast_field_free') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         integer(c_int) :: ierr
      end function lbfast_field_free

      function lbfast_field_info(ctx,field,bytes,elem_bytes,memory_type,device) &
       bind(C,name='lbfast_field_info') result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         integer(c_int64_t) :: bytes
         integer(c_int) :: elem_bytes,memory_type,device
         integer(c_int) :: ierr
      end function lbfast_field_info

      ! host: the whole host array (its address; no copy is made of a contiguous array)
      function lbfast_field_upload(ctx,field,host,bytes,elem_bytes,kind) bind(C,name='lbfast_field_upload') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         type(*), dimension(*), intent(in) :: host
         integer(c_int64_t), value :: bytes
         integer(c_int), value :: elem_bytes,kind
         integer(c_int) :: ierr
      end function lbfast_field_upload

      function lbfast_field_download(ctx,field,host,bytes,elem_bytes,kind) &
       bind(C,name='lbfast_field_download') result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         type(*), dimension(*) :: host
         integer(c_int64_t), value :: bytes
         integer(c_int), value :: elem_bytes,kind
         integer(c_int) :: ierr
      end function lbfast_field_download

      function lbfast_field_transfers(ctx,field,kind,counts) bind(C,name='lbfast_field_transfers') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field,kind
         integer(c_int64_t), dimension(4) :: counts
         integer(c_int) :: ierr
      end function lbfast_field_transfers

      ! the unit tests and the interface probe (lb_cuda_driver_module.f90) only
      function lbfast_field_device_address(ctx,field,address) bind(C,name='lbfast_field_device_address') &
       result(ierr)
         import :: c_int,c_intptr_t,c_ptr
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         type(c_ptr) :: address
         integer(c_int) :: ierr
      end function lbfast_field_device_address

      ! one step of the fused kernel on the fields of the context, by identifier
      function lbfast_fused_lb_step(ctx,field_in,field_out,omega,fx,fy,fz) bind(C,name='lbfast_fused_lb_step') &
       result(ierr)
         import :: c_int,c_intptr_t,c_double
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field_in,field_out
         real(c_double), value :: omega,fx,fy,fz
         integer(c_int) :: ierr
      end function lbfast_fused_lb_step

      ! the moment kernel (EXPERIMENTAL, one component without FUSED_MOMENTS: MULTIHIT) on the fields of the context
      function lbfast_moments_lb_step(ctx,field_old,field_in,range,fx,fy,fz) bind(C,name='lbfast_moments_lb_step') &
       result(ierr)
         import :: c_int,c_intptr_t,c_double
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field_old,field_in,range
         real(c_double), value :: fx,fy,fz
         integer(c_int) :: ierr
      end function lbfast_moments_lb_step

      ! the output arrays from a buffer of the moments, computed on the GPU and downloaded
      function lbfast_print_moments(ctx,field,moment_update,fx,fy,fz,rhoprint,rho_bytes,velprint,vel_bytes) &
       bind(C,name='lbfast_print_moments') result(ierr)
         import :: c_int,c_intptr_t,c_double,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field,moment_update
         real(c_double), value :: fx,fy,fz
         type(*), dimension(*) :: rhoprint,velprint
         integer(c_int64_t), value :: rho_bytes,vel_bytes
         integer(c_int) :: ierr
      end function lbfast_print_moments

      ! halo exchange of the moments created from a context; fields by identifier
      function lbfast_halo_create_in(ctx,desc,handle) bind(C,name='lbfast_halo_create_in') result(ierr)
         import :: lbfast_halo_desc,c_int,c_intptr_t
         integer(c_intptr_t), value :: ctx
         type(lbfast_halo_desc), intent(in) :: desc
         integer(c_intptr_t) :: handle
         integer(c_int) :: ierr
      end function lbfast_halo_create_in

      function lbfast_halo_pack_field(handle,field) bind(C,name='lbfast_halo_pack_field') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int), value :: field
         integer(c_int) :: ierr
      end function lbfast_halo_pack_field

      function lbfast_halo_periodic_field(handle,field) bind(C,name='lbfast_halo_periodic_field') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int), value :: field
         integer(c_int) :: ierr
      end function lbfast_halo_periodic_field

      function lbfast_halo_unpack_field(handle,field) bind(C,name='lbfast_halo_unpack_field') result(ierr)
         import :: c_int,c_intptr_t
         integer(c_intptr_t), value :: handle
         integer(c_int), value :: field
         integer(c_int) :: ierr
      end function lbfast_halo_unpack_field

      function lbfast_halo_poison_field(handle,field,region,bits) bind(C,name='lbfast_halo_poison_field') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: handle
         integer(c_int), value :: field,region
         integer(c_int64_t), value :: bits
         integer(c_int) :: ierr
      end function lbfast_halo_poison_field

      function lbfast_halo_count_field(handle,field,region,bits,count) bind(C,name='lbfast_halo_count_field') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int32_t,c_int64_t
         integer(c_intptr_t), value :: handle
         integer(c_int), value :: field,region
         integer(c_int64_t), value :: bits
         integer(c_int64_t) :: count
         integer(c_int) :: ierr
      end function lbfast_halo_count_field

      ! tests only
      function lbfast_field_fill(ctx,field,bits) bind(C,name='lbfast_field_fill') result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         integer(c_int64_t), value :: bits
         integer(c_int) :: ierr
      end function lbfast_field_fill

      function lbfast_field_probe_read(ctx,field,npos,pos,values,value_bytes,isfluid_values) &
       bind(C,name='lbfast_field_probe_read') result(ierr)
         import :: c_int,c_intptr_t,c_int8_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field,npos,value_bytes
         integer(c_int), dimension(*), intent(in) :: pos
         type(*), dimension(*) :: values
         integer(c_int8_t), dimension(*) :: isfluid_values
         integer(c_int) :: ierr
      end function lbfast_field_probe_read

      function lbfast_field_probe_write(ctx,what,field,npos,pos,values,value_bytes,isfluid_values) &
       bind(C,name='lbfast_field_probe_write') result(ierr)
         import :: c_int,c_intptr_t,c_int8_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: what,field,npos,value_bytes
         integer(c_int), dimension(*), intent(in) :: pos
         type(*), dimension(*), intent(in) :: values
         integer(c_int8_t), dimension(*), intent(in) :: isfluid_values
         integer(c_int) :: ierr
      end function lbfast_field_probe_write

      function lbfast_field_count(ctx,field,bits,count) bind(C,name='lbfast_field_count') result(ierr)
         import :: c_int,c_intptr_t,c_int32_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         integer(c_int64_t), value :: bits
         integer(c_int64_t) :: count
         integer(c_int) :: ierr
      end function lbfast_field_count

      function lbfast_field_check_codes(ctx,field,mismatches) bind(C,name='lbfast_field_check_codes') &
       result(ierr)
         import :: c_int,c_intptr_t,c_int64_t
         integer(c_intptr_t), value :: ctx
         integer(c_int), value :: field
         integer(c_int64_t) :: mismatches
         integer(c_int) :: ierr
      end function lbfast_field_check_codes

   end interface
#endif

end module backend_interface
