/* backends/lbfast_backend.h: C interface between the Fortran host code of LBFAST and its C++ GPU
   backends (docs/CUDA_CPP_BACKEND.md).

   The Fortran host keeps the time loop, the OpenACC data region, the decomposition, the MPI
   communication and the output; a backend provides the GPU work behind the functions below, which
   Fortran calls through ISO_C_BINDING interfaces with bind(C) (backend_interface_module.f90): the
   fused kernel (backends/cuda/lbfast_fused_cuda.cu) and the buffers and kernels of the halo
   exchange of the moments (backends/cuda/lbfast_halo_cuda.cu). Only the CUDA backend exists so
   far; nothing in this header is specific to CUDA.

   Conventions:
   - every function returns 0 on success, or a nonzero status of the GPU runtime (for CUDA a
     cudaError_t), which the caller reports;
   - the field arrays are the existing arrays of the Fortran code, passed by the device addresses
     that the OpenACC construct host_data use_device gives, in their Fortran layout and storage
     precision: hfields(TILE_DIMx,TILE_DIMy,TILE_DIMz,10,nblocks),
     forces(TILE_DIMx,TILE_DIMy,TILE_DIMz,3,nblocks) and
     isfluid(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) (int8); nothing is copied through
     the host;
   - the tile of the subdomain node (i,j,k), 0 <= i <= nx+1, is the array block
     myblock = (xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxblock*nyblock+1 with
     xblock = (i+2*TILE_DIMx-1)/TILE_DIMx, at the local index ii = i-xblock*TILE_DIMx+2*TILE_DIMx,
     and likewise along y and z (vars_module.f90);
   - stream is the stream of the Fortran caller (for CUDA the cudaStream_t of
     cudaforGetDefaultStream, as an integer), on which the kernels are launched; the caller keeps
     its synchronizations (the launch functions do not synchronize).

   The real kind of the arithmetic and of the storage is single precision: the backend refuses
   other builds (backends/lbfast_backend_check.h). */
#ifndef LBFAST_BACKEND_H
#define LBFAST_BACKEND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Version of the GPU runtime the backend was compiled against and of the runtime linked into the
   executable (for CUDA: CUDART_VERSION and cudaRuntimeGetVersion). */
int lbfast_backend_versions(int *compiled_version, int *runtime_version);

/* Text of a status returned by a function of this interface: the message of the GPU runtime,
   followed by the detail recorded by the backend for its last failure, if any (for instance the
   check of a halo descriptor that failed). Written into text[0..length-1], blank-padded, without
   a terminating zero (a Fortran character variable). */
int lbfast_backend_status_text(int status, char *text, int length);

/* Once, before the first launch: allows nbytes_shared bytes of dynamic shared memory per block for
   the fused kernel and prefers the largest shared-memory carveout (as fused_LB_cuda does for the
   CUDA Fortran kernel). Fails when the GPU cannot provide the memory. */
int lbfast_fused_lb_setup(int nbytes_shared);

/* Launches the second-order fused collide-and-stream kernel (fused_LB_kernel of
   lb_cuda_fused_module.f90, D3Q19, FUSED_MOMENTS) on the grid (gridx,gridy,gridz) of blocks
   (blockx,blocky,blockz), which must be one block of TILE_DIMx x TILE_DIMy x TILE_DIMz threads per
   interior tile: reads hfields_in (halo included), isfluid and, at the nodes that are not fluid,
   forces, and writes the interior of hfields_out. Returns the launch status (cudaGetLastError). */
int lbfast_fused_lb_launch(const int8_t *isfluid, const float *hfields_in, float *hfields_out,
                           const float *forces, float omega, float fx, float fy, float fz,
                           int nx, int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                           int gridx, int gridy, int gridz, int blockx, int blocky, int blockz,
                           int nbytes_shared, intptr_t stream);

/* Addresses received by the last lbfast_fused_lb_launch, in the order isfluid, hfields_in,
   hfields_out, forces (0 before the first launch). */
int lbfast_fused_lb_last_pointers(intptr_t addresses[4]);

/* Interoperability checks (the probe of lb_cuda_driver_module.f90). */

/* Address value, memory type (CUDA: cudaMemoryType, 2 = device) and device ordinal of a pointer
   received from Fortran. */
int lbfast_backend_pointer_info(const void *pointer, intptr_t *address, int *memory_type,
                                int *device);

/* For npos positions pos[4*n..4*n+3] = (i,j,k,f), node (i,j,k) of the subdomain (halo included)
   and component f of a tiled field of nfields components: reads, on the GPU and with the index
   functions of the fused kernel, field(ii,jj,kk,f,myblock) into values[n] and isfluid(i,j,k) into
   isfluid_values[n]. pos, values and isfluid_values are host arrays. */
int lbfast_backend_probe_read(const float *field, int nfields, const int8_t *isfluid, int nx,
                              int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                              int npos, const int *pos, float *values, int8_t *isfluid_values,
                              intptr_t stream);

/* Writes, on the GPU at the positions pos (as in lbfast_backend_probe_read), values[n] into
   field(ii,jj,kk,f,myblock) when what is 1, or isfluid_values[n] into isfluid(i,j,k) when what is
   2, and waits for the writes to complete. values and isfluid_values are host arrays. */
int lbfast_backend_probe_write(int what, float *field, int nfields, int8_t *isfluid, int nx, int ny,
                               int nz, int nbuff, int nxblock, int nyblock, int nzblock, int npos,
                               const int *pos, const float *values, const int8_t *isfluid_values,
                               intptr_t stream);

/* ------------------------------------------------------------------------------------------------
   Halo exchange of a tiled field set (docs/CUDA_CPP_BACKEND.md, "Halo exchange of the moments").

   Division of the work. Fortran (mpi_module.f90, backend_halo_module.f90) keeps the decomposition,
   the neighbour ranks, the direction tables, the MPI datatypes, tags and requests and every MPI
   call. The backend owns the send and receive buffers and does all the GPU work: packing the send
   regions into the send buffer, unpacking the receive buffer into the halo, and the periodic copies
   of the directions whose partner is the rank itself.

   Directions l = 1..26 are those of mpi_module.f90 (exmpi, eympi, ezmpi: 6 faces, 12 edges, 8
   corners). Along l a rank sends the interior layer on its +e_l side and receives into the first
   halo layer on its -e_l side; boxes are imin,imax,jmin,jmax,kmin,kmax in local node indices
   (interior 1..n, halo 0 and n+1). The segment of direction l in a buffer holds the nodes of its
   box with i fastest, then j, then k, then the component: element
   offset + (i-imin) + (j-jmin)*m1 + (k-kmin)*m1*m2 + c*m1*m2*m3, c = 0..ncomp-1, which is the
   layout of the OpenACC buffers of mpi_module.f90 (b_send_buffmpi, b_recv_buffmpi), so the MPI
   datatypes do not change.

   Lifetime and validity. lbfast_halo_create allocates the buffers once; they are never moved or
   resized, so the addresses given by lbfast_halo_segment stay valid until lbfast_halo_destroy,
   which may be called only when no MPI request on them is pending. A failed lbfast_halo_create
   leaves no allocation behind (the handle stays 0); every other function refuses a null handle,
   and lbfast_halo_destroy of a null handle does nothing. A buffer of location 1 is device memory
   of the GPU desc->device and needs a GPU-aware MPI library; location 2 would be host memory
   staged by the backend (not used by the CUDA backend).

   Stream and completion. All the GPU work of a handle runs on the stream given at creation, in
   the order of the calls. lbfast_halo_pack, lbfast_halo_periodic and lbfast_halo_unpack enqueue
   work and return; lbfast_halo_send_ready and lbfast_halo_synchronize block the caller until it is
   complete. The backend orders its work only within that stream: it does not wait for any other
   stream or OpenACC queue, nothing else waits for it, and nothing relies on the implicit
   synchronization of a legacy default stream (a non-blocking stream works the same). The caller
   therefore guarantees, by waiting on the host:
   - before lbfast_halo_pack, lbfast_halo_periodic or lbfast_halo_unpack, that all the work that
     writes the field (any CUDA stream, OpenACC queue or other runtime) is complete;
   - from such a call until lbfast_halo_synchronize (lbfast_halo_send_ready after a packing) has
     returned, that no other work reads or writes the field or the buffers: the halo written by
     the periodic copies and by the unpacking is read only after lbfast_halo_synchronize.
   MPI does not see streams: the send buffer may be passed to MPI_Isend only after
   lbfast_halo_send_ready; the receive buffer may be unpacked only after MPI_Waitall has completed
   its requests; it may be posted again to MPI_Irecv, and the send buffer packed again, only after
   the previous unpack (respectively MPI_Waitall on the sends) has completed.

   Checks. lbfast_halo_create refuses a descriptor whose size differs from this structure, whose
   boxes are not the interior layer (send) and the first halo layer (receive, periodic copy) of
   their direction, whose segments overlap or exceed their buffer, or that leaves a direction
   neither exchanged nor copied (fully periodic domain); the failure text is given by
   lbfast_backend_status_text. The field address is checked at its first use to be device memory
   of desc->device; a handle accepts at most two field addresses (the two buffers of the double
   buffering). */

#define LBFAST_HALO_NDIR 26

typedef struct {
  int64_t send_offset[LBFAST_HALO_NDIR];  /* first element of segment l-1, -1 without send */
  int64_t recv_offset[LBFAST_HALO_NDIR];  /* first element of segment l-1, -1 without recv */
  int64_t send_count, recv_count;         /* elements of the two buffers */
  int struct_bytes;                       /* sizeof(lbfast_halo_desc) as the caller sees it */
  int nx, ny, nz;                         /* interior nodes of the subdomain */
  int nxblock, nyblock, nzblock;          /* tiles along x, y, z, the two halo tiles included */
  int ncomp;                              /* components per node */
  int elem_bytes;                         /* bytes per component (storage precision) */
  int device;                             /* GPU ordinal used by the rank */
  int send[LBFAST_HALO_NDIR];             /* 1: MPI message sent along l */
  int recv[LBFAST_HALO_NDIR];             /* 1: MPI message received along l */
  int periodic[LBFAST_HALO_NDIR];         /* 1: periodic copy on this rank along l */
  int wrap[LBFAST_HALO_NDIR][3];          /* periodic copy: 1 for the axes to wrap */
  int send_box[LBFAST_HALO_NDIR][6];      /* imin,imax,jmin,jmax,kmin,kmax of the send region */
  int recv_box[LBFAST_HALO_NDIR][6];      /* same, receive or periodic-copy region */
} lbfast_halo_desc;

/* Creates the exchange of desc (checked, see above) and allocates its buffers, zeroed; the
   descriptor is copied, so the caller may discard it. stream: as for the launch functions.
   *handle identifies the exchange; on failure it is 0 and nothing stays allocated. */
int lbfast_halo_create(const lbfast_halo_desc *desc, intptr_t stream, intptr_t *handle);

/* Memory MPI reads and writes: 1 = device memory, 2 = host memory staged by the backend. */
int lbfast_halo_buffer_location(intptr_t handle, int *location);

/* Address and number of elements of segment l (1..26) of the send (which = 0) or receive (1)
   buffer; a null address and count 0 for a direction without message. */
int lbfast_halo_segment(intptr_t handle, int which, int l, void **address, int64_t *count);

/* Enqueues the packing of every send direction, reading the interior of field. */
int lbfast_halo_pack(intptr_t handle, const void *field);

/* Returns when the send buffer is complete; to be called before the first MPI_Isend. */
int lbfast_halo_send_ready(intptr_t handle);

/* Enqueues the periodic copies (interior -> first halo layer of the same field). */
int lbfast_halo_periodic(intptr_t handle, void *field);

/* Enqueues the unpacking of every receive direction into the first halo layer of field; to be
   called after MPI_Waitall. */
int lbfast_halo_unpack(intptr_t handle, void *field);

/* Returns when all the work enqueued on the handle is complete. */
int lbfast_halo_synchronize(intptr_t handle);

/* Waits for the work of the handle and frees it; no MPI request may be pending on its buffers.
   A null handle does nothing. */
int lbfast_halo_destroy(intptr_t handle);

/* Tests only (the halo probe and the poisoning of backend_halo_module.f90). Regions: 1 the first
   halo layer of field (all 26 directions), 2 the 8 corner nodes of that layer, 3 the halo-tile
   nodes beyond that layer, 4 the receive buffer, 5 the send buffer. lbfast_halo_poison writes the
   32-bit pattern bits into every component of the region; lbfast_halo_count counts the components
   of the region that hold it. Both wait for completion. */
int lbfast_halo_poison(intptr_t handle, void *field, int region, int32_t bits);
int lbfast_halo_count(intptr_t handle, const void *field, int region, int32_t bits, int64_t *count);

#ifdef __cplusplus
}
#endif

#endif
