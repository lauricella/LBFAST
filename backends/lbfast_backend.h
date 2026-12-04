/* backends/lbfast_backend.h: C interface between the Fortran host code of LBFAST and its C++ GPU
   backends (docs/CUDA_CPP_BACKEND.md).

   The Fortran host keeps the time loop, the OpenACC data region, the halo exchanges and the
   output; a backend provides kernels behind the functions below, which Fortran calls through
   ISO_C_BINDING interfaces with bind(C) (lb_cuda_driver_module.f90). Only the CUDA backend
   (backends/cuda/lbfast_fused_cuda.cu) exists so far.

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

#ifdef __cplusplus
}
#endif

#endif
