/* backends/cuda/lbfast_fused_cuda.cu: CUDA C++ backend of LBFAST (docs/CUDA_CPP_BACKEND.md).

   Port of the second-order fused collide-and-stream kernel fused_LB_kernel of
   lb_cuda_fused_module.f90 for the configuration accepted by backends/lbfast_backend_check.h:
   D3Q19, single precision, single-component flow without internal obstacles (FUSED_MOMENTS),
   8 x 8 x 8 tiles. The kernel keeps the operations of the CUDA Fortran kernel in the same order:
   one thread per interior node of a tile, the 488 halo nodes of the tile shared among the first
   threads in the same order, the ten post-collision Hermite coefficients of the tile and its halo
   in dynamic shared memory with the layout abuf(0:9,0:9,0:9,1:10) of the Fortran kernel, a single
   barrier, and the gather stages of backends/common/fused2_stages_c.h, which gen_fused2_stages.py
   writes from the same list of operations as fused2_stages.h. The moments are read from and
   written to the existing Fortran arrays (double buffering hfields_flip/hfields_flop), whose
   device addresses the Fortran driver passes (backends/lbfast_backend.h).

   Comments of the form "Fortran:" give the statement of fused_LB_kernel that a line reproduces. */
#include "defines.h"
#include "backends/lbfast_backend_check.h"
#include "backends/lbfast_backend.h"

#include "backends/common/lbfast_gpu_runtime.h"
#include <stdint.h>
#include <stdlib.h>

#if !defined(LBFAST_CUDA_CPP) && !defined(LBFAST_HIP_CPP)
#error "backends/cuda/lbfast_fused_cuda.cu is built only with LBFAST_BACKEND=cuda_cpp or hip_cpp (macro LBFAST_CUDA_CPP or LBFAST_HIP_CPP)."
#endif

namespace lbfast_cuda {

/* Kinds of vars_module.f90: db (arithmetic) and strdb (storage) are both single precision here
   (PRC 4 without MIXEDPRC, enforced by lbfast_backend_check.h). */
typedef float real_t;
typedef float store_t;

/* Parameters of vars_module.f90 in kind db: the double-precision value rounded to db, as
   real(x.d0,kind=db) does. The names are those of the Fortran code, used by the stages. */
constexpr real_t ZERO = static_cast<real_t>(0.0);
constexpr real_t HALF = static_cast<real_t>(0.5);
constexpr real_t ONE = static_cast<real_t>(1.0);
constexpr real_t cssq = static_cast<real_t>(1.0 / 3.0);
constexpr real_t invcssq = static_cast<real_t>(3.0);
/* D3Q19 weights: rest direction 0 (p0), axis directions 1-6 (p1), face diagonals 7-18 (p2) */
constexpr real_t p0 = static_cast<real_t>(1.0 / 3.0);
constexpr real_t p1 = static_cast<real_t>(1.0 / 18.0);
constexpr real_t p2 = static_cast<real_t>(1.0 / 36.0);

/* Tile sizes, numbers of fields and halo of the shared buffer (Fortran: TILE_DIMx, nhfields,
   nforces, nhx, nthreads, nring, nhalo) */
constexpr int TILE_DIMx = GPUTILEX;
constexpr int TILE_DIMy = GPUTILEY;
constexpr int TILE_DIMz = GPUTILEZ;
constexpr int TILEVOL = TILE_DIMx * TILE_DIMy * TILE_DIMz;
constexpr int nhfields = 10;
constexpr int nforces = 3;
constexpr int nhx = TILE_DIMx + 2, nhy = TILE_DIMy + 2, nhz = TILE_DIMz + 2;
constexpr int nthreads = TILE_DIMx * TILE_DIMy * TILE_DIMz;
constexpr int nring = 2 * nhx + 2 * TILE_DIMy;
constexpr int nhalo = nhx * nhy * nhz - nthreads;
/* dynamic shared memory of the kernel: ten coefficients of the tile and its halo, kind db */
constexpr int nbytes_shared = 10 * nhx * nhy * nhz * static_cast<int>(sizeof(real_t));

/* abuf(hi,hj,hk,slot) of the Fortran kernel, abuf(0:nhx-1,0:nhy-1,0:nhz-1,1:10), column major */
#define ABUF(i, j, k, s) abuf[(i) + nhx * ((j) + nhy * ((k) + nhz * ((s) - 1)))]

/* Array block myblock and local indices ii, jj, kk of the subdomain node (i,j,k), 0 <= i <= nx+1
   (Fortran: the lines after "coordinates (i,j,k) of the node" in fused_LB_kernel). */
__device__ __forceinline__ void node_tile(int i, int j, int k, int nxblock, int nxyblock,
                                          int &myblock, int &ii, int &jj, int &kk)
{
  const int xblock = (i + 2 * TILE_DIMx - 1) / TILE_DIMx;
  const int yblock = (j + 2 * TILE_DIMy - 1) / TILE_DIMy;
  const int zblock = (k + 2 * TILE_DIMz - 1) / TILE_DIMz;
  myblock = (xblock - 1) + (yblock - 1) * nxblock + (zblock - 1) * nxyblock + 1;
  ii = i - xblock * TILE_DIMx + 2 * TILE_DIMx;
  jj = j - yblock * TILE_DIMy + 2 * TILE_DIMy;
  kk = k - zblock * TILE_DIMz + 2 * TILE_DIMz;
}

/* Offset of field(ii,jj,kk,f,myblock) in a Fortran array field(TILE_DIMx,TILE_DIMy,TILE_DIMz,
   nfields,nblocks), all indices from 1 */
__device__ __forceinline__ size_t tiled(int ii, int jj, int kk, int f, int nfields, int myblock)
{
  return static_cast<size_t>(myblock - 1) * static_cast<size_t>(TILEVOL * nfields) +
         static_cast<size_t>((ii - 1) + TILE_DIMx * ((jj - 1) + TILE_DIMy * ((kk - 1) + TILE_DIMz * (f - 1))));
}

/* Offset of isfluid(i,j,k) in isfluid(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) */
__device__ __forceinline__ size_t isfluid_offset(int i, int j, int k, int nx, int ny, int nbuff)
{
  const size_t ex = static_cast<size_t>(nx + 2 * nbuff), ey = static_cast<size_t>(ny + 2 * nbuff);
  return static_cast<size_t>(i - 1 + nbuff) +
         ex * (static_cast<size_t>(j - 1 + nbuff) + ey * static_cast<size_t>(k - 1 + nbuff));
}

/* fused_LB_kernel: one block per interior tile, one thread per node of the tile. The Fortran
   kernel receives its scalars by reference; here omega, fx, fy, fz and the sizes are passed by
   value (the same values), nxblock and nxyblock replace the constants nxblock_d and nxyblock_d. */
__global__ void fused_LB_kernel(const int8_t *__restrict__ isfluid,
                                const store_t *__restrict__ hfields_in,
                                store_t *__restrict__ hfields_out,
                                const store_t *__restrict__ forces_s,
                                const real_t omega, const real_t fx, const real_t fy, const real_t fz,
                                const int nx, const int ny, const int nbuff,
                                const int nxblock, const int nxyblock)
{
  /* all ten post-collision Hermite coefficients of the tile and its halo */
  extern __shared__ real_t abuf[];

  real_t press, u, v, w, pxx, pyy, pzz, pxy, pxz, pyz;
  real_t um, vm, wm;
  real_t o0, ox, oy, oz, qxx, qyy, qzz, oxy, oxz, oyz;
  real_t forcex, forcey, forcez, invrhophi_loc;
  real_t fa, fb, ge, go;
  real_t omega_loc;

  /* Fortran threadIdx%x and blockIdx%x start from 1 */
  const int li = threadIdx.x + 1;
  const int lj = threadIdx.y + 1;
  const int lk = threadIdx.z + 1;
  const int bx = blockIdx.x + 1, by = blockIdx.y + 1, bz = blockIdx.z + 1;
  const int ithread = (li - 1) + TILE_DIMx * (lj - 1) + TILE_DIMx * TILE_DIMy * (lk - 1);
  /* Fortran: intblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1 */
  const int intblock = bx + by * nxblock + bz * nxyblock + 1;

  /* inode=0 is the node of this thread; inode>0 are the halo nodes ithread, ithread+nthreads, ... */
  for (int inode = 0; inode <= (nhalo - 1) / nthreads + 1; ++inode) {
    int hi, hj, hk;
    if (inode == 0) {
      hi = li;
      hj = lj;
      hk = lk;
    } else {
      const int ih = ithread + (inode - 1) * nthreads;
      if (ih >= nhalo) break;
      /* halo node ih: the plane hk=0, a ring of nring nodes per interior plane, the plane hk=nhz-1 */
      if (ih < nhx * nhy) {
        hk = 0;
        hj = ih / nhx;
        hi = ih - hj * nhx;
      } else if (ih < nhx * nhy + TILE_DIMz * nring) {
        int ir = ih - nhx * nhy;
        hk = ir / nring + 1;
        ir = ir - (hk - 1) * nring;
        if (ir < nhx) {
          hj = 0;
          hi = ir;
        } else if (ir < nhx + 2 * TILE_DIMy) {
          ir = ir - nhx;
          hj = ir / 2 + 1;
          hi = (nhx - 1) * (ir - 2 * (ir / 2));
        } else {
          hj = nhy - 1;
          hi = ir - nhx - 2 * TILE_DIMy;
        }
      } else {
        const int ir = ih - nhx * nhy - TILE_DIMz * nring;
        hk = nhz - 1;
        hj = ir / nhx;
        hi = ir - hj * nhx;
      }
    }

    /* coordinates (i,j,k) of the node in the subdomain, from 0 to n+1, and its tile */
    const int i = (bx - 1) * TILE_DIMx + hi;
    const int j = (by - 1) * TILE_DIMy + hj;
    const int k = (bz - 1) * TILE_DIMz + hk;
    int myblock, ii, jj, kk;
    node_tile(i, j, k, nxblock, nxyblock, myblock, ii, jj, kk);
    const int isf = isfluid[isfluid_offset(i, j, k, nx, ny, nbuff)];

    /* Fortran: invrhophi_loc = 1.0_db (no DENSRATIO) */
    invrhophi_loc = static_cast<real_t>(1.0);

    /* uniform body force, rounded to the storage kind as moments_LB_kernel stores it at fluid
       nodes; other nodes are skipped by moments_LB_kernel, so their stored force is read */
    if (abs(isf) == 1) {
      forcex = static_cast<real_t>(static_cast<store_t>(fx)) * invrhophi_loc;
      forcey = static_cast<real_t>(static_cast<store_t>(fy)) * invrhophi_loc;
      forcez = static_cast<real_t>(static_cast<store_t>(fz)) * invrhophi_loc;
    } else {
      forcex = static_cast<real_t>(forces_s[tiled(ii, jj, kk, 1, nforces, myblock)]) * invrhophi_loc;
      forcey = static_cast<real_t>(forces_s[tiled(ii, jj, kk, 2, nforces, myblock)]) * invrhophi_loc;
      forcez = static_cast<real_t>(forces_s[tiled(ii, jj, kk, 3, nforces, myblock)]) * invrhophi_loc;
    }

    press = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 1, nhfields, myblock)]);
    u = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 2, nhfields, myblock)]);
    v = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 3, nhfields, myblock)]);
    w = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 4, nhfields, myblock)]);
    pxx = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 5, nhfields, myblock)]);
    pyy = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 6, nhfields, myblock)]);
    pzz = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 7, nhfields, myblock)]);
    pxy = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 8, nhfields, myblock)]);
    pxz = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 9, nhfields, myblock)]);
    pyz = static_cast<real_t>(hfields_in[tiled(ii, jj, kk, 10, nhfields, myblock)]);

    /* FUSED_MOMENTS: the update of moments_LB_kernel (velocity plus half the body force,
       second-order moment plus the force term), with the same operations and the same rounding
       to the storage kind; /ONE stands for the division by the density, equal to one */
    if (abs(isf) == 1) {
      um = u + static_cast<real_t>(0.5) * fx / ONE;
      vm = v + static_cast<real_t>(0.5) * fy / ONE;
      wm = w + static_cast<real_t>(0.5) * fz / ONE;
      pxx = pxx + fx * um / ONE;
      pyy = pyy + fy * vm / ONE;
      pzz = pzz + fz * wm / ONE;
      pxy = pxy + HALF * (fy * um + fx * vm) / ONE;
      pxz = pxz + HALF * (fz * um + fx * wm) / ONE;
      pyz = pyz + HALF * (fz * vm + fy * wm) / ONE;
      u = static_cast<real_t>(static_cast<store_t>(um));
      v = static_cast<real_t>(static_cast<store_t>(vm));
      w = static_cast<real_t>(static_cast<store_t>(wm));
      pxx = static_cast<real_t>(static_cast<store_t>(pxx));
      pyy = static_cast<real_t>(static_cast<store_t>(pyy));
      pzz = static_cast<real_t>(static_cast<store_t>(pzz));
      pxy = static_cast<real_t>(static_cast<store_t>(pxy));
      pxz = static_cast<real_t>(static_cast<store_t>(pxz));
      pyz = static_cast<real_t>(static_cast<store_t>(pyz));
    }

    /* non-equilibrium part of the second-order Hermite moments, Pi_neq = a2 - u u */
    pxx = pxx - u * u;
    pyy = pyy - v * v;
    pzz = pzz - w * w;
    pxy = pxy - u * v;
    pxz = pxz - u * w;
    pyz = pyz - v * w;

    /* single component without SMAGORINSKI: Fortran omega_loc=omega */
    omega_loc = omega;

    /* post-collision Hermite coefficients up to second order: equilibrium, relaxed
       non-equilibrium, and half of the Guo forcing term */
    pxx = u * u + (ONE - omega_loc) * pxx + u * forcex;
    pyy = v * v + (ONE - omega_loc) * pyy + v * forcey;
    pzz = w * w + (ONE - omega_loc) * pzz + w * forcez;
    pxy = u * v + (ONE - omega_loc) * pxy + HALF * (u * forcey + v * forcex);
    pxz = u * w + (ONE - omega_loc) * pxz + HALF * (u * forcez + w * forcex);
    pyz = v * w + (ONE - omega_loc) * pyz + HALF * (v * forcez + w * forcey);
    /* trace of the second-order term moved into the zeroth-order coefficient */
    ABUF(hi, hj, hk, 1) = press - HALF * invcssq * (pxx + pyy + pzz);
    ABUF(hi, hj, hk, 2) = u + HALF * forcex;
    ABUF(hi, hj, hk, 3) = v + HALF * forcey;
    ABUF(hi, hj, hk, 4) = w + HALF * forcez;
    ABUF(hi, hj, hk, 5) = pxx;
    ABUF(hi, hj, hk, 6) = pyy;
    ABUF(hi, hj, hk, 7) = pzz;
    ABUF(hi, hj, hk, 8) = pxy;
    ABUF(hi, hj, hk, 9) = pxz;
    ABUF(hi, hj, hk, 10) = pyz;
  }

  __syncthreads();

  /* output moments accumulated by the gather stages: o0 = sum_l f_l, ox, oy, oz = sum_l c_la f_l,
     qxx, qyy, qzz = sum_l c_la^2 f_l, oxy, oxz, oyz = sum_l c_la c_lb f_l */
  o0 = ZERO;
  ox = ZERO;
  oy = ZERO;
  oz = ZERO;
  qxx = ZERO;
  qyy = ZERO;
  qzz = ZERO;
  oxy = ZERO;
  oxz = ZERO;
  oyz = ZERO;

#include "backends/common/fused2_stages_c.h"

  /* the node of this thread is an interior node: its tile is intblock and ii=li, jj=lj, kk=lk;
     the diagonal moments are stored as Hermite moments, sum_l (c_la^2 - cs^2) f_l */
  hfields_out[tiled(li, lj, lk, 1, nhfields, intblock)] = static_cast<store_t>(o0);
  hfields_out[tiled(li, lj, lk, 2, nhfields, intblock)] = static_cast<store_t>(ox);
  hfields_out[tiled(li, lj, lk, 3, nhfields, intblock)] = static_cast<store_t>(oy);
  hfields_out[tiled(li, lj, lk, 4, nhfields, intblock)] = static_cast<store_t>(oz);
  hfields_out[tiled(li, lj, lk, 5, nhfields, intblock)] = static_cast<store_t>(qxx - cssq * o0);
  hfields_out[tiled(li, lj, lk, 6, nhfields, intblock)] = static_cast<store_t>(qyy - cssq * o0);
  hfields_out[tiled(li, lj, lk, 7, nhfields, intblock)] = static_cast<store_t>(qzz - cssq * o0);
  hfields_out[tiled(li, lj, lk, 8, nhfields, intblock)] = static_cast<store_t>(oxy);
  hfields_out[tiled(li, lj, lk, 9, nhfields, intblock)] = static_cast<store_t>(oxz);
  hfields_out[tiled(li, lj, lk, 10, nhfields, intblock)] = static_cast<store_t>(oyz);
}

/* Probe kernels: the index functions of the fused kernel applied to given positions. */
__global__ void probe_read_kernel(const store_t *field, int nfields, const int8_t *isfluid, int nx,
                                  int ny, int nbuff, int nxblock, int nxyblock, int npos,
                                  const int *pos, store_t *values, int8_t *isfluid_values)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= npos) return;
  const int i = pos[4 * n], j = pos[4 * n + 1], k = pos[4 * n + 2], f = pos[4 * n + 3];
  int myblock, ii, jj, kk;
  node_tile(i, j, k, nxblock, nxyblock, myblock, ii, jj, kk);
  values[n] = field[tiled(ii, jj, kk, f, nfields, myblock)];
  if (isfluid) isfluid_values[n] = isfluid[isfluid_offset(i, j, k, nx, ny, nbuff)];
}

__global__ void probe_write_kernel(store_t *field, int nfields, int8_t *isfluid, int nx, int ny,
                                   int nbuff, int nxblock, int nxyblock, int npos, const int *pos,
                                   const store_t *values, const int8_t *isfluid_values)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= npos) return;
  const int i = pos[4 * n], j = pos[4 * n + 1], k = pos[4 * n + 2], f = pos[4 * n + 3];
  int myblock, ii, jj, kk;
  node_tile(i, j, k, nxblock, nxyblock, myblock, ii, jj, kk);
  if (field) field[tiled(ii, jj, kk, f, nfields, myblock)] = values[n];
  if (isfluid) isfluid[isfluid_offset(i, j, k, nx, ny, nbuff)] = isfluid_values[n];
}

/* addresses received by the last launch: isfluid, hfields_in, hfields_out, forces */
static intptr_t last_pointers[4] = {0, 0, 0, 0};
/* omega, fx, fy, fz received by the last launch (lbfast_fused_lb_last_scalars) */
static float last_scalars[4] = {0.0f, 0.0f, 0.0f, 0.0f};
/* the pointers of the first launch are checked to be device memory of the current device */
static bool pointers_checked = false;

static gpuError_t check_device_pointer(const void *p)
{
  gpuPointerAttributes attr;
  gpuError_t err = gpuPointerGetAttributes(&attr, p);
  if (err != gpuSuccess) return err;
  int dev = -1;
  err = gpuGetDevice(&dev);
  if (err != gpuSuccess) return err;
  if (attr.type != gpuMemoryTypeDevice || attr.device != dev) return gpuErrorInvalidDevicePointer;
  return gpuSuccess;
}

} /* namespace lbfast_cuda */

using namespace lbfast_cuda;

extern "C" int lbfast_backend_versions(int *compiled_version, int *runtime_version)
{
  *compiled_version = LBFAST_GPU_COMPILED_VERSION;
  return static_cast<int>(gpuRuntimeGetVersion(runtime_version));
}

extern "C" int lbfast_fused_lb_setup(int nbytes)
{
  if (nbytes != nbytes_shared) return static_cast<int>(gpuErrorInvalidValue);
  /* allow the dynamic shared memory and prefer the largest shared carveout; as in fused_LB_cuda,
     the status of the carveout preference is not checked */
  gpuError_t err = gpuFuncSetAttribute(LBFAST_GPU_KERNEL(fused_LB_kernel), gpuFuncAttributeMaxDynamicSharedMemorySize, nbytes);
  if (err != gpuSuccess) return static_cast<int>(err);
  (void)gpuFuncSetAttribute(LBFAST_GPU_KERNEL(fused_LB_kernel), gpuFuncAttributePreferredSharedMemoryCarveout, 100);
  return 0;
}

extern "C" int lbfast_fused_lb_launch(const int8_t *isfluid, const float *hfields_in, float *hfields_out,
                                      const float *forces, float omega, float fx, float fy, float fz,
                                      int nx, int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                                      int gridx, int gridy, int gridz, int blockx, int blocky, int blockz,
                                      int nbytes, intptr_t stream)
{
  (void)nzblock;
  last_pointers[0] = reinterpret_cast<intptr_t>(isfluid);
  last_pointers[1] = reinterpret_cast<intptr_t>(hfields_in);
  last_pointers[2] = reinterpret_cast<intptr_t>(hfields_out);
  last_pointers[3] = reinterpret_cast<intptr_t>(forces);
  last_scalars[0] = omega;
  last_scalars[1] = fx;
  last_scalars[2] = fy;
  last_scalars[3] = fz;
  /* the launch configuration must be the one the kernel is written for: one block per interior
     tile, one thread per node of the tile */
  if (blockx != TILE_DIMx || blocky != TILE_DIMy || blockz != TILE_DIMz ||
      gridx * TILE_DIMx != nx || gridy * TILE_DIMy != ny || gridz * TILE_DIMz != nz ||
      nbytes != nbytes_shared)
    return static_cast<int>(gpuErrorInvalidConfiguration);
  if (!pointers_checked) {
    const void *p[4] = {isfluid, hfields_in, hfields_out, forces};
    for (int n = 0; n < 4; ++n) {
      const gpuError_t err = check_device_pointer(p[n]);
      if (err != gpuSuccess) return static_cast<int>(err);
    }
    pointers_checked = true;
  }
  const dim3 grid(gridx, gridy, gridz), block(blockx, blocky, blockz);
  fused_LB_kernel<<<grid, block, nbytes, reinterpret_cast<gpuStream_t>(stream)>>>(
      isfluid, hfields_in, hfields_out, forces, omega, fx, fy, fz, nx, ny, nbuff, nxblock,
      nxblock * nyblock);
  return static_cast<int>(gpuGetLastError());
}

extern "C" int lbfast_fused_lb_last_pointers(intptr_t addresses[4])
{
  for (int n = 0; n < 4; ++n) addresses[n] = last_pointers[n];
  return 0;
}

extern "C" int lbfast_fused_lb_last_scalars(float scalars[4])
{
  for (int n = 0; n < 4; ++n) scalars[n] = last_scalars[n];
  return 0;
}

extern "C" int lbfast_backend_pointer_info(const void *pointer, intptr_t *address, int *memory_type, int *device)
{
  gpuPointerAttributes attr;
  *address = reinterpret_cast<intptr_t>(pointer);
  const gpuError_t err = gpuPointerGetAttributes(&attr, pointer);
  if (err != gpuSuccess) return static_cast<int>(err);
  *memory_type = static_cast<int>(attr.type);
  *device = attr.device;
  return 0;
}

extern "C" int lbfast_backend_probe_read(const float *field, int nfields, const int8_t *isfluid, int nx,
                                         int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                                         int npos, const int *pos, float *values, int8_t *isfluid_values,
                                         intptr_t stream)
{
  (void)nz;
  (void)nzblock;
  const gpuStream_t s = reinterpret_cast<gpuStream_t>(stream);
  int *dpos = nullptr;
  store_t *dval = nullptr;
  int8_t *disf = nullptr;
  gpuError_t err = gpuMalloc(&dpos, sizeof(int) * 4 * npos);
  if (err == gpuSuccess) err = gpuMalloc(&dval, sizeof(store_t) * npos);
  if (err == gpuSuccess) err = gpuMalloc(&disf, sizeof(int8_t) * npos);
  if (err == gpuSuccess) err = gpuMemcpyAsync(dpos, pos, sizeof(int) * 4 * npos, gpuMemcpyHostToDevice, s);
  if (err == gpuSuccess) {
    probe_read_kernel<<<(npos + 127) / 128, 128, 0, s>>>(field, nfields, isfluid, nx, ny, nbuff, nxblock,
                                                          nxblock * nyblock, npos, dpos, dval,
                                                          isfluid ? disf : nullptr);
    err = gpuGetLastError();
  }
  if (err == gpuSuccess) err = gpuMemcpyAsync(values, dval, sizeof(store_t) * npos, gpuMemcpyDeviceToHost, s);
  if (err == gpuSuccess && isfluid)
    err = gpuMemcpyAsync(isfluid_values, disf, sizeof(int8_t) * npos, gpuMemcpyDeviceToHost, s);
  if (err == gpuSuccess) err = gpuStreamSynchronize(s);
  (void)gpuFree(dpos);
  (void)gpuFree(dval);
  (void)gpuFree(disf);
  return static_cast<int>(err);
}

extern "C" int lbfast_backend_probe_write(int what, float *field, int nfields, int8_t *isfluid, int nx,
                                          int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                                          int npos, const int *pos, const float *values,
                                          const int8_t *isfluid_values, intptr_t stream)
{
  (void)nz;
  (void)nzblock;
  if (what == 1) isfluid = nullptr;
  else if (what == 2) field = nullptr;
  else return static_cast<int>(gpuErrorInvalidValue);
  const gpuStream_t s = reinterpret_cast<gpuStream_t>(stream);
  int *dpos = nullptr;
  store_t *dval = nullptr;
  int8_t *disf = nullptr;
  gpuError_t err = gpuMalloc(&dpos, sizeof(int) * 4 * npos);
  if (err == gpuSuccess) err = gpuMalloc(&dval, sizeof(store_t) * npos);
  if (err == gpuSuccess) err = gpuMalloc(&disf, sizeof(int8_t) * npos);
  if (err == gpuSuccess) err = gpuMemcpyAsync(dpos, pos, sizeof(int) * 4 * npos, gpuMemcpyHostToDevice, s);
  if (err == gpuSuccess) err = gpuMemcpyAsync(dval, values, sizeof(store_t) * npos, gpuMemcpyHostToDevice, s);
  if (err == gpuSuccess && isfluid)
    err = gpuMemcpyAsync(disf, isfluid_values, sizeof(int8_t) * npos, gpuMemcpyHostToDevice, s);
  if (err == gpuSuccess) {
    probe_write_kernel<<<(npos + 127) / 128, 128, 0, s>>>(field, nfields, isfluid, nx, ny, nbuff, nxblock,
                                                           nxblock * nyblock, npos, dpos, dval,
                                                           isfluid ? disf : nullptr);
    err = gpuGetLastError();
  }
  if (err == gpuSuccess) err = gpuStreamSynchronize(s);
  (void)gpuFree(dpos);
  (void)gpuFree(dval);
  (void)gpuFree(disf);
  return static_cast<int>(err);
}
