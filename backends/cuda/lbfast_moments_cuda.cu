/* backends/cuda/lbfast_moments_cuda.cu: the moment kernel of the C++ backends (moments_LB_kernel of
   lb_cuda_moments_module.f90, its body in lb_cuda_moments_body.h), shared by cuda_cpp and hip_cpp through
   lbfast_gpu_runtime.h (EXPERIMENTAL; docs/CUDA_CPP_BACKEND.md, "Moment kernel").

   Scope: one component without internal obstacles and without FUSED_MOMENTS, that is MULTIHIT (the ABC forcing);
   lbfast_backend_check.h refuses the other configurations without FUSED_MOMENTS (TWOCOMPONENT, DENSRATIO,
   INTERNAL_OBSTACLES) and the high order with MULTIHIT. Of the branches of the Fortran body only those of one
   component remain: the body force (rho = 1), the MULTIHIT forcing, the half-force update of the velocity and of the
   second-order moments, the force stored for the fused kernel. The other branches (two components, DENSRATIO,
   INTERFACE_INCOMP, CSF, the chemical potential, REPULSIVE_FLUX, BUOYANCY_FORCING) come with their groups. In a
   FUSED_MOMENTS build the fused kernel updates the moments: the moment kernel is not compiled there and
   lbfast_moments_lb_step refuses (gpuErrorNotPermitted, nothing launched, no field touched).

   The kernel works on single nodes: every value it reads or writes is at its own node (no stencil, no halo read, no
   shared memory). At a fluid node (|isfluid| = 1) it updates hfields_in in place, components 2-10 (p*, component 1,
   is never written), and writes the three components of forces. The other nodes are skipped, as by the Fortran
   body: their moments and forces keep their values (the C++ backends refuse solid nodes at start-up, fields_setup,
   so in the scope every node is fluid; tests/backend/test_moments.cu checks the skip). The operations, their order
   and parentheses and the roundings are those of the Fortran body (lb_cuda_moments_body.h, one component): every
   value in the arithmetic type real_t (Fortran db) and exactly twelve roundings to the storage type store_t (strdb):
   u, v, w, the six second-order moments, the three forces; the update of the second-order moments uses the unrounded
   velocity. The ABC acceleration is read in the arithmetic type (Fortran real(kind=db) ABCx(1:nx,1:ny,1:nz), not
   tiled).

   Tile ranges (ASYNCMPI). One kernel takes the offset (t0x,t0y,t0z) of its first tile: the block (bx,by,bz) updates
   the storage tile t = (bx,by,bz) + t0, tiles numbered from 1 along each axis (0 and n_b + 1 are the halo tiles), and
   the eight Fortran kernels (moments_LB_kernel, _int and the six faces) are its launches on the grids and offsets of
   setup_cuda (lb_cuda_driver_module.f90): all the tiles; the interior tiles 2..n_b-1 of every axis; the z faces (whole
   xy planes of tiles), the y faces (z = 2..n_bz-1) and the x faces (y, z = 2..n-1), the plus face of an axis only
   with at least two tiles along it (the _twice guards). The update in place is not idempotent: the launches of int
   and ext partition the interior tiles exactly, every tile once (lbfast_moments_range_test checks it). */
#include "defines.h"
#include "backends/lbfast_backend_check.h"
#include "backends/lbfast_backend.h"
#include "backends/cuda/lbfast_ctx_cuda.h"

#include "backends/common/lbfast_gpu_runtime.h"
#include "backends/common/lbfast_precision.h"
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if !defined(LBFAST_CUDA_CPP) && !defined(LBFAST_HIP_CPP)
#error "backends/cuda/lbfast_moments_cuda.cu is built only with LBFAST_BACKEND=cuda_cpp or hip_cpp (macro LBFAST_CUDA_CPP or LBFAST_HIP_CPP)."
#endif

namespace lbfast_cuda_moments {

typedef lbfast_real_t real_t;
typedef lbfast_store_t store_t;
constexpr int TILE_DIMx = GPUTILEX;
constexpr int TILE_DIMy = GPUTILEY;
constexpr int TILE_DIMz = GPUTILEZ;

#if !defined(FUSED_MOMENTS)
/* the kernel and its helpers: not compiled with FUSED_MOMENTS */
constexpr int TILEVOL = TILE_DIMx * TILE_DIMy * TILE_DIMz;
constexpr int nhfields = 10;
constexpr int nforces = 3;

/* Fortran: HALF = real(0.5d0,kind=db) (vars_module.f90) */
#define HALF static_cast<real_t>(0.5)

/* offset of field(ii,jj,kk,c,b), every index from 1 (Fortran field(TILE_DIMx,TILE_DIMy,TILE_DIMz,ncomp,nblocks)) */
__device__ __forceinline__ int64_t tiled(int ii, int jj, int kk, int c, int ncomp, int b)
{
  return static_cast<int64_t>(b - 1) * static_cast<int64_t>(TILEVOL) * ncomp +
         (ii - 1) + static_cast<int64_t>(TILE_DIMx) *
         ((jj - 1) + static_cast<int64_t>(TILE_DIMy) * ((kk - 1) + static_cast<int64_t>(TILE_DIMz) * (c - 1)));
}

/* offset of isfluid(i,j,k) in isfluid(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) */
__device__ __forceinline__ int64_t isfluid_offset(int i, int j, int k, int nx, int ny, int nbuff)
{
  const int64_t ex = nx + 2 * nbuff, ey = ny + 2 * nbuff;
  return (i - 1 + nbuff) + ex * ((j - 1 + nbuff) + ey * static_cast<int64_t>(k - 1 + nbuff));
}

/* moments_LB_kernel for one component (lb_cuda_moments_body.h): one block of TILE_DIMx x TILE_DIMy x TILE_DIMz
   threads per storage tile t = blockIdx + t0, one thread per node. hfields_old (the other buffer) is read by the
   Fortran body only for the predictor of DENSRATIO: not read here. */
__global__ void moments_LB_kernel(const int8_t *__restrict__ isfluid, store_t *__restrict__ hfields_s,
                                  store_t *__restrict__ forces_s, const real_t *__restrict__ ABCx,
                                  const real_t *__restrict__ ABCy, const real_t *__restrict__ ABCz, const real_t fx,
                                  const real_t fy, const real_t fz, const int nx, const int ny, const int nbuff,
                                  const int nxblock, const int nxyblock, const int t0x, const int t0y, const int t0z)
{
  real_t pxx, pyy, pzz, pxy, pxz, pyz;
  real_t forcex, forcey, forcez, rhophi_loc, u_loc, v_loc, w_loc;
  real_t tforcex, tforcey, tforcez;

  /* the storage tile (from 1 along each axis; Fortran: the block index, or the block index plus one, or a face) and
     the node: Fortran i = (tile-1)*TILE_DIMx + threadIdx%x */
  const int tx = blockIdx.x + t0x, ty = blockIdx.y + t0y, tz = blockIdx.z + t0z;
  const int ii = threadIdx.x + 1, jj = threadIdx.y + 1, kk = threadIdx.z + 1;
  const int i = (tx - 1) * TILE_DIMx + ii;
  const int j = (ty - 1) * TILE_DIMy + jj;
  const int k = (tz - 1) * TILE_DIMz + kk;

  /* only fluid nodes are updated (isfluid = 1, or -1 for fluid nodes next to a non-fluid node) */
  if (abs(isfluid[isfluid_offset(i, j, k, nx, ny, nbuff)]) != 1) return;

  /* Fortran: myblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1 (the block coordinates equal the tile
     numbers, coordinate 0 being the halo tile) */
  const int myblock = tx + ty * nxblock + tz * nxyblock + 1;

  /* body force; rho = 1 without DENSRATIO: Fortran rhophi_loc = 1.0_db, forcex=fx */
  rhophi_loc = static_cast<real_t>(1.0);
  forcex = fx;
  forcey = fy;
  forcez = fz;

#if defined(MULTIHIT)
  /* MULTIHIT: forcing field (ABCx, ABCy, ABCz) per unit mass, multiplied by rho; Fortran
     forcex=forcex + rhophi_loc*ABCx(i,j,k), ABCx(1:nx,1:ny,1:nz) in kind db */
  {
    const int64_t o = (i - 1) + static_cast<int64_t>(nx) * ((j - 1) + static_cast<int64_t>(ny) * (k - 1));
    forcex = forcex + rhophi_loc * ABCx[o];
    forcey = forcey + rhophi_loc * ABCy[o];
    forcez = forcez + rhophi_loc * ABCz[o];
  }
#else
  (void)ABCx;
  (void)ABCy;
  (void)ABCz;
#endif

  /* tforce: the velocity-independent part of the force (no velocity-dependent term in one component) */
  tforcex = forcex;
  tforcey = forcey;
  tforcez = forcez;

  /* first moment after streaming plus half the force per unit mass, u + F/(2 rho); Fortran
     u_loc = u_loc + 0.5_db*forcex/rhophi_loc */
  u_loc = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 2, nhfields, myblock)]);
  v_loc = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 3, nhfields, myblock)]);
  w_loc = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 4, nhfields, myblock)]);
  u_loc = u_loc + static_cast<real_t>(0.5) * forcex / rhophi_loc;
  v_loc = v_loc + static_cast<real_t>(0.5) * forcey / rhophi_loc;
  w_loc = w_loc + static_cast<real_t>(0.5) * forcez / rhophi_loc;

  hfields_s[tiled(ii, jj, kk, 2, nhfields, myblock)] = static_cast<store_t>(u_loc);
  hfields_s[tiled(ii, jj, kk, 3, nhfields, myblock)] = static_cast<store_t>(v_loc);
  hfields_s[tiled(ii, jj, kk, 4, nhfields, myblock)] = static_cast<store_t>(w_loc);

  /* forcing term of the second-order moments, a2 = a2 + (u F + F u)/(2 rho), with the updated (unrounded) velocity */
  pxx = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 5, nhfields, myblock)]);
  pyy = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 6, nhfields, myblock)]);
  pzz = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 7, nhfields, myblock)]);
  pxy = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 8, nhfields, myblock)]);
  pxz = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 9, nhfields, myblock)]);
  pyz = static_cast<real_t>(hfields_s[tiled(ii, jj, kk, 10, nhfields, myblock)]);

  pxx = pxx + forcex * u_loc / rhophi_loc;
  pyy = pyy + forcey * v_loc / rhophi_loc;
  pzz = pzz + forcez * w_loc / rhophi_loc;
  pxy = pxy + HALF * (forcey * u_loc + forcex * v_loc) / rhophi_loc;
  pxz = pxz + HALF * (forcez * u_loc + forcex * w_loc) / rhophi_loc;
  pyz = pyz + HALF * (forcez * v_loc + forcey * w_loc) / rhophi_loc;

  hfields_s[tiled(ii, jj, kk, 5, nhfields, myblock)] = static_cast<store_t>(pxx);
  hfields_s[tiled(ii, jj, kk, 6, nhfields, myblock)] = static_cast<store_t>(pyy);
  hfields_s[tiled(ii, jj, kk, 7, nhfields, myblock)] = static_cast<store_t>(pzz);
  hfields_s[tiled(ii, jj, kk, 8, nhfields, myblock)] = static_cast<store_t>(pxy);
  hfields_s[tiled(ii, jj, kk, 9, nhfields, myblock)] = static_cast<store_t>(pxz);
  hfields_s[tiled(ii, jj, kk, 10, nhfields, myblock)] = static_cast<store_t>(pyz);

  /* the total force for the fused kernel, which divides it by rho */
  forces_s[tiled(ii, jj, kk, 1, nforces, myblock)] = static_cast<store_t>(tforcex);
  forces_s[tiled(ii, jj, kk, 2, nforces, myblock)] = static_cast<store_t>(tforcey);
  forces_s[tiled(ii, jj, kk, 3, nforces, myblock)] = static_cast<store_t>(tforcez);
}
#endif /* !FUSED_MOMENTS */

/* Test of the tile ranges: every block adds one to the counter of its storage tile (blockIdx + t0) */
__global__ void moments_range_count_kernel(unsigned int *count, const int nxblock, const int nxyblock, const int t0x,
                                           const int t0y, const int t0z)
{
  if (threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) return;
  const int tx = blockIdx.x + t0x, ty = blockIdx.y + t0y, tz = blockIdx.z + t0z;
  atomicAdd(&count[tx + ty * nxblock + tz * nxyblock], 1u);
}

/* One launch of a range: the grid of blocks and the offset of its first tile */
struct Launch {
  int gx, gy, gz;
  int t0x, t0y, t0z;
};

/* The launches of a range (LBFAST_MOMENTS_ALL, _INT, _EXT) for nxb x nyb x nzb interior tiles, with the grids, offsets
   and guards of setup_cuda and of moments_LB_cuda, moments_LB_cuda_int and moments_LB_cuda_ext (lb_cuda_driver_module.f90),
   in their order: z-, z+, y-, y+, x-, x+. Returns their number (0 to 6), or -1 for an unknown range. */
static int range_launches(int range, int nxb, int nyb, int nzb, Launch out[6])
{
  int n = 0;
  if (range == LBFAST_MOMENTS_ALL) {
    out[n++] = Launch{nxb, nyb, nzb, 1, 1, 1};
  } else if (range == LBFAST_MOMENTS_INT) {
    /* ldodimGridInt: every axis with more than two tiles */
    if (nxb - 2 > 0 && nyb - 2 > 0 && nzb - 2 > 0) out[n++] = Launch{nxb - 2, nyb - 2, nzb - 2, 2, 2, 2};
  } else if (range == LBFAST_MOMENTS_EXT) {
    const bool gy = nzb - 2 > 0;                 /* ldodimGridy */
    const bool gx = nyb - 2 > 0 && nzb - 2 > 0;  /* ldodimGridx */
    /* z faces: the xy planes of tiles z = 1 and z = nzb (edges and corners included); the plus face only with two
       tiles or more along z (ldodimGridz_twice: with one tile the minus face covers it) */
    out[n++] = Launch{nxb, nyb, 1, 1, 1, 1};
    if (nzb >= 2) out[n++] = Launch{nxb, nyb, 1, 1, 1, nzb};
    /* y faces without the z faces: y = 1 and y = nyb, z = 2..nzb-1 */
    if (gy) out[n++] = Launch{nxb, 1, nzb - 2, 1, 1, 2};
    if (gy && nyb >= 2) out[n++] = Launch{nxb, 1, nzb - 2, 1, nyb, 2};
    /* x faces without the y and z faces: x = 1 and x = nxb, y and z = 2..n-1 */
    if (gx) out[n++] = Launch{1, nyb - 2, nzb - 2, 1, 2, 2};
    if (gx && nxb >= 2) out[n++] = Launch{1, nyb - 2, nzb - 2, nxb, 2, 2};
  } else {
    return -1;
  }
  return n;
}

static int fail(gpuError_t err, const char *fmt, ...)
{
  char text[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(text, sizeof(text), fmt, ap);
  va_end(ap);
  lbfast_backend_set_detail(text);
  return static_cast<int>(err);
}

static int fail_rt(gpuError_t err, const char *fmt, ...)
{
  (void)gpuGetLastError();
  char text[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(text, sizeof(text), fmt, ap);
  va_end(ap);
  lbfast_backend_set_detail(text);
  return static_cast<int>(err);
}

} /* namespace lbfast_cuda_moments */

using namespace lbfast_cuda_moments;

#if defined(FUSED_MOMENTS)
/* FUSED_MOMENTS: the fused kernel updates the moments (lbfast_fused_lb_step); the moment kernel is not part of the
   build, and the entry point refuses without touching the context */
extern "C" int lbfast_moments_lb_step(intptr_t ctx, int field_old, int field_in, int range, double fx, double fy,
                                      double fz)
{
  lbfast_backend_set_detail("");
  (void)ctx;
  (void)field_old;
  (void)field_in;
  (void)range;
  (void)fx;
  (void)fy;
  (void)fz;
  return fail(gpuErrorNotPermitted, "moment kernel: lbfast_moments_lb_step refused in a FUSED_MOMENTS build (the "
              "fused kernel updates the moments; the moment kernel belongs to the builds without FUSED_MOMENTS, "
              "MULTIHIT): nothing launched");
}
#else
/* the address of a field of the context, refused when it is not allocated */
static int field_ptr(intptr_t ctx, int field, void **p, const char *what)
{
  const int e = lbfast_field_device_address(ctx, field, p);
  if (e) return fail(static_cast<gpuError_t>(e), "moment kernel: %s: field %d of the context", what, field);
  return 0;
}

extern "C" int lbfast_moments_lb_step(intptr_t ctx, int field_old, int field_in, int range, double fx, double fy,
                                      double fz)
{
  lbfast_backend_set_detail("");
  const bool in_ok = field_in == LBFAST_FIELD_HFIELDS_FLIP || field_in == LBFAST_FIELD_HFIELDS_FLOP;
  const bool old_ok = field_old == LBFAST_FIELD_HFIELDS_FLIP || field_old == LBFAST_FIELD_HFIELDS_FLOP;
  if (!in_ok || !old_ok || field_in == field_old)
    return fail(gpuErrorInvalidValue, "moment kernel: lbfast_moments_lb_step with fields %d (old) and %d (in): the two "
                "buffers of the moments, one each", field_old, field_in);
  lbfast_ctx_desc d;
  int e = lbfast_ctx_geometry(ctx, &d);
  if (e) return e;
  void *isf = nullptr, *hin = nullptr, *hold = nullptr, *frc = nullptr, *ax = nullptr, *ay = nullptr, *az = nullptr;
  e = field_ptr(ctx, LBFAST_FIELD_ISFLUID, &isf, "isfluid");
  if (!e) e = field_ptr(ctx, field_in, &hin, "the buffer of the moments to update");
  if (!e) e = field_ptr(ctx, field_old, &hold, "the other buffer of the moments");
  if (!e) e = field_ptr(ctx, LBFAST_FIELD_FORCES, &frc, "forces");
#if defined(MULTIHIT)
  if (!e) e = field_ptr(ctx, LBFAST_FIELD_ABCX, &ax, "ABCx");
  if (!e) e = field_ptr(ctx, LBFAST_FIELD_ABCY, &ay, "ABCy");
  if (!e) e = field_ptr(ctx, LBFAST_FIELD_ABCZ, &az, "ABCz");
#endif
  if (e) return e;
  (void)hold;
  const int nxb = d.nx / TILE_DIMx, nyb = d.ny / TILE_DIMy, nzb = d.nz / TILE_DIMz;
  Launch L[6];
  const int n = range_launches(range, nxb, nyb, nzb, L);
  if (n < 0)
    return fail(gpuErrorInvalidValue, "moment kernel: range %d (LBFAST_MOMENTS_ALL %d, _INT %d, _EXT %d)", range,
                LBFAST_MOMENTS_ALL, LBFAST_MOMENTS_INT, LBFAST_MOMENTS_EXT);
  intptr_t sp = 0;
  e = lbfast_ctx_stream(ctx, &sp);
  if (e) return e;
  const gpuStream_t st = reinterpret_cast<gpuStream_t>(sp);
  /* the whole device first, as moments_LB_cuda before the launch of the CUDA Fortran kernel */
  gpuError_t err = gpuDeviceSynchronize();
  if (err != gpuSuccess) return fail_rt(err, "moment kernel: synchronization before the launches");
  const real_t rfx = static_cast<real_t>(fx), rfy = static_cast<real_t>(fy), rfz = static_cast<real_t>(fz);
  const dim3 block(TILE_DIMx, TILE_DIMy, TILE_DIMz);
  for (int q = 0; q < n; ++q) {
    const dim3 grid(L[q].gx, L[q].gy, L[q].gz);
    moments_LB_kernel<<<grid, block, 0, st>>>(static_cast<const int8_t *>(isf), static_cast<store_t *>(hin),
                                              static_cast<store_t *>(frc), static_cast<const real_t *>(ax),
                                              static_cast<const real_t *>(ay), static_cast<const real_t *>(az), rfx, rfy,
                                              rfz, d.nx, d.ny, d.nbuff, d.nxblock, d.nxblock * d.nyblock, L[q].t0x,
                                              L[q].t0y, L[q].t0z);
    err = gpuGetLastError();
    if (err != gpuSuccess)
      return fail_rt(err, "moment kernel: launch %d of range %d (grid %d x %d x %d from tile %d,%d,%d)", q + 1, range,
                     L[q].gx, L[q].gy, L[q].gz, L[q].t0x, L[q].t0y, L[q].t0z);
  }
  err = gpuDeviceSynchronize();
  return err == gpuSuccess ? 0 : fail_rt(err, "moment kernel: synchronization after the launches of range %d", range);
}
#endif /* FUSED_MOMENTS */

extern "C" int lbfast_moments_range_test(int nxb, int nyb, int nzb, unsigned int *counts)
{
  lbfast_backend_set_detail("");
  if (nxb < 1 || nyb < 1 || nzb < 1 || counts == nullptr)
    return fail(gpuErrorInvalidValue, "moment kernel: range test of %d x %d x %d tiles", nxb, nyb, nzb);
  const int nxblock = nxb + 2, nyblock = nyb + 2, nzblock = nzb + 2;
  const int64_t nblocks = static_cast<int64_t>(nxblock) * nyblock * nzblock;
  unsigned int *dc = nullptr;
  gpuError_t err = gpuMalloc(reinterpret_cast<void **>(&dc), sizeof(unsigned int) * 2 * nblocks);
  if (err != gpuSuccess) return fail_rt(err, "moment kernel: range test allocation");
  err = gpuMemset(dc, 0, sizeof(unsigned int) * 2 * nblocks);
  const dim3 block(TILE_DIMx, TILE_DIMy, TILE_DIMz);
  for (int pass = 0; pass < 2 && err == gpuSuccess; ++pass) {
    const int ranges[2][2] = {{LBFAST_MOMENTS_ALL, -1}, {LBFAST_MOMENTS_INT, LBFAST_MOMENTS_EXT}};
    for (int r = 0; r < 2 && err == gpuSuccess; ++r) {
      if (ranges[pass][r] < 0) continue;
      Launch L[6];
      const int n = range_launches(ranges[pass][r], nxb, nyb, nzb, L);
      for (int q = 0; q < n && err == gpuSuccess; ++q) {
        moments_range_count_kernel<<<dim3(L[q].gx, L[q].gy, L[q].gz), block>>>(dc + pass * nblocks, nxblock,
                                                                               nxblock * nyblock, L[q].t0x, L[q].t0y,
                                                                               L[q].t0z);
        err = gpuGetLastError();
      }
    }
  }
  if (err == gpuSuccess) err = gpuMemcpy(counts, dc, sizeof(unsigned int) * 2 * nblocks, gpuMemcpyDeviceToHost);
  const gpuError_t e2 = gpuFree(dc);
  if (err == gpuSuccess) err = e2;
  return err == gpuSuccess ? 0 : fail_rt(err, "moment kernel: range test of %d x %d x %d tiles", nxb, nyb, nzb);
}
