/* backends/common/lbfast_fields_kernels.h: kernels of the device fields of a context
   (backends/lbfast_backend.h, "Context and device fields"), shared by the backends. Written in the
   subset of CUDA C++ that HIP accepts unchanged: no shared memory, no warp-level operation, blocks
   of any size, grid-stride loops with 64-bit indices, atomicAdd on unsigned long long. It includes
   no header: the including file provides int8_t, int64_t, TILE_DIMx, TILE_DIMy, TILE_DIMz, TILEVOL
   and the qualifiers __global__, __device__, __forceinline__. */

/* Offset of field(ii,jj,kk,c,b) in a Fortran array field(TILE_DIMx,TILE_DIMy,TILE_DIMz,ncomp,
   nblocks), every index from 1 (the function tiled of the fused kernel) */
__device__ __forceinline__ int64_t fields_tiled(int ii, int jj, int kk, int c, int ncomp, int b)
{
  return static_cast<int64_t>(b - 1) * static_cast<int64_t>(TILEVOL) * ncomp +
         (ii - 1) + static_cast<int64_t>(TILE_DIMx) *
         ((jj - 1) + static_cast<int64_t>(TILE_DIMy) * ((kk - 1) + static_cast<int64_t>(TILE_DIMz) * (c - 1)));
}

/* Offset of isfluid(i,j,k) in isfluid(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) */
__device__ __forceinline__ int64_t fields_isf_offset(int i, int j, int k, int nx, int ny, int nbuff)
{
  const int64_t ex = nx + 2 * nbuff, ey = ny + 2 * nbuff;
  return (i - 1 + nbuff) + ex * ((j - 1 + nbuff) + ey * static_cast<int64_t>(k - 1 + nbuff));
}

/* Codes of the layout probe (backends/lbfast_backend.h) */
__device__ __forceinline__ int64_t fields_m23(int64_t x)
{
  const int64_t m = x % 8388608;
  return m < 0 ? m + 8388608 : m;
}

__device__ __forceinline__ unsigned int fields_code_tiled(int field, int ii, int jj, int kk, int c, int b)
{
  return static_cast<unsigned int>((64 + field) * 8388608LL +
                                   fields_m23(ii + 37LL * jj + 1369LL * kk + 50653LL * c + 1874161LL * b));
}

__device__ __forceinline__ int8_t fields_code_isf(int i, int j, int k, int nbuff)
{
  return static_cast<int8_t>(((i + nbuff) + 3 * (j + nbuff) + 7 * (k + nbuff)) % 200 - 100);
}

__device__ __forceinline__ unsigned int fields_code_rho(int i, int j, int k)
{
  return static_cast<unsigned int>(69LL * 8388608LL + fields_m23(i + 37LL * j + 1369LL * k));
}

__device__ __forceinline__ unsigned int fields_code_vel(int c, int i, int j, int k)
{
  return static_cast<unsigned int>(70LL * 8388608LL + fields_m23(c + 37LL * i + 1369LL * j + 50653LL * k));
}

/* Every element of p set to v */
template <typename T>
__global__ void fields_fill_kernel(T *p, int64_t n, T v)
{
  for (int64_t o = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; o < n;
       o += static_cast<int64_t>(gridDim.x) * blockDim.x)
    p[o] = v;
}

/* Elements of p equal to v, added to *count */
template <typename T>
__global__ void fields_count_kernel(const T *p, int64_t n, T v, unsigned long long *count)
{
  unsigned long long c = 0;
  for (int64_t o = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; o < n;
       o += static_cast<int64_t>(gridDim.x) * blockDim.x)
    if (p[o] == v) ++c;
  if (c) atomicAdd(count, c);
}

/* Layout probe of a tiled field (1, 2, 4): the element tuples are enumerated with the block index
   fastest, the element is read through fields_tiled and compared with its code */
__global__ void fields_check_tiled_kernel(const unsigned int *p, int field, int ncomp, int nblocks,
                                          unsigned long long *bad)
{
  const int64_t n = static_cast<int64_t>(TILEVOL) * ncomp * nblocks;
  unsigned long long c = 0;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t r = t;
    const int b = static_cast<int>(r % nblocks) + 1;
    r /= nblocks;
    const int cc = static_cast<int>(r % ncomp) + 1;
    r /= ncomp;
    const int kk = static_cast<int>(r % TILE_DIMz) + 1;
    r /= TILE_DIMz;
    const int jj = static_cast<int>(r % TILE_DIMy) + 1;
    const int ii = static_cast<int>(r / TILE_DIMy) + 1;
    if (p[fields_tiled(ii, jj, kk, cc, ncomp, b)] != fields_code_tiled(field, ii, jj, kk, cc, b)) ++c;
  }
  if (c) atomicAdd(bad, c);
}

/* Layout probe of isfluid: nodes enumerated with k fastest, read through fields_isf_offset */
__global__ void fields_check_isf_kernel(const int8_t *p, int nx, int ny, int nz, int nbuff,
                                        unsigned long long *bad)
{
  const int64_t ex = nx + 2 * nbuff, ey = ny + 2 * nbuff, ez = nz + 2 * nbuff;
  const int64_t n = ex * ey * ez;
  unsigned long long c = 0;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int k = static_cast<int>(t % ez) + 1 - nbuff;
    const int j = static_cast<int>((t / ez) % ey) + 1 - nbuff;
    const int i = static_cast<int>(t / (ez * ey)) + 1 - nbuff;
    if (p[fields_isf_offset(i, j, k, nx, ny, nbuff)] != fields_code_isf(i, j, k, nbuff)) ++c;
  }
  if (c) atomicAdd(bad, c);
}

/* Layout probe of the output arrays: rhoprint(i,j,k) (ncomp 1) or velprint(c,i,j,k) (ncomp 3) */
__global__ void fields_check_print_kernel(const unsigned int *p, int ncomp, int nxs, int nys, int nzs,
                                          unsigned long long *bad)
{
  const int64_t n = static_cast<int64_t>(nxs) * nys * nzs * ncomp;
  unsigned long long c = 0;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int k = static_cast<int>(t % nzs) + 1;
    const int j = static_cast<int>((t / nzs) % nys) + 1;
    const int i = static_cast<int>((t / (static_cast<int64_t>(nzs) * nys)) % nxs) + 1;
    const int cc = static_cast<int>(t / (static_cast<int64_t>(nzs) * nys * nxs)) + 1;
    const int64_t o = (i - 1) + static_cast<int64_t>(nxs) * ((j - 1) + static_cast<int64_t>(nys) * (k - 1));
    if (ncomp == 1) {
      if (p[o] != fields_code_rho(i, j, k)) ++c;
    } else if (p[(cc - 1) + 3 * o] != fields_code_vel(cc, i, j, k)) {
      ++c;
    }
  }
  if (c) atomicAdd(bad, c);
}

/* The output arrays from one buffer of the moments (copy_print of print_module.f90 for the
   one-component flows of FUSED_MOMENTS): for every node (i,j,k) of the output grid, the subdomain
   node (ii,jj,kk) = (i,j,k)*stepskip, in tile myblock at the local indices (iii,jjj,kkk);
     rhoprint(i,j,k)   = h(iii,jjj,kkk,1,myblock)
     velprint(c,i,j,k) = h(iii,jjj,kkk,1+c,myblock) + 0.5*f_c/1, at the fluid nodes when update is
                         nonzero (the velocity after the moment update of moments_LB_kernel, which
                         the fused kernel applies when it reads the node), else h(iii,jjj,kkk,1+c)
   in single precision, with the operations of the Fortran expression in its order, each rounded
   (no contraction into a fused multiply-add). */
__device__ __forceinline__ float fields_vel_update(float h, float f)
{
  return __fadd_rn(h, __fdiv_rn(__fmul_rn(0.5f, f), 1.0f));
}

__global__ void fields_print_kernel(const float *h, const int8_t *isf, float *rho, float *vel, int nxs, int nys,
                                    int nzs, int stepskip, int nx, int ny, int nbuff, int nxblock, int nxyblock,
                                    int update, float fx, float fy, float fz)
{
  const int64_t n = static_cast<int64_t>(nxs) * nys * nzs;
  for (int64_t o = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; o < n;
       o += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int i = static_cast<int>(o % nxs) + 1;
    const int j = static_cast<int>((o / nxs) % nys) + 1;
    const int k = static_cast<int>(o / (static_cast<int64_t>(nxs) * nys)) + 1;
    const int ii = i * stepskip, jj = j * stepskip, kk = k * stepskip;
    const int xblock = (ii + 2 * TILE_DIMx - 1) / TILE_DIMx;
    const int yblock = (jj + 2 * TILE_DIMy - 1) / TILE_DIMy;
    const int zblock = (kk + 2 * TILE_DIMz - 1) / TILE_DIMz;
    const int myblock = (xblock - 1) + (yblock - 1) * nxblock + (zblock - 1) * nxyblock + 1;
    const int iii = ii - xblock * TILE_DIMx + 2 * TILE_DIMx;
    const int jjj = jj - yblock * TILE_DIMy + 2 * TILE_DIMy;
    const int kkk = kk - zblock * TILE_DIMz + 2 * TILE_DIMz;
    rho[o] = h[fields_tiled(iii, jjj, kkk, 1, 10, myblock)];
    const float u = h[fields_tiled(iii, jjj, kkk, 2, 10, myblock)];
    const float v = h[fields_tiled(iii, jjj, kkk, 3, 10, myblock)];
    const float w = h[fields_tiled(iii, jjj, kkk, 4, 10, myblock)];
    const int flag = isf[fields_isf_offset(ii, jj, kk, nx, ny, nbuff)];
    if (update && (flag == 1 || flag == -1)) {
      vel[3 * o] = fields_vel_update(u, fx);
      vel[3 * o + 1] = fields_vel_update(v, fy);
      vel[3 * o + 2] = fields_vel_update(w, fz);
    } else {
      vel[3 * o] = u;
      vel[3 * o + 1] = v;
      vel[3 * o + 2] = w;
    }
  }
}
