/* backends/common/lbfast_halo_kernels.h: device code of the halo exchange of a tiled field set
   (backends/lbfast_backend.h, docs/CUDA_CPP_BACKEND.md).

   Written in the subset of CUDA C++ that HIP accepts unchanged (__global__, __device__,
   __forceinline__, blockIdx/blockDim/threadIdx/gridDim, atomicAdd on unsigned long long;
   no shared memory, no warp-level operations, no assumption on the
   warp or wavefront width), so that a HIP backend can include it as it is. It includes no header:
   the including file provides <stdint.h> and <stddef.h> and defines, before including it, the
   integer constants TILE_DIMx, TILE_DIMy, TILE_DIMz, TILEVOL (their product), the storage type
   store_t (float or double) and the unsigned integer W of its width, through which the test kernels
   read and write bit patterns (no conversion of a value).

   Index conventions (those of the Fortran code, see backends/lbfast_backend.h): a field is the
   Fortran array field(TILE_DIMx,TILE_DIMy,TILE_DIMz,ncomp,nblocks); the subdomain node (i,j,k),
   1 <= i <= nx in the interior, lies in the array block myblock (from 1) of
   xblock = (i+2*TILE_DIMx-1)/TILE_DIMx, at the local index ii = i-xblock*TILE_DIMx+2*TILE_DIMx, and
   likewise along y and z. The kernels are copies: no arithmetic is done on the values. */

/* Box of nodes imin..imax, jmin..jmax, kmin..kmax (local node indices) */
struct HaloBox {
  int imin, imax, jmin, jmax, kmin, kmax;
};

/* Element of component c (from 0) of node (i,j,k), i >= 1-TILE_DIMx (halo tiles included) */
__device__ __forceinline__ size_t halo_tiled(int i, int j, int k, int c, int ncomp, int nxblock,
                                             int nxyblock)
{
  const int xblock = (i + 2 * TILE_DIMx - 1) / TILE_DIMx;
  const int yblock = (j + 2 * TILE_DIMy - 1) / TILE_DIMy;
  const int zblock = (k + 2 * TILE_DIMz - 1) / TILE_DIMz;
  const size_t myblock0 = static_cast<size_t>((xblock - 1) + (yblock - 1) * nxblock + (zblock - 1) * nxyblock);
  const int ii = i - xblock * TILE_DIMx + 2 * TILE_DIMx;
  const int jj = j - yblock * TILE_DIMy + 2 * TILE_DIMy;
  const int kk = k - zblock * TILE_DIMz + 2 * TILE_DIMz;
  return myblock0 * static_cast<size_t>(TILEVOL * ncomp) + static_cast<size_t>(c) * TILEVOL +
         static_cast<size_t>((ii - 1) + TILE_DIMx * ((jj - 1) + TILE_DIMy * (kk - 1)));
}

/* Node t (from 0) of a box, i fastest */
__device__ __forceinline__ void halo_box_node(const HaloBox &b, int64_t t, int &i, int &j, int &k)
{
  const int64_t m1 = b.imax - b.imin + 1, m2 = b.jmax - b.jmin + 1;
  i = b.imin + static_cast<int>(t % m1);
  j = b.jmin + static_cast<int>((t / m1) % m2);
  k = b.kmin + static_cast<int>(t / (m1 * m2));
}

__device__ __forceinline__ int64_t halo_box_nodes(const HaloBox &b)
{
  return static_cast<int64_t>(b.imax - b.imin + 1) * (b.jmax - b.jmin + 1) * (b.kmax - b.kmin + 1);
}

/* Packing of one direction (Fortran: packaging_hfields_buffmpi): buffer element
   offset + t + c*n holds component c of node t of the send box, n the nodes of the box. */
__global__ void halo_pack_kernel(const store_t *__restrict__ field, store_t *__restrict__ buf,
                                 int64_t offset, HaloBox b, int ncomp, int nxblock, int nxyblock)
{
  const int64_t n = halo_box_nodes(b);
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int i, j, k;
    halo_box_node(b, t, i, j, k);
    const size_t f0 = halo_tiled(i, j, k, 0, ncomp, nxblock, nxyblock);
    for (int c = 0; c < ncomp; ++c) buf[offset + t + c * n] = field[f0 + static_cast<size_t>(c) * TILEVOL];
  }
}

/* Unpacking of one direction (Fortran: depackaging_hfields_buffmpi), the inverse copy */
__global__ void halo_unpack_kernel(store_t *__restrict__ field, const store_t *__restrict__ buf,
                                   int64_t offset, HaloBox b, int ncomp, int nxblock, int nxyblock)
{
  const int64_t n = halo_box_nodes(b);
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int i, j, k;
    halo_box_node(b, t, i, j, k);
    const size_t f0 = halo_tiled(i, j, k, 0, ncomp, nxblock, nxyblock);
    for (int c = 0; c < ncomp; ++c) field[f0 + static_cast<size_t>(c) * TILEVOL] = buf[offset + t + c * n];
  }
}

/* Periodic copy of one direction (Fortran: exchange_hfields_intpbc): every node of the receive
   box takes the components of its periodic image, oi = mod(i+nx-1,nx)+1 along the wrapped axes.
   The images are interior nodes and the box is halo, so sources and destinations never overlap. */
__global__ void halo_periodic_kernel(store_t *field, HaloBox b, int wx, int wy, int wz, int nx,
                                     int ny, int nz, int ncomp, int nxblock, int nxyblock)
{
  const int64_t n = halo_box_nodes(b);
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int i, j, k;
    halo_box_node(b, t, i, j, k);
    const int oi = wx ? (i + nx - 1) % nx + 1 : i;
    const int oj = wy ? (j + ny - 1) % ny + 1 : j;
    const int ok = wz ? (k + nz - 1) % nz + 1 : k;
    const size_t dst = halo_tiled(i, j, k, 0, ncomp, nxblock, nxyblock);
    const size_t src = halo_tiled(oi, oj, ok, 0, ncomp, nxblock, nxyblock);
    for (int c = 0; c < ncomp; ++c)
      field[dst + static_cast<size_t>(c) * TILEVOL] = field[src + static_cast<size_t>(c) * TILEVOL];
  }
}

/* ------------------------------------------------------------------------------ tests only */

/* Region of node (i,j,k): 0 interior, 1 first halo layer without its corners, 2 corner of the
   first halo layer, 3 halo-tile node beyond the first layer */
__device__ __forceinline__ int halo_region_of(int i, int j, int k, int nx, int ny, int nz)
{
  if (i < 0 || i > nx + 1 || j < 0 || j > ny + 1 || k < 0 || k > nz + 1) return 3;
  const int out = (i < 1 || i > nx) + (j < 1 || j > ny) + (k < 1 || k > nz);
  return out == 0 ? 0 : (out == 3 ? 2 : 1);
}

/* Over every node of the array (nnodes = nblocks*TILEVOL): for the nodes of region (1: first halo
   layer with its corners, 2: its corners, 3: beyond it), write bits into every component
   (count == 0) or count the components that hold bits (count != 0). The field is passed as words W of
   the width of its elements (the explicit cast of its address by the caller). */
template <typename W>
__global__ void halo_probe_field_kernel(W *field, int region, W bits, int ncomp, int nx,
                                        int ny, int nz, int nxblock, int nyblock, int64_t nnodes,
                                        unsigned long long *count)
{
  unsigned long long found = 0;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < nnodes;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t blk = t / TILEVOL;
    const int loc = static_cast<int>(t % TILEVOL);
    const int ii = loc % TILE_DIMx + 1, jj = (loc / TILE_DIMx) % TILE_DIMy + 1,
              kk = loc / (TILE_DIMx * TILE_DIMy) + 1;
    const int bx = static_cast<int>(blk % nxblock), by = static_cast<int>((blk / nxblock) % nyblock),
              bz = static_cast<int>(blk / (static_cast<int64_t>(nxblock) * nyblock));
    const int i = ii + (bx - 1) * TILE_DIMx, j = jj + (by - 1) * TILE_DIMy, k = kk + (bz - 1) * TILE_DIMz;
    const int r = halo_region_of(i, j, k, nx, ny, nz);
    const bool selected = (region == 1 && (r == 1 || r == 2)) || (region == 2 && r == 2) ||
                          (region == 3 && r == 3);
    if (!selected) continue;
    const size_t base = static_cast<size_t>(blk) * static_cast<size_t>(TILEVOL * ncomp) + loc;
    for (int c = 0; c < ncomp; ++c) {
      const size_t e = base + static_cast<size_t>(c) * TILEVOL;
      if (count) {
        if (field[e] == bits) ++found;
      } else {
        field[e] = bits;
      }
    }
  }
  if (count && found) atomicAdd(count, found);
}

/* Same on a buffer of n elements */
template <typename W>
__global__ void halo_probe_buffer_kernel(W *buf, int64_t n, W bits, unsigned long long *count)
{
  unsigned long long found = 0;
  for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (count) {
      if (buf[t] == bits) ++found;
    } else {
      buf[t] = bits;
    }
  }
  if (count && found) atomicAdd(count, found);
}
