/* backends/cuda/lbfast_halo_cuda.cu: CUDA implementation of the halo exchange of the C interface
   (backends/lbfast_backend.h, docs/CUDA_CPP_BACKEND.md, "Halo exchange of the moments").

   The backend owns the send and receive buffers of an exchange (cudaMalloc, device memory of the
   rank's GPU, passed to a GPU-aware MPI library by the Fortran caller) and launches the packing,
   unpacking and periodic-copy kernels of backends/common/lbfast_halo_kernels.h on the stream given
   at creation: one launch per direction, in the order l = 1..26, as the OpenACC loops of
   mpi_module.f90. The functions that enqueue work return without waiting; lbfast_halo_send_ready
   and lbfast_halo_synchronize wait for the stream. Ordering with any other stream or OpenACC queue
   is left to the caller's host waits (contract in backends/lbfast_backend.h). The tables of the
   descriptor stay on the host: each launch receives the box of its direction by value.

   Optional NVTX ranges (make LBFAST_NVTX=1, CMake -DLBFAST_NVTX=ON) mark the host functions for
   Nsight Systems; without them the backend has no dependency beyond the CUDA runtime. */
#include "defines.h"
#include "backends/lbfast_backend_check.h"
#include "backends/lbfast_backend.h"
#include "backends/cuda/lbfast_ctx_cuda.h"

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef LBFAST_CUDA_CPP
#error "backends/cuda/lbfast_halo_cuda.cu is built only with LBFAST_BACKEND=cuda_cpp (macro LBFAST_CUDA_CPP)."
#endif

#ifdef LBFAST_NVTX
#include <nvtx3/nvToolsExt.h>
#define LBFAST_RANGE_PUSH(name) nvtxRangePushA(name)
#define LBFAST_RANGE_POP() nvtxRangePop()
#else
#define LBFAST_RANGE_PUSH(name) ((void)0)
#define LBFAST_RANGE_POP() ((void)0)
#endif

namespace lbfast_cuda_halo {

typedef float store_t;
constexpr int TILE_DIMx = GPUTILEX;
constexpr int TILE_DIMy = GPUTILEY;
constexpr int TILE_DIMz = GPUTILEZ;
constexpr int TILEVOL = TILE_DIMx * TILE_DIMy * TILE_DIMz;

#include "backends/common/lbfast_halo_kernels.h"
#include "backends/common/lbfast_halo_desc_check.h"

/* threads per block of every halo kernel (a multiple of 32 and of 64) */
constexpr int kThreads = 256;

/* State of one exchange; allocated with calloc (no C++ runtime library is linked: the executable
   is linked by nvfortran), so every member starts at zero */
struct Halo {
  lbfast_halo_desc d;
  cudaStream_t stream;
  store_t *send;
  store_t *recv;
  unsigned long long *count; /* tests only */
  const void *seen[2];
  intptr_t ctx; /* the context the exchange was created from (lbfast_halo_create_in), or 0 */
};

/* detail of the last failure, given by lbfast_backend_status_text */
static char last_detail[512] = "";

static int fail(cudaError_t err, const char *fmt, ...)
{
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(last_detail, sizeof(last_detail), fmt, ap);
  va_end(ap);
  return static_cast<int>(err);
}

/* Every function of a handle but lbfast_halo_destroy refuses a null handle */
static int null_handle(const char *what)
{
  return fail(cudaErrorInvalidResourceHandle, "halo exchange: %s with a null handle (no successful "
              "lbfast_halo_create, or after lbfast_halo_destroy)", what);
}

static HaloBox box_of(const int b[6])
{
  HaloBox h;
  h.imin = b[0];
  h.imax = b[1];
  h.jmin = b[2];
  h.jmax = b[3];
  h.kmin = b[4];
  h.kmax = b[5];
  return h;
}

static unsigned int blocks_for(int64_t n)
{
  int64_t g = (n + kThreads - 1) / kThreads;
  if (g < 1) g = 1;
  if (g > 65535) g = 65535; /* the kernels loop over the remaining nodes */
  return static_cast<unsigned int>(g);
}

/* The field must be device memory of the rank's GPU; a handle accepts the two buffers of the double
   buffering. Checked once per address. */
static int check_field(Halo *h, const void *p)
{
  if (p != nullptr && (p == h->seen[0] || p == h->seen[1])) return 0;
  const int slot = h->seen[0] == nullptr ? 0 : (h->seen[1] == nullptr ? 1 : -1);
  if (slot < 0)
    return fail(cudaErrorInvalidValue, "halo exchange: field address %p is a third one (the handle accepts "
                "the two buffers of the double buffering)", p);
  cudaPointerAttributes attr;
  const cudaError_t err = cudaPointerGetAttributes(&attr, p);
  if (err != cudaSuccess) {
    (void)cudaGetLastError(); /* reported by the status: not again by a later launch check */
    return fail(err, "halo exchange: cudaPointerGetAttributes of field %p", p);
  }
  if (attr.type != cudaMemoryTypeDevice || attr.device != h->d.device)
    return fail(cudaErrorInvalidDevicePointer, "halo exchange: field %p is not device memory of GPU %d "
                "(memory type %d, device %d)", p, h->d.device, static_cast<int>(attr.type), attr.device);
  h->seen[slot] = p;
  return 0;
}

static int launch_error(const char *what, int l)
{
  const cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return 0;
  return fail(err, "halo exchange: launch of the %s kernel of direction %d", what, l);
}

} /* namespace lbfast_cuda_halo */

using namespace lbfast_cuda_halo;

extern "C" void lbfast_backend_set_detail(const char *text)
{
  snprintf(last_detail, sizeof(last_detail), "%s", text ? text : "");
}

extern "C" int lbfast_backend_status_text(int status, char *text, int length)
{
  char buf[800];
  const bool detail = status != 0 && last_detail[0] != '\0';
  snprintf(buf, sizeof(buf), "%s (status %d)%s%s", cudaGetErrorString(static_cast<cudaError_t>(status)),
           status, detail ? ": " : "", detail ? last_detail : "");
  const int n = static_cast<int>(strlen(buf));
  for (int q = 0; q < length; ++q) text[q] = q < n ? buf[q] : ' ';
  return 0;
}

extern "C" int lbfast_halo_create(const lbfast_halo_desc *desc, intptr_t stream, intptr_t *handle)
{
  last_detail[0] = '\0';
  /* the handle is 0 after every failure, a refusal of the arguments included */
  if (handle != nullptr) *handle = 0;
  if (desc == nullptr || handle == nullptr)
    return fail(cudaErrorInvalidValue, "halo exchange: lbfast_halo_create needs a descriptor and a handle");
  char msg[400];
  const int tile[3] = {TILE_DIMx, TILE_DIMy, TILE_DIMz};
  if (!lbfast_halo_check_desc(desc, tile, static_cast<int>(sizeof(store_t)), msg, sizeof(msg)))
    return fail(cudaErrorInvalidValue, "halo descriptor: %s", msg);
  int dev = -1;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return fail(err, "halo exchange: cudaGetDevice");
  if (dev != desc->device)
    return fail(cudaErrorInvalidDevice, "halo exchange: the current GPU is %d, the rank uses GPU %d", dev,
                desc->device);
  Halo *h = static_cast<Halo *>(calloc(1, sizeof(Halo)));
  if (h == nullptr) return fail(cudaErrorMemoryAllocation, "halo exchange: host allocation of the handle");
  h->d = *desc;
  h->stream = reinterpret_cast<cudaStream_t>(stream);
  /* Each allocation goes through a local pointer and is stored only when it succeeds, so that the
     release below frees exactly what was allocated, whatever cudaMalloc leaves in its argument on
     failure (the members start at zero) */
  void *p = nullptr;
  if (desc->send_count > 0) {
    err = cudaMalloc(&p, sizeof(store_t) * desc->send_count);
    if (err == cudaSuccess) h->send = static_cast<store_t *>(p);
  }
  if (err == cudaSuccess && desc->recv_count > 0) {
    p = nullptr;
    err = cudaMalloc(&p, sizeof(store_t) * desc->recv_count);
    if (err == cudaSuccess) h->recv = static_cast<store_t *>(p);
  }
  if (err == cudaSuccess) {
    p = nullptr;
    err = cudaMalloc(&p, sizeof(unsigned long long));
    if (err == cudaSuccess) h->count = static_cast<unsigned long long *>(p);
  }
  if (err == cudaSuccess && h->send) err = cudaMemsetAsync(h->send, 0, sizeof(store_t) * desc->send_count, h->stream);
  if (err == cudaSuccess && h->recv) err = cudaMemsetAsync(h->recv, 0, sizeof(store_t) * desc->recv_count, h->stream);
  if (err == cudaSuccess) err = cudaStreamSynchronize(h->stream);
  if (err != cudaSuccess) {
    /* partial initialization: free what was allocated and the handle, and clear the error of the
       failed call, which the status reports, so that a later cudaGetLastError does not return it */
    (void)cudaGetLastError();
    cudaFree(h->send);
    cudaFree(h->recv);
    cudaFree(h->count);
    free(h);
    return fail(err, "halo exchange: allocation of the buffers (%lld + %lld elements)",
                static_cast<long long>(desc->send_count), static_cast<long long>(desc->recv_count));
  }
  *handle = reinterpret_cast<intptr_t>(h);
  return 0;
}

extern "C" int lbfast_halo_buffer_location(intptr_t handle, int *location)
{
  *location = 0;
  if (handle == 0) return null_handle("lbfast_halo_buffer_location");
  *location = 1;
  return 0;
}

extern "C" int lbfast_halo_segment(intptr_t handle, int which, int l, void **address, int64_t *count)
{
  const Halo *h = reinterpret_cast<const Halo *>(handle);
  *address = nullptr;
  *count = 0;
  if (h == nullptr) return null_handle("lbfast_halo_segment");
  if (l < 1 || l > LBFAST_HALO_NDIR || (which != 0 && which != 1))
    return fail(cudaErrorInvalidValue, "halo exchange: segment %d of buffer %d does not exist", l, which);
  const int m = l - 1;
  const bool present = which == 0 ? h->d.send[m] != 0 : h->d.recv[m] != 0;
  if (!present) return 0;
  const int *b = which == 0 ? h->d.send_box[m] : h->d.recv_box[m];
  *count = lbfast_halo_box_nodes(b) * h->d.ncomp;
  *address = which == 0 ? static_cast<void *>(h->send + h->d.send_offset[m])
                        : static_cast<void *>(h->recv + h->d.recv_offset[m]);
  return 0;
}

extern "C" int lbfast_halo_pack(intptr_t handle, const void *field)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return null_handle("lbfast_halo_pack");
  int err = check_field(h, field);
  if (err) return err;
  LBFAST_RANGE_PUSH("lbfast_halo_pack");
  const int nxyblock = h->d.nxblock * h->d.nyblock;
  for (int l = 1; l <= LBFAST_HALO_NDIR && !err; ++l) {
    const int m = l - 1;
    if (!h->d.send[m]) continue;
    const HaloBox b = box_of(h->d.send_box[m]);
    halo_pack_kernel<<<blocks_for(lbfast_halo_box_nodes(h->d.send_box[m])), kThreads, 0, h->stream>>>(
        static_cast<const store_t *>(field), h->send, h->d.send_offset[m], b, h->d.ncomp, h->d.nxblock, nxyblock);
    err = launch_error("pack", l);
  }
  LBFAST_RANGE_POP();
  return err;
}

extern "C" int lbfast_halo_send_ready(intptr_t handle)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return null_handle("lbfast_halo_send_ready");
  LBFAST_RANGE_PUSH("lbfast_halo_send_ready");
  const cudaError_t err = cudaStreamSynchronize(h->stream);
  LBFAST_RANGE_POP();
  return err == cudaSuccess ? 0 : fail(err, "halo exchange: completion of the packing");
}

extern "C" int lbfast_halo_periodic(intptr_t handle, void *field)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return null_handle("lbfast_halo_periodic");
  int err = check_field(h, field);
  if (err) return err;
  LBFAST_RANGE_PUSH("lbfast_halo_periodic");
  const int nxyblock = h->d.nxblock * h->d.nyblock;
  for (int l = 1; l <= LBFAST_HALO_NDIR && !err; ++l) {
    const int m = l - 1;
    if (!h->d.periodic[m]) continue;
    const HaloBox b = box_of(h->d.recv_box[m]);
    halo_periodic_kernel<<<blocks_for(lbfast_halo_box_nodes(h->d.recv_box[m])), kThreads, 0, h->stream>>>(
        static_cast<store_t *>(field), b, h->d.wrap[m][0], h->d.wrap[m][1], h->d.wrap[m][2], h->d.nx, h->d.ny,
        h->d.nz, h->d.ncomp, h->d.nxblock, nxyblock);
    err = launch_error("periodic copy", l);
  }
  LBFAST_RANGE_POP();
  return err;
}

extern "C" int lbfast_halo_unpack(intptr_t handle, void *field)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return null_handle("lbfast_halo_unpack");
  int err = check_field(h, field);
  if (err) return err;
  LBFAST_RANGE_PUSH("lbfast_halo_unpack");
  const int nxyblock = h->d.nxblock * h->d.nyblock;
  for (int l = 1; l <= LBFAST_HALO_NDIR && !err; ++l) {
    const int m = l - 1;
    if (!h->d.recv[m]) continue;
    const HaloBox b = box_of(h->d.recv_box[m]);
    halo_unpack_kernel<<<blocks_for(lbfast_halo_box_nodes(h->d.recv_box[m])), kThreads, 0, h->stream>>>(
        static_cast<store_t *>(field), h->recv, h->d.recv_offset[m], b, h->d.ncomp, h->d.nxblock, nxyblock);
    err = launch_error("unpack", l);
  }
  LBFAST_RANGE_POP();
  return err;
}

extern "C" int lbfast_halo_synchronize(intptr_t handle)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return null_handle("lbfast_halo_synchronize");
  LBFAST_RANGE_PUSH("lbfast_halo_synchronize");
  const cudaError_t err = cudaStreamSynchronize(h->stream);
  LBFAST_RANGE_POP();
  return err == cudaSuccess ? 0 : fail(err, "halo exchange: completion of the enqueued work");
}

extern "C" int lbfast_halo_destroy(intptr_t handle)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return 0;
  cudaError_t err = cudaStreamSynchronize(h->stream);
  const cudaError_t e1 = cudaFree(h->send), e2 = cudaFree(h->recv), e3 = cudaFree(h->count);
  if (err == cudaSuccess) err = e1 != cudaSuccess ? e1 : (e2 != cudaSuccess ? e2 : e3);
  const intptr_t ctx = h->ctx;
  free(h);
  /* deregistered from its context only once its work is complete and its buffers are freed */
  if (ctx != 0) {
    const int e4 = lbfast_ctx_attach(ctx, -1);
    if (err == cudaSuccess && e4 != 0) return e4;
  }
  return err == cudaSuccess ? 0 : fail(err, "halo exchange: release of the buffers");
}

/* Tests only: poison (count == nullptr) or count a region */
static int probe_region(Halo *h, void *field, int region, int32_t bits, unsigned long long *count)
{
  cudaError_t err = cudaSuccess;
  if (region >= 1 && region <= 3) {
    const int e = check_field(h, field);
    if (e) return e;
    const int64_t nnodes = static_cast<int64_t>(h->d.nxblock) * h->d.nyblock * h->d.nzblock * TILEVOL;
    halo_probe_field_kernel<<<blocks_for(nnodes), kThreads, 0, h->stream>>>(
        static_cast<store_t *>(field), region, bits, h->d.ncomp, h->d.nx, h->d.ny, h->d.nz, h->d.nxblock,
        h->d.nyblock, nnodes, count);
  } else if (region == 4 || region == 5) {
    store_t *buf = region == 4 ? h->recv : h->send;
    const int64_t n = region == 4 ? h->d.recv_count : h->d.send_count;
    if (buf != nullptr && n > 0)
      halo_probe_buffer_kernel<<<blocks_for(n), kThreads, 0, h->stream>>>(buf, n, bits, count);
  } else {
    return fail(cudaErrorInvalidValue, "halo exchange: probe region %d does not exist", region);
  }
  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaStreamSynchronize(h->stream);
  return err == cudaSuccess ? 0 : fail(err, "halo exchange: probe kernel of region %d", region);
}

extern "C" int lbfast_halo_poison(intptr_t handle, void *field, int region, int32_t bits)
{
  if (handle == 0) return null_handle("lbfast_halo_poison");
  return probe_region(reinterpret_cast<Halo *>(handle), field, region, bits, nullptr);
}

extern "C" int lbfast_halo_count(intptr_t handle, const void *field, int region, int32_t bits, int64_t *count)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  *count = 0;
  if (h == nullptr) return null_handle("lbfast_halo_count");
  cudaError_t err = cudaMemsetAsync(h->count, 0, sizeof(unsigned long long), h->stream);
  if (err != cudaSuccess) return fail(err, "halo exchange: reset of the probe counter");
  const int e = probe_region(h, const_cast<void *>(field), region, bits, h->count);
  if (e) return e;
  unsigned long long c = 0;
  err = cudaMemcpy(&c, h->count, sizeof(c), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) return fail(err, "halo exchange: copy of the probe counter");
  *count = static_cast<int64_t>(c);
  return 0;
}

/* ---------------------------------------------------------------- exchanges created from a context */

extern "C" int lbfast_halo_create_in(intptr_t ctx, const lbfast_halo_desc *desc, intptr_t *handle)
{
  if (handle != nullptr) *handle = 0;
  if (ctx == 0) {
    last_detail[0] = '\0';
    return fail(cudaErrorInvalidResourceHandle, "halo exchange: lbfast_halo_create_in with a null context");
  }
  intptr_t stream = 0;
  int e = lbfast_ctx_stream(ctx, &stream);
  if (e) return e;
  e = lbfast_halo_create(desc, stream, handle);
  if (e) return e;
  e = lbfast_ctx_attach(ctx, 1);
  if (e) {
    lbfast_halo_destroy(*handle);
    *handle = 0;
    return e;
  }
  reinterpret_cast<Halo *>(*handle)->ctx = ctx;
  return 0;
}

/* device address of a buffer of the moments of the context of the exchange */
static int moments_of(Halo *h, int field, void **p, const char *what)
{
  *p = nullptr;
  if (h == nullptr) return null_handle(what);
  if (h->ctx == 0)
    return fail(cudaErrorInvalidValue, "halo exchange: %s on an exchange created without a context", what);
  if (field != LBFAST_FIELD_HFIELDS_FLIP && field != LBFAST_FIELD_HFIELDS_FLOP)
    return fail(cudaErrorInvalidValue, "halo exchange: %s of field %d, which is not a buffer of the moments", what,
                field);
  return lbfast_field_device_address(h->ctx, field, p);
}

extern "C" int lbfast_halo_pack_field(intptr_t handle, int field)
{
  void *p = nullptr;
  const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_pack_field");
  return e ? e : lbfast_halo_pack(handle, p);
}

extern "C" int lbfast_halo_periodic_field(intptr_t handle, int field)
{
  void *p = nullptr;
  const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_periodic_field");
  return e ? e : lbfast_halo_periodic(handle, p);
}

extern "C" int lbfast_halo_unpack_field(intptr_t handle, int field)
{
  void *p = nullptr;
  const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_unpack_field");
  return e ? e : lbfast_halo_unpack(handle, p);
}

extern "C" int lbfast_halo_poison_field(intptr_t handle, int field, int region, int32_t bits)
{
  void *p = nullptr;
  if (region >= 1 && region <= 3) {
    const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_poison_field");
    if (e) return e;
  }
  return lbfast_halo_poison(handle, p, region, bits);
}

extern "C" int lbfast_halo_count_field(intptr_t handle, int field, int region, int32_t bits, int64_t *count)
{
  void *p = nullptr;
  *count = 0;
  if (region >= 1 && region <= 3) {
    const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_count_field");
    if (e) return e;
  }
  return lbfast_halo_count(handle, p, region, bits, count);
}
