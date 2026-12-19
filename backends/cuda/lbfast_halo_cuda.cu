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

#include "backends/common/lbfast_precision.h"
#include "backends/common/lbfast_gpu_runtime.h"
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(LBFAST_CUDA_CPP) && !defined(LBFAST_HIP_CPP)
#error "backends/cuda/lbfast_halo_cuda.cu is built only with LBFAST_BACKEND=cuda_cpp or hip_cpp (macro LBFAST_CUDA_CPP or LBFAST_HIP_CPP)."
#endif

#if defined(LBFAST_NVTX) && defined(LBFAST_HIP_CPP)
#error "LBFAST_NVTX (NVTX ranges) is a CUDA option; it is not available with LBFAST_BACKEND=hip_cpp."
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

typedef lbfast_store_t store_t;
typedef lbfast_store_bits_t store_bits_t;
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
  gpuStream_t stream;
  store_t *send;
  store_t *recv;
  unsigned long long *count; /* tests only */
  const void *seen[2];
  intptr_t ctx; /* the context the exchange was created from (lbfast_halo_create_in), or 0 */
};

/* detail of the last failure, given by lbfast_backend_status_text */
static char last_detail[512] = "";

static int fail(gpuError_t err, const char *fmt, ...)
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
  return fail(gpuErrorInvalidResourceHandle, "halo exchange: %s with a null handle (no successful "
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
    return fail(gpuErrorInvalidValue, "halo exchange: field address %p is a third one (the handle accepts "
                "the two buffers of the double buffering)", p);
  gpuPointerAttributes attr;
  const gpuError_t err = gpuPointerGetAttributes(&attr, p);
  if (err != gpuSuccess) {
    (void)gpuGetLastError(); /* reported by the status: not again by a later launch check */
    return fail(err, "halo exchange: " LBFAST_GPU_PREFIX "PointerGetAttributes of field %p", p);
  }
  if (attr.type != gpuMemoryTypeDevice || attr.device != h->d.device)
    return fail(gpuErrorInvalidDevicePointer, "halo exchange: field %p is not device memory of GPU %d "
                "(memory type %d, device %d)", p, h->d.device, static_cast<int>(attr.type), attr.device);
  h->seen[slot] = p;
  return 0;
}

static int launch_error(const char *what, int l)
{
  const gpuError_t err = gpuGetLastError();
  if (err == gpuSuccess) return 0;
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
  snprintf(buf, sizeof(buf), "%s (status %d)%s%s", gpuGetErrorString(static_cast<gpuError_t>(status)),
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
    return fail(gpuErrorInvalidValue, "halo exchange: lbfast_halo_create needs a descriptor and a handle");
  char msg[400];
  const int tile[3] = {TILE_DIMx, TILE_DIMy, TILE_DIMz};
  if (!lbfast_halo_check_desc(desc, tile, static_cast<int>(sizeof(store_t)), msg, sizeof(msg)))
    return fail(gpuErrorInvalidValue, "halo descriptor: %s", msg);
  int dev = -1;
  gpuError_t err = gpuGetDevice(&dev);
  if (err != gpuSuccess) return fail(err, "halo exchange: " LBFAST_GPU_PREFIX "GetDevice");
  if (dev != desc->device)
    return fail(gpuErrorInvalidDevice, "halo exchange: the current GPU is %d, the rank uses GPU %d", dev,
                desc->device);
  Halo *h = static_cast<Halo *>(calloc(1, sizeof(Halo)));
  if (h == nullptr) return fail(gpuErrorMemoryAllocation, "halo exchange: host allocation of the handle");
  h->d = *desc;
  h->stream = reinterpret_cast<gpuStream_t>(stream);
  /* Each allocation goes through a local pointer and is stored only when it succeeds, so that the
     release below frees exactly what was allocated, whatever cudaMalloc leaves in its argument on
     failure (the members start at zero) */
  void *p = nullptr;
  if (desc->send_count > 0) {
    err = gpuMalloc(&p, sizeof(store_t) * desc->send_count);
    if (err == gpuSuccess) h->send = static_cast<store_t *>(p);
  }
  if (err == gpuSuccess && desc->recv_count > 0) {
    p = nullptr;
    err = gpuMalloc(&p, sizeof(store_t) * desc->recv_count);
    if (err == gpuSuccess) h->recv = static_cast<store_t *>(p);
  }
  if (err == gpuSuccess) {
    p = nullptr;
    err = gpuMalloc(&p, sizeof(unsigned long long));
    if (err == gpuSuccess) h->count = static_cast<unsigned long long *>(p);
  }
  if (err == gpuSuccess && h->send) err = gpuMemsetAsync(h->send, 0, sizeof(store_t) * desc->send_count, h->stream);
  if (err == gpuSuccess && h->recv) err = gpuMemsetAsync(h->recv, 0, sizeof(store_t) * desc->recv_count, h->stream);
  if (err == gpuSuccess) err = gpuStreamSynchronize(h->stream);
  if (err != gpuSuccess) {
    /* partial initialization: free what was allocated and the handle, and clear the error of the
       failed call, which the status reports, so that a later cudaGetLastError does not return it */
    (void)gpuGetLastError();
    (void)gpuFree(h->send);
    (void)gpuFree(h->recv);
    (void)gpuFree(h->count);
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
    return fail(gpuErrorInvalidValue, "halo exchange: segment %d of buffer %d does not exist", l, which);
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
  const gpuError_t err = gpuStreamSynchronize(h->stream);
  LBFAST_RANGE_POP();
  return err == gpuSuccess ? 0 : fail(err, "halo exchange: completion of the packing");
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
  const gpuError_t err = gpuStreamSynchronize(h->stream);
  LBFAST_RANGE_POP();
  return err == gpuSuccess ? 0 : fail(err, "halo exchange: completion of the enqueued work");
}

extern "C" int lbfast_halo_destroy(intptr_t handle)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  if (h == nullptr) return 0;
  gpuError_t err = gpuStreamSynchronize(h->stream);
  const gpuError_t e1 = gpuFree(h->send), e2 = gpuFree(h->recv), e3 = gpuFree(h->count);
  if (err == gpuSuccess) err = e1 != gpuSuccess ? e1 : (e2 != gpuSuccess ? e2 : e3);
  const intptr_t ctx = h->ctx;
  free(h);
  /* deregistered from its context only once its work is complete and its buffers are freed */
  if (ctx != 0) {
    const int e4 = lbfast_ctx_attach(ctx, -1);
    if (err == gpuSuccess && e4 != 0) return e4;
  }
  return err == gpuSuccess ? 0 : fail(err, "halo exchange: release of the buffers");
}

/* Tests only: poison (count == nullptr) or count a region; bits is the pattern of one element of the storage
   type (interface version 2: 4-byte elements take a 32-bit pattern given as a signed or unsigned 32-bit value,
   8-byte elements the 64 bits), written and compared as a word of that width */
static int probe_region(Halo *h, void *field, int region, int64_t bits64, unsigned long long *count)
{
  gpuError_t err = gpuSuccess;
  if (sizeof(store_t) == 4 && (bits64 < -2147483648LL || bits64 > 4294967295LL))
    return fail(gpuErrorInvalidValue, "halo exchange: probe pattern %lld does not fit 4-byte elements",
                static_cast<long long>(bits64));
  const store_bits_t bits =
      sizeof(store_t) == 4 ? static_cast<store_bits_t>(bits64 & 0xffffffffLL) : static_cast<store_bits_t>(bits64);
  if (region >= 1 && region <= 3) {
    const int e = check_field(h, field);
    if (e) return e;
    const int64_t nnodes = static_cast<int64_t>(h->d.nxblock) * h->d.nyblock * h->d.nzblock * TILEVOL;
    halo_probe_field_kernel<store_bits_t><<<blocks_for(nnodes), kThreads, 0, h->stream>>>(
        static_cast<store_bits_t *>(field), region, bits, h->d.ncomp, h->d.nx, h->d.ny, h->d.nz, h->d.nxblock,
        h->d.nyblock, nnodes, count);
  } else if (region == 4 || region == 5) {
    store_t *buf = region == 4 ? h->recv : h->send;
    const int64_t n = region == 4 ? h->d.recv_count : h->d.send_count;
    if (buf != nullptr && n > 0)
      halo_probe_buffer_kernel<store_bits_t><<<blocks_for(n), kThreads, 0, h->stream>>>(
          reinterpret_cast<store_bits_t *>(buf), n, bits, count);
  } else {
    return fail(gpuErrorInvalidValue, "halo exchange: probe region %d does not exist", region);
  }
  err = gpuGetLastError();
  if (err == gpuSuccess) err = gpuStreamSynchronize(h->stream);
  return err == gpuSuccess ? 0 : fail(err, "halo exchange: probe kernel of region %d", region);
}

extern "C" int lbfast_halo_poison(intptr_t handle, void *field, int region, int64_t bits)
{
  if (handle == 0) return null_handle("lbfast_halo_poison");
  return probe_region(reinterpret_cast<Halo *>(handle), field, region, bits, nullptr);
}

extern "C" int lbfast_halo_count(intptr_t handle, const void *field, int region, int64_t bits, int64_t *count)
{
  Halo *h = reinterpret_cast<Halo *>(handle);
  *count = 0;
  if (h == nullptr) return null_handle("lbfast_halo_count");
  gpuError_t err = gpuMemsetAsync(h->count, 0, sizeof(unsigned long long), h->stream);
  if (err != gpuSuccess) return fail(err, "halo exchange: reset of the probe counter");
  const int e = probe_region(h, const_cast<void *>(field), region, bits, h->count);
  if (e) return e;
  unsigned long long c = 0;
  err = gpuMemcpy(&c, h->count, sizeof(c), gpuMemcpyDeviceToHost);
  if (err != gpuSuccess) return fail(err, "halo exchange: copy of the probe counter");
  *count = static_cast<int64_t>(c);
  return 0;
}

/* ---------------------------------------------------------------- exchanges created from a context */

extern "C" int lbfast_halo_create_in(intptr_t ctx, const lbfast_halo_desc *desc, intptr_t *handle)
{
  if (handle != nullptr) *handle = 0;
  if (ctx == 0) {
    last_detail[0] = '\0';
    return fail(gpuErrorInvalidResourceHandle, "halo exchange: lbfast_halo_create_in with a null context");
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

/* device address of a tiled field of the context of the exchange: a buffer of the moments, or forces (the exchange of
   the forces of the moment kernel, MULTIHIT); the field must have the components of the descriptor of the exchange,
   so that one handle serves one field set (the moments: the two buffers; forces: one field) */
static int moments_of(Halo *h, int field, void **p, const char *what)
{
  *p = nullptr;
  if (h == nullptr) return null_handle(what);
  if (h->ctx == 0)
    return fail(gpuErrorInvalidValue, "halo exchange: %s on an exchange created without a context", what);
  if (field != LBFAST_FIELD_HFIELDS_FLIP && field != LBFAST_FIELD_HFIELDS_FLOP && field != LBFAST_FIELD_FORCES)
    return fail(gpuErrorInvalidValue, "halo exchange: %s of field %d, which is neither a buffer of the moments nor "
                "forces", what, field);
  int ncomp = 0;
  const int e = lbfast_ctx_field_ncomp(h->ctx, field, &ncomp);
  if (e) return e;
  if (ncomp != h->d.ncomp)
    return fail(gpuErrorInvalidValue, "halo exchange: %s of field %d, which has %d components, on an exchange of %d "
                "components", what, field, ncomp, h->d.ncomp);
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

extern "C" int lbfast_halo_poison_field(intptr_t handle, int field, int region, int64_t bits)
{
  void *p = nullptr;
  if (region >= 1 && region <= 3) {
    const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_poison_field");
    if (e) return e;
  }
  return lbfast_halo_poison(handle, p, region, bits);
}

extern "C" int lbfast_halo_count_field(intptr_t handle, int field, int region, int64_t bits, int64_t *count)
{
  void *p = nullptr;
  *count = 0;
  if (region >= 1 && region <= 3) {
    const int e = moments_of(reinterpret_cast<Halo *>(handle), field, &p, "lbfast_halo_count_field");
    if (e) return e;
  }
  return lbfast_halo_count(handle, p, region, bits, count);
}
