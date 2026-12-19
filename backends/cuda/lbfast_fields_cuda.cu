/* backends/cuda/lbfast_fields_cuda.cu: CUDA implementation of the context and of the device fields
   of the C interface (backends/lbfast_backend.h, "Context and device fields";
   docs/CUDA_CPP_BACKEND.md, "Device fields").

   The context is the only owner of the device allocations of the fields (cudaMalloc on the GPU of
   the rank) and of its stream when it creates one. Transfers are whole-field cudaMemcpyAsync on the
   stream of the context followed by a wait for that stream; the host arrays are the Fortran
   allocatables (pageable memory). Every function returns when its work is complete. The context
   structure is allocated with calloc (no C++ runtime library is linked: the executable is linked
   by nvfortran). */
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
#include <string.h>

#if !defined(LBFAST_CUDA_CPP) && !defined(LBFAST_HIP_CPP)
#error "backends/cuda/lbfast_fields_cuda.cu is built only with LBFAST_BACKEND=cuda_cpp or hip_cpp (macro LBFAST_CUDA_CPP or LBFAST_HIP_CPP)."
#endif

namespace lbfast_cuda_fields {

typedef lbfast_store_t store_t;
typedef lbfast_store_bits_t store_bits_t;

/* A bit pattern of one element of elem bytes (interface version 2): 1 byte, its low 8 bits; 4 bytes, a 32-bit
   pattern given as a signed or unsigned 32-bit value; 8 bytes, the 64 bits. Any other value is refused, so that
   no pattern is truncated or widened implicitly. */
static bool pattern_fits(int elem, int64_t bits)
{
  if (elem == 1) return true;
  if (elem == 4) return bits >= -2147483648LL && bits <= 4294967295LL;
  return elem == 8;
}
constexpr int TILE_DIMx = GPUTILEX;
constexpr int TILE_DIMy = GPUTILEY;
constexpr int TILE_DIMz = GPUTILEZ;
constexpr int TILEVOL = TILE_DIMx * TILE_DIMy * TILE_DIMz;

#include "backends/common/lbfast_fields_kernels.h"

constexpr int kThreads = 256;

/* one field: device allocation, bytes, bytes per element, transfer counters
   n[kind][direction 0 up, 1 down][0 count, 1 bytes] */
struct Field {
  void *ptr;
  int64_t bytes;
  int elem_bytes;
  int64_t n[2][2][2];
};

/* the context; calloc'ed, so every member starts at zero */
struct Ctx {
  lbfast_ctx_desc d;
  gpuStream_t stream;
  int own_stream;
  int attached;
  Field f[LBFAST_NFIELDS + 1];
  unsigned long long *count; /* device counter of the test kernels */
};

static const char *field_name[LBFAST_NFIELDS + 1] = {"", "hfields_flip", "hfields_flop", "isfluid", "forces",
                                                        "rhoprint", "velprint", "ABCx", "ABCy", "ABCz"};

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

/* a failure of a call of the CUDA runtime: its status is reported, its pending error cleared so
   that a later cudaGetLastError (the launch checks) does not report it again */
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

static unsigned int blocks_for(int64_t n)
{
  int64_t g = (n + kThreads - 1) / kThreads;
  if (g < 1) g = 1;
  if (g > 65535) g = 65535;
  return static_cast<unsigned int>(g);
}

/* bytes and element size of a field for the geometry of desc; 0 bytes for an output field without
   an output grid */
static void field_size(const lbfast_ctx_desc *d, int field, int64_t *bytes, int *elem)
{
  const int64_t nblocks = static_cast<int64_t>(d->nxblock) * d->nyblock * d->nzblock;
  const int64_t nprint = static_cast<int64_t>(d->nxskip) * d->nyskip * d->nzskip;
  switch (field) {
  case LBFAST_FIELD_HFIELDS_FLIP:
  case LBFAST_FIELD_HFIELDS_FLOP:
    *elem = d->elem_bytes;
    *bytes = TILEVOL * static_cast<int64_t>(d->nhfields) * nblocks * d->elem_bytes;
    break;
  case LBFAST_FIELD_ISFLUID:
    *elem = d->isf_bytes;
    *bytes = static_cast<int64_t>(d->nx + 2 * d->nbuff) * (d->ny + 2 * d->nbuff) * (d->nz + 2 * d->nbuff) *
             d->isf_bytes;
    break;
  case LBFAST_FIELD_FORCES:
    *elem = d->elem_bytes;
    *bytes = TILEVOL * static_cast<int64_t>(d->nforces) * nblocks * d->elem_bytes;
    break;
  case LBFAST_FIELD_RHOPRINT:
    *elem = d->print_bytes;
    *bytes = nprint * d->print_bytes;
    break;
  case LBFAST_FIELD_VELPRINT:
    *elem = d->print_bytes;
    *bytes = 3 * nprint * d->print_bytes;
    break;
  case LBFAST_FIELD_ABCX:
  case LBFAST_FIELD_ABCY:
  case LBFAST_FIELD_ABCZ:
    /* the acceleration of MULTIHIT: (nx,ny,nz), not tiled, in the arithmetic kind (Fortran real(kind=db)) */
    *elem = d->real_bytes;
    *bytes = static_cast<int64_t>(d->nx) * d->ny * d->nz * d->real_bytes;
    break;
  default:
    *elem = 0;
    *bytes = 0;
  }
}

static int null_ctx(const char *what)
{
  return fail(gpuErrorInvalidResourceHandle, "device fields: %s with a null context (no successful "
              "lbfast_ctx_create, or after lbfast_ctx_destroy)", what);
}

/* checks the context and the field id; with need_alloc, also that the field is allocated */
static int check_field(Ctx *c, int field, const char *what, bool need_alloc)
{
  if (c == nullptr) return null_ctx(what);
  if (field < 1 || field > LBFAST_NFIELDS)
    return fail(gpuErrorInvalidValue, "device fields: %s of an unknown field %d (1 to %d)", what, field,
                LBFAST_NFIELDS);
  if (need_alloc && c->f[field].ptr == nullptr)
    return fail(gpuErrorInvalidValue, "device fields: %s of field %d (%s), which is not allocated", what, field,
                field_name[field]);
  return 0;
}

/* checks of the descriptor; returns false with the reason in msg */
static bool check_desc(const lbfast_ctx_desc *d, char *msg, size_t len)
{
  if (d->struct_bytes != static_cast<int>(sizeof(lbfast_ctx_desc))) {
    snprintf(msg, len, "the caller's descriptor has %d bytes, the backend's %d", d->struct_bytes,
             static_cast<int>(sizeof(lbfast_ctx_desc)));
    return false;
  }
  if (d->abi_version != LBFAST_ABI_VERSION) {
    snprintf(msg, len, "the caller was built for version %d of the C interface, the backend for version %d",
             d->abi_version, LBFAST_ABI_VERSION);
    return false;
  }
  if (d->real_bytes != static_cast<int>(sizeof(lbfast_real_t))) {
    snprintf(msg, len, "the caller computes with %d-byte reals, the backend with %d-byte reals", d->real_bytes,
             static_cast<int>(sizeof(lbfast_real_t)));
    return false;
  }
  if (d->host_elem_bytes != d->elem_bytes) {
    snprintf(msg, len, "host arrays of %d-byte elements for device fields of %d-byte elements: no conversion "
             "between them exists so far", d->host_elem_bytes, d->elem_bytes);
    return false;
  }
  const int tile[3] = {TILE_DIMx, TILE_DIMy, TILE_DIMz};
  const int n[3] = {d->nx, d->ny, d->nz};
  const int nb[3] = {d->nxblock, d->nyblock, d->nzblock};
  for (int a = 0; a < 3; ++a) {
    if (n[a] < tile[a] || n[a] % tile[a] != 0 || nb[a] != n[a] / tile[a] + 2) {
      snprintf(msg, len, "axis %d: %d nodes and %d tiles do not match tiles of %d nodes plus two halo tiles",
               a + 1, n[a], nb[a], tile[a]);
      return false;
    }
  }
  if (d->nbuff < 1) {
    snprintf(msg, len, "isfluid needs at least one halo layer, nbuff = %d", d->nbuff);
    return false;
  }
  if (d->nhfields != 10 || d->nforces != 3) {
    snprintf(msg, len, "%d moments and %d force components; the backend is built for 10 and 3", d->nhfields,
             d->nforces);
    return false;
  }
  if (d->elem_bytes != static_cast<int>(sizeof(store_t)) || d->isf_bytes != 1 || d->print_bytes != 4) {
    snprintf(msg, len, "element sizes %d (storage), %d (isfluid), %d (output); the backend is built for %d, 1, 4",
             d->elem_bytes, d->isf_bytes, d->print_bytes, static_cast<int>(sizeof(store_t)));
    return false;
  }
  const bool noprint = d->nxskip == 0 && d->nyskip == 0 && d->nzskip == 0;
  if (!noprint && (d->nxskip < 1 || d->nyskip < 1 || d->nzskip < 1 || d->stepskip < 1 ||
                   d->nxskip * d->stepskip > d->nx || d->nyskip * d->stepskip > d->ny ||
                   d->nzskip * d->stepskip > d->nz)) {
    snprintf(msg, len, "output grid %d x %d x %d with step %d does not fit the %d x %d x %d subdomain", d->nxskip,
             d->nyskip, d->nzskip, d->stepskip, d->nx, d->ny, d->nz);
    return false;
  }
  if (d->stream_mode != 0 && d->stream_mode != 1) {
    snprintf(msg, len, "stream mode %d (0 the caller's stream, 1 a stream of the context)", d->stream_mode);
    return false;
  }
  return true;
}

} /* namespace lbfast_cuda_fields */

using namespace lbfast_cuda_fields;

static Ctx *ctx_of(intptr_t ctx) { return reinterpret_cast<Ctx *>(ctx); }

extern "C" int lbfast_ctx_create(const lbfast_ctx_desc *desc, intptr_t *ctx)
{
  lbfast_backend_set_detail("");
  if (ctx != nullptr) *ctx = 0;
  if (desc == nullptr || ctx == nullptr)
    return fail(gpuErrorInvalidValue, "device fields: lbfast_ctx_create needs a descriptor and a handle");
  char msg[400];
  if (!check_desc(desc, msg, sizeof(msg))) return fail(gpuErrorInvalidValue, "context descriptor: %s", msg);
  const int sel = lbfast_device_selected();
  if (sel >= 0 && desc->device != sel)
    return fail(gpuErrorInvalidDevice, "device fields: a context on GPU %d, but GPU %d is the one selected for "
                "this process (lbfast_device_select)", desc->device, sel);
  gpuError_t err = gpuSetDevice(desc->device);
  if (err != gpuSuccess) return fail_rt(err, "device fields: " LBFAST_GPU_PREFIX "SetDevice(%d)", desc->device);
  int dev = -1;
  err = gpuGetDevice(&dev);
  if (err != gpuSuccess) return fail_rt(err, "device fields: " LBFAST_GPU_PREFIX "GetDevice");
  if (dev != desc->device)
    return fail(gpuErrorInvalidDevice, "device fields: the current GPU is %d, the rank uses GPU %d", dev,
                desc->device);
  Ctx *c = static_cast<Ctx *>(calloc(1, sizeof(Ctx)));
  if (c == nullptr) return fail(gpuErrorMemoryAllocation, "device fields: host allocation of the context");
  c->d = *desc;
  if (desc->stream_mode == 1) {
    err = gpuStreamCreateWithFlags(&c->stream, gpuStreamNonBlocking);
    if (err == gpuSuccess) c->own_stream = 1;
  } else {
    c->stream = reinterpret_cast<gpuStream_t>(desc->stream);
  }
  void *p = nullptr;
  if (err == gpuSuccess) {
    err = gpuMalloc(&p, sizeof(unsigned long long));
    if (err == gpuSuccess) c->count = static_cast<unsigned long long *>(p);
  }
  if (err != gpuSuccess) {
    (void)gpuGetLastError();
    if (c->own_stream) (void)gpuStreamDestroy(c->stream);
    free(c);
    return fail(err, "device fields: creation of the context (stream mode %d)", desc->stream_mode);
  }
  *ctx = reinterpret_cast<intptr_t>(c);
  return 0;
}

extern "C" int lbfast_ctx_destroy(intptr_t ctx)
{
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return 0;
  if (c->attached > 0)
    return fail(gpuErrorNotPermitted, "device fields: lbfast_ctx_destroy with %d halo exchange(s) still "
                "created from the context (destroy them first)", c->attached);
  gpuError_t err = gpuStreamSynchronize(c->stream);
  for (int f = 1; f <= LBFAST_NFIELDS; ++f) {
    const gpuError_t e = gpuFree(c->f[f].ptr);
    if (err == gpuSuccess) err = e;
  }
  const gpuError_t e1 = gpuFree(c->count);
  if (err == gpuSuccess) err = e1;
  if (c->own_stream) {
    const gpuError_t e2 = gpuStreamDestroy(c->stream);
    if (err == gpuSuccess) err = e2;
  }
  free(c);
  return err == gpuSuccess ? 0 : fail_rt(err, "device fields: release of the context");
}

extern "C" int lbfast_ctx_attach(intptr_t ctx, int delta)
{
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return null_ctx("lbfast_ctx_attach");
  if (c->attached + delta < 0) return fail(gpuErrorInvalidValue, "device fields: detach without attach");
  c->attached += delta;
  return 0;
}

extern "C" int lbfast_ctx_geometry(intptr_t ctx, lbfast_ctx_desc *desc)
{
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return null_ctx("lbfast_ctx_geometry");
  *desc = c->d;
  return 0;
}

extern "C" int lbfast_ctx_field_ncomp(intptr_t ctx, int field, int *ncomp)
{
  *ncomp = 0;
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return null_ctx("lbfast_ctx_field_ncomp");
  if (field == LBFAST_FIELD_HFIELDS_FLIP || field == LBFAST_FIELD_HFIELDS_FLOP)
    *ncomp = c->d.nhfields;
  else if (field == LBFAST_FIELD_FORCES)
    *ncomp = c->d.nforces;
  else
    return fail(gpuErrorInvalidValue, "device fields: field %d is not a tiled field with a halo (the moments or forces)",
                field);
  return 0;
}

extern "C" int lbfast_ctx_synchronize(intptr_t ctx, int device_wide)
{
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return null_ctx("lbfast_ctx_synchronize");
  const gpuError_t err = device_wide ? gpuDeviceSynchronize() : gpuStreamSynchronize(c->stream);
  return err == gpuSuccess ? 0 : fail_rt(err, "device fields: synchronization (%s)", device_wide ? "device" : "stream");
}

extern "C" int lbfast_ctx_stream(intptr_t ctx, intptr_t *stream)
{
  *stream = 0;
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return null_ctx("lbfast_ctx_stream");
  *stream = reinterpret_cast<intptr_t>(c->stream);
  return 0;
}

extern "C" int lbfast_ctx_memory(intptr_t ctx, int64_t *field_bytes, int64_t *free_bytes, int64_t *total_bytes)
{
  *field_bytes = *free_bytes = *total_bytes = 0;
  Ctx *c = ctx_of(ctx);
  if (c == nullptr) return null_ctx("lbfast_ctx_memory");
  for (int f = 1; f <= LBFAST_NFIELDS; ++f)
    if (c->f[f].ptr) *field_bytes += c->f[f].bytes;
  size_t fr = 0, to = 0;
  const gpuError_t err = gpuMemGetInfo(&fr, &to);
  if (err != gpuSuccess) return fail_rt(err, "device fields: " LBFAST_GPU_PREFIX "MemGetInfo");
  *free_bytes = static_cast<int64_t>(fr);
  *total_bytes = static_cast<int64_t>(to);
  return 0;
}

extern "C" int lbfast_field_id_table(int n, int *ids)
{
  if (n < 0 || n > LBFAST_NFIELDS)
    return fail(gpuErrorInvalidValue, "device fields: %d identifiers asked, %d exist", n, LBFAST_NFIELDS);
  const int table[LBFAST_NFIELDS] = {LBFAST_FIELD_HFIELDS_FLIP, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_ISFLUID,
                                     LBFAST_FIELD_FORCES,       LBFAST_FIELD_RHOPRINT,     LBFAST_FIELD_VELPRINT,
                                     LBFAST_FIELD_ABCX,         LBFAST_FIELD_ABCY,         LBFAST_FIELD_ABCZ};
  for (int q = 0; q < n; ++q) ids[q] = table[q];
  return 0;
}

extern "C" int lbfast_field_alloc(intptr_t ctx, int field, int fill, int64_t bits)
{
  Ctx *c = ctx_of(ctx);
  int e = check_field(c, field, "lbfast_field_alloc", false);
  if (e) return e;
  if (c->f[field].ptr != nullptr)
    return fail(gpuErrorInvalidValue, "device fields: field %d (%s) is already allocated", field, field_name[field]);
  if (fill < 0 || fill > 2) return fail(gpuErrorInvalidValue, "device fields: fill mode %d (0, 1 or 2)", fill);
  int64_t bytes = 0;
  int elem = 0;
  field_size(&c->d, field, &bytes, &elem);
  if (bytes <= 0)
    return fail(gpuErrorInvalidValue, "device fields: field %d (%s) has no element (no output grid)", field,
                field_name[field]);
  if (fill == 2 && !pattern_fits(elem, bits))
    return fail(gpuErrorInvalidValue, "device fields: fill pattern %lld does not fit the %d-byte elements of field %d",
                static_cast<long long>(bits), elem, field);
  /* the allocation goes through a local pointer and is stored only when everything succeeded */
  void *p = nullptr;
  gpuError_t err = gpuMalloc(&p, static_cast<size_t>(bytes));
  if (err != gpuSuccess) {
    return fail_rt(err, "device fields: allocation of field %d (%s), %lld bytes", field, field_name[field],
                   static_cast<long long>(bytes));
  }
  if (fill == 1) {
    err = gpuMemsetAsync(p, 0, static_cast<size_t>(bytes), c->stream);
  } else if (fill == 2) {
    if (elem == 1)
      fields_fill_kernel<int8_t><<<blocks_for(bytes), kThreads, 0, c->stream>>>(static_cast<int8_t *>(p), bytes,
                                                                             static_cast<int8_t>(bits & 0xff));
    else if (elem == 4)
      fields_fill_kernel<unsigned int><<<blocks_for(bytes / 4), kThreads, 0, c->stream>>>(
          static_cast<unsigned int *>(p), bytes / 4, static_cast<unsigned int>(bits & 0xffffffffLL));
    else
      fields_fill_kernel<unsigned long long><<<blocks_for(bytes / 8), kThreads, 0, c->stream>>>(
          static_cast<unsigned long long *>(p), bytes / 8, static_cast<unsigned long long>(bits));
    err = gpuGetLastError();
  }
  if (err == gpuSuccess) err = gpuStreamSynchronize(c->stream);
  if (err != gpuSuccess) {
    (void)gpuGetLastError();
    (void)gpuFree(p);
    return fail(err, "device fields: initialization of field %d (%s), fill mode %d", field, field_name[field], fill);
  }
  c->f[field].ptr = p;
  c->f[field].bytes = bytes;
  c->f[field].elem_bytes = elem;
  return 0;
}

extern "C" int lbfast_field_free(intptr_t ctx, int field)
{
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_free", true);
  if (e) return e;
  gpuError_t err = gpuStreamSynchronize(c->stream);
  const gpuError_t e2 = gpuFree(c->f[field].ptr);
  if (err == gpuSuccess) err = e2;
  c->f[field].ptr = nullptr;
  c->f[field].bytes = 0;
  return err == gpuSuccess ? 0 : fail_rt(err, "device fields: release of field %d (%s)", field, field_name[field]);
}

extern "C" int lbfast_field_info(intptr_t ctx, int field, int64_t *bytes, int *elem_bytes, int *memory_type,
                                 int *device)
{
  *bytes = 0;
  *elem_bytes = 0;
  *memory_type = 0;
  *device = -1;
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_info", true);
  if (e) return e;
  *bytes = c->f[field].bytes;
  *elem_bytes = c->f[field].elem_bytes;
  gpuPointerAttributes attr;
  const gpuError_t err = gpuPointerGetAttributes(&attr, c->f[field].ptr);
  if (err != gpuSuccess) return fail_rt(err, "device fields: attributes of field %d", field);
  *memory_type = static_cast<int>(attr.type);
  *device = attr.device;
  return 0;
}

/* common part of upload and download */
static int transfer(intptr_t ctx, int field, void *host, int64_t bytes, int elem_bytes, int kind, int down)
{
  Ctx *c = ctx_of(ctx);
  const char *what = down ? "lbfast_field_download" : "lbfast_field_upload";
  const int e = check_field(c, field, what, true);
  if (e) return e;
  if (kind != LBFAST_TRANSFER_PRODUCTIVE && kind != LBFAST_TRANSFER_DIAGNOSTIC)
    return fail(gpuErrorInvalidValue, "device fields: %s with transfer kind %d", what, kind);
  if (host == nullptr) return fail(gpuErrorInvalidValue, "device fields: %s with a null host array", what);
  Field &f = c->f[field];
  if (bytes != f.bytes || elem_bytes != f.elem_bytes)
    return fail(gpuErrorInvalidValue, "device fields: %s of %lld bytes of %d-byte elements into field %d (%s), "
                "which has %lld bytes of %d-byte elements", what, static_cast<long long>(bytes), elem_bytes, field,
                field_name[field], static_cast<long long>(f.bytes), f.elem_bytes);
  gpuError_t err = down ? gpuMemcpyAsync(host, f.ptr, static_cast<size_t>(bytes), gpuMemcpyDeviceToHost, c->stream)
                         : gpuMemcpyAsync(f.ptr, host, static_cast<size_t>(bytes), gpuMemcpyHostToDevice, c->stream);
  if (err == gpuSuccess) err = gpuStreamSynchronize(c->stream);
  if (err != gpuSuccess) return fail_rt(err, "device fields: %s of field %d (%s)", what, field, field_name[field]);
  f.n[kind][down][0] += 1;
  f.n[kind][down][1] += bytes;
  return 0;
}

extern "C" int lbfast_field_upload(intptr_t ctx, int field, const void *host, int64_t bytes, int elem_bytes, int kind)
{
  return transfer(ctx, field, const_cast<void *>(host), bytes, elem_bytes, kind, 0);
}

extern "C" int lbfast_field_download(intptr_t ctx, int field, void *host, int64_t bytes, int elem_bytes, int kind)
{
  return transfer(ctx, field, host, bytes, elem_bytes, kind, 1);
}

extern "C" int lbfast_field_transfers(intptr_t ctx, int field, int kind, int64_t counts[4])
{
  for (int q = 0; q < 4; ++q) counts[q] = 0;
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_transfers", false);
  if (e) return e;
  if (kind != LBFAST_TRANSFER_PRODUCTIVE && kind != LBFAST_TRANSFER_DIAGNOSTIC)
    return fail(gpuErrorInvalidValue, "device fields: transfer kind %d", kind);
  counts[0] = c->f[field].n[kind][0][0];
  counts[1] = c->f[field].n[kind][0][1];
  counts[2] = c->f[field].n[kind][1][0];
  counts[3] = c->f[field].n[kind][1][1];
  return 0;
}

extern "C" int lbfast_field_device_address(intptr_t ctx, int field, void **address)
{
  *address = nullptr;
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_device_address", true);
  if (e) return e;
  *address = c->f[field].ptr;
  return 0;
}

extern "C" int lbfast_field_fill(intptr_t ctx, int field, int64_t bits)
{
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_fill", true);
  if (e) return e;
  const Field &f = c->f[field];
  if (!pattern_fits(f.elem_bytes, bits))
    return fail(gpuErrorInvalidValue, "device fields: fill pattern %lld does not fit the %d-byte elements of field %d",
                static_cast<long long>(bits), f.elem_bytes, field);
  if (f.elem_bytes == 1)
    fields_fill_kernel<int8_t><<<blocks_for(f.bytes), kThreads, 0, c->stream>>>(static_cast<int8_t *>(f.ptr), f.bytes,
                                                                             static_cast<int8_t>(bits & 0xff));
  else if (f.elem_bytes == 4)
    fields_fill_kernel<unsigned int><<<blocks_for(f.bytes / 4), kThreads, 0, c->stream>>>(
        static_cast<unsigned int *>(f.ptr), f.bytes / 4, static_cast<unsigned int>(bits & 0xffffffffLL));
  else
    fields_fill_kernel<unsigned long long><<<blocks_for(f.bytes / 8), kThreads, 0, c->stream>>>(
        static_cast<unsigned long long *>(f.ptr), f.bytes / 8, static_cast<unsigned long long>(bits));
  gpuError_t err = gpuGetLastError();
  if (err == gpuSuccess) err = gpuStreamSynchronize(c->stream);
  return err == gpuSuccess ? 0 : fail_rt(err, "device fields: fill of field %d", field);
}

/* runs a counting kernel on the counter of the context and returns its value */
template <typename Launch>
static int counted(Ctx *c, Launch launch, int64_t *result, const char *what, int field)
{
  *result = 0;
  gpuError_t err = gpuMemsetAsync(c->count, 0, sizeof(unsigned long long), c->stream);
  if (err == gpuSuccess) {
    launch();
    err = gpuGetLastError();
  }
  unsigned long long v = 0;
  if (err == gpuSuccess)
    err = gpuMemcpyAsync(&v, c->count, sizeof(v), gpuMemcpyDeviceToHost, c->stream);
  if (err == gpuSuccess) err = gpuStreamSynchronize(c->stream);
  if (err != gpuSuccess) return fail_rt(err, "device fields: %s of field %d", what, field);
  *result = static_cast<int64_t>(v);
  return 0;
}

extern "C" int lbfast_field_count(intptr_t ctx, int field, int64_t bits, int64_t *count)
{
  *count = 0;
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_count", true);
  if (e) return e;
  const Field &f = c->f[field];
  if (!pattern_fits(f.elem_bytes, bits))
    return fail(gpuErrorInvalidValue, "device fields: count pattern %lld does not fit the %d-byte elements of field %d",
                static_cast<long long>(bits), f.elem_bytes, field);
  return counted(
      c,
      [&]() {
        if (f.elem_bytes == 1)
          fields_count_kernel<int8_t><<<blocks_for(f.bytes), kThreads, 0, c->stream>>>(
              static_cast<const int8_t *>(f.ptr), f.bytes, static_cast<int8_t>(bits & 0xff), c->count);
        else if (f.elem_bytes == 4)
          fields_count_kernel<unsigned int><<<blocks_for(f.bytes / 4), kThreads, 0, c->stream>>>(
              static_cast<const unsigned int *>(f.ptr), f.bytes / 4, static_cast<unsigned int>(bits & 0xffffffffLL),
              c->count);
        else
          fields_count_kernel<unsigned long long><<<blocks_for(f.bytes / 8), kThreads, 0, c->stream>>>(
              static_cast<const unsigned long long *>(f.ptr), f.bytes / 8, static_cast<unsigned long long>(bits),
              c->count);
      },
      count, "count", field);
}

extern "C" int lbfast_field_check_codes(intptr_t ctx, int field, int64_t *mismatches)
{
  *mismatches = 0;
  Ctx *c = ctx_of(ctx);
  const int e = check_field(c, field, "lbfast_field_check_codes", true);
  if (e) return e;
  const Field &f = c->f[field];
  const lbfast_ctx_desc &d = c->d;
  const int nblocks = d.nxblock * d.nyblock * d.nzblock;
  return counted(
      c,
      [&]() {
        switch (field) {
        case LBFAST_FIELD_ISFLUID:
          fields_check_isf_kernel<<<blocks_for(f.bytes), kThreads, 0, c->stream>>>(
              static_cast<const int8_t *>(f.ptr), d.nx, d.ny, d.nz, d.nbuff, c->count);
          break;
        case LBFAST_FIELD_RHOPRINT:
        case LBFAST_FIELD_VELPRINT:
          fields_check_print_kernel<<<blocks_for(f.bytes / 4), kThreads, 0, c->stream>>>(
              static_cast<const unsigned int *>(f.ptr), field == LBFAST_FIELD_RHOPRINT ? 1 : 3, d.nxskip, d.nyskip,
              d.nzskip, c->count);
          break;
        case LBFAST_FIELD_ABCX:
        case LBFAST_FIELD_ABCY:
        case LBFAST_FIELD_ABCZ:
          /* the element width is the arithmetic kind of the field, not the storage kind */
          if (f.elem_bytes == 4)
            fields_check_abc_kernel<unsigned int><<<blocks_for(f.bytes / 4), kThreads, 0, c->stream>>>(
                static_cast<const unsigned int *>(f.ptr), field, d.nx, d.ny, d.nz, c->count);
          else
            fields_check_abc_kernel<unsigned long long><<<blocks_for(f.bytes / 8), kThreads, 0, c->stream>>>(
                static_cast<const unsigned long long *>(f.ptr), field, d.nx, d.ny, d.nz, c->count);
          break;
        default:
          fields_check_tiled_kernel<store_bits_t><<<blocks_for(f.bytes / f.elem_bytes), kThreads, 0, c->stream>>>(
              static_cast<const store_bits_t *>(f.ptr), field,
              field == LBFAST_FIELD_FORCES ? d.nforces : d.nhfields, nblocks, c->count);
        }
      },
      mismatches, "layout check", field);
}

extern "C" int lbfast_fused_lb_step(intptr_t ctx, int field_in, int field_out, double omega, double fx,
                                    double fy, double fz)
{
  Ctx *c = ctx_of(ctx);
  int e = check_field(c, field_in, "lbfast_fused_lb_step (input)", true);
  if (!e) e = check_field(c, field_out, "lbfast_fused_lb_step (output)", true);
  if (!e) e = check_field(c, LBFAST_FIELD_ISFLUID, "lbfast_fused_lb_step", true);
  if (!e) e = check_field(c, LBFAST_FIELD_FORCES, "lbfast_fused_lb_step", true);
  if (e) return e;
  const bool moments_in = field_in == LBFAST_FIELD_HFIELDS_FLIP || field_in == LBFAST_FIELD_HFIELDS_FLOP;
  const bool moments_out = field_out == LBFAST_FIELD_HFIELDS_FLIP || field_out == LBFAST_FIELD_HFIELDS_FLOP;
  if (!moments_in || !moments_out || field_in == field_out)
    return fail(gpuErrorInvalidValue, "device fields: lbfast_fused_lb_step from field %d to field %d (the two "
                "buffers of the moments, one each)", field_in, field_out);
  const lbfast_ctx_desc &d = c->d;
  /* the whole device first, as fused_LB_cuda before the launch of the CUDA Fortran kernel */
  gpuError_t err = gpuDeviceSynchronize();
  if (err != gpuSuccess) return fail_rt(err, "device fields: synchronization before the fused kernel");
  /* the compute geometry chosen at the setup and the size of the shared buffer of the kernel, in its
     arithmetic kind (with MIXEDPRC, the size of the arithmetic type, not of the storage type of the fields):
     one block per compute tile, TILE_DIMz / ctz of them per interior storage tile, consecutive in x */
  int ctz = 0, nbytes = 0;
  (void)lbfast_fused_lb_selected_shape(&ctz, &nbytes);
  const int r = ctz > 0 ? TILE_DIMz / ctz : 1;
  const int st = lbfast_fused_lb_launch(
      static_cast<const int8_t *>(c->f[LBFAST_FIELD_ISFLUID].ptr), c->f[field_in].ptr, c->f[field_out].ptr,
      c->f[LBFAST_FIELD_FORCES].ptr, static_cast<int>(sizeof(store_t)), omega, fx, fy, fz, d.nx, d.ny, d.nz, d.nbuff, d.nxblock, d.nyblock, d.nzblock, r * d.nx / TILE_DIMx, d.ny / TILE_DIMy,
      d.nz / TILE_DIMz, TILE_DIMx, TILE_DIMy, ctz, nbytes, reinterpret_cast<intptr_t>(c->stream));
  if (st != 0)
    return fail_rt(static_cast<gpuError_t>(st), "device fields: launch of the fused kernel from field %d to field %d",
                   field_in, field_out);
  err = gpuDeviceSynchronize();
  return err == gpuSuccess ? 0 : fail_rt(err, "device fields: synchronization after the fused kernel");
}

extern "C" int lbfast_print_moments(intptr_t ctx, int field, int moment_update, double fx, double fy, double fz,
                                    void *rhoprint, int64_t rho_bytes, void *velprint, int64_t vel_bytes)
{
  Ctx *c = ctx_of(ctx);
  int e = check_field(c, field, "lbfast_print_moments", true);
  if (!e) e = check_field(c, LBFAST_FIELD_ISFLUID, "lbfast_print_moments", true);
  if (!e) e = check_field(c, LBFAST_FIELD_RHOPRINT, "lbfast_print_moments", true);
  if (!e) e = check_field(c, LBFAST_FIELD_VELPRINT, "lbfast_print_moments", true);
  if (e) return e;
  if (field != LBFAST_FIELD_HFIELDS_FLIP && field != LBFAST_FIELD_HFIELDS_FLOP)
    return fail(gpuErrorInvalidValue, "device fields: lbfast_print_moments of field %d, which is not a buffer of the "
                "moments", field);
  const lbfast_ctx_desc &d = c->d;
  const int64_t n = static_cast<int64_t>(d.nxskip) * d.nyskip * d.nzskip;
  /* the moments in the storage type, the update in the arithmetic type (exact conversion of the doubles of the
     interface), the output arrays in 4 bytes (printdb; check_desc refuses another output kind) */
  fields_print_kernel<lbfast_real_t, store_t><<<blocks_for(n), kThreads, 0, c->stream>>>(
      static_cast<const store_t *>(c->f[field].ptr), static_cast<const int8_t *>(c->f[LBFAST_FIELD_ISFLUID].ptr),
      static_cast<float *>(c->f[LBFAST_FIELD_RHOPRINT].ptr), static_cast<float *>(c->f[LBFAST_FIELD_VELPRINT].ptr),
      d.nxskip, d.nyskip, d.nzskip, d.stepskip, d.nx, d.ny, d.nbuff, d.nxblock, d.nxblock * d.nyblock,
      moment_update, static_cast<lbfast_real_t>(fx), static_cast<lbfast_real_t>(fy), static_cast<lbfast_real_t>(fz));
  const gpuError_t err = gpuGetLastError();
  if (err != gpuSuccess) return fail_rt(err, "device fields: launch of the output kernel on field %d", field);
  /* the downloads wait for the kernel (same stream) and for themselves */
  e = transfer(ctx, LBFAST_FIELD_RHOPRINT, rhoprint, rho_bytes, 4, LBFAST_TRANSFER_PRODUCTIVE, 1);
  if (!e) e = transfer(ctx, LBFAST_FIELD_VELPRINT, velprint, vel_bytes, 4, LBFAST_TRANSFER_PRODUCTIVE, 1);
  return e;
}

/* fields read and written by the interface probe: the moments and forces (tiled) */
static int probe_field(Ctx *c, int field, const char *what, int *nfields)
{
  int e = check_field(c, field, what, true);
  if (!e) e = check_field(c, LBFAST_FIELD_ISFLUID, what, true);
  if (e) return e;
  if (field != LBFAST_FIELD_HFIELDS_FLIP && field != LBFAST_FIELD_HFIELDS_FLOP && field != LBFAST_FIELD_FORCES)
    return fail(gpuErrorInvalidValue, "device fields: %s of field %d (the moments or forces)", what, field);
  *nfields = field == LBFAST_FIELD_FORCES ? c->d.nforces : c->d.nhfields;
  return 0;
}

extern "C" int lbfast_field_probe_read(intptr_t ctx, int field, int npos, const int *pos, void *values,
                                       int value_bytes, int8_t *isfluid_values)
{
  Ctx *c = ctx_of(ctx);
  int nfields = 0;
  const int e = probe_field(c, field, "lbfast_field_probe_read", &nfields);
  if (e) return e;
  const lbfast_ctx_desc &d = c->d;
  if (value_bytes != d.elem_bytes)
    return fail(gpuErrorInvalidValue, "device fields: probe read of field %d into %d-byte values (the field has "
                "%d-byte elements)", field, value_bytes, d.elem_bytes);
  const int st = lbfast_backend_probe_read(c->f[field].ptr, d.elem_bytes, nfields,
                                           static_cast<const int8_t *>(c->f[LBFAST_FIELD_ISFLUID].ptr), d.nx, d.ny,
                                           d.nz, d.nbuff, d.nxblock, d.nyblock, d.nzblock, npos, pos, values,
                                           isfluid_values, reinterpret_cast<intptr_t>(c->stream));
  return st == 0 ? 0 : fail_rt(static_cast<gpuError_t>(st), "device fields: probe read of field %d", field);
}

extern "C" int lbfast_field_probe_write(intptr_t ctx, int what, int field, int npos, const int *pos,
                                        const void *values, int value_bytes, const int8_t *isfluid_values)
{
  Ctx *c = ctx_of(ctx);
  int nfields = 0;
  const int e = probe_field(c, field, "lbfast_field_probe_write", &nfields);
  if (e) return e;
  const lbfast_ctx_desc &d = c->d;
  if (value_bytes != d.elem_bytes)
    return fail(gpuErrorInvalidValue, "device fields: probe write of %d-byte values into field %d (the field has "
                "%d-byte elements)", value_bytes, field, d.elem_bytes);
  const int st = lbfast_backend_probe_write(what, c->f[field].ptr, d.elem_bytes, nfields,
                                            static_cast<int8_t *>(c->f[LBFAST_FIELD_ISFLUID].ptr), d.nx, d.ny, d.nz,
                                            d.nbuff, d.nxblock, d.nyblock, d.nzblock, npos, pos, values,
                                            isfluid_values, reinterpret_cast<intptr_t>(c->stream));
  return st == 0 ? 0 : fail_rt(static_cast<gpuError_t>(st), "device fields: probe write (%d) of field %d", what, field);
}
