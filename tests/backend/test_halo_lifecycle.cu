/* tests/backend/test_halo_lifecycle.cu: unit test of the life cycle of the halo exchange of the
   C++ CUDA backend (backends/cuda/lbfast_halo_cuda.cu, docs/CUDA_CPP_BACKEND.md). Built and run by
   tests/backend/run_unit_tests.sh in a tree whose defines.h is in the scope of LBFAST_BACKEND=cuda_cpp.
   Checks: complete creation and release (device memory back to its value), partial initialization
   (the second allocation fails: the first one is freed, no handle, no stale CUDA error), a rank
   without MPI directions (all periodic: no buffers, the work runs), null handles and descriptors (the
   handle is 0 after any refusal), invalid descriptors, field addresses (host memory, a third
   address). One PASS/FAIL line each and a SUMMARY line; exit status 1 if any check fails.
   The checks of the device memory read it after a synchronization of the device, and run after a
   warm-up that pays the one-time costs of the GPU runtime first (see test_fields_lifecycle.cu). */
#include "backends/common/lbfast_gpu_runtime.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backends/lbfast_backend.h"
#include "defines.h"
#include "backends/common/lbfast_precision.h"
#include "backends/common/lbfast_halo_desc_check.h"

static int nfail = 0, npass = 0;

static void check(bool ok, const char *what, const char *detail = "")
{
  printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail[0] ? ": " : "", detail);
  if (ok) ++npass; else ++nfail;
}

static const char *text(int status)
{
  static char buf[401];
  lbfast_backend_status_text(status, buf, 400);
  buf[400] = '\0';
  for (int q = 399; q >= 0 && buf[q] == ' '; --q) buf[q] = '\0';
  return buf;
}

/* free device memory once the device has completed its work; a failed call is a failed check */
static size_t free_mem()
{
  size_t f = 0, t = 0;
  const gpuError_t e1 = gpuDeviceSynchronize();
  const gpuError_t e2 = gpuMemGetInfo(&f, &t);
  if (e1 != gpuSuccess || e2 != gpuSuccess) {
    char det[120];
    snprintf(det, sizeof(det), "synchronization status %d, memory information status %d", static_cast<int>(e1),
             static_cast<int>(e2));
    check(false, "reading of the free device memory", det);
  }
  return f;
}

/* Descriptor of a rank of n nodes per axis, ncomp components; the directions with a nonzero
   component along the axes flagged in mpi[3] are MPI messages, the others periodic copies */
static void make_desc(lbfast_halo_desc *d, const int n[3], int ncomp, int dev, const int mpi[3])
{
  memset(d, 0, sizeof(*d));
  d->struct_bytes = static_cast<int>(sizeof(*d));
  d->nx = n[0];
  d->ny = n[1];
  d->nz = n[2];
  d->nxblock = n[0] / 8 + 2;
  d->nyblock = n[1] / 8 + 2;
  d->nzblock = n[2] / 8 + 2;
  d->ncomp = ncomp;
  d->elem_bytes = static_cast<int>(sizeof(lbfast_store_t));
  d->device = dev;
  int64_t so = 0, ro = 0;
  for (int l = 1; l <= LBFAST_HALO_NDIR; ++l) {
    const int m = l - 1;
    lbfast_halo_expected_box(l, 1, n, d->send_box[m]);
    lbfast_halo_expected_box(l, 0, n, d->recv_box[m]);
    bool msg = false;
    for (int a = 0; a < 3; ++a)
      if (mpi[a] && lbfast_halo_dir[l][a] != 0) msg = true;
    if (msg) {
      d->send[m] = d->recv[m] = 1;
      d->send_offset[m] = so;
      so += lbfast_halo_box_nodes(d->send_box[m]) * ncomp;
      d->recv_offset[m] = ro;
      ro += lbfast_halo_box_nodes(d->recv_box[m]) * ncomp;
    } else {
      d->periodic[m] = 1;
      d->send_offset[m] = d->recv_offset[m] = -1;
      for (int a = 0; a < 3; ++a) d->wrap[m][a] = lbfast_halo_dir[l][a] != 0 ? 1 : 0;
    }
  }
  d->send_count = so;
  d->recv_count = ro;
}

/* One exchange without MPI: pack, send_ready, periodic, unpack, synchronize */
static int exchange(intptr_t h, lbfast_store_t *field)
{
  int st = lbfast_halo_pack(h, field);
  if (!st) st = lbfast_halo_send_ready(h);
  if (!st) st = lbfast_halo_periodic(h, field);
  if (!st) st = lbfast_halo_unpack(h, field);
  if (!st) st = lbfast_halo_synchronize(h);
  return st;
}

int main()
{
  int dev = -1;
  (void)gpuGetDevice(&dev);
  /* 128^3 nodes: every buffer exceeds the 2 MiB granularity of the device allocator, so that an
     allocation and its release show in cudaMemGetInfo */
  const int n[3] = {128, 128, 128}, ncomp = 10;
  const int z_only[3] = {0, 0, 1}, none[3] = {0, 0, 0}, all[3] = {1, 1, 1};
  const size_t nfield = static_cast<size_t>(n[0] / 8 + 2) * (n[1] / 8 + 2) * (n[2] / 8 + 2) * 512 * ncomp;
  lbfast_store_t *field = nullptr, *field2 = nullptr, *field3 = nullptr;
  char det[300];
  lbfast_halo_desc d;
  /* warm-up (as in test_fields_lifecycle.cu): the fields of the test, then one creation, exchange and
     release of the 2x2x2 rank of check 1, not measured, every status checked; the memory that the GPU
     runtime keeps after this first cycle (the code object of the halo kernels, 2 MiB on an MI250X GCD:
     LUMI, job 24517401) is printed, not checked */
  gpuError_t ew = gpuMalloc(&field, nfield * sizeof(lbfast_store_t));
  if (ew == gpuSuccess) ew = gpuMalloc(&field2, nfield * sizeof(lbfast_store_t));
  if (ew == gpuSuccess) ew = gpuMalloc(&field3, nfield * sizeof(lbfast_store_t));
  if (ew == gpuSuccess) ew = gpuMemset(field, 0, nfield * sizeof(lbfast_store_t));
  if (ew == gpuSuccess) ew = gpuDeviceSynchronize();
  {
    make_desc(&d, n, ncomp, dev, all);
    const size_t w0 = free_mem();
    intptr_t hw = 0;
    int sw = ew == gpuSuccess ? lbfast_halo_create(&d, 0, &hw) : -1;
    if (sw == 0) sw = exchange(hw, field);
    const int sw2 = lbfast_halo_destroy(hw);
    const size_t w1 = free_mem();
    snprintf(det, sizeof(det), "fields status %d, exchange status %d, release status %d; %lld bytes of device memory "
             "kept by the GPU runtime after the first cycle (printed, not checked)", static_cast<int>(ew), sw, sw2,
             static_cast<long long>(w0) - static_cast<long long>(w1));
    check(ew == gpuSuccess && sw == 0 && sw2 == 0, "warm-up: the fields of the test and one unmeasured exchange, every "
          "status", det);
  }

  /* 1. complete creation and release, rank of a 2x2x2 decomposition (26 MPI directions) */
  make_desc(&d, n, ncomp, dev, all);
  size_t f0 = free_mem();
  intptr_t h = 0;
  int st = lbfast_halo_create(&d, 0, &h);
  snprintf(det, sizeof(det), "status %d, handle %s, buffers %lld + %lld elements", st, h ? "set" : "0",
           static_cast<long long>(d.send_count), static_cast<long long>(d.recv_count));
  check(st == 0 && h != 0, "create (26 MPI directions)", det);
  size_t f1 = free_mem();
  snprintf(det, sizeof(det), "%zu bytes", f0 - f1);
  check(f1 < f0, "create: device memory taken", det);
  int loc = 0;
  st = lbfast_halo_buffer_location(h, &loc);
  check(st == 0 && loc == 1, "buffer location 1 (device memory)");
  int seg_ok = 1;
  for (int l = 1; l <= LBFAST_HALO_NDIR; ++l)
    for (int which = 0; which <= 1; ++which) {
      void *a = nullptr;
      int64_t c = -1;
      st = lbfast_halo_segment(h, which, l, &a, &c);
      const int m = l - 1;
      const bool present = which == 0 ? d.send[m] : d.recv[m];
      const int64_t expect = present ? lbfast_halo_box_nodes(which == 0 ? d.send_box[m] : d.recv_box[m]) * ncomp : 0;
      if (st != 0 || (a != nullptr) != present || c != expect) seg_ok = 0;
      if (present) {
        gpuPointerAttributes attr;
        if (gpuPointerGetAttributes(&attr, a) != gpuSuccess || attr.type != gpuMemoryTypeDevice) seg_ok = 0;
      }
    }
  check(seg_ok, "segments: device addresses and lengths of the 26 MPI directions");
  st = exchange(h, field);
  check(st == 0, "exchange without MPI (pack, send_ready, periodic, unpack, synchronize)", text(st));
  st = lbfast_halo_destroy(h);
  size_t f2 = free_mem();
  snprintf(det, sizeof(det), "status %d, free before %zu, after %zu", st, f0, f2);
  check(st == 0 && f2 == f0, "destroy: device memory back to its value", det);

  /* 1b. rank of a 1x1x2 decomposition: 18 MPI directions, 8 periodic copies */
  make_desc(&d, n, ncomp, dev, z_only);
  f0 = free_mem();
  st = lbfast_halo_create(&d, 0, &h);
  int nseg = 0, nnull = 0;
  for (int l = 1; l <= LBFAST_HALO_NDIR; ++l) {
    void *a1 = nullptr, *a2 = nullptr;
    int64_t c1 = -1, c2 = -1;
    lbfast_halo_segment(h, 0, l, &a1, &c1);
    lbfast_halo_segment(h, 1, l, &a2, &c2);
    if (a1 && a2 && c1 > 0 && c2 > 0) ++nseg;
    if (!a1 && !a2 && c1 == 0 && c2 == 0) ++nnull;
  }
  snprintf(det, sizeof(det), "status %d, %d directions with segments, %d without", st, nseg, nnull);
  check(st == 0 && nseg == 18 && nnull == 8, "create (18 MPI directions, 8 periodic copies)", det);
  if (st == 0) st = exchange(h, field);
  check(st == 0, "exchange of the 1x1x2 rank without MPI", text(st));
  st = lbfast_halo_destroy(h);
  f2 = free_mem();
  snprintf(det, sizeof(det), "status %d, free before %zu, after %zu", st, f0, f2);
  check(st == 0 && f2 == f0, "destroy of the 1x1x2 rank: device memory back to its value", det);

  /* 2. partial initialization: the send buffer is allocated, the receive buffer cannot be */
  make_desc(&d, n, ncomp, dev, all);
  d.recv_count = static_cast<int64_t>(1) << 40; /* 4 TiB or more of stored reals: cudaMalloc fails */
  f0 = free_mem();
  h = 12345;
  st = lbfast_halo_create(&d, 0, &h);
  const gpuError_t last = gpuGetLastError(); /* read at once: no call in between */
  f1 = free_mem();
  snprintf(det, sizeof(det), "status %d, handle %ld, free before %zu, after %zu, " LBFAST_GPU_PREFIX "GetLastError %d; text: %s", st,
           static_cast<long>(h), f0, f1, static_cast<int>(last), text(st));
  check(st == static_cast<int>(gpuErrorMemoryAllocation) && h == 0 && f1 == f0 && last == gpuSuccess,
        "create with a failing second allocation: first buffer freed, no handle, no stale error", det);
  /* the next exchange works: no error of the failed allocation is reported by a launch check */
  make_desc(&d, n, ncomp, dev, z_only);
  st = lbfast_halo_create(&d, 0, &h);
  if (st == 0) st = exchange(h, field);
  check(st == 0, "valid create and exchange after the failed one", text(st));
  lbfast_halo_destroy(h);

  /* 3. a rank without MPI directions (one rank: 26 periodic copies) */
  make_desc(&d, n, ncomp, dev, none);
  f0 = free_mem();
  st = lbfast_halo_create(&d, 0, &h);
  int64_t c = -1;
  void *a = reinterpret_cast<void *>(1);
  const int st2 = lbfast_halo_segment(h, 0, 1, &a, &c);
  snprintf(det, sizeof(det), "status %d, buffers %lld + %lld, segment 1: %p %lld", st,
           static_cast<long long>(d.send_count), static_cast<long long>(d.recv_count), a, static_cast<long long>(c));
  check(st == 0 && st2 == 0 && d.send_count == 0 && d.recv_count == 0 && a == nullptr && c == 0,
        "create without MPI directions: no buffers, null segments", det);
  st = exchange(h, field);
  check(st == 0, "exchange with 26 periodic copies only", text(st));
  st = lbfast_halo_destroy(h);
  f1 = free_mem();
  check(st == 0 && f1 == f0, "destroy without buffers: device memory back to its value");

  /* 4. null handles and arguments */
  int ok = 1, s;
  s = lbfast_halo_buffer_location(0, &loc); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_segment(0, 0, 1, &a, &c); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_pack(0, field); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_send_ready(0); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_periodic(0, field); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_unpack(0, field); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_synchronize(0); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  s = lbfast_halo_poison(0, field, 1, 0); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  int64_t cnt = -1;
  s = lbfast_halo_count(0, field, 1, 0, &cnt); ok &= s == static_cast<int>(gpuErrorInvalidResourceHandle);
  snprintf(det, sizeof(det), "last text: %s", text(s));
  check(ok, "every function refuses a null handle", det);
  check(lbfast_halo_destroy(0) == 0, "destroy of a null handle does nothing");
  h = 777;
  s = lbfast_halo_create(nullptr, 0, &h);
  snprintf(det, sizeof(det), "status %d, handle %ld; %s", s, static_cast<long>(h), text(s));
  check(s == static_cast<int>(gpuErrorInvalidValue) && h == 0,
        "create without a descriptor refused, handle set to 0", det);
  s = lbfast_halo_create(&d, 0, nullptr);
  check(s == static_cast<int>(gpuErrorInvalidValue), "create without a handle refused", text(s));

  /* 5. invalid descriptors: refused before any allocation */
  f0 = free_mem();
  make_desc(&d, n, ncomp, dev, z_only);
  d.struct_bytes -= 8;
  s = lbfast_halo_create(&d, 0, &h);
  check(s == static_cast<int>(gpuErrorInvalidValue) && h == 0, "descriptor of another size refused", text(s));
  make_desc(&d, n, ncomp, dev, z_only);
  d.periodic[0] = 0; /* direction 1 neither received nor copied */
  s = lbfast_halo_create(&d, 0, &h);
  check(s == static_cast<int>(gpuErrorInvalidValue) && h == 0, "direction without data refused", text(s));
  make_desc(&d, n, ncomp, dev, z_only);
  d.recv_box[4][4] += 1;
  s = lbfast_halo_create(&d, 0, &h);
  check(s == static_cast<int>(gpuErrorInvalidValue) && h == 0, "wrong receive box refused", text(s));
  make_desc(&d, n, ncomp, dev, z_only);
  d.device = dev + 1;
  s = lbfast_halo_create(&d, 0, &h);
  check(s != 0 && h == 0, "descriptor of another GPU refused", text(s));
  f1 = free_mem();
  check(f1 == f0, "no device memory taken by the refused descriptors");

  /* 6. field addresses */
  make_desc(&d, n, ncomp, dev, z_only);
  st = lbfast_halo_create(&d, 0, &h);
  lbfast_store_t *hostf = static_cast<lbfast_store_t *>(malloc(nfield * sizeof(lbfast_store_t)));
  s = lbfast_halo_pack(h, hostf);
  check(s != 0 && gpuGetLastError() == gpuSuccess, "host memory as the field refused", text(s));
  s = lbfast_halo_pack(h, field);
  if (!s) s = lbfast_halo_send_ready(h);
  if (!s) s = lbfast_halo_pack(h, field2);
  if (!s) s = lbfast_halo_send_ready(h);
  check(s == 0, "the two buffers of the double buffering accepted", text(s));
  s = lbfast_halo_pack(h, field3);
  check(s != 0, "a third field address refused", text(s));
  st = lbfast_halo_destroy(h);
  check(st == 0, "destroy after refused calls");
  free(hostf);

  (void)gpuFree(field);
  (void)gpuFree(field2);
  (void)gpuFree(field3);
  printf("SUMMARY %d passed, %d failed\n", npass, nfail);
  return nfail == 0 ? 0 : 1;
}
