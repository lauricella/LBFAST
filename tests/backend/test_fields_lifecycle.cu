/* tests/backend/test_fields_lifecycle.cu: unit test of the context and of the device fields of the
   C++ CUDA backend (backends/cuda/lbfast_fields_cuda.cu, backends/lbfast_backend.h, "Context and
   device fields"). Built and run by tests/backend/run_unit_tests.sh.
   Checks: identifiers; creation and release (device memory back to its value); allocation of every
   field and its fill modes; sizes, element sizes, memory type; whole-field transfers bit for bit,
   counted per field, direction and kind; refusals (null context, unknown or unallocated field,
   wrong size or element size or kind, double allocation, invalid descriptors); a failed allocation
   (nothing left, no pending error); the layout codes of every kind of field, and one corrupted
   element found; a context with its own stream; destruction refused while a halo exchange is
   attached. One PASS/FAIL line each and a SUMMARY line; exit status 1 if any check fails.
   The checks of the device memory read it after a synchronization of the device, and run after a
   warm-up (warm_up below) that pays the one-time costs of the GPU runtime first. */
#include "backends/common/lbfast_gpu_runtime.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "defines.h"
#include "backends/lbfast_backend.h"
#include "backends/common/lbfast_precision.h"
#include "backends/cuda/lbfast_ctx_cuda.h"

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

static const int T = GPUTILEX; /* 8 x 8 x 8 tiles (checked by the backend) */

static lbfast_ctx_desc make_desc(int dev, int n, int stepskip, int stream_mode)
{
  lbfast_ctx_desc d;
  memset(&d, 0, sizeof(d));
  d.struct_bytes = static_cast<int>(sizeof(d));
  d.device = dev;
  d.nx = d.ny = d.nz = n;
  d.nbuff = 1;
  d.nxblock = d.nyblock = d.nzblock = n / T + 2;
  d.nhfields = 10;
  d.nforces = 3;
  d.elem_bytes = static_cast<int>(sizeof(lbfast_store_t));
  d.isf_bytes = 1;
  d.print_bytes = 4;
  if (stepskip > 0) {
    d.stepskip = stepskip;
    d.nxskip = d.nyskip = d.nzskip = n / stepskip;
  }
  d.stream_mode = stream_mode;
  d.abi_version = LBFAST_ABI_VERSION;
  d.real_bytes = static_cast<int>(sizeof(lbfast_real_t));
  d.host_elem_bytes = d.elem_bytes;
  d.stream = 0;
  return d;
}

/* Warm-up, before the first reading of the free memory: one cycle of the operations that the checks
   below measure, itself not measured, every status checked. A GPU runtime keeps device memory, once per
   process, at the first use of some of its features: with ROCm 6.3.4 on an MI250X GCD (LUMI, job
   24517401) 146 MiB at the first work submitted to the GPU, 2 MiB at the first launch of a kernel of each
   translation unit (its code object), 2 MiB for the first stream created, 4 MiB at the first copy from
   pageable memory; CUDA 12.2 and later also load the code of a module at the first launch of one of its
   kernels. Without the warm-up the checks of the memory given back would count that memory as the
   backend's. The memory kept by the warm-up is printed, not checked. An allocation that the backend made
   once and never freed would be hidden by the warm-up: tests/backend/amd/alloc_balance.cu (HIP on AMD)
   and run_unit_tests.sh --sanitizer (CUDA) look for it. */
static void warm_up(int dev, int n, int skip, const int *fill)
{
  const char *stage = "";
  const size_t w0 = free_mem();
  /* a context on the caller's stream: every field with the fill modes of the checks, a transfer of each
     field in both directions, the count and code kernels, the release */
  lbfast_ctx_desc d = make_desc(dev, n, skip, 0);
  intptr_t c = 0;
  int st = lbfast_ctx_create(&d, &c);
  if (st) stage = "create";
  for (int f = 1; f <= LBFAST_NFIELDS && st == 0; ++f) {
    st = lbfast_field_alloc(c, f, fill[f], 0x7fc0beef);
    if (st) stage = "allocation";
  }
  for (int f = 1; f <= LBFAST_NFIELDS && st == 0; ++f) {
    int64_t bytes = 0;
    int elem = 0, mt = 0, md = -1;
    st = lbfast_field_info(c, f, &bytes, &elem, &mt, &md);
    void *h = st == 0 ? calloc(static_cast<size_t>(bytes), 1) : nullptr;
    if (st == 0 && h == nullptr) st = -1;
    if (st == 0) st = lbfast_field_upload(c, f, h, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    if (st == 0) st = lbfast_field_download(c, f, h, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    free(h);
    if (st) stage = "transfer";
  }
  if (st == 0) {
    int64_t cnt = 0;
    st = lbfast_field_count(c, LBFAST_FIELD_FORCES, 0, &cnt);
    if (st == 0) st = lbfast_field_check_codes(c, LBFAST_FIELD_FORCES, &cnt);
    if (st) stage = "count and codes";
  }
  const int sd = lbfast_ctx_destroy(c);
  if (st == 0 && sd != 0) {
    st = sd;
    stage = "destroy";
  }
  /* a context with its own stream, as the last checks */
  if (st == 0) {
    lbfast_ctx_desc ds = make_desc(dev, 64, 0, 1);
    const size_t nb = static_cast<size_t>(66) * 66 * 66;
    int8_t *h = static_cast<int8_t *>(calloc(nb, 1));
    c = 0;
    st = h == nullptr ? -1 : lbfast_ctx_create(&ds, &c);
    if (st == 0) st = lbfast_field_alloc(c, LBFAST_FIELD_ISFLUID, 1, 0);
    if (st == 0) st = lbfast_field_upload(c, LBFAST_FIELD_ISFLUID, h, static_cast<int64_t>(nb), 1, 0);
    if (st == 0) st = lbfast_field_download(c, LBFAST_FIELD_ISFLUID, h, static_cast<int64_t>(nb), 1, 0);
    if (st == 0) st = lbfast_ctx_synchronize(c, 0);
    const int sd2 = lbfast_ctx_destroy(c);
    if (st == 0) st = sd2;
    if (st) stage = "own stream";
    free(h);
  }
  const size_t w1 = free_mem();
  char det[500];
  snprintf(det, sizeof(det), "%s%s%s%lld bytes of device memory kept by the GPU runtime after the first cycle "
           "(printed, not checked)", st ? "failed at " : "", stage, st ? ", " : "",
           static_cast<long long>(w0) - static_cast<long long>(w1));
  if (st) snprintf(det + strlen(det), sizeof(det) - strlen(det), "; %s", text(st));
  check(st == 0, "warm-up: one unmeasured cycle of the operations below, every status", det);
}

/* The size of an allocation that no GPU can hold: the moments (one field: 512 nodes x 10 components x 4
   bytes per tile in single precision, 8 with 8-byte storage, n/8 + 2 tiles per axis) of the smallest cube, n a multiple of the tile, whose moments
   exceed the total memory of the GPU. 64-bit integers; false if a product would overflow or n would not
   fit an int. */
static bool impossible_size(int64_t total, int *n_out, int64_t *bytes_out)
{
  const int64_t per_tile = 512LL * 10 * static_cast<int64_t>(sizeof(lbfast_store_t));
  for (int64_t n = T; n <= INT_MAX - 2 * T; n += T) {
    const int64_t nb = n / T + 2;
    if (nb > INT64_MAX / nb || nb * nb > INT64_MAX / nb || nb * nb * nb > INT64_MAX / per_tile) return false;
    const int64_t b = nb * nb * nb * per_tile;
    if (b > total) {
      *n_out = static_cast<int>(n);
      *bytes_out = b;
      return true;
    }
  }
  return false;
}

/* codes of the layout probe (backends/lbfast_backend.h) */
static int64_t m23(int64_t x)
{
  const int64_t m = x % 8388608;
  return m < 0 ? m + 8388608 : m;
}
static uint32_t code_tiled(int field, int ii, int jj, int kk, int c, int b)
{
  return static_cast<uint32_t>((64 + field) * 8388608LL + m23(ii + 37LL * jj + 1369LL * kk + 50653LL * c + 1874161LL * b));
}

/* host array of the layout codes of field (Fortran order) */
static void *codes(const lbfast_ctx_desc &d, int field, int64_t bytes)
{
  void *h = malloc(static_cast<size_t>(bytes));
  const int nb = d.nxblock * d.nyblock * d.nzblock;
  if (field == LBFAST_FIELD_ISFLUID) {
    int8_t *p = static_cast<int8_t *>(h);
    int64_t o = 0;
    for (int k = 1 - d.nbuff; k <= d.nz + d.nbuff; ++k)
      for (int j = 1 - d.nbuff; j <= d.ny + d.nbuff; ++j)
        for (int i = 1 - d.nbuff; i <= d.nx + d.nbuff; ++i)
          p[o++] = static_cast<int8_t>(((i + d.nbuff) + 3 * (j + d.nbuff) + 7 * (k + d.nbuff)) % 200 - 100);
  } else if (field == LBFAST_FIELD_RHOPRINT) {
    uint32_t *p = static_cast<uint32_t *>(h);
    int64_t o = 0;
    for (int k = 1; k <= d.nzskip; ++k)
      for (int j = 1; j <= d.nyskip; ++j)
        for (int i = 1; i <= d.nxskip; ++i) p[o++] = static_cast<uint32_t>(69LL * 8388608LL + m23(i + 37LL * j + 1369LL * k));
  } else if (field == LBFAST_FIELD_VELPRINT) {
    uint32_t *p = static_cast<uint32_t *>(h);
    int64_t o = 0;
    for (int k = 1; k <= d.nzskip; ++k)
      for (int j = 1; j <= d.nyskip; ++j)
        for (int i = 1; i <= d.nxskip; ++i)
          for (int c = 1; c <= 3; ++c)
            p[o++] = static_cast<uint32_t>(70LL * 8388608LL + m23(c + 37LL * i + 1369LL * j + 50653LL * k));
  } else if (field == LBFAST_FIELD_ABCX || field == LBFAST_FIELD_ABCY || field == LBFAST_FIELD_ABCZ) {
    /* the ABC fields (nx,ny,nz) of the arithmetic size: the 32-bit code, or with 8-byte reals in both halves */
    uint32_t *p = static_cast<uint32_t *>(h);
    unsigned long long *q = static_cast<unsigned long long *>(h);
    int64_t o = 0;
    for (int k = 1; k <= d.nz; ++k)
      for (int j = 1; j <= d.ny; ++j)
        for (int i = 1; i <= d.nx; ++i) {
          const uint32_t w = static_cast<uint32_t>((64LL + field) * 8388608LL + m23(i + 37LL * j + 1369LL * k));
          if (sizeof(lbfast_real_t) == 8)
            q[o++] = (static_cast<unsigned long long>(w) << 32) | w;
          else
            p[o++] = w;
        }
  } else {
    /* elements of the storage size: the 32-bit code, or with 8-byte storage the code in both halves */
    const int nc = field == LBFAST_FIELD_FORCES ? 3 : 10;
    uint32_t *p = static_cast<uint32_t *>(h);
    unsigned long long *q = static_cast<unsigned long long *>(h);
    int64_t o = 0;
    for (int b = 1; b <= nb; ++b)
      for (int c = 1; c <= nc; ++c)
        for (int kk = 1; kk <= T; ++kk)
          for (int jj = 1; jj <= T; ++jj)
            for (int ii = 1; ii <= T; ++ii) {
              const uint32_t w = code_tiled(field, ii, jj, kk, c, b);
              if (sizeof(lbfast_store_t) == 8)
                q[o++] = (static_cast<unsigned long long>(w) << 32) | w;
              else
                p[o++] = w;
            }
  }
  return h;
}

int main()
{
  int dev = -1;
  (void)gpuGetDevice(&dev);
  char det[400];
  const int n = 128, skip = 2;
  int s;

  /* identifiers */
  int ids[LBFAST_NFIELDS];
  s = lbfast_field_id_table(LBFAST_NFIELDS, ids);
  check(s == 0 && ids[0] == 1 && ids[1] == 2 && ids[2] == 3 && ids[3] == 4 && ids[4] == 5 && ids[5] == 6 &&
            ids[6] == 7 && ids[7] == 8 && ids[8] == 9 && LBFAST_NFIELDS == 9,
        "identifier table 1..9 in the documented order");

  /* creation, allocation, release */
  const int fill[LBFAST_NFIELDS + 1] = {0, 0, 0, 0, 1, 1, 2, 0, 0, 0};
  warm_up(dev, n, skip, fill);
  lbfast_ctx_desc d = make_desc(dev, n, skip, 0);
  const size_t f0 = free_mem();
  intptr_t c = 0;
  s = lbfast_ctx_create(&d, &c);
  check(s == 0 && c != 0, "create (128^3, output grid 64^3, the caller's stream)", text(s));
  int64_t sum = 0;
  bool ok = true;
  for (int f = 1; f <= LBFAST_NFIELDS; ++f) {
    s = lbfast_field_alloc(c, f, fill[f], 0x7fc0beef);
    int64_t bytes = 0;
    int elem = 0, mtype = 0, mdev = -1;
    if (s == 0) s = lbfast_field_info(c, f, &bytes, &elem, &mtype, &mdev);
    const int nb = d.nxblock * d.nyblock * d.nzblock;
    /* moments and forces in the storage type of the build, isfluid 1 byte, the output arrays 4 bytes, the ABC
       fields (7-9, MULTIHIT) n^3 reals of the arithmetic type */
    const int64_t expect = f <= 2 ? 512LL * 10 * nb * static_cast<int64_t>(sizeof(lbfast_store_t))
                         : f == 3 ? static_cast<int64_t>(n + 2) * (n + 2) * (n + 2)
                         : f == 4 ? 512LL * 3 * nb * static_cast<int64_t>(sizeof(lbfast_store_t))
                         : f == 5 ? 4LL * (n / skip) * (n / skip) * (n / skip)
                         : f == 6 ? 12LL * (n / skip) * (n / skip) * (n / skip)
                                  : static_cast<int64_t>(n) * n * n * static_cast<int64_t>(sizeof(lbfast_real_t));
    const int expect_elem = f == 3 ? 1 : (f >= 7 ? static_cast<int>(sizeof(lbfast_real_t))
                                                 : (f >= 5 ? 4 : static_cast<int>(sizeof(lbfast_store_t))));
    if (s != 0 || bytes != expect || elem != expect_elem || mtype != 2 || mdev != dev) ok = false;
    sum += bytes;
  }
  const size_t f1 = free_mem();
  snprintf(det, sizeof(det), "%lld bytes of fields, %zu bytes taken", static_cast<long long>(sum), f0 - f1);
  check(ok && f0 - f1 >= static_cast<size_t>(sum) && f0 - f1 <= static_cast<size_t>(sum) + 16u * 2097152u,
        "allocation of the nine fields: sizes, element sizes, device memory of this GPU", det);
  int64_t fb = 0, fr = 0, to = 0;
  s = lbfast_ctx_memory(c, &fb, &fr, &to);
  check(s == 0 && fb == sum && fr > 0 && to > fr, "context memory report");
  int64_t cnt = 0;
  s = lbfast_field_count(c, LBFAST_FIELD_FORCES, 0, &cnt);
  check(s == 0 && cnt == 512LL * 3 * d.nxblock * d.nyblock * d.nzblock, "forces zero-filled (fill mode 1)");
  s = lbfast_field_count(c, LBFAST_FIELD_VELPRINT, 0x7fc0beef, &cnt);
  check(s == 0 && cnt == 3LL * (n / skip) * (n / skip) * (n / skip), "velprint set to the pattern (fill mode 2)");

  /* transfers bit for bit, counted */
  ok = true;
  for (int f = 1; f <= LBFAST_NFIELDS; ++f) {
    int64_t bytes = 0;
    int elem = 0, mt = 0, md = 0;
    lbfast_field_info(c, f, &bytes, &elem, &mt, &md);
    unsigned char *h = static_cast<unsigned char *>(malloc(bytes)), *g = static_cast<unsigned char *>(malloc(bytes));
    for (int64_t q = 0; q < bytes; ++q) h[q] = static_cast<unsigned char>((q * 2654435761ULL + f) >> 13);
    memset(g, 0, bytes);
    s = lbfast_field_upload(c, f, h, bytes, elem, LBFAST_TRANSFER_PRODUCTIVE);
    if (s == 0) s = lbfast_field_download(c, f, g, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    if (s != 0 || memcmp(h, g, bytes) != 0) ok = false;
    int64_t p[4], q[4];
    lbfast_field_transfers(c, f, LBFAST_TRANSFER_PRODUCTIVE, p);
    lbfast_field_transfers(c, f, LBFAST_TRANSFER_DIAGNOSTIC, q);
    if (p[0] != 1 || p[1] != bytes || p[2] != 0 || p[3] != 0 || q[0] != 0 || q[1] != 0 || q[2] != 1 || q[3] != bytes)
      ok = false;
    free(h);
    free(g);
  }
  check(ok, "upload and download of every field bit for bit; counters per field, direction and kind");

  /* refusals */
  {
    int64_t bytes = 0;
    int elem = 0, mt = 0, md = 0;
    lbfast_field_info(c, LBFAST_FIELD_HFIELDS_FLIP, &bytes, &elem, &mt, &md);
    void *h = malloc(bytes);
    /* each call wrong in one argument only: the element size is the one of the field (elem) */
    const int r1 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, h, bytes - elem, elem, 0);
    const int r2 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, h, bytes, 1, 0);
    const int r3 = lbfast_field_upload(c, 0, h, bytes, elem, 0);
    const int r4 = lbfast_field_upload(c, LBFAST_NFIELDS + 1, h, bytes, elem, 0);
    const int r5 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, h, bytes, elem, 2);
    const int r6 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, nullptr, bytes, elem, 0);
    const int r7 = lbfast_field_alloc(c, LBFAST_FIELD_HFIELDS_FLIP, 0, 0);
    snprintf(det, sizeof(det), "wrong size: %s", text(r1));
    check(r1 && r2 && r3 && r4 && r5 && r6 && r7,
          "wrong size, element size, field id (0, LBFAST_NFIELDS + 1), kind, null host array, double allocation refused", det);
    int64_t p[4];
    lbfast_field_transfers(c, LBFAST_FIELD_HFIELDS_FLIP, 0, p);
    check(p[0] == 1, "refused transfers are not counted");
    s = lbfast_field_free(c, LBFAST_FIELD_RHOPRINT);
    const int r8 = lbfast_field_upload(c, LBFAST_FIELD_RHOPRINT, h, 4, 4, 0);
    const int r9 = lbfast_field_alloc(c, LBFAST_FIELD_RHOPRINT, 1, 0);
    snprintf(det, sizeof(det), "%s", text(r8));
    check(s == 0 && r8 != 0 && r9 == 0, "free, transfer of a freed field refused, allocation again", det);
    free(h);
    check(gpuGetLastError() == gpuSuccess, "no pending CUDA error after the refusals");
  }

  /* layout codes */
  ok = true;
  for (int f = 1; f <= LBFAST_NFIELDS; ++f) {
    int64_t bytes = 0, bad = -1, bad2 = -1;
    int elem = 0, mt = 0, md = 0;
    lbfast_field_info(c, f, &bytes, &elem, &mt, &md);
    void *h = codes(d, f, bytes);
    s = lbfast_field_upload(c, f, h, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    if (s == 0) s = lbfast_field_check_codes(c, f, &bad);
    static_cast<unsigned char *>(h)[bytes / 2] ^= 0x01;
    if (s == 0) s = lbfast_field_upload(c, f, h, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    if (s == 0) s = lbfast_field_check_codes(c, f, &bad2);
    if (s != 0 || bad != 0 || bad2 != 1) {
      ok = false;
      printf("  field %d: status %d, mismatches %lld, after one corrupted element %lld\n", f, s,
             static_cast<long long>(bad), static_cast<long long>(bad2));
    }
    free(h);
  }
  check(ok, "layout codes of the nine fields: 0 mismatches, 1 after corrupting one element");

  /* destruction refused while a halo exchange is attached */
  s = lbfast_ctx_attach(c, 1);
  const int r = lbfast_ctx_destroy(c);
  snprintf(det, sizeof(det), "%s", text(r));
  check(s == 0 && r != 0, "destroy refused with an attached halo exchange", det);
  s = lbfast_ctx_attach(c, -1);
  check(s == 0 && lbfast_ctx_attach(c, -1) != 0, "detach; a second detach refused");
  s = lbfast_ctx_destroy(c);
  const size_t f2 = free_mem();
  snprintf(det, sizeof(det), "free before %zu, after %zu", f0, f2);
  check(s == 0 && f2 == f0, "destroy: every field freed, device memory back to its value", det);

  /* null context */
  int64_t v[4], b = 0;
  int e1 = 0, e2 = 0, e3 = 0;
  void *a = nullptr;
  intptr_t st = 0;
  ok = lbfast_ctx_synchronize(0, 0) != 0 && lbfast_ctx_stream(0, &st) != 0 && lbfast_ctx_memory(0, &b, &b, &b) != 0 &&
       lbfast_field_alloc(0, 1, 0, 0) != 0 && lbfast_field_free(0, 1) != 0 &&
       lbfast_field_info(0, 1, &b, &e1, &e2, &e3) != 0 && lbfast_field_upload(0, 1, v, 8, 4, 0) != 0 &&
       lbfast_field_download(0, 1, v, 8, 4, 0) != 0 && lbfast_field_transfers(0, 1, 0, v) != 0 &&
       lbfast_field_device_address(0, 1, &a) != 0 && lbfast_field_fill(0, 1, 0) != 0 &&
       lbfast_field_count(0, 1, 0, &b) != 0 && lbfast_field_check_codes(0, 1, &b) != 0;
  check(ok && lbfast_ctx_destroy(0) == 0, "every function refuses a null context; destroying it does nothing",
        text(lbfast_field_alloc(0, 1, 0, 0)));

  /* invalid descriptors: refused before any allocation */
  const size_t f3 = free_mem();
  lbfast_ctx_desc bad[11];
  for (int q = 0; q < 11; ++q) bad[q] = make_desc(dev, n, skip, 0);
  bad[0].struct_bytes -= 8;
  bad[1].nx = 100;
  bad[2].nyblock += 1;
  bad[3].nhfields = 9;
  bad[4].elem_bytes = sizeof(lbfast_store_t) == 8 ? 4 : 8;   /* another storage size */
  bad[5].nxskip = n;
  bad[6].stream_mode = 2;
  bad[7].nbuff = 0;
  bad[8].abi_version = LBFAST_ABI_VERSION - 1; /* a caller built for another version of the C interface */
  bad[9].real_bytes = sizeof(lbfast_real_t) == 8 ? 4 : 8;   /* a caller computing in another precision */
  bad[10].host_elem_bytes = 2;                 /* host arrays of another element size */
  ok = true;
  for (int q = 0; q < 11; ++q) {
    c = 99;
    s = lbfast_ctx_create(&bad[q], &c);
    if (s == 0 || c != 0) ok = false;
    if (q == 1) snprintf(det, sizeof(det), "%s", text(s));
  }
  c = 99;
  check(ok && lbfast_ctx_create(nullptr, &c) != 0 && c == 0 && free_mem() == f3,
        "invalid descriptors refused, handle 0, nothing allocated", det);

  /* a failed allocation leaves nothing: moments larger than the whole GPU, sized from its total memory
     (a fixed 1024^3, 45 GB, fits the 64 GB of an MI250X GCD: LUMI, job 24502956) */
  size_t mfree = 0, mtotal = 0;
  const gpuError_t em = gpuMemGetInfo(&mfree, &mtotal);
  int nbig = 0;
  int64_t mom = 0;
  const bool sized = em == gpuSuccess && impossible_size(static_cast<int64_t>(mtotal), &nbig, &mom);
  snprintf(det, sizeof(det), "status %d, n %d, moments %lld bytes = %.4f x the total %zu", static_cast<int>(em), nbig,
           static_cast<long long>(mom), mtotal > 0 ? static_cast<double>(mom) / static_cast<double>(mtotal) : 0.0,
           mtotal);
  check(sized, "size of the impossible allocation: from the total memory of the GPU, larger than it, no overflow", det);
  int ra = -1, rb = -1;
  gpuError_t last = gpuSuccess;
  char rtext[401] = "not attempted";
  size_t f4 = 0;
  c = 0;
  s = -1;
  if (sized) {
    lbfast_ctx_desc big = make_desc(dev, nbig, 0, 0);
    s = lbfast_ctx_create(&big, &c);
    f4 = free_mem();
    ra = lbfast_field_alloc(c, LBFAST_FIELD_HFIELDS_FLIP, 0, 0);
    last = gpuGetLastError();                     /* read at once: no call in between */
    snprintf(rtext, sizeof(rtext), "%s", text(ra)); /* the message of this failure */
    rb = lbfast_field_alloc(c, LBFAST_FIELD_ISFLUID, 1, 0);
  }
  snprintf(det, sizeof(det), "n %d: status %d (%s), expected %d; pending error %d; next allocation %d", nbig, ra, rtext,
           static_cast<int>(gpuErrorMemoryAllocation), static_cast<int>(last), rb);
  check(s == 0 && ra == static_cast<int>(gpuErrorMemoryAllocation) && last == gpuSuccess && rb == 0 &&
        lbfast_field_device_address(c, LBFAST_FIELD_HFIELDS_FLIP, &a) != 0,
        "allocation of moments larger than the GPU fails with the out-of-memory status: field absent, no pending "
        "error, the next allocation works", det);
  if (sized) lbfast_field_free(c, LBFAST_FIELD_ISFLUID);
  const size_t f5 = free_mem();
  snprintf(det, sizeof(det), "free before %zu, after %zu", f4, f5);
  check(sized && f5 == f4, "device memory back after the failed and the freed allocation", det);
  lbfast_ctx_destroy(c);

  /* a context with its own stream */
  lbfast_ctx_desc ds = make_desc(dev, 64, 0, 1);
  s = lbfast_ctx_create(&ds, &c);
  if (s == 0) s = lbfast_ctx_stream(c, &st);
  if (s == 0) s = lbfast_field_alloc(c, LBFAST_FIELD_ISFLUID, 1, 0);
  int8_t hi[66 * 66 * 66], gi[66 * 66 * 66];
  for (int q = 0; q < 66 * 66 * 66; ++q) hi[q] = static_cast<int8_t>(q % 251 - 125);
  if (s == 0) s = lbfast_field_upload(c, LBFAST_FIELD_ISFLUID, hi, sizeof(hi), 1, 0);
  if (s == 0) s = lbfast_field_download(c, LBFAST_FIELD_ISFLUID, gi, sizeof(gi), 1, 0);
  if (s == 0) s = lbfast_ctx_synchronize(c, 0);
  snprintf(det, sizeof(det), "stream %p, %s", reinterpret_cast<void *>(st), text(s));
  check(s == 0 && st != 0 && memcmp(hi, gi, sizeof(hi)) == 0, "own stream: transfers bit for bit", det);
  s = lbfast_ctx_destroy(c);
  const size_t f6 = free_mem();
  snprintf(det, sizeof(det), "status %d, free before %zu, after %zu", s, f3, f6);
  check(s == 0 && f6 == f3, "own stream destroyed with the context, memory back", det);

  printf("SUMMARY %d passed, %d failed\n", npass, nfail);
  return nfail == 0 ? 0 : 1;
}
