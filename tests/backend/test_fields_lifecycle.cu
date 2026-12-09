/* tests/backend/test_fields_lifecycle.cu: unit test of the context and of the device fields of the
   C++ CUDA backend (backends/cuda/lbfast_fields_cuda.cu, backends/lbfast_backend.h, "Context and
   device fields"). Built and run by tests/backend/run_unit_tests.sh.
   Checks: identifiers; creation and release (device memory back to its value); allocation of every
   field and its fill modes; sizes, element sizes, memory type; whole-field transfers bit for bit,
   counted per field, direction and kind; refusals (null context, unknown or unallocated field,
   wrong size or element size or kind, double allocation, invalid descriptors); a failed allocation
   (nothing left, no pending error); the layout codes of every kind of field, and one corrupted
   element found; a context with its own stream; destruction refused while a halo exchange is
   attached. One PASS/FAIL line each and a SUMMARY line; exit status 1 if any check fails. */
#include "backends/common/lbfast_gpu_runtime.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "defines.h"
#include "backends/lbfast_backend.h"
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

static size_t free_mem()
{
  size_t f = 0, t = 0;
  (void)gpuMemGetInfo(&f, &t);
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
  d.elem_bytes = 4;
  d.isf_bytes = 1;
  d.print_bytes = 4;
  if (stepskip > 0) {
    d.stepskip = stepskip;
    d.nxskip = d.nyskip = d.nzskip = n / stepskip;
  }
  d.stream_mode = stream_mode;
  d.stream = 0;
  return d;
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
  } else {
    const int nc = field == LBFAST_FIELD_FORCES ? 3 : 10;
    uint32_t *p = static_cast<uint32_t *>(h);
    int64_t o = 0;
    for (int b = 1; b <= nb; ++b)
      for (int c = 1; c <= nc; ++c)
        for (int kk = 1; kk <= T; ++kk)
          for (int jj = 1; jj <= T; ++jj)
            for (int ii = 1; ii <= T; ++ii) p[o++] = code_tiled(field, ii, jj, kk, c, b);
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
  check(s == 0 && ids[0] == 1 && ids[1] == 2 && ids[2] == 3 && ids[3] == 4 && ids[4] == 5 && ids[5] == 6,
        "identifier table 1..6 in the documented order");

  /* creation, allocation, release */
  lbfast_ctx_desc d = make_desc(dev, n, skip, 0);
  const size_t f0 = free_mem();
  intptr_t c = 0;
  s = lbfast_ctx_create(&d, &c);
  check(s == 0 && c != 0, "create (128^3, output grid 64^3, the caller's stream)", text(s));
  const int fill[LBFAST_NFIELDS + 1] = {0, 0, 0, 0, 1, 1, 2};
  int64_t sum = 0;
  bool ok = true;
  for (int f = 1; f <= LBFAST_NFIELDS; ++f) {
    s = lbfast_field_alloc(c, f, fill[f], 0x7fc0beef);
    int64_t bytes = 0;
    int elem = 0, mtype = 0, mdev = -1;
    if (s == 0) s = lbfast_field_info(c, f, &bytes, &elem, &mtype, &mdev);
    const int nb = d.nxblock * d.nyblock * d.nzblock;
    const int64_t expect = f <= 2 ? 512LL * 10 * nb * 4
                         : f == 3 ? static_cast<int64_t>(n + 2) * (n + 2) * (n + 2)
                         : f == 4 ? 512LL * 3 * nb * 4
                         : f == 5 ? 4LL * (n / skip) * (n / skip) * (n / skip)
                                  : 12LL * (n / skip) * (n / skip) * (n / skip);
    if (s != 0 || bytes != expect || elem != (f == 3 ? 1 : 4) || mtype != 2 || mdev != dev) ok = false;
    sum += bytes;
  }
  const size_t f1 = free_mem();
  snprintf(det, sizeof(det), "%lld bytes of fields, %zu bytes taken", static_cast<long long>(sum), f0 - f1);
  check(ok && f0 - f1 >= static_cast<size_t>(sum) && f0 - f1 <= static_cast<size_t>(sum) + 16u * 2097152u,
        "allocation of the six fields: sizes, element sizes, device memory of this GPU", det);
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
    const int r1 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, h, bytes - 4, 4, 0);
    const int r2 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, h, bytes, 1, 0);
    const int r3 = lbfast_field_upload(c, 0, h, bytes, 4, 0);
    const int r4 = lbfast_field_upload(c, 7, h, bytes, 4, 0);
    const int r5 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, h, bytes, 4, 2);
    const int r6 = lbfast_field_upload(c, LBFAST_FIELD_HFIELDS_FLIP, nullptr, bytes, 4, 0);
    const int r7 = lbfast_field_alloc(c, LBFAST_FIELD_HFIELDS_FLIP, 0, 0);
    snprintf(det, sizeof(det), "wrong size: %s", text(r1));
    check(r1 && r2 && r3 && r4 && r5 && r6 && r7,
          "wrong size, element size, field id (0, 7), kind, null host array, double allocation refused", det);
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
  check(ok, "layout codes of the six fields: 0 mismatches, 1 after corrupting one element");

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
  lbfast_ctx_desc bad[8];
  for (int q = 0; q < 8; ++q) bad[q] = make_desc(dev, n, skip, 0);
  bad[0].struct_bytes -= 8;
  bad[1].nx = 100;
  bad[2].nyblock += 1;
  bad[3].nhfields = 9;
  bad[4].elem_bytes = 8;
  bad[5].nxskip = n;
  bad[6].stream_mode = 2;
  bad[7].nbuff = 0;
  ok = true;
  for (int q = 0; q < 8; ++q) {
    c = 99;
    s = lbfast_ctx_create(&bad[q], &c);
    if (s == 0 || c != 0) ok = false;
    if (q == 1) snprintf(det, sizeof(det), "%s", text(s));
  }
  c = 99;
  check(ok && lbfast_ctx_create(nullptr, &c) != 0 && c == 0 && free_mem() == f3,
        "invalid descriptors refused, handle 0, nothing allocated", det);

  /* a failed allocation leaves nothing */
  lbfast_ctx_desc big = make_desc(dev, 1024, 0, 0); /* moments: 45 GB */
  s = lbfast_ctx_create(&big, &c);
  const size_t f4 = free_mem();
  const int ra = lbfast_field_alloc(c, LBFAST_FIELD_HFIELDS_FLIP, 0, 0);
  const gpuError_t last = gpuGetLastError();
  const int rb = lbfast_field_alloc(c, LBFAST_FIELD_ISFLUID, 1, 0);
  snprintf(det, sizeof(det), "status %d (%s), pending error %d", ra, text(ra), static_cast<int>(last));
  check(s == 0 && ra == static_cast<int>(gpuErrorMemoryAllocation) && last == gpuSuccess && rb == 0 &&
        lbfast_field_device_address(c, LBFAST_FIELD_HFIELDS_FLIP, &a) != 0,
        "allocation of the 45 GB moments of 1024^3 fails: field absent, no pending error, the next allocation works", det);
  lbfast_field_free(c, LBFAST_FIELD_ISFLUID);
  check(free_mem() == f4, "device memory back after the failed and the freed allocation");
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
  check(s == 0 && free_mem() == f3, "own stream destroyed with the context, memory back");

  printf("SUMMARY %d passed, %d failed\n", npass, nfail);
  return nfail == 0 ? 0 : 1;
}
