/* tests/backend/amd/alloc_balance.cu: supplementary test, HIP on AMD only, of the balance of the device
   allocations and streams of the C++ backend (the sources of backends/cuda compiled by hipcc). Built
   and run by tests/backend/amd/run_alloc_balance.sh, in a tree whose defines.h is in the scope of
   hip_cpp.

   The linker (--wrap, see the script) routes every hipMalloc, hipFree, hipStreamCreateWithFlags and
   hipStreamDestroy made by the backend's objects through the counters below: live allocations, live
   bytes, streams created and destroyed. The test's own calls go to the __real_ functions and are not
   counted. Nothing of the backend is instrumented: no kernel, no source, no production path.

   Why: the memory checks of test_fields_lifecycle and test_halo_lifecycle run after a warm-up, which
   pays the one-time costs of the GPU runtime (LUMI, job 24517401: 146 MiB at the first work, 2 MiB per
   code object, 2 MiB for the first stream created, 4 MiB at the first pageable copy) but would also hide
   an allocation that the backend made once and never freed. This test counts every allocation from the
   first one on. On CUDA, run_unit_tests.sh --sanitizer (compute-sanitizer --leak-check full) plays this
   role; the backend is one source for both vendors.

   Cycles, in one process, each repeated NCYC times: the fields context of test_fields_lifecycle on the
   null stream, on a stream of the caller, and with its own stream; the halo exchange of a 2x2x2 and of a
   1x1x2 rank; then one failed allocation (moments larger than the GPU). Checks: every status; after every
   cycle no live allocation and no live byte, as many streams destroyed as created, no release of an
   unknown pointer, and calls counted (the wrapping is in effect); from the second cycle on, the free
   device memory after the release equal to the byte to the one after the first cycle (no cumulative
   loss); the failed allocation counted as failed, with the out-of-memory status. The memory kept by the
   first cycle of each kind is printed, not checked. One PASS/FAIL line each and a SUMMARY line; exit
   status 1 if any check fails. */
#if !defined(LBFAST_HIP_CPP) || defined(LBFAST_HIP_NVIDIA)
#error "alloc_balance.cu counts the calls of the HIP runtime on AMD: build it with run_alloc_balance.sh"
#endif
#include "backends/common/lbfast_gpu_runtime.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "defines.h"
#include "backends/lbfast_backend.h"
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

/* ---- the counters of the backend's calls (linker --wrap) ---- */
extern "C" {
hipError_t __real_hipMalloc(void **p, size_t n);
hipError_t __real_hipFree(void *p);
hipError_t __real_hipStreamCreateWithFlags(hipStream_t *s, unsigned int flags);
hipError_t __real_hipStreamDestroy(hipStream_t s);
}
struct Live {
  void *p;
  size_t n;
};
static const int MAXLIVE = 4096;
static Live live[MAXLIVE];
static int nlive = 0, overflow = 0;
static long long live_bytes = 0, n_malloc = 0, n_malloc_failed = 0, n_free = 0, n_free_null = 0, n_free_unknown = 0,
                 n_screate = 0, n_sdestroy = 0;

extern "C" hipError_t __wrap_hipMalloc(void **p, size_t n)
{
  const hipError_t e = __real_hipMalloc(p, n);
  ++n_malloc;
  if (e == hipSuccess && p != nullptr && *p != nullptr) {
    if (nlive < MAXLIVE) live[nlive++] = Live{*p, n};
    else ++overflow;
    live_bytes += static_cast<long long>(n);
  } else {
    ++n_malloc_failed;
  }
  return e;
}
extern "C" hipError_t __wrap_hipFree(void *p)
{
  ++n_free;
  if (p == nullptr) {
    ++n_free_null;
  } else {
    int k = -1;
    for (int i = 0; i < nlive; ++i)
      if (live[i].p == p) {
        k = i;
        break;
      }
    if (k < 0) {
      ++n_free_unknown;
    } else {
      live_bytes -= static_cast<long long>(live[k].n);
      live[k] = live[--nlive];
    }
  }
  return __real_hipFree(p);
}
extern "C" hipError_t __wrap_hipStreamCreateWithFlags(hipStream_t *s, unsigned int flags)
{
  const hipError_t e = __real_hipStreamCreateWithFlags(s, flags);
  if (e == hipSuccess) ++n_screate;
  return e;
}
extern "C" hipError_t __wrap_hipStreamDestroy(hipStream_t s)
{
  ++n_sdestroy;
  return __real_hipStreamDestroy(s);
}

/* the balance after a cycle: nothing live, streams paired, no unknown pointer, calls counted since calls0 */
static bool balanced(long long calls0, char *det, size_t len)
{
  snprintf(det, len, "%d live allocation(s), %lld bytes%s; hipMalloc %lld (failed %lld), hipFree %lld (null %lld, "
           "unknown pointer %lld); streams created %lld, destroyed %lld", nlive, live_bytes,
           overflow ? " (TABLE OVERFLOW)" : "", n_malloc, n_malloc_failed, n_free, n_free_null, n_free_unknown,
           n_screate, n_sdestroy);
  return nlive == 0 && live_bytes == 0 && overflow == 0 && n_free_unknown == 0 && n_screate == n_sdestroy &&
         n_malloc > calls0;
}

/* free device memory once the device has completed its work; a failed call is a failed check */
static size_t free_mem()
{
  size_t f = 0, t = 0;
  const hipError_t e1 = hipDeviceSynchronize();
  const hipError_t e2 = hipMemGetInfo(&f, &t);
  if (e1 != hipSuccess || e2 != hipSuccess) {
    char det[120];
    snprintf(det, sizeof(det), "synchronization status %d, memory information status %d", static_cast<int>(e1),
             static_cast<int>(e2));
    check(false, "reading of the free device memory", det);
  }
  return f;
}

/* ---- the cycles ---- */
static const int T = GPUTILEX;
static const int NCYC = 3;

static lbfast_ctx_desc make_desc(int dev, int n, int stepskip, int stream_mode, intptr_t stream)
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
  d.stream = stream;
  return d;
}

/* the fields of test_fields_lifecycle (128^3, output grid 64^3, its fill modes, one transfer of each field
   both ways) on the caller's stream, or the own-stream context of its last checks (64^3, isfluid) */
static int fields_cycle(int dev, int own, intptr_t stream)
{
  static const int fill[LBFAST_NFIELDS + 1] = {0, 0, 0, 0, 1, 1, 2};
  lbfast_ctx_desc d = own ? make_desc(dev, 64, 0, 1, 0) : make_desc(dev, 128, 2, 0, stream);
  intptr_t c = 0;
  int st = lbfast_ctx_create(&d, &c);
  for (int f = 1; f <= LBFAST_NFIELDS && st == 0; ++f) {
    if (own && f != LBFAST_FIELD_ISFLUID) continue;
    st = lbfast_field_alloc(c, f, own ? 1 : fill[f], 0x7fc0beef);
    int64_t bytes = 0;
    int elem = 0, mt = 0, md = -1;
    if (st == 0) st = lbfast_field_info(c, f, &bytes, &elem, &mt, &md);
    void *h = st == 0 ? calloc(static_cast<size_t>(bytes), 1) : nullptr;
    if (st == 0 && h == nullptr) st = -1;
    if (st == 0) st = lbfast_field_upload(c, f, h, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    if (st == 0) st = lbfast_field_download(c, f, h, bytes, elem, LBFAST_TRANSFER_DIAGNOSTIC);
    free(h);
  }
  if (st == 0) st = lbfast_ctx_synchronize(c, 0);
  const int sd = lbfast_ctx_destroy(c);
  return st != 0 ? st : sd;
}

static void make_halo(lbfast_halo_desc *d, int dev, const int mpi[3])
{
  const int n[3] = {128, 128, 128}, ncomp = 10;
  memset(d, 0, sizeof(*d));
  d->struct_bytes = static_cast<int>(sizeof(*d));
  d->nx = n[0];
  d->ny = n[1];
  d->nz = n[2];
  d->nxblock = n[0] / T + 2;
  d->nyblock = n[1] / T + 2;
  d->nzblock = n[2] / T + 2;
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

/* one exchange without MPI (pack, send_ready, periodic, unpack, synchronize), as test_halo_lifecycle */
static int halo_cycle(int dev, const int mpi[3], lbfast_store_t *field)
{
  lbfast_halo_desc d;
  make_halo(&d, dev, mpi);
  intptr_t h = 0;
  int st = lbfast_halo_create(&d, 0, &h);
  if (!st) st = lbfast_halo_pack(h, field);
  if (!st) st = lbfast_halo_send_ready(h);
  if (!st) st = lbfast_halo_periodic(h, field);
  if (!st) st = lbfast_halo_unpack(h, field);
  if (!st) st = lbfast_halo_synchronize(h);
  const int sd = lbfast_halo_destroy(h);
  return st != 0 ? st : sd;
}

/* NCYC cycles of one kind: statuses, balance after each, no cumulative loss from the second on */
template <class F> static void repeat(const char *what, F cycle)
{
  char det[600], bal[400];
  size_t after[NCYC];
  int bad_status = 0, first_bad = 0;
  bool bal_ok = true;
  const size_t before = free_mem();
  for (int k = 0; k < NCYC; ++k) {
    const long long calls0 = n_malloc;
    const int st = cycle();
    if (st != 0 && bad_status == 0) {
      bad_status = st;
      first_bad = k + 1;
    }
    after[k] = free_mem();
    if (!balanced(calls0, bal, sizeof(bal)) && bal_ok) {
      bal_ok = false;
      snprintf(det, sizeof(det), "cycle %d: %s", k + 1, bal);
    }
  }
  if (bal_ok) snprintf(det, sizeof(det), "after %d cycles: %s", NCYC, bal);
  char name[200];
  snprintf(name, sizeof(name), "%s: balance of the backend's allocations and streams after every cycle", what);
  check(bal_ok, name, det);
  if (bad_status) snprintf(det, sizeof(det), "first failure in cycle %d: %s", first_bad, text(bad_status));
  else snprintf(det, sizeof(det), "%d cycles, status 0", NCYC);
  snprintf(name, sizeof(name), "%s: every status", what);
  check(bad_status == 0, name, det);
  long long worst = 0;
  for (int k = 1; k < NCYC; ++k) {
    const long long dlt = static_cast<long long>(after[0]) - static_cast<long long>(after[k]);
    if (dlt != 0 && worst == 0) worst = dlt;
  }
  snprintf(det, sizeof(det), "free after cycle 1 %zu, after cycle %d %zu; largest difference %lld bytes; kept by the "
           "first cycle %lld bytes (the runtime's one-time costs, printed, not checked)", after[0], NCYC,
           after[NCYC - 1], worst, static_cast<long long>(before) - static_cast<long long>(after[0]));
  snprintf(name, sizeof(name), "%s: free memory after cycles 2..%d equal to the byte to cycle 1 (no cumulative loss)",
           what, NCYC);
  check(worst == 0, name, det);
}

/* as in test_fields_lifecycle.cu: the smallest cube whose moments exceed total, overflow checked */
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

int main()
{
  int dev = -1;
  (void)hipGetDevice(&dev);
  char det[600];

  repeat("fields, null stream", [&]() { return fields_cycle(dev, 0, 0); });

  hipStream_t ext = nullptr;
  const hipError_t es = __real_hipStreamCreateWithFlags(&ext, hipStreamNonBlocking);
  check(es == hipSuccess, "a stream of the caller (not counted)");
  repeat("fields, the caller's stream", [&]() { return fields_cycle(dev, 0, reinterpret_cast<intptr_t>(ext)); });
  (void)__real_hipStreamDestroy(ext);

  repeat("fields, own stream", [&]() { return fields_cycle(dev, 1, 0); });

  const size_t nfield = static_cast<size_t>(128 / T + 2) * (128 / T + 2) * (128 / T + 2) * 512 * 10;
  lbfast_store_t *field = nullptr;
  hipError_t ef = __real_hipMalloc(reinterpret_cast<void **>(&field), nfield * sizeof(lbfast_store_t));
  if (ef == hipSuccess) ef = hipMemset(field, 0, nfield * sizeof(lbfast_store_t));
  check(ef == hipSuccess, "a field of the caller for the halo exchange (not counted)");
  const int all[3] = {1, 1, 1}, z_only[3] = {0, 0, 1};
  repeat("halo 2x2x2", [&]() { return halo_cycle(dev, all, field); });
  repeat("halo 1x1x2", [&]() { return halo_cycle(dev, z_only, field); });
  (void)__real_hipFree(field);

  /* a failed allocation: counted as failed, out-of-memory status, nothing left */
  size_t mfree = 0, mtotal = 0;
  const hipError_t em = hipMemGetInfo(&mfree, &mtotal);
  int nbig = 0;
  int64_t mom = 0;
  const bool sized = em == hipSuccess && impossible_size(static_cast<int64_t>(mtotal), &nbig, &mom);
  const long long failed0 = n_malloc_failed, calls0 = n_malloc;
  int s = -1, ra = -1;
  hipError_t last = hipSuccess;
  char rtext[401] = "not attempted";
  if (sized) {
    lbfast_ctx_desc big = make_desc(dev, nbig, 0, 0, 0);
    intptr_t c = 0;
    s = lbfast_ctx_create(&big, &c);
    ra = lbfast_field_alloc(c, LBFAST_FIELD_HFIELDS_FLIP, 0, 0);
    last = hipGetLastError();
    snprintf(rtext, sizeof(rtext), "%s", text(ra));
    const int sd = lbfast_ctx_destroy(c);
    if (s == 0) s = sd;
  }
  char bal[400];
  const bool bok = balanced(calls0, bal, sizeof(bal));
  snprintf(det, sizeof(det), "n %d, %lld bytes = %.4f x the total %zu; status %d (%s); pending error %d; failed calls "
           "counted %lld; %s", nbig, static_cast<long long>(mom),
           mtotal > 0 ? static_cast<double>(mom) / static_cast<double>(mtotal) : 0.0, mtotal, ra, rtext,
           static_cast<int>(last), n_malloc_failed - failed0, bal);
  check(sized && s == 0 && ra == static_cast<int>(gpuErrorMemoryAllocation) && last == hipSuccess &&
        n_malloc_failed - failed0 == 1 && bok,
        "failed allocation of moments larger than the GPU: out-of-memory status, counted as failed, balance 0", det);

  printf("SUMMARY %d passed, %d failed\n", npass, nfail);
  return nfail == 0 ? 0 : 1;
}
