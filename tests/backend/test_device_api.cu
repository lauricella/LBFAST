/* tests/backend/test_device_api.cu: unit test of the device functions of the C++ backend, CUDA or HIP
   (backends/cuda/lbfast_device_cuda.cu, backends/lbfast_backend.h, "Devices"). Built and run by
   tests/backend/run_unit_tests.sh, one process per test, so the process starts without any GPU
   context.
   Checks: the driver library is mapped after the first call (before it, only reported); the
   count, the information of every device and the refusals create no context; the information
   (size check, range check,
   name, UUID, PCI address, memory, compute capability); lbfast_device_current and
   lbfast_device_memory refused before the selection, without a pending error; the selection of an
   out-of-range device refused; the selection of device 1 (device 0 with one visible GPU) leaves an
   active context on that device only; current device and memory after it; a second selection of
   the same device accepted, of another refused; a context on another GPU refused, on the selected
   one created; the compute geometries of the fused kernel (default variant, S and Tp, refusals, the
   limit of the device, the setup of the default). One PASS/FAIL line each and a SUMMARY line; exit
   status 1 if any check fails. */
#include "backends/common/lbfast_gpu_runtime.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "defines.h"
#include "backends/lbfast_backend.h"
#include "backends/common/lbfast_precision.h"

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

/* number of devices with an active context, and their list */
static int active_contexts(int n, char *list, size_t len)
{
  int act[64] = {0};
  const int st = lbfast_device_contexts(n, act);
  if (st != 0) {
    snprintf(list, len, "lbfast_device_contexts failed: %s", text(st));
    return -1;
  }
  int k = 0;
  list[0] = '\0';
  for (int d = 0; d < n; ++d) {
    char one[16];
    snprintf(one, sizeof(one), "%d", act[d]);
    strncat(list, one, len - strlen(list) - 1);
    k += act[d];
  }
  return k;
}

static lbfast_ctx_desc make_desc(int dev)
{
  lbfast_ctx_desc d;
  memset(&d, 0, sizeof(d));
  d.struct_bytes = static_cast<int>(sizeof(d));
  d.device = dev;
  d.nx = d.ny = d.nz = 16;
  d.nbuff = 1;
  d.nxblock = d.nyblock = d.nzblock = 16 / GPUTILEX + 2;
  d.nhfields = 10;
  d.nforces = 3;
  d.elem_bytes = static_cast<int>(sizeof(lbfast_store_t));
  d.isf_bytes = 1;
  d.print_bytes = 4;
  d.stream_mode = 1;
  d.abi_version = LBFAST_ABI_VERSION;
  d.real_bytes = static_cast<int>(sizeof(lbfast_real_t));
  d.host_elem_bytes = d.elem_bytes;
  return d;
}

/* wavefront size of the platform: 32 on NVIDIA GPUs, 64 on the AMD Instinct GPUs (gfx90a) */
#if defined(LBFAST_HIP_CPP) && !defined(LBFAST_HIP_NVIDIA)
static const int kWarp = 64;
#else
static const int kWarp = 32;
#endif

int main()
{
  char msg[512], list[200];
  int mapped = -1;
  int st = lbfast_device_driver_mapped(&mapped);
  /* information only: a tool such as compute-sanitizer may load the driver before main */
  printf("INFO the driver library before the first call of the backend: status %d, mapped %d\n", st, mapped);

  int n = -1;
  st = lbfast_device_count(&n);
  snprintf(msg, sizeof(msg), "status %d, count %d", st, n);
  check(st == 0 && n >= 1 && n <= 64, "lbfast_device_count", msg);
  if (n < 1 || n > 64) {
    printf("SUMMARY PASS %d FAIL %d (no usable GPU)\n", npass, nfail + 1);
    return 1;
  }
  st = lbfast_device_driver_mapped(&mapped);
  snprintf(msg, sizeof(msg), "mapped %d", mapped);
  check(st == 0 && mapped == 1, "the driver library is mapped after the count", msg);
  int k = active_contexts(n, list, sizeof(list));
  snprintf(msg, sizeof(msg), "active %s", list);
  check(k == 0, "the count creates no context", msg);

  lbfast_device_info info;
  int64_t total_mem[64] = {0};
  bool ok = true;
  for (int d = 0; d < n; ++d) {
    memset(&info, 0, sizeof(info));
    info.struct_bytes = static_cast<int>(sizeof(info));
    st = lbfast_device_query(d, &info);
    printf("INFO device %d: %s, %s, PCI %04x:%02x:%02x, compute capability %d.%d, %lld bytes, %d SMs, shared per "
           "block %lld (opt-in %lld), driver %d, runtime %d\n", d, info.name, info.uuid, info.pci_domain, info.pci_bus,
           info.pci_device, info.cc_major, info.cc_minor, static_cast<long long>(info.total_memory),
           info.multiprocessors, static_cast<long long>(info.shared_per_block),
           static_cast<long long>(info.shared_per_block_optin), info.driver_version, info.runtime_version);
    total_mem[d] = info.total_memory;
    ok = ok && st == 0 && info.device == d && info.name[0] != '\0' && strncmp(info.uuid, "GPU-", 4) == 0 &&
         strlen(info.uuid) == 40 && strcmp(info.vendor, LBFAST_GPU_VENDOR_NAME) == 0 && info.cc_major >= 1 &&
         info.total_memory > 0 && info.multiprocessors > 0 && info.warp_size == kWarp && info.runtime_version > 0 &&
         info.driver_version > 0 && info.shared_per_block_optin >= info.shared_per_block;
  }
  check(ok, "lbfast_device_query of every device (name, UUID, vendor, memory, attributes)");
  memset(&info, 0, sizeof(info));
  info.struct_bytes = static_cast<int>(sizeof(info)) - 8;
  st = lbfast_device_query(0, &info);
  snprintf(msg, sizeof(msg), "%s", text(st));
  check(st != 0 && gpuGetLastError() == gpuSuccess, "lbfast_device_query refuses a structure of another size", msg);
  info.struct_bytes = static_cast<int>(sizeof(info));
  st = lbfast_device_query(n, &info);
  const int st2 = lbfast_device_query(-1, &info);
  snprintf(msg, sizeof(msg), "%s", text(st));
  check(st != 0 && st2 != 0 && gpuGetLastError() == gpuSuccess, "lbfast_device_query refuses devices -1 and count",
        msg);
  k = active_contexts(n, list, sizeof(list));
  snprintf(msg, sizeof(msg), "active %s", list);
  check(k == 0, "the information of every device creates no context", msg);

  int cur = 7;
  st = lbfast_device_current(&cur);
  snprintf(msg, sizeof(msg), "status %d, device %d: %s", st, cur, text(st));
  check(st != 0 && cur == -1 && gpuGetLastError() == gpuSuccess, "lbfast_device_current refused before the selection",
        msg);
  int64_t fr = 1, to = 1;
  st = lbfast_device_memory(&fr, &to);
  snprintf(msg, sizeof(msg), "status %d: %s", st, text(st));
  check(st != 0 && fr == 0 && to == 0 && gpuGetLastError() == gpuSuccess,
        "lbfast_device_memory refused before the selection", msg);
  st = lbfast_device_select(n);
  const int st3 = lbfast_device_select(-1);
  snprintf(msg, sizeof(msg), "%s", text(st));
  check(st != 0 && st3 != 0 && gpuGetLastError() == gpuSuccess, "lbfast_device_select refuses devices count and -1",
        msg);
  k = active_contexts(n, list, sizeof(list));
  snprintf(msg, sizeof(msg), "active %s", list);
  check(k == 0, "the refusals create no context", msg);

  const int sel = n > 1 ? 1 : 0;
  st = lbfast_device_select(sel);
  snprintf(msg, sizeof(msg), "device %d: status %d %s", sel, st, st ? text(st) : "");
  check(st == 0, "lbfast_device_select", msg);
  int act[64] = {0};
  st = lbfast_device_contexts(n, act);
  k = active_contexts(n, list, sizeof(list));
  snprintf(msg, sizeof(msg), "selected %d, active %s", sel, list);
#if defined(LBFAST_HIP_CPP) && !defined(LBFAST_HIP_NVIDIA)
  /* HIP on AMD: the primary context reported by hipDevicePrimaryCtxGetState becomes active at the first
     allocation on the device, not at hipSetDevice; no other device may have one */
  check(st == 0 && k <= 1 && (k == 0 || act[sel] == 1),
        "after the selection no device other than the selected one has an active context", msg);
#else
  check(st == 0 && k == 1 && act[sel] == 1, "after the selection only the selected device has an active context", msg);
#endif
  st = lbfast_device_current(&cur);
  snprintf(msg, sizeof(msg), "status %d, device %d", st, cur);
  check(st == 0 && cur == sel, "lbfast_device_current after the selection", msg);
  st = lbfast_device_memory(&fr, &to);
  snprintf(msg, sizeof(msg), "status %d, free %lld, total %lld, total of the information %lld", st,
           static_cast<long long>(fr), static_cast<long long>(to), static_cast<long long>(total_mem[sel]));
  check(st == 0 && fr > 0 && fr <= to && to == total_mem[sel], "lbfast_device_memory after the selection", msg);
  st = lbfast_device_select(sel);
  check(st == 0, "a second selection of the same device is accepted");
  if (n > 1) {
    st = lbfast_device_select(0);
    snprintf(msg, sizeof(msg), "%s", text(st));
    check(st != 0 && gpuGetLastError() == gpuSuccess, "the selection of another device is refused", msg);
    st = lbfast_device_current(&cur);
    check(st == 0 && cur == sel, "the selected device stays current after the refusal");
  }
  intptr_t ctx = 0;
  lbfast_ctx_desc d = make_desc(sel == 0 ? (n > 1 ? 1 : 0) : 0);
  if (n > 1) {
    st = lbfast_ctx_create(&d, &ctx);
    snprintf(msg, sizeof(msg), "%s", text(st));
    check(st != 0 && ctx == 0 && gpuGetLastError() == gpuSuccess,
          "lbfast_ctx_create refuses a GPU other than the selected one", msg);
  }
  d = make_desc(sel);
  st = lbfast_ctx_create(&d, &ctx);
  snprintf(msg, sizeof(msg), "status %d %s", st, st ? text(st) : "");
  check(st == 0 && ctx != 0, "lbfast_ctx_create on the selected GPU", msg);
  st = lbfast_ctx_destroy(ctx);
  check(st == 0, "lbfast_ctx_destroy");
  /* compute geometries of the fused kernel (EXPERIMENTAL, interface version 2): the default of the build and
     platform, the geometry of S and Tp in the arithmetic type of the build (high order: 19 slots resident, and the
     grouped buffer of 10 slots; second order: 10 slots, the grouped codes refused), the refusals, the limit of the
     device and the setup of the default (no launch) */
  {
    const int rb = static_cast<int>(sizeof(lbfast_real_t));
    int var = -1, ctz = 0, thr = 0, nb = 0, lim = 0;
    st = lbfast_fused_lb_default_variant(&var);
#if defined(HIGHORDER) && (LATTICE == 27)
    const int nslots = 19;
#if defined(LBFAST_HIP_CPP) && !defined(LBFAST_HIP_NVIDIA)
    const int want = rb == 4 ? LBFAST_FUSED_TP : LBFAST_FUSED_TP_GROUPED;
#else
    const int want = LBFAST_FUSED_S;
#endif
#else
    const int nslots = 10;
#if defined(LBFAST_HIP_CPP) && !defined(LBFAST_HIP_NVIDIA)
    const int want = rb == 4 ? LBFAST_FUSED_S : LBFAST_FUSED_TP;
#else
    const int want = LBFAST_FUSED_S;
#endif
#endif
    snprintf(msg, sizeof(msg), "status %d, variant %d (expected %d, %d-byte arithmetic)", st, var, want, rb);
    check(st == 0 && var == want, "lbfast_fused_lb_default_variant", msg);
    st = lbfast_fused_lb_geometry(LBFAST_FUSED_S, &ctz, &thr, &nb);
    snprintf(msg, sizeof(msg), "status %d, compute tz %d, threads %d, shared %d (%d slots)", st, ctz, thr, nb, nslots);
    check(st == 0 && ctz == 8 && thr == 512 && nb == nslots * 10 * 10 * 10 * rb, "geometry of S (8 x 8 x 8, 512 threads, nslots*1000 coefficients)", msg);
    st = lbfast_fused_lb_geometry(LBFAST_FUSED_TP, &ctz, &thr, &nb);
    snprintf(msg, sizeof(msg), "status %d, compute tz %d, threads %d, shared %d (%d slots)", st, ctz, thr, nb, nslots);
    check(st == 0 && ctz == 4 && thr == 256 && nb == nslots * 10 * 10 * 6 * rb, "geometry of Tp (8 x 8 x 4, 256 threads, nslots*600 coefficients)", msg);
#if defined(HIGHORDER) && (LATTICE == 27)
    st = lbfast_fused_lb_geometry(LBFAST_FUSED_S_GROUPED, &ctz, &thr, &nb);
    snprintf(msg, sizeof(msg), "status %d, compute tz %d, threads %d, shared %d", st, ctz, thr, nb);
    check(st == 0 && ctz == 8 && thr == 512 && nb == 10 * 10 * 10 * 10 * rb, "geometry of S grouped (8 x 8 x 8, 512 threads, 10*1000 coefficients)", msg);
    st = lbfast_fused_lb_geometry(LBFAST_FUSED_TP_GROUPED, &ctz, &thr, &nb);
    snprintf(msg, sizeof(msg), "status %d, compute tz %d, threads %d, shared %d", st, ctz, thr, nb);
    check(st == 0 && ctz == 4 && thr == 256 && nb == 10 * 10 * 10 * 6 * rb, "geometry of Tp grouped (8 x 8 x 4, 256 threads, 10*600 coefficients)", msg);
#else
    {
      const int g2 = lbfast_fused_lb_geometry(LBFAST_FUSED_S_GROUPED, &ctz, &thr, &nb);
      const int g3 = lbfast_fused_lb_geometry(LBFAST_FUSED_TP_GROUPED, &ctz, &thr, &nb);
      snprintf(msg, sizeof(msg), "statuses %d %d", g2, g3);
      check(g2 != 0 && g3 != 0 && gpuGetLastError() == gpuSuccess, "the grouped codes of the high order are refused in a second-order build", msg);
    }
#endif
    const int s2 = lbfast_fused_lb_geometry(7, &ctz, &thr, &nb);
    const int s3 = lbfast_fused_lb_setup(7, 40000);
    const int s4 = lbfast_fused_lb_setup(LBFAST_FUSED_TP, nslots * 10 * 10 * 6 * rb + 1);
    snprintf(msg, sizeof(msg), "statuses %d %d %d", s2, s3, s4);
    check(s2 != 0 && s3 != 0 && s4 != 0 && gpuGetLastError() == gpuSuccess,
          "an unknown variant and a wrong shared size are refused without a pending error", msg);
    st = lbfast_fused_lb_device_shared_limit(&lim);
    snprintf(msg, sizeof(msg), "status %d, limit %d bytes", st, lim);
    check(st == 0 && lim >= 10 * 10 * 10 * 6 * rb, "lbfast_fused_lb_device_shared_limit holds Tp with ten slots", msg);
    st = lbfast_fused_lb_geometry(want, &ctz, &thr, &nb);
    if (st == 0 && nb <= lim) st = lbfast_fused_lb_setup(want, nb);
    snprintf(msg, sizeof(msg), "status %d %s (shared %d, limit %d)", st, st ? text(st) : "", nb, lim);
    check(st == 0 && nb <= lim, "the default variant fits the device and is set up", msg);
  }
  k = active_contexts(n, list, sizeof(list));
  snprintf(msg, sizeof(msg), "active %s", list);
  check(k == 1, "still a single active context at the end", msg);
  check(gpuGetLastError() == gpuSuccess, "no pending error of the CUDA runtime at the end");
  printf("SUMMARY PASS %d FAIL %d\n", npass, nfail);
  return nfail == 0 ? 0 : 1;
}
