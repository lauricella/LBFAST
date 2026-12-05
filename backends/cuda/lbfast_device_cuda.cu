/* backends/cuda/lbfast_device_cuda.cu: CUDA implementation of the device functions of the C
   interface (backends/lbfast_backend.h, "Devices"; docs/CUDA_CPP_BACKEND.md, "Devices").

   Count, information and versions use calls of the CUDA runtime that create no context
   (cudaGetDeviceCount, cudaGetDeviceProperties, cudaDeviceGetAttribute, cudaDriverGetVersion,
   cudaRuntimeGetVersion). The selection is cudaSetDevice, which since CUDA 12.0 initializes the
   primary context of that device. The state of the primary contexts is read with the driver
   functions cuDeviceGet and cuDevicePrimaryCtxGetState, obtained through cudaGetDriverEntryPoint,
   so the executable needs no link to libcuda and no context is created. The mapping of libcuda is
   read from /proc/self/maps, without any call of the GPU runtime. No C++ runtime library is used. */
#include "backends/lbfast_backend.h"
#include "backends/cuda/lbfast_ctx_cuda.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef LBFAST_CUDA_CPP
#error "backends/cuda/lbfast_device_cuda.cu is built only with LBFAST_BACKEND=cuda_cpp (macro LBFAST_CUDA_CPP)."
#endif

namespace {

/* the device made current by lbfast_device_select, -1 before */
int selected = -1;

int fail(cudaError_t err, const char *fmt, ...)
{
  char text[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(text, sizeof(text), fmt, ap);
  va_end(ap);
  lbfast_backend_set_detail(text);
  return static_cast<int>(err);
}

/* a failure of a call of the CUDA runtime: its pending error is cleared */
int fail_rt(cudaError_t err, const char *fmt, ...)
{
  (void)cudaGetLastError();
  char text[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(text, sizeof(text), fmt, ap);
  va_end(ap);
  lbfast_backend_set_detail(text);
  return static_cast<int>(err);
}

/* number of visible devices; cudaErrorNoDevice is a count of 0 */
int visible(int *n)
{
  *n = 0;
  const cudaError_t err = cudaGetDeviceCount(n);
  if (err == cudaErrorNoDevice) {
    (void)cudaGetLastError();
    *n = 0;
    return 0;
  }
  if (err != cudaSuccess) {
    *n = 0;
    return fail_rt(err, "devices: cudaGetDeviceCount");
  }
  return 0;
}

int not_selected(const char *what)
{
  return fail(cudaErrorDeviceUninitialized, "devices: %s before lbfast_device_select (no GPU selected for "
              "this process)", what);
}

/* the current device must be the selected one */
int check_current(const char *what)
{
  int cur = -1;
  const cudaError_t err = cudaGetDevice(&cur);
  if (err != cudaSuccess) return fail_rt(err, "devices: cudaGetDevice in %s", what);
  if (cur != selected)
    return fail(cudaErrorInvalidDevice, "devices: %s: the current GPU is %d, the selected GPU is %d", what, cur,
                selected);
  return 0;
}

void copy_text(char *dst, size_t len, const char *src)
{
  snprintf(dst, len, "%s", src);
}

typedef CUresult (*pfn_device_get)(CUdevice *, int);
typedef CUresult (*pfn_primary_state)(CUdevice, unsigned int *, int *);

} /* namespace */

extern "C" int lbfast_device_selected(void) { return selected; }

extern "C" int lbfast_device_count(int *count)
{
  lbfast_backend_set_detail("");
  if (count == nullptr) return fail(cudaErrorInvalidValue, "devices: lbfast_device_count needs a pointer");
  return visible(count);
}

extern "C" int lbfast_device_select(int device)
{
  lbfast_backend_set_detail("");
  int n = 0;
  const int st = visible(&n);
  if (st != 0) return st;
  if (device < 0 || device >= n)
    return fail(cudaErrorInvalidDevice, "devices: lbfast_device_select(%d) with %d visible device(s)", device, n);
  if (selected >= 0 && device != selected)
    return fail(cudaErrorInvalidDevice, "devices: lbfast_device_select(%d) after GPU %d was selected (one GPU "
                "per process)", device, selected);
  cudaError_t err = cudaSetDevice(device);
  if (err != cudaSuccess) return fail_rt(err, "devices: cudaSetDevice(%d)", device);
  int cur = -1;
  err = cudaGetDevice(&cur);
  if (err != cudaSuccess) return fail_rt(err, "devices: cudaGetDevice after cudaSetDevice(%d)", device);
  if (cur != device)
    return fail(cudaErrorInvalidDevice, "devices: cudaSetDevice(%d) left GPU %d current", device, cur);
  selected = device;
  return 0;
}

extern "C" int lbfast_device_current(int *device)
{
  lbfast_backend_set_detail("");
  if (device == nullptr) return fail(cudaErrorInvalidValue, "devices: lbfast_device_current needs a pointer");
  *device = -1;
  if (selected < 0) return not_selected("lbfast_device_current");
  const int st = check_current("lbfast_device_current");
  if (st != 0) return st;
  *device = selected;
  return 0;
}

extern "C" int lbfast_device_query(int device, lbfast_device_info *info)
{
  lbfast_backend_set_detail("");
  if (info == nullptr) return fail(cudaErrorInvalidValue, "devices: lbfast_device_query needs a structure");
  if (info->struct_bytes != static_cast<int>(sizeof(lbfast_device_info)))
    return fail(cudaErrorInvalidValue, "devices: the caller's lbfast_device_info has %d bytes, the backend's %d",
                info->struct_bytes, static_cast<int>(sizeof(lbfast_device_info)));
  int n = 0;
  int st = visible(&n);
  if (st != 0) return st;
  if (device < 0 || device >= n)
    return fail(cudaErrorInvalidDevice, "devices: lbfast_device_query(%d) with %d visible device(s)", device, n);
  cudaDeviceProp p;
  cudaError_t err = cudaGetDeviceProperties(&p, device);
  if (err != cudaSuccess) return fail_rt(err, "devices: cudaGetDeviceProperties(%d)", device);
  int clock = 0, overlap = 0, drv = 0, rt = 0;
  err = cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, device);
  if (err == cudaSuccess) err = cudaDeviceGetAttribute(&overlap, cudaDevAttrGpuOverlap, device);
  if (err == cudaSuccess) err = cudaDriverGetVersion(&drv);
  if (err == cudaSuccess) err = cudaRuntimeGetVersion(&rt);
  if (err != cudaSuccess) return fail_rt(err, "devices: attributes and versions of GPU %d", device);
  const int bytes = info->struct_bytes;
  memset(info, 0, sizeof(*info));
  info->struct_bytes = bytes;
  info->device = device;
  info->pci_domain = p.pciDomainID;
  info->pci_bus = p.pciBusID;
  info->pci_device = p.pciDeviceID;
  info->cc_major = p.major;
  info->cc_minor = p.minor;
  info->multiprocessors = p.multiProcessorCount;
  info->warp_size = p.warpSize;
  info->max_threads_per_block = p.maxThreadsPerBlock;
  info->regs_per_block = p.regsPerBlock;
  for (int a = 0; a < 3; ++a) {
    info->max_threads_dim[a] = p.maxThreadsDim[a];
    info->max_grid_size[a] = p.maxGridSize[a];
  }
  info->clock_khz = clock;
  info->l2_cache_bytes = p.l2CacheSize;
  info->max_threads_per_multiprocessor = p.maxThreadsPerMultiProcessor;
  info->ecc = p.ECCEnabled ? 1 : 0;
  info->unified_addressing = p.unifiedAddressing ? 1 : 0;
  info->integrated = p.integrated ? 1 : 0;
  info->can_map_host = p.canMapHostMemory ? 1 : 0;
  info->concurrent_copy = overlap ? 1 : 0;
  info->driver_version = drv;
  info->runtime_version = rt;
  info->total_memory = static_cast<int64_t>(p.totalGlobalMem);
  info->shared_per_block = static_cast<int64_t>(p.sharedMemPerBlock);
  info->shared_per_block_optin = static_cast<int64_t>(p.sharedMemPerBlockOptin);
  info->const_memory = static_cast<int64_t>(p.totalConstMem);
  info->texture_alignment = static_cast<int64_t>(p.textureAlignment);
  copy_text(info->name, sizeof(info->name), p.name);
  const unsigned char *u = reinterpret_cast<const unsigned char *>(p.uuid.bytes);
  snprintf(info->uuid, sizeof(info->uuid),
           "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2], u[3], u[4],
           u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
  copy_text(info->vendor, sizeof(info->vendor), "NVIDIA");
  return 0;
}

extern "C" int lbfast_device_memory(int64_t *free_bytes, int64_t *total_bytes)
{
  lbfast_backend_set_detail("");
  if (free_bytes == nullptr || total_bytes == nullptr)
    return fail(cudaErrorInvalidValue, "devices: lbfast_device_memory needs two pointers");
  *free_bytes = *total_bytes = 0;
  if (selected < 0) return not_selected("lbfast_device_memory");
  const int st = check_current("lbfast_device_memory");
  if (st != 0) return st;
  size_t fr = 0, to = 0;
  const cudaError_t err = cudaMemGetInfo(&fr, &to);
  if (err != cudaSuccess) return fail_rt(err, "devices: cudaMemGetInfo");
  *free_bytes = static_cast<int64_t>(fr);
  *total_bytes = static_cast<int64_t>(to);
  return 0;
}

extern "C" int lbfast_device_contexts(int n, int *active)
{
  lbfast_backend_set_detail("");
  if (n < 0 || (n > 0 && active == nullptr))
    return fail(cudaErrorInvalidValue, "devices: lbfast_device_contexts(%d) needs an array", n);
  for (int d = 0; d < n; ++d) active[d] = 0;
  int count = 0;
  int st = visible(&count);
  if (st != 0) return st;
  static pfn_device_get device_get = nullptr;
  static pfn_primary_state primary_state = nullptr;
  if (device_get == nullptr || primary_state == nullptr) {
    void *f1 = nullptr, *f2 = nullptr;
    cudaDriverEntryPointQueryResult q1 = cudaDriverEntryPointSymbolNotFound;
    cudaDriverEntryPointQueryResult q2 = cudaDriverEntryPointSymbolNotFound;
    cudaError_t err = cudaGetDriverEntryPoint("cuDeviceGet", &f1, cudaEnableDefault, &q1);
    if (err == cudaSuccess) err = cudaGetDriverEntryPoint("cuDevicePrimaryCtxGetState", &f2, cudaEnableDefault, &q2);
    if (err != cudaSuccess) return fail_rt(err, "devices: cudaGetDriverEntryPoint");
    if (q1 != cudaDriverEntryPointSuccess || q2 != cudaDriverEntryPointSuccess || f1 == nullptr || f2 == nullptr)
      return fail(cudaErrorSymbolNotFound, "devices: driver functions cuDeviceGet (%d) and "
                  "cuDevicePrimaryCtxGetState (%d) not found", static_cast<int>(q1), static_cast<int>(q2));
    device_get = reinterpret_cast<pfn_device_get>(f1);
    primary_state = reinterpret_cast<pfn_primary_state>(f2);
  }
  for (int d = 0; d < n && d < count; ++d) {
    CUdevice dev = 0;
    CUresult r = device_get(&dev, d);
    unsigned int flags = 0;
    int act = 0;
    if (r == CUDA_SUCCESS) r = primary_state(dev, &flags, &act);
    if (r != CUDA_SUCCESS)
      return fail(cudaErrorUnknown, "devices: state of the primary context of GPU %d (driver status %d)", d,
                  static_cast<int>(r));
    active[d] = act ? 1 : 0;
  }
  return 0;
}

extern "C" int lbfast_device_driver_mapped(int *mapped)
{
  lbfast_backend_set_detail("");
  if (mapped == nullptr) return fail(cudaErrorInvalidValue, "devices: lbfast_device_driver_mapped needs a pointer");
  *mapped = 0;
  FILE *f = fopen("/proc/self/maps", "r");
  if (f == nullptr) return fail(cudaErrorUnknown, "devices: /proc/self/maps cannot be read");
  char line[1024];
  while (fgets(line, sizeof(line), f) != nullptr) {
    if (strstr(line, "/libcuda.so") != nullptr) {
      *mapped = 1;
      break;
    }
  }
  fclose(f);
  return 0;
}
