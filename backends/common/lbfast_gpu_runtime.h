/* backends/common/lbfast_gpu_runtime.h: the GPU runtime of the C++ backend, CUDA or HIP, behind one
   set of names (docs/CUDA_CPP_BACKEND.md, "HIP backend").

   The host sources of backends/cuda/ and the unit tests of tests/backend/ call the runtime through
   the names below (gpuMalloc, gpuError_t, gpuSuccess, ...), which are plain macros:

   - LBFAST_CUDA_CPP (LBFAST_BACKEND=cuda_cpp): each name is the CUDA runtime name it replaces, so
     the preprocessed sources, the generated code and the behaviour of the CUDA backend are those of
     the sources that called the CUDA runtime directly;
   - LBFAST_HIP_CPP (LBFAST_BACKEND=hip_cpp): each name is the HIP runtime name with the same
     semantics for the uses of the backend. The HIP platform is AMD (hipcc or clang -x hip, which
     define __HIP_PLATFORM_AMD__) or NVIDIA (nvcc with the HIP headers and __HIP_PLATFORM_NVIDIA__,
     a verification build); the build system states it with LBFAST_HIP_NVIDIA, checked here.

   Only names are mapped; no wrapper function hides a call, so each call can be read against the
   runtime documentation. What is not a rename stays in the sources under #if blocks, with the
   reason: the driver entry points and the device report of the context state, the name of the
   driver library, the vendor and UUID of the device report, the attribute call of a kernel (HIP
   takes the kernel as const void*), the compiled runtime version, the NVTX ranges. Status values
   that the C interface returns are the numbers of the CUDA runtime, which HIP shares for every
   status the backend returns (1, 2, 9, 17, 100, 101, 201, 400, 500, 999); the one without a HIP
   counterpart, 800 (cudaErrorNotPermitted), keeps its number. */
#ifndef LBFAST_GPU_RUNTIME_H
#define LBFAST_GPU_RUNTIME_H

#if defined(LBFAST_CUDA_CPP) && defined(LBFAST_HIP_CPP)
#error "LBFAST_CUDA_CPP and LBFAST_HIP_CPP are both defined: one C++ backend per build."
#elif !defined(LBFAST_CUDA_CPP) && !defined(LBFAST_HIP_CPP)
#error "backends/common/lbfast_gpu_runtime.h needs LBFAST_CUDA_CPP (LBFAST_BACKEND=cuda_cpp) or LBFAST_HIP_CPP (LBFAST_BACKEND=hip_cpp)."
#endif

#if defined(LBFAST_CUDA_CPP)

#include <cuda_runtime.h>

#define LBFAST_GPU_RUNTIME_NAME "CUDA"
/* prefix of the runtime calls, for the messages of the backend */
#define LBFAST_GPU_PREFIX "cuda"
#define LBFAST_GPU_VENDOR_NAME "NVIDIA"
/* version of the runtime the backend was compiled against, in the encoding of the run-time query */
#define LBFAST_GPU_COMPILED_VERSION CUDART_VERSION
/* a kernel as the argument of gpuFuncSetAttribute */
#define LBFAST_GPU_KERNEL(k) k

#define gpuError_t cudaError_t
#define gpuStream_t cudaStream_t
#define gpuDeviceProp cudaDeviceProp
#define gpuPointerAttributes cudaPointerAttributes

#define gpuSuccess cudaSuccess
#define gpuErrorInvalidValue cudaErrorInvalidValue
#define gpuErrorMemoryAllocation cudaErrorMemoryAllocation
#define gpuErrorInvalidConfiguration cudaErrorInvalidConfiguration
#define gpuErrorInvalidDevicePointer cudaErrorInvalidDevicePointer
#define gpuErrorNoDevice cudaErrorNoDevice
#define gpuErrorInvalidDevice cudaErrorInvalidDevice
#define gpuErrorDeviceUninitialized cudaErrorDeviceUninitialized
#define gpuErrorInvalidResourceHandle cudaErrorInvalidResourceHandle
#define gpuErrorSymbolNotFound cudaErrorSymbolNotFound
#define gpuErrorNotPermitted cudaErrorNotPermitted
#define gpuErrorUnknown cudaErrorUnknown

#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuMemoryTypeDevice cudaMemoryTypeDevice
#define gpuFuncAttributeMaxDynamicSharedMemorySize cudaFuncAttributeMaxDynamicSharedMemorySize
#define gpuFuncAttributePreferredSharedMemoryCarveout cudaFuncAttributePreferredSharedMemoryCarveout
#define gpuDevAttrClockRate cudaDevAttrClockRate
#define gpuDevAttrGpuOverlap cudaDevAttrGpuOverlap
/* the largest dynamic shared memory a block can opt in to */
#define gpuDevAttrSharedMemPerBlockOptin cudaDevAttrMaxSharedMemoryPerBlockOptin

#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemset cudaMemset
#define gpuMemsetAsync cudaMemsetAsync
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetDevice cudaGetDevice
#define gpuSetDevice cudaSetDevice
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceGetAttribute cudaDeviceGetAttribute
#define gpuDriverGetVersion cudaDriverGetVersion
#define gpuRuntimeGetVersion cudaRuntimeGetVersion
#define gpuMemGetInfo cudaMemGetInfo
#define gpuPointerGetAttributes cudaPointerGetAttributes
#define gpuFuncSetAttribute cudaFuncSetAttribute
#define gpuGetLastError cudaGetLastError
#define gpuGetErrorString cudaGetErrorString

#else /* LBFAST_HIP_CPP */

#include <hip/hip_runtime.h>

#if defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#ifdef LBFAST_HIP_NVIDIA
#error "LBFAST_HIP_NVIDIA is defined but the HIP compiler targets AMD (__HIP_PLATFORM_AMD__): set LBFAST_HIP_PLATFORM consistently."
#endif
#define LBFAST_GPU_VENDOR_NAME "AMD"
/* HIP_VERSION and hipRuntimeGetVersion: major * 10000000 + minor * 100000 + patch */
#define LBFAST_GPU_COMPILED_VERSION HIP_VERSION
#elif defined(__HIP_PLATFORM_NVIDIA__) && !defined(__HIP_PLATFORM_AMD__)
#ifndef LBFAST_HIP_NVIDIA
#error "the HIP compiler targets NVIDIA (__HIP_PLATFORM_NVIDIA__) but LBFAST_HIP_NVIDIA is not defined: set LBFAST_HIP_PLATFORM=nvidia."
#endif
#define LBFAST_GPU_VENDOR_NAME "NVIDIA"
/* on the NVIDIA platform hipRuntimeGetVersion returns the version of the CUDA runtime */
#define LBFAST_GPU_COMPILED_VERSION CUDART_VERSION
#else
#error "unknown HIP platform: one of __HIP_PLATFORM_AMD__ and __HIP_PLATFORM_NVIDIA__ must be defined."
#endif

#define LBFAST_GPU_RUNTIME_NAME "HIP"
#define LBFAST_GPU_PREFIX "hip"
#define LBFAST_GPU_KERNEL(k) reinterpret_cast<const void *>(&k)

#define gpuError_t hipError_t
#define gpuStream_t hipStream_t
#define gpuDeviceProp hipDeviceProp_t
#define gpuPointerAttributes hipPointerAttribute_t

#define gpuSuccess hipSuccess
#define gpuErrorInvalidValue hipErrorInvalidValue
#define gpuErrorMemoryAllocation hipErrorOutOfMemory
#define gpuErrorInvalidConfiguration hipErrorInvalidConfiguration
#define gpuErrorInvalidDevicePointer hipErrorInvalidDevicePointer
#define gpuErrorNoDevice hipErrorNoDevice
#define gpuErrorInvalidDevice hipErrorInvalidDevice
/* 201 in both runtimes: "no GPU selected for this process" */
#define gpuErrorDeviceUninitialized hipErrorInvalidContext
#define gpuErrorInvalidResourceHandle hipErrorInvalidHandle
#define gpuErrorSymbolNotFound hipErrorNotFound
/* no HIP status 800: the number of cudaErrorNotPermitted is kept (gpuGetErrorString names it unknown;
   the detail text of the backend says what was refused) */
#define gpuErrorNotPermitted static_cast<hipError_t>(800)
#define gpuErrorUnknown hipErrorUnknown

#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuMemoryTypeDevice hipMemoryTypeDevice
#define gpuFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define gpuFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define gpuDevAttrClockRate hipDeviceAttributeClockRate
/* CUDA's GpuOverlap is "asyncEngineCount > 0"; the backend reports only whether it is nonzero */
#define gpuDevAttrGpuOverlap hipDeviceAttributeAsyncEngineCount
/* the largest dynamic shared memory a block can use: on NVIDIA the opt-in limit of CUDA, on AMD the LDS of a
   workgroup (64 KiB on gfx90a) */
#ifdef LBFAST_HIP_NVIDIA
#define gpuDevAttrSharedMemPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#else
#define gpuDevAttrSharedMemPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#endif

#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemset hipMemset
#define gpuMemsetAsync hipMemsetAsync
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetDevice hipGetDevice
#define gpuSetDevice hipSetDevice
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceGetAttribute hipDeviceGetAttribute
#define gpuDriverGetVersion hipDriverGetVersion
#define gpuRuntimeGetVersion hipRuntimeGetVersion
#define gpuMemGetInfo hipMemGetInfo
#define gpuPointerGetAttributes hipPointerGetAttributes
#define gpuFuncSetAttribute hipFuncSetAttribute
/* before ROCm 7.0 hipGetLastError returns the status of the last call, from 7.0 the last error, as
   CUDA; the backend calls it after a launch (both give the launch status) and to clear the error of
   a failed call (harmless in both) */
#define gpuGetLastError hipGetLastError
#define gpuGetErrorString hipGetErrorString

#endif

#endif
