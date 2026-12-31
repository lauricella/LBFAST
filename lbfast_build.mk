# Source lists and compiler flags shared by Makefile and CMakeLists.txt.
#
# Add new source files and change optimisation or GPU flags here, so that
# both build systems stay in step. CMakeLists.txt parses this file itself,
# so keep the format simple: one "NAME = value" assignment per variable,
# optionally continued with a trailing backslash, comments only on lines of
# their own, and no make functions or references to other variables.

# C helpers, built in every configuration (abc_fingerprint.c: the fingerprint
# of the ABC field, called by MULTIHIT builds only).
LBFAST_C_SOURCES = get_mem.c get_ram.c abc_fingerprint.c

# NVML power monitoring, built only with -D_NVML (make nvfortran-nvml*,
# cmake -DLBFAST_NVML=ON).
LBFAST_NVML_C_SOURCES = nvml_wrapper.c
LBFAST_NVML_F_SOURCES = nvml_interface_module.f90

# Fortran sources in module dependency order: the Makefile has no
# inter-module dependencies and compiles them in this order. Files named
# lb_cuda_*.f90 are CUDA Fortran and get LBFAST_CUDAFLAGS on top of the
# common flags; the others get -DMPI in MPI builds. backend_interface_module.f90
# (bind(C) interfaces of the C++ backend), backend_fields_module.f90 (device
# fields owned by its context), backend_driver_module.f90 (tile setup, step of
# the fused kernel and interface probe) and backend_halo_module.f90 (halo
# exchange of the moments through it) are empty modules unless
# LBFAST_BACKEND=cuda_cpp. abc_field_module.f90 (the ABC field of MULTIHIT,
# computed without the host math library) is an empty module without MULTIHIT.
LBFAST_F_SOURCES = vars_module.f90 backend_interface_module.f90 \
	mpi_module.f90 profiling_m.f90 abc_field_module.f90 \
	lb_cuda_vars_module.f90 lb_cuda_auxfields_module.f90 \
	lb_cuda_repulsive_module.f90 lb_cuda_moments_module.f90 \
	lb_cuda_fused_module.f90 lb_cuda_update_phi_module.f90 \
	lb_cuda_boundary_module.f90 backend_fields_module.f90 \
	backend_driver_module.f90 lb_cuda_driver_module.f90 \
	backend_halo_module.f90 \
	boundary_cds_module.f90 statistics.f90 init_conditions_module.f90 \
	print_module.f90 allocate_module.f90 integrator_module.f90 LBFAST.f90

# Headers included by the sources (defines.h also by nvml_wrapper.c): every
# Fortran object, and the NVML wrapper, is rebuilt when one of them changes.
LBFAST_HEADERS = defines.h fused2_stages.h fusedh_stages.h fusedh_coef.h lb_cuda_moments_body.h \
	backends/lbfast_backend_check.h

# C++ GPU backend (docs/CUDA_CPP_BACKEND.md), built only with
# LBFAST_BACKEND=cuda_cpp (make ... LBFAST_BACKEND=cuda_cpp, cmake
# -DLBFAST_BACKEND=cuda_cpp); the default backend, cuda_fortran, builds none
# of it. The CUDA sources are compiled with nvcc, with the optimisation flags
# of the build type (LBFAST_RELEASE_OPT or LBFAST_DEBUG_OPT), the GPU options
# below and the compute capability GPUCC, and are linked with the Fortran
# objects; LBFAST_CUDA_CPP is then defined for every source.
LBFAST_CUDA_CPP_SOURCES = backends/cuda/lbfast_fused_cuda.cu \
	backends/cuda/lbfast_halo_cuda.cu backends/cuda/lbfast_fields_cuda.cu \
	backends/cuda/lbfast_device_cuda.cu backends/cuda/lbfast_moments_cuda.cu
LBFAST_CUDA_CPP_HEADERS = backends/lbfast_backend.h \
	backends/common/lbfast_gpu_runtime.h \
	backends/common/fused2_stages_c.h \
	backends/common/fusedh_stages_c.h backends/common/fusedh_coef_c.h \
	backends/common/lattice_weights_c.h \
	backends/common/lbfast_halo_kernels.h \
	backends/common/lbfast_halo_desc_check.h \
	backends/common/lbfast_fields_kernels.h backends/cuda/lbfast_ctx_cuda.h
LBFAST_NVCC_FLAGS = -std=c++17
LBFAST_NVCC_RELEASE_GPU_OPTS = -lineinfo -Xptxas -v -maxrregcount=64
LBFAST_NVCC_DEBUG_GPU_OPTS = -G -Xptxas -v -maxrregcount=64

# LBFAST_BACKEND=hip_cpp (docs/CUDA_CPP_BACKEND.md, "HIP backend"): the same sources compiled as HIP
# (macro LBFAST_HIP_CPP). Platform amd (the default): HIPCC (hipcc, or amdclang++/CC -xhip) with
# -x hip and the target HIP_OFFLOAD_ARCH (gfx90a, MI250X), multiply-adds contracted as hipcc does by
# default (stated here), the resource report of every kernel (VGPR, SGPR, spills, LDS) in place of
# ptxas -v; the link adds the shared HIP runtime libamdhip64 of HIP_LIBDIR (no static HIP runtime: the
# run-time environment provides the library). Platform nvidia (a verification build of the HIP code
# on NVIDIA GPUs): NVCC with the HIP headers of HIP_INCLUDE (HIP for NVIDIA, hipother), the options
# of cuda_cpp and the static CUDA runtime.
LBFAST_HIP_FLAGS = -std=c++17 -ffp-contract=fast-honor-pragmas
LBFAST_HIP_RELEASE_GPU_OPTS = -Rpass-analysis=kernel-resource-usage
LBFAST_HIP_DEBUG_GPU_OPTS = -g -Rpass-analysis=kernel-resource-usage
LBFAST_HIP_LIBS = -lamdhip64
LBFAST_HIP_NVIDIA_FLAGS = -x cu -D__HIP_PLATFORM_NVIDIA__ -Xcompiler -Wno-deprecated-declarations

# Flags common to all Fortran sources; the OpenACC flag, used at compile and link time by the
# default backend only (LBFAST_BACKEND=cuda_cpp builds without OpenACC); the extra flag of the CUDA
# Fortran sources lb_cuda_*.f90; the information flag of the GPU compilations. Without OpenACC the
# other Fortran sources get no GPU option.
LBFAST_FFLAGS = -cpp
LBFAST_ACCFLAGS = -acc
LBFAST_CUDAFLAGS = -cuda
LBFAST_INFO = -Minfo=accel

# Link flags of the default backend, after its OpenACC flag; the GPU sub-options are appended to
# -gpu=cc<GPUCC>.
LBFAST_LDFLAGS = -cuda

# LBFAST_BACKEND=cuda_cpp: no CUDA Fortran source (lb_cuda_*.f90 are left out of LBFAST_F_SOURCES),
# no -acc, no -cuda; the link adds the static CUDA runtime of the toolkit of the nvcc that compiled
# the backend (make: its library directory CUDA_LIBDIR, CMake: CUDA::cudart_static) and the
# libraries it needs.
LBFAST_CUDART_LIBS = -lcudart_static -ldl -lrt -lpthread
# The C++ run time, for the debug builds of LBFAST_BACKEND=cuda_cpp only: the backend objects that
# nvcc compiles without optimization (-O0 -g -G) keep the exception tables of their host code, which
# name the C++ personality routine (__gxx_personality_v0); the optimized objects do not, and their
# link is left as it is.
LBFAST_CXX_RUNTIME_LIBS = -lstdc++
LBFAST_LINK_GPU_OPTS = lineinfo

# Release builds (make nvfortran, nvfortran-mpi, nvfortran-nvml*;
# cmake -DCMAKE_BUILD_TYPE=Release).
LBFAST_RELEASE_OPT = -O3
LBFAST_RELEASE_LINK_OPT = -O3
LBFAST_RELEASE_GPU_OPTS = lineinfo,ptxinfo,maxregcount:64

# gfortran as the host compiler, for LBFAST_BACKEND=cuda_cpp only (make gfortran, gfortran-mpi,
# gfortran-debug, gfortran-mpi-debug; cmake with a GNU Fortran compiler): the flags of every Fortran
# source, the release and debug options (compile and link) and the checks of the debug builds. No
# -march and no fast-math option: the host arithmetic is that of the IEEE operations in the
# source order; the free-form line length is the standard one (132).
LBFAST_GNU_FFLAGS = -cpp
LBFAST_GNU_RELEASE_OPT = -O3
LBFAST_GNU_DEBUG_OPT = -O0 -g
LBFAST_GNU_DEBUG_CHECKS = -fcheck=all -fbacktrace -finit-real=snan -finit-integer=-99999999 \
	-ffpe-trap=invalid,zero,overflow
# gfortran through the Cray compiler wrapper ftn (make ftn-mpi, ftn-mpi-debug; cmake with ftn of
# PrgEnv-gnu, LUMI), added to the flags above: the Fortran module mpi of Cray MPICH declares no
# interface for the routines with a choice buffer (MPI_Allreduce, MPI_Isend, MPI_File_write_at, ...),
# so gfortran >= 10 compares the buffers of the calls in one file with each other and stops on their
# types (REAL(4)/REAL(8), INTEGER(4)/INTEGER(8), ...). The option makes these diagnostics warnings;
# every such argument is a buffer, described by its MPI datatype. The module mpi of Open MPI (the
# gfortran-mpi targets) does not need it.
LBFAST_GNU_CRAY_FFLAGS = -fallow-argument-mismatch

# Debug builds (make nvfortran-debug, nvfortran-mpi-debug;
# cmake -DCMAKE_BUILD_TYPE=Debug).
LBFAST_DEBUG_OPT = -O0 -g
LBFAST_DEBUG_LINK_OPT = -O0
LBFAST_DEBUG_GPU_OPTS = debug,keep,ptxinfo,lineinfo,maxregcount:64
LBFAST_DEBUG_CHECKS = -Mchkptr -Mchkstk -traceback
