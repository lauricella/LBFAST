# Source lists and compiler flags shared by Makefile and CMakeLists.txt.
#
# Add new source files and change optimisation or GPU flags here, so that
# both build systems stay in step. CMakeLists.txt parses this file itself,
# so keep the format simple: one "NAME = value" assignment per variable,
# optionally continued with a trailing backslash, comments only on lines of
# their own, and no make functions or references to other variables.

# C helpers, built in every configuration.
LBFAST_C_SOURCES = get_mem.c get_ram.c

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
# LBFAST_BACKEND=cuda_cpp.
LBFAST_F_SOURCES = vars_module.f90 backend_interface_module.f90 \
	mpi_module.f90 profiling_m.f90 \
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
LBFAST_HEADERS = defines.h fused2_stages.h fusedh_stages.h \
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
	backends/cuda/lbfast_device_cuda.cu
LBFAST_CUDA_CPP_HEADERS = backends/lbfast_backend.h \
	backends/common/fused2_stages_c.h \
	backends/common/lbfast_halo_kernels.h \
	backends/common/lbfast_halo_desc_check.h \
	backends/common/lbfast_fields_kernels.h backends/cuda/lbfast_ctx_cuda.h
LBFAST_NVCC_FLAGS = -std=c++17
LBFAST_NVCC_RELEASE_GPU_OPTS = -lineinfo -Xptxas -v -maxrregcount=64
LBFAST_NVCC_DEBUG_GPU_OPTS = -G -Xptxas -v -maxrregcount=64

# Flags common to all Fortran sources; the OpenACC flag, used at compile and link time by the
# default backend only (LBFAST_BACKEND=cuda_cpp builds without OpenACC); the extra flag of the CUDA
# Fortran sources lb_cuda_*.f90; the information flag of the GPU compilations. Without OpenACC the
# other Fortran sources get no GPU option.
LBFAST_FFLAGS = -cpp
LBFAST_ACCFLAGS = -acc
LBFAST_CUDAFLAGS = -cuda
LBFAST_INFO = -Minfo=accel

# Fortran sources whose named constants (parameter arrays) the CUDA Fortran kernels read on the GPU.
# nvfortran gives module constants a device image only in a module compiled with a GPU option
# (-acc or -cuda); the default backend compiles every source with -acc, LBFAST_BACKEND=cuda_cpp
# compiles these with the flags of the CUDA Fortran sources (without, nvfortran 24.3 stops with a
# segmentation fault in fort2 on lb_cuda_boundary_module.f90, whose kernel indexes them).
LBFAST_CUDA_CONST_SOURCES = vars_module.f90

# Link flags, after the OpenACC flag of the default backend; the GPU sub-options are appended to
# -gpu=cc<GPUCC>.
LBFAST_LDFLAGS = -cuda
LBFAST_LINK_GPU_OPTS = lineinfo

# Release builds (make nvfortran, nvfortran-mpi, nvfortran-nvml*;
# cmake -DCMAKE_BUILD_TYPE=Release).
LBFAST_RELEASE_OPT = -O3
LBFAST_RELEASE_LINK_OPT = -O3
LBFAST_RELEASE_GPU_OPTS = lineinfo,ptxinfo,maxregcount:64

# Debug builds (make nvfortran-debug, nvfortran-mpi-debug;
# cmake -DCMAKE_BUILD_TYPE=Debug).
LBFAST_DEBUG_OPT = -O0 -g
LBFAST_DEBUG_LINK_OPT = -O0
LBFAST_DEBUG_GPU_OPTS = debug,keep,ptxinfo,lineinfo,maxregcount:64
LBFAST_DEBUG_CHECKS = -Mchkptr -Mchkstk -traceback
