#
# makefile
#
# Source lists and compiler flags are defined in lbfast_build.mk, which is
# shared with CMakeLists.txt (see docs/CMAKE.md). Add new source files and
# change optimisation or GPU flags there, so that both build systems stay
# in step.
#

include lbfast_build.mk

BINROOT = $(CURDIR)
FC=undefined
CC=undefined
CFLAGSNVML=undefined
# NVML (nvfortran-nvml* targets): nvml.h and the libnvidia-ml stub of the
# default CUDA toolkit of the NVIDIA HPC SDK. NVHPC_ROOT is set by the HPC SDK
# module; without it, it is derived from the location of nvfortran. Set
# NVML_INC and NVML_LIB (environment or command line) to use other copies.
NVHPC_ROOT ?= $(patsubst %/compilers/bin/,%,$(dir $(realpath $(shell command -v nvfortran 2>/dev/null))))
NVML_INC ?= $(NVHPC_ROOT)/cuda/include
NVML_LIB ?= $(NVHPC_ROOT)/cuda/lib64/stubs
FCUDAFLAGS=undefined
FFLAGS=undefined
LDFLAGS=undefined
TYPE=undefined
EX=main.x
EXP=main.x
EXE = $(BINROOT)/$(EX)
EXEP = $(BINROOT)/$(EXP)
SHELL=/bin/sh

# default (change calling: make GPUCC=80)
GPUCC ?= all

# GPU backend of the fused collide-and-stream kernel (docs/CUDA_CPP_BACKEND.md):
# cuda_fortran, the default, cuda_cpp, the C++ CUDA backend of backends/, or
# hip_cpp, the same sources compiled as HIP (experimental), given on the command
# line: make nvfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp,
# make gfortran-mpi LBFAST_BACKEND=hip_cpp HIP_OFFLOAD_ARCH=gfx90a (or ftn-mpi on LUMI).
# cuda_cpp compiles LBFAST_CUDA_CPP_SOURCES with NVCC and defines
# LBFAST_CUDA_CPP for every source; configurations it does not support stop
# the build (backends/lbfast_backend_check.h).
LBFAST_BACKEND ?= cuda_fortran
NVCC ?= nvcc
NVCCFLAGS=undefined
# The default backend compiles every Fortran source, the CUDA Fortran sources lb_cuda_*.f90
# included, with OpenACC (BACKEND_ACC) and the GPU options (HOST_GREL, HOST_GDBG), and links with
# nvfortran -acc -cuda (LINK_GPU), which provides the CUDA runtime. cuda_cpp builds no CUDA Fortran
# source (F_SOURCES), gives the Fortran sources no GPU option (the debug checks stay), and links
# with the compiler alone and the static CUDA runtime (LINK_LIBS) of the toolkit of NVCC, whose
# library directory CUDA_LIBDIR is taken from nvcc --dryrun (TOP/lib64; set it to use another).
ifeq ($(LBFAST_BACKEND),cuda_cpp)
BACKEND_DEFS = -DLBFAST_CUDA_CPP
BACKEND_OBJS = $(LBFAST_CUDA_CPP_SOURCES:.cu=.o)
BACKEND_ACC =
HOST_GREL =
HOST_GDBG = $(LBFAST_DEBUG_CHECKS)
F_SOURCES = $(filter-out lb_cuda_%.f90,$(LBFAST_F_SOURCES))
CUDA_LIBDIR ?= $(abspath $(shell $(NVCC) --dryrun -c -x cu /dev/null -o /dev/null 2>&1 | sed -n 's/^\#\$$ TOP=//p' | head -1)/lib64)
LINK_GPU =
LINK_LIBS = -L$(CUDA_LIBDIR) $(LBFAST_CUDART_LIBS) $(if $(LBFAST_DEBUG_LINK),$(LBFAST_CXX_RUNTIME_LIBS))
CUDART_CHECK = cudart-check
else ifeq ($(LBFAST_BACKEND),hip_cpp)
# hip_cpp: the sources of cuda_cpp compiled as HIP (LBFAST_HIP_CPP) by HIPCC for the AMD target
# HIP_OFFLOAD_ARCH and linked with libamdhip64 of HIP_LIBDIR (from ROCM_PATH, or hipconfig --path);
# LBFAST_HIP_PLATFORM=nvidia compiles them with NVCC and the HIP headers of HIP_INCLUDE for an NVIDIA
# GPU (verification build, LBFAST_HIP_NVIDIA) and links the static CUDA runtime as cuda_cpp.
LBFAST_HIP_PLATFORM ?= amd
HIP_OFFLOAD_ARCH ?= gfx90a
HIPCC ?= hipcc
BACKEND_OBJS = $(LBFAST_CUDA_CPP_SOURCES:.cu=.o)
BACKEND_ACC =
HOST_GREL =
HOST_GDBG = $(LBFAST_DEBUG_CHECKS)
F_SOURCES = $(filter-out lb_cuda_%.f90,$(LBFAST_F_SOURCES))
LINK_GPU =
ifeq ($(LBFAST_HIP_PLATFORM),amd)
BACKEND_DEFS = -DLBFAST_HIP_CPP
HIP_PATH_DIR ?= $(if $(ROCM_PATH),$(ROCM_PATH),$(shell hipconfig --path 2>/dev/null))
HIP_LIBDIR ?= $(HIP_PATH_DIR)/lib
LINK_LIBS = -L$(HIP_LIBDIR) $(LBFAST_HIP_LIBS) $(if $(LBFAST_DEBUG_LINK),$(LBFAST_CXX_RUNTIME_LIBS))
CUDART_CHECK = hiprt-check
else ifeq ($(LBFAST_HIP_PLATFORM),nvidia)
BACKEND_DEFS = -DLBFAST_HIP_CPP -DLBFAST_HIP_NVIDIA
HIP_INCLUDE ?=
CUDA_LIBDIR ?= $(abspath $(shell $(NVCC) --dryrun -c -x cu /dev/null -o /dev/null 2>&1 | sed -n 's/^\#\$$ TOP=//p' | head -1)/lib64)
LINK_LIBS = -L$(CUDA_LIBDIR) $(LBFAST_CUDART_LIBS) $(if $(LBFAST_DEBUG_LINK),$(LBFAST_CXX_RUNTIME_LIBS))
CUDART_CHECK = cudart-check hipnv-check
else
$(error LBFAST_HIP_PLATFORM must be amd (the default) or nvidia, not '$(LBFAST_HIP_PLATFORM)')
endif
else ifeq ($(LBFAST_BACKEND),cuda_fortran)
BACKEND_DEFS =
BACKEND_OBJS =
BACKEND_ACC = $(LBFAST_ACCFLAGS)
HOST_GREL = $(GREL)
HOST_GDBG = $(GDBG)
F_SOURCES = $(LBFAST_F_SOURCES)
LINK_GPU = $(LBFAST_LDFLAGS) -gpu=cc$(GPUCC),$(LBFAST_LINK_GPU_OPTS) $(LBFAST_INFO)
LINK_LIBS =
CUDART_CHECK =
else
$(error LBFAST_BACKEND must be cuda_fortran (the default), cuda_cpp or hip_cpp, not '$(LBFAST_BACKEND)')
endif
# The debug targets tell their link (the sub-make, through the environment) that it is a debug
# build: with cuda_cpp it adds the C++ run time (LBFAST_CXX_RUNTIME_LIBS); no effect otherwise.
nvfortran-debug nvfortran-mpi-debug gfortran-debug gfortran-mpi-debug ftn-mpi-debug: export LBFAST_DEBUG_LINK = 1
# nvcc code generation for GPUCC: all architectures, or the SASS of one
# compute capability (GPUCC=80: sm_80)
NVCC_ARCH = $(if $(filter all,$(GPUCC)),-arch=all,-arch=compute_$(GPUCC) -code=sm_$(GPUCC))
# NVTX ranges in the host functions of the C++ backend, for Nsight Systems
# (make ... LBFAST_BACKEND=cuda_cpp LBFAST_NVTX=1); off by default. The ranges
# use the header-only NVTX 3 of the CUDA toolkit, which needs libdl.
LBFAST_NVTX ?= 0
ifeq ($(LBFAST_NVTX),1)
NVTX_DEFS = -DLBFAST_NVTX
NVTX_LIBS = -ldl
else ifeq ($(LBFAST_NVTX),0)
NVTX_DEFS =
NVTX_LIBS =
else
$(error LBFAST_NVTX must be 0 (the default) or 1, not '$(LBFAST_NVTX)')
endif

# Flag sets composed from lbfast_build.mk
FREL  = $(LBFAST_RELEASE_OPT) $(LBFAST_FFLAGS) $(BACKEND_ACC) $(BACKEND_DEFS)
GREL  = -gpu=cc$(GPUCC),$(LBFAST_RELEASE_GPU_OPTS) $(LBFAST_INFO)
LDREL = $(LBFAST_RELEASE_LINK_OPT) $(BACKEND_ACC) $(LINK_GPU)
FDBG  = $(LBFAST_DEBUG_OPT) $(LBFAST_FFLAGS) $(BACKEND_ACC) $(BACKEND_DEFS)
GDBG  = -gpu=cc$(GPUCC),$(LBFAST_DEBUG_GPU_OPTS) $(LBFAST_INFO) $(LBFAST_DEBUG_CHECKS)
LDDBG = $(LBFAST_DEBUG_LINK_OPT) $(BACKEND_ACC) $(LINK_GPU) $(LBFAST_DEBUG_CHECKS)
# NVCCFLAGS of the targets: the flags of the compiler of the backend (nvcc for cuda_cpp and for
# hip_cpp on the NVIDIA platform, HIPCC for hip_cpp on AMD)
ifeq ($(LBFAST_BACKEND)$(LBFAST_HIP_PLATFORM),hip_cppamd)
BACKEND_CXX = $(HIPCC)
NVREL = $(LBFAST_RELEASE_OPT) -x hip --offload-arch=$(HIP_OFFLOAD_ARCH) $(LBFAST_HIP_FLAGS) $(LBFAST_HIP_RELEASE_GPU_OPTS) $(BACKEND_DEFS)
NVDBG = $(LBFAST_DEBUG_OPT) -x hip --offload-arch=$(HIP_OFFLOAD_ARCH) $(LBFAST_HIP_FLAGS) $(LBFAST_HIP_DEBUG_GPU_OPTS) $(BACKEND_DEFS)
else ifeq ($(LBFAST_BACKEND),hip_cpp)
BACKEND_CXX = $(NVCC)
NVREL = $(LBFAST_RELEASE_OPT) $(LBFAST_HIP_NVIDIA_FLAGS) -I$(HIP_INCLUDE) $(LBFAST_NVCC_FLAGS) $(LBFAST_NVCC_RELEASE_GPU_OPTS) $(NVCC_ARCH) $(BACKEND_DEFS) $(NVTX_DEFS)
NVDBG = $(LBFAST_DEBUG_OPT) $(LBFAST_HIP_NVIDIA_FLAGS) -I$(HIP_INCLUDE) $(LBFAST_NVCC_FLAGS) $(LBFAST_NVCC_DEBUG_GPU_OPTS) $(NVCC_ARCH) $(BACKEND_DEFS) $(NVTX_DEFS)
else
BACKEND_CXX = $(NVCC)
NVREL = $(LBFAST_RELEASE_OPT) $(LBFAST_NVCC_FLAGS) $(LBFAST_NVCC_RELEASE_GPU_OPTS) $(NVCC_ARCH) $(BACKEND_DEFS) $(NVTX_DEFS)
NVDBG = $(LBFAST_DEBUG_OPT) $(LBFAST_NVCC_FLAGS) $(LBFAST_NVCC_DEBUG_GPU_OPTS) $(NVCC_ARCH) $(BACKEND_DEFS) $(NVTX_DEFS)
endif

# Object lists from lbfast_build.mk; lb_cuda_*.o are compiled with FCUDAFLAGS
C_OBJS      = $(LBFAST_C_SOURCES:.c=.o)
NVML_C_OBJS = $(LBFAST_NVML_C_SOURCES:.c=.o)
NVML_F_OBJS = $(LBFAST_NVML_F_SOURCES:.f90=.o)
F_OBJS      = $(F_SOURCES:.f90=.o)
CUDA_OBJS   = $(filter lb_cuda_%.o,$(F_OBJS))
HOST_OBJS   = $(filter-out lb_cuda_%.o,$(F_OBJS))

def:	all

all:
	@echo "Error - you should specify a target machine!"
	@echo "Possible choices are:              "
	@echo "                                   "
	@echo "nvfortran                          "
	@echo "nvfortran-debug                    "
	@echo "nvfortran-mpi                      "
	@echo "nvfortran-mpi-debug                "
	@echo "nvfortran-nvml                     "
	@echo "nvfortran-nvml-mpi                 "
	@echo "gfortran, gfortran-mpi, gfortran-debug, gfortran-mpi-debug"
	@echo "                  (LBFAST_BACKEND=cuda_cpp only)"
	@echo "                                   "
	@echo "Possible choices for debugging are:"
	@echo "                                   "
	@echo "                                   "
	@echo "Please examine Makefile for further details "
	@echo "                                   "
	@echo "Add LBFAST_BACKEND=cuda_cpp to build the C++ CUDA backend of the"
	@echo "fused kernel (docs/CUDA_CPP_BACKEND.md); the default is cuda_fortran."

.PHONY: nvml-check

help: all
	
nvfortran:
	$(MAKE) CC=nvcc \
	FC=nvfortran \
	CFLAGS="$(LBFAST_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	FCUDAFLAGS="$(FREL) $(LBFAST_CUDAFLAGS) $(GREL) -I$(CURDIR) " \
	FFLAGS="$(FREL) $(HOST_GREL) -I$(CURDIR) " \
	LDFLAGS="$(LDREL) -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq
	
nvfortran-debug:
	$(MAKE) CC=nvcc \
	FC=nvfortran \
	CFLAGS="$(LBFAST_DEBUG_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVDBG) -I$(CURDIR) " \
	FCUDAFLAGS="$(FDBG) $(LBFAST_CUDAFLAGS) $(GDBG) -I$(CURDIR) " \
	FFLAGS="$(FDBG) $(HOST_GDBG) -I$(CURDIR) " \
	LDFLAGS="$(LDDBG) -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EX) BINROOT=$(BINROOT) seq

nvfortran-mpi:
	$(MAKE) CC=mpicc \
	FC=mpif90 \
	CFLAGS="$(LBFAST_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	FCUDAFLAGS="$(FREL) $(LBFAST_CUDAFLAGS) $(GREL) -I$(CURDIR) " \
	FFLAGS="$(FREL) $(HOST_GREL) -DMPI -I$(CURDIR) " \
	LDFLAGS="$(LDREL) -DMPI -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

nvfortran-mpi-debug:
	$(MAKE) CC=mpicc \
	FC=mpif90 \
	CFLAGS="$(LBFAST_DEBUG_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVDBG) -I$(CURDIR) " \
	FCUDAFLAGS="$(FDBG) $(LBFAST_CUDAFLAGS) $(GDBG) -I$(CURDIR) " \
	FFLAGS="$(FDBG) $(HOST_GDBG) -DMPI -I$(CURDIR) " \
	LDFLAGS="$(LDDBG) -DMPI -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

# Stop before compiling when NVML is not where NVML_INC and NVML_LIB point:
# an empty NVML_INC would otherwise compile nvml_wrapper.c without _NVML.
nvml-check:
	@test -f "$(NVML_INC)/nvml.h" || { \
	  echo "Error: nvml.h not found in NVML_INC=$(NVML_INC)"; \
	  echo "Load the NVIDIA HPC SDK module or set NVML_INC to the directory of nvml.h."; \
	  exit 1; }
	@test -f "$(NVML_LIB)/libnvidia-ml.so" || { \
	  echo "Error: libnvidia-ml.so not found in NVML_LIB=$(NVML_LIB)"; \
	  echo "Load the NVIDIA HPC SDK module or set NVML_LIB to the directory of libnvidia-ml.so."; \
	  exit 1; }

nvfortran-nvml: nvml-check
	$(MAKE) CC=nvcc \
	FC=nvfortran \
	CFLAGS="$(LBFAST_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	CFLAGSNVML="$(LBFAST_RELEASE_OPT) -I$(NVML_INC) -D_NVML -I$(CURDIR) " \
	FCUDAFLAGS="$(FREL) $(LBFAST_CUDAFLAGS) $(GREL) -D_NVML -I$(CURDIR) " \
	FFLAGS="$(FREL) $(HOST_GREL) -D_NVML -I$(CURDIR) " \
	LDFLAGS="$(LDREL) -I$(CURDIR) -o" \
	TYPE=seqnvml \
	EX=$(EXP) BINROOT=$(BINROOT) seqnvml

# gfortran as the host compiler (LBFAST_BACKEND=cuda_cpp only; the default backend needs nvfortran
# for OpenACC and CUDA Fortran), with the GNU flags of lbfast_build.mk. The MPI targets use the
# mpif90 and mpicc wrappers in the PATH, which must belong to an MPI library built with gfortran
# (its Fortran module mpi): gnu-check stops otherwise. The C helpers are compiled with gcc (mpicc),
# the backend with NVCC as for nvfortran (NVCC may carry -ccbin to choose its host compiler).
GNU_FREL  = $(LBFAST_GNU_RELEASE_OPT) $(LBFAST_GNU_FFLAGS) $(BACKEND_DEFS)
GNU_FDBG  = $(LBFAST_GNU_DEBUG_OPT) $(LBFAST_GNU_FFLAGS) $(BACKEND_DEFS) $(LBFAST_GNU_DEBUG_CHECKS)
GNU_LDREL = $(LBFAST_GNU_RELEASE_OPT)
GNU_LDDBG = $(LBFAST_GNU_DEBUG_OPT) $(LBFAST_GNU_DEBUG_CHECKS)

.PHONY: gnu-check
gfortran gfortran-debug: GNUFC=gfortran
gfortran-mpi gfortran-mpi-debug: GNUFC=mpif90
ftn-mpi ftn-mpi-debug: GNUFC=ftn
gnu-check:
	@test "$(LBFAST_BACKEND)" = cuda_cpp || test "$(LBFAST_BACKEND)" = hip_cpp || { \
	  echo "Error: the gfortran targets build only LBFAST_BACKEND=cuda_cpp or hip_cpp; the default backend"; \
	  echo "needs nvfortran (OpenACC and CUDA Fortran)."; exit 1; }
	@$(GNUFC) --version 2>/dev/null | head -1 | grep -q 'GNU Fortran' || { \
	  echo "Error: $(GNUFC) does not call gfortran: load a gfortran and, for the MPI targets, an MPI"; \
	  echo "library built with it (its mpif90 wrapper and Fortran module mpi)."; exit 1; }

gfortran: gnu-check
	$(MAKE) CC=gcc \
	FC=gfortran \
	CFLAGS="$(LBFAST_GNU_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	FFLAGS="$(GNU_FREL) -I$(CURDIR) " \
	LDFLAGS="$(GNU_LDREL) -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

gfortran-debug: gnu-check
	$(MAKE) CC=gcc \
	FC=gfortran \
	CFLAGS="$(LBFAST_GNU_DEBUG_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVDBG) -I$(CURDIR) " \
	FFLAGS="$(GNU_FDBG) -I$(CURDIR) " \
	LDFLAGS="$(GNU_LDDBG) -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EX) BINROOT=$(BINROOT) seq

gfortran-mpi: gnu-check
	$(MAKE) CC=mpicc \
	FC=mpif90 \
	CFLAGS="$(LBFAST_GNU_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	FFLAGS="$(GNU_FREL) -DMPI -I$(CURDIR) " \
	LDFLAGS="$(GNU_LDREL) -DMPI -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

gfortran-mpi-debug: gnu-check
	$(MAKE) CC=mpicc \
	FC=mpif90 \
	CFLAGS="$(LBFAST_GNU_DEBUG_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVDBG) -I$(CURDIR) " \
	FFLAGS="$(GNU_FDBG) -DMPI -I$(CURDIR) " \
	LDFLAGS="$(GNU_LDDBG) -DMPI -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

# ftn-mpi, ftn-mpi-debug: the Cray compiler wrappers of PrgEnv-gnu (LUMI): ftn (gfortran with the
# Fortran module mpi of Cray MPICH) and cc, with the GNU flags of the gfortran targets and
# LBFAST_GNU_CRAY_FFLAGS (lbfast_build.mk); the wrappers add the MPI library and, with
# craype-accel-amd-gfx90a, its GPU transport library. LBFAST_BACKEND=hip_cpp.
ftn-mpi: gnu-check
	$(MAKE) CC=cc \
	FC=ftn \
	CFLAGS="$(LBFAST_GNU_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	FFLAGS="$(GNU_FREL) $(LBFAST_GNU_CRAY_FFLAGS) -DMPI -I$(CURDIR) " \
	LDFLAGS="$(GNU_LDREL) -DMPI -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

ftn-mpi-debug: gnu-check
	$(MAKE) CC=cc \
	FC=ftn \
	CFLAGS="$(LBFAST_GNU_DEBUG_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVDBG) -I$(CURDIR) " \
	FFLAGS="$(GNU_FDBG) $(LBFAST_GNU_CRAY_FFLAGS) -DMPI -I$(CURDIR) " \
	LDFLAGS="$(GNU_LDDBG) -DMPI -I$(CURDIR) -o" \
	TYPE=seq \
	EX=$(EXP) BINROOT=$(BINROOT) seq

nvfortran-nvml-mpi: nvml-check
	$(MAKE) CC=mpicc \
	FC=mpif90 \
	CFLAGS="$(LBFAST_RELEASE_OPT) -I$(CURDIR) " \
	NVCCFLAGS="$(NVREL) -I$(CURDIR) " \
	CFLAGSNVML="$(LBFAST_RELEASE_OPT) -I$(NVML_INC) -D_NVML -I$(CURDIR) " \
	FCUDAFLAGS="$(FREL) $(LBFAST_CUDAFLAGS) $(GREL) -D_NVML -I$(CURDIR) " \
	FFLAGS="$(FREL) $(HOST_GREL) -D_NVML -DMPI -I$(CURDIR) " \
	LDFLAGS="$(LDREL) -DMPI -I$(CURDIR) -o" \
	TYPE=seqnvml \
	EX=$(EXP) BINROOT=$(BINROOT) seqnvml

seq: $(CUDART_CHECK) $(C_OBJS) $(BACKEND_OBJS) $(F_OBJS)
	$(FC) $(LDFLAGS) $(EX) $(C_OBJS) $(BACKEND_OBJS) $(F_OBJS) $(strip $(NVTX_LIBS) $(LINK_LIBS))

seqnvml: $(CUDART_CHECK) $(C_OBJS) $(BACKEND_OBJS) $(NVML_C_OBJS) $(NVML_F_OBJS) $(F_OBJS)
	$(FC) $(LDFLAGS) $(EX) $(C_OBJS) $(BACKEND_OBJS) $(NVML_C_OBJS) $(NVML_F_OBJS) $(F_OBJS) \
	-L$(NVML_LIB) -lnvidia-ml $(strip $(NVTX_LIBS) $(LINK_LIBS))

# hip_cpp on AMD: stop before the link when libamdhip64 is not where HIP_LIBDIR points; on NVIDIA when
# HIP_INCLUDE does not hold the headers of HIP for NVIDIA
.PHONY: hiprt-check hipnv-check
hiprt-check:
	@test -f "$(HIP_LIBDIR)/libamdhip64.so" || { \
	  echo "Error: libamdhip64.so not found in HIP_LIBDIR=$(HIP_LIBDIR)"; \
	  echo "Load the rocm module (ROCM_PATH) or set HIP_LIBDIR to the lib directory of the HIP runtime."; \
	  exit 1; }
hipnv-check:
	@test -f "$(HIP_INCLUDE)/hip/nvidia_detail/nvidia_hip_runtime.h" || { \
	  echo "Error: HIP_INCLUDE=$(HIP_INCLUDE) does not hold hip/hip_runtime.h and hip/nvidia_detail/"; \
	  echo "(HIP for NVIDIA: the headers of HIP and of hipother); LBFAST_HIP_PLATFORM=nvidia needs them."; \
	  exit 1; }

# cuda_cpp: stop before the link when the static CUDA runtime is not where CUDA_LIBDIR points
.PHONY: cudart-check
cudart-check:
	@test -f "$(CUDA_LIBDIR)/libcudart_static.a" || { \
	  echo "Error: libcudart_static.a not found in CUDA_LIBDIR=$(CUDA_LIBDIR)"; \
	  echo "Set CUDA_LIBDIR to the lib64 directory of the CUDA toolkit of NVCC=$(NVCC)."; \
	  exit 1; }

$(C_OBJS): %.o: %.c
	$(CC) $(CFLAGS) -c $<

ifneq ($(filter cuda_cpp hip_cpp,$(LBFAST_BACKEND)),)
$(BACKEND_OBJS): %.o: %.cu $(LBFAST_HEADERS) $(LBFAST_CUDA_CPP_HEADERS)
	$(BACKEND_CXX) $(NVCCFLAGS) -c $< -o $@
endif

$(NVML_C_OBJS): %.o: %.c $(LBFAST_HEADERS)
	$(CC) $(CFLAGSNVML) -c $<

$(HOST_OBJS) $(NVML_F_OBJS): %.o: %.f90 $(LBFAST_HEADERS)
	$(FC) $(FFLAGS) -c $<

$(CUDA_OBJS): %.o: %.f90 $(LBFAST_HEADERS)
	$(FC) $(FCUDAFLAGS) -c $<

clean-all:
	rm -rf *.mod *.o *.x *.dat *.i $(LBFAST_CUDA_CPP_SOURCES:.cu=.o)

clean:
	rm -rf *.mod *.o *.i $(LBFAST_CUDA_CPP_SOURCES:.cu=.o)
