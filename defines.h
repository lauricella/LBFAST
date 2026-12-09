/* User choices. CMake builds configured with LBFAST_USE_DEFINES_H=OFF
   skip this block and include lbfast_config.h, which CMake generates in
   the build directory from these lines and its cache variables. */
#ifndef LBFAST_CMAKE_CONFIG
#define LATTICE 27
#define HIGHORDER

#define TWOCOMPONENT
#define DENSRATIO
#define CSF

#define DOBENCHMARK
#define DOXDMF
#define noWRITEPRESS

#define noREPULSIVE_FLUX

#define noSMAGORINSKI

#define noINTERNAL_OBSTACLES

#define GPUTILEX 8
#define GPUTILEY 8
#define GPUTILEZ 8

#define ASYNCMPI

#define PRC 8

#define noMIXEDPRC
#define STRPRC 8

#define noVELUNIFORMV
#define noPOISEUILLE
#define noPOISEUILLESTARTREST
#define noTWOPOISEUILLE
#define noTAYLORGREEN
#define noLAMBTEST
#define noLAPLACE
#define noCAPILLARYWAVE

#define USEGNUPLOT
#define noPRINTPHI
#else
#include "lbfast_config.h"
#endif

/* Benchmark selectors. Each selects, under DOBENCHMARK, the initial condition of one benchmark
   (init_conditions_module.f90), and also its diagnostics and theory files (statistics.f90,
   integrator_module.f90, print_module.f90), which do not test DOBENCHMARK. Without DOBENCHMARK the
   run starts from the generic initial condition or from the files of lreadinit, so a selector
   would report the diagnostics of a benchmark that is not run; two selectors would mix two
   benchmarks. These combinations stop the build, in make and in CMake (also with
   LBFAST_USE_DEFINES_H=OFF, whose lbfast_config.h is included above). */
#if !defined(DOBENCHMARK) && (defined(TAYLORGREEN) || defined(LAPLACE) || defined(LAMBTEST) || \
    defined(CAPILLARYWAVE) || defined(POISEUILLE) || defined(POISEUILLESTARTREST) || \
    defined(TWOPOISEUILLE) || defined(VELUNIFORMV))
#error A benchmark selector (TAYLORGREEN LAPLACE LAMBTEST CAPILLARYWAVE POISEUILLE POISEUILLESTARTREST TWOPOISEUILLE VELUNIFORMV) needs DOBENCHMARK
#endif
#if defined(TAYLORGREEN) + defined(LAPLACE) + defined(LAMBTEST) + defined(CAPILLARYWAVE) + \
    defined(POISEUILLE) + defined(TWOPOISEUILLE) + defined(VELUNIFORMV) > 1
#error At most one benchmark selector (TAYLORGREEN LAPLACE LAMBTEST CAPILLARYWAVE POISEUILLE TWOPOISEUILLE VELUNIFORMV) can be defined
#endif
#if defined(POISEUILLESTARTREST) && !defined(POISEUILLE)
#error POISEUILLESTARTREST is a variant of POISEUILLE and needs it
#endif

#ifdef LAPLACE
#define TWOCOMPONENT
#define DENSRATIO
#define PRINTPHI
#define WRITEPRESS
#endif

#ifdef LAMBTEST
#define TWOCOMPONENT
#define DENSRATIO
#define PRINTPHI
#define WRITEPRESS
#endif

#ifdef CAPILLARYWAVE
#define TWOCOMPONENT
#define DENSRATIO
#define PRINTPHI
#endif

#ifdef TWOPOISEUILLE
#define INTERNAL_OBSTACLES
#define TWOCOMPONENT
#define DENSRATIO
#define PRINTPHI
#endif

#ifdef POISEUILLE
#define INTERNAL_OBSTACLES
#undef TWOCOMPONENT
#undef DENSRATIO
#undef INTERFACE_INCOMP
#undef CSF
#endif

#ifdef TAYLORGREEN
#undef TWOCOMPONENT
#undef DENSRATIO
#undef INTERFACE_INCOMP
#undef CSF
#endif

/* CSF (the capillary force of the continuum-surface-force model) and DENSRATIO (the variable
   density of the two components) act on the phase field and exist only with TWOCOMPONENT: in a
   one-component build of the default backend, CSF failed at link (undefined reference to
   compute_csf_force_kernel) and DENSRATIO at compile (NVFORTRAN-S-0520 on rho_b), and the C++
   backend accepted CSF without using it. The one-component selectors above switch them off with
   TWOCOMPONENT; any other one-component build that keeps them stops here, in make and in CMake.
   These checks come after the selectors, so that the changes of a selector are applied first. */
#if defined(CSF) && !defined(TWOCOMPONENT)
#error CSF needs TWOCOMPONENT: switch CSF off in a one-component build (noCSF in defines.h, -DCSF=OFF with CMake)
#endif
#if defined(DENSRATIO) && !defined(TWOCOMPONENT)
#error DENSRATIO needs TWOCOMPONENT: switch DENSRATIO off in a one-component build (noDENSRATIO in defines.h, -DDENSRATIO=OFF with CMake)
#endif

#ifdef DENSRATIO
#define INTERFACE_INCOMP
#endif

#if !defined(TWOCOMPONENT) && !defined(INTERNAL_OBSTACLES) && !defined(MULTIHIT)
#define FUSED_MOMENTS
#endif

/* Build features. A condition of the sources names the feature it needs, not the compiler flag or
   the backend that provides it (docs/CUDA_CPP_BACKEND.md, "Build features"). They are derived here
   from the GPU backend (LBFAST_CUDA_CPP, defined by make and CMake with LBFAST_BACKEND=cuda_cpp;
   LBFAST_HIP_CPP, with LBFAST_BACKEND=hip_cpp) and from the compiler (_OPENACC, defined by
   nvfortran -acc):
     LBFAST_CPP_BACKEND     one of the C++ backends (cuda_cpp or hip_cpp): the device memory, the
                            fused kernel and the halo exchange of the moments are in backends/,
                            behind the C interface; every condition of the Fortran sources that is
                            the same for the two uses this name;
     LBFAST_GPU             the build runs on a GPU: the default backend (OpenACC and CUDA
                            Fortran) or the C++ backend;
     LBFAST_CUDA_FORTRAN    the CUDA Fortran modules lb_cuda_*.f90 are part of the build (the
                            default backend; the C++ backend builds without them);
     LBFAST_DEVICE_API      the GPU of each rank is counted, selected and described through the C
                            interface of the backend (backends/lbfast_backend.h, "Devices"), not
                            through the OpenACC runtime;
     LBFAST_OPENACC_FIELDS  the fields and tables of the time loop have device copies in the
                            OpenACC data region of the integrator (the default backend; the C++
                            backend owns the device memory of its fields).
   _OPENACC itself marks the OpenACC runtime and its API: acc_* calls, directives, host_data. */
#if defined(LBFAST_CUDA_CPP) && defined(LBFAST_HIP_CPP)
#error "LBFAST_CUDA_CPP and LBFAST_HIP_CPP are both defined: LBFAST_BACKEND selects one backend."
#endif
#if defined(LBFAST_CUDA_CPP) || defined(LBFAST_HIP_CPP)
#define LBFAST_CPP_BACKEND
#endif
#if defined(_OPENACC) || defined(LBFAST_CPP_BACKEND)
#define LBFAST_GPU
#endif
#if defined(LBFAST_GPU) && !defined(LBFAST_CPP_BACKEND)
#define LBFAST_CUDA_FORTRAN
#endif
#ifdef LBFAST_CPP_BACKEND
#define LBFAST_DEVICE_API
#endif
#if defined(_OPENACC) && !defined(LBFAST_CPP_BACKEND)
#define LBFAST_OPENACC_FIELDS
#endif
