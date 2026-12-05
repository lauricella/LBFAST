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
#endif

#ifdef TAYLORGREEN
#undef TWOCOMPONENT
#undef DENSRATIO
#undef INTERFACE_INCOMP
#endif

#ifdef DENSRATIO
#define INTERFACE_INCOMP
#endif

#if !defined(TWOCOMPONENT) && !defined(INTERNAL_OBSTACLES) && !defined(MULTIHIT)
#define FUSED_MOMENTS
#endif

/* Build features. A condition of the sources names the feature it needs, not the compiler flag or
   the backend that provides it (docs/CUDA_CPP_BACKEND.md, "Build features"). They are derived here
   from the GPU backend (LBFAST_CUDA_CPP, defined by make and CMake with LBFAST_BACKEND=cuda_cpp)
   and from the compiler (_OPENACC, defined by nvfortran -acc):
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
#if defined(_OPENACC) || defined(LBFAST_CUDA_CPP)
#define LBFAST_GPU
#endif
#if defined(LBFAST_GPU) && !defined(LBFAST_CUDA_CPP)
#define LBFAST_CUDA_FORTRAN
#endif
#ifdef LBFAST_CUDA_CPP
#define LBFAST_DEVICE_API
#endif
#if defined(_OPENACC) && !defined(LBFAST_CUDA_CPP)
#define LBFAST_OPENACC_FIELDS
#endif
