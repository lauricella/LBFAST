/* backends/lbfast_backend_check.h: configurations accepted by the C++ CUDA backend.

   The C++ backend is selected at build time with LBFAST_BACKEND=cuda_cpp (Makefile and CMake),
   which defines LBFAST_CUDA_CPP for every source. It replaces only the CUDA Fortran kernel
   fused_LB_kernel, and only for the configurations it has been verified on
   (docs/CUDA_CPP_BACKEND.md): D3Q15, D3Q19 or D3Q27 with the second-order kernel (not HIGHORDER,
   the high-order D3Q27 kernel, which has its own guard), single precision without MIXEDPRC,
   single-component flow without internal obstacles (FUSED_MOMENTS), no BOUNCE_BACK and no
   SMAGORINSKI, 8 x 8 x 8 tiles. Any other configuration stops the build with one of the messages
   below. This file is included after defines.h by the sources of backends/cuda/ and by
   backend_driver_module.f90, so the message appears whichever is compiled first. The HIP backend (LBFAST_BACKEND=hip_cpp,
   macro LBFAST_HIP_CPP) shares the sources and the scope of the CUDA one; its messages follow. */
#ifdef LBFAST_CUDA_CPP
#if LATTICE != 15 && LATTICE != 19 && LATTICE != 27
#error "LBFAST_BACKEND=cuda_cpp supports only LATTICE 15, 19 or 27 (D3Q15, D3Q19, D3Q27); build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#ifdef HIGHORDER
#error "LBFAST_BACKEND=cuda_cpp does not support HIGHORDER (the high-order D3Q27 kernel) so far, only the second-order kernel of D3Q15, D3Q19 and D3Q27; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if PRC != 4 || defined(MIXEDPRC)
#error "LBFAST_BACKEND=cuda_cpp supports only single precision (PRC 4, noMIXEDPRC) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if defined(TWOCOMPONENT) || defined(DENSRATIO) || defined(INTERNAL_OBSTACLES) || defined(MULTIHIT) || !defined(FUSED_MOMENTS)
#error "LBFAST_BACKEND=cuda_cpp supports only one-component flows without internal obstacles (FUSED_MOMENTS) so far; use LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if defined(BOUNCE_BACK) || defined(SMAGORINSKI)
#error "LBFAST_BACKEND=cuda_cpp does not support BOUNCE_BACK or SMAGORINSKI so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if !defined(GPUTILEX) || !defined(GPUTILEY) || !defined(GPUTILEZ)
#error "LBFAST_BACKEND=cuda_cpp needs GPUTILEX, GPUTILEY and GPUTILEZ defined as 8 in defines.h."
#elif GPUTILEX != 8 || GPUTILEY != 8 || GPUTILEZ != 8
#error "LBFAST_BACKEND=cuda_cpp needs 8 x 8 x 8 tiles (GPUTILEX, GPUTILEY, GPUTILEZ = 8)."
#endif
#endif

#ifdef LBFAST_HIP_CPP
#if LATTICE != 15 && LATTICE != 19 && LATTICE != 27
#error "LBFAST_BACKEND=hip_cpp supports only LATTICE 15, 19 or 27 (D3Q15, D3Q19, D3Q27); build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#ifdef HIGHORDER
#error "LBFAST_BACKEND=hip_cpp does not support HIGHORDER (the high-order D3Q27 kernel) so far, only the second-order kernel of D3Q15, D3Q19 and D3Q27; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if PRC != 4 || defined(MIXEDPRC)
#error "LBFAST_BACKEND=hip_cpp supports only single precision (PRC 4, noMIXEDPRC) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if defined(TWOCOMPONENT) || defined(DENSRATIO) || defined(INTERNAL_OBSTACLES) || defined(MULTIHIT) || !defined(FUSED_MOMENTS)
#error "LBFAST_BACKEND=hip_cpp supports only one-component flows without internal obstacles (FUSED_MOMENTS) so far; use LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if defined(BOUNCE_BACK) || defined(SMAGORINSKI)
#error "LBFAST_BACKEND=hip_cpp does not support BOUNCE_BACK or SMAGORINSKI so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if !defined(GPUTILEX) || !defined(GPUTILEY) || !defined(GPUTILEZ)
#error "LBFAST_BACKEND=hip_cpp needs GPUTILEX, GPUTILEY and GPUTILEZ defined as 8 in defines.h."
#elif GPUTILEX != 8 || GPUTILEY != 8 || GPUTILEZ != 8
#error "LBFAST_BACKEND=hip_cpp needs 8 x 8 x 8 tiles (GPUTILEX, GPUTILEY, GPUTILEZ = 8)."
#endif
#endif

/* EXPERIMENTAL (branch cpp-fused-grouped-lds, not a supported build): the number of post-collision
   coefficients that the fused kernel of the C++ backends keeps in shared memory at a time,
   LBFAST_FUSED_SLOTS: 10 (the default, the kernel qualified so far) or 5 (the grouped buffer, half the
   shared memory, three barriers); and, with 5, LBFAST_FUSED_GROUP_MODE: how a thread holds the
   coefficients 6-10 until they are written (1 in registers, 2 recomputed from global memory, 3 the
   updated velocities kept and the second-order moments read again). Both are set in defines.h. */
#ifndef LBFAST_FUSED_SLOTS
#define LBFAST_FUSED_SLOTS 10
#endif
#ifndef LBFAST_FUSED_GROUP_MODE
#define LBFAST_FUSED_GROUP_MODE 1
#endif
#if LBFAST_FUSED_SLOTS != 10
#if !defined(LBFAST_CUDA_CPP) && !defined(LBFAST_HIP_CPP)
#error "LBFAST_FUSED_SLOTS (experimental) applies to the fused kernel of LBFAST_BACKEND=cuda_cpp or hip_cpp only."
#endif
#if LBFAST_FUSED_SLOTS != 5
#error "LBFAST_FUSED_SLOTS (experimental) must be 10 (the default) or 5."
#endif
#if LBFAST_FUSED_GROUP_MODE < 1 || LBFAST_FUSED_GROUP_MODE > 3
#error "LBFAST_FUSED_GROUP_MODE (experimental) must be 1, 2 or 3."
#endif
#endif
