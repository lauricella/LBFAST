/* backends/lbfast_backend_check.h: configurations accepted by the C++ CUDA backend.

   The C++ backend is selected at build time with LBFAST_BACKEND=cuda_cpp (Makefile and CMake),
   which defines LBFAST_CUDA_CPP for every source. It replaces only the CUDA Fortran kernel
   fused_LB_kernel, and only for the configurations it has been verified on
   (docs/CUDA_CPP_BACKEND.md): D3Q15, D3Q19 or D3Q27 with the second-order kernel (and, EXPERIMENTAL on the
   branch cpp-highorder, D3Q27 with HIGHORDER, the high-order kernel), single precision without MIXEDPRC,
   single-component flow without internal obstacles (FUSED_MOMENTS), no BOUNCE_BACK and no
   SMAGORINSKI, 8 x 8 x 8 tiles. Any other configuration stops the build with one of the messages
   below. This file is included after defines.h by the sources of backends/cuda/ and by
   backend_driver_module.f90, so the message appears whichever is compiled first. The HIP backend (LBFAST_BACKEND=hip_cpp,
   macro LBFAST_HIP_CPP) shares the sources and the scope of the CUDA one; its messages follow. */
#ifdef LBFAST_CUDA_CPP
#if LATTICE != 15 && LATTICE != 19 && LATTICE != 27
#error "LBFAST_BACKEND=cuda_cpp supports only LATTICE 15, 19 or 27 (D3Q15, D3Q19, D3Q27); build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
/* HIGHORDER (the high-order D3Q27 kernel): EXPERIMENTAL (branch cpp-highorder), only with LATTICE 27 (vars_module.f90
   stops any other lattice) and in the scope of the second-order kernel below */
#if defined(HIGHORDER) && LATTICE != 27
#error "LBFAST_BACKEND=cuda_cpp supports HIGHORDER only with LATTICE 27 (the high-order D3Q27 kernel)."
#endif
/* precisions: single precision (PRC 4 without MIXEDPRC, qualified) and, EXPERIMENTAL (branch cpp-precision-tp,
   not qualified), double precision (PRC 8 without MIXEDPRC) and mixed precision with 8-byte arithmetic and
   4-byte storage (PRC 8, MIXEDPRC, STRPRC 4); not PRC 4 with MIXEDPRC, not STRPRC 2 */
#if !(PRC == 4 && !defined(MIXEDPRC)) && !(PRC == 8 && !defined(MIXEDPRC)) && !(PRC == 8 && defined(MIXEDPRC) && STRPRC == 4)
#error "LBFAST_BACKEND=cuda_cpp supports only single precision (PRC 4, noMIXEDPRC) and, experimentally, double precision (PRC 8, noMIXEDPRC) and mixed precision with 4-byte storage (PRC 8, MIXEDPRC, STRPRC 4) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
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
/* HIGHORDER (the high-order D3Q27 kernel): EXPERIMENTAL (branch cpp-highorder), only with LATTICE 27 (vars_module.f90
   stops any other lattice) and in the scope of the second-order kernel below */
#if defined(HIGHORDER) && LATTICE != 27
#error "LBFAST_BACKEND=hip_cpp supports HIGHORDER only with LATTICE 27 (the high-order D3Q27 kernel)."
#endif
/* precisions: as for cuda_cpp (double precision EXPERIMENTAL; on AMD the default compute geometry with 8-byte
   arithmetic is Tp, the only one whose shared buffer fits the 64 KiB of LDS of a workgroup) */
#if !(PRC == 4 && !defined(MIXEDPRC)) && !(PRC == 8 && !defined(MIXEDPRC)) && !(PRC == 8 && defined(MIXEDPRC) && STRPRC == 4)
#error "LBFAST_BACKEND=hip_cpp supports only single precision (PRC 4, noMIXEDPRC) and, experimentally, double precision (PRC 8, noMIXEDPRC) and mixed precision with 4-byte storage (PRC 8, MIXEDPRC, STRPRC 4) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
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
