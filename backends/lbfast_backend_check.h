/* backends/lbfast_backend_check.h: configurations accepted by the C++ backends (cuda_cpp and hip_cpp).

   A C++ backend is selected at build time with LBFAST_BACKEND=cuda_cpp or LBFAST_BACKEND=hip_cpp (Makefile
   and CMake), which defines LBFAST_CUDA_CPP or LBFAST_HIP_CPP for every source. It replaces the fused
   collide-and-stream kernel of CUDA Fortran (fused_LB_kernel; with HIGHORDER, EXPERIMENTAL on the branch
   cpp-highorder, fused_LB_kernel_h), the device memory of the fields and the halo exchange of the moments, and
   only for the configurations it has been verified on (docs/CUDA_CPP_BACKEND.md): D3Q15, D3Q19 or D3Q27 with
   the second-order kernel, and D3Q27 with the high-order kernel; single precision (PRC 4 without MIXEDPRC)
   and, EXPERIMENTAL, 8-byte arithmetic (PRC 8 without MIXEDPRC, and PRC 8 with MIXEDPRC and STRPRC 4);
   single-component flow without internal obstacles (FUSED_MOMENTS; EXPERIMENTAL, branch cpp-moments: MULTIHIT with
   the moment kernel; with HIGHORDER, branch cpp-highorder-multihit), no BOUNCE_BACK and no SMAGORINSKI,
   8 x 8 x 8 tiles. Any other configuration stops the build with one of the messages below. This file is
   included after defines.h by the sources of backends/cuda/ and by backend_driver_module.f90, so the
   message appears whichever is compiled first. The two backends share the sources and the scope; the
   messages of hip_cpp follow those of cuda_cpp. */
#ifdef LBFAST_CUDA_CPP
#if LATTICE != 15 && LATTICE != 19 && LATTICE != 27
#error "LBFAST_BACKEND=cuda_cpp supports only LATTICE 15, 19 or 27 (D3Q15, D3Q19, D3Q27); build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
/* HIGHORDER (the high-order D3Q27 kernel): EXPERIMENTAL (branch cpp-highorder), only with LATTICE 27 (vars_module.f90
   stops any other lattice) and in the scope of the second-order kernel below */
#if defined(HIGHORDER) && LATTICE != 27
#error "LBFAST_BACKEND=cuda_cpp supports HIGHORDER only with LATTICE 27 (the high-order D3Q27 kernel)."
#endif
/* precisions: single precision (PRC 4 without MIXEDPRC, qualified) and, EXPERIMENTAL (in development since
   2026-12-17, qualified only within the scope of docs/CUDA_CPP_BACKEND.md, Precisions and compute geometries),
   double precision (PRC 8 without MIXEDPRC) and mixed precision with 8-byte arithmetic and 4-byte storage
   (PRC 8, MIXEDPRC, STRPRC 4); not PRC 4 with MIXEDPRC, not STRPRC 2 */
#if !(PRC == 4 && !defined(MIXEDPRC)) && !(PRC == 8 && !defined(MIXEDPRC)) && !(PRC == 8 && defined(MIXEDPRC) && STRPRC == 4)
#error "LBFAST_BACKEND=cuda_cpp supports only single precision (PRC 4, noMIXEDPRC) and, experimentally, double precision (PRC 8, noMIXEDPRC) and mixed precision with 4-byte storage (PRC 8, MIXEDPRC, STRPRC 4) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
/* one component without internal obstacles: FUSED_MOMENTS (qualified) and, EXPERIMENTAL (branch cpp-moments), MULTIHIT
   (the ABC forcing, FUSED_MOMENTS switched off by defines.h) with the moment kernel of backends/cuda/lbfast_moments_cuda.cu;
   with the second-order kernel and, EXPERIMENTAL (branch cpp-highorder-multihit), with the high-order kernel */
#if defined(TWOCOMPONENT) || defined(DENSRATIO) || defined(INTERNAL_OBSTACLES) || (!defined(FUSED_MOMENTS) && !defined(MULTIHIT))
#error "LBFAST_BACKEND=cuda_cpp supports only one-component flows without internal obstacles (FUSED_MOMENTS, and experimentally MULTIHIT) so far; use LBFAST_BACKEND=cuda_fortran (the default)."
#endif
/* HIGHORDER with MULTIHIT: refused here until 2027-01; now admitted (EXPERIMENTAL): the branch without FUSED_MOMENTS of
   node_phase1 (backends/cuda/lbfast_fused_cuda.cu) reads the force the moment kernel stores at every node, as
   fused_LB_kernel_h of CUDA Fortran; its verification: docs/CUDA_CPP_BACKEND.md, High order with MULTIHIT */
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
/* precisions: as for cuda_cpp (8-byte arithmetic EXPERIMENTAL; on AMD the default compute geometry with 8-byte
   arithmetic is Tp, the only one whose shared buffer fits the 64 KiB of LDS of a workgroup; at high order Tp
   with the grouped buffer in every precision) */
#if !(PRC == 4 && !defined(MIXEDPRC)) && !(PRC == 8 && !defined(MIXEDPRC)) && !(PRC == 8 && defined(MIXEDPRC) && STRPRC == 4)
#error "LBFAST_BACKEND=hip_cpp supports only single precision (PRC 4, noMIXEDPRC) and, experimentally, double precision (PRC 8, noMIXEDPRC) and mixed precision with 4-byte storage (PRC 8, MIXEDPRC, STRPRC 4) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
/* one component without internal obstacles: FUSED_MOMENTS (qualified) and, EXPERIMENTAL (branch cpp-moments), MULTIHIT
   (the ABC forcing, FUSED_MOMENTS switched off by defines.h) with the moment kernel of backends/cuda/lbfast_moments_cuda.cu;
   with the second-order kernel and, EXPERIMENTAL (branch cpp-highorder-multihit), with the high-order kernel */
#if defined(TWOCOMPONENT) || defined(DENSRATIO) || defined(INTERNAL_OBSTACLES) || (!defined(FUSED_MOMENTS) && !defined(MULTIHIT))
#error "LBFAST_BACKEND=hip_cpp supports only one-component flows without internal obstacles (FUSED_MOMENTS, and experimentally MULTIHIT) so far; use LBFAST_BACKEND=cuda_fortran (the default)."
#endif
/* HIGHORDER with MULTIHIT: admitted on NVIDIA and, to be qualified there (the LUMI package lumi_homh; until then the
   restart line of print_module.f90 says it has no restart test), on AMD GPUs; EXPERIMENTAL, as for cuda_cpp above (the
   same sources); refused here until 2027-01 */
#if defined(BOUNCE_BACK) || defined(SMAGORINSKI)
#error "LBFAST_BACKEND=hip_cpp does not support BOUNCE_BACK or SMAGORINSKI so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
#endif
#if !defined(GPUTILEX) || !defined(GPUTILEY) || !defined(GPUTILEZ)
#error "LBFAST_BACKEND=hip_cpp needs GPUTILEX, GPUTILEY and GPUTILEZ defined as 8 in defines.h."
#elif GPUTILEX != 8 || GPUTILEY != 8 || GPUTILEZ != 8
#error "LBFAST_BACKEND=hip_cpp needs 8 x 8 x 8 tiles (GPUTILEX, GPUTILEY, GPUTILEZ = 8)."
#endif
#endif
