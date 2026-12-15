#!/usr/bin/env python3
"""Unit tests of the refusal classification of tests/suite_config.py (no build, no GPU):

  python3 tests/test_suite_config.py

The build logs below are the real output of the compilers of LBFAST for an #error of
backends/lbfast_backend_check.h or vars_module.f90 (nvcc 12.3 with gcc as host preprocessor, hipcc
of ROCm 7.2.4, nvfortran 24.3, gfortran 12.2.1; captured on 2026-12-16), and variants that must not
count as a correct refusal: another compiler error, the message only echoed, an #error with another
message, a build that went through.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import suite_config as sc  # noqa: E402

LAT = "LBFAST_BACKEND=cuda_cpp supports only LATTICE 19 (D3Q19) so far; build this configuration with LBFAST_BACKEND=cuda_fortran (the default)."
NVCC = """In file included from backends/cuda/lbfast_fused_cuda.cu:17:
./backends/lbfast_backend_check.h:14:2: error: #error "{0}"
 #error "{0}"
  ^~~~~
make: *** [Makefile:301: backends/cuda/lbfast_fused_cuda.o] Error 1
""".format(LAT)
HIP = """In file included from backends/cuda/lbfast_fused_cuda.cu:17:
./backends/lbfast_backend_check.h:34:2: error: "{0}"
   34 | #error "{0}"
      |  ^
1 error generated when compiling for gfx90a.
failed to execute:/opt/rocm/bin/clang++  --offload-arch=gfx90a -O3  -std=c++17 -x hip -DLBFAST_HIP_CPP -I. -c backends/cuda/lbfast_fused_cuda.cu -o "y.o"
""".format(LAT.replace("cuda_cpp", "hip_cpp"))
HO = "HIGHORDER: if the macro HIGHORDER is defined you MUST USE -DLATTICE=27 or #define LATTICE 27"
NVF = """NVFORTRAN-W-0967-#warning --  "Compiling with NVIDIA!" (vars_module.f90: 4)
NVFORTRAN-F-0949-#error --  "{0}" (vars_module.f90: 108)
NVFORTRAN/x86-64 Linux 24.3-0: compilation aborted
make: *** [Makefile:280: vars_module.o] Error 2
""".format(HO)
GF = """vars_module.f90:108:2:

  108 | #error "{0}"
      |  1~~~~
Error: #error "{0}"
""".format(HO)
OTHER = """lb_cuda_fused_module.f90:12:3: error: expected ';' before 'x'
"""
SYNTAX = """NVFORTRAN-S-0034-Syntax error at or near '//' (vars_module.f90: 176)
"""


class Refusals(unittest.TestCase):
    def ok(self, log, frags, code=2, built=False):
        return sc.check_build_refusal(code, built, log, frags)

    def bad(self, log, frags, code=2, built=False):
        with self.assertRaises(RuntimeError):
            sc.check_build_refusal(code, built, log, frags)

    def test_real_refusals(self):
        self.assertIn(sc.CPP_LATTICE, self.ok(NVCC, [sc.CPP_LATTICE]))
        self.assertIn(sc.CPP_LATTICE, self.ok(HIP, [sc.CPP_LATTICE]))
        self.assertIn("HIGHORDER", self.ok(NVF, [sc.HIGHORDER_LATTICE]))
        self.assertIn("HIGHORDER", self.ok(GF, [sc.HIGHORDER_LATTICE]))

    def test_other_error_is_not_a_refusal(self):
        self.bad(OTHER, [sc.CPP_LATTICE])                 # a generic compilation error
        self.bad(SYNTAX + NVF, [sc.HIGHORDER_LATTICE])    # the guard and another error
        self.bad(NVCC + OTHER, [sc.CPP_LATTICE])

    def test_message_only_echoed(self):
        self.bad("echo '{}'\nmake: *** [x] Error 2\n".format(LAT), [sc.CPP_LATTICE])

    def test_another_reason(self):
        self.bad(NVCC, [sc.CPP_PRECISION])                # refused, but for another reason
        self.bad(NVCC, [sc.CPP_LATTICE, sc.CPP_PRECISION][1:])

    def test_build_went_through(self):
        self.bad(NVCC, [sc.CPP_LATTICE], code=0)
        self.bad(NVCC, [sc.CPP_LATTICE], built=True)

    def test_lattices_of_the_guard(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        got = sc.cpp_lattices(here)
        self.assertTrue(got is None or got <= {"15", "19", "27"})
        cfg = {"backend": "cuda_cpp", "lattice": "15", "highorder": False, "prc": "4", "mixedprc": False}
        self.assertEqual(sc.expected_refusal(cfg, 1, lattices={"19"}), ("build", [sc.CPP_LATTICE]))
        self.assertIsNone(sc.expected_refusal(cfg, 1, lattices={"15", "19", "27"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
