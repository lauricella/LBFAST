#!/usr/bin/env python3
"""Unit tests of the refusal classification of tests/suite_config.py (no build, no GPU):

  python3 tests/test_suite_config.py

The build logs below are the real output of the compilers of LBFAST for an #error of
backends/lbfast_backend_check.h or vars_module.f90 (nvcc 12.3 with gcc as host preprocessor, hipcc
of ROCm 7.2.4, nvfortran 24.3, gfortran 12.2.1; captured on 2026-12-16), and variants that must not
count as a correct refusal: another compiler error, the message only echoed, an #error with another
message, a build that went through. Scope: the refusals expected of the C++ backends, and their
agreement with backends/lbfast_backend_check.h (preprocessed with gcc, when present, for every
configuration of the options of the suites, with and without MULTIHIT).
"""
import itertools
import os
import shutil
import subprocess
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


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfg(backend, lattice="27", highorder=True, prc="8", strprc="8"):
    return {"backend": backend, "lattice": lattice, "highorder": highorder, "prc": prc,
            "strprc": strprc, "mixedprc": strprc != prc}


class Scope(unittest.TestCase):
    """The scope of the C++ backends as tests/suite_config.py states it."""

    def test_supported_configurations(self):
        # the defaults of the suites (D3Q27, HIGHORDER, PRC 8) and the other admitted precisions
        for be in sc.CPP_BACKENDS:
            for prc, strprc in (("8", "8"), ("4", "4"), ("8", "4")):
                for lat, ho in (("27", True), ("27", False), ("19", False), ("15", False)):
                    self.assertIsNone(sc.expected_refusal(cfg(be, lat, ho, prc, strprc), 1,
                                                          lattices={"15", "19", "27"}))

    def test_refused_configurations(self):
        lats = {"15", "19", "27"}
        for be in sc.CPP_BACKENDS:
            for prc, strprc in (("4", "2"), ("4", "8"), ("8", "2")):
                self.assertEqual(sc.expected_refusal(cfg(be, "27", True, prc, strprc), 1, lattices=lats),
                                 ("build", [sc.CPP_PRECISION]))
            self.assertEqual(sc.expected_refusal(cfg(be, "19", True), 1, lattices=lats),
                             ("build", [sc.HIGHORDER_LATTICE, sc.CPP_HIGHORDER_LATTICE]))
            self.assertEqual(sc.expected_refusal(cfg(be), 2, lattices=lats), ("build", [sc.CPP_COMPONENTS]))
            self.assertEqual(sc.expected_refusal(cfg(be), 1, True, lattices=lats),
                             ("build", [sc.CPP_COMPONENTS]))
            self.assertEqual(sc.expected_refusal(cfg(be, "27", True, "4", "2"), 2, lattices=lats),
                             ("build", [sc.CPP_PRECISION, sc.CPP_COMPONENTS]))
            self.assertEqual(sc.expected_refusal(cfg(be), 1, False, True, lattices=lats),
                             ("run", [sc.CPP_SOLID]))
        # the default backend: only the lattice of HIGHORDER (vars_module.f90)
        self.assertEqual(sc.expected_refusal(cfg(None, "19", True), 1), ("build", [sc.HIGHORDER_LATTICE]))
        for prc, strprc in (("4", "2"), ("8", "4"), ("4", "8")):
            self.assertIsNone(sc.expected_refusal(cfg("cuda_fortran", "27", True, prc, strprc), 2, True, True))

    @unittest.skipUnless(shutil.which("gcc") and os.path.exists(
        os.path.join(ROOT, "backends", "lbfast_backend_check.h")), "needs gcc and backends/")
    def test_agreement_with_the_guard(self):
        """For every configuration of the options (backend, lattice, HIGHORDER, PRC, STRPRC, components,
        obstacles) with and without MULTIHIT, the #error lines of the guard preprocessed as a build of it
        defines them: present exactly when a build refusal is expected, each one among the fragments
        expected, at least one fragment of the guard found (HIGHORDER_LATTICE is of vars_module.f90)."""
        lattices = sc.cpp_lattices(ROOT)
        n = 0
        for be, nv in (("cuda_cpp", False), ("hip_cpp", False), ("hip_cpp", True)):
            for lat, ho, (prc, strprc), comp, obst, mh in itertools.product(
                    ("15", "19", "27"), (False, True),
                    itertools.product(("4", "8"), ("2", "4", "8")), (1, 2), (False, True), (False, True)):
                c = cfg(be, lat, ho, prc, strprc)
                d = ["-DLATTICE=" + lat, "-DPRC=" + prc, "-DSTRPRC=" + strprc,
                     "-DGPUTILEX=8", "-DGPUTILEY=8", "-DGPUTILEZ=8",
                     "-DLBFAST_CUDA_CPP" if be == "cuda_cpp" else "-DLBFAST_HIP_CPP"]
                d += ["-DLBFAST_HIP_NVIDIA"] if nv else []
                d += ["-DMIXEDPRC"] if strprc != prc else []
                d += ["-DHIGHORDER"] if ho else []
                d += ["-DMULTIHIT"] if mh else []
                d += ["-DTWOCOMPONENT"] if comp == 2 else []
                d += ["-DINTERNAL_OBSTACLES"] if obst else []
                # defines.h: FUSED_MOMENTS without TWOCOMPONENT, INTERNAL_OBSTACLES and MULTIHIT
                d += ["-DFUSED_MOMENTS"] if (comp == 1 and not obst and not mh) else []
                p = subprocess.run(["gcc", "-E", "-P", "-x", "c", "-", "-I" + ROOT] + d,
                                   input='#include "backends/lbfast_backend_check.h"\n',
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                errors = [line for line in p.stderr.splitlines() if "#error" in line]
                expected = sc.expected_refusal(c, comp, obst, lattices=lattices)
                label = "{} nvidia={} {}".format(be, nv, d)
                if expected is None or expected[0] != "build":
                    self.assertEqual(errors, [], label)
                else:
                    self.assertTrue(errors, label)
                    for e in errors:
                        self.assertTrue(any(f in e for f in expected[1]), "{}: {}".format(label, e))
                    guard = [f for f in expected[1] if f != sc.HIGHORDER_LATTICE]
                    self.assertTrue(any(f in e for f in guard for e in errors), label)
                n += 1
        self.assertEqual(n, 3 * 3 * 2 * 6 * 2 * 2 * 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
