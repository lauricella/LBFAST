# Short regression test suite

## Purpose

The `tests/` directory contains reduced versions of every physical validation
case documented for LBFAST. They provide a quick build-and-run regression
suite for development. These short runs do not replace the quantitative
benchmarks: they check that each compile-time configuration builds, starts,
produces finite diagnostics, and follows the expected initial physical trend.

## Cases and checks

| Test | Reduced domain | Steps | Pass condition |
|---|---:|---:|---|
| CSF Laplace | `32^3`, `R=8` | 20 | Positive pressure jump and effective surface tension; finite measured radius. |
| Planar capillary wave | `32 x 64 x 8` | 20 | Conserved phase mass and CSF Fourier projection within a broad regression bound. |
| Lamb oscillation | `40^3` | 20 | Finite ellipsoidal interface dimensions and bounded deformation. |
| Taylor--Green | `32^3` | 30 | At least three finite samples and decreasing kinetic energy. |
| Forced Poiseuille | `16 x 8 x 16` | 100 | Positive, symmetric force-generated flow and zero velocity on solid planes. |
| Build systems | `32^3` (Laplace) | 20 | `make` and CMake compile the same sources with the same flags, and their executables write byte-identical output, restart and RAW files included. |

The build-system case runs `tests/check_build_systems.py` on the Laplace
configuration: it builds the solver with `make` and with CMake (in
`tests/results/build_systems/cmake`) and compares compiler commands and
outputs, as described in [`CMAKE.md`](CMAKE.md). It is reported as `SKIP` when
`cmake` is not available.

All dimensions are multiples of the default `8 x 8 x 8` GPU tile. Field and
visualization output is disabled in the reduced inputs.

### Restart split checks

Four cases also check the exact restart ([`RESTART.md`](RESTART.md)). The
script switches `lwriterestart` on in its copy of the input (this does not
change the metric) and, after the case has passed its own check, runs the same
binary twice more below the case directory: `restart_leg1` for `n1` steps, and
`restart_leg2`, a copy of `restart_leg1` that restarts from its
`output/restart.raw` for `n2` steps. The split passes when both legs exit with
status 0, no `output/restart.raw.tmp` is left, and the restart file and every
`.dat` file of the uninterrupted run (but `time.dat`, which holds timings) are
byte-identical in `restart_leg2`; the file named below must be among them:

| Test | Split | Diagnostic file |
|---|---|---|
| Taylor--Green | 14 + 16 | `taylorgreen.dat` (and `taylorgreen_theory.dat`) |
| Lamb oscillation | 8 + 12 | `lamb.dat` (previous-step velocity in the file) |
| CSF Laplace | 12 + 8 | `laplace.dat` (the summary block of the first leg is cut before the file continues) |
| Forced Poiseuille | 46 + 54 | `plot_poiseuille.dat` (walls, no `FUSED_MOMENTS`) |

The Taylor--Green case also restarts `restart_leg1` with `lx = 40`
(`restart_refusal`): the run must stop with a nonzero status, print the line
`RESTART ERROR: output/restart.raw: grid 32 32 32 differs from the input grid
40 32 32`, and leave every file of `restart_refusal` unchanged (md5 sums before
and after). The smoke builds are
serial and use 8-byte reals, so these checks exercise the serial path of the
restart file.

## Running the suite

From the repository root:

```bash
python3 tests/run_smoke_tests.py
```

The default compiler target is `nvfortran` for compute capability 8.0. These
can be changed without editing the script:

```bash
python3 tests/run_smoke_tests.py --gpu-cc 90
python3 tests/run_smoke_tests.py --make-target nvfortran --case taylor_green
python3 tests/run_smoke_tests.py --case laplace_csf --case poiseuille_force
python3 tests/run_smoke_tests.py --case build_systems
```

The cases require different compile-time selectors, so the script performs a
clean build for every selected test. It saves the complete initial
`defines.h`, restores it even when a test fails, and finally runs `make clean`
and removes the generated `main.x`, so that no executable remains inconsistent
with the restored macros.

The console summary has the form

```text
PASS  laplace_csf          positive Laplace jump; sigma_eff=...
PASS  capillary_wave       mass conserved; CSF projection=...
PASS  lamb_oscillation     finite interface; deformation=...
PASS  taylor_green         energy decays; log(E/E0)=...
PASS  poiseuille_force     force generates symmetric flow; umax=...
PASS  build_systems        same sources, flags and output

6 passed, 0 failed
```

Individual inputs, build and run logs, compact diagnostics, and the aggregate
`smoke_test_results.csv` are written below `tests/results/`. This directory is
ignored by Git. Use `--keep-results` to preserve existing case directories
when rerunning a subset.

## Interpretation

The tolerances are intentionally broad enough for short transient runs and
small diffuse-interface geometries. A passing smoke test establishes basic
build and runtime integrity, not quantitative agreement with the reference
period, viscosity, or stationary pressure jump. Use the full drivers linked
from the main README for scientific validation.
