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
| Ordinary run without `DOBENCHMARK` | `48 x 32 x 32` | 20 | Finite RAW frames, moving droplets, sum of `phi` of the last frame within `5e-3` (relative, an empirical regression bound) of that of the first; refusals of an incomplete input, of a missing `isfluid.raw` and of a non-periodic axis (this build has no `INTERNAL_OBSTACLES`); the same case from `lreadinit` files: finite frames, the same frames without `radius`, second-order moments `u_a u_b` of the velocity read. |
| Open faces (one component, `INTERNAL_OBSTACLES`) | `24 x 24 x 8` | 100 | A uniform oblique stream, inlets on x- and y- with the same velocity, zero-gradient outlets on x+ and y+, z periodic, started from the uniform state (`lreadinit`): the velocity of every fluid node equal to the inlet velocity within `1e-6` of its speed (4-byte frames), every value finite. The uniform stream is an exact steady state only if every missing population of the boundary nodes, the edge lines between the two open axes included, is rebuilt once with the closure of the boundaries it comes from (O12); before, the links of the edge lines were replaced twice and the run became NaN. Then two inlets with different velocities, which meet at an edge without a well-defined closure, must be refused before the run (nonzero status, the `ERROR: input:` line, no `output` directory). |
| Build systems | `32^3` (Laplace) | 20 | `make` and CMake compile the same sources with the same flags, and their executables write byte-identical output, restart and RAW files included. |

The build-system case runs `tests/check_build_systems.py` on the Laplace
configuration: it builds the solver with `make` and with CMake (in
`tests/results/build_systems/cmake`) and compares compiler commands and
outputs, as described in [`CMAKE.md`](CMAKE.md). It is reported as `NOT RUN` when
`cmake` is not available.

The ordinary run (`generic_no_benchmark`, input `tests/inputs/generic_smoke.inp`)
is the regression guard of the builds without `DOBENCHMARK`: the default
configuration (two components, D3Q27 with `HIGHORDER`, `DENSRATIO`, `CSF`,
8-byte reals) with `PRINTPHI`, without `DOBENCHMARK` and without any benchmark
selector, so every parameter comes from the input. It starts from the generic
initial condition, two droplets of radius 5 moving towards each other
(`rho_b/rho_r = 0.5`), and writes RAW frames every 10 steps, whose `rho` holds
`phi` (about 1 inside the droplets, 0 outside).

The phase-mass check uses `S`, the sum of `phi` over all the nodes of a RAW
frame (its 4-byte values summed in double precision): the volume of the
droplet phase in lattice units, `1460.55` at step 0 over the
`48 x 32 x 32 = 49152` nodes. The case passes when
`|S_last - S_first| / S_first <= 5e-3`, a relative change of the mass of the
droplet phase. This is not the change of `phi` averaged over the domain, which
is that ratio times `S_first / 49152`: here `5e-3` of `S` is `1.5e-4` of the
volume average.

The bound is an empirical regression check, not a guarantee of mass
conservation: this configuration does not conserve `S` exactly. Over the first
40 steps `S / S_first - 1` stays between `-3.2e-4` and `+1.5e-3`, identically at
one rank and with MPI; the bound is about three times the largest value seen. A
plausible cause is the advective form of the transport of `phi` with the
initial velocity of the generic condition, which is not solenoidal. It has not
been shown quantitatively to be the only cause: the contributions of
advection, diffusion and sharpening to the change of `S` have not been measured
separately.

After its restart split (below), the same binary runs four refusals, each
in its own directory below the case: `refusal_parameters`, an input without
`visc1`, `radius` and `sigma` and with `stamp = 0` and `pbc_x = 2`, must stop
with a nonzero status and print the five `ERROR: input:` lines and their
count; `refusal_isfluid`, `lreadisfluid = .true.` without `isfluid.raw`, must
stop and name the missing file; `refusal_radius`, `radius = -5`, must stop
with the line that asks for a positive finite radius (O13);
`refusal_nonperiodic`, `pbc_y = 0` in this build
without `INTERNAL_OBSTACLES`, must stop with the line that asks for periodic
axes (a non-periodic face has no boundary condition without
`INTERNAL_OBSTACLES`, and nothing would write the halo beyond it). Then
`lreadinit` starts the same case from RAW
files written by the test (a sphere of `phi` of radius 8 at the centre,
`p* = 0.002 phi`, a velocity whose three components and products are nonzero),
three times: with `radius`, without `radius`, and with `nsteps = 0` and
`lwriterestart`, which writes the initial state. The runs must end with status
0, every frame must be finite, frame 0 of `phi` must be `phi.raw` stored in the
storage kind (`phi.raw` itself with 8- and 4-byte storage, its binary16 image
with `STRPRC 2`), the runs with and without `radius` must write the same frames
byte for byte, `p*`, `u`, `v`, `w` of the initial state (restart arrays
101-104) must be the RAW values stored in the storage kind, and the
second-order moments (arrays 105-110) must be `u_a u_b` of the velocity read,
rounded once to the storage kind, bit for bit (the restart file holds 8-byte
reals with 8-byte storage, 4-byte reals otherwise, and its trailer records the
storage kind, checked against the build). The rounding comes from
`tests/storage_model.py`, an oracle built on the IEEE conversions of Python's
`struct` module, not from the solver; before 2026-12 the check required an
8-byte restart file and failed with any 4-byte storage for that reason alone: `lreadinit`
starts at the equilibrium of the fields read, and nothing the generic
condition computes from `radius` survives (O10-B). From O7 to O10-B a fourth
leg required `radius` with `lreadinit` in two-component builds, whose
second-order moments then came from the generic condition.

All dimensions are multiples of the default `8 x 8 x 8` GPU tile. Field and
visualization output is disabled in the reduced inputs, except for the RAW
frames of the ordinary run.

### Restart split checks

Five cases also check the exact restart ([`RESTART.md`](RESTART.md)). The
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
| CSF Laplace | 12 + 8 | `laplace.dat` (the summary block of the first leg is cut before the file continues); `restart_leg2` runs with `radius = 0`, which a restart of LAPLACE does not use (O13) |
| Forced Poiseuille | 46 + 54 | `plot_poiseuille.dat` (walls, no `FUSED_MOMENTS`) |
| Ordinary run without `DOBENCHMARK` | 10 + 10 | none: every RAW frame `output/out_*.raw` instead; `restart_leg2` runs without `radius`, which a restart does not require (the file replaces every field the generic initial condition computes from it) |

The Taylor--Green case also restarts `restart_leg1` with `lx = 40`
(`restart_refusal`): the run must stop with a nonzero status, print the line
`RESTART ERROR: output/restart.raw: grid 32 32 32 differs from the input grid
40 32 32`, and leave every file of `restart_refusal` unchanged (md5 sums before
and after). The smoke builds are
serial and use 8-byte reals, so these checks exercise the serial path of the
restart file.

The radius of the benchmark builds (O13, 2026-12): `restart_leg2` of the CSF
Laplace case runs with `radius = 0` and must end, besides the split checks,
without an IEEE invalid, divide-by-zero or overflow flag reported as signaling
at the end of the run (nvfortran prints the signaling flags at `STOP`; the
serial build has no MPI library, whose initialization raises such flags, so a
flag there is raised by LBFAST itself; with another compiler the report is
worded differently and nothing is checked). Before O13 the initial condition,
which a restart replaces, divided by `radius` there. Then two refusals: a fresh
Laplace run with `radius = 0` (`radius_refusal`: its droplet would be the
initial state) and a restart of the Lamb case from `restart_leg1` with `radius =
0` (LAMBTEST uses `radius` in every run, for the theoretical period of the final
comparison) must stop with a nonzero status and the line that asks for a
positive finite radius, and leave every file of their directory unchanged.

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
PASS  generic_no_benchmark finite fields; phase-mass drift=...
PASS  build_systems        same sources, flags and output

7 passed, 0 failed
```

Individual inputs, build and run logs, compact diagnostics, and the aggregate
`smoke_test_results.csv` are written below `tests/results/`. This directory is
ignored by Git. Use `--keep-results` to preserve existing case directories
when rerunning a subset.

## Other configurations: backend, lattice, precision, components, ranks

Without the options below the suite builds and runs what it always did (LATTICE 27 with
HIGHORDER, PRC 8, STRPRC 8, the Makefile's backend, one rank). The options, shared with the full
suite through `tests/suite_config.py`, change the configuration of every selected case:

| option | effect |
|---|---|
| `--backend cuda_fortran\|cuda_cpp\|hip_cpp` | `LBFAST_BACKEND` passed to make |
| `--make-var NAME=VALUE` (repeatable) | further make variables, for instance `HIPCC=hipcc HIP_OFFLOAD_ARCH=gfx90a` |
| `--lattice 15\|19\|27` | `LATTICE`; with 15 or 19 `HIGHORDER` is off unless `--highorder on` (refused by `vars_module.f90`); with 27 it stays on, the suite's default, unless `--highorder off` |
| `--highorder on\|off` | `HIGHORDER` |
| `--prc 4\|8`, `--strprc 2\|4\|8` | `PRC` and `STRPRC`; `MIXEDPRC` is defined when they differ |
| `--components 1\|2` | only the cases with that number of components |
| `--mpi-procs N --decomposition PX PY PZ [--launcher srun]` | every run through the MPI launcher (an MPI make target is required); a case whose grid cannot be cut into 8-node tiles by the decomposition is `NOT RUN`, with the reason |

A configuration that the backend does not support is not a numerical failure, but its refusal is
checked: the build must stop with the `#error` of `backends/lbfast_backend_check.h` (or of
`vars_module.f90`), or the run must stop at start-up with the backend's message, and the case is
then reported as `REFUSED`. For the C++ backends these are the two-component cases, the open faces
and the Poiseuille channel, whose builds define `INTERNAL_OBSTACLES` (`defines.h`): all refused at the
build; the start-up refusal (solid nodes in a build without obstacles) is checked when a case has
them. The stale `main.x` of the previous case is removed before every build (`make clean` keeps it).
A build or run that goes through where a refusal is expected, or stops for another reason, is a
`FAIL`: the expected message must be the text of an `#error` diagnostic (the formats of nvcc, hipcc,
nvfortran and gfortran are recognized), every `#error` of the log must carry an expected reason, and
no other compiler error may appear; a message only echoed, or a build that also fails elsewhere, is
not a refusal (`tests/test_suite_config.py` checks these rules on real compiler logs). The lattices
the C++ backends admit are read from the `#error` text of `backends/lbfast_backend_check.h` of the
revision under test (D3Q19 only, or D3Q15, D3Q19 and D3Q27). The precisions (PRC 4; PRC 8; PRC 8 with
STRPRC 4), the high order (D3Q27 only) and one component without obstacles (with `FUSED_MOMENTS` or
`MULTIHIT`, either order) are stated in `tests/suite_config.py` itself, and `tests/test_suite_config.py`
preprocesses the guard for every configuration of the options and requires the two to agree: every
`#error` where a refusal is expected, none elsewhere. Until 2027-01 the module still expected the C++
backends to refuse `HIGHORDER` and PRC 8, admitted since 2026-12-19 and 2026-12-17, so the suites run
with `--backend cuda_cpp` or `hip_cpp` reported FAIL for supported configurations.

Each case ends as `PASS`, `FAIL`, `REFUSED` (an expected refusal, checked) or `NOT RUN` (not executed,
with the reason: outside the scope of a check, a grid the decomposition cannot cut into tiles, a
missing tool); only `FAIL` makes the exit status nonzero.

The case `fused_step_oracle` runs the independent single-step reference
(`tests/fused_step_oracle.py`, numpy needed) on the restart file of Taylor-Green `32^3` after 10
steps with a body force: every moment of every node must be within its a priori bound of a
single-precision kernel. It is selected by default whenever the revision has the reference script
and the configuration is in its scope (one component, D3Q15/D3Q19/D3Q27 without HIGHORDER, `PRC 4`,
`STRPRC 4`), so the default selection (PRC 8, HIGHORDER) is unchanged; named with `--case` outside
its scope, or in a revision without the script, it is `NOT RUN` with the reason.

With half-precision storage (`STRPRC 2`) the open-face case uses a stream of binary16 numbers,
`(2^-7, 2^-8, 0)`, for the initial fields and the inlets, runs 400 steps (frames every 100) and
requires every velocity component of every fluid node of every frame to equal it bit for bit: the
stream and its products `u_a u_b` are binary16 numbers, the uniform stream is a fixed point of the
exact update, and the error of the arithmetic kind (relative `gamma_m`, below `6e-6` even with
`PRC 4`) is far below half the binary16 spacing, so each store returns the same number (the
docstring of `check_open_faces_fp16` gives the bounds, the zero components included). The stream
`(0.01, 0.005, 0)` of the other precisions has no binary16 image equal to it while the inlets
impose it exactly: its binary16 steady state differs from the image by one or two spacings of `v`
on the second fluid plane from the open faces (104 of 3,200 nodes, 2026-12), an accuracy property
of a rounded fixed point with inconsistent data, not a defect of the closure, which the `1e-6`
criterion cannot accept. The other precisions keep that stream and that criterion; the physical
criteria of the other cases (phase mass, viscosity, Taylor-Green decay) do not depend on the
storage kind, and their failures with `STRPRC 2` stay visible. With more than
one rank the IEEE flags reported at STOP are not checked (the MPI library raises its own), and the
restart refusal on another grid is checked only when `lx = 40` can be cut into tiles by the
decomposition. The comparison of make and CMake (`build_systems`) runs with the
default configuration only.

```bash
# C++ backend, D3Q19, single precision: Taylor-Green passes (and the oracle, where the revision has
# it), the other cases are refused
python3 tests/run_smoke_tests.py --backend cuda_cpp --lattice 19 --prc 4
# the one-component cases on two ranks
python3 tests/run_smoke_tests.py --backend cuda_cpp --lattice 19 --prc 4 --components 1 \
    --make-target nvfortran-mpi --mpi-procs 2 --decomposition 1 1 2
# the default backend with half-precision storage (MIXEDPRC, STRPRC 2) on two ranks
python3 tests/run_smoke_tests.py --prc 8 --strprc 2 --make-target nvfortran-mpi --mpi-procs 2 \
    --decomposition 1 1 2
```

## Rank layout with an obstacle on the rank boundaries

`tests/run_obstacle_decomposition.py` checks that a two-component run with an
internal obstacle gives the same fields on one and on two ranks. It needs an
MPI build and two GPUs (one rank per GPU):

```bash
python3 tests/run_obstacle_decomposition.py
python3 tests/run_obstacle_decomposition.py --launcher srun --gpu-cc 90
```

The case (`tests/inputs/obstacle_decomposition.inp`, 20 steps) is a
`64 x 64 x 48` box, periodic in x and y, with walls on the z faces, a solid
block `x, y = 23..42`, `z = 17..24` (written to `isfluid.raw` by the script)
and a drop of radius 8 centred on the top face of the block, at 60 degrees
with `llagrange = .false.` and the default closure at the solids. The script
builds the solver in the repository with the obstacle configuration
(`INTERNAL_OBSTACLES`, `TWOCOMPONENT`, `DENSRATIO`, `CSF`, D3Q27 high order,
FP64), restores `defines.h` and runs `make clean` at the end, like
`run_smoke_tests.py`; `--binary` runs an existing executable instead. The same
binary runs the case on one rank and on two ranks with two cuts:

- `2 1 1`: x = 32|33, through the block;
- `1 1 2`: z = 24|25, exactly at the top face of the block, so that the last
  solid plane belongs to the lower rank and the first fluid plane above it to
  the upper rank.

Each run writes its restart file, whose arrays (both buffers of the moments
and of `phi`, solid nodes included) and solid mask are global and do not depend
on the process grid ([`RESTART.md`](RESTART.md), section 3). A cut passes when
these bytes are identical to those of the 1-rank run; the trailer is not
compared, because the phase-mass target it holds is a global sum whose
rounding depends on the layout. A failure names the first array that differs,
its largest difference and the first node where it differs. Results are
written below `tests/results/obstacle_decomposition/`.

Versions up to `7e6193f` fail both cuts: before the time loop the solid nodes
were filled from their neighbours inside the local sub-domain and their wall
ghosts were computed before the first halo exchange of `phi`, so a solid node
next to a rank boundary started from another value than on one rank.

## Interpretation

The tolerances are intentionally broad enough for short transient runs and
small diffuse-interface geometries. A passing smoke test establishes basic
build and runtime integrity, not quantitative agreement with the reference
period, viscosity, or stationary pressure jump. Use the full drivers linked
from the main README for scientific validation.

The qualitative checks of this suite do not detect a decomposition-dependent
result: in 2026-12 a run with half-precision storage on two ranks whose halo
exchanges moved nothing passed the Laplace, Taylor-Green and Poiseuille checks.
Decomposition independence is checked quantitatively, against one rank and bit
for bit, by `tests/run_decomposition_tests.py`
([`DECOMPOSITION_TESTS.md`](DECOMPOSITION_TESTS.md)).
