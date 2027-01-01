# *LBFAST*

*LBFAST* is a specific-purpose research software for GPU-accelerated lattice
Boltzmann simulations based on a lightweight moment-represented formulation.

The code was developed by:

- Marco Lauricella, IAC-CNR, Rome, Italy
- Andrea Montessori, Roma Tre University, Rome, Italy
- Giorgio Amati, CINECA, Rome, Italy
- Filippo Spiga, NVIDIA Development UK Ltd, United Kingdom
- Adriano Tiribocchi, IAC-CNR, Rome, Italy
- Massimo Bernaschi, IAC-CNR, Rome, Italy
- Sauro Succi, IIT, Rome, Italy 

The software development process has received support from the European Research Council
through the ERC Proof of Concept Grant No. 101187935, *LBFAST*.

An AI agent was used as an auxiliary tool, under the supervision and control of
the authors, for writing the documentation, for code development, and for
running and analysing the benchmarks.

This is an experimental code. The authors accept no responsibility for the
performance of the code or for the correctness of the results.

The code is licensed under the **Non-Commercial Research License – Version 1.0**.
Use, copy, and modification are permitted for research, educational, and other
non-commercial purposes only. Commercial use requires a separate written
agreement with the copyright holders.
For commercial licensing, please contact: lauricella.marco@gmail.com or technology.transfer@iit.it

## Citation

If you use this code, please cite both the associated LBFAST publication and this software release.

**Publication**

> Lauricella, M., Montessori, A., Amati, G., Spiga, F., Tiribocchi, A., Bernaschi, M., & Succi, S. (2026). *LBFAST: A Lightweight Moment-Represented Lattice Boltzmann Solver for Multi-GPU Architectures*. Procedia Computer Science, 286, 34–47. Proceedings of the fourth EuroHPC User Days 2026. https://doi.org/10.1016/j.procs.2026.08.017

```bibtex
@article{Lauricella2026LBFAST,
  author  = {Lauricella, Marco and Montessori, Andrea and Amati, Giorgio and Spiga, Filippo and
             Tiribocchi, Adriano and Bernaschi, Massimo and Succi, Sauro},
  title   = {{LBFAST}: A Lightweight Moment-Represented Lattice {B}oltzmann Solver for
             Multi-{GPU} Architectures},
  journal = {Procedia Computer Science},
  volume  = {286},
  pages   = {34--47},
  year    = {2026},
  note    = {Proceedings of the fourth EuroHPC User Days 2026},
  doi     = {10.1016/j.procs.2026.08.017}
}
```

**Software release**

> Lauricella, M., Montessori, A., Amati, G., Spiga, F., Tiribocchi, A., Bernaschi, M., & Succi, S. (2026). *LBFAST: A Lightweight Moment-Represented Lattice Boltzmann Solver for Multi-GPU Architectures* (Version v1.2.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25295095

```bibtex
@software{Lauricella2026LBFASTv121,
  author    = {Lauricella, Marco and Montessori, Andrea and Amati, Giorgio and Spiga, Filippo and
               Tiribocchi, Adriano and Bernaschi, Massimo and Succi, Sauro},
  title     = {{LBFAST}: A Lightweight Moment-Represented Lattice {B}oltzmann Solver for
               Multi-{GPU} Architectures},
  version   = {v1.2.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25295095}
}
```

The DOI above identifies version `v1.2.1`. The DOI
[10.5281/zenodo.21823379](https://doi.org/10.5281/zenodo.21823379) always
resolves to the latest archived version.

**Conference presentation**

> Lauricella, M., Montessori, A., Amati, G., Spiga, F., Tiribocchi, A., Bernaschi, M., & Succi, S. (2026, July 1). *LBFAST: A Lightweight Moment-Represented Lattice Boltzmann Solver for Multi-GPU Architectures*. EuroHPC User Days 2026, Clayton Hotel Burlington Road, Dublin, Ireland. https://doi.org/10.5281/zenodo.21106853

## Structure

*LBFAST* is distributed as a single UNIX directory containing the full source
code, input files, utility programs, compilation scripts, and run scripts.

The main program is `LBFAST.f90`, while the supporting Fortran and C source
files are stored in the same directory. Example input files, such as
`taylorgreen.inp`, `laplace.inp`, `poiseuille.inp`, `twopoiseuille.inp`, and
benchmark input files, are also provided in the main directory. These input
files must be used together with the corresponding compile-time macro
configuration in `defines.h`.

The code is compiled directly from the main *LBFAST* directory using the
supplied `Makefile`. The executable produced by the compilation is named
`main.x`. A CMake build, which compiles the same sources with the same flags
in separate build directories, is available as an alternative (see
[Compiling *LBFAST*](#compiling-lbfast)).

## Documentation

Detailed build and validation guides are available in the `docs` directory:

| Document | Content |
|---|---|
| [`RELEASE_NOTES_v1.2.1.md`](docs/RELEASE_NOTES_v1.2.1.md) | Changes in `v1.2.1` relative to `v1.2.0`: correction of the halo exchanges of half-precision storage (`MIXEDPRC`, `STRPRC 2`) on more than one MPI rank, which moved no value with an MPI library whose `MPI_REAL2` is not a 2-byte type; start-up check of the MPI datatypes; which runs and checkpoints are affected and how to check an MPI installation; status of half-precision storage; verification and the release checklist. |
| [`RELEASE_NOTES_v1.2.0.md`](docs/RELEASE_NOTES_v1.2.0.md) | Technical summary of changes in `v1.2.0` relative to `v1.1.2`: phase field at walls (ASTER-LB wetting law, link closure of diffusion and sharpening by default in closed domains with solids, rebuilt phase-mass correction), corrected `SMAGORINSKI` closure, exact restart (format 2), start-up fixes for obstacles on rank boundaries, MPI error paths and GPU selection, wall-clock timers, GLUPS from the steps executed, Taylor-Green energy in real64, removal of `ELASTIC_FORCE`, upgrade notes, verification, and the release checklist. |
| [`RESTART.md`](docs/RESTART.md) | Restart file (format 2) and exact continuation: what a restart restores, the checks that decide whether a continuation is exact, warm starts, migration of `v1.1.2` files, the qualified builds and options, and the reference reader `tests/restart_v2.py`. |
| [`RELEASE_NOTES_v1.1.2.md`](docs/RELEASE_NOTES_v1.1.2.md) | Changes in `v1.1.2` relative to `v1.1.1`: documentation only; the build instructions no longer refer to a site-specific module script. |
| [`RELEASE_NOTES_v1.1.1.md`](docs/RELEASE_NOTES_v1.1.1.md) | Technical summary of changes in `v1.1.1` relative to `v1.1.0`: CMake build alongside the `Makefile`, shared `lbfast_build.mk`, automatic NVML lookup in the `Makefile` and `compile.sh`, build-system consistency check, verification, upgrade notes, and the release checklist. |
| [`RELEASE_NOTES_v1.1.0.md`](docs/RELEASE_NOTES_v1.1.0.md) | Technical summary of changes in `v1.1.0` relative to `v1.0.3`: new fused collide-and-stream kernels, moment update inside the fused kernels for single-component flows, faster interface kernels, shared-memory requirements, performance, upgrade notes, validation status, and the release checklist. |
| [`RELEASE_NOTES_v1.0.3.md`](docs/RELEASE_NOTES_v1.0.3.md) | Technical summary of changes in `v1.0.3` relative to `v1.0.2`: corrected high-order D3Q27 off-equilibrium coefficients, pull streaming in the fused kernels, upgrade notes, validation status, and the release checklist. |
| [`RELEASE_NOTES_v1.0.2.md`](docs/RELEASE_NOTES_v1.0.2.md) | Technical summary of changes in `v1.0.2` relative to `v1.0.1`, including upgrade notes, validation status, and the release checklist. |
| [`CMAKE.md`](docs/CMAKE.md) | Alternative CMake build: options and their `make` equivalents, compile-time macros from `defines.h` or from cache variables, presets and `compile_cmake.sh` for the 24-executable matrix, and the shared `lbfast_build.mk` and automatic check that keep CMake and the `Makefile` in step. |
| [`COMPILE_SCRIPT.md`](docs/COMPILE_SCRIPT.md) | Requirements and operation of `compile.sh`, including the 24 generated lattice/precision executables, filename conventions, macro transitions, and recovery after an interrupted build. |
| [`OPEN_BOUNDARIES.md`](docs/OPEN_BOUNDARIES.md) | Open faces (`openbc = 1`): the rebuilt populations, the ownership of the missing populations by the boundaries of their upwind node (edge lines, vertices, walls and obstacles next to open faces), the admitted and refused combinations, the zero-gradient closure of the phase field, and the balances of the channel decks with their normalization. |
| [`PHASE_WALLS.md`](docs/PHASE_WALLS.md) | Phase field at walls: face-wall wetting closure (ASTER-LB wetting law, wall-flux closure, CSF normal ghost; qualified for the planar channel), start-up geometry check, phase-mass correction (`llagrange`) and `phase_mass.dat`, admission limits, verification, contact angles on ASTER-LB's sessile-drop deck, and the measured limits of edges, corners and internal obstacles. |
| [`CSF_LAPLACE_VALIDATION.md`](docs/CSF_LAPLACE_VALIDATION.md) | Geometric continuum-surface-force formulation, static Laplace-pressure validation, effective surface tension, radius sweep, and reproduction instructions. |
| [`CAPILLARY_WAVE_VALIDATION.md`](docs/CAPILLARY_WAVE_VALIDATION.md) | Planar capillary-wave configuration, theoretical frequency, phase-field kinematic and force-projection checks, automated run, and numerical result. |
| [`LAMB_OSCILLATION_VALIDATION.md`](docs/LAMB_OSCILLATION_VALIDATION.md) | Ellipsoidal-droplet oscillation benchmark, Miller--Scriven comparison, resolved `80^3` configuration, current period error, and automated workflow. |
| [`TAYLOR_GREEN_128_VALIDATION.md`](docs/TAYLOR_GREEN_128_VALIDATION.md) | Single-component FP64 Taylor--Green viscous-decay test on a `128^3` lattice, initialization, viscosity fit, A30 memory use, and automated workflow. |
| [`TAYLOR_GREEN_256_PERFORMANCE.md`](docs/TAYLOR_GREEN_256_PERFORMANCE.md) | Single-GPU throughput test on a `256^3` Taylor--Green vortex at the Reynolds number of `taylorgreen.inp`, build settings, timing outputs, and reference A30 results. |
| [`POISEUILLE_FORCE_VALIDATION.md`](docs/POISEUILLE_FORCE_VALIDATION.md) | Single-component FP64 body-force validation from a quiescent fluid, analytical Poiseuille profile, error norms, and automated workflow. |
| [`FUSED_KERNELS.md`](docs/FUSED_KERNELS.md) | Fused collide-and-stream kernels for the second-order lattices and for high-order D3Q27: formulation, thread organization, shared-memory requirements, moment update in single-component flows, interface kernels of two-component flows, verification against the `v1.0.3` kernels, and A30 performance. |
| [`CUDA_CPP_BACKEND.md`](docs/CUDA_CPP_BACKEND.md) | C++ CUDA backend, the first steps towards Fortran-host and C++ GPU backends: build option `LBFAST_BACKEND=cuda_cpp`, supported configurations (D3Q15, D3Q19 and D3Q27 with the second-order kernel, single precision, one component; double precision and mixed precision 8/4 and the compute tile Tp as experimental features, qualified within a stated scope); the high-order D3Q27 kernel (`HIGHORDER`, since 2026-12-19), EXPERIMENTAL, verified on NVIDIA A30 GPUs and qualified on AMD MI250X GPUs within a stated scope (default layouts S19 on NVIDIA and Tg on AMD; the restart records its numerical revision), the moment kernel of `MULTIHIT` (one component with the ABC forcing; EXPERIMENTAL, since 2026-12-31, verified on NVIDIA A30 GPUs and qualified on AMD MI250X GPUs in the three precisions and lattices within a stated scope), `HIGHORDER` with `MULTIHIT` (EXPERIMENTAL, branch `cpp-highorder-multihit` since 2027-01-01: verified on NVIDIA A30 GPUs against the qualified CUDA Fortran reference, AMD pending), the fused kernel (interface with the Fortran host, interface probe, comparison with the CUDA Fortran kernel), the halo exchange of the moments in the backend (division of the work with Fortran, buffers and MPI, synchronization, run-time selection, diagnostics), the device fields owned by a backend context (identifiers, life cycle, transfers, output arrays, stream, diagnostics, unit tests, residual OpenACC and CUDA Fortran dependencies), the build without OpenACC (build features, device interface of the backend, selection and report of the GPU of each rank, make and CMake), the build without CUDA Fortran (host side of the fused step, sources and static CUDA runtime, host compilers nvfortran and gfortran, results and restart files across host compilers), A30 performance, and the experimental HIP backend `LBFAST_BACKEND=hip_cpp` (the same sources through one CUDA/HIP portability header, AMD gfx90a or HIP on NVIDIA, make and CMake, the backend code of the restart file; qualified for the scope of `cuda_cpp` (D3Q15, D3Q19 and D3Q27 at second order, single precision) on AMD MI250X GPUs with ROCm 6.3.4, up to 16 GCDs on two nodes, and verified on NVIDIA A30 GPUs through HIP for NVIDIA; CUDA Fortran stays the default backend). |
| [`PHASE_BUDGET.md`](docs/PHASE_BUDGET.md) | Optional development diagnostic of two-component builds (`PHASE_BUDGET`, off by default): real64 budget of every update of the phase field (advection, diffusion, sharpening, rounding, exact-operator terms), the columns of `phase_budget.dat`, how to enable it, and its cost. |
| [`SMOKE_TEST_SUITE.md`](docs/SMOKE_TEST_SUITE.md) | Short build-and-run regression suite covering every documented physical validation case. |
| [`DECOMPOSITION_TESTS.md`](docs/DECOMPOSITION_TESTS.md) | Quantitative decomposition tests: every configuration on several MPI process grids against one rank, bit for bit (restart arrays, solid mask, RAW frames), restarts across grids, the MPI datatypes and the bits they move, and a negative control that proves a missing halo exchange is detected; diagnostics and metadata reported apart. |
| [`FULL_VALIDATION_SUITE.md`](docs/FULL_VALIDATION_SUITE.md) | Complete quantitative suite that runs all documented benchmark configurations and applies numerical pass/fail tolerances. |
| [`SCALING_BENCHMARKS.md`](docs/SCALING_BENCHMARKS.md) | Inputs, executables, job scripts, MPI decompositions, and log metrics needed to reproduce the strong-scaling, weak-scaling, and energy measurements. |

Machine-readable results accompanying the dynamic validation documents are
provided as:

- [`laplace_csf_results.csv`](docs/laplace_csf_results.csv);
- [`capillary_wave_results.csv`](docs/capillary_wave_results.csv);
- [`lamb_oscillation_results.csv`](docs/lamb_oscillation_results.csv);
- [`taylorgreen128_results.csv`](docs/taylorgreen128_results.csv);
- [`poiseuille_force_results.csv`](docs/poiseuille_force_results.csv).

The validation workflows can be reproduced from the repository root with the
corresponding Python drivers:

```bash
python3 run_laplace_csf_sweep.py
python3 analyse_capillary_wave.py
python3 run_lamb_validation.py
python3 run_taylorgreen_validation.py
python3 run_poiseuille_force_validation.py
```

For a faster regression check of all documented cases, run:

```bash
python3 tests/run_smoke_tests.py
```

The reduced tests verify compilation, finite diagnostics, and basic physical
trends. They do not replace the complete quantitative validations above.

Check that the results do not depend on the MPI process grid (each
configuration on several grids against one rank, bit for bit, with a negative
control that empties the halo messages; two GPUs for the default tier, four for
`--tier extended`) with:

```bash
python3 tests/run_decomposition_tests.py
```

See [`DECOMPOSITION_TESTS.md`](docs/DECOMPOSITION_TESTS.md).

Run every full benchmark and produce one quantitative pass/fail report with:

```bash
python3 tests/run_full_validation.py
```

The full suite is computationally expensive because it retains the production
domains and run lengths documented for each validation.

Run the same suite on two or four MPI ranks, using an automatically selected
tile-compatible decomposition for every benchmark, with:

```bash
python3 tests/run_full_validation.py --mpi-procs 2
python3 tests/run_full_validation.py --mpi-procs 4
```

Each driver configures the required compile-time macros, performs a clean
build unless explicitly told to reuse an executable, runs in a separate output
directory, and writes a machine-readable summary. The generated run
directories, logs, plots, and binaries are not part of the tracked source
documentation.

## Configuration Macros

The physical model, benchmark type, lattice stencil, precision, and optional
features are selected at compile time through the preprocessor macros defined
in `defines.h`. In a CMake build they can also be given as cache variables,
without editing `defines.h` (see [`docs/CMAKE.md`](docs/CMAKE.md)).

The current default configuration is a two-component, high-density-ratio,
high-order D3Q27 setup, corresponding to `#define LATTICE 27`,
`#define HIGHORDER`, `#define TWOCOMPONENT`, and `#define DENSRATIO`.
The capillary force uses the geometric continuum-surface-force model enabled
by `#define CSF`. Define `noCSF` to use the Jacqmin chemical-potential force
instead. `CSF` and `DENSRATIO` act on the phase field and exist only with
`TWOCOMPONENT`: a one-component build that keeps either of them stops with an
`#error` of `defines.h`, in `make` and in CMake (the one-component selectors
`TAYLORGREEN` and `POISEUILLE` switch `CSF` off themselves, as they do
`TWOCOMPONENT` and `DENSRATIO`).

**Half-precision storage on more than one rank (corrected in 2026-12, `v1.2.1`).** With
`MIXEDPRC` and `STRPRC 2` the halo exchanges of the stored fields (moments, `phi`,
auxiliary fields, forces) used the optional MPI datatype `MPI_REAL2`. An MPI
library whose `MPI_REAL2` is not a 2-byte type moves nothing with it: Open MPI
builds whose configure found no Fortran `REAL*2` define it with size 0, as do
both installations of the Medooza cluster. With such a library, releases
`v1.0.0` to `v1.2.0` ran `STRPRC 2` on more than one MPI rank without
exchanging any halo value, without any error, and the results are wrong.
One-rank runs, runs with 4- or 8-byte storage, and runs with an MPI library
whose `MPI_REAL2` has size 2 are not affected by this defect. Since `v1.2.1`
the halos move the 2-byte values as bytes, and the start-up checks that the
MPI datatypes of the arithmetic, storage and `isfluid` kinds have the size of
their kind, stopping every rank otherwise (exit status 6). A checkpoint written
by an affected run holds the result of stale halos: loading it with a
corrected build does not make it valid. Details and how to check an MPI
library: [`RELEASE_NOTES_v1.2.1.md`](docs/RELEASE_NOTES_v1.2.1.md).

`DOBENCHMARK`, defined in the default `defines.h`, gives default values to the
main parameters before the input is read and enables the initial conditions of
the benchmarks. One selector macro chooses the benchmark: `TAYLORGREEN`,
`LAPLACE`, `LAMBTEST`, `CAPILLARYWAVE`, `POISEUILLE` (with its variant
`POISEUILLESTARTREST`), `TWOPOISEUILLE` or `VELUNIFORMV`; with none, a sphere
of radius `radius` centred at `center`. A build without `DOBENCHMARK` is an
ordinary run: the parameters come from the input only (see
[Required Parameters, Defaults and Checks](#required-parameters-defaults-and-checks)),
and the initial condition is the generic one of `init_conditions_module.f90`
(two droplets of radius `radius` moving towards each other; with one
component, two spheres that carry the velocity) or the files of `lreadinit`.

**Initial state and stored moments.** Every initial condition stores the
moments of an equilibrium: `p*`, the velocity `u` and the second-order Hermite
coefficients `a2_ab = u_a u_b` (the stored moments 5-10 are
`sum_l (c_la c_lb - cs^2 delta_ab) f_l`, whose equilibrium has no `p*` term). The
stored velocity is the first moment `sum_l c_l f_l`; the kernels add half of the
force to it, and the corresponding term to `a2`, inside every step (Guo
forcing), so with a force acting at step 0 the velocity of the forcing scheme
is `u + F/(2 rho)`, as for every benchmark. Frame 0 writes the stored velocity;
the later `vel` frames write the velocity after the first half of the force of
their step, `u + F/(2 rho)`.
The non-equilibrium stress of the initial velocity gradients is not included:
it builds up in the first steps. Until 2026-12 the generic condition stored
`u u + cs^2 p*` on the diagonal (the raw second moment of the equilibrium), an
isotropic non-equilibrium stress `cs^2 p*` that decayed as `(1 - omega)^n`
(O10-A); the benchmark conditions were already at equilibrium.
A selector needs `DOBENCHMARK`, at most one selector can be defined, and
`POISEUILLESTARTREST` needs `POISEUILLE`: otherwise `defines.h` stops the build
with `#error`, in `make` and in CMake.

The lattice stencil is selected through the `LATTICE` macro. Use
`#define LATTICE 27` for D3Q27, `#define LATTICE 19` for D3Q19, or
`#define LATTICE 15` for D3Q15.

The high-order reconstruction is enabled by defining `HIGHORDER`. If
`HIGHORDER` is not defined, the standard lower-order reconstruction is used.

The collision, the streaming, and the computation of the new moments are
performed by one fused GPU kernel per time step. D3Q15, D3Q19, and D3Q27 use
the second-order kernels `fused_LB_kernel` and `fused_LB_kernel_bb`, and
high-order D3Q27 uses `fused_LB_kernel_h` and `fused_LB_kernel_bb_h`; the
`_bb` kernels are selected by `BOUNCE_BACK`. They gather the post-collision
values through shared memory and need up to 80 KB (second order) or 152 KB
(high order) of shared memory per thread block in double precision, which the
A30, A100, and H100 provide. In single-component flows without internal
obstacles, they also add the body force to the moments, so the separate moment
kernel is not called. See [`FUSED_KERNELS.md`](docs/FUSED_KERNELS.md).

The code is two-component when `TWOCOMPONENT` is active. High-density-ratio
simulations are enabled by `DENSRATIO`. When `DENSRATIO` is defined, the
incompressible-interface formulation is enabled automatically through
`INTERFACE_INCOMP`. When the `DOXDMF` macro is defined, XDMF metadata file 
is also written for each raw output file (see below).

`#define SMAGORINSKI` adds the Smagorinsky eddy viscosity
$`\nu_t = (C_s\Delta)^2 |S|`$, with $`|S| = \sqrt{2 S:S}`$, to the molecular
viscosity (`visc1`, or the local two-component viscosity). The strain rate
comes from the force-shifted non-equilibrium second-order moment,
$`\Pi^{neq} = -2 c_s^2 \tau S`$, through
$`Q = \sqrt{\Pi^{neq}:\Pi^{neq}/2} = c_s^2 \tau |S|`$. At every node and time
step the local equation $`|S| (c_s^2/2 + \nu + (C_s\Delta)^2 |S|) = Q`$ is
solved in closed form, where $`\nu`$ is the molecular viscosity, then
$`\tau = \nu_{eff}/c_s^2 + 1/2`$ with $`\nu_{eff} = \nu + (C_s\Delta)^2 |S|`$. This is the
closure of the generalized-Newtonian rheology of ASTER-LB (commit b100bd63,
`docs/numerics/ASTER_LB_R0_PI_NEQ_STRAIN_DERIVATION.md`, sections 4-6),
applied to the Smagorinsky law. $`(C_s\Delta)^2 = 0.053`$ ($`C_s = 0.23`$,
$`\Delta`$ = one lattice spacing) is the parameter `smago_c2` in
`vars_module.f90`; there is no wall damping. Limits: runs with `openbc=1` stop
at start-up, also in builds without `INTERNAL_OBSTACLES`, where `openbc=1` has
no other effect; with `DENSRATIO`, only `rho_r = rho_b` is admitted (start-up
check); the closure keeps no state, so the output and restart files are
unchanged; two-component runs were validated on a two-layer channel at equal
densities. Results obtained with versions up to v1.1.2 used a wrong closure:
one third of the molecular viscosity (`visc1/3`, or one third of the local
two-component viscosity) and a wrong eddy term.

Two-component runs in a closed domain (`openbc = 0`) with walls or obstacles
use by default the link closure of the phase field at the solids: on the fluid
nodes that have a non-fluid node among their 26 D3Q27 neighbours, listed at
start-up from `isfluid` whatever `LATTICE` is, the diffusion
`tau_diff lap(phi)` and the sharpening `-sharp_c div(theta)` of the phase
update are written as D3Q27 link fluxes with zero flux on the fluid-solid
links. This makes the diffusion and the sharpening conservative: their sums
over the fluid nodes vanish to round-off on every wall geometry (face walls,
edges, corners, internal obstacles). The advection `-u . grad(phi)` is
unchanged and can still make the total of `phi` drift; the phase-mass
correction (`llagrange`) removes that drift globally. The contact angle still
acts through the wall ghost of `phi` and the CSF normal ghost, and the other
fluid nodes compute as before. Runs with `openbc = 1` keep by default the
previous closure (the ghosts of `v1.1.2` and of the face-wall law). The input
`phase_link_closure` of the `fluid` namelist selects the path explicitly (table
below). The link closure costs +3 to +4 % of the step time on the wall-heavy
decks measured. See [`PHASE_WALLS.md`](docs/PHASE_WALLS.md), section 3b.

Benchmark-specific configurations are also controlled by macros in `defines.h`.

| Macro | Purpose |
|---|---|
| `LAPLACE` | Activates the two-component Laplace benchmark. |
| `LAMBTEST` | Activates the two-component Lamb oscillating-droplet benchmark. |
| `CAPILLARYWAVE` | Activates the two-component planar capillary-wave benchmark. |
| `TWOPOISEUILLE` | Activates the two-component Poiseuille benchmark with internal obstacles. |
| `POISEUILLE` | Activates the one-component Poiseuille benchmark. |
| `POISEUILLESTARTREST` | Starts the one-component Poiseuille benchmark from rest, without the random perturbation. Use together with `POISEUILLE`. |
| `TAYLORGREEN` | Activates the one-component Taylor-Green benchmark. |

The corresponding input files, such as `laplace.inp`, `lamb.inp`,
`capillary_wave.inp`, `poiseuille.inp`, `poiseuille_force.inp`,
`twopoiseuille.inp`, `taylorgreen.inp`, `taylorgreen128.inp`, and
`taylorgreen256.inp`, should be used
together with the matching macro configuration in `defines.h`.

For the Taylor-Green benchmark, define `TAYLORGREEN`. This disables
`TWOCOMPONENT`, `DENSRATIO`, `INTERFACE_INCOMP`, and `CSF` through the
conditional logic in `defines.h`. Three inputs are provided: `taylorgreen.inp` on a `512^3`
lattice at `Re = 80`, `taylorgreen256.inp` on a `256^3` lattice at the same
Reynolds number for single-GPU performance tests, and `taylorgreen128.inp`
for the automated viscosity validation. See
[`TAYLOR_GREEN_256_PERFORMANCE.md`](docs/TAYLOR_GREEN_256_PERFORMANCE.md).

For the Laplace benchmark, define `LAPLACE`. This activates `TWOCOMPONENT`,
`DENSRATIO`, `PRINTPHI`, and `WRITEPRESS` through the conditional logic in
`defines.h`.

For the Lamb oscillating-droplet benchmark, define `LAMBTEST`. This activates
`TWOCOMPONENT`, `DENSRATIO`, `PRINTPHI`, and `WRITEPRESS`.

For the planar capillary-wave benchmark, define `CAPILLARYWAVE`. This
activates `TWOCOMPONENT`, `DENSRATIO`, and `PRINTPHI`.

For the one-component Poiseuille benchmark, define `POISEUILLE`. This activates
`INTERNAL_OBSTACLES` and disables `TWOCOMPONENT`, `DENSRATIO`,
`INTERFACE_INCOMP`, and `CSF`.

For the two-component Poiseuille benchmark, define `TWOPOISEUILLE`. This
activates `INTERNAL_OBSTACLES`, `TWOCOMPONENT`, `DENSRATIO`, and `PRINTPHI`.

After changing `defines.h`, the code must be recompiled.

## Input File Namelists

Runtime parameters are read from input files through Fortran namelists. The two
main public namelists are `simulation` and `fluid`.

Some input variables are available only when the corresponding compile-time
macros are active. The input file should therefore be consistent with the
configuration selected in `defines.h`.

### `simulation` Namelist

The `simulation` namelist controls the domain size, time stepping, I/O,
restart, probe output, boundary conditions, and optional weak-scaling mode.

| Variable | Meaning |
|---|---|
| `lx`, `ly`, `lz` | Global domain size along the `x`, `y`, and `z` directions. |
| `nsteps` | Number of time steps of this run (after a restart, the steps run after the step stored in the restart file). An odd value runs one more step, because the time loop advances two steps per iteration. |
| `stamp` | Output interval for full 3D fields. |
| `stamp2D` | Output interval for 2D planes. |
| `stepskip` | Stride used for selected output operations. |
| `stamp_term` | Interval, in time steps, at which probe values are printed to the terminal. |
| `time_limit` | Wall-clock time limit in seconds, counted from the start of the time loop. The setup before the loop and the final restart write are not included. It is checked every `every_time_check` steps. When it is exceeded, all ranks leave the loop, the restart file `output/restart.raw` is always written (whatever `lwriterestart` says) and the code exits cleanly. Leave a margin to the batch limit for the setup, the restart write and one check interval. |
| `every_time_check` | Number of time steps between two checks of the wall-clock time limit (default 1000). |
| `lprint` | If true, prints probe pressure and velocity to the terminal every `stamp_term` steps. |
| `lvtk` | If true, writes VTK output. |
| `lraw` | If true, writes RAW output. When `DOXDMF` is defined, matching XDMF metadata files are also written. |
| `lrestart` | If true, starts the simulation from `output/restart.raw` (format 2; a file written by `v1.1.2` only with `lrestart_exact = .false.`). The step counter, the frame numbers and the diagnostic `.dat` files continue from the file: every schedule runs on the global step, as in an uninterrupted run. See [`docs/RESTART.md`](docs/RESTART.md). |
| `lwriterestart` | If true, writes `output/restart.raw` at the end of the run (a time-limited run always writes it). The file holds the exact state; it is written to a temporary file and renamed. |
| `lrestart_exact` | Default `.true.`: a restart that the checks cannot prove exact (other build options or kinds, geometry, periodicity, open-boundary settings, physical parameters, Lagrange settings, or a `v1.1.2` file) is refused before anything in the run directory changes. `.false.` continues it as a declared warm start, with one `RESTART NOT EXACT` line per difference. Malformed files and a file of another grid size are always refused. |
| `lrestart_full` | Default `.false.`; `.true.` writes both buffers of every field whole into the restart file (a validation aid, up to twice the size). |
| `lreadisfluid` | If true, reads the solid/fluid geometry from `isfluid.raw`. |
| `lreadinit` | If true, reads initial macroscopic fields from RAW files. |
| `lweakscaling` | If true, activates weak-scaling mode by replicating the input domain according to the MPI decomposition. |
| `iprobe`, `jprobe`, `kprobe` | Coordinates of the probe point where pressure and velocity are sampled for terminal output. |

When `lreadisfluid` is true, the code expects a file named `isfluid.raw`.
This file must be a single-precision RAW scalar field in Fortran order
`i,j,k`, with value `1` for fluid nodes and `0` for wall nodes. The nodes with
`0` are walls (no-slip, with the wetting and phase-wall closures) only with
`INTERNAL_OBSTACLES`. Without it they have no wall model: they are collided and
streamed like fluid nodes, but they receive no force, no half-force update of
the moments and, with two components, no phase update (their `phi` keeps its
initial value).

When `lreadinit` is true, the code expects the initial macroscopic fields to be
provided as single-precision RAW scalar fields in Fortran order `i,j,k`. The
required filenames are:

| File | Field |
|---|---|
| `rho.raw` | `p*`, the zeroth moment (pressure-like variable, the quantity of the `rho` output frames of one-component runs), not the density. |
| `u.raw` | Velocity component along `x`. |
| `v.raw` | Velocity component along `y`. |
| `w.raw` | Velocity component along `z`. |
| `phi.raw` | Phase-field variable, required only for two-component simulations. |

The files set `p*`, the velocity and `phi`; the second-order moments are then
set to the equilibrium of the velocity read, `a2_ab = u_a u_b`, in both buffers
(see "Initial state and stored moments" above). `u.raw`, `v.raw`, `w.raw` are
taken as the stored first moment, as the analytic conditions define it.
`lreadinit` is a start from macroscopic fields at equilibrium, not an exact
restart: the RAW files hold neither the non-equilibrium part of the moments
(the stress of the velocity gradients, the half-force terms) nor the wall
ghosts and the phase-mass target of a running case, and a `vel` frame after
step 0 holds `u + F/(2 rho)` (above), so a run started from the frames of
another run does not continue it bit for bit (with a force, its stored velocity
starts half a force step ahead); use `lrestart` and `output/restart.raw` for
that ([`docs/RESTART.md`](docs/RESTART.md)). Until
2026-12 (O10-B) the second-order moments kept the values of the analytic initial
condition of the build (without `DOBENCHMARK` those of the two droplets of
radius `radius`), unrelated to the fields read. The analytic initial condition
still runs first, and its other fields (the auxiliary fields of the phase,
zero) are kept.

### Periodic Boundary Conditions

The variables `pbc_x`, `pbc_y`, and `pbc_z` control periodicity along the three
Cartesian directions.

| Variable value | Meaning |
|---|---|
| `1` | Periodic boundary condition is active along that direction. |
| `0` | The direction is non-periodic. |

For example, `pbc_x = 1` makes the domain periodic along `x`, while
`pbc_x = 0` makes the `x` direction non-periodic.

Non-periodic faces are walls or open boundaries only with `INTERNAL_OBSTACLES`
(below). Without it a non-periodic direction has no boundary model (no routine
would write the halo beyond its faces, which the nodes of the faces read), so
the input check stops the run at start-up, on every rank with exit code 6, if
`pbc_x`, `pbc_y` or `pbc_z` is `0` in a build without `INTERNAL_OBSTACLES`. With
`INTERNAL_OBSTACLES` the halo beyond every non-periodic face, wall or open, is
marked solid at start-up, so no kernel takes it as a fluid neighbour or reads
its unwritten fields (until 2026-12 the halo of the open faces, `openbc = 1`,
stayed fluid, and the ghost of `phi` next to obstacles read it: O8b).

### Open Boundary Conditions

Open boundary conditions are enabled when `openbc = 1`. The type of open
boundary is selected independently on the two sides of each Cartesian
direction through:

| Variable | Boundary sides |
|---|---|
| `openbc_type_x(1:2)` | Rear and front sides along `x`. |
| `openbc_type_y(1:2)` | Rear and front sides along `y`. |
| `openbc_type_z(1:2)` | Rear and front sides along `z`. |

The index convention is:

| Index | Meaning |
|---|---|
| `1` | Lower/rear side of the selected direction. |
| `2` | Upper/front side of the selected direction. |

The boundary type is selected as follows:

| Value | Meaning |
|---|---|
| `2` | Zero-gradient boundary. Pressure and velocity are copied from the local fluid state. |
| `1` | Constant-pressure boundary. Pressure is imposed, while velocity is copied from the local fluid state. |
| Other values | Constant-velocity boundary. Velocity is imposed, while pressure is copied from the local fluid state. |

For the `x` direction, the imposed pressure and velocity values are stored in:

| Variable | Meaning |
|---|---|
| `openbc_press_x(1:2)` | Imposed pressure values on the two `x` boundaries. |
| `openbc_u_x(1:2)` | Imposed `u` values on the two `x` boundaries. |
| `openbc_v_x(1:2)` | Imposed `v` values on the two `x` boundaries. |
| `openbc_w_x(1:2)` | Imposed `w` values on the two `x` boundaries. |

The same convention applies to `openbc_press_y`, `openbc_u_y`, `openbc_v_y`,
`openbc_w_y`, and to `openbc_press_z`, `openbc_u_z`, `openbc_v_z`,
`openbc_w_z`.

Open boundaries act on the non-periodic faces when `INTERNAL_OBSTACLES` is
defined; with `openbc = 0` these faces are no-slip walls. At start-up the code
stops with an error if `openbc` is not `0` or `1`, or if `openbc = 1` is used
with `BOUNCE_BACK`: the open boundaries replace the populations of the
regularized wall, which bounce-back does not create. With `openbc = 1`, rank 0
prints the condition applied on each face.

On the first fluid plane of a face, a population is missing when the node it
comes from, `y = x - c`, is solid. Since 2026-12 (O12) every missing population
is rebuilt exactly once, with the condition of the boundaries that `y` belongs
to: the face planes of the box that `y` lies on (one face; two on an edge line;
three at a vertex) and the geometry, if `isfluid.raw` marks `y` solid (also on a
face plane). The rule, by owners of the link:

| owners of the link | closure of the link |
|---|---|
| one face | the condition of that face, as before 2026-12 |
| a material wall among them (the geometry, at rest, or a velocity face whose velocity has no normal component, at rest or moving) | the wall holds on its whole surface, edge lines and vertices included: `p*` of the node (as on the walls of `openbc = 0`) and the wall velocity; at rest the wall population of the regularized wall stays |
| open faces only (pressure, zero gradient, velocity faces with a normal component) | the union of their prescriptions: the imposed `p*` of a pressure face, the imposed velocity of a velocity face, the node's own `p*` and velocity otherwise |

The rebuilt population is the equilibrium of the closure's `p*` and velocity plus
the relaxed non-equilibrium part of the node, `Pi_neq = a2 - u u` of its stored
Hermite moments (O10-C), and every change of a population changes the moments
by `f (1, c, c c - cs^2 I)`; a population owned only by a wall or an obstacle is
never replaced by an open condition. The result depends only on the set of
owners, not on the order of the faces nor on the decomposition. Combinations
without a well-defined closure are refused at start-up, before the time loop,
with one `ERROR: input:` line per combination and exit code 6, when the run has
a missing link that they own (no priority between the axes is introduced):

| boundaries meeting at an edge or a vertex | |
|---|---|
| a wall and an open face (an inlet, an outlet, a pressure face), e.g. a channel with side walls | admitted: the wall holds on the edge |
| walls with the same velocity (at rest) | admitted |
| two walls with different velocities (a moving lid against a wall at rest, two lids) | refused (a singular corner) |
| two open faces with compatible prescriptions (an inlet and a zero-gradient outlet, a pressure face and an inlet, two inlets with the same velocity, two pressure faces with the same `p*`) | admitted: the union |
| two inlets with different velocities, two pressure faces with different `p*` | refused |

For `phi`, every face of `openbc = 1` is a zero-gradient face: the nodes of a
face plane take the value of the fluid node along the inward normal, a node on
an edge line or at a vertex the value of the fluid node along the sum of the
inward normals of its faces (the only value with a zero normal gradient on each
face), and a node that the geometry marks solid keeps the contact-angle ghost
of the wall. A velocity face without normal velocity is therefore a wall for the
moments and a neutral (90 degrees) wall for `phi`: `wettab_r` other than 90
with such a face is refused at start-up; a wall of `isfluid.raw` takes
`wettab_r` next to open faces too. Until 2026-12 (O12) every face condition
replaced all the missing links of the nodes of its first fluid plane: at an edge
between two non-periodic faces the links were replaced twice (two open axes
diverged), and next to a wall the open condition replaced the links of the
wall; the edge lines of `phi` kept the contact-angle ghost and the face planes
copied over the ghosts of the geometry.

Qualified (2026-12, O8, O10-C, O12): one or more non-periodic axes, with
transverse axes periodic or bounded by walls; edge lines and vertices between
open faces and walls; obstacles touching the first fluid plane; one and two
components; D3Q15, D3Q19, D3Q27 (with and without `HIGHORDER`); 8- and 4-byte
reals and `MIXEDPRC` with `STRPRC 2` (the latter on one rank: see "Half-precision
storage on more than one rank" below); decompositions that cut the faces, edges
and vertices; exact restart. Two limits remain: the rebuilt populations carry no
body-force term (the walls of `openbc = 0` neither: with a body force the wall
behaves as moving at `-F/2` in the velocity convention of the fluid nodes, an
open item); and the pressure of a pressure face is imposed on the rebuilt
populations, not on the node, so the pressure gradient of a channel differs
from the imposed drop over the length between the face planes (see
`docs/OPEN_BOUNDARIES.md`).

### 2D Plane Output

The variable `nplanes` sets the number of 2D planes to be written. These planes
are written only in RAW format, with XDMF metadata when the `DOXDMF` macro is
defined.

Every XDMF file declares the global dimensions of its frame or plane and the
byte order of the RAW data (`Endian`, that of the host), with one rank or many,
with MPI-IO or one file per rank (`AVOIDMPIIO`). Until 2026-12 the MPI-IO writer
of a plane declared wrong dimensions (`0 0 0`, or those of an earlier plane)
when rank 0 held no part of the plane, the MPI-IO and per-rank writers declared
no byte order, and the one-rank plane writer put a line break inside the
`Endian` value; the RAW data were right. `tests/run_decomposition_tests.py`
checks every `.xdmf` against its RAW file.

For each plane, `ndir` selects the axis perpendicular to the plane, while
`npoint` selects the position along that axis.

| `ndir` value | Plane orientation |
|---|---|
| `1` | Plane perpendicular to `x`. |
| `2` | Plane perpendicular to `y`. |
| `3` | Plane perpendicular to `z`. |

For example, if `ndir = 1` and `npoint = 16`, the output plane contains all
points with fixed `i = 16`, while `j` and `k` span the plane.

### Weak-Scaling Mode

When `lweakscaling` is true, each MPI rank receives a cubic subdomain of side
`MYSIDE`, and the global domain becomes `MYSIDE*PX x MYSIDE*PY x MYSIDE*PZ`
for the MPI decomposition supplied on the command line. The values of `lx`,
`ly`, and `lz` in the input file are overridden. `MYSIDE` is a compile-time
macro with default value `512`, defined in `LBFAST.f90` in every build; a
definition in `defines.h` (for example `#define MYSIDE 256`) or on the compiler
command line takes precedence.

For example:

```bash
mpirun -np 4 ./main.x 1 1 4 input.in
```

with `lweakscaling = .true.` and the default `MYSIDE` runs a global domain of
`512 x 512 x 2048` lattice points.

The complete scaling workflow is described in
[`SCALING_BENCHMARKS.md`](docs/SCALING_BENCHMARKS.md).

### `fluid` Namelist

The `fluid` namelist contains the physical parameters of the flow and, when
compiled in two-component mode, of the phase-field model.

| Variable | Meaning |
|---|---|
| `fx`, `fy`, `fz` | Constant external accelerations in lattice-Boltzmann units. |
| `visc1` | Kinematic viscosity of the fluid, or of component 1 in two-component simulations, in lattice-Boltzmann units. |
| `radius` | Initial droplet radius: the two droplets of the generic initial condition (no `DOBENCHMARK`), the benchmark sphere (the default benchmark and `LAPLACE`), the Lamb spheroid (`LAMBTEST`), the half-thickness of the slab of `CAPILLARYWAVE`. Positive and finite where it is used (below, "Required Parameters, Defaults and Checks"). |
| `width` | Diffuse-interface thickness used in two-component cases such as layered Poiseuille, Laplace, and Lamb tests. |
| `center` | Initial droplet center or reference position for benchmark initial conditions. |
| `tau_diff` | Interface diffusivity in the conservative Allen-Cahn phase-field model. Available in two-component mode. |
| `sigma` | Surface tension in lattice-Boltzmann units. Available in two-component mode. |
| `visc2` | Kinematic viscosity of component 2 in lattice-Boltzmann units. Available in two-component mode. |
| `wettab_r` | Contact angle in degrees, measured through the `phi = 1` (`rho_r`) phase, at the walls of the phase field (`INTERNAL_OBSTACLES`). The default, `90`, is neutral wetting. On the non-periodic faces that are walls (`openbc = 0`), the wall nodes that belong to a single face follow the wetting law of ASTER-LB: characteristic ghost of `phi`, closure of the diffusive and sharpening wall flux, and CSF normal ghost ([`PHASE_WALLS.md`](docs/PHASE_WALLS.md)); there `45 < wettab_r < 135` is required and the run stops otherwise. This is qualified for the planar channel (exactly one non-periodic axis, x, y or z, the other two periodic), tested at 60, 90 and 120 degrees. With two or three non-periodic axes the edge and corner nodes keep the gradient ghost of `v1.1.2`, without flux closure, and the geometry is not qualified (warning). Internal obstacles keep the gradient ghost of `v1.1.2` and print a warning. On the link-closure path (`phase_link_closure`, the default in a closed domain with solids) the diffusive and sharpening flux is closed by zero link fluxes on every geometry, while the ghosts of `phi` stay as described. Available in two-component mode. |
| `llagrange` | With internal obstacles (`INTERNAL_OBSTACLES`), switches on a global correction of the total amount of `phi` at scheduled steps, with a Lagrange multiplier (the phase-mass projection of ASTER-LB): every `lagrange_every` steps, at the start of the step, `phi` becomes `phi + lambda max(0, phi (1 - phi))` on every fluid node, with `lambda = (M_target - M)/sum(max(0, phi (1 - phi)))` from real64 sums, so that the sum of `phi` over the fluid nodes returns to `M_target`; to first order in `lambda` the interface moves by `lambda*width/4`. It acts at every contact angle, 90 degrees included. The correction is global: it does not act where the drift is produced, and with several drops it can move `phi` from one to another; between two corrections the total drifts with the advection, and `phase_mass.dat` reports that drift before every correction (`lagrange_every`). For the imposed-volume benchmark with a single drop in a closed domain the recommended configuration is the link closure (`phase_link_closure`, the default there) with `llagrange = .true.`. `M_target` is the sum of `phi` over the fluid nodes of the initial field, also when it is read with `lreadinit` (plus, with `BCPHIFLUX`, the inflow through the non-periodic faces); a restart from `output/restart.raw` restores the target and the inflow exactly; only a restart from a file without target (a `v1.1.2` file, read with `lrestart_exact = .false.`) adopts the mass of the loaded field. Default `.false.`: the correction is an explicit option (in `v1.1.2` the default was `.true.`, and the correction acted only when `wettab_r` differed from `90`). Not admitted with half-precision storage (`MIXEDPRC`, `STRPRC 2`): the run stops at start-up. Available in two-component mode. |
| `lagrange_every` | Number of time steps between two Lagrange-multiplier corrections when `llagrange` is true (default `100`; a value of `0` or less disables the correction and the file below). At step `0` and every `lagrange_every` steps, also without correction, rank 0 writes a row of `phase_mass.dat`: the step; the masses of the two components on the fluid nodes, `M1 = rho_r sum(phi)` and `M2 = rho_b sum(1 - phi)`; their relative deviations from the target before (columns 4, 5) and after (6, 7) the correction; `1` if the correction was applied (8); `lambda` (9), which with the correction off is the multiplier that would be applied, the measure of the drift; and the minimum and maximum of `phi` over the fluid nodes (10, 11). At a restart the file continues on the global step: it is first cut after its rows up to the step of the restart file, and the rows of the restarted run follow, as in an uninterrupted run (no marker line, no repeated step). Available in two-component mode. |
| `phase_link_closure` | Closure of the diffusion and sharpening of the phase update at the solids: `-1` (default) automatic, the link closure when the domain is closed (`openbc = 0`) and some fluid node has a non-fluid neighbour (walls, edges, corners or obstacles), the previous closure otherwise (`openbc = 1`, or no solid); `1` the link closure (zero diffusive and sharpening flux on every fluid-solid link; with `openbc = 1` the links to the open-face planes keep the previous closure); `0` the previous closure (the wall ghosts of `v1.1.2` and of the face-wall law, bit for bit the code before the link closure). Rank 0 prints the path and why. The path is recorded in the restart file: an exact restart across a switch of the path is refused, and a file written by an earlier version (previous closure) continues exactly with `phase_link_closure = 0` ([`PHASE_WALLS.md`](docs/PHASE_WALLS.md) section 3b, [`RESTART.md`](docs/RESTART.md)). Available in two-component mode. |
| `rho_r`, `rho_b` | Component densities in lattice-Boltzmann units, used in two-component density-ratio simulations. |
| `abc_ampl` | With `MULTIHIT` (forced homogeneous turbulence), the amplitude `a0` of the Arnold-Beltrami-Childress acceleration `a_x = a0 [abc_a sin(k z) + abc_c cos(k y)]`, `a_y = a0 [abc_b sin(k x) + abc_a cos(k z)]`, `a_z = a0 [abc_c sin(k y) + abc_b cos(k x)]`, with `x = (gi-1)/lx` (and `y`, `z` alike) and `k = 2 pi abc_mode`, the formula of accLB and of the `hit_abc` case of ASTER-LB. Required with `MULTIHIT` (finite, `>= 0`); the forcing needs a triperiodic box. The field is set once at start-up from the global indices in double precision, so it does not depend on the decomposition; since revision 2 of the forcing (2026-12-31, `abc_field_module.f90`) it is computed without the math library of the host compiler, and the qualified host toolchains give the same bits with every option tested (gfortran 12.2.1 and nvfortran 24.3, GNU Fortran 14.3.0 of `PrgEnv-gnu`; `tests/abc_field_check.sh`, `docs/RESTART.md` section 2); it is an acceleration: every fluid node receives the force `rho a`, the same acceleration for both components of a two-component flow. It is divergence free, and on a cubic box a Beltrami field (it injects helicity). The five parameters are recorded in the restart file (scalar ids 56-60) and checked at a restart, and so is the fingerprint of the field (scalar id 61, X17 in docs/RESTART.md). Until 2026-12 (O9) the forcing arrays were allocated but never set. |
| `abc_a`, `abc_b`, `abc_c` | With `MULTIHIT`, the coefficients of the ABC acceleration (default `1`, finite). |
| `abc_mode` | With `MULTIHIT`, the mode of the ABC acceleration: wavenumber `2 pi abc_mode/l` along an axis of `l` nodes (default `1`; between `1` and half of the smallest side). |

### Required Parameters, Defaults and Checks

Every parameter of the two namelists has an explicit initial value; none
relies on the zero of uninitialized memory.

Required parameters have no default and must be given in the input:

- `nsteps` (at least 0), `lx`, `ly`, `lz` (positive; with `lweakscaling` they
  are set from `MYSIDE` instead), `visc1` (positive);
- with two components, `visc2`, `tau_diff`, `width` (positive) and `sigma`
  (0 or positive);
- with `REPULSIVE_FLUX`, `A_rep`, `cosOppT` and `q_th`;
- without `DOBENCHMARK`, `radius` (positive and finite): the size of the two
  droplets of the generic initial condition. With `lreadinit = .true.` or
  `lrestart = .true.` it is optional in every build: the files of `lreadinit`
  set `p*`, the velocity and `phi`, and the second-order moments are set from
  the velocity read; the restart file replaces every field the generic
  condition sets (moments and `phi`, both buffers). Nothing computed from
  `radius` survives, and without a valid `radius` the condition computes
  nothing from it. (From O7 to O10-B, 2026-12, with two components `radius`
  was required with `lreadinit` too, because the second-order moments of the
  generic condition, which held the Laplace pressure of its droplets divided by
  `radius`, were kept.)

With `DOBENCHMARK`, `nsteps`, `lx`, `ly`, `lz` and `radius` take the defaults
of the benchmark block of `LBFAST.f90` (`100`, `MYSIDE`, `MYSIDE/4`) when the
input does not give them. A `radius` given in the input must be positive and
finite where the build uses it (O13, 2026-12; until then the benchmark sphere
and `LAMBTEST` divided by it without a check):

| build | `radius` is | required |
|---|---|---|
| without `DOBENCHMARK` | the size of the generic droplets | when the generic condition is the initial state (not `lreadinit`, not `lrestart`) |
| default benchmark, `LAPLACE`, `VELUNIFORMV` (two components) | the radius of the benchmark droplet | when it is the initial state |
| default benchmark, one component | the radius of the benchmark sphere; `width` (otherwise not required with one component) its interface width | both when it is the initial state |
| `LAMBTEST` | the equivalent radius of the droplet and of the theoretical period of the final comparison | in every run, also with `lrestart` or `lreadinit` |
| `CAPILLARYWAVE` | the half-thickness of the slab and of the frequency written in every row of `capillary_wave.dat` | in every run |
| `TAYLORGREEN`, `POISEUILLE`, `TWOPOISEUILLE`, `VELUNIFORMV` (one component) | not used | never |

When it is not required, the analytic condition, which a restart or the files
of `lreadinit` replace, computes nothing from an invalid value (the fields keep
zero there). `radius` is not recorded in the restart file: with `LAMBTEST` and
`CAPILLARYWAVE` a restart must give the value of the first run, or the
diagnostics continue with another one.

The optional parameters and their defaults are: `stamp` 100, `stamp2D` 10,
`stepskip` 1, `stamp_term` the largest integer (no probe output), `lprint` and
`lraw` `.true.`, `lvtk`, `lasync`, `lrestart`, `lwriterestart`, `lreadisfluid`,
`lreadinit` and `lweakscaling` `.false.`, `pbc_x`, `pbc_y`, `pbc_z` 1 (periodic),
`openbc` 0, `nplanes` 0, `iprobe`, `jprobe`, `kprobe` 0, `fx`, `fy`, `fz` 0,
`uwall` 0 (used by the benchmark initial conditions only), `center` 0, `rho_r`
and `rho_b` 1, and the values given in the tables above. With one component,
`width` (0) is used only by the benchmark sphere.

Before the setup, every rank checks the input with the same rules. A missing
required parameter, or a value that would stop the run later (`stepskip` and
`stamp_term` less than 1; with `lprint`, `stamp` or `stamp2D` less than 1; with
`time_limit`, `every_time_check` less than 1; `pbc_x`, `pbc_y`, `pbc_z` other
than 0 and 1; `nplanes` negative or, for one of the planes, `ndir` outside 1..3
or `npoint` outside the domain), stops every rank with exit code 6: rank 0
prints one line `ERROR: input: ...` per problem and their count. The RAW files
read at the start (`isfluid.raw` with `lreadisfluid`; `rho.raw`, `u.raw`,
`v.raw`, `w.raw` and, with two components, `phi.raw` with `lreadinit`) must
exist and hold `lx*ly*lz` 4-byte reals, and every value of `isfluid.raw` must
be 0 or 1; otherwise the run stops in the same way.

## Compiling *LBFAST*

**Important note:** *LBFAST* requires CUDA Fortran and must be compiled with the
NVIDIA HPC SDK, using the `nvfortran` compiler. The code also uses OpenACC
directives and CUDA-enabled compilation flags. For MPI builds, the MPI compiler
wrappers should be compatible with the NVIDIA HPC SDK and, on multi-GPU
systems, CUDA-aware MPI is recommended.

*LBFAST* can be compiled either with the UNIX `Makefile` of the main
directory, which is the reference build, or with CMake. Both read the source
lists and the compiler flags from `lbfast_build.mk`, so they compile the same
sources with the same flags and produce the same executable; the smoke suite
checks this (see [`docs/CMAKE.md`](docs/CMAKE.md)).

### Compiling with `make`

The `Makefile` builds the executable in single-process, MPI, debug, and
NVML-enabled variants, in the main directory. The procedure is:

1. Load the NVIDIA HPC SDK environment, including its MPI library for MPI
   builds, so that `nvfortran`, `nvc`, `nvcc`, `mpif90`, and `mpicc` are in
   the `PATH`. On most HPC systems this is done with the module provided by
   the site, for example (module names differ between systems):

   ```bash
   module load nvhpc-hpcx
   ```

2. Select the compile-time macros in `defines.h` (see
   [Configuration Macros](#configuration-macros)).

3. Remove the objects of a previous configuration and compile the chosen
   target, selecting the GPU architecture through the `GPUCC` variable. For
   example, for NVIDIA A30 or A100 GPUs, the MPI version is compiled with:

   ```bash
   make clean
   make nvfortran-mpi GPUCC=80
   ```

4. The executable `main.x` is written to the main directory.

A list of available targets can be obtained with:

```bash
make help
```

or simply:

```bash
make
```

Available targets are:

| Target | Description |
|---|---|
| `nvfortran` | Compile a single-process GPU version using `nvfortran` and `nvcc`. |
| `nvfortran-debug` | Compile a single-process GPU debug version with debugging and runtime-checking flags. |
| `nvfortran-mpi` | Compile a parallel MPI GPU version using `mpif90` and `mpicc`; this enables the `-DMPI` preprocessor flag. |
| `nvfortran-mpi-debug` | Compile a parallel MPI GPU debug version with debugging and runtime-checking flags. |
| `nvfortran-nvml` | Compile a single-process GPU version with NVIDIA Management Library support enabled through the `_NVML` preprocessor flag. |
| `nvfortran-nvml-mpi` | Compile a parallel MPI GPU version with both `_NVML` and `-DMPI` enabled. |
| `clean` | Remove object files, module files, and intermediate preprocessed files. |
| `clean-all` | Remove object files, module files, executable files, data files, and intermediate preprocessed files. |

The NVML targets take `nvml.h` and the `libnvidia-ml` stub library from the
default CUDA toolkit of the NVIDIA HPC SDK (`$NVHPC_ROOT/cuda/include` and
`$NVHPC_ROOT/cuda/lib64/stubs`; `NVHPC_ROOT` is set by the HPC SDK module, or
derived from the location of `nvfortran`). Other copies are selected with
`NVML_INC=<directory of nvml.h>` and `NVML_LIB=<directory of
libnvidia-ml.so>`, in the environment or on the `make` command line. The build
stops with an error if either file is missing.

Every object is rebuilt when `defines.h` or a stage header changes. The
`Makefile` does not track dependencies between modules, so run `make clean`
after editing a module used by other sources. The 24-executable lattice and
precision matrix used for performance runs is built by `compile.sh` (see
[`docs/COMPILE_SCRIPT.md`](docs/COMPILE_SCRIPT.md)).

### Compiling with CMake

CMake 3.20 or newer (3.21 for the presets) can be used instead of `make`. The
build takes place in a separate directory, objects are rebuilt automatically
when a header or a module they use changes, modules that do not depend on
each other are compiled in parallel, and the compile-time macros can be taken
either from `defines.h` or from CMake cache variables, so that several
configurations can be built side by side without editing `defines.h`. The
procedure is:

1. Load the NVIDIA HPC SDK environment, as for `make`. CMake takes
   `nvfortran` and `nvc` from the environment (`FC`, `CC`) or the `PATH`, the
   MPI library through `FindMPI`, and NVML from the CUDA toolkit of the HPC
   SDK.

2. Configure a build directory, choosing the options (the defaults give the
   `nvfortran-mpi` build with the macros of `defines.h`):

   ```bash
   cmake -S . -B build/default -DGPUCC=80
   ```

3. Compile:

   ```bash
   cmake --build build/default -j 8
   ```

4. The executable is `build/default/main.x`; it is run as described in
   [Running *LBFAST*](#running-lbfast).

The configure step accepts the following options, given as `-D<option>=<value>`:

| Option | Default | Meaning | `make` equivalent |
|---|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` | `Release` or `Debug` flags. | `nvfortran*` / `nvfortran*-debug` |
| `GPUCC` | `all` | GPU compute capability (`-gpu=cc<GPUCC>`). | `GPUCC=...` |
| `LBFAST_MPI` | `ON` | MPI build (`-DMPI`). | `nvfortran-mpi` |
| `LBFAST_NVML` | `OFF` | NVML power monitoring (`-D_NVML`). | `nvfortran-nvml` |
| `LBFAST_USE_DEFINES_H` | `ON` | Macros from `defines.h`; `OFF` takes them from cache variables. | always `defines.h` |
| `LBFAST_EXTRA_DEFINES` | empty | Further macros, e.g. `"BOUNCE_BACK;GETPOWER"`. | edit `defines.h` |
| `LBFAST_EXE_NAME` | `main.x` | Name of the executable. | `main.x` |
| `LBFAST_OUTPUT_DIR` | build directory | Directory of the executable. | main directory |

With `-DLBFAST_USE_DEFINES_H=OFF`, every macro of the user block of
`defines.h` becomes a cache variable of the same name: `#define NAME` and
`#define noNAME` become `NAME=ON` and `NAME=OFF`, and `#define NAME value`
becomes `NAME=value`. Macros not given on the command line take their value
from `defines.h` when the build directory is first configured. For example, a
one-component D3Q19 double-precision MPI build:

```bash
cmake -S . -B build/q19 -DGPUCC=80 -DLBFAST_USE_DEFINES_H=OFF \
      -DLATTICE=19 -DHIGHORDER=OFF -DTWOCOMPONENT=OFF -DDENSRATIO=OFF -DCSF=OFF
cmake --build build/q19 -j 8
```

The 24 executables of `compile.sh` are available as presets with the same
names, and `compile_cmake.sh` builds them all in parallel into `build/bin`:

```bash
cmake --preset 2c_27high_d                 # one variant
cmake --build --preset 2c_27high_d -j 8    # build/bin/main_2c_27high_d.x
./compile_cmake.sh                         # all 24 variants
```

CMake must be run from a separate build directory: `cmake .` in the main
directory is refused, because the generated `Makefile` would replace the
*LBFAST* one. Options, macros, presets and the checks that keep CMake and the
`Makefile` in step are described in [`docs/CMAKE.md`](docs/CMAKE.md).

## Running *LBFAST*

*LBFAST* is run from the directory containing the selected input file. In MPI
mode, the executable expects the MPI domain decomposition along the $`x`$,
$`y`$, and $`z`$ directions, followed by the input filename.

For example:

```bash
mpirun -np 4 ./main.x 1 1 4 input.in
```

Here, `1 1 4` specifies the MPI decomposition along the $`x`$, $`y`$, and
$`z`$ axes, respectively. The product of the three decomposition integers must
match the number of MPI processes:

```text
Nprocs = Px x Py x Pz
```

Each rank owns an equal subdomain of `lx/Px x ly/Py x lz/Pz` nodes, cut into
GPU tiles of `GPUTILEX x GPUTILEY x GPUTILEZ` nodes (8 x 8 x 8 by default,
`defines.h`). So every global size must be a multiple of its decomposition
integer, and every local size a multiple of the tile and of `stepskip`. The
input check refuses any other decomposition before the setup and before any
output, on every rank, with one `ERROR: input:` line per axis and exit code 6,
as for the other input problems; so do a decomposition integer below 1, a
number of MPI processes other than `Px x Py x Pz`, a wrong command line and a
missing input file. (Until 2026-12, O14, these refusals ended with exit code 0
and no output, so a script could not tell them from a completed run.)

Output files are written to an `output` directory, which is created
automatically in the directory from which the run is launched.


## Scalability

The tables below report the throughput, in GLUPS, measured on the Leonardo
Booster system with NVIDIA A100 64 GB GPUs. The inputs, executables, job
scripts, and MPI decompositions needed to reproduce them are described in
[`SCALING_BENCHMARKS.md`](docs/SCALING_BENCHMARKS.md).

### One-component model

### Performance in Strong Scaling

### Table 1: Performance in Strong Scaling

**Table 1**: MPI decomposition along the $`x, y, z`$ axes and GLUPS versus the number of computing GPU devices $`N_{\mathrm{procs}}`$ for a one-component fluid simulation in **strong scaling**.  
Results refer to the Taylor-Green benchmark on a fixed cubic box of side 512 lattice points.

| GPU | Nprocs | MPI decomp. | D3Q19 SP | D3Q27 SP | D3Q27h SP | D3Q19 DP | D3Q27 DP | D3Q27h DP |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 🔵 NVIDIA A100 64GB | 1   | 1 × 1 × 1   | 2.3  | 1.8  | 1.0  | 1.4  | 1.0  | 0.4  |
| 🔵 NVIDIA A100 64GB | 2   | 1 × 1 × 2   | 4.4  | 3.5  | 1.9  | 2.6  | 2.0  | 0.8  |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 1 × 4   | 8.2  | 6.6  | 3.6  | 5.0  | 3.9  | 1.6  |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 2 × 2   | 8.2  | 6.6  | 3.6  | 4.9  | 3.9  | 1.6  |
| 🔵 NVIDIA A100 64GB | 8   | 1 × 2 × 4   | 14.1 | 11.6 | 6.8  | 8.7  | 7.0  | 3.1  |
| 🔵 NVIDIA A100 64GB | 8   | 2 × 2 × 2   | 13.8 | 11.4 | 6.7  | 8.6  | 6.9  | 3.0  |
| 🔵 NVIDIA A100 64GB | 16  | 1 × 4 × 4   | 22.3 | 19.1 | 12.0 | 14.7 | 12.1 | 5.8  |
| 🔵 NVIDIA A100 64GB | 16  | 2 × 2 × 4   | 22.2 | 18.8 | 11.9 | 14.5 | 12.0 | 5.7  |
| 🔵 NVIDIA A100 64GB | 32  | 1 × 4 × 8   | 31.5 | 28.2 | 19.6 | 21.4 | 18.5 | 10.0 |
| 🔵 NVIDIA A100 64GB | 32  | 2 × 4 × 4   | 32.4 | 28.5 | 19.8 | 22.3 | 19.2 | 10.2 |
| 🔵 NVIDIA A100 64GB | 64  | 1 × 8 × 8   | 41.7 | 39.0 | 29.0 | 29.9 | 26.4 | 16.8 |
| 🔵 NVIDIA A100 64GB | 64  | 4 × 4 × 4   | 39.0 | 40.1 | 27.7 | 30.2 | 26.3 | 17.2 |
| 🔵 NVIDIA A100 64GB | 128 | 1 × 8 × 16  | 49.5 | 47.6 | 41.5 | 38.5 | 35.4 | 26.4 |
| 🔵 NVIDIA A100 64GB | 128 | 4 × 4 × 8   | 41.4 | 42.2 | 40.4 | 37.9 | 33.8 | 26.5 |
| 🔵 NVIDIA A100 64GB | 256 | 1 × 16 × 16 | 44.8 | 58.5 | 47.6 | 46.1 | 43.9 | 34.3 |
| 🔵 NVIDIA A100 64GB | 256 | 4 × 8 × 8   | 44.3 | 48.5 | 45.1 | 45.1 | 40.7 | 33.8 |
| 🔵 NVIDIA A100 64GB | 512 | 1 × 16 × 32 | 62.3 | 55.9 | 55.1 | 56.1 | 53.9 | 46.9 |
| 🔵 NVIDIA A100 64GB | 512 | 8 × 8 × 8   | 48.1 | 46.0 | 44.5 | 48.3 | 47.4 | 42.7 |

### Performance in Weak Scaling

### Table 2: Performance in Weak Scaling

**Table 2**: MPI decomposition along the $`x, y, z`$ axes and GLUPS versus the number of computing GPU devices $`N_{\mathrm{procs}}`$ for a one-component fluid simulation in **weak scaling**.  
Results refer to the Taylor-Green benchmark with a fixed cubic sub-domain of side 512 lattice points assigned to each GPU device.

| GPU | Nprocs | MPI decomp. | D3Q19 SP | D3Q27 SP | D3Q27h SP | D3Q19 DP | D3Q27 DP | D3Q27h DP |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 🔵 NVIDIA A100 64GB | 1   | 1 × 1 × 1     | 2.3    | 1.8   | 1.0   | 1.3   | 1.0   | 0.4   |
| 🔵 NVIDIA A100 64GB | 2   | 1 × 1 × 2     | 4.5    | 3.6   | 1.9   | 2.6   | 2.1   | 0.8   |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 1 × 4     | 9.0    | 7.1   | 3.8   | 5.3   | 4.1   | 1.7   |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 2 × 2     | 9.0    | 7.0   | 3.8   | 5.2   | 4.1   | 1.6   |
| 🔵 NVIDIA A100 64GB | 8   | 1 × 1 × 8     | 17.7   | 14.0  | 7.5   | 10.3  | 8.1   | 3.3   |
| 🔵 NVIDIA A100 64GB | 8   | 1 × 2 × 4     | 17.4   | 13.8  | 7.4   | 10.2  | 8.0   | 3.3   |
| 🔵 NVIDIA A100 64GB | 8   | 2 × 2 × 2     | 17.4   | 13.8  | 7.4   | 10.1  | 8.0   | 3.3   |
| 🔵 NVIDIA A100 64GB | 16  | 1 × 1 × 16    | 35.3   | 27.8  | 14.9  | 20.7  | 16.2  | 6.6   |
| 🔵 NVIDIA A100 64GB | 16  | 1 × 4 × 4     | 34.7   | 27.6  | 14.8  | 20.2  | 15.9  | 6.5   |
| 🔵 NVIDIA A100 64GB | 16  | 2 × 2 × 4     | 33.6   | 26.7  | 14.6  | 19.4  | 15.4  | 6.4   |
| 🔵 NVIDIA A100 64GB | 32  | 1 × 1 × 32    | 70.9   | 55.9  | 29.9  | 41.2  | 32.4  | 13.1  |
| 🔵 NVIDIA A100 64GB | 32  | 1 × 4 × 8     | 67.9   | 54.2  | 29.5  | 39.3  | 31.2  | 12.7  |
| 🔵 NVIDIA A100 64GB | 32  | 2 × 4 × 4     | 66.7   | 53.3  | 29.2  | 38.4  | 30.6  | 12.8  |
| 🔵 NVIDIA A100 64GB | 64  | 1 × 1 × 64    | 140.7  | 111.7 | 59.9  | 82.3  | 64.5  | 26.0  |
| 🔵 NVIDIA A100 64GB | 64  | 1 × 8 × 8     | 134.8  | 107.7 | 58.7  | 78.4  | 62.3  | 25.7  |
| 🔵 NVIDIA A100 64GB | 64  | 4 × 4 × 4     | 132.2  | 106.2 | 58.3  | 76.7  | 60.8  | 25.3  |
| 🔵 NVIDIA A100 64GB | 128 | 1 × 1 × 128   | 278.8  | 223.2 | 119.6 | 164.8 | 128.9 | 52.1  |
| 🔵 NVIDIA A100 64GB | 128 | 1 × 8 × 16    | 268.0  | 215.9 | 117.7 | 157.2 | 124.4 | 51.5  |
| 🔵 NVIDIA A100 64GB | 128 | 4 × 4 × 8     | 256.8  | 208.7 | 115.2 | 150.2 | 119.9 | 50.7  |
| 🔵 NVIDIA A100 64GB | 256 | 1 × 1 × 256   | 564.3  | 447.5 | 239.5 | 329.8 | 258.7 | 104.4 |
| 🔵 NVIDIA A100 64GB | 256 | 1 × 16 × 16   | 536.0  | 428.7 | 234.7 | 311.1 | 247.5 | 102.4 |
| 🔵 NVIDIA A100 64GB | 256 | 4 × 8 × 8     | 512.6  | 413.1 | 230.3 | 296.1 | 237.5 | 101.1 |
| 🔵 NVIDIA A100 64GB | 512 | 1 × 1 × 512   | 1131.4 | 890.2 | 479.2 | 658.9 | 517.3 | 209.4 |
| 🔵 NVIDIA A100 64GB | 512 | 1 × 16 × 32   | 1001.5 | 797.7 | 430.5 | 582.2 | 457.3 | 191.5 |
| 🔵 NVIDIA A100 64GB | 512 | 8 × 8 × 8     | 960.5  | 770.7 | 421.1 | 556.2 | 440.6 | 187.1 |

### Two-component model

### Performance in Strong Scaling

### Table 3: Performance in Strong Scaling

**Table 3**: MPI decomposition along the $`x, y, z`$ axes and GLUPS versus the number of computing GPU devices $`N_{\mathrm{procs}}`$ for a two-component fluid simulation in **strong scaling**.  
Results refer to the Laplace benchmark on a fixed cubic box of side 512 lattice points.

| GPU | Nprocs | MPI decomp. | D3Q19 SP | D3Q27 SP | D3Q27h SP | D3Q19 DP | D3Q27 DP | D3Q27h DP |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 🔵 NVIDIA A100 64GB | 1   | 1 × 1 × 1   | 1.6  | 1.4  | 0.8  | 0.8  | 0.7  | 0.2  |
| 🔵 NVIDIA A100 64GB | 2   | 1 × 1 × 2   | 3.0  | 2.6  | 1.6  | 1.5  | 1.2  | 0.5  |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 1 × 4   | 5.7  | 4.8  | 3.0  | 2.9  | 2.5  | 0.9  |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 2 × 2   | 5.6  | 4.8  | 3.0  | 2.9  | 2.4  | 0.9  |
| 🔵 NVIDIA A100 64GB | 8   | 1 × 2 × 4   | 9.3  | 8.2  | 5.4  | 5.1  | 4.3  | 1.8  |
| 🔵 NVIDIA A100 64GB | 8   | 2 × 2 × 2   | 9.1  | 8.0  | 5.3  | 5.0  | 4.3  | 1.7  |
| 🔵 NVIDIA A100 64GB | 16  | 1 × 4 × 4   | 14.1 | 12.6 | 9.1  | 8.4  | 7.4  | 3.3  |
| 🔵 NVIDIA A100 64GB | 16  | 2 × 2 × 4   | 13.5 | 12.4 | 8.9  | 8.4  | 7.2  | 3.2  |
| 🔵 NVIDIA A100 64GB | 32  | 1 × 4 × 8   | 18.7 | 16.9 | 13.3 | 11.8 | 10.8 | 5.6  |
| 🔵 NVIDIA A100 64GB | 32  | 2 × 4 × 4   | 18.6 | 17.2 | 13.4 | 12.3 | 11.1 | 5.7  |
| 🔵 NVIDIA A100 64GB | 64  | 1 × 8 × 8   | 21.9 | 21.6 | 14.9 | 15.7 | 14.5 | 9.1  |
| 🔵 NVIDIA A100 64GB | 64  | 4 × 4 × 4   | 19.7 | 20.5 | 17.5 | 14.4 | 14.5 | 9.2  |
| 🔵 NVIDIA A100 64GB | 128 | 1 × 8 × 16  | 24.4 | 23.6 | 23.4 | 19.3 | 16.5 | 13.2 |
| 🔵 NVIDIA A100 64GB | 128 | 4 × 4 × 8   | 19.8 | 22.0 | 21.6 | 17.8 | 14.8 | 13.1 |
| 🔵 NVIDIA A100 64GB | 256 | 1 × 16 × 16 | 21.6 | 26.1 | 24.7 | 19.5 | 21.3 | 17.0 |
| 🔵 NVIDIA A100 64GB | 256 | 4 × 8 × 8   | 19.1 | 23.9 | 19.0 | 18.1 | 18.0 | 16.8 |
| 🔵 NVIDIA A100 64GB | 512 | 1 × 16 × 32 | 27.3 | 24.8 | 24.5 | 23.4 | 23.2 | 20.7 |
| 🔵 NVIDIA A100 64GB | 512 | 8 × 8 × 8   | 21.8 | 19.4 | 21.5 | 20.4 | 19.0 | 20.5 |

### Performance in Weak Scaling

### Table 4: Performance in Weak Scaling

**Table 4**: MPI decomposition along the $`x, y, z`$ axes and GLUPS versus the number of computing GPU devices $`N_{\mathrm{procs}}`$ for a two-component fluid simulation in **weak scaling**.  
Results refer to the Laplace benchmark with a fixed cubic sub-domain of side 512 lattice points assigned to each GPU device.

| GPU | Nprocs | MPI decomp. | D3Q19 SP | D3Q27 SP | D3Q27h SP | D3Q19 DP | D3Q27 DP | D3Q27h DP |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 🔵 NVIDIA A100 64GB | 1   | 1 × 1 × 1     | 1.6   | 1.4   | 0.8   | 0.8   | 0.7   | 0.2   |
| 🔵 NVIDIA A100 64GB | 2   | 1 × 1 × 2     | 3.2   | 2.7   | 1.6   | 1.6   | 1.3   | 0.5   |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 1 × 4     | 6.4   | 5.3   | 3.2   | 3.1   | 2.6   | 0.9   |
| 🔵 NVIDIA A100 64GB | 4   | 1 × 2 × 2     | 6.3   | 5.3   | 3.2   | 3.1   | 2.6   | 0.9   |
| 🔵 NVIDIA A100 64GB | 8   | 1 × 1 × 8     | 12.5  | 10.5  | 6.3   | 6.2   | 5.1   | 1.9   |
| 🔵 NVIDIA A100 64GB | 8   | 1 × 2 × 4     | 12.2  | 10.2  | 6.3   | 6.0   | 5.0   | 1.8   |
| 🔵 NVIDIA A100 64GB | 8   | 2 × 2 × 2     | 12.1  | 10.2  | 6.3   | 6.0   | 5.0   | 1.8   |
| 🔵 NVIDIA A100 64GB | 16  | 1 × 1 × 16    | 24.9  | 20.8  | 12.7  | 12.3  | 10.2  | 3.7   |
| 🔵 NVIDIA A100 64GB | 16  | 1 × 4 × 4     | 24.3  | 20.3  | 12.5  | 12.0  | 10.0  | 3.6   |
| 🔵 NVIDIA A100 64GB | 16  | 2 × 2 × 4     | 23.3  | 19.8  | 12.3  | 11.5  | 9.6   | 3.6   |
| 🔵 NVIDIA A100 64GB | 32  | 1 × 1 × 32    | 49.6  | 41.6  | 25.2  | 24.6  | 20.3  | 7.4   |
| 🔵 NVIDIA A100 64GB | 32  | 1 × 4 × 8     | 47.3  | 39.9  | 24.7  | 23.4  | 19.5  | 7.1   |
| 🔵 NVIDIA A100 64GB | 32  | 2 × 4 × 4     | 46.1  | 39.1  | 24.3  | 22.9  | 19.2  | 7.1   |
| 🔵 NVIDIA A100 64GB | 64  | 1 × 1 × 64    | 98.3  | 83.6  | 50.6  | 48.9  | 40.8  | 14.8  |
| 🔵 NVIDIA A100 64GB | 64  | 1 × 8 × 8     | 93.8  | 79.6  | 49.3  | 46.7  | 39.1  | 14.3  |
| 🔵 NVIDIA A100 64GB | 64  | 4 × 4 × 4     | 91.2  | 78.2  | 48.6  | 45.7  | 37.9  | 14.1  |
| 🔵 NVIDIA A100 64GB | 128 | 1 × 1 × 128   | 196.7 | 165.9 | 100.8 | 97.8  | 81.0  | 29.7  |
| 🔵 NVIDIA A100 64GB | 128 | 1 × 8 × 16    | 187.4 | 157.9 | 98.3  | 93.0  | 77.2  | 28.5  |
| 🔵 NVIDIA A100 64GB | 128 | 4 × 4 × 8     | 179.2 | 152.4 | 95.9  | 88.8  | 74.8  | 28.3  |
| 🔵 NVIDIA A100 64GB | 256 | 1 × 1 × 256   | 393.8 | 332.2 | 201.9 | 195.1 | 162.0 | 59.3  |
| 🔵 NVIDIA A100 64GB | 256 | 1 × 16 × 16   | 370.9 | 317.6 | 196.2 | 184.9 | 154.4 | 56.9  |
| 🔵 NVIDIA A100 64GB | 256 | 4 × 8 × 8     | 351.7 | 303.1 | 191.2 | 176.7 | 148.7 | 57.5  |
| 🔵 NVIDIA A100 64GB | 512 | 1 × 1 × 512   | 767.8 | 641.1 | 386.3 | 379.3 | 312.6 | 115.6 |
| 🔵 NVIDIA A100 64GB | 512 | 1 × 16 × 32   | 709.3 | 596.2 | 362.7 | 351.5 | 290.8 | 111.2 |
| 🔵 NVIDIA A100 64GB | 512 | 8 × 8 × 8     | 674.2 | 566.5 | 353.4 | 334.3 | 277.2 | 108.2 |
