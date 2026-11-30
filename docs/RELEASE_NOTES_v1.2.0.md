# LBFAST v1.2.0: Changes Since v1.1.2

This document summarizes the changes included in LBFAST `v1.2.0`, released on
30 November 2026, relative to the `v1.1.2` release (tag `v1.1.2`, commit `a8b23ab`).

## Release scope

LBFAST `v1.2.0` changes results, defaults and the restart format, hence the new minor version:

- the phase field at the walls follows the wetting law of ASTER-LB, the group's other lattice
  Boltzmann code; diffusion and sharpening are closed on the fluid-solid links by default in
  closed two-component domains with solids (new input `phase_link_closure`); the phase-mass
  correction is rebuilt and off by default (`llagrange = .false.`);
- the `SMAGORINSKI` closure is corrected;
- a restart continues the run exactly (restart format 2); `v1.1.2` restart files are refused by
  default;
- start-up fixes: runs with obstacles on a rank boundary no longer depend on the rank layout, no
  NaN inside thick obstacles, single-rank start-up errors stop every rank, and the CUDA device is
  the OpenACC device;
- the timers measure wall-clock time, GLUPS count the steps executed, the Taylor-Green energy is
  summed in real64;
- the unused `ELASTIC_FORCE` option is removed.

The upgrade notes at the end list what users of `v1.1.2` must change.

## Phase field at walls and phase-mass correction

Following ASTER-LB (documentation in [`PHASE_WALLS.md`](PHASE_WALLS.md)).

- **Non-periodic faces act on the phase field.** In `v1.1.2` the halo layer beyond a non-periodic
  face kept `isfluid = 1`: the wall nodes of the face saw opposite fluid links, their wall normal
  cancelled, and the contact-angle ghost of `wettab_r` was never written there, so the walls of
  the box kept the initial value of `phi` and `wettab_r` acted only at internal obstacles. The
  halo beyond a non-periodic wall face (`openbc = 0`) is now solid in every `INTERNAL_OBSTACLES`
  build (also single-component); faces with `openbc = 1` keep the fluid halo of `v1.1.2` and are
  unchanged. In two-component builds a start-up check stops the run if a face-wall node still has
  a degenerate normal or no fluid neighbour; rank 0 prints the number of wall nodes by class.
- **Face-wall wetting law.** On walls (`openbc = 0`), the wall nodes that belong to a single face
  get, before every stencil of every step, the wetting ghost of ASTER-LB (characteristic
  interpolation of `phi` at the contact angle, exact donor copy at 90 degrees), a ghost of the
  sharpening flux that closes the diffusive and sharpening wall flux, and the CSF interface-normal
  ghost. The wall-link terms of the diffusive and sharpening flux no longer depend on the wall
  value of `phi` (the wall `phi` still enters through `n` and `theta` at the fluid nodes and
  through the advection gradient); in the planar channel these terms conserve the total of `phi`
  to round-off (test with `sigma = 0`), and the contact angle is imposed.
  `45 < wettab_r < 135` is required wherever the closure acts (the run stops otherwise). The
  closure is qualified in the planar channel: exactly one non-periodic axis (x, y or z), walls on
  both of its faces, the other two axes periodic; it was tested at 60, 90 and 120 degrees, where
  the angles agree with ASTER-LB within 0.05 degrees after 2000 steps.
- **Not qualified:** boxes with two or three non-periodic axes, where the single-face wall nodes
  get the closure and the edge and corner nodes keep the gradient ghost of `v1.1.2` without flux
  closure, and internal obstacles (gradient ghost); a warning is printed at start-up. With the
  closure on the face walls their mass leak goes through the edge and corner links only (`1e-4`
  to `1.5e-3` of the mass per 1000 steps in the test boxes, against `1e-2` to `4e-2` when every
  wall had the gradient ghost); see [`PHASE_WALLS.md`](PHASE_WALLS.md).
- **Phase-mass correction rebuilt** (`llagrange`): the correction follows ASTER-LB's phase-mass
  projection: real64 sums, weight `max(0, phi (1 - phi))` on every fluid node, multiplier
  `lambda = (M_target - M)/sum(max(0, phi (1 - phi)))`, applied at the start of the step and followed by
  a halo exchange (in `v1.1.2` it was a uniform increment on the nodes with `0.5 < phi < 0.9`,
  applied after the interface geometry had been computed, and the corrected values did not reach
  the halo). The target is the sum of `phi` of the actual initial field, also after `lreadinit`
  (in `v1.1.2` it was the sum of the analytic field, before `lreadinit` replaced it). It acts at
  every contact angle, 90 degrees included (in `v1.1.2` only when `wettab_r` differed from `90`).
  It is a global correction at the scheduled steps (every `lagrange_every` steps, default 100;
  `llagrange` stays `.false.` by default): it restores the total of `phi` but does not act where
  the drift is produced, and with several drops it can move `phi` from one to another.
  `phase_mass.dat` reports the drift before every correction. For the imposed-volume benchmark
  with a single drop in a closed domain the recommended configuration is the link closure (the
  default there, see below) with `llagrange = .true.`.
- **`phase_mass.dat`:** written at step 0 and every `lagrange_every` steps also with the
  correction off; new column 9 = `lambda` (with the correction off, the multiplier that would be
  applied: the drift), columns 10-11 = minimum and maximum of `phi` over the fluid nodes. At a
  restart the file continues on the global step (see the restart section).
- **Smaller changes that can alter obstacle, edge and open-face results:** a ghost donor at
  local index 0 (a halo node, for instance an obstacle crossing a rank boundary) is now accepted
  by `PHI_int_boundary_kernel` (it was taken as "no donor" and the ghost was skipped); and
  `auxfields` and `locauxfields` start at zero, so the solid nodes that no kernel writes read 0
  instead of an undefined value.
- **No NaN inside thick obstacles:** the initial fill of `phi` on solid nodes divided by the
  weight of the fluid neighbours, 0/0 on a solid node that has none. Such nodes now start with
  `phi = 0`. No fluid stencil reads them, so fluid results are unchanged, but in `v1.1.2` the NaN
  reached the moments of the whole obstacle block (frames, dumps, restart files). A restart
  restores the stored values, so a file written before this fix keeps its NaN on those nodes.
- **Initial sphere next to a wall:** the minimum-image distance of the default sphere (and of
  `LAMBTEST`) is taken along the periodic axes only, so a drop on a wall no longer reappears at
  the opposite wall.
- **Initial wall ghosts on a rank boundary:** before the time loop, the contact-angle ghost of
  `phi` on the solid nodes next to the fluid (`PHI_int_boundary_kernel`) was computed before the
  first halo exchange of `phi`. A solid node whose fluid donor lies on the neighbour rank (an
  obstacle face on a rank boundary) therefore read its donor as 0 instead of its initial value,
  and the whole run then depended on the rank layout: on a 64x64x48 obstacle deck cut 1x1x2 at the
  top face of the block, `phi` of a solid node differed from the 1-rank run by up to 0.13 after 2
  steps. The halo of `phi` is now exchanged before this call (the order of ASTER-LB: halo, ghost,
  halo). One-rank runs change only where a donor is a periodic image (a solid node next to a
  periodic boundary of the box); the obstacle and wall decks of the qualification are unchanged
  on one rank.
- **Initial `phi` of the solid nodes on a rank boundary:** the initial fill of the solid nodes
  (the weighted mean of `phi` on their fluid neighbours) took only the neighbours inside the local
  sub-domain, so a solid node next to a rank boundary started with another value than on one
  rank. The ghosts of later steps keep a memory of it (the gradient ghost weights its correction
  with the previous value), and on the same deck the fields still differed from the 1-rank run by
  4.7e-5 (cut 2x1x1 through the block) and 5.1e-3 (cut 1x1x2) after 2 steps. The fill now runs in
  the integrator after the first halo exchange of `phi` and takes the fluid neighbours inside the
  global box, owned or in the halo; on one rank these are the neighbours it took before. It is
  skipped with `lreadinit`, whose files set every node.
- **Link closure of diffusion and sharpening at the solids, the default in closed domains**
  (input `phase_link_closure` of the `fluid` namelist). On the fluid nodes with a non-fluid node
  among their 26 D3Q27 neighbours (listed at start-up whatever `LATTICE` is), the diffusion and
  the sharpening of the phase update are written as D3Q27 link fluxes with zero flux on the
  fluid-solid links. This makes the diffusion and the sharpening conservative: their totals over
  the fluid nodes vanish to round-off on every wall geometry, edges, corners and obstacles
  included, so no `phi` crosses a solid through these two terms. The advection is unchanged and
  can still make the total of `phi` drift; `llagrange` (above) removes that drift globally. The
  wetting ghosts of `phi` and the CSF normal ghost are unchanged, and the other fluid nodes
  compute exactly as before.
  - `phase_link_closure = -1` (default): the link closure in two-component runs in a closed
    domain (`openbc = 0`) with at least one fluid node next to a solid (walls or obstacles); the
    previous closure otherwise, so runs with `openbc = 1` and domains without solids compute as
    before. `1` forces the link closure (with `openbc = 1` the links to the open-face planes keep
    the previous closure), `0` the previous closure (the ghosts of `v1.1.2` and of the face-wall
    law, bit for bit). Rank 0 prints the path and why it was chosen.
  - The link closure was the build option `PHASE_LINK_CLOSURE` (off by default) in `78d8d04`;
    the macro is gone, both paths are compiled in every two-component build, and the default in
    a closed domain with solids reproduces that option bit for bit.
  - **Results change** for two-component runs in a closed domain with walls or obstacles: set
    `phase_link_closure = 0` to keep the previous results.
  - Cost of the link closure (node list in tile order; one A30, FP64, node with no other job;
    256^3 deck with walls on x and z and a drop of radius 64; 7 runs of 200 steps per build,
    alternated; full step against the version before it, `f2eade7`):

    | solid geometry | fluid nodes listed | full step |
    |---|---|---|
    | 6^3 blocks every 16 nodes | 9.41 % | +3.02 % |
    | 5^3 blocks every 12 nodes | 14.83 % | +4.07 % |

    These figures hold for the geometries measured; the default in closed domains accepts this
    cost to remove the numerical diffusive and sharpening flux through the solids. The build
    without the link-closure code (`87c5d3e` with the macro off) was within 0.03 % of `f2eade7`.
  - On the 256^3 wall benchmark in FP64 on one A30 (job 1370773), the measured step-time
    difference was 0.006 % with link closure enabled (95 % CI: -0.035 % to +0.048 %) and 0.029 %
    with the previous closure in the build without `CSF` (95 % CI: +0.003 % to +0.055 %), relative
    to the corresponding builds of `78d8d04`. GPU memory usage matched those builds in the tested
    configurations.
  - The path in use is recorded in the restart file (build bit 15): an exact restart across a
    switch of the path is refused in both directions, with a line that names the value of
    `phase_link_closure` the file needs. A checkpoint written by an earlier version (previous
    closure) of a closed-domain run with solids therefore continues exactly only with
    `phase_link_closure = 0`.
  - With the link closure the theta closure ghost of the face walls is not written (a separate
    kernel writes the n ghost alone) and the `INTERFACE_INCOMP` source reads the link-closed
    terms. Builds without `CSF` keep the ghost-closed Laplacian for the Jacqmin chemical potential
    in the separate array `lapmu`, which covers the sub-domain only on the link-closure path.
  - See [`PHASE_WALLS.md`](PHASE_WALLS.md), section 3b.

## Exact restart (format 2)

Documentation in [`RESTART.md`](RESTART.md).

- **A restart continues the run exactly.** In `v1.1.2` the restart file held the buffer of the
  step before the one the run had reached (and, without `FUSED_MOMENTS`, moments that already
  carried the force update of the next step), the moments rounded to 4-byte reals, no
  previous-step velocity, no wall ghosts of `phi`, and no step counter. The new file holds the
  newest state in the storage kind (4-byte reals with `STRPRC = 2`), the parts of the other
  buffers that the next steps read, the phase-mass target and the global step: a split run is
  bit-identical to the uninterrupted run on the same build, input and process grid. Verified on
  one node with A30 GPUs, 1 and 2 ranks, on instrumented test copies (state of both buffers,
  loaded state against written state, every `.dat` file, frames, restart file) and on plain
  builds of the unchanged sources (restart file, every `.dat` file and frames byte for byte), for
  Taylor-Green, Lamb, Laplace, forced Poiseuille and a two-layer channel with walls, an obstacle
  and the phase-mass correction, in 8-, 4- and 2-byte storage ([`RESTART.md`](RESTART.md),
  section 7); `capillary_wave.dat` restarts its rate at 0.
- **Global step.** The step counter, the output frames, the benchmark `.dat` files and
  `phase_mass.dat` continue after a restart; every schedule runs on the global step. `nsteps`
  still counts the steps of the current run.
- **Self-describing, checked file.** A trailer records the counters, the kinds, the grid, the
  build options, the lattice, the periodicity, the open faces, the Lagrange settings, the solid
  mask (one bit per node) and the physical parameters read in the time step. A file that does not
  match the build and the input is refused before anything in the run directory changes, unless
  `lrestart_exact = .false.` (a declared warm start). Malformed files are always refused.
- **Safe writing.** The file is written to `output/restart.raw.tmp`, checked and renamed; a failed
  write stops the run and keeps the previous file. Every MPI-IO and Fortran I/O call is checked,
  byte offsets are 64-bit (the 32-bit trailer offset of `v1.1.2` wrapped from `304^3` on: at
  `384^3` the counters were written inside the velocity array), and the file no longer depends on
  the number of ranks (with 8-byte `db` the `v1.1.2` parallel writer left a hole and rank 1 read
  frame counters 0), except for the solid mask, which is written one byte per node instead of one
  bit when `lx/proc_x` is not a multiple of 8 (tiles narrower than 8 along x). `output/` is
  created whenever a restart file is written (`v1.1.2` crashed without `lraw`).
- **Diagnostic files after a restart.** They are appended, and first cut after their last row at
  or before the restart step, so rows written by a run that stopped before its next restart file
  are not duplicated when the same file is restarted again.
- **Errors stop every rank.** Restart refusals and I/O errors end through `MPI_Abort` with exit
  status 2, also in serial builds.
- **Benchmark comparisons after a time-limit exit.** `taylorgreen_theory.dat` and the rows read
  from `lamb.dat` end at the step reached (they followed the requested `nsteps`), and the profiles
  of `plot_poiseuille.dat` and `plot_twopoiseuille.dat` are taken from the newest buffer (after a
  time-limit exit at an odd number of steps they showed the step before). `time.dat` is created
  when the timings are written, at the end of the run.

## Smagorinsky closure (`SMAGORINSKI` builds)

- **Corrected closure.** Up to `v1.1.2` the closure in the four fused kernels and in the wall
  kernel applied one third of the molecular viscosity (`visc1/3`, or one third of the local
  two-component viscosity) and a wrong eddy term: its bracket was the root of the strain relation
  written with `tau - 1/2` in place of `tau`, it divided the velocity moments by the density, and
  it used a single-precision literal. The closure is now the generalized-Newtonian closure of
  ASTER-LB applied to the Smagorinsky law `nu_eff = nu + (C_s Delta)^2 |S|`: the strain rate comes
  from the force-shifted non-equilibrium moment, `|S|` is the positive root of
  `|S| (cs^2/2 + nu + (C_s Delta)^2 |S|) = Q` in closed form, and `tau = nu_eff/cs^2 + 1/2`
  (README, "Configuration Macros"). `(C_s Delta)^2 = 0.053` (`C_s = 0.23`, no wall damping) is the
  constant `smago_c2` in `vars_module.f90`; rank 0 prints it at start-up.
- **Checks.** Taylor-Green decay with `U0 = 0.04`: the measured ratio of effective to molecular
  viscosity is 1.002688 on the four fused kernels (predicted 1.0027; the old closure gave 0.338);
  with `smago_c2 = 0` and in the laminar limit the closure gives the Newtonian `tau` bit for bit;
  forced Poiseuille flow through the wall kernel is within 1.2 % of the continuum solution; single
  precision, MPI and a two-layer channel were also run.
- **Admission.** Runs with `openbc = 1` stop at start-up (as in ASTER-LB, the open faces would be
  rebuilt with the molecular relaxation rate); with `DENSRATIO` only `rho_r = rho_b` is admitted.
- The constant is recorded in the restart file: an exact restart with another constant is
  refused.
- **Results of `SMAGORINSKI` builds change.** Builds without `SMAGORINSKI` are unchanged by this
  item.

## Errors and GPU selection with MPI

- **Errors of a single rank at start-up stop every rank.** `dostop` is collective; when
  `cudaSetDevice` failed on one rank, or a rank saw no GPU, that rank waited in `dostop` while the
  others went on, and the job hung. These paths now call `doerror`, which ends every rank through
  `MPI_Abort`, with a message that names the failing rank.
- **`doerror` exits with its error code** also in serial builds (it exited with 0).
- **The CUDA device is the OpenACC device**, `mod(node_rank, ndev)`, the rule stated in the
  `v1.0.2` release notes. `setup_mpi` overwrote it with the node-local rank, so with one GPU
  visible per rank (per-task binding), or with more ranks than GPUs, rank 1 asked for device 1 and
  failed. One rank per GPU with every GPU visible, the configuration of the tests and benchmarks,
  selects the same device as before.

## Timers

- **Wall-clock time in every build.** The timers read `SYSTEM_CLOCK` with 64-bit counts and keep
  every time in double precision, independent of `PRC`. With nvfortran the old `CPU_TIME` already
  returned elapsed time, so GLUPS, `time.dat`, `TOTAL TIME` and `time_limit` do not change beyond
  run-to-run scatter in `PRC 8` builds; with a standard `CPU_TIME` (gfortran) the old timers
  measured processor time. In `PRC 4` builds the minimum, maximum and standard deviation of
  `time.dat` change on purpose: the clock readings were absolute binary32 values (an interval was
  quantised to 3.9 ms after 9 hours) and the sum of squares was accumulated in binary32.
- The `WALLCLOCK` build option and the CUDA-event timer branches are removed (they did not
  compile).
- The memory banner prints both values in MiB as labelled: the first value (peak resident set
  size summed over the ranks) was in GiB and is now 1024 times the number printed before.

## Removed: `ELASTIC_FORCE`

`ELASTIC_FORCE`, a leftover of an early viscoelastic experiment, is removed: no input set its
parameters, no test covered it, `defines.h` had no switch for it, and its predictor added the
body force on z a second time. Every removed block was a plain `#if` without `#else`; the
preprocessed sources of every other configuration are unchanged.

## Throughput

- **GLUPS from the steps actually executed and from the slowest rank.** `glups:` was
  `lx*ly*lz*nsteps` over the time loop of rank 0. It is now `lx*ly*lz*(step - step0)` over the
  maximum, across the ranks, of the local duration of the time loop. The count is right after an
  early `time_limit` exit, with an odd `nsteps` (the loop runs one more step) and after a restart.
  Two new log lines give the steps executed and the minimum and maximum loop time over the ranks;
  `time elapsed:` is now that maximum. With NVML, the energy per step uses the same step count.
  For a single rank, an even `nsteps` and no early exit, the value is unchanged.

## Taylor-Green energy diagnostic in real64

- **`taylorgreen.dat` no longer depends on the compute precision.** The kinetic energy of the
  Taylor-Green diagnostic, `E0` and `E(t)`, was summed in the compute kind `db`, so in binary32
  in `PRC 4` builds. On the `128^3` deck that sum was low by about `1.4e-3` and drifted by
  `1e-3` over the fit window, enough to move the viscosity ratio of the Smagorinsky test from
  `1.002688` to `1.002462`. The sum is now real64 in every build: each velocity component of
  the output array is converted to real64 before it is squared, the sum is accumulated in real64
  and reduced over the ranks in real64, and `E/E0` and `log(E/E0)` stay real64 up to the write.
  The file format is unchanged. `PRC 8` builds write the same numbers as before; `PRC 4` builds
  now give the energy of their own (binary32) fields to the printed digits. The simulated fields
  do not change in any build.

## Upgrade notes

- **Restart files of `v1.1.2` are refused by default.** They carry no identity, no step and no
  previous-step state. With `lrestart_exact = .false.` they are read once as a declared migration
  (the step counter restarts at 0; the next file written is format 2). `v1.1.2` cannot read the
  new files.
- A restart now refuses a changed physical parameter (`visc1`, `fx`, `fy`, `fz`, and where the
  build uses them `visc2`, `tau_diff`, `sigma`, `width`, `rho_r`, `rho_b` and the `REPULSIVE_FLUX`
  and `MONOD` parameters), other build options or kinds, another geometry, periodicity, open-face
  setting, `llagrange` or `lagrange_every`. Set `lrestart_exact = .false.` to continue anyway.
- The diagnostic files are appended at a restart (they were overwritten), with no row at the
  restart step; frame numbers continue.
- The restart file is larger: 8-byte reals with 8-byte storage, plus the previous-step velocity
  with `DENSRATIO` (three arrays) and the other `phi` buffer with walls (one array).
- **`llagrange` now defaults to `.false.`** (it was `.true.`). In `v1.1.2` the default `.true.`
  had an effect only with `wettab_r` different from `90`, because the correction was skipped at
  `90`. A deck that omits `llagrange` and relies on the correction must now set
  `llagrange = .true.`; a deck that omits it with `wettab_r = 90` behaves as in `v1.1.2` (no
  correction). The reference decks were checked: no input of the repository root or of
  `tests/inputs` sets `wettab_r` different from `90` (the `wettab_r = 0.85` lines are commented
  out), so none of them relied on the correction, and only `twopoiseuille.inp` sets
  `llagrange = .true.`, explicitly. Since the correction now acts at every angle,
  `twopoiseuille.inp` is corrected every 100 steps at 90 degrees: after 500 steps `phi` differs
  from `v1.1.2` by `8.5e-9`; the benchmark profile is unchanged.
- With `INTERNAL_OBSTACLES` and two components, a box whose non-periodic faces are walls
  (`openbc = 0`, one, two or three non-periodic axes) with `wettab_r` outside `(45, 135)` now
  stops at start-up; runs without wall faces (obstacles only) accept every angle, as before.
- Two-component runs with non-periodic faces change their results: the walls now impose
  `wettab_r` (they did not in `v1.1.2`). Runs at 90 degrees in a planar channel differ from
  `v1.1.2` only at round-off level when `phi` is uniform next to the walls.
- `llagrange = .true.` with half-precision storage (`MIXEDPRC`, `STRPRC 2`) now stops at start-up
  (before, only a compile-time `#warning` existed); without the correction such a build runs.
- Scripts that read `phase_mass.dat` must accept eleven columns (eight in `v1.1.2`). At a
  restart the rows continue on the global step, with no marker line and no repeated step.
- **Two-component runs in a closed domain (`openbc = 0`) with walls or obstacles change their
  results** with the default `phase_link_closure = -1` (link closure); set
  `phase_link_closure = 0` to keep the previous closure. Runs with `openbc = 1` and runs without
  solids keep the previous closure by default.
- **`SMAGORINSKI` builds change their results** (corrected closure); with `SMAGORINSKI`, runs with
  `openbc = 1`, and runs with `DENSRATIO` and `rho_r` different from `rho_b`, stop at start-up.
- `ELASTIC_FORCE` and `WALLCLOCK` no longer exist: defining them has no effect.
- Log changes: two new lines give the steps executed and the minimum and maximum loop time over
  the ranks; `time elapsed:` is the maximum loop time over the ranks; the first value of the
  memory banner is in MiB (it was in GiB).
- With one GPU visible per rank (per-task GPU binding), the runs now start; with
  every GPU visible to every rank, the device of each rank is unchanged.

## Verification

Run on the release commit, each tree built from a `git archive` in node-local scratch, on one
node with NVIDIA A30 GPUs (one rank per GPU), NVIDIA HPC SDK 24.3, `GPUCC=80`:

| Check | Result |
|---|---|
| Smoke suite | `6 passed, 0 failed`, including `build_systems` and the restart-split checks |
| Rank-layout regression with an obstacle (`tests/run_obstacle_decomposition.py`) | `PASS`: `2x1x1` and `1x1x2` against one rank, restart arrays and solid mask byte-identical |
| Complete suite, 1 rank | `5 passed, 0 failed` |
| Complete suite, 2 ranks (`1x1x2`; `1x2x1` for the capillary wave) | `5 passed, 0 failed` |
| Complete suite, 4 ranks (`1x1x4`; `2x2x1` for the capillary wave, `1x2x2` for the Lamb oscillation) | `5 passed, 0 failed` |
| Complete suite of `v1.1.2`, 1 rank, same node | metrics identical to `v1.2.0` at all written digits |
| `compile.sh` executable matrix | 24 of 24 executables built, no errors |
| `compile_cmake.sh` executable matrix | 24 of 24 executables built, no errors |
| `defines.h` | restored to the documented default after every suite |

The five cases of the complete suite (static Laplace, capillary wave, Lamb oscillation,
Taylor-Green, forced Poiseuille) use no phase-field walls, no obstacles and no `SMAGORINSKI`, so
their metrics do not change; at two and four ranks the Taylor-Green metric differs from one rank
in the eleventh significant digit (order of the global sums), the other four are identical. The changes
of results described above were verified during development on their own decks: see the
verification sections of [`PHASE_WALLS.md`](PHASE_WALLS.md) and [`RESTART.md`](RESTART.md)
(section 7), and the `SMAGORINSKI` checks listed above. Not covered by this release: runs on more
than one node, more than four ranks, GPUs other than the A30, and compilers other than nvfortran
24.3.

## Release checklist

Before publishing the `v1.2.0` tag:

- run the smoke suite from a clean build;
- run the complete suite on at least one supported NVIDIA GPU, at one and at two ranks;
- run the rank-layout regression with an obstacle (`tests/run_obstacle_decomposition.py`);
- build the `compile.sh` and `compile_cmake.sh` executable matrices;
- confirm that `defines.h` is restored to the documented default;
- confirm that this document matches the final release commit;
- create the `v1.2.0` tag from the validated `main` commit;
- archive the release and record its DOI.
