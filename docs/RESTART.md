# Restart File and Exact Continuation

This document describes the restart file of LBFAST (`output/restart.raw`, format version 2), what
a restart restores, which checks decide whether a continuation is exact, what happens with files
written by `v1.1.2`, and which builds and options have been qualified. The design follows the
checkpoint of ASTER-LB, the group's other lattice Boltzmann code (main `b100bd63`, `v0.23.0`),
adapted to a plain binary file written with MPI-IO or Fortran stream I/O.

## 1. Use

| input (`simulation` namelist) | meaning |
|---|---|
| `lwriterestart = .true.` | write `output/restart.raw` at the end of the run. A run stopped by `time_limit` always writes it. |
| `lrestart = .true.` | start from `output/restart.raw` in the run directory. |
| `lrestart_exact` | default `.true.`: a restart that the checks of section 4 cannot prove exact is refused before anything in the run directory is created or changed. `.false.` continues it as a declared warm start: one `RESTART NOT EXACT` line per accepted difference, then a warning. Structural errors of the file are always fatal. |
| `lrestart_full` | default `.false.`; `.true.` writes both buffers of every field whole (a validation aid; up to twice the file). |

`nsteps` counts the steps of the current run. The step counter is global: a run that restarts from
a file written at step `S` continues with steps `S+1, S+2, ...`, and every schedule (`stamp`,
`stamp2D`, `stamp_term`, `lagrange_every`, `every_time_check`) runs on the global step, as in the
uninterrupted run. An odd `nsteps` still runs one more step (the time loop advances two steps per
iteration). Frame numbers continue, and the diagnostic files `taylorgreen.dat`, `lamb.dat`,
`laplace.dat`, `capillary_wave.dat` and `phase_mass.dat` are appended without a row at the loaded
step. Before a file continues, it is cut after its last row of a step at or before the loaded
step: this removes the rows that a run which started from the same restart file wrote past it
before it stopped without writing a new one (they would otherwise appear twice), an incomplete
last line, and the summary block that the Laplace comparison writes at the end of `laplace.dat`.
The cut is written to a temporary file that is renamed onto the file, so a failure (a warning:
the files are diagnostics) leaves the file as it was. The benchmark comparisons at the end of the
run (`taylorgreen_theory.dat`, the viscosity fit, `lamb_theory.dat`) use the whole global history.
The benchmark references (initial kinetic energy, Laplace and Lamb initial values, capillary-wave
mass) are recomputed from the initial condition, as in the first run; the first capillary-wave
rate after a restart is written as 0. They are not stored in the file: the build that continues
computes them on the host (section 2, "State and diagnostics across host compilers").

A typical sequence:

```text
run 1:  nsteps = 10000, lwriterestart = .true.            -> output/restart.raw (step 10000)
run 2:  nsteps = 10000, lrestart = .true., lwriterestart = .true.   -> continues to step 20000
```

**A restart is not `lreadinit`.** `lrestart` continues a run exactly: the file holds every array
the next steps read (both buffers where needed), the step counter, the frame counters, the
phase-mass target and the parameters it checks. `lreadinit` (README, "Initial Conditions") starts
a new run from macroscopic RAW fields: `p*`, the velocity and `phi` are read, the second-order
moments are set to the equilibrium `u_a u_b` of the velocity read in both buffers (O10-B,
2026-12), and everything else starts as a fresh run (no non-equilibrium stress, no half-force
terms, no wall ghosts, no phase-mass target, step 0). A run started by `lreadinit` from the frames
of another run therefore does not continue it bit for bit (a `vel` frame after step 0 holds
`u + F/(2 rho)`); use `lrestart` for that.

The restart file is replaced atomically: it is written to `output/restart.raw.tmp`, its size is
checked, and the temporary file is renamed onto `output/restart.raw` (libc `rename`). A failed
write stops the run and leaves the previous `restart.raw` untouched; the temporary file is left in
place and the next restart prints a warning. Only `output/restart.raw` is ever read.

## 2. Exactness

"Exact" means that the restarted run performs the same arithmetic as the uninterrupted run from
the first step on: on the same build, the same input and the same process grid, the fields, the
frames, the diagnostic files and the final restart file of a split run (`n1` steps, then `n2`) are
bit-identical to those of one run of `n1 + n2` steps whenever two uninterrupted runs are. This holds
in every precision (with `STRPRC = 2` the file stores 4-byte reals, a lossless widening), with or
without `FUSED_MOMENTS`, `DENSRATIO`, walls, internal obstacles and the phase-mass correction. The
one exception among the diagnostic files is `capillary_wave.dat`: its first rate after a restart
is 0 (the rate is a difference with the previous sample, which the restart does not keep).

Across process grids the stored state, the phase-mass target and the counters are copied exactly;
the continuation then differs from the uninterrupted run only where the run itself depends on the
layout: the global sums of the phase-mass correction, and the initial kinetic energy of the
Taylor-Green diagnostic (a mean of per-rank means). Cases without a global reduction in their
dynamics (Taylor-Green, Lamb drop, Poiseuille) continue bit-identically on another grid as well.

The GPU backend of the fused collide-and-stream kernel is part of the identity of the file (build
bits 16-19, and bit 20 for HIP, section 3): `LBFAST_BACKEND=cuda_fortran` (the default), `cuda_cpp`
and `hip_cpp` ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md)) perform the same operations, rounded
differently, so a continuation across two backends, or across the two platforms of `hip_cpp`, is
refused (X4c) and is a warm start with `lrestart_exact = .false.`. No pair of backends is proven
bitwise equivalent so far; a pair would be admitted only with the evidence that qualified
`cuda_cpp` (split runs across the pair byte-identical in both directions). The file records the backend, not the compiler or its options: a
build of the same backend made with another compiler, another compiler version or other
floating-point options (for example the verification builds of `CUDA_CPP_BACKEND.md`, with
`nvc++` or without fused multiply-add) is not told apart, and its continuation is exact only if
its arithmetic is the same.

**Across code versions.** "Exact", in the checks of section 4 and in the line printed at load,
means that the file and the reading build agree on every recorded item: format, kinds, build
bits, lattice, boundary topology, geometry, schedules and physical parameters. A bit-identical
continuation also needs the reading code to perform the same arithmetic as the writer, and the
file does not record the code version. A version that changes a numerical operator without
changing a recorded item reads the files of the earlier version as exact and continues them with
its own arithmetic: the format is compatible, but the continuation is not the trajectory of the
earlier version bit for bit. The link-difference Laplacian of the phase field
([`FUSED_KERNELS.md`](FUSED_KERNELS.md)) is such a change for every two-component run. The
split runs of section 7 compare continuations within one version. One change of this kind is recorded: revision
2 of the ABC forcing of `MULTIHIT` (2026-12-31) changes the field at rounding level, and its files carry the
fingerprint of the field (scalar id 61), so a file of revision 1 is not continued as exact (X17, below).

**State and diagnostics across host compilers.** A continuation has two parts, and they do not
have to agree. The first is the dynamic state: the moments of both buffers, `phi`, the mask and
the counters, which the file holds. The second is the diagnostics that the host derives from that
state.

With `LBFAST_BACKEND=cuda_cpp`, the Fortran host code can be compiled by nvfortran or by gfortran
and linked with the same backend objects ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), "Build
without CUDA Fortran"). The GPU arithmetic is then the same. A file written by one build is
continued by the other with the dynamic state bit-identical to the uninterrupted run of the
writer, in both directions (section 7), with `MULTIHIT` since revision 2 of its ABC forcing (the contract below).

The benchmark references that a restart recomputes (section 1) are not in the file. The
continuing build computes them on the host from the analytic initial condition, with its own math
library. For Taylor-Green, the reference energy `Ekin0` comes from an initial state computed with
single-precision `sin` and `cos`, and NVHPC and glibc round some of these values differently by
one ulp. After a continuation across the two compilers, the energy E is the same, because it is
computed from the same state. The normalized columns of `taylorgreen.dat`, E/E0 and log(E/E0),
are scaled by a constant factor; in the tests it differed from 1 by 9.4e-8 on `64^3` and by
9.8e-8 on `64x64x128`. This is the same mechanism as across process grids above, where `Ekin0`
depends on the layout.

The contract is therefore:

- the dynamic state continues bit for bit across host compilers, `MULTIHIT` included. The ABC field of
  `MULTIHIT` is not in the file: each build computes it at start-up on the host. Since revision 2 of the
  forcing (2026-12-31, `abc_field_module.f90`) it is computed without the math library of the host
  compiler, from integer phases and IEEE additions and multiplications in a fixed order, and the qualified
  host toolchains give the same bits: nvfortran 24.3 and gfortran 12.2.1 from `-O0` to `-Ofast`, with and
  without fused multiply-add (Medooza), and GNU Fortran 14.3.0 of `PrgEnv-gnu` (LUMI;
  `tests/abc_field_check.sh`). Other host compilers are not qualified: flang-classic (`PrgEnv-amd`) removes,
  from `-O1` on, the test that turns `-0` into `+0` and leaves `-0` where the others give `+0` (equal values,
  another fingerprint: X17 refuses exact restarts between its builds and the others), and Cray Fortran 19
  gave the same bits in the 18 cases compared, but no solver was built with either. The file records the
  fingerprint of the field (scalar id 61), and a continuation whose field differs from the writer's is
  not exact (X17). Two limits: values of the field below the normal range (inputs near the underflow
  threshold) depend on the flush-to-zero setting of the host build (nvfortran flushes by default,
  gfortran does not), and their fingerprints differ, so X17 refuses such a continuation; and a
  fingerprint is not free of collisions (two different fields share the 52-bit value with a
  probability of about 2**-52 for differences not chosen to collide). Revision 1 (up to `955c3c8`)
  computed the field with the `sin` and `cos` of each run time, which round some values differently:
  in FP64 a continuation across the two host compilers differed from the writer's at rounding level
  from the first step, and no check saw it ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), "Results
  across host compilers"). Its files have no fingerprint: revision 2 refuses them as exact (X17) and
  continues them as declared warm starts;
- the normalized Taylor-Green diagnostic is reproduced bit for bit only when the continuing build
  computes the initial condition with the same host math library as the writer, in practice the
  same compiler and run time. Otherwise it is reproduced to the relative difference of `Ekin0`.

The file records neither the compiler nor `Ekin0`, so no check or message tells the two cases
apart for the diagnostic. This was a deliberate choice. For the ABC field, the one quantity computed on the
host that enters the dynamics after a restart, the file records its fingerprint instead (scalar id 61).

What the file holds, and why the rest is not needed:

| quantity | in the file | why the continuation is exact |
|---|---|---|
| newest moments, 10 components | arrays 101-110 | the state |
| newest `phi` | array 301 (`TWOCOMPONENT`) | the state |
| previous-step velocity (other buffer, components 2-4) | arrays 202-204 without `FUSED_MOMENTS` and with `DENSRATIO` | read by the viscous predictor of `moments_LB_kernel` at the same node |
| other `phi` buffer, whole | array 401 with `TWOCOMPONENT` and `INTERNAL_OBSTACLES` | the ghost of `phi` on obstacle nodes depends on the ghost it overwrites (memory), and each buffer's ghosts are read two steps later |
| phase-mass target and BCPHIFLUX inflow | scalars 1, 2 (`TWOCOMPONENT` and `INTERNAL_OBSTACLES`) | a recomputed sum would depend on the layout and on the input; the stored target is authority, never recomputed |
| global step, frame counters | trailer | every schedule |
| other components of the other buffers | no (copies of the newest buffer) | overwritten before they are read |
| halos | no | rebuilt by the exchanges before the first read |
| forces | no | zero at the nodes no kernel writes (the whole array is set to zero once, at allocation); at fluid nodes recomputed in every step before they are read |
| interface geometry, sums | no | recomputed in every step before they are read |

No kernel uses the step number, so a continuation from a step of either parity runs the same
arithmetic. The pre-loop boundary call on `phi` is skipped at a restart: the wall ghosts are part
of the stored state.

## 3. File format (version 2)

All integers are 4-byte two's complement and all reals IEEE 754, in the native (little-endian)
byte order. Everything is global: the bytes depend on the state, the grid, the build and the
input, not on the number of ranks or the process grid, so a 1-rank and an N-rank writer of the
same state produce identical files. One exception: when the local size `nx = lx/proc_x` is not a
multiple of 8 (possible only with tiles narrower than 8 along x), the solid mask is written one
byte per node (`mask_kind = 2`, below) instead of one bit, so the file then depends on the
process grid; every grid reads either kind.

```text
[0, D0)   NARR arrays of lx*ly*lz reals of RB = max(strdb, 4) bytes
[D0, D)   packed solid mask
[D, S)    trailer of T bytes; the last 8 bytes are (T, magic)
```

**Arrays.** Array `a` (1-based position in the directory) occupies bytes `[(a-1)*N*RB, a*N*RB)`,
`N = lx*ly*lz`; node `(gi,gj,gk)` is at offset `((gk-1)*ly*lx + (gj-1)*lx + (gi-1))*RB` inside it
(Fortran order, x fastest). Interior nodes, solid nodes included, no halos. Array id =
`100*role + component`: role 1 newest moments, 2 other moments, 3 newest `phi`, 4 other `phi`;
moment components as stored in LBFAST (1 `p*`, 2 `u`, 3 `v`, 4 `w`, 5 `pxx`, 6 `pyy`, 7 `pzz`,
8 `pxy`, 9 `pxz`, 10 `pyz`). Writer order: `101,102,103,104,105,108,109,106,110,107` (the order of
`v1.1.2`), `301`, `202,203,204`, with `lrestart_full` `201,205,208,209,206,210,207`, then `401`.

**Solid mask.** `mask_kind = 1`: one bit per node, bit `mod(gi-1,8)` (least significant first) of
byte `(gi-1)/8` of the line `(gj,gk)`, lines of `ceil(lx/8)` bytes in global order, 1 = interior
node with `isfluid = 0`; `Mb = ly*lz*ceil(lx/8)` bytes. `mask_kind = 2` (written when the local
size `nx` is not a multiple of 8, so that no byte is shared by two ranks): one byte per node, 0 or
1. The mask costs `N/8` bytes, 0.3 % of a ten-array file of 4-byte reals.

**Trailer, fixed part** (byte offsets from `D`): 0 `iframe`, 4 `iframe2D`, 8 `step` (global
step of the state), 12 `version` (2), 16 `T`, 20 `RB`, 24-32 `lx ly lz`, 36 `NARR`, 40 `NSCAL`,
44 build bits, 48 `LATTICE`, 52 `strdb`, 56 `db`, 60 `pbc_x + 2 pbc_y + 4 pbc_z`, 64 `openbc`
(with `INTERNAL_OBSTACLES`, else 0), 68-88 `openbc_type_x(1:2)`, `_y`, `_z` (with
`INTERNAL_OBSTACLES` and `openbc = 1`, else 0), 92 `llagrange` and 96 `lagrange_every` (with
`TWOCOMPONENT` and `INTERNAL_OBSTACLES`, else 0), 100 `mask_kind`. Then the array directory
(`NARR` ids, one 0 word when `NARR` is odd), `NSCAL` scalar records of 16 bytes (int32 id, int32
0, real64 value, ascending ids) and the tail (`T`, magic `1397899852`, the bytes `LBRS`).
`T = 104 + 4*(NARR + mod(NARR,2)) + 16*NSCAL + 8`.

**Build bits:** 0 `TWOCOMPONENT`, 1 `DENSRATIO`, 2 `CSF`, 3 `INTERNAL_OBSTACLES`,
4 `FUSED_MOMENTS`, 5 `BOUNCE_BACK`, 6 `SMAGORINSKI`, 7 `REPULSIVE_FLUX`, 8 `MONOD`, 9 `MULTIHIT`,
10 `BCPHIFLUX`, 11 `HIGHORDER`, 12 `BUOYANCY_FORCING`, 13 `IMPOSED_PRESSURE_GRADIENT`,
14 `WETTABILITY`, 15 the closure of diffusion and sharpening at the solids in use (two-component
runs: set on the link-closure path, clear on the previous-closure path; the input
`phase_link_closure`, resolved at start-up, docs/PHASE_WALLS.md section 3b). Bit 15 is a run
setting, not a build option: a switch of the path is refused in both directions with its own line,
`phase closure path at the solids (1 link closure, 0 previous closure): file A, this run B; set
phase_link_closure = A in the fluid namelist to continue exactly`. Files written up to `78d8d04`
have the bit set only when their build had the `PHASE_LINK_CLOSURE` macro (then the link closure,
by construction), so they keep their meaning: a file of an earlier version continues exactly
with `phase_link_closure = 0`. Bits 16-19 hold the code of the GPU backend of the fused kernel
(decision H1, 2026-12-09), an integer 0-15: 0 `cuda_fortran`, 1 `cuda_cpp`, 2 `hip_cpp`; 3 OpenCL,
4 SYCL and 5 CPU C++ are named for future backends, 6-15 are unassigned. Until 2026-12-09 bit 16 alone
recorded the backend (set with `cuda_cpp`, clear with `cuda_fortran`) and bits 17-31 were 0 in every
file, so codes 0 and 1 are exactly the bits of every earlier file: no file changes meaning, files
of the default build and of every version before the C++ backend continue exactly with the
default build, files of `cuda_cpp` with `cuda_cpp`. Bit 20, with code 2 only, is the platform of
`hip_cpp`: 0 AMD, 1 NVIDIA (`LBFAST_HIP_PLATFORM=nvidia`, a verification build); with another code
it is a reserved bit like 21-23. Bit 24 (since 2026-12-18, EXPERIMENTAL like the kernel) is the numerical revision
of the high-order kernel of the C++ backends: a `HIGHORDER` build of `cuda_cpp` or `hip_cpp` (either
platform) sets it, every other build leaves it clear (section 6). Bits 25-30 are unassigned; bit 31 is
never written. A switch of the backend, or of the platform of `hip_cpp`, is
refused in both directions with its own line, `GPU backend of the fused kernel: file A, this build
B; ...` (X4c), where A and B name the code (`cuda_fortran (code 0)`, `cuda_cpp (code 1)`,
`hip_cpp on AMD (code 2, platform bit 0)`, `hip_cpp on NVIDIA (code 2, platform bit 1)`, a named
code without a backend in this version, or `unknown backend code N`). A reader written before
2026-12-09 knows bit 16 only: it reports a file of `hip_cpp` with X4 (`build bit 17`, and `build
bit 20` on NVIDIA), so it refuses the exact continuation and continues it as a warm start with
`lrestart_exact = .false.`; a reader of `cuda_cpp` before 2026-12-09 also prints X4c naming the
file `cuda_fortran` (bit 16 clear), a wrong name in a refusal, never an exact continuation. Not build bits: the compiler and its options (section 2); the case macros
(`TAYLORGREEN`, `LAMBTEST`, `LAPLACE`,
`CAPILLARYWAVE`, `POISEUILLE`, `TWOPOISEUILLE`), which reach only the initial condition and the
output; `INTERFACE_INCOMP` (follows `DENSRATIO`); `KARMANN` (geometry, covered by the mask);
`GPUTILEX/Y/Z` (they change the reduction order of the phase-mass sums, a layout question like the
rank count); `ACCNOKERNELS` and `ASYNCMPI` (same per-node arithmetic).

**Scalar ids** (real64, the exact widening of the variable; read back in the kind of the receiving
variable):

| id | value | written when |
|---|---|---|
| 1 | `global_phi_sum_ini`, the phase-mass target | `TWOCOMPONENT` and `INTERNAL_OBSTACLES` |
| 2 | `global_phi_change`, the BCPHIFLUX inflow since the start | same |
| 3 | `wettab_r` | same |
| 4 | `smago_c2`, the Smagorinsky constant `(C_s Delta)^2` (a compile-time parameter, `vars_module.f90`) | `SMAGORINSKI` |
| 5 | number of solid interior nodes | always |
| 11-34 | open-boundary values: `10 + 4*(f-1) + q`, face `f` = x-, x+, y-, y+, z-, z+, `q` = 1 pressure, 2-4 `u v w` | `INTERNAL_OBSTACLES` and `openbc = 1` |
| 41-44 | `visc1`, `fx`, `fy`, `fz` | always |
| 45-48 | `visc2`, `tau_diff`, `sigma`, `width` | `TWOCOMPONENT` |
| 49-50 | `rho_r`, `rho_b` | `DENSRATIO` |
| 51-53 | `A_rep`, `cosOppT`, `q_th` | `REPULSIVE_FLUX` |
| 54-55 | `mu_max`, `Ks` | `MONOD` |
| 56-60 | `abc_ampl`, `abc_a`, `abc_b`, `abc_c`, `abc_mode` (the ABC forcing, recomputed from them at every start) | `MULTIHIT` (since O9, 2026-12: an addition to format 2, written only by `MULTIHIT` builds; an earlier reader refuses such a file with F11, and a `MULTIHIT` file without them is refused with X16, or continued with `lrestart_exact = .false.`) |
| 61 | the fingerprint of the ABC field of the writer: a 52-bit integer, stored exactly as a real64 (the two 64-bit lanes of `abc_fingerprint.c`, the XOR over the nodes of a hash of the global node, the component and the bits of the value, folded by `abc_fp_fold` of `abc_field_module.f90`; the same on every decomposition) | `MULTIHIT`, since revision 2 of the forcing (2026-12-31): an addition to format 2 (the version stays 2; no build bit). Known to `MULTIHIT` builds only: an earlier reader, and a build without `MULTIHIT`, refuse a file that has it with F11, so they cannot continue it, not even as a warm start (accepted by the owner, 2026-12-31) |

Before O9 the forcing arrays of `MULTIHIT` were allocated but never set: a run of such a build
applied whatever the memory held (zero on fresh pages, other values under `MALLOC_PERTURB_`), so
it cannot be reproduced, and its file, continued with `lrestart_exact = .false.`, continues with
the ABC forcing of the inputs given, not with the forcing of the earlier run. The files of every
other build are unchanged by O9: ids 56-60 are written only by `MULTIHIT` builds.

Id 6 (an order-independent geometry hash in the design) is retired: two solid sets with the same
count, sum and sum of squares of their global indices collided, so the mask itself is stored.
Inputs used only by the initial condition (`radius`, `center`, `uwall`), `wettab_b` (never read)
and the output settings are not recorded; at a restart the initial condition still runs, but the
loaded state replaces everything it sets, so `radius` is not required there (README, "Required
Parameters, Defaults and Checks"), and an invalid `radius` is not used to compute anything (O13,
2026-12). Two benchmark diagnostics use `radius` in every run, also after a restart: `LAMBTEST`
(the theoretical period of the final comparison) and `CAPILLARYWAVE` (the frequency in
`capillary_wave.dat`); there `radius` is required at a restart too and must be the value of the first
run, which the file does not record and the reader cannot check. Sizes of the test files: Taylor-Green `64^3` with
4-byte reals 10,518,760 bytes; `384^3` with 8-byte reals 4,536,926,440 bytes (arrays 6-10 start
beyond `2^31`); two components with `DENSRATIO` and walls, `512^3`, 8-byte reals, 16.1 GB.

## 4. Reading a file: checks and messages

`restart_validate` runs before anything in the run directory is created or changed. Rank 0 reads
the size and the trailer with Fortran stream I/O and checks the format; every rank then compares
the solid mask with its own solid nodes. Format refusals (always fatal) print
`RESTART ERROR: output/restart.raw: ` and:

| | text |
|---|---|
| F1 | `file not found` |
| F2 | `written with the other byte order` |
| F3 | `trailer length T is invalid` |
| F4 | `format version V is not supported (this build reads version 2 and v1.1.2 files)` |
| F5 | `bytes per real RB is not 4 or 8` |
| F6 | `grid LX LY LZ differs from the input grid LX LY LZ` |
| F7 | `NARR arrays and NSCAL scalars do not match the trailer length T and the file size S` (also an invalid `mask_kind`) |
| F8 | `negative step or frame counter (STEP IFRAME IFRAME2D)` |
| F9 | `array id ID is unknown or repeated` |
| F10 | `required array id ID is missing` |
| F11 | `scalar id ID is unknown or repeated` (among them id 61 for a build without `MULTIHIT` and for a reader before revision 2 of the ABC forcing) |
| F12 | `the file has no phase field (array id 301) but the build is two-component` |
| F13 | `the file has a phase field (array id 301) but the build is one-component` |
| F15 | `unrecognised layout, size S bytes (a v2 file ends with LBRS; v1.1.2 sizes for this build: S1 S2 S3)` |
| F17 | `scalar id ID has an invalid value V` (non-finite; id 1 negative; id 5 not an integer in `[0, N]`; id 61, in a `MULTIHIT` build, not an integer in `[0, 2**52)`) |

An I/O error (F16) prints `RESTART ERROR: FILE: OPERATION failed: MESSAGE (rank R)` from the rank
that met it, with the Fortran `iomsg`, the `MPI_Error_string` text or the libc return value.

Exactness checks compare the file with the values this build and input would write; every
failing check prints `RESTART NOT EXACT: ` and:

| | text |
|---|---|
| X1 | `bytes per real: file RB, this build R` |
| X2, X3 | `storage kind strdb: file A, this build B`; `compute kind db: file A, this build B` |
| X4 | `build options differ: NAME (file F, build B), ...` (a bit this build does not know, set by a later version, is named `build bit N`) |
| X4b | `phase closure path at the solids (1 link closure, 0 previous closure): file A, this run B; set phase_link_closure = A in the fluid namelist to continue exactly` (build bit 15) |
| X4c | `GPU backend of the fused kernel: file A, this build B; different backends round differently and no pair is proven bitwise equivalent (docs/RESTART.md): build with LBFAST_BACKEND=... to continue exactly` (build bits 16-19, the backend code, and bit 20 with code 2; A and B as in section 3; before 2026-12-09 the line read `... file A, this build B; the two backends round differently (docs/CUDA_CPP_BACKEND.md): build with LBFAST_BACKEND=A to continue exactly`, A and B `cuda_fortran` or `cuda_cpp`) |
| X4d | `numerical revision of the high-order kernel of the C++ backends (build bit 24): file A, this build B; 1 = the revision of 2026-12-18, 0 = another kernel or an experimental revision up to cpp-highorder 7b577f0, whose arithmetic differs or is not identified (docs/RESTART.md)` (a `HIGHORDER` build of a C++ backend, or a file of one; section 6) |
| X5 | `lattice: file A, this build B` |
| X6 | `periodicity pbc_x pbc_y pbc_z: file A B C, input X Y Z` |
| X7 | `openbc: file A, input B`; `openbc_type_D(K): file A, input B` |
| X8 | `open-boundary value (scalar id ID): file A, input B` or `... is not in the file` |
| X9 | `llagrange: file A, input B`; `lagrange_every: file A, input B` |
| X10 | `wettab_r: file A, input B` |
| X11 | `previous-step velocity (array ids 202-204) is not in the file`; `other phase-field buffer (array id 401) is not in the file` |
| X12 | `Lagrange target (scalar ids 1-2) is not in the file` |
| X13 | `geometry: file N solid nodes, this run M`; `geometry: K nodes differ from the file (first at gi,gj,gk)` |
| X14 | `smago_c2: file A, this build B` or `smago_c2 (scalar id 4) is not in the file` (only in a `SMAGORINSKI` build; without `SMAGORINSKI` id 4 is neither written nor required, and a `SMAGORINSKI` file differs in the build bits, X4) |
| X15 | `v1.1.2 layout LN: no identity, no step counter and no previous-step state` |
| X16 | `physical parameter NAME: file A, this run B` or `physical parameter NAME is not in the file` |
| X17 | (`MULTIHIT` builds, revision 2 of the ABC forcing) `ABC field: fingerprint of the file F, this run R; the ABC field of this run is not the field the file was written with (docs/RESTART.md)`, or `ABC field fingerprint (scalar id 61) is not in the file: a MULTIHIT file of forcing revision 1 (written up to 955c3c8), whose ABC field depends on the host compiler; this run computes revision 2 (docs/RESTART.md)`. Checked only when the five inputs of the field (ids 56-60) are in the file and equal to those of the run; otherwise X16 names the input. F and R in hexadecimal, as printed at start-up (`ABC field (forcing revision 2): fingerprint R`) |

If any check failed, the run stops with `RESTART ERROR: output/restart.raw: the continuation
would not be exact; set lrestart_exact=.false. to continue anyway`, unless `lrestart_exact =
.false.`, in which case it prints `WARNING: continuing a restart that is not exact
(lrestart_exact=.false.)` and continues. Every refusal ends through `MPI_Abort` with exit status
2, also in a serial build, and leaves the run directory as it was.

The status that the launcher returns for that abort depends on the MPI library and the launcher. Observed on LUMI-G
(Cray MPICH 8.1.32, Slurm `srun`; 2026-12-19, LUMI package `lumi_ho3` of the notes repository): `MPI_Abort(...,
2)` returns 2 through `srun` with one rank and 255 with more than one rank, on one node or on two (`sacct` records
`127:0`). A minimal MPI program that calls `MPI_Abort(MPI_COMM_WORLD, 2)` and the refusal of `development` behave the
same, so it is a property of that environment, not of the reader. The refusal itself does not change: the
`RESTART NOT EXACT` and `RESTART ERROR` lines are printed, every rank aborts with code 2, and the run directory is
unchanged. On LUMI a script should recognise a refusal on several ranks by these lines, not by the status.

Information lines: at load `restart: output/restart.raw, format 2, RB-byte reals, NARR arrays,
step STEP, frames IFRAME IFRAME2D, read by PX x PY x PZ ranks, exact` (or `NOT exact`); at write
`restart written: output/restart.raw, step STEP, NARR arrays of RB-byte reals, S bytes`; with
`TWOCOMPONENT` and `INTERNAL_OBSTACLES` `phase mass target restored: T  loaded-field mass minus
target: D`. A leftover temporary file gives `WARNING: output/restart.raw.tmp exists: a previous
restart write did not complete; ...`.

The check principle: the representation (kinds, lattice, build options), the boundary topology and
geometry (periodicity, open faces and their values, the solid mask, the wall wetting angle), the
schedules carried by the state (`llagrange`, `lagrange_every`) and every physical parameter read
in the time step are checked; a restart with changed physics is a declared warm start.

## 5. Files written by `v1.1.2`

A `v1.1.2` restart file has no trailer. It is recognised by its size (`NF = 10`, or 11 with
`TWOCOMPONENT`, 4-byte arrays): L1 `4*NF*N + 8` (serial writer, or the parallel writer with 4-byte
`db`), L2 `8*NF*N + 8` (parallel writer with 8-byte `db`: a hole between the data and the
counters), L3 `4*NF*N` (parallel writer whose 32-bit counter offset wrapped; the counters are
lost). Such a file carries no identity, no step and no previous-step state, and it holds the
step before the one its run reached: it fails X15 and is refused by default. With
`lrestart_exact = .false.` it is read as a declared migration with warnings: the step counter
restarts at 0, the previous-step buffers are copies of the loaded state, and the phase-mass target
is adopted from the loaded field (as ASTER-LB adopts it for legacy checkpoints). The next file
written is format 2.

## 6. Admission limits

A restart of a build option or setting without a restart test is not refused; at load rank 0
prints `WARNING: restart: NAME has no restart test: bitwise continuation is still to be qualified
(docs/RESTART.md, admission limits)` for every build bit outside `TWOCOMPONENT`, `DENSRATIO`,
`CSF`, `INTERNAL_OBSTACLES`, `FUSED_MOMENTS`, `HIGHORDER`, `SMAGORINSKI`, bit 15 (the link-closure
path: split runs of an obstacle deck, 1 and 2 ranks; the node list holds no state and is rebuilt at
start-up), bit 16 (backend code 1, the C++ CUDA backend: Taylor-Green D3Q19 single-precision split
runs, 1 to 4 ranks on one node and 8 ranks on two nodes, and since 2026-12-15 D3Q15 and D3Q27
split runs, since 2026-12-16 with 8-byte arithmetic, section 7; the backend has no state of its own), bit 9
(`MULTIHIT`, since 2026-12-19, EXPERIMENTAL, branch `cpp-moments` integrated on 2026-12-31, in the extent qualified: one component of
second order without `INTERNAL_OBSTACLES`, CUDA Fortran and the C++ backends on NVIDIA GPUs, section 7; since 2026-12-31
a build of `hip_cpp` for AMD prints instead the line of its extent on MI250X, below; since 2027-01-01, on the branch
`cpp-highorder-multihit` (EXPERIMENTAL), also with the high order, one component without internal obstacles: CUDA Fortran
in the extent of the qualification of its reference (A30, one node, PRC 4, 8, 8/4: split runs, odd checkpoints, 1 rank ->
2x2x2 -> 1x1x8), the C++ backends on NVIDIA GPUs with the line of their extent, below; a `MULTIHIT` build with two
components or internal obstacles, and one of `hip_cpp` for AMD with the high order, still print the line), and
for `STRPRC 2`, a build without `ASYNCMPI` and `openbc = 1`. Four lines state a qualified extent instead
of its absence (since 2026-12, after the AMD qualifications of the lattices, of the precisions and of the moment
kernel; until 2026-12-31 a `MULTIHIT` build of `hip_cpp` for AMD printed `MULTIHIT has no restart test: ...`; until
2026-12-15 a line `LATTICE /= 27` was printed for D3Q15 and D3Q19 and none for D3Q27 without `HIGHORDER`;
until 2026-12-17 the lattice line named single precision only, a build of `hip_cpp` for NVIDIA printed
`the C++ HIP backend (backend code 2) has no restart test: ...` and a C++ build with 8-byte arithmetic
`8-byte arithmetic (PRC 8) in the C++ backends (EXPERIMENTAL) has no restart test: ...`):

- **the lattice**, in every build of the second-order kernel (D3Q15, D3Q19, D3Q27 without
  `HIGHORDER`; `HIGHORDER` needs D3Q27): `WARNING: restart: D3Q15 (second order) has restart tests
  only for one-component Taylor-Green runs with FUSED_MOMENTS in single precision and with 8-byte
  arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4): bitwise continuation of other runs is still to
  be qualified (docs/RESTART.md, admission limits)`, the same for D3Q27, and for D3Q19 `... in single
  precision, with 8-byte arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4) and with 2-byte storage:
  ...`. Those are the restart tests of the second-order kernel in section 7: in single precision and with
  8-byte arithmetic, CUDA Fortran, the C++ CUDA backend with the nvfortran and with the gfortran host, and
  HIP for NVIDIA, on A30 GPUs; the C++ HIP backend on AMD GPUs (next line); the 2-byte storage runs with
  CUDA Fortran only (the C++ backends refuse `STRPRC 2`); every other restart test of section 7 uses D3Q27
  with `HIGHORDER`;
- **the C++ HIP backend on AMD GPUs** (a build of `hip_cpp` for AMD), with the extent qualified on MI250X
  GPUs with ROCm 6.3.4 (section 7) for the lattice of the build: D3Q19 and D3Q27 `WARNING: restart: the C++
  HIP backend on AMD GPUs (backend code 2) has restart tests only for one-component Taylor-Green runs of
  D3Q19 on MI250X GPUs with ROCm 6.3.4, in single precision and with 8-byte arithmetic (PRC 8, with and
  without MIXEDPRC STRPRC 4; compute tile Tp): split runs, odd checkpoints and changes of the process grid
  within one node (1 to 8 GCDs) and between 1 GCD and 16 GCDs on two nodes (2x2x4); bitwise continuation of
  other runs is still to be qualified (docs/RESTART.md, admission limits)` (D3Q27 in its place); D3Q15 `...
  runs of D3Q15 ... (compute tile Tp): split runs, odd checkpoints and changes of the process grid within
  one node (1 to 8 GCDs); bitwise continuation of other runs, across nodes included, is still to be
  qualified (docs/RESTART.md, admission limits)`;
- **the moment kernel on AMD GPUs** (a `MULTIHIT` build of `hip_cpp` for AMD, one component of second order, after
  the line of the backend), with the extent verified on MI250X by the LUMI packages `lumi_mom` (revision 1 of the ABC
  forcing, 2026-12-30) and `lumi_abc` (revision 2, 2026-12-31; section 7): `WARNING: restart: MULTIHIT on AMD GPUs
  (the moment kernel, EXPERIMENTAL) has restart tests only for one-component Taylor-Green 64^3 runs on MI250X GPUs,
  ROCm 6.3.4, GNU host: split runs of D3Q15, D3Q19, D3Q27 (PRC 4, 8, 8/4); for D3Q19 odd checkpoints, 1 <-> 2x2x2
  and 2x2x2 -> 1x1x8 GCDs and, in PRC 4 and 8 only, 1 <-> 2x2x4 and 2x2x4 -> 4x2x2 GCDs on two nodes; bitwise
  continuation of other runs is still to be qualified (docs/RESTART.md, admission limits)`. The rules of the restart
  are unchanged: the line is a message, and the backend code and the platform still separate the files (X4c). GNU host:
  the host compiler of the qualified builds (`PrgEnv-gnu`); mixed precision has not run on two nodes;
- **HIP for NVIDIA** (a build of `hip_cpp` for NVIDIA, a verification build): `WARNING: restart: HIP for
  NVIDIA (backend code 2, a verification build) has restart tests only for one-component Taylor-Green runs
  of D3QL on A30 GPUs within one node, in single precision and with 8-byte arithmetic (PRC 8, with and
  without MIXEDPRC STRPRC 4): split runs, odd checkpoints, changes of the process grid and of the compute
  tile (S, Tp); bitwise continuation of other runs is still to be qualified (docs/RESTART.md, admission
  limits)`, L the lattice of the build.

A `HIGHORDER` build of a C++ backend (EXPERIMENTAL, since 2026-12-19 in `development`) prints, instead of the lines above,
one line per platform. With `hip_cpp` for AMD: `WARNING: restart: the high-order D3Q27 kernel in the C++ HIP backend on
AMD GPUs (EXPERIMENTAL; numerical revision of 2026-12-18, build bit 24) has restart tests only for one-component
Taylor-Green runs on MI250X GPUs with ROCm 6.3.4, in single precision and with 8-byte arithmetic (PRC 8, with and
without MIXEDPRC STRPRC 4): split runs, odd checkpoints and changes of the process grid within one node (1 to 8 GCDs)
and to, from and within 16 GCDs on two nodes, and in single precision changes of the layout of the shared buffer among
T19, Tg and Sg; bitwise continuation of other runs is still to be qualified (docs/RESTART.md, admission limits)`. With
`cuda_cpp` and HIP for NVIDIA: `WARNING: restart: the high-order D3Q27 kernel in the C++ backends on NVIDIA GPUs
(EXPERIMENTAL; numerical revision of 2026-12-18, build bit 24) has restart tests only for one-component Taylor-Green
runs on A30 GPUs within one node, in single precision and with 8-byte arithmetic (PRC 8, with and without MIXEDPRC
STRPRC 4): split runs, odd checkpoints and changes of the process grid, of the compute tile and of the layout of the
shared buffer (LBFAST_FUSED_HO_SLOTS); bitwise continuation of other runs is still to be qualified (docs/RESTART.md,
admission limits)`. Until 2026-12-18 one line served both platforms and named the A30 only.

With `MULTIHIT` (the moment kernel; EXPERIMENTAL, branch `cpp-highorder-multihit`, since 2027-01-01) a `HIGHORDER` build of
`cuda_cpp` or of HIP for NVIDIA prints before that line: `WARNING: restart: MULTIHIT with the high-order D3Q27 kernel in the
C++ backends on NVIDIA GPUs (EXPERIMENTAL) has restart tests only for one-component Taylor-Green runs with the ABC forcing on
A30 GPUs within one node, in single precision and with 8-byte arithmetic (PRC 8, with and without MIXEDPRC STRPRC 4): split
runs, odd checkpoints, changes of the process grid, of the host compiler and of the layout of the shared buffer; bitwise
continuation of other runs is still to be qualified (docs/RESTART.md, admission limits)` (the validation V8 of the branch,
notes repository `highorder_multihit_2026-12/REPORT.md`). A `HIGHORDER` build of `hip_cpp` for AMD with `MULTIHIT` prints
`MULTIHIT has no restart test: ...` besides its line of the high order, until the LUMI package `lumi_homh` qualifies it.
The files record bits 9, 11 and 24 and the scalars 56-61; no new bit.

`HIGHORDER` is build bit 11 of the trailer, so a file of the second-order kernel and one of the high order are not
continued exactly into each other (X4). The layout of the shared buffer of the high-order kernel
(`LBFAST_FUSED_HO_SLOTS`, 19 resident slots or the grouped buffer of 10) and the compute tile are not recorded, so a
continuation that changes them is admitted as exact. Since the candidate of 2026-12-18 (the grouped layout computes
the coefficients of orders three to six in one pass, as the resident one) they are bitwise equivalent where measured:
on NVIDIA the four layouts S19, T19, Sg and Tg in single precision, double precision and mixed precision 8/4, with fused
multiply-add (every continuation across layouts on the A30 byte-identical to the uninterrupted run of the second
layout); on AMD (MI250X, ROCm 6.3.4, LUMI package `lumi_ho2` of the notes repository) the three layouts that fit in
single precision, T19, Tg and Sg (10 of 10 continuations byte-identical; for the final candidate `0e035f9`, `lumi_ho3`,
Tg -> T19, T19 -> Tg and Tg -> Sg byte-identical); with 8-byte arithmetic only Tg fits the LDS of an AMD workgroup
([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), High order). The default layout is S19 on NVIDIA and Tg on AMD in every
precision (since 2026-12-18; on AMD T19 in single precision before).

**The numerical revision, build bit 24.** Before 2026-12-18 the file recorded no revision of this kernel, and a
checkpoint of an earlier experimental revision of the branch was admitted as exact by a later one although the two
round differently: the files of `b92050d` continued by `7b577f0` gave, on NVIDIA, valid states equal neither to the old
nor to the new uninterrupted run for the grouped layouts in single and double precision, and on AMD for single and
double precision (the arithmetic of the per-node phases changed); the resident layouts on NVIDIA, and mixed precision
on the one deck measured on each platform, happened to continue byte for byte. Bit 24 now marks the files written by
the arithmetic of the candidate of 2026-12-18 (`7b577f0`: the gather accumulators pinned before the barriers, the
coefficients of orders three to six in one pass, no contraction in the per-node blocks on AMD):

- a `HIGHORDER` build of `cuda_cpp` or `hip_cpp` (either platform) sets the bit; CUDA Fortran, the second order and
  every build without `HIGHORDER` never set it, so their files and their continuations are unchanged (byte-identical
  to those of `development`);
- a high-order file of a C++ backend without the bit was written by a revision up to `7b577f0`, whose arithmetic the
  file cannot tell: its exact continuation is refused with X4d (exit status 2, the run directory unchanged), **the
  files of `7b577f0` and the mixed-precision files of earlier revisions included**, and it continues as a warm start
  (`lrestart_exact = .false.`). The warm start loads every array of both buffers unchanged, so a file of `7b577f0`
  continues exactly as its own chain (byte-identical to the uninterrupted run of `7b577f0` and of the current revision
  on the A30, every layout and precision, the restart file but for bit 24); a file of `b92050d` continues as above.
  On the MI250X (`lumi_ho3`) the six authentic checkpoints of `7b577f0` kept by `lumi_ho2` (single precision T19,
  double and mixed precision Tg, steps 100 and 200) were refused with X4d alone (one rank: exit status 2; 16 ranks:
  see section 4), their warm start with `nsteps = 0` kept the 20 arrays of both buffers byte for byte, and 100 more
  steps from step 100 gave the authentic step 200 but for bit 24, on one GCD and on 16 GCDs over two nodes. Read on
  NVIDIA, these files and those of `0e035f9` are refused as exact restarts (X4c, the backend and platform; X4d too where
  the bits differ) and continue as warm starts with their arrays unchanged (section 7);
- a file with the bit read by an earlier version: every reader of format 2 (since `9e5b129`, 2026-11-26) compares the
  whole build word, so the exact continuation is refused (X4, exit status 2) and the warm start admitted. The readers
  since 2026-12-09 name the bit (`build bit 24 (file 1, build 0)`); the earlier ones, among them `v1.2.0` and
  `v1.2.1`, print `build options differ:` without a name. No version before this one set a bit above 20 in any file
  (every revision of every branch of the repository checked). On the MI250X `7b577f0` refuses a file of `0e035f9` in
  the same way (`lumi_ho3`);
- the bit identifies the revision, not the layout of the shared buffer nor the compute tile, which stay unrecorded
  (equivalent bit for bit where measured, above);
- one bit records one revision. A later change of the arithmetic of this kernel needs a new identifier, a decision of
  the owner (for example a field of bits 24-27 whose value 1 is the present bit, compatible with every file written
  so far).

The format is otherwise unchanged; bit 21 stays reserved.

The lines name what was verified with each backend; the host compiler is not named, because the restart
tests passed with both hosts of the C++ CUDA backend in the same extent (section 7). Scaling (strong and
weak) is not a restart matter and was not run with 8-byte arithmetic ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md),
Precisions and compute geometries).

These lines are messages only: they change no check and no decision of the reader. In particular an
exact continuation across backends or platforms stays refused (X4c), and a warm start
(`lrestart_exact = .false.`) stays the way to continue such a file.

The compute geometry of the fused kernel of the C++ backends (`LBFAST_FUSED_TILE`, S or Tp, EXPERIMENTAL)
is not recorded in the file; S and Tp give byte-identical results in every case measured, so a continuation
across them is exact there ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Precisions and compute geometries).

The qualification runs are listed in section 7. Not covered by a run: `STRPRC 2` beyond the
Taylor-Green split runs (instrumented and plain; on more than one rank only after the correction of
the 2-byte halo transport of 2026-12, in `development` and in `v1.2.1`, see section 7), builds without
`ASYNCMPI`, D3Q19, D3Q15 and D3Q27 without `HIGHORDER` beyond the single-precision Taylor-Green runs of
section 7 (single precision and 8-byte arithmetic; the 2-byte storage runs of D3Q19), D3Q15 restarts
across nodes on AMD GPUs,
`BCPHIFLUX` (inflow saved as scalar 2; compiled), `BOUNCE_BACK`, `REPULSIVE_FLUX`, `MONOD`,
`BUOYANCY_FORCING`, `IMPOSED_PRESSURE_GRADIENT`, `WETTABILITY` (no state of their own
by reading; `REPULSIVE_FLUX` compiled), `SMAGORINSKI` beyond Taylor-Green (no state
of its own: the eddy viscosity is recomputed from the moments in every step; the constant is
checked by X14), `CAPILLARYWAVE` (its first rate after a restart is 0 by design), multi-node runs
other than those of section 7, `lweakscaling`,
`lreadinit` (the restart replaces the read fields), F16 on an MPI-IO data read
(short transfers are detected by `MPI_Get_count`, but not provoked in a test), X8. The benchmark
references at a restart are computed from the initial condition without the pre-loop wall ghosts
of `phi`, which matters only if a benchmark macro is combined with `INTERNAL_OBSTACLES`.

## 7. Verification

All runs on NVIDIA A30 GPUs of one node (one MPI rank per GPU), nvfortran 24.3, D3Q27 high order,
`ASYNCMPI`, 8x8x8 tiles, MPI builds (`make nvfortran-mpi`), unless a row says otherwise (the rows
of the C++ backend: D3Q19; the row of the host compiler: also gfortran, and two nodes). Two kinds
of builds were used:

- **instrumented test copies**: the arrays zeroed after allocation, a fixed random seed, both
  buffers dumped before the write, after the load and at the end of the run, and test hooks
  (poison controls, a forced read failure). They allow the comparisons by buffer role and the
  check that the loaded state equals the written one;
- **plain builds** of the repository sources, unchanged: the final restart file, every `.dat`
  file and every frame are compared byte for byte, and two uninterrupted runs are compared first
  (repeat control).

Cases: Taylor-Green `64^3` (`FUSED_MOMENTS`) with 4-byte storage and compute, 8-byte compute and
4-byte storage, 8-byte, and 2-byte storage; Lamb drop `64^3` (`DENSRATIO`, `CSF`) in 4- and 8-byte
storage; Laplace drop `32^3`; forced Poiseuille `16 x 8 x 16` (walls, no `FUSED_MOMENTS`);
two-layer channel `64 x 8 x 8` with x walls, `wettab_r = 60`, phase-mass correction every 10 steps
and an internal solid block that the interface crosses (`obst`, 8-byte and 4-byte compute). A split
run is 104 steps plus 96 against 200 uninterrupted steps (104 is a multiple of no output or
correction interval).

| check | instrumented | plain |
|---|---|---|
| split runs on 1 rank and on two ranks (1x1x2, or 2x1x1 for `obst`): final state of both buffers, frames, every `.dat` file and final restart file equal to the uninterrupted run | every case, bitwise | Taylor-Green (4-byte on two ranks, 8-byte, 2-byte storage), Lamb 4-byte storage (1 and 2 ranks), Laplace, `obst` (1 and 2 ranks): byte-identical; repeat controls byte-identical |
| 2-byte storage on more than one rank, after the correction of the halo transport (2026-12, in `development` and in `v1.2.1`; before it an MPI library whose `MPI_REAL2` is not a 2-byte type, such as the Open MPI builds of the test node, moved no halo value: a split run then equals its uninterrupted run on the same process grid, both wrong, so only the comparison with one rank detects the defect): Taylor-Green `64^3` D3Q19 `MIXEDPRC` `PRC 4` `STRPRC 2`, split 100 + 100 on 1 rank and 2x2x1, a checkpoint of 1 rank continued on 2x1x1 (and on 1x1x4 with `v1.2.1`), one of 2x2x1 continued on 1x1x2 | - | byte-identical to the uninterrupted runs, whose state equals that of one rank (jobs fx_M2 1373883 on `development`, hf_H2 1373944 on `v1.2.1`) |
| time-limit exits at even and odd steps, continued without time limit, and a second time-limit exit at global step 200 | Taylor-Green, Lamb (odd): bitwise | Taylor-Green (two ranks), Lamb 4-byte storage (1 and 2 ranks, including the odd-parity write of the previous-step velocity), `obst`: byte-identical |
| loaded state equal to the written state (every array and scalar of the file, counters), 1->1, 2->2, 1->2, 2->1; a flipped bit in the file is detected | bitwise in every case; the negative control detected | - |
| restart with `nsteps = 0`, 1->1, 2->2, 1->2, 2->1 | file rewritten byte-identical; 1-rank and 2-rank writers produce identical files | - |
| a second leg that stops without writing a restart file, then a rerun from the same file (diagnostic rows past the restart step and a torn last line in the files) | Taylor-Green, Lamb, Laplace, `obst`: every `.dat`, frames, state and final restart file equal to the uninterrupted run | - |
| changed process grid (Taylor-Green 1x1x2 -> 1x1x1, 1x1x1 -> 1x1x2, 1x1x2 -> 2x1x1) | bitwise (the uninterrupted runs on the three grids are bitwise equal) | - |
| changed process grid with the phase-mass correction (`obst`, 1 rank -> 2x1x1) | stored state, target and counters exact; the continuation differs from the 1-rank run by at most `1.2e-14` relative, as two uninterrupted runs from the same state do on these grids | - |
| one-byte mask (`mask_kind = 2`: 4-wide tiles along x, `nx = 36` on 2x1x1; D3Q27 without `HIGHORDER`) | written on 2x1x1 and read on 1x1x1, written on 1x1x1 and read on 2x1x1, bitwise; a mask that differs in one node is refused | - |
| unsaved parts of the buffers and halos poisoned with NaN after the load | bitwise, no non-finite value at a fluid node; poisoning the saved previous-step velocity instead makes the run diverge | - |
| previous-step velocity or other `phi` buffer dropped from the file (warm start) | the run differs from the uninterrupted one | - |
| `384^3` Taylor-Green on two ranks, 4- and 8-byte files (2.27 GB, 4.54 GB) | sizes as in section 3, counters on both ranks, split runs bitwise, `nsteps = 0` rewrites byte-identical on two ranks and on one rank (serial stream I/O beyond `2^31` bytes) | split run with 4-byte storage (2.27 GB): final restart file byte-identical |
| refusals F1-F13, F15, F17 and F16 (open and forced read failure; not on an MPI-IO data read), X1-X7, X9-X16 (X8 not tested), on one and two ranks | exit status 2, exactly the expected `RESTART` lines, every file of the run directory unchanged; `lrestart_exact = .false.` continues with one `RESTART NOT EXACT` line per difference | the `v1.1.2` migration: refused by default, read with its warnings with `.false.`, next file format 2 |
| `SMAGORINSKI` (Taylor-Green, 1 rank and 1x1x2) | - | split runs: restart file, every `.dat` file and frames byte-identical; scalar 4 written and read; a file with another `smago_c2` refused (X14), continued with one `RESTART NOT EXACT` line with `lrestart_exact = .false.`; a `SMAGORINSKI` file refused by a build without it (X4) |
| `MULTIHIT` (one component, `32^3`, ABC forcing; jobs o9_J1 1372173, o9_J2 1372178, 2026-12) | another `abc_ampl` refused (X16, exit 2); a `MULTIHIT` file of an earlier build refused (X16, the five parameters not in the file) and continued with `lrestart_exact = .false.`; a file of this build refused by an earlier reader (F11, scalar id 56) | split 250 + 250 byte-identical to 500 steps; 2x2x1 and 1x1x2 byte-identical to 1 rank; the field is recomputed from the recorded inputs at every start |
| `MULTIHIT` with the moment kernel of the C++ backends (EXPERIMENTAL, branch `cpp-moments`, 2026-12-19; no new build bit or array: the backend code separates the files, X4c): Taylor-Green `64^3` with a body force and the ABC forcing (`abc_ampl = 1e-5`), D3Q15, D3Q19, D3Q27, single precision, double precision and mixed precision 8/4, A30 ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Moment kernel; jobs mv 1375303-1375305, fin 1375381) | a file of the other backend refused (X4c), another `abc_ampl` refused (X16), a `FUSED_MOMENTS` file read by a `MULTIHIT` build and the reverse refused (X4); exit 2, each continued with `lrestart_exact = .false.` | split runs 100 + 100 on one rank and on 2x2x2 byte-identical to the uninterrupted ones; one rank -> 2x2x2 equal to the uninterrupted 2x2x2 run in both buffers; an odd checkpoint (time limit at step 105, 96 more steps) equal in both buffers to the run stopped by the time limit at step 201, for `cuda_cpp` and for CUDA Fortran; `cuda_cpp` with the gfortran host and HIP for NVIDIA in single and double precision (D3Q19) |
| `MULTIHIT` with the moment kernel on AMD GPUs (EXPERIMENTAL; `hip_cpp`, MI250X, ROCm 6.3.4, LUMI package `lumi_mom` at `cpp-moments` `0d379d8`, jobs q1 24790895 and q2 24793120, 2026-12-30): Taylor-Green `64^3` with a body force and the ABC forcing (`abc_ampl = 1e-5`) | a file of `cuda_cpp` (A30) refused (X4c) and continued with `lrestart_exact = .false.`; another `abc_ampl` refused (X16); exit 2 on one rank | split runs 100 + 100 on one GCD byte-identical to the uninterrupted ones for D3Q15, D3Q19, D3Q27 in single, double and mixed precision 8/4; D3Q19 in the three precisions: one GCD -> 2x2x2 and an odd checkpoint (time limit at step 105, 96 more steps) equal in both buffers to the runs without restart; D3Q19 in single and double precision on two nodes: 1 GCD -> 2x2x4, 2x2x4 -> 1 GCD and 2x2x4 -> 4x2x2 exact in both buffers. The 18 checkpoints of these runs read on NVIDIA (2026-12-31, A30; `cuda_cpp` with the nvfortran and gfortran hosts, HIP for NVIDIA, CUDA Fortran): the exact restart refused (X4c, 72 of 72), the warm start loads both buffers byte for byte (72 of 72), the first NVIDIA step continues the update of the moment kernel exactly, the evolution within the A30 references ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), "AMD checkpoints read on NVIDIA (2026-12-31)") |
| `MULTIHIT`, revision 2 of the ABC forcing (EXPERIMENTAL, branch `abc-field-rev2` from `955c3c8`, integrated on 2026-12-31; scalar id 61, X17; A30, `cuda_cpp` with the nvfortran and gfortran hosts, HIP for NVIDIA, CUDA Fortran; D3Q15, D3Q19, D3Q27 in single, double and mixed precision 8/4; jobs qv 1382720 and 1382731, ck 1382721, hl 1382717 of the notes repository) | a file of `955c3c8` (no id 61) refused by X17 "not in the file" alone, exit 2, nothing changed, and continued as a warm start with both buffers byte for byte; the 18 AMD and 3 A30 checkpoints of revision 1 refused likewise (X17, and X4c where the backend differs) and continued as warm starts; a fingerprint changed by one bit refused (X17); invalid fingerprints (-1, `2**52`, 0.5, NaN, Inf, 1e300) refused by F17, also with `lrestart_exact = .false.`; id 61 removed refused (X17); another `abc_ampl` refused by X16 alone; a file of `cuda_cpp` read by CUDA Fortran or HIP for NVIDIA refused by X4c alone; a file with id 61 refused by the `MULTIHIT` reader of `955c3c8` and by a `FUSED_MOMENTS` build (F11, also as a warm start) | the fingerprint printed by every reader equal to `tests/abc_field_check` for both decks and on 1, 1x1x2, 2x1x1, 2x2x2, 4x2x1, 1x1x8 ranks; restarts across the two host compilers, both directions, exact and byte-identical to the uninterrupted run of the writer (restart file with both buffers, frames, planes) for two ABC decks, 36 of 36; NM 2x2x2 -> GM 1 rank and GM 1 rank -> NM 2x2x2 and the odd checkpoint across the hosts, both buffers; split runs on one host every file; `FUSED_MOMENTS` files of the branch and of `955c3c8` continued by each other exactly; the warm starts from revision-1 files continue with NM = GM byte for byte; the laminar Beltrami flow and the HIT `128^3` with NM = GM in every frame |
| `MULTIHIT`, revision 2 of the ABC forcing on AMD GPUs (EXPERIMENTAL; `hip_cpp`, MI250X, ROCm 6.3.4, GNU host (`PrgEnv-gnu/8.6.0`), Cray MPICH 8.1.32; LUMI package `lumi_abc` at `abc-field-rev2` `b325db7`, jobs a1 24820476 and a2 24820687, 2026-12-31): Taylor-Green `64^3`, two ABC decks (`abc_ampl` 1e-5, mode 1, coefficients 1; 5e-5, mode 3, coefficients 1, 0.7, 0.3) | on one rank: a file of revision 1 (written on AMD by `955c3c8`, and the 18 checkpoints of `lumi_mom`) refused by X17 "not in the file" alone and continued as a warm start with both buffers byte for byte and id 61 written; the A30 files of revision 2 refused by X4c alone, no X17 (the field of LUMI is the field of the A30), and continued as warm starts; a fingerprint changed by one bit refused (X17); an invalid one refused by F17, also as a warm start; id 61 removed refused (X17); a file of revision 2 read by `955c3c8` refused by F11, also as a warm start; exit 2 (on several ranks not run: LUMI returns 255 there) | the fingerprint printed and stored equal to Medooza for both decks, D3Q15/19/27 x s, d, m, and on 2x2x2, 1x1x8 and 2x2x4 (two nodes); split runs 100 + 100 on one GCD byte-identical for D3Q15, D3Q19, D3Q27 in s, d, m; D3Q19 in s, d, m: 1 GCD -> 2x2x2, 2x2x2 -> 1 GCD, 2x2x2 -> 1x1x8 and an odd checkpoint (105 + 96) equal in both buffers to the runs without restart; D3Q19 in s and d on two nodes: 1 GCD -> 2x2x4, 2x2x4 -> 1 GCD, 2x2x4 -> 4x2x2 exact in both buffers. The 21 checkpoints exported (deck b: D3Q15/19/27 x s, d, m x steps 100 and 200; deck a: D3Q19 x s, d, m, step 200) read on NVIDIA (2026-12-31, A30, the four readers; jobs ar 1382889 and 1382890): scalar id 61 = the reader's fingerprint (84 of 84), the exact restart refused by X4c alone with no X17 (84 of 84), the warm start loads both buffers byte for byte (84 of 84), the first NVIDIA step passes the oracle, NM = GM byte for byte, the evolution within 1000 ulp of the scale of the NVIDIA run from step 0 (largest 166.0 ulp) |
| integration of 2026-12-07 (O8, O10, PHASE_BUDGET, O9; jobs r4_C 1372217, r4_D 1372218, r4_E 1372219) | - | split runs byte-identical to the uninterrupted ones: two components and one component, FP64 and FP32, the generic start, Taylor-Green `FUSED_MOMENTS` FP32, `lreadinit` without `radius` continued without `radius`, open faces with obstacles and `lreadinit` (`obcw`, the planes of `openbc = 1` included) on 1 rank and 2x2x1, `MULTIHIT` on 1 rank; two nodes, 8 ranks: the generic two-component start `64^3` (2x2x2) and `obcw` (2x2x2) split 100 + 100 byte-identical to 200 steps; checkpoints of `25b694a` (generic two components, Taylor-Green FP32) continued by the integrated build byte-identical to their continuation by `25b694a` |
| GPU backend of the fused kernel (build bit 16): Taylor-Green `64^3` D3Q19 single precision, 104 + 96 steps, 1 rank and 1x1x2 ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Restart) | - | split runs within each backend: restart file and `taylorgreen.dat` byte-identical; a switch of the backend refused in both directions (X4c), run directory unchanged, continued with one `RESTART NOT EXACT` line and the warning with `lrestart_exact = .false.`; files of `ce12305` continued exactly by the default build, byte-identical (jobs 1371587, 1371589) |
| halo exchange of the moments in the C++ backend (no build bit: the same bits as the OpenACC exchange): Taylor-Green `64^3` D3Q19 single precision, 104 + 96 steps, 1 rank, 1x1x2 and 2x2x1 ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Restart) | - | split runs with the backend path, a file of the backend path continued by the OpenACC path of the same build, files of `0ad8a02` (`cuda_cpp`) continued by `e13c673` and the reverse: exact, restart file and `taylorgreen.dat` byte-identical to the uninterrupted runs; `cuda_fortran` <-> `cuda_cpp` still refused (X4c) (jobs 1371624 on `82140ec`, 1371645 on `e13c673`, 1371674 on `a7b176b`) |
| device fields of the C++ backend (no build bit: the context downloads the buffers before the write and uploads them after the load, the bytes the OpenACC data region moved): Taylor-Green `64^3` D3Q19 single precision with a body force, checkpoints at the even step 104 and at the odd step 105 (time limit), continued to steps 200 and 199 (time limit), `lrestart_full` `.true.` and `.false.`, 1 rank, 1x1x2 and 2x2x1 ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Restart) | - | split runs within the new build, files of `61fbe19` (`cuda_cpp`) continued by the new build and the reverse: exact, restart file and `taylorgreen.dat` byte-identical to the uninterrupted runs of both builds and to the same procedure on `61fbe19`; `cuda_fortran` <-> `cuda_cpp` still refused (X4c), run directory unchanged, continued with `lrestart_exact = .false.` (jobs 1371700 on `6385250`, 1371723 on `e48c887`); time-limit exits after an even number of steps (FLOP half: 104 steps; 96 from 104; 94 from the odd checkpoint 105) and an odd one, `lrestart_full` on and off, 1 rank, 1x1x2, 2x2x1, crossed with `61fbe19`: byte-identical (job 1371734 on `908d330`) |
| GPU backend `hip_cpp` on AMD (backend code 2, platform bit 0): Taylor-Green `64^3` D3Q19 single precision with a body force, 100 + 100 steps, 1 GCD and `2x2x2` on one node; MI250X, ROCm 6.3.4, gfortran 14.3, Cray MPICH 8.1.32 (LUMI-G; [`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), HIP backend) | - | split runs: restart file, `taylorgreen.dat` and `taylorgreen_theory.dat` byte-identical to the uninterrupted runs; a file of `cuda_cpp` (A30, nvcc 12.3) refused with X4c (exit status 2) and continued with `lrestart_exact = .false.` (job 24523220 on `ca3c9f8`) |
| backend code and platform bit on NVIDIA, the integration of `hip_cpp` (2026-12-15, `3a0893d` against `06517bc`; A30, nvfortran and gfortran hosts, HIP for NVIDIA with nvcc 12.9): Taylor-Green `64^3` D3Q19 single precision with a body force, 100 + 100 steps ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), HIP backend) | - | files of `cuda_fortran` and `cuda_cpp` of `06517bc` continued exactly (byte-identical to the uninterrupted runs) and the first 100 steps byte-identical to `06517bc`; split runs exact for `cuda_fortran`, `cuda_cpp` (1 rank; a checkpoint of the nvfortran host continued by the gfortran host as by its own) and HIP for NVIDIA (1 rank and 2x2x1); refused with X4c (exit status 2) and continued with `lrestart_exact = .false.`: every switch among `cuda_fortran`, `cuda_cpp` and HIP for NVIDIA, a file of HIP marked for AMD (platform bit 0) read by HIP for NVIDIA, `cuda_cpp` and `cuda_fortran`; codes 3, 4, 5 (named, no such backend) and 7, 15 (unknown) and reserved bit 21 refused by name; the readers of `06517bc` refuse files of HIP (X4 `build bit 17`, `build bit 20`; their `cuda_cpp` also X4c) and continue them as warm starts (jobs hm_M4 1373772, hm_M8 1373777) |
| lattices of the second-order kernel (2026-12-15, branch `cpp-lattice-extension`; A30): Taylor-Green `64^3` D3Q15, D3Q19 and D3Q27 single precision with a body force, `cuda_fortran`, `cuda_cpp` (and its gfortran host for D3Q27) and HIP for NVIDIA ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Lattices) | a file of another lattice refused (`lattice: file 27, this build 19`, exit status 2), continued as a warm start with `lrestart_exact = .false.`; across backends refused (X4c), warm start with `.false.` | split runs 100 + 100 at one rank and at 2x2x2, a checkpoint of one rank continued at 2x2x2 and one of 2x2x2 continued at 1x1x2, an odd checkpoint (time-limit exit at step 105) continued to steps 199 and 200 with and without `lrestart_full`: restart file and frames byte-identical to the uninterrupted runs (`taylorgreen.dat` too, but for the last digit of one row when the decompositions differ: the order of the energy sums) |
| lattices of the second-order kernel on AMD (2026-12-16, `efa4cc0` and the integrated code, tree `4719914e`; MI250X GCDs, ROCm 6.3.4, Cray MPICH 8.1.32, LUMI-G; [`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Verification on AMD of the lattices): Taylor-Green `64^3` D3Q15, D3Q19 and D3Q27 single precision with a body force, `hip_cpp` | a file of another lattice refused (exit status 2) and continued as a warm start with `lrestart_exact = .false.` | split runs 100 + 100 at one GCD and at 2x2x2, a checkpoint of one GCD continued at 2x2x2 and one of 2x2x2 continued at 1x1x2, an odd checkpoint (time limit at step 105) continued to steps 199 and 200: restart file and `.dat` files byte-identical to the uninterrupted runs, three lattices (job 24561926); on the integrated code, D3Q19, one GCD continued at 2x2x2 (job 24562346); D3Q19 and D3Q27, a checkpoint of one GCD continued at 2x2x4 over two nodes (16 GCDs) and one of 2x2x4 continued on one GCD: byte-identical (53 files each), the file written by 16 ranks equal to the one written by one GCD (job 24565383) |
| 8-byte arithmetic and compute geometries of the second-order kernel in the C++ backends (2026-12-16 and 2026-12-17, `68209e1`, integrated unchanged; no format change: a file of 8-byte arithmetic carries `db = 8`, and `RB = 8` in double precision; the compute tile is not recorded): Taylor-Green `64^3` D3Q15, D3Q19 and D3Q27 with a body force in single precision, double precision and mixed precision 8/4; on A30 GPUs `cuda_fortran`, `cuda_cpp` with the nvfortran and the gfortran hosts and HIP for NVIDIA (jobs pt_V3 and pi_V3 1374219-1374221 of the notes repository); on MI250X GCDs `hip_cpp`, ROCm 6.3.4, Tp (`lumi_fp64`: jobs 24569764, 24569927 on LUMI-G) ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Precisions and compute geometries) | - | split runs 100 + 100 at 1 rank and `2x2x2`, 1 rank -> `2x2x2`, `2x2x2` -> `1x1x2`, odd checkpoints 105 -> 200 and -> 199 with and without `lrestart_full`, S -> Tp and Tp -> S: restart file and frames byte-identical to the uninterrupted run (`taylorgreen.dat` too, but where a leg runs on `2x2x2`: the reordered real64 sums of the energy); on AMD the same within one node and between 1 GCD and `2x2x4` GCDs on two nodes (D3Q19, D3Q27); a switch of precision (`d <-> s`, `d <-> m`, `s <-> m`) or of backend (`cuda_fortran`, `cuda_cpp`, `hip_cpp`) refused with exit status 2 and the expected `RESTART NOT EXACT` lines, continued as a warm start with exit status 0; a file of one host compiler continued by the other (one backend) admitted and exact. Not run: a file written on AMD read on NVIDIA (the files of LUMI could not be transferred on 2026-12-17) |
| the high-order D3Q27 kernel in the C++ backends (EXPERIMENTAL; branch `cpp-highorder`, in `development` since 2026-12-19; build bit 11 as for CUDA Fortran, the layout of the shared buffer not recorded): Taylor-Green `64^3` with a body force in single precision, double precision and mixed precision 8/4; A30 GPUs within one node: `cuda_cpp` (S19 and Tp grouped), its gfortran host (S19), HIP for NVIDIA (Tp grouped) (jobs ho_V2 1374214, ho_V3 1374215, ho_F1 1374234 of the notes repository; [`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), High order) | - | split runs 100 + 100 at 1 rank and `2x2x2`, 1 rank -> `2x2x2`, `2x2x2` -> `1x1x2`, odd checkpoints 105 -> 200 and -> 199 with and without `lrestart_full`, S19 -> T19: restart file and frames byte-identical to the uninterrupted run (`taylorgreen.dat` as at second order where a leg runs on `2x2x2`); S19 <-> Tp grouped exact in mixed precision, not bitwise in single and double precision for `b92050d` (fused multiply-add: the two layouts rounded differently; without it their uninterrupted runs are identical); **since the candidate of 2026-12-18 (jobs r2_V3 1374354, 1374358, 1374362): every ordered pair of S19, T19, Sg, Tg byte-identical to the uninterrupted run of the second layout in single, double and mixed precision, also 1 rank -> `2x2x2` across layouts, from an odd checkpoint, and with HIP for NVIDIA; a file of `b92050d` continued: byte for byte for S19, T19 and every layout in mixed precision, not for Sg and Tg in single and double precision**; a file of the nvfortran host continued by the gfortran host and the reverse: state exact; second order <-> high order refused (X4, exit status 2) and admitted as warm starts; across precisions and backends refused and admitted as warm starts. On AMD `b92050d` in single precision (LUMI package `lumi_ho` q1: split runs, changes of grid, odd checkpoints exact; T19 -> Tg not bitwise); **`7b577f0` on MI250X GCDs, ROCm 6.3.4 (LUMI package `lumi_ho2`, jobs 24607713 and 24607938): split runs at 1 GCD and `2x2x2`, 1 GCD -> `2x2x2`, `2x2x2` -> `1x1x2`, odd checkpoints 105 -> 200 and -> 199, 1 GCD -> `2x2x4`, `2x2x4` -> 1 GCD and -> `4x2x2` over two nodes exact in single (T19), double and mixed precision (Tg) (`taylorgreen.dat` as at second order); every ordered pair of T19, Tg, Sg in single precision byte-identical, also 1 GCD -> `2x2x2` and `2x2x4` -> `4x2x2` across layouts and from an odd checkpoint; a file of `b92050d`: not bitwise in single and double precision, bitwise in mixed precision on that deck**; **the numerical revision (build bit 24, 2026-12-18, jobs r3_X 1374438, r3_V3 1374435): the files of `7b577f0` (every layout) and of `b92050d` (S19, Tg), single, double and mixed precision, `cuda_cpp` with both hosts and HIP for NVIDIA, refused by the current revision with X4d (exit status 2, run directory unchanged), their warm start admitted and, for `7b577f0`, byte-identical to its uninterrupted run but for bit 24; the files of the current revision refused by the readers of `7b577f0`, `b92050d`, `development` (CUDA Fortran), `v1.2.1` and `9e5b129` (exit status 2) and admitted as warm starts; CUDA Fortran and the second order byte-identical to `development`, restarts across the two in both directions exact**; **the final candidate `0e035f9` on MI250X GCDs, ROCm 6.3.4 (LUMI package `lumi_ho3`, jobs 24622889 and 24622977, 2026-12-19; its device code identical to `7b577f0`): build word `0x01020810` in every file; split runs at 1 GCD and `2x2x2`, 1 GCD -> `2x2x2`, odd checkpoint 105 -> 200 exact in single, double and mixed precision (default Tg; double precision 1 GCD -> `2x2x2`: `taylorgreen.dat` within its bound); Tg -> T19, T19 -> Tg, Tg -> Sg exact; single precision Tg 1 GCD -> `2x2x4`, `2x2x4` -> 1 GCD and -> `4x2x2` over two nodes exact, the checkpoint of 16 ranks equal to that of 1 GCD; the six authentic checkpoints of `7b577f0` (`lumi_ho2`) refused with X4d alone (exit status 2 on one rank; on 16 ranks the abort status 255 of LUMI, section 4), their warm start bitwise on the 20 arrays and, 100 steps on, equal to the authentic step 200 but for bit 24 on 1 and 16 GCDs; a file of `b92050d` refused and admitted as a warm start; a file of `0e035f9` refused by `7b577f0` and admitted as a warm start**; **the twelve authentic AMD checkpoints of `7b577f0` and `0e035f9` read on A30 GPUs (job r4_K 1375126, 2026-12-19): the exact restart refused by `cuda_cpp` with both hosts, HIP for NVIDIA and CUDA Fortran of the current revision and of `7b577f0` (X4c, and the line of bit 24 exactly where the bits of file and reader differ; exit status 2, run directory unchanged), the warm start bitwise on the 20 arrays of both buffers, 100 steps on within 141 ulp of the scale of the AMD step 200 in single and double precision and byte-identical to it in mixed precision** |
| host compiler of the C++ build (no build bit: the file records neither the compiler nor `Ekin0`; section 2): the build without OpenACC and CUDA Fortran ([`CUDA_CPP_BACKEND.md`](CUDA_CPP_BACKEND.md), Build without CUDA Fortran) with nvfortran 24.3 (HPC-X) and with gfortran 12.2.1 (Open MPI 4.1.6), linked with the same backend objects; Taylor-Green D3Q19 single precision with a body force, checkpoints at the even step 104 and at the odd step 105 (time limit), continued to steps 200 and 199 (time limit), `lrestart_full` `.true.` and `.false.`, pairs within and across the compilers; `64^3` at 1 rank, `1x1x2`, `2x2x1` on one node, and on two nodes with 8 ranks `64^3` as `2x2x2` and `64x64x128` as `1x1x8` | - | every continuation (96 on one node, job 1371815 on `eea7bac`; 64 on two nodes, job 1371916 on `3dbbcfd`): restart file byte-identical to the uninterrupted run of the writer, in both directions, no `RESTART` line; `taylorgreen.dat` byte-identical within one compiler, and across the compilers identical up to the checkpoint and then scaled by a constant factor (`Ekin0` recomputed by the continuing build: 1 -/+ 9.4e-8 on `64^3`, 9.8e-8 on `64x64x128`); on two nodes a checkpoint of either build continued by both gives byte-identical restart files and 3D frames |
| fresh runs (no restart) | fields, frames and `.dat` files bit-identical to the code before this change | - |

The `obst` deck holds NaN that no fluid node reads and that every version writes: in the restart
files of `v1.1.2`, of the code before this change and of this branch (plain builds), the moments
are NaN on all 96 nodes of the internal block, 80 of which have fluid neighbours, and `phi` on its
16 inner nodes. The comparisons accept a non-finite value only on solid nodes (the 224 solid nodes
of that deck: the block and the two walls) and only when both runs hold the same bits there;
anywhere else a non-finite value is a failure even when both runs hold it.

The smoke suite (`tests/run_smoke_tests.py`) checks, on the serial build, split runs of four
benchmark cases and of the ordinary run without `DOBENCHMARK` against their uninterrupted runs
([`SMOKE_TEST_SUITE.md`](SMOKE_TEST_SUITE.md)).

## 8. Inspecting a file

`tests/restart_v2.py` is the reference reader of the format (Python 3, numpy):

```bash
python3 tests/restart_v2.py info output/restart.raw             # trailer, ids, scalars
python3 tests/restart_v2.py info old.raw --nf 10 --grid 64 64 64 # a v1.1.2 file
python3 tests/restart_v2.py compare a/output/restart.raw b/output/restart.raw
python3 tests/restart_v2.py selftest
```

`compare` checks every array, the mask and the trailer bit by bit and fails on any non-finite
value.
