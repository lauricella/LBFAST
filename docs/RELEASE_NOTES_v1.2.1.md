# LBFAST v1.2.1: Changes Since v1.2.0

This document summarizes the changes included in LBFAST `v1.2.1`, released on 16 December 2026,
relative to the `v1.2.0` release (tag `v1.2.0`, commit `c2f553e`).

## Release scope

LBFAST `v1.2.1` is a correction release. It corrects one defect: with half-precision storage
(`MIXEDPRC` with `STRPRC 2`), a run on more than one MPI rank with an MPI library whose
`MPI_REAL2` is not a 2-byte datatype exchanged no halo value, without any error, and its results
are wrong. Nothing else changes: the input, the outputs, the restart format and the results of
every other configuration are those of `v1.2.0`, bit for bit (verification below).

## The defect

**Which runs are affected.** All of the following must hold:

- the build uses half-precision storage: `MIXEDPRC` and `STRPRC 2` in `defines.h` (a manual edit:
  neither `compile.sh` nor the CMake presets build it, and no test suite of the release uses it);
- the run uses more than one MPI rank;
- the MPI library defines the Fortran datatype `MPI_REAL2` with a size other than 2 bytes.

`MPI_REAL2` is an optional datatype of the MPI standard. Open MPI builds whose configure found no
Fortran `REAL*2` define it with size 0: the contiguous halo datatypes built on it then have size
0, commit without error, and every halo message of the stored fields (moments, `phi`, auxiliary
fields, forces) moves 0 bytes and reports success. This was measured on both MPI installations of
the test cluster (HPC-X 2.17.1 of the NVIDIA HPC SDK 24.3, Open MPI 4.1.7a1, and Open MPI 4.1.6).
An MPI library without `MPI_REAL2` (Cray MPICH, for instance) does not compile such a build. An MPI
library whose `MPI_REAL2` has size 2 moved the halos correctly: runs with it are not affected by
this defect.

Not affected: one-rank runs (no halo message); every build with 4- or 8-byte storage (`PRC 4`,
`PRC 8`, `MIXEDPRC` with `STRPRC 4`), which uses `MPI_REAL` or `MPI_DOUBLE_PRECISION`, the default
builds and the executables of `compile.sh` and of the CMake presets included.

**Versions.** Every release since half-precision storage was introduced (February 2026):
`LBFAST_v1.0.0`, `v1.0.1`, `v1.0.2`, `v1.0.3`, `v1.1.0`, `v1.1.1`, `v1.1.2` and `v1.2.0`.

**What an affected run does.** The ghost layers of every rank keep their initial values (or the
last values written in them by a local boundary routine): each sub-domain evolves next to stale
neighbours, and the error spreads through the whole domain. On the test cluster, a Taylor-Green
run (`64^3`, D3Q19, `MIXEDPRC PRC 4 STRPRC 2`, 200 steps) gives `log(E/E0) = -1.227` on 1x1x2 ranks
and `-0.876` on 2x1x1 against `-0.479` on one rank, and almost every node differs from the
one-rank run; the Taylor-Green validation of the documentation (`128^3`, D3Q27 high order,
`PRC 8 STRPRC 2`) gives a viscosity error of 311 % on 1x1x2 ranks against 4.2 % on one rank. A run
can therefore look plausible (finite values, decaying energy) and still be wrong. Split runs on the
same process grid agree with each other, so restart tests did not detect it either.

**How to check an MPI installation.** Compile and run this program with the MPI Fortran compiler
and launcher used for LBFAST:

```fortran
program check_mpi_real2
  use mpi
  implicit none
  integer :: ierr, nbytes
  call MPI_Init(ierr)
  call MPI_Type_size(MPI_REAL2, nbytes, ierr)
  print '(a,i0,a,i0)', 'MPI_Type_size(MPI_REAL2) = ', nbytes, ' bytes, MPI error ', ierr
  call MPI_Finalize(ierr)
end program check_mpi_real2
```

`mpif90 check_mpi_real2.f90 -o check_mpi_real2.x && mpirun -np 1 ./check_mpi_real2.x`. A size of
2 with error 0: that installation was not affected. Any other size, or an error: `STRPRC 2` runs
on more than one rank with that installation were affected. If the program does not compile, the
installation has no `MPI_REAL2` and could not build `STRPRC 2`.

## The correction

Only `mpi_module.f90` changes (the change of the development branch, commit `c980614`, applied to
`v1.2.0`):

- for `STRPRC 2` the storage datatype is `MPI_Type_contiguous(2, MPI_BYTE)`, committed after
  `MPI_Init`: the halos move the 2-byte representation of each value unchanged. The storage kind is
  only transported (every MPI reduction uses the arithmetic kind, and the restart file converts to
  4 or 8 bytes first), so moving bytes is exact; `MPI_REAL2` is no longer used;
- at start-up the datatypes of the arithmetic kind, of the storage kind and of `isfluid`
  (`MPI_INTEGER1`, also optional in the standard) are checked: `MPI_Type_size` and
  `MPI_Type_get_extent` must give one element of the kind with lower bound 0; every halo datatype is
  created by one routine that checks every MPI status and its size and extent. A mismatch prints
  the sizes found and stops every rank through `MPI_Abort` with exit status 6;
- the halo datatypes and the 2-byte type are freed before `MPI_Finalize`.

The `MPI_REAL`, `MPI_DOUBLE_PRECISION` and `MPI_INTEGER1` paths keep their datatypes; for them only
the checks and the release are new.

## Checkpoints of affected runs

A checkpoint (`output/restart.raw`) written by an affected run holds a state computed with stale
halos. **Loading it with `v1.2.1` does not make it valid**: the continuation is correct
arithmetic on a wrong state, and its results remain wrong. Nothing in the file tells such a
checkpoint apart from a good one (the format, the build word and the trailer are unchanged). Discard
it and repeat the run from its initial condition with `v1.2.1`, or from a checkpoint written by a
one-rank run, which is not affected.

## Correction of the `v1.2.0` release notes

`RELEASE_NOTES_v1.2.0.md`, section "Exact restart (format 2)", lists split runs "on one node with
A30 GPUs, 1 and 2 ranks ... in 8-, 4- and 2-byte storage". The 2-byte storage was verified on one
rank only; on two ranks it would have passed as well, because a split run on the same process grid
equals its uninterrupted run, both wrong. `RESTART.md` (section 7) now records the two-rank
verification made with `v1.2.1`.

## Status of half-precision storage after `v1.2.1`

`STRPRC 2` remains **experimental**. After the correction:

- the MPI transport of the 2-byte values is qualified: all 65,536 binary16 bit patterns are
  delivered bit for bit, with host and GPU buffers, on one node and across two nodes, with both MPI
  installations of the test cluster;
- the result does not depend on the process grid in the cases verified (below): bit for bit equal
  to the one-rank run;
- the restart is verified: split runs and changes of process grid continue bit for bit;
- the scientific accuracy of 2-byte storage is **not qualified**. On the Taylor-Green validation
  of the documentation (`128^3`, 2000 steps, criterion 3 %) the viscosity error is 4.2 % with
  `MIXEDPRC PRC 8 STRPRC 2` (D3Q27 high order) and 4.8 % with `MIXEDPRC PRC 4 STRPRC 2` (D3Q19),
  against 1.65 % and 1.67 % with 4- or 8-byte storage, on one rank as on several; the relative change of the stored fields per step is
  there of the order of the binary16 rounding. Mass conservation of the phase field and steady
  states are also affected by the 2-byte rounding. Use 2-byte storage only after checking it on the
  case at hand.

## Upgrade notes

- No input, output or restart-format change; no build option changes.
- Builds with 4- or 8-byte storage give the same results as `v1.2.0`, bit for bit.
- `STRPRC 2` runs on more than one rank with an MPI library whose `MPI_REAL2` is not a 2-byte type
  change their results: they are now equal to the one-rank run.
- If an MPI datatype of the build does not have the size of its kind, the run now stops at start-up
  with a line `ERROR: MPI datatype of the ... kind ...: size ... bytes, ...; expected size and
  extent ...` and exit status 6, instead of running.
- Restart files are exchanged between `v1.2.0` and `v1.2.1` in both directions; the caveat on the
  checkpoints of affected runs applies.

## Verification

Run on the code of the candidate (`12e3a0d`; the later commits change documentation only), each tree built from a
`git archive` in node-local scratch, on nodes with NVIDIA A30 GPUs (one rank per GPU), NVIDIA HPC SDK 24.3 with
HPC-X 2.17.1, `GPUCC=80`, against `v1.2.0` built and run the same way and against the results of the `v1.2.0`
release checks.

| Check | Result |
|---|---|
| The defect and its correction (Taylor-Green `64^3`, D3Q19, `MIXEDPRC PRC 4 STRPRC 2`, 200 steps) | `v1.2.0` on 1x1x2 and 2x1x1: almost every node differs from one rank; `v1.2.1` on 1x1x2, 2x1x1, 2x2x1, 1x1x4, 2x1x2: restart file identical to one rank; one rank: `v1.2.0` and `v1.2.1` identical |
| Halo messages (test-only instrumentation, 2x2x1) | `v1.2.0`: 0 bytes received of 35,022,240 in the moments; `v1.2.1`: every byte received in every family, no stale value |
| Transport of the 65,536 binary16 patterns, host and GPU buffers, both MPI installations, 2 and 4 ranks | bit-identical, the expected byte count |
| Half-precision storage on several grids (uniform flow, random fields with a force along three axes, Laplace with two components, an obstacle on the rank cuts with walls, Poiseuille between walls) | restart file identical to one rank on every grid tested, up to 4 ranks |
| Across two nodes (4 ranks, 2 per node, InfiniBand) | transport bit-identical (host and GPU buffers, both MPI installations); Taylor-Green 1x1x4, the obstacle case 2x2x1 and Laplace 2x2x1 with `STRPRC 2`, and Taylor-Green `PRC 4` 1x1x4: restart file identical to one rank; `v1.2.0` with `STRPRC 2`: different on almost every node |
| Restart with `STRPRC 2` (split, and continued on another grid) | identical to the uninterrupted runs |
| Datatype of size 0 put back (negative control, test only) | every rank stops at start-up with the `ERROR: MPI datatype` line and exit status 6 |
| 4- and 8-byte storage (`PRC 4`, `PRC 8`, `MIXEDPRC 4/4`, `MIXEDPRC 8/4`), one and two components, 1, 2 and 4 ranks | identical to `v1.2.0`, byte for byte |
| `compile.sh` executable matrix | 24 of 24 executables, identical byte for byte to those of `v1.2.0` on the benchmark decks |
| `compile_cmake.sh` executable matrix | 24 of 24 executables, identical byte for byte to those of `make` |
| Smoke suite (from a clean build, also on the final commit) | `6 passed, 0 failed`, every metric identical to the `v1.2.0` release run |
| Rank-layout regression with an obstacle (`tests/run_obstacle_decomposition.py`) | `PASS`: `2x1x1` and `1x1x2` against one rank |
| Complete suite, 1, 2 and 4 ranks | `5 passed, 0 failed` at each, metrics identical to the `v1.2.0` release at all written digits |
| Taylor-Green validation `128^3` (D3Q27 high order) with `MIXEDPRC PRC 8 STRPRC 2` | viscosity error 4.2 % on one rank and on 1x1x2 (identical states; `v1.2.0` on 1x1x2: 311 %); with 4- and 8-byte storage 1.65 %, as `v1.2.0` |
| `defines.h` | restored to the documented default after every suite |

Not covered: MPI libraries other than HPC-X 2.17.1 and Open MPI 4.1.6 (with the solver: HPC-X only), GPUs other
than the A30, more than four ranks on one node.

## Release checklist

Before publishing the `v1.2.1` tag:

- run the smoke suite from a clean build;
- run the complete suite on at least one supported NVIDIA GPU, at one and at two ranks;
- run the rank-layout regression with an obstacle (`tests/run_obstacle_decomposition.py`);
- build the `compile.sh` and `compile_cmake.sh` executable matrices;
- confirm that `defines.h` is restored to the documented default;
- confirm that this document matches the final release commit;
- fast-forward `main` to the validated commit and create the `v1.2.1` tag on it;
- archive the release and record its DOI.
