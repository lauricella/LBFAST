# Decomposition tests

`tests/run_decomposition_tests.py` checks quantitatively that the result of a run does not depend on the MPI
process grid: each configuration runs on one rank and on several grids, and the states are compared bit for bit.
It was added after a defect that no earlier test could see: with half-precision storage (`MIXEDPRC`, `STRPRC 2`)
the halo exchanges used `MPI_REAL2`, which some Open MPI builds define with size 0, so on more than one rank no halo
value moved, without any error (corrected in 2026-12, `README.md`, "Half-precision storage on more than one rank").
The split-run and restart tests compared runs on the same grid, which were equally wrong, and the smoke suite's
qualitative checks (a positive pressure jump, a decaying energy, a symmetric profile) passed with wrong physics.
These tests compare every grid with one rank.

```bash
python3 tests/run_decomposition_tests.py                     # smoke tier: 3 configurations, 2 GPUs, a few minutes
python3 tests/run_decomposition_tests.py --tier extended     # 25 configurations, up to 4 ranks (4 GPUs)
python3 tests/test_decomposition_tests.py                    # unit tests of the comparisons (no GPU)
```

One rank per GPU (`mpirun`, every rank sees every GPU; `--launcher srun` for Slurm launches). Each configuration
is built with an MPI Make target (default `nvfortran-mpi`) in its own copy of the sources under the output
directory (default `tests/results/decomposition`): the repository and its `defines.h` are not modified. Options:
`--config TEXT` (only configurations whose name contains it), `--max-ranks`, `--make-target`, `--make-arg`
(for instance `LBFAST_BACKEND=cuda_cpp`), `--launcher`, `--launcher-arg`, `--build-jobs`, `--timeout`,
`--no-negative`, `--output`. Exit status 0 when every test of the tier passes and the negative control fails as it
must.

## 1. Categories, reported apart

| category | what is checked | criterion |
|---|---|---|
| `TRANSPORT` | the MPI datatypes of the halo exchanges, with `tests/mpi_datatype_probe.F90` on two ranks (host buffers): the 2-byte storage type (`MPI_Type_contiguous(2, MPI_BYTE)`), `MPI_REAL`, `MPI_DOUBLE_PRECISION`, `MPI_INTEGER1` | size and extent of one element, lower bound 0; all 65,536 binary16 patterns, binary32 and binary64 patterns of every exponent (zeros, subnormals, infinities, quiet and signalling NaNs, both signs) and the 256 int8 values arrive bit for bit with the expected byte count, sent as `n` elements and as one contiguous type of `n` elements. `MPI_REAL2` is only reported |
| `DECOMPOSITION` | each grid against one rank: the fields, i.e. every array and the solid mask of `output/restart.raw` (written whole, `lrestart_full`) and every RAW frame (3D and planes) | bit for bit |
| `METADATA` | each run, one rank included: every `.xdmf` file against its RAW file; each grid against one rank: the `.xdmf` files | the dimensions of the frame or plane the file name gives, the RAW size equal to the declared dimensions times the precision (item by item for the per-rank files of `AVOIDMPIIO` builds), `Endian` the byte order of the host; byte-identical to one rank (section 3) |
| `DIAGNOSTICS` | each grid against one rank: the `.dat` files | the same rows, columns and step column; their values reported with the column that differs most, not judged (section 3) |
| `RESTART` | a checkpoint written on one grid and continued on another, against the uninterrupted one-rank run | restart arrays, mask and the RAW frames of both runs bit for bit |
| `NEGATIVE` | the comparison applied to a build whose halo messages of the moments are empty | the comparison must FAIL (section 4) |
| `STABILITY` | each run: exit status, the step reached, every value of the restart arrays and frames | status 0, the expected step, no NaN or infinity |
| `ACCURACY` | - | not judged: one row `NOT RUN` that says so |

Accuracy against analytic solutions is not judged here: it is the task of `tests/run_smoke_tests.py`,
`tests/run_full_validation.py` and the validation drivers, and their tolerances are unchanged. The four questions stay separate: a run can be identical on
every grid and inaccurate, or accurate on one rank and decomposition-dependent.

## 2. Why bit for bit

A node is updated from its neighbours only, the halo messages carry the stored values unchanged (contiguous MPI
datatypes of the storage kind, no conversion), and in the cases of the matrix no global reduction feeds back into
the fields. The arithmetic of each node is therefore the same on every grid, in every precision, 2-byte storage
included: the state must be bit for bit the same. One differing bit is a `FAIL`, with the first array that differs,
the number of nodes, the largest difference and the first node.

A `PASS` needs more than a run that ended: a restart file with all its arrays and the RAW frames must have been
compared, and the one-rank state must have changed during the run (the last frame differs from the first), since a
missing halo exchange could not change a state that does not change.

## 3. Diagnostics and metadata

- The `.dat` files hold diagnostics computed from global sums over the ranks (the Taylor-Green kinetic energy in
  real64, the Laplace pressure jump, ...). The order of a reduction over the ranks changes the last digits of a sum,
  not the fields: with the fields identical, a difference in a `.dat` file can only come from the order of the sums.
  Their largest difference, relative to the largest value of its column, is reported with the name of that column
  (for example `taylorgreen.dat 1.1e-11 (column 2)`) and never decides a `PASS`; a different number of rows or
  columns or another step column is a `FAIL` (a different schedule, not rounding). `time.dat` (timings) and the
  logs are not compared. A ratio of order one is possible in a column whose exact value is zero or nearly zero:
  `capillary_wave.dat` reports up to 1.1 in `eta_sin`, the projection of the interface on `sin(k x)`, zero by
  symmetry for the `cos(k x)` initial mode (a sum of 16,384 terms with `sum |x|` = 4e4 and an exact value of 1e-13),
  and, in `PRC 4` builds, in `mass_error` (one unit in the last place of a real32 mass of 8192). The terms rebuilt
  from the RAW frames, identical on every grid, and the written values within the a priori bound of a sum of `n`
  terms in any order show that this is the rounding of the sums, not a defect (2026-12 analysis, `LBFAST_ai`
  `capwave_diag_2026-12/CAPILLARY_WAVE_DAT.md`).
- The `.xdmf` files are metadata (global dimensions, number type and precision, byte order, the name of the RAW
  file). Each one is checked against the RAW file it names, in every run: the dimensions those of the field its
  name gives (`out_<var>_<frame>`: `lz ly lx`; a plane `out_<d>_<p>_<var>_<frame>`: 1 along its normal axis `d`;
  a last dimension 3 for the velocity), the size of the RAW file the product of the declared dimensions and the
  precision, item by item in the per-rank collections of `AVOIDMPIIO` builds, and `Endian` the byte order of the
  host, without white space. The `.xdmf` of a grid must then be byte-identical to that of one rank. Any difference
  is a `METADATA` failure, reported with the value of one rank and that of the grid; the fields keep their own
  verdict.
- These checks found two defects of the writers, corrected in 2026-12 (`print_module.f90`, `mpi_module.f90`): the
  `.xdmf` of a 2D plane written through MPI-IO declared the dimensions `0 0 0`, or those of an earlier plane, when
  rank 0 held no part of the plane (rank 0 writes it, with a global size that was set only on the ranks holding the
  plane; the obstacle case, plane `y = 33`, on 2x2x1 and 1x2x2); and the `Endian` attribute was missing in the
  MPI-IO and per-rank writers and written after a line break by the one-rank plane writer. Every writer now
  declares the byte order of the host (`lelittle`), which is that of the RAW data (MPI-IO `native` representation,
  unformatted stream writes). The RAW data are unchanged.
- The trailer of the restart file holds scalars that are global sums (the phase-mass target): they are not compared
  as fields.

## 4. Negative control

The test must show that it would see a missing halo exchange. `NEGATIVE` builds the Taylor-Green configuration
(D3Q19, `PRC 4`) from a scratch copy of the sources in which the halo datatypes of the moments (family `b` of
`mpi_module.f90`) are created with 0 elements: their messages move nothing, as the 2-byte `MPI_REAL2` of size 0 did
before the correction, while the start-up checks of the datatypes still pass (a type of 0 elements has the expected
size, 0). The run ends normally, with finite values; the comparison with one rank must `FAIL`. If it passed, the
comparison would be blind and the whole report is `FAIL`. The repository is not modified.

## 5. Configurations

Smoke tier (default, 2 GPUs): grids `1x1x2` and `2x1x1`; restart `1x1x2 -> 2x1x1`; negative control at `1x1x2`.

| name | case | lattice | precision |
|---|---|---|---|
| `tg_q19_p4s4` | Taylor-Green `32^3`, body force along x, y, z, 40 steps | D3Q19 | FP32 |
| `lap_q27ho_p8s8` | static drop, two components, CSF, `32^3`, 40 steps | D3Q27 high order | FP64 |
| `lap_q27ho_p8s2` | the same | D3Q27 high order | `MIXEDPRC`, FP64 arithmetic, 2-byte storage |

Extended tier (up to 4 GPUs): the smoke configurations and, on the grids `1x1x2`, `2x1x1`, `1x2x1`, `2x2x1`, `1x2x2`,
`1x1x4` that cut the domain into 8x8x8 tiles (the others are reported `NOT RUN`):

| case | configurations (lattice, `PRC`, `STRPRC`) |
|---|---|
| `tg`: Taylor-Green with a three-axis force | D3Q19 FP32, FP64, `MIXEDPRC` 8/4, 8/2, 4/2; D3Q27 high order FP64, 8/2; D3Q27 FP32; D3Q15 FP32 |
| `rnd`: random `p*`, `u`, `v`, `w` read from RAW files (`lreadinit`), force along x, y, z | D3Q19 FP32, 4/2; D3Q27 high order 8/2 |
| `lap`: static drop (two components) | D3Q19 FP32; D3Q27 high order FP64, 8/4, 8/2 |
| `gen`: two moving droplets without `DOBENCHMARK` | D3Q27 high order FP64, 8/2 |
| `cap`: planar capillary wave | D3Q27 high order FP64 |
| `obs`: two components, a solid block on the rank cuts, walls on z, contact angle 60 | D3Q27 high order FP64, 8/2 |
| `poi`: forced Poiseuille flow between walls | D3Q27 high order FP64, 8/2 |
| `of`: open faces (inlets x-, y-, outlets x+, y+), a perturbed stream read from RAW files | D3Q27 high order FP64, 8/2 |

Restart across grids (extended): `tg` D3Q19 FP32 `1x1x2 -> 2x1x1` and `1x1x1 -> 2x2x1`, `tg` D3Q19 4/2
`2x2x1 -> 1x1x2`, `lap` D3Q27 high order 8/2 `1x1x1 -> 1x2x2`, `obs` D3Q27 high order FP64 `2x1x1 -> 1x1x2`.

The C++ backends can be tested with `--make-arg LBFAST_BACKEND=cuda_cpp --config tg_q19_p4s4 --config
rnd_q19_p4s4` (the configurations they support).

Not in the matrix, because a global sum feeds back into the fields and the state then depends on the order of the
sum over the ranks: `llagrange` (the Lagrange multiplier of the phase mass), `BCPHIFLUX` (the inflow of `phi`), the
initial condition of `LAMBTEST` (a viscosity computed from global sums). For them the metric is defined but not
implemented: the fields bit for bit identical up to the first step at which the sum acts, and the scalar of the sum
(for `llagrange` the multiplier `lambda`) within the a priori bound of a real64 sum of `n` terms in any order,
`|delta| <= 2 gamma_n sum|x_i|` with `gamma_n = n u / (1 - n u)`, `u = 2^-53`; after it, a growth of the
difference that stays below the difference between two orders of the same sum on one rank.

## 6. Cost and present outcome

Measured on one node with four A30 GPUs (2026-12-16): the smoke tier, 4 builds in parallel and 15 runs, 56-74 s
of wall time, all 30 tests `PASS`; the extended tier, 23 builds (8 in parallel) and about 170 runs, 400-520 s, every
`DECOMPOSITION`, `RESTART`, `NEGATIVE`, `STABILITY` and `DIAGNOSTICS` test `PASS`, 15 grids `NOT RUN` (they do not
cut those domains into 8x8x8 tiles), and four `METADATA` failures: the `.xdmf` of the plane `y = 33` of the
obstacle case on 2x2x1 and 1x2x2 declares the dimensions `0 0 0` (section 3; the RAW plane is bit for bit right).
With `--make-arg LBFAST_BACKEND=cuda_cpp --config tg_q19_p4s4`: every test `PASS` (44 s).
