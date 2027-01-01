# C++ CUDA backend: fused kernel, halo exchange, device fields, build without OpenACC and CUDA Fortran, HIP

## Purpose

LBFAST runs on NVIDIA GPUs through CUDA Fortran kernels and OpenACC
directives. To reach AMD (HIP) and Intel (OpenCL) GPUs, the plan is to keep
the Fortran code as the host, which runs the time loop, the MPI exchanges and
the output, and to move the GPU kernels into C++ backends behind a common C
interface, as OpenMM does with its CUDA, HIP and OpenCL platforms.

This document describes the first steps, for one family of configurations,
the second-order kernel in single precision (D3Q19 first, D3Q15 and D3Q27
since 2026-12-15, [Lattices](#lattices)), selected with a build option:

1. the second-order fused collide-and-stream kernel `fused_LB_kernel` of
   `lb_cuda_fused_module.f90`, ported to CUDA C++;
2. the halo exchange of the moments: the backend owns the exchange buffers and
   does the packing, unpacking and periodic copies, while Fortran keeps the
   decomposition and the MPI communication
   ([Halo exchange of the moments](#halo-exchange-of-the-moments));
3. the device fields: a context of the backend owns the device memory of the
   moments, of `isfluid`, `forces` and of the output arrays, and computes the
   output arrays; Fortran keeps the host arrays and moves data only through
   whole-field transfers by identifier, and no OpenACC construct names a field
   any more ([Device fields](#device-fields));
4. the build without OpenACC: the GPU of each rank is counted, selected and
   described through a device interface of the backend, and the `cuda_cpp`
   build compiles and links without `-acc`
   ([Build without OpenACC](#build-without-openacc));
5. the build without CUDA Fortran: the host side of the fused step is standard
   Fortran, no CUDA Fortran source is compiled, the executable links the static
   CUDA runtime, and the host code builds with nvfortran without `-acc` and
   `-cuda` or with gfortran
   ([Build without CUDA Fortran](#build-without-cuda-fortran));
6. the HIP backend: the same sources compiled for AMD GPUs through HIP, an
   experimental backend qualified on AMD MI250X GPUs for the scope below
   ([HIP backend](#hip-backend)).

The default build still uses CUDA Fortran and is unchanged.

## Scope

| Item | C++ backend (`LBFAST_BACKEND=cuda_cpp`) |
|---|---|
| Lattice | `LATTICE 15`, `19` or `27`, with the second-order kernel ([Lattices](#lattices)); EXPERIMENTAL since 2026-12-19: `LATTICE 27` with `HIGHORDER`, the high-order D3Q27 kernel, qualified within the scope of [High order](#high-order-experimental) |
| Precision | `PRC 4` without `MIXEDPRC` (storage and arithmetic in single precision; qualified, the default); EXPERIMENTAL since 2026-12-17: `PRC 8` (double precision) and `PRC 8` `MIXEDPRC` `STRPRC 4` (8-byte arithmetic, 4-byte storage), qualified within the scope of [Precisions and compute geometries](#precisions-and-compute-geometries-experimental) |
| Flow | one component without internal obstacles, that is with `FUSED_MOMENTS` (`noTWOCOMPONENT`, `noDENSRATIO`, `noCSF`, `noINTERNAL_OBSTACLES`, no `MULTIHIT`); EXPERIMENTAL since 2026-12-31: `MULTIHIT` with the moment kernel, second order only, qualified within the scope of [Moment kernel](#moment-kernel-experimental); with the high order on the branch `cpp-highorder-multihit` (EXPERIMENTAL, since 2027-01-01, verified on NVIDIA A30 GPUs, not yet on AMD: [High order with `MULTIHIT`](#high-order-with-multihit-experimental-branch-cpp-highorder-multihit)) |
| Other macros | no `BOUNCE_BACK`, no `SMAGORINSKI` |
| Tiles | `GPUTILEX = GPUTILEY = GPUTILEZ = 8` |
| Domain | fully periodic (`pbc_x = pbc_y = pbc_z = 1`), no solid node (`isfluid = 0`) |
| Ported | `fused_LB_kernel` and its setup (dynamic shared memory, carveout); the halo exchange of the moments (`hfields`): buffers, packing, unpacking, periodic copies; the device memory of `hfields_flip`, `hfields_flop`, `isfluid`, `forces`, `rhoprint`, `velprint` and their transfers; the output arrays (`copy_print`) |
| Not ported | every other kernel (compiled, not called in this configuration), the OpenACC data region of the other arrays (scalars, tables, the buffers of the other halo exchanges), the other halo exchanges (not used in this configuration, except that of `isfluid`, done on the host), the writers of the output and of the restart file (host code) |

The build stops for any other configuration (see [Building](#building)), and a
run that is not fully periodic, or whose `isfluid` has a solid node (for
instance read from `isfluid.raw`), stops at start-up with a message.

## Building

The option `LBFAST_BACKEND` selects the backend of the fused kernel:
`cuda_fortran` (the default) or `cuda_cpp`. It is set in both build systems,
which read the sources and flags of the backend from `lbfast_build.mk`.

With `make`, set the configuration in `defines.h` (for example `LATTICE 19`,
`PRC 4`, `STRPRC 4`, `noMIXEDPRC`, `noTWOCOMPONENT`, `noDENSRATIO`, `noCSF`,
and `TAYLORGREEN` for the Taylor-Green vortex) and build with

```bash
make clean
make nvfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp
```

The other `make` targets accept the option in the same way. With CMake:

```bash
cmake -S . -B build_cpp -DGPUCC=80 -DLBFAST_BACKEND=cuda_cpp \
  -DLBFAST_USE_DEFINES_H=OFF -DLATTICE=19 -DHIGHORDER=OFF -DTWOCOMPONENT=OFF \
  -DDENSRATIO=OFF -DCSF=OFF -DPRC=4 -DSTRPRC=4 -DMIXEDPRC=OFF -DTAYLORGREEN=ON
cmake --build build_cpp -j 8
```

`cuda_cpp` compiles `backends/cuda/lbfast_fused_cuda.cu` with `nvcc` (variable
`NVCC`, default `nvcc` from the PATH), with the optimisation flags of the
build type and the options `LBFAST_NVCC_*` of `lbfast_build.mk`, the
counterparts of the CUDA Fortran ones. `nvcc` is the supported compiler of the
backend; `nvc++` and the builds without fused multiply-add are verification
builds ([Verification builds](#verification-builds)).

| CUDA Fortran (`nvfortran`) | C++ backend (`nvcc`) |
|---|---|
| `-O3` | `-O3` |
| `-gpu=cc80` | `-arch=compute_80 -code=sm_80` (`-arch=all` with `GPUCC=all`) |
| `-gpu=lineinfo,ptxinfo` | `-lineinfo -Xptxas -v` |
| `-gpu=maxregcount:64` | `-maxrregcount=64` |
| fused multiply-add on (default at `-O3`), no flush to zero, no fast math | `--fmad=true`, `--ftz=false`, `--prec-div=true`, `--prec-sqrt=true` (the defaults) |

It also defines `LBFAST_CUDA_CPP` for every Fortran and CUDA source. Since
step 5 `cuda_cpp` compiles no CUDA Fortran source and gives no Fortran source
`-acc`, `-cuda` or a GPU option; the executable is linked by the Fortran
compiler with the static CUDA runtime of the toolkit of `nvcc`
([Build without CUDA Fortran](#build-without-cuda-fortran)), and CMake is told
not to add a second copy (`CMAKE_CUDA_RUNTIME_LIBRARY None`). The runtime is
therefore always that of the `nvcc` that compiled the backend; the installed
driver must support it. At start-up rank 0 prints the CUDA version the backend
was compiled with and the version of the runtime in the executable, and the run
stops if the first is newer.

`LBFAST_NVTX=1` (`make`) or `-DLBFAST_NVTX=ON` (CMake) adds NVTX ranges to
the host functions of the halo exchange of the backend, for Nsight Systems.
It is off by default: the ranges use the header-only NVTX 3 of the CUDA
toolkit (and `libdl`), and nothing in the common C interface depends on it.

Configurations outside the [Scope](#scope) stop the build with a message from
`backends/lbfast_backend_check.h`, which is included by the sources of
`backends/cuda/` and by `backend_driver_module.f90`. For example, with the
default `defines.h` (two components, high-order D3Q27, double precision) the
first message is (until 2026-12-19 it was the message refusing `HIGHORDER`)

```text
#error "LBFAST_BACKEND=cuda_cpp supports only one-component flows without internal obstacles
(FUSED_MOMENTS) so far; use LBFAST_BACKEND=cuda_fortran (the default)."
```

The other messages cover a lattice other than 15, 19 and 27, double and mixed
precision, two-component flows and internal obstacles, `BOUNCE_BACK` and
`SMAGORINSKI`, and tiles other than `8 x 8 x 8`. An unknown value of the option stops `make` and the CMake
configuration with `LBFAST_BACKEND must be cuda_fortran (the default) or
cuda_cpp`.

## Design

| File | Content |
|---|---|
| `backends/lbfast_backend.h` | C interface between the Fortran host and the backends, with its conventions |
| `backends/lbfast_backend_check.h` | Configurations accepted by the backend; build errors for the others |
| `backends/cuda/lbfast_fused_cuda.cu` | CUDA kernel, launcher, setup, interface probe |
| `backends/common/fused2_stages_c.h` | Gather stages in C, generated by `gen_fused2_stages.py` |
| `backends/cuda/lbfast_halo_cuda.cu` | Halo exchange: buffers, launches, waits, test functions |
| `backends/common/lbfast_halo_kernels.h` | Packing, unpacking and periodic-copy kernels, in the subset of CUDA C++ that HIP accepts |
| `backends/common/lbfast_halo_desc_check.h` | Host check of the descriptor of an exchange |
| `backends/cuda/lbfast_fields_cuda.cu` | Context and device fields: creation, allocation, transfers and their counters, the step of the fused kernel and the output arrays on the fields, probes and test functions |
| `backends/cuda/lbfast_ctx_cuda.h` | Internal interface between the context and the halo exchange of the CUDA backend |
| `backends/common/lbfast_fields_kernels.h` | Kernels of the fields (fill, count, layout probe, output arrays), in the subset of CUDA C++ that HIP accepts |
| `backend_interface_module.f90` | `bind(C)` interfaces of all the C functions and the field identifiers (an empty module without `cuda_cpp`) |
| `backend_fields_module.f90` | Device fields: context life cycle, transfers, output arrays, diagnostics (an empty module without `cuda_cpp`) |
| `lb_cuda_driver_module.f90` | The call in `fused_LB_cuda`, the probe |
| `backend_halo_module.f90` | Halo exchange of the moments: MPI on the backend buffers, diagnostics (an empty module without `cuda_cpp`) |
| `tests/backend/` | Unit tests of the C interface (life cycle of the context, of the fields and of the halo exchange), `run_unit_tests.sh` |

**Calls from Fortran.** `fused_LB_cuda` keeps its structure: it waits for the
OpenACC queues, sets up the kernel at the first call, launches, checks the
status. With `LBFAST_CUDA_CPP` it receives the identifiers of the input and
output buffers of the moments (`lbfast_field_hfields_flip`,
`lbfast_field_hfields_flop`) instead of arrays, and calls
`lbfast_fused_lb_setup` once and `lbfast_fused_lb_step` at every step through
`bind(C)` interfaces. `lbfast_fused_lb_step` synchronizes the device, launches
`lbfast_fused_lb_launch` on the device fields of the context (`isfluid`, the
input and output buffers, `forces`) on the stream of the context, synchronizes
the device again and returns the status of the launch or of a
synchronization. Scalars (`omega`, `fx`, `fy`, `fz`) are passed by value; the
sizes and the launch configuration come from the context. No device address
reaches the Fortran code, except in the interface probe. Up to step 2 the
arrays of the OpenACC data region were passed inside `!$acc host_data
use_device` to assumed-type dummies; the launcher and its dummies are
unchanged, and at its first call it still checks that the four addresses are
device memory of the current GPU.

**Kernel.** The CUDA kernel reproduces the CUDA Fortran kernel statement by
statement: one block per interior tile and one thread per node, the 488 halo
nodes shared among the first threads in the same order, the moment update of
`FUSED_MOMENTS` with the same operations and roundings, the ten
post-collision coefficients in dynamic shared memory with the layout
`abuf(0:9,0:9,0:9,1:10)` of the Fortran kernel (40,000 bytes in single
precision), a single barrier, and the gather. It reads the moments from
`hfields_in` and writes `hfields_out`, the two buffers of the existing double
buffering. The only differences are in the arguments: the Fortran kernel
reads its scalars by reference from device memory and the tile counts from
constant memory, the C++ kernel receives them by value.

**Gather stages.** `gen_fused2_stages.py` describes the ten second-order
stages once, as a list of operations (`stage_ops`), and writes them as Fortran
(`fused2_stages.h`, byte for byte as before) and as C
(`backends/common/fused2_stages_c.h`, D3Q15, D3Q19 and D3Q27, without
`BOUNCE_BACK`). The two kernels therefore perform the same operations in the
same order, with the same parentheses. The weights `p0`, `p1`, ... that the C
stages name are generated too, from the definitions of `vars_module.f90`
(`backends/common/lattice_weights_c.h`, the double-precision quotient rounded
to the arithmetic type of the kernel, as `real(a.d0/b.d0,kind=db)` does); the
generator checks with exact fractions that they give the moments of a
second-order lattice. After a change of the lattice definitions or of the
generator, run it from the repository root; the regenerated files must be
committed together:

```bash
python3 gen_fused2_stages.py
git diff --stat fused2_stages.h fusedh_stages.h backends/common/fused2_stages_c.h \
  backends/common/lattice_weights_c.h
```

## Interface probe

With the environment variable `LBFAST_CUDA_CPP_PROBE=1`, a `cuda_cpp`
executable checks the interface before the time loop, on every rank, at eight
nodes of its subdomain (interior, face, edge and corner nodes of the halo
included), with sentinel values. Since step 3 the four fields are the device
fields of the context ([Device fields](#device-fields)):

1. `hfields_flip`, `hfields_flop`, `isfluid` and `forces` of the context are
   device memory of the rank's GPU, at addresses different from the host
   arrays;
2. the values read on the GPU by a kernel of the backend, with the index
   functions of the fused kernel, at all components of the eight nodes of the
   four fields, equal bit for bit the host arrays (after a download) indexed
   in Fortran;
3. distinct sentinels written by the backend into `hfields_flop`, `forces`
   and `isfluid` on the GPU leave the host arrays unchanged, appear at the
   same Fortran indices after a download, and nowhere else (the whole arrays
   are compared);
4. the original values are written back on the GPU and read back;
5. at its first call, the launcher of the fused kernel receives the
   addresses of point 1.

Every transfer of the probe is counted as a diagnostic transfer of the
context. Each rank prints its counts and `PASS` or `FAIL`; a failure stops the
run. The state of the run is unchanged: the moments after two steps of runs
with and without the probe are identical bit for bit, on one rank and on two.

## Verification

The two backends were compared on the Taylor-Green vortex (D3Q19, single
precision) with the same initial fields, from the restart files written with
`lrestart_full = .true.`, which hold the moments after the last step `N` and,
in the other buffer, after step `N - 1`. NVIDIA A30, NVHPC 24.3 (CUDA 12.3),
job 1371573 on commit `793d69d`, repeated with the same results by job 1371590
on `a81d9a7`.

| Comparison | Result |
|---|---|
| Default build (`cuda_fortran`) against `ce12305`, `128^3`, 10 steps | identical bit for bit |
| `cuda_cpp` built with CMake against `make`, `128^3`, 10 steps | identical bit for bit |
| Probe on against off, `64^3`, 2 steps, 1 rank and `1x1x2` | identical bit for bit |
| Each backend, 1 rank against `1x1x2` and `2x1x1`, `128^3`, 10 steps | identical bit for bit |
| CUDA Fortran against C++, both without fused multiply-add ([Verification builds](#verification-builds)) | identical bit for bit |
| CUDA Fortran against C++ compiled by `nvc++ -cuda` ([Verification builds](#verification-builds)) | identical bit for bit |
| CUDA Fortran against C++ compiled by `nvcc` (the build of this backend) | differ from step 1 by a few units in the last place (below) |

With the default flags the two compilers contract different multiplications
and additions into fused multiply-adds: the SASS of the CUDA Fortran kernel
has 320 `FFMA`, 25 `FMUL` and 95 `FADD` instructions, the kernel compiled by
`nvcc` 277, 13 and 99. With `-gpu=nofma` and `--fmad=false` both have 135
`FMUL` and 376 `FADD` and give the same bits; `nvc++`, the C++ compiler of the
HPC SDK, contracts as `nvfortran` does (320, 25, 95). The port is therefore
exact, and the differences of the `nvcc` build are rounding differences of
the contraction.

Differences between the CUDA Fortran and the `nvcc` build, `128^3`, after
one step, given as the largest absolute difference over the field divided by
the largest magnitude of the field (the measure of
[`FUSED_KERNELS.md`](FUSED_KERNELS.md)):

| Field | Nodes that differ | First node | Largest difference / largest magnitude | In units in the last place of the largest magnitude |
|---|---:|---|---:|---:|
| `p*` | 36 % | `(12,1,1)` | `3.9e-7` | 6 |
| `u` | 5 % | `(65,1,1)` | `1.9e-7` | 2 |
| `v` | 5 % | `(5,1,1)` | `2.8e-7` | 3 |
| `pxx` | 35 % | `(11,1,1)` | `2.5e-7` | 4 |
| `pyy` | 35 % | `(19,1,1)` | `3.1e-7` | 5 |
| `pxy` | 52 % | `(4,1,1)` | `2.9e-7` | 4 |
| `pxz` | 22 % | `(16,1,1)` | `2.7e-7` | 3 |
| `pyz` | 22 % | `(17,1,1)` | `2.2e-7` | 2.5 |

The first field that differs is `p*`, at node `(12,1,1)`:
`1.324254437e-03` against `1.324254321e-03`. After one step `w` and `pzz`,
which vanish in the initial condition, are still of the order of the
round-off (largest magnitudes `2e-5` and `6e-7`, against `4e-2` for `u` and
`2e-3` for `pxx`), so their relative differences, `2.7e-5` and `5.1e-4`,
measure round-off noise. After 2000 steps the differences range from `5e-7` (`u`,
`v`, `w`) to `3e-5` (`pxy`) of the largest magnitudes, at `128^3` and at
`256^3`; for comparison, a single-precision run of this case deviates from
the double-precision one by about `1e-4` after 2000 steps
([`FUSED_KERNELS.md`](FUSED_KERNELS.md)). The kinetic energy differs by at
most `4.4e-9` in relative terms (`128^3`) and `3.4e-9` (`256^3`), and the
fitted viscosity by `5.8e-9` and `7.3e-9`. The two-rank results are those of
one rank, for both backends.

## Verification builds

Two kinds of builds, which are not supported for production runs, verify the
port: they show that the C++ kernel performs the operations of the CUDA
Fortran kernel in the same order, so that the only difference of the `nvcc`
build is the rounding of its fused multiply-adds. Both are made with `make`
variables on the command line, without editing a file; the configuration of
the [Scope](#scope) is set in `defines.h` as for the supported builds. The
default and `cuda_cpp` builds are not affected.

**Without fused multiply-add**, the two backends:

```bash
make clean
make nvfortran-mpi GPUCC=80 LBFAST_RELEASE_GPU_OPTS=lineinfo,ptxinfo,maxregcount:64,nofma
mv main.x main_fortran_nofma.x
make clean
make nvfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp \
  LBFAST_RELEASE_GPU_OPTS=lineinfo,ptxinfo,maxregcount:64,nofma \
  LBFAST_NVCC_RELEASE_GPU_OPTS="-lineinfo -Xptxas -v -maxrregcount=64 --fmad=false"
mv main.x main_cpp_nofma.x
```

The first variable adds `nofma` to the `-gpu` options of every CUDA Fortran
and OpenACC source, in both builds; the second adds `--fmad=false` to `nvcc`.
The two executables must give the same bits.

**The C++ backend compiled by `nvc++`**, the C++ compiler of the HPC SDK,
which contracts multiply-adds as `nvfortran` does:

```bash
make clean
make nvfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp NVCC=nvc++ NVCC_ARCH= \
  CUDA_LIBDIR=$NVHPC_ROOT/cuda/12.3/lib64 LBFAST_CUDART_LIBS= \
  LBFAST_RELEASE_LINK_OPT="-O3 -cuda -gpu=cuda12.3" \
  LBFAST_NVCC_FLAGS="-std=c++17 -cuda" \
  LBFAST_NVCC_RELEASE_GPU_OPTS="-gpu=cc80,cuda12.3,lineinfo,ptxinfo,maxregcount:64"
```

It must give the bits of the default CUDA Fortran build, with fused
multiply-add on in both. Replace `80` by the compute capability of the GPU,
and `12.3` and `$NVHPC_ROOT/cuda/12.3` by a CUDA version of the HPC SDK and
its directory. Since the build without CUDA Fortran (step 5) the recipe needs
three more settings than before: `-gpu=cuda12.3`, because `nvc++` otherwise
compiles for an older CUDA, which lacks the API of
`backends/cuda/lbfast_device_cuda.cu`; `-cuda` at the link, because the
objects of `nvc++ -cuda` call the CUDA support library of the HPC SDK; and
`LBFAST_CUDART_LIBS=` with `CUDA_LIBDIR`, so that the executable has one CUDA
runtime, that of `-cuda`, and not also the static runtime that the supported
build links. With both runtimes in one executable (only `-cuda` added) the
moments came out wrong (the single-step reference of
[Lattices](#lattices) fails by five orders of magnitude) and the run aborted
at exit with a double free in the CUDA runtime (2026-12-15, jobs cp_B2
1373842 and cp_V2 1373851 of the notes repository); with one runtime the bits
are those of CUDA Fortran (job cp_B3 1373859).

To compare two executables, run the same deck with `lwriterestart = .true.`
and `lrestart_full = .true.` and compare the files `output/restart.raw`, which
hold all moments after the last two steps, with
`python3 tests/restart_v2.py compare A B`: every array and the mask must be
identical; the trailers differ in build bit 16 when the files come from the
two backends ([Restart](#restart)).

What these builds have been checked on (A30, NVHPC 24.3, CUDA 12.3, `make`
builds only; all ten moment fields of both buffers at every interior node, and
the solid mask):

| Builds compared | Case | States compared | Ranks | Result | Jobs |
|---|---|---|---|---|---|
| CUDA Fortran and C++ (`nvcc`), both without fused multiply-add | Taylor-Green `128^3` | after steps 1 and 2 | 1 | identical | 1371572, 1371573, 1371590 |
| same | same | after steps 9 and 10, without and with a body force | 1 | identical | same |
| same | same | after steps 9 and 10, without body force | `1x1x2` | identical | same |
| CUDA Fortran (default) and C++ compiled by `nvc++` | Taylor-Green `128^3` | after steps 1 and 2, and after steps 9 and 10, without body force | 1 | identical | 1371573, 1371590 |
| CUDA Fortran and C++ (`nvcc`), both without fused multiply-add, D3Q15, D3Q19, D3Q27 | Taylor-Green `64^3` with a body force | after steps 1-2, 9-10, 199-200; frames and `.dat` files of 200 steps | 1 | identical | cp_V1 1373841 (2026-12-15) |
| CUDA Fortran (default) and C++ compiled by `nvc++` with the recipe above, D3Q15, D3Q19, D3Q27 | same | same | 1 | identical | cp_B3 1373859 |

The builds of job 1371590 are made with the commands above; jobs 1371572 and
1371573 obtained the same flags by editing a copy of `lbfast_build.mk` and of
the `Makefile` rule. Not covered: these builds on two ranks with `nvc++`, with
a body force with `nvc++` before 2026-12-15, runs longer than 200 steps, other
precisions, CMake builds, other GPUs or compiler versions. The SASS
instruction counts of [Verification](#verification) come from jobs 1371573
and 1371577. The restart file does not tell these builds apart from the
supported build of the same backend ([`RESTART.md`](RESTART.md), section 2):
do not use them to continue production checkpoints.

## Restart

A restart file records the backend that wrote it in build bit 16
([`RESTART.md`](RESTART.md), section 3). The two backends perform the same
operations rounded differently, so a continuation from a file of the other
backend is not exact: by default it is refused, in both directions, with

```text
RESTART NOT EXACT: GPU backend of the fused kernel: file cuda_fortran, this build cuda_cpp;
the two backends round differently (docs/CUDA_CPP_BACKEND.md): build with
LBFAST_BACKEND=cuda_fortran to continue exactly
```

and with `lrestart_exact = .false.` it continues as a warm start, after that
line and a warning. Files of the CUDA Fortran backend, including those written
before the C++ backend existed, have the bit clear and continue exactly with
the default build. The file records the backend, not the compiler or its
options ([`RESTART.md`](RESTART.md), section 2). Files continue between the
nvfortran and gfortran builds of the C++ backend, with the dynamic state exact
and one documented difference in a diagnostic
([Restart across host compilers](#restart-across-host-compilers)).

Checked on the Taylor-Green vortex `64^3`, D3Q19 single precision, 104 + 96
steps against 200 uninterrupted steps, on one rank and on `1x1x2` (the same
grid for the writer and the reader), plain builds, jobs 1371587 (`1ce93e9`,
before the check) and 1371589 (`a81d9a7`):

| Continuation | Before the check | With the check |
|---|---|---|
| CUDA Fortran file, CUDA Fortran build; C++ file, C++ build | exact; restart file and `taylorgreen.dat` byte-identical to the uninterrupted run | the same |
| CUDA Fortran file, C++ build, and the reverse | loaded as exact; the final state differs from the uninterrupted run of either backend | refused (X4c, exit status 2, run directory unchanged); with `lrestart_exact = .false.` continued after the X4c line and the warning |
| file of `ce12305` (before the backend existed), default build | exact; byte-identical to the uninterrupted runs of `ce12305` and of this build | the same |
| file of `ce12305`, C++ build | loaded as exact | refused (X4c) |
| file of this default build, `ce12305` build | exact; byte-identical | the same |
| C++ file, `ce12305` build | loaded as exact | refused by the old code with `build options differ:` and no name (it knows bits 0-15 only) |

Repeat controls (two uninterrupted runs of each build) are byte-identical, and
the uninterrupted runs of `ce12305` and of this default build are byte-identical.

**One-component files with the `CSF` bit.** Until the `CSF` guard of
`defines.h`, a one-component `cuda_cpp` build that kept `CSF` on (for instance
`TAYLORGREEN` with the repository `defines.h`, whose selector switched
`TWOCOMPONENT` off but not `CSF`) compiled: `CSF` had no effect (the run is
the same, every array bit for bit), but its restart files have build bit 2
(`CSF`) set. Such a build now stops at compile time, and the Taylor-Green
selector switches `CSF` off, so every one-component build has bit 2 clear and
refuses those files as not exact:

```text
RESTART NOT EXACT: build options differ: CSF (file 1, build 0)
RESTART ERROR: output/restart.raw: the continuation would not be exact; set lrestart_exact=.false. to continue anyway
```

with exit status 2 and the run directory unchanged. With `lrestart_exact =
.false.` the file is loaded as a warm start, after the line and a warning,
and since `CSF` had no effect the continuation is the exact one: on the
Taylor-Green smoke deck (`32^3`, 14 + 16 steps) the moments of the last two
steps and `taylorgreen.dat` are byte-identical to the uninterrupted 30-step
run of the new build (job 1372089). Only files written by `cuda_cpp` builds
since the backend was published (2026-12-04) can have this bit in a
one-component file: the default backend never linked such a build. The
format is unchanged.

The halo exchange of the backend (step 2) does not change the restart file: it
moves the same bits as the OpenACC exchange, so the format has no bit for it
and files continue exactly across the two paths and across the builds before
and after it. Checked with the same deck and split, on one rank, `1x1x2` and
`2x2x1` (job 1371645 on commit `e13c673`, job 1371674 on `a7b176b`): split
against uninterrupted runs with the backend path, a file of the backend path
continued by the OpenACC path of the same build, a file of `0ad8a02`
(`cuda_cpp`, before step 2) continued by this build and the reverse: all
exact, restart file and `taylorgreen.dat` byte-identical to the
uninterrupted runs; the switch between `cuda_fortran` and `cuda_cpp` is still
refused in both directions (X4c).

The device fields of the context (step 3) do not change the restart file
either: before `write_restart` the integrator downloads the newest buffer and,
when the file holds it (`lrestart_full`), the other one; after `restart_load`
it uploads both. These are the bytes that `!$acc update` moved before, the
parity rule is unchanged (the newest state is in `hfields_flop` after an odd
number of steps of the run, a time-limit exit in the FLIP half). Checked on the
Taylor-Green vortex `64^3` with a body force, on one rank, `1x1x2` and `2x2x1`,
with `lrestart_full` `.true.` and `.false.` (jobs 1371700 on `6385250` and 1371723 on `e48c887`):
checkpoints at the even step 104 and at the odd step 105, each continued to
the even step 200 and to the odd step 199 (time-limit exits), within the new
build, from files of `61fbe19` (`cuda_cpp`) and the reverse: all exact,
restart file and `taylorgreen.dat` byte-identical to the uninterrupted runs of
both builds and to the same procedure on `61fbe19`; the switch between the
backends is refused (X4c) with the run directory unchanged. Time-limit exits
after an even number of steps (in the FLOP half), also from the odd checkpoint
105, are covered by job 1371734: 516 comparisons, all byte-identical.

## Performance

Taylor-Green vortex `256^3`, D3Q19 single precision, `nsteps = 500`, one
NVIDIA A30 on an exclusive node (jobs 1371575 and 1371577, commit
`793d69d`). The builds ran in alternated or rotated order, after warm-up
runs. The time step is the elapsed time of the time loop divided by the
number of steps; the kernel time is the GPU time of every launch of the
fused kernel measured with Nsight Systems (CUDA trace only), 500 launches per
run. The third build, `nvc++`, is the experiment of
[Verification](#verification): the same source compiled by `nvc++ -cuda`,
which gives the bits of CUDA Fortran.

| Build | Registers | Blocks per multiprocessor | Time step (ms) | Difference against CUDA Fortran | Kernel, median (us) | GLUPS |
|---|---:|---:|---:|---:|---:|---:|
| CUDA Fortran | 47 | 2 | 6.004 | | 4379 | 2.794 |
| C++, `nvcc` | 40 | 3 | 5.658 | -5.8 % [-6.0 %, -5.5 %] | 3973 | 2.965 |
| C++, `nvc++` | 32 | 4 | 5.721 | -4.7 % [-5.0 %, -4.4 %] | 4048 | 2.932 |

Job 1371577, 9 rounds: mean time step, the 95 % interval of the mean paired
difference, and the median kernel time over 1000 launches (two runs per
build). The independent job 1371575 (10 rounds, CUDA Fortran and `nvcc`)
gives 6.005 and 5.647 ms (-6.0 % [-6.3 %, -5.7 %]) and kernel medians of 4378
and 3974 us; the LBFAST timer `fused`, which includes the synchronizations
around the launch, gives 4.396 and 4.041 ms per step. The rest of the time
step, mostly the periodic copy of the halo (`ex_hfields_intpbc`, 0.57 ms), is
the same with both backends. On two ranks (`1x1x2`, two A30, 4 rounds) the
time step is 3.626 and 3.416 ms (-5.8 %).

The blocks per multiprocessor follow from the registers: the 40,000 bytes of
shared memory and the 512 threads of a block allow four blocks, 47 registers
per thread two, 40 three. The faster kernel is not the one with the highest
occupancy: the `nvcc` kernel also has fewer instructions (680 against 832 in
the SASS, 808 with `nvc++`), since it does not unroll the two iterations of
the loop over the node and its halo node, and fewer loads from global memory
in its code (14 against 37, 28 with `nvc++`), since the loop is not unrolled
and its scalars arrive by value. The CUDA Fortran kernel of this
configuration has 47 registers since the moment update moved into it
(`FUSED_MOMENTS`); [`FUSED_KERNELS.md`](FUSED_KERNELS.md) reports 32 for the
kernel without it.

## Lattices

Since 2026-12-15 the C++ backends run the second-order kernel of D3Q15, D3Q19
and D3Q27, selected by `LATTICE` as in the default build; `HIGHORDER` was
refused until 2026-12-19 and is since then an experimental feature ([High order](#high-order-experimental)). In the kernel only the gather stages and the weights depend on the
lattice, and both are generated ([Gather stages](#design)). Every other
D3Q19-specific assumption was looked for:

| Item | Finding |
|---|---|
| weights | three D3Q19 constants written by hand in the kernel; now generated for each lattice from `vars_module.f90` (`backends/common/lattice_weights_c.h`) |
| directions, collision, forcing | the post-collision coefficients up to second order, the moment update of `FUSED_MOMENTS` and the forcing term do not depend on the lattice, as in `fused_LB_kernel`; the directions appear only in the generated stages |
| shared memory | the ten coefficients of the tile and of its 488 halo nodes, corners included: unchanged (40,000 B) |
| halo exchange, packing, unpacking, periodic copies | 26 directions, edges and corners included, for every lattice: unchanged; D3Q15 and D3Q27 read every region of the halo, the corners included (D3Q19 does not read the 8 corners) |
| halo diagnostics | `LBFAST_CUDA_CPP_HALO_POISON=after` poisoned the corners of the first layer, which D3Q15 and D3Q27 read: now only with D3Q19 (with the old poisoning a D3Q27 run ends with every moment NaN) |
| fields, probes, output arrays, devices | do not depend on the lattice: the SASS of the other three objects of the backend is the same for the three lattices |
| restart | the trailer records the lattice; a file of another lattice is refused (`RESTART NOT EXACT: lattice: file 27, this build 19`, exit status 2) and continued as a warm start with `lrestart_exact = .false.`; format and backend codes unchanged |
| unit tests | do not depend on the lattice (they compile the kernel of the configured lattice and do not launch it) |

**Single-step reference.** `tests/fused_step_oracle.py` checks one time step
of a restart file written with `lrestart_full = .true.`: from the older buffer
it computes the step in double precision with explicit populations, periodic
streaming and the moments of the streamed populations, with the lattice built
from its definition (not from `vars_module.f90` or the generated stages), and
compares every value of the newer buffer with it against an a priori bound of
the rounding error of a single-precision kernel. It is independent of the code
under test, so it also checks what the CUDA Fortran and C++ kernels share (the
generator); `--controls` shows how far outside the bound wrong references
fall. One component with `FUSED_MOMENTS`, second order, single precision, a
fully periodic box:

```bash
python3 tests/fused_step_oracle.py output/restart.raw --controls
```

Verification (NVIDIA A30, nvfortran 24.3 with nvcc 12.3; HIP for NVIDIA with
nvcc 12.9 and the HIP 7.2.4 headers; gfortran 12.2.1 hosts; Taylor-Green
`64^3` with a body force unless stated; 2026-12-15, jobs cp_B1 1373838 to
cp_P1 of the notes repository, `cpp_feature_parity_2026-12/`):

| Comparison | D3Q15, D3Q19, D3Q27 |
|---|---|
| build | make and CMake, `cuda_cpp` (nvfortran and gfortran hosts) and HIP for NVIDIA; `hip_cpp` for gfx90a, make and CMake (ROCm 7.2.4 of conda-forge, compile and link only) |
| D3Q19 against `b938424` | SASS of the four backend objects identical (`cuda_cpp`, HIP for NVIDIA), gfx90a assembly of the kernel identical; restart files, frames and `.dat` files identical |
| single-step reference after steps 2 and 10 | PASS for every build (CUDA Fortran, `cuda_cpp` make and CMake, gfortran host, HIP for NVIDIA, the verification builds): the largest error is 11-17 % of the bound; wrong references are detected (a dropped direction pair 3e4-2e5 times the bound, the off-diagonal factor 2e4-7e4, omega changed by 1e-4 10-35, an axis weight changed by 1e-4 5-11) |
| CUDA Fortran against C++, both without fused multiply-add; CUDA Fortran against C++ by `nvc++` | identical bit for bit after 1, 10 and 200 steps |
| CUDA Fortran against C++ by `nvcc` | differ by the contraction of multiply-adds: after 200 steps at most 1.1e-5 of the scale of a field (about 120-170 units in the last place, in `pxy`; at most 13 in `u` and `v`) |
| HIP for NVIDIA against `cuda_cpp` of the same `nvcc` | SASS identical; outputs identical but for the backend word of the restart file |
| uniform flow (`VELUNIFORMV`, `w = 0.04`), 100 steps | every field uniform at every node, without and with a body force; without force `w` and `pzz` within 1.4 units in the last place of the initial state in D3Q15 and D3Q19, 7 and 18 in D3Q27, `p*` below 1e-9; single-step reference PASS |
| conservation, 200 steps | the sum of `p*` changes by 2.8e-6 to 4.0e-6 of the sum of its magnitudes, momentum without force by 1e-9-8e-9 of the sum of its magnitudes, in CUDA Fortran and C++ alike (rounding); with a body force momentum grows by `n F` per step less 3e-4 to 4e-4 of it, in both backends: the half force added to `u` in the moment update is a fixed fraction of the unit in the last place of `u` within a binade, and round-to-nearest loses that fraction systematically |
| decompositions 1x1x2, 2x1x1, 2x2x1, 2x2x2 against one rank | restart files and frames identical; the last digit of `log(E/E0)` in one row of `taylorgreen.dat` may differ (the reduction order of the FP64 energy sums), in every backend |
| restart | split 100 + 100 at one rank and at 2x2x2; a checkpoint of one rank continued at 2x2x2 and one of 2x2x2 continued at 1x1x2; an odd checkpoint (time limit at step 105) continued to steps 199 and 200, with and without `lrestart_full`: exact; across backends and across lattices: refused, warm start with `lrestart_exact = .false.` |
| probes, halo poisoning before and after the exchange | PASS at 2x2x2; runs with them identical to runs without |
| unit tests, `compute-sanitizer` | device, fields, halo: 20, 23, 28 checks PASS (one visible GPU); no leak |
| Taylor-Green `128^3` of the suite (2 ranks) | viscosity error 1.6095 %, 1.6656 %, 1.6523 % (D3Q15, D3Q19, D3Q27), fit RMS 4.830e-4: within the criteria (3 %, 2e-3); `cuda_cpp` and HIP for NVIDIA identical, CUDA Fortran within the contraction |
| outside the scope | `HIGHORDER`, FP64, `MIXEDPRC`, two components, obstacles, `SMAGORINSKI`, `BOUNCE_BACK`, tiles other than 8x8x8 stop the build for `cuda_cpp`, HIP for NVIDIA and for AMD; a run that is not fully periodic stops at start-up |

On AMD D3Q15 and D3Q27 compile for gfx90a with the resources of D3Q19 (42
VGPRs, 36 SGPRs, no spill, ROCm 7.2.4 on Medooza; 44 VGPRs, 34 SGPRs, no spill,
ROCm 6.3.4 on LUMI-G) and are qualified on MI250X GPUs since 2026-12-16
([Verification on AMD of the lattices](#verification-on-amd-of-the-lattices-2026-12-16-lumi-g)).

Performance on one A30 (Taylor-Green `256^3`, 500 steps, medians of 6 alternated rounds, job cp_P1 1373860;
the CPUs of the node were busy with processes of another user, so the times are indicative):

| Lattice | step: CUDA Fortran / `cuda_cpp` / HIP for NVIDIA (ms) | fused kernel, Nsight Systems median: CUDA Fortran / `cuda_cpp` (us) | registers: CUDA Fortran / `cuda_cpp` / gfx90a VGPRs |
|---|---|---|---|
| D3Q15 | 5.533 / 5.008 / 5.063 | 4749 / 4439 | 47 / 40 / 42 |
| D3Q19 | 5.119 / 4.559 / 4.513 | 4326 / 4002 | 47 / 40 / 42 |
| D3Q27 | 6.468 / 5.893 / 5.976 | 5592 / 5251 | 47 / 40 / 42 |

The kernel of D3Q15 costs 1.11 times and that of D3Q27 1.31 times the D3Q19 kernel; the shared memory (40,000 B),
the registers and the device memory of the fields do not depend on the lattice. HIP for NVIDIA is within 0.2 % of
`cuda_cpp` compiled by the same `nvcc`.


## Halo exchange of the moments

The fused kernel reads the moments of the first halo layer of its input buffer:
before each launch the halo of the moments (`hfields`) is filled along the 26
neighbour directions, by MPI messages with the other ranks and by periodic
copies within the rank where the neighbour is the rank itself. With
`LBFAST_BACKEND=cuda_cpp` this exchange runs in the backend.

### Division of the work

| Fortran (`mpi_module.f90`, `backend_halo_module.f90`, `integrator_module.f90`) | Backend (`backends/lbfast_backend.h`, `backends/cuda/lbfast_halo_cuda.cu`) |
|---|---|
| decomposition, neighbour ranks, the tables of the 26 directions (`setup_mpi`: boxes, flags, segment offsets) | the send and receive buffers (device memory) |
| MPI datatypes, tags, requests; every `MPI_Isend`, `MPI_Irecv`, `MPI_Waitall`, in the order of `exchange_hfields_sendrecv` | packing of the send regions, unpacking into the halo, periodic copies |
| the integrator: when to exchange, on which buffer of the double buffering | the check of the tables it receives, the stream of its work |
| which buffer of the moments to exchange, by identifier | the moments themselves: since step 3 they are device fields of the context from which the exchange is created ([Device fields](#device-fields)); up to step 2 they belonged to the OpenACC data region and their address was borrowed at each call |

The integrator keeps its calls `exchange_hfields_sendrecv`,
`exchange_hfields_intpbc` and `exchange_hfields_wait` at the same places;
with `cuda_cpp` these names refer, through use renaming, to the routines of
`backend_halo_module.f90`, and their argument is the identifier of the buffer
(`HF_FLIP` and `HF_FLOP` of `integrator_module.f90` expand to the arrays in the
default build and to the identifiers in `cuda_cpp`). Before the first
exchange, `halo_hfields_setup` builds the descriptor of the exchange from the
tables of `setup_mpi`, and `lbfast_halo_create_in` creates it from the context
and checks it: the send boxes must be the interior layer and the receive boxes
the first halo layer of their direction (against its own table of the 26
directions), the segments must not overlap, every direction must be
exchanged or copied (fully periodic domain). The buffers keep the layout and
the offsets of the OpenACC buffers of `mpi_module.f90`, so the MPI datatypes,
tags and partners are those of the OpenACC exchange of the default build.

### Sequence and synchronization

One exchange, as the backend path runs it (the same in the three calls of
every time step and before the time loop):

| Call | Fortran | Backend | Returns when |
|---|---|---|---|
| `exchange_hfields_sendrecv` | identifier of the buffer | `lbfast_halo_pack_field`: one packing kernel per send direction, enqueued | |
| | | `lbfast_halo_send_ready`: waits for the stream | the send buffer is complete |
| | `MPI_Isend`, `MPI_Irecv` for l = 1..26 on the segment addresses | | the requests are posted |
| `exchange_hfields_intpbc` | | `lbfast_halo_periodic_field`: one copy kernel per periodic direction, then `lbfast_halo_synchronize` | the copies are complete |
| `exchange_hfields_wait` | `MPI_Waitall` | | the messages have arrived |
| | | `lbfast_halo_unpack_field`: one kernel per receive direction, then `lbfast_halo_synchronize` | the halo is complete |

The dependencies this order satisfies:

1. the fused kernel has written the interior before it is packed or copied
   (`fused_LB_cuda` synchronizes the device after the launch);
2. the send buffer is complete before `MPI_Isend`: MPI does not see the
   stream, so the host waits (`lbfast_halo_send_ready`);
3. the messages have arrived (`MPI_Waitall`) before the receive buffer is
   unpacked;
4. the halo is complete before the fused kernel reads it;
5. the receive buffer is posted again only after the previous unpack has
   completed (the chain unpack, `lbfast_halo_synchronize`, next pack,
   `lbfast_halo_send_ready`, `MPI_Irecv`), and the send buffer is packed again
   only after `MPI_Waitall` on the previous sends.

Packing and periodic copies read interior nodes, unpacking and periodic
copies write halo nodes of disjoint boxes, so the work of different
directions is independent; `copy_print`, between the exchange and the fused
kernel every `stamp_term` steps, reads interior nodes only.

**OpenACC and CUDA.** The backend orders its work only within its own stream;
it does not wait for any other stream or OpenACC queue, and nothing else waits
for it. Up to step 2 that stream was the default stream of CUDA Fortran
(`cudaforGetDefaultStream`); since step 3 it is the stream of the context, a
non-blocking stream that the context creates (`cudaStreamNonBlocking`), on
which the fused kernel, the halo exchange, the output arrays and the transfers
of the fields run. The synchronous OpenACC queue of NVHPC 24.3 uses another
CUDA stream (stream 2, printed by the halo probe with the stream of the
context). The ordering between them therefore rests on host waits on both
sides, as the contract of `backends/lbfast_backend.h` states:

- **Before the backend reads or writes the moments**, the work that wrote them
  is complete. They are written only by the backend: the fused kernel
  (`lbfast_fused_lb_step` waits for the device after the launch), the halo
  exchange and the uploads of the context, which all return when their work
  is complete; no OpenACC construct names them since step 3.
- **Before anything else reads the halo or the interior again, or MPI reads
  the send buffer**, the backend work is complete: every routine of
  `backend_halo_module.f90` returns only after `lbfast_halo_send_ready` or
  `lbfast_halo_synchronize`.

Correctness depends neither on the stream that the OpenACC queue uses nor on
the implicit synchronization of the legacy default stream of CUDA: the stream
of the context does not synchronize with the legacy default stream, and the
results are identical bit for bit to those of step 2
([Device fields](#device-fields)). The waits that are redundant today (the
`!$acc wait` around `MPI_Waitall`, the device-wide synchronizations around the
fused kernel) are kept (optimization 2 below).

### Buffers, pointers and MPI

- **Ownership.** The backend allocates the two buffers (`cudaMalloc`), zeroes
  them, and frees them; Fortran never reads or writes them. Since step 3 the
  moments are device fields of the context from which the exchange is created
  (`lbfast_halo_create_in`): the `_field` functions take the identifier of a
  buffer and the exchange reads its address from the context, nothing is
  copied through the host. Up to step 2 they were owned by the OpenACC data
  region of the integrator and their addresses reached the backend through
  `host_data use_device` at every call (`lbfast_halo_create` and the functions
  without `_field`, kept for the unit tests). The backend accepts the two
  addresses of the double buffering and checks at their first use that they
  are device memory of the rank's GPU.
- **Lifetime.** The exchange is created once, after the context
  (`fields_setup`), `setup_cuda` and before the first exchange, and destroyed
  after the last `MPI_Waitall`, before the context (`fields_finalize`) and
  before `MPI_Finalize` (a second `halo_hfields_setup` stops the run). It
  registers with the context, which refuses to be destroyed while the exchange
  exists. The buffers are never moved or resized. The handle (`calloc`) and
  the descriptor stay in host memory; the two buffers and the counter of the
  diagnostics are device memory (`cudaMalloc`).
- **Allocation failures.** `lbfast_halo_create` either returns a complete
  exchange or frees everything it allocated, the handle included, and
  returns the status with its text (for instance `out of memory` and the
  sizes of the buffers); it also clears the error of the failed call, so that
  no later launch check reports it again. A failure of the Fortran checks
  that follow the creation (buffer location, segment lengths) destroys the
  exchange before the run stops. Every function but `lbfast_halo_destroy`
  refuses a null handle; destroying a null handle does nothing.
- **Addresses given to MPI.** `lbfast_halo_segment` gives the device address
  and length of the segment of each direction; they stay valid until the
  exchange is destroyed. Fortran turns each address into a contiguous pointer
  of the segment length (`c_f_pointer`) and passes it whole to `MPI_Isend` or
  `MPI_Irecv`, so the address itself reaches MPI (a `type(c_ptr)` variable
  would send its own bytes) and no temporary copy is made. MPI must be
  GPU-aware, as it already had to be for the OpenACC buffers.
- **Completion before reuse.** A send segment is rewritten only after
  `MPI_Waitall` has completed its request, a receive segment only after the
  previous unpack has completed; no request is pending when the buffers are
  freed. The module checks it: an exchange is pending from the posting of its
  requests to their `MPI_Waitall`, and a second start, a completion without a
  start, or a release while an exchange is pending stops the run.
- **Ranks without MPI messages.** On one rank, or along the axes of a
  decomposition with one rank, the directions are periodic copies. A rank
  with no MPI direction has no buffers (sizes 0, null segments), posts no
  request and calls `MPI_Waitall` with a count of 0; the serial build (no
  `MPI`) has only the periodic copies.
- **Host-staged buffers.** The interface lets a backend declare that its
  buffers are host memory (`lbfast_halo_buffer_location` = 2), for a platform
  whose device memory has no address usable by MPI; the CUDA backend does not,
  and the Fortran side stops if a backend does, until it is needed.

### Selection at run time and diagnostics

| Environment variable | Values | Effect |
|---|---|---|
| `LBFAST_CUDA_CPP_HALOS` | `backend` (default and only path); `openacc` is refused | up to step 2, `openacc` selected the OpenACC routines of `mpi_module.f90`, kept in the `cuda_cpp` build to compare the two paths in the same executable; since step 3 the moments are no longer in the OpenACC data region, and the value stops the run at start-up with a message (the OpenACC exchange runs in the default build) |
| `LBFAST_CUDA_CPP_HALO_PROBE` | `0` (default), `1` | before the time loop, on both buffers: the interior gets values that encode the component and the global node, the halo tiles a sentinel (through diagnostic transfers of the context since step 3); after one exchange every node is checked on the host (interior unchanged, every node of the first halo layer equal to its periodic image, corners included, deeper halo tiles unchanged); up to step 2 both paths ran and had to agree; the state of the run is then restored |
| `LBFAST_CUDA_CPP_HALO_POISON` | `none` (default), `before`, `after`, `both` | `before`: before every exchange the first halo layer (and the receive buffer) is filled with a NaN pattern, and after it no component may still hold it (completeness); `after`: after every exchange the halo-tile nodes beyond the first layer and the buffers are filled with NaN, and with D3Q19 also the corners of the first layer, so that any read of them would change the results (regions not to be read; D3Q15 and D3Q27 read the corners through the directions `(+-1,+-1,+-1)`, so they are not poisoned with these lattices) |
| `LBFAST_CUDA_CPP_HALO_ORDER` | `normal` (default), `serial` | the periodic copies run after `MPI_Waitall` instead of before: a control run for the overlap measure |

The values are read once, on every rank, and must be the same on all of them
(the paths and the diagnostics contain collective operations): a difference,
or an unknown value, stops the run at start-up with a message. Without the
diagnostic variables the routines do no work beyond a few logical tests per
call.

### Verification

The tests of step 2 follow; the OpenACC path they compare with was retired in
step 3, whose tests repeat the halo probe, the poisoning and the comparisons
with the baseline on the device fields ([Device fields](#device-fields)).

Taylor-Green D3Q19 single precision, NVIDIA A30, NVHPC 24.3, against `0ad8a02`
built with `LBFAST_BACKEND=cuda_cpp` (the baseline: same fused kernel, halos
by OpenACC). The tests ran on `82140ec` (jobs 1371622-1371626, 1371631), on
`e13c673`, which passes a status array to `MPI_Waitall` (jobs
1371643-1371651), and on `a7b176b`, the hardening of the final review (jobs
1371668-1371679), with the same results; the job column gives the jobs of the
last two, in this order. Decompositions on one node: 1 rank, `1x1x2`,
`2x1x1`, `1x2x1`, `2x2x1`, `2x1x2`, `1x2x2`, `1x1x4`; on two nodes: 8 ranks
(`2x2x2`, `1x1x8`) and, at the final review, 4 ranks, two per node on free
GPUs (`2x2x1`, `1x1x4`).

| Test | Cases | Result | Job |
|---|---|---|---|
| Halo probe, both paths, both buffers | every decomposition above; subdomains `32x24x16`, `8x8x8` and the `128^3` grid (`64^3` per rank with 8 ranks on two nodes) | every node of the first halo layer of the 26 directions equal to its periodic image, interior and deeper halo tiles unchanged, the two paths identical: PASS on every rank | 1371643, 1371651; 1371672, 1371679 |
| Poisoning before the exchange, both paths | `128^3`, 10 steps, 1 rank, `1x1x2`, `2x2x1`, `1x2x2`; two nodes `2x2x2` and `2x2x1` | no node of the first halo layer left unwritten at any exchange; all moments of the last two steps and `taylorgreen.dat` identical to the baseline | 1371643, 1371651; 1371672, 1371679 |
| Poisoning after the exchange (corners of the first layer, deeper halo tiles, buffers) | same | identical to the baseline: nothing reads these regions, and D3Q19 results do not depend on the corner nodes of the halo | 1371643, 1371651; 1371672, 1371679 |
| Probes on against off | 1 rank, `1x1x2`, `2x2x1`, `1x2x2` | identical | 1371643; 1371672 |
| Periodic copies after `MPI_Waitall` | same | identical | 1371643; 1371672 |
| Moments against the baseline, backend path | every decomposition; after steps 1-2, 9-10 (with and without body force), 1999-2000, and the energy history; `256^3`, 2000 steps, at 1 rank and `1x1x2`; two nodes, 10 and 2000 steps | identical bit for bit in every comparison | 1371644, 1371651; 1371673, 1371679 |
| Moments against the baseline, OpenACC path selected at run time | every decomposition, 10 steps; 2000 steps at 1, `1x1x2`, `2x2x1`, two nodes | identical | 1371644, 1371651; 1371673, 1371679 |
| Each decomposition against one rank | 10 steps | identical | 1371644; 1371673 |
| Restart | see [Restart](#restart) | exact, byte-identical | 1371645; 1371674 |
| Different settings on the ranks, unknown value | `LBFAST_CUDA_CPP_HALOS` or `LBFAST_CUDA_CPP_HALO_POISON` set on one rank only; `LBFAST_CUDA_CPP_HALOS=cuda` | stopped at start-up with a message | 1371643; 1371672 |
| `compute-sanitizer --tool memcheck` | `64^3`, 2 steps, `1x1x2` and `2x2x1`, backend path, with and without the probe | no invalid access; 4 reports per rank, all `cuCtxGetDevice` returning an error inside `MPI_Init` (UCX), before the backend runs | 1371646; 1371675 |
| CMake build, with and without `-DLBFAST_NVTX=ON` | 10 steps, 1 rank and `1x1x2` | identical to the `make` build | 1371646; 1371675 |
| Default build (`cuda_fortran`) | preprocessed sources at `0ad8a02` and at the commit tested; runs at 1 rank, `1x1x2`, `2x2x1`, `1x1x4` | sources identical except the values of `__LINE__` in messages (lines moved by the new `#ifdef` blocks); two new empty modules; runs identical to `0ad8a02` | 1371646; 1371675 |
| Life cycle of the exchange: a unit test of the C interface built with `backends/cuda/lbfast_halo_cuda.cu` (outside the repository) | creation and release with 26 and with 18 MPI directions; failure of the second allocation; a rank without MPI directions; null handles and descriptors; invalid descriptors; host memory and a third address as the field | 27 of 27: device memory back to its value after every release and after the failed creation, no handle and no pending CUDA error after it, every misuse refused with its message; under `compute-sanitizer --leak-check full` no leak (one memory comparison is shifted by the tool's own allocations at the first launch) | 1371668, 1371676 |
| Serial build (`make nvfortran`, no MPI) | Taylor-Green `128^3`, 2000 steps | 26 periodic copies, no buffers; energy history byte-identical to the MPI build on one rank | 1371676 |
| Full validation suite (`tests/run_full_validation.py`), default build | 1, 2 and 4 ranks | 5 of 5 at each rank count, every metric equal in all printed digits to the runs of the `v1.2.0` release | 1371671, 1371670, 1371677 |
| Taylor-Green case of the full suite within the scope of `cuda_cpp` | `taylorgreen128.inp`, 2000 steps, in D3Q19 single precision (the suite builds D3Q27 high order in double precision, outside the scope; its four other cases are two-component flows or have walls), with the analysis and the tolerances of the suite; `cuda_cpp` serial at 1 rank, MPI at 1 rank, `1x1x2` and `1x1x4` (both paths at `1x1x4`); `cuda_fortran` in the same configuration | PASS in every case: viscosity error 1.666 %, fit RMS 4.83e-4 (limits 3 % and 2e-3); the fitted viscosities of the two backends differ in the ninth digit | 1371676 |
| Defaults | `make -n` with and without `LBFAST_BACKEND`; `cuda_cpp` runs without `LBFAST_CUDA_CPP_HALOS` | without the option no CUDA C++ source is compiled and `LBFAST_CUDA_CPP` is not defined; the runs use the backend path | 1371676 |

### Performance

Taylor-Green `256^3` (and `256^3` per rank for the weak cases), D3Q19 single
precision, 500 steps, no output inside the time loop, gnode01 exclusive, one
rank per A30. Three configurations from builds made with the same command
(`make nvfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp`), run back to back on
the same GPUs in rotated order, 10 rounds, without probes, sanitizer or
profiler: **A** `0ad8a02` (halos by OpenACC), **B** this branch with
`LBFAST_CUDA_CPP_HALOS=openacc`, **C** this branch with the backend path.
Mean time step (elapsed time of the loop / steps) and mean of the LBFAST
timers `ex_hfields_sendrecv` + `ex_hfields_intpbc` + `ex_hfields_wait` (the
exchange); differences paired by round, with the 95 % interval of the mean
(jobs 1371649 and 1371650, commit `e13c673`).

| Case | Ranks | Step A (ms) | Step B | Step C | B - A | C - B | Exchange A | B | C | C - B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `256^3` | 1 | 4.660 | 4.663 | 4.505 | +0.05 % [-0.25, +0.34] | -3.38 % [-3.68, -3.07] | 0.576 | 0.577 | 0.390 | -32.5 % |
| `256^3` | `1x1x2` | 2.919 | 2.907 | 2.627 | -0.41 % [-1.13, +0.32] | -9.66 % [-10.38, -8.94] | 0.859 | 0.847 | 0.543 | -35.9 % |
| `256^3` | `2x2x1` | 2.444 | 2.457 | 2.071 | +0.53 % [-0.25, +1.30] | -15.70 % [-16.50, -14.89] | 1.414 | 1.423 | 1.043 | -26.7 % |
| `256x256x512` | `1x1x2` | 5.060 | 5.058 | 4.789 | -0.04 % [-0.42, +0.33] | -5.32 % [-5.83, -4.81] | 0.981 | 0.980 | 0.645 | -34.2 % |
| `512x512x256` | `2x2x1` | 6.471 | 6.395 | 6.138 | -1.16 % [-2.80, +0.47] | -4.03 % [-4.91, -3.15] | 2.488 | 2.398 | 2.137 | -10.9 % |

- **B - A**, the new layer with the OpenACC path: no difference outside the
  noise in any case.
- **C - B**, the halos in the backend: the exchange is 11 to 36 % shorter and
  the time step 3.4 to 15.7 % shorter. Per call, B -> C at `1x1x2`:
  `sendrecv` 0.245 -> 0.106 ms, `intpbc` 0.220 -> 0.166 ms, `wait` 0.382 ->
  0.271 ms.
- The checks added at the final review (`a7b176b`) cost nothing measurable:
  against `e13c673`, backend path, 5 paired rounds, the step changes by
  +0.00 % [-0.91, +0.92] at one rank and -0.48 % [-1.51, +0.56] at `1x1x2`
  (job 1371676).
- On two nodes (8 ranks, `256^3` as `2x2x2`, 3 rounds, indicative; job
  1371651): steps of 2.790 (A), 2.779 (B) and 2.372 ms (C, -14.7 %); exchange
  2.307 -> 1.901 ms. Each rank had its own GPU, but GPUs 0 and 1 of the
  second node also held 22.4 GB each of two idle processes of other users
  (job 1371679 shows the placement); the benchmark was not repeated, since
  these processes were still there at the final review (job 1371666).

The traces show where the time goes (Nsight Systems, separate runs of 200
steps, job 1371648; microseconds per step, mean over the ranks; the profiler
slows the runs):

| Case | Path | Gap between fused kernels | Pack (launches) | Unpack (launches) | Periodic copies (launches) | MPI copies (count, MB) | `MPI_Waitall` | Synchronizations in the gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 rank | B | 782 | - | - | 347 (26) | - | - | 508 |
| 1 rank | C | 463 | - | - | 356 (26) | - | - | 325 |
| `1x1x2` | B | 1220 | 62 (18) | 64 (18) | 150 (8) | 140 (18, 5.3) | 197 | 540 |
| `1x1x2` | C | 692 | 78 (18) | 82 (18) | 152 (8) | 140 (18, 5.3) | 197 | 257 |

The gain comes from the waits: the OpenACC path waits after each of up to 50
regions per exchange, the backend once per routine. The backend kernels
themselves are not faster: packing and unpacking take 18 to 28 % more GPU
time than the OpenACC regions (`1x1x2` and `2x2x1`), the periodic copies 1 to
3 % more (kernel tuning is outside this step). At four ranks the profiler did not import every report;
the two to three ranks imported give the same picture.

The LBFAST timer `fused`, which includes the waits around the launch, is
0.7 % longer with the backend path at one rank (10 of 10 rounds) and 1.6 % at
`256x256x512` on `1x1x2` (10 of 10), and not different in the other cases;
the GPU time of the fused kernel in single traced runs varies by about 1 % in
both directions. The cause is not identified.

**Overlap.** In every traced run, on both paths, the copies that the MPI
library (UCX) issues on the GPU for the transfers start only after
`MPI_Waitall` has begun: none of them runs at the same time as a periodic
copy, and none before `MPI_Waitall`. The transfers progress only inside
`MPI_Waitall`, so the periodic copies placed between the posting of the
requests and the wait do not hide anything. The control runs with the
periodic copies after `MPI_Waitall` (`LBFAST_CUDA_CPP_HALO_ORDER=serial`)
change the exchange time by -0.11 to +0.11 ms depending on the case and the
path (shorter at `2x2x1`, longer at `512x512x256` on `2x2x1`), with no
consistent sign: there is no systematic overlap today.

**Profiling.** Under the MPI trace of Nsight Systems 2024.1 (`nsys -t mpi`),
a Fortran `MPI_Waitall` with `MPI_STATUSES_IGNORE` corrupted memory of the
run: every backend-path run on two or four ranks stopped at the first launch
of the fused kernel with `invalid configuration argument`, while the OpenACC
path, which passes a status array, ran (jobs 1371630, 1371636). The backend
path now passes a status array too (commit `e13c673`) and runs under every
trace (jobs 1371642, 1371648).

### Portability

The interface carries no CUDA type: device addresses are `void *`, the stream
is an integer given by the caller, and every function returns 0 or a status
whose text `lbfast_backend_status_text` gives. The kernels
(`backends/common/lbfast_halo_kernels.h`) use only the subset of CUDA C++
that HIP accepts unchanged (no shared memory, no warp-level operations, no
assumption on the warp or wavefront width, blocks of 256 threads), and the
descriptor check (`backends/common/lbfast_halo_desc_check.h`) is plain C++. A
HIP backend would provide the host file only (`hipMalloc`,
`hipStreamSynchronize`, `hipPointerGetAttributes`) and include the same two
headers. Since step 3 the moments reach the exchange by identifier from the
context, so the CCE Fortran counterpart of `host_data use_device` with
`type(*)` dummies is no longer needed for them. Cray MPICH 8.1.32 with
`MPICH_GPU_SUPPORT_ENABLED=1` on `hipMalloc` buffers was verified on LUMI-G on
2026-12-15 (the oracle of device buffers and the exchange of the moments, 8 and
16 GCDs; [Verification on AMD](#verification-on-amd-2026-12-15-lumi-g)).

OpenCL needs more: a `cl_mem` is a handle without an address that MPI can
use, so the buffers need the Intel unified shared memory extension (and an
MPI that accepts those allocations) or host staging
(`lbfast_halo_buffer_location` = 2, two more copies per exchange); there is
no OpenACC for Intel GPUs in this toolchain, so the moments could not come
from OpenACC `host_data`: since step 3 the backend owns them, as such a
backend needs; the kernels must become OpenCL C (no C++ in the kernels,
address-space qualifiers, built at run time); in-order command queues and
`clFinish` take the place of the stream and its waits.

### Possible optimizations, not implemented

1. One launch per operation instead of one per direction (up to 26 launches
   per call today).
2. Removal of the synchronizations that are redundant (the waits after the
   periodic copies and after the unpacking, since the fused kernel is ordered
   after them on the stream of the context; the device-wide synchronizations
   of `lbfast_fused_lb_step`; the `!$acc wait` around `MPI_Waitall` and at the
   entry of `fused_LB_cuda`, once no OpenACC work remains in the time step).
3. Posting `MPI_Irecv` before the packing.
4. A split of the fused kernel into tiles at the faces of the subdomain and
   interior tiles, so that the interior is computed while the messages travel
   (the only overlap available today is with the periodic copies).
5. No exchange of the directions that a velocity set does not read (for
   D3Q19 the 8 corners, whose values do not reach the results, as the
   poisoning after the exchange shows; D3Q15 and D3Q27 read all 26: an edge
   node is reached through the directions `(+-1,+-1,+-1)` too), after checking every reader of the halo, including the moment update
   of `FUSED_MOMENTS`.
6. Asynchronous periodic copies: `exchange_hfields_intpbc` would only enqueue
   the copies, so that the host enters `MPI_Waitall` while the GPU runs them,
   and the wait for them would move after `MPI_Waitall`, with the one for the
   unpacking. Since the transfers progress only inside `MPI_Waitall` (see
   Overlap), this is the form in which the periodic copies (about 150 us per
   step at `1x1x2` in the traces) could overlap the MPI copies.

### Open observations

Not explained by this step; none of them changes the results.

- **Packing and unpacking kernels.** One backend kernel per direction takes
  18 to 28 % more GPU time than the corresponding OpenACC region (`1x1x2` and
  `2x2x1`); the step is shorter only because of the fewer waits.
- **Timer `fused`.** It is 0.7 % (one rank) and 1.6 % (`256x256x512` on
  `1x1x2`) longer with the backend path in 10 of 10 rounds, and not different
  in the other cases; the GPU time of the fused kernel itself varies by about
  1 % in single traced runs.
- **No MPI progress before `MPI_Waitall`.** In every trace the copies of the
  MPI library start only after `MPI_Waitall` has begun, on both paths; the
  requests posted by `MPI_Isend` and `MPI_Irecv` do not progress while the
  host enqueues and waits for the periodic copies.
- **`MPI_STATUSES_IGNORE` under Nsight Systems.** The failure of the backend
  path under `nsys -t mpi` disappeared with a status array (commit `e13c673`);
  that the trace wrapper writes statuses into the sentinel is the likely
  cause, not a proven one.
- **Halo exchange at one rank since step 3.** The 26 periodic copies take 5
  to 7 us more per call (+1.2 to +1.7 %, every round of two jobs): about two
  thirds appear with the device fields of the context, the rest with its
  stream (performance of the [Device fields](#device-fields)). Not optimized.

## Device fields

Since step 3 a **context** of the backend is the only owner of the device
memory of the fields of the [Scope](#scope) (`backends/lbfast_backend.h`,
section "Context and device fields"; `backend_fields_module.f90`). Fortran keeps
the host arrays of `vars_module.f90`, which remain the data of the
initialization, of the input and output and of the restart, and moves data
only through whole-field transfers by **identifier**; no OpenACC construct
names a field, and no device address of a field reaches the Fortran code
(except in the interface probe).

### Fields and identifiers

| Id | Field | Layout (Fortran, as the host array) | Device allocation | Transfers |
|---:|---|---|---|---|
| 1 | `hfields_flip` | `(8,8,8,10,nblocks)` reals | at the setup | upload at the setup and after a restart load; download before a restart write |
| 2 | `hfields_flop` | same | at the setup | same |
| 3 | `isfluid` | `(1-nbuff:nx+nbuff, ...)` `int8` | at the setup | upload at the setup |
| 4 | `forces` | `(8,8,8,3,nblocks)` reals | at the setup, zero-filled | none: in this configuration nothing computes it, and the fused kernel reads it only at nodes that are not fluid, which are refused |
| 5 | `rhoprint` | `(nxskip,nyskip,nzskip)` 4-byte reals | at the setup, with `lprint` | computed on the GPU from the initial state and at each output step, then downloaded |
| 6 | `velprint` | `(3,nxskip,nyskip,nzskip)` 4-byte reals | same | same |

The identifiers are `#define` constants in C and parameters of
`backend_interface_module.f90`; the setup compares the two lists through
`lbfast_field_id_table`. Each device field has exactly the bytes and the element
order of its host array, which the transfer functions check (size, element
size, field allocated). The two buffers of the moments keep their identity: the
roles of input and output alternate with the time step (`HF_FLIP`, `HF_FLOP` of
the integrator), the buffers are never swapped.

### Life cycle

| When | Fortran (`integrator_module.f90`) | Context |
|---|---|---|
| before the OpenACC data region, after the initial condition, the `isfluid` halo and the allocation of the output arrays | `fields_setup` | stops the run if `isfluid` has a solid node (any rank); creates the context on the rank's GPU with a non-blocking stream of its own; allocates the six fields (four without output: no `rhoprint`, `velprint`); uploads `hfields_flip`, `hfields_flop`, `isfluid` |
| setup of the halo exchange | `halo_hfields_setup` | `lbfast_halo_create_in`: the exchange registers with the context |
| restart load | `restart_load`, then `fields_upload` of both buffers | two uploads |
| time loop | `fields_loop_mark(1)` and `(2)` around it | only the fused kernel, the halo exchange and, at output steps, the output arrays and their two downloads |
| restart write | `fields_download` of the newest buffer and, when the file holds it, of the other one, then `write_restart` | one or two downloads |
| end of the run | `halo_hfields_finalize`, then `fields_finalize` | the exchange is destroyed first; the context waits for the device and frees every allocation once; nothing is copied back to the host |

Every C function returns 0 or a status whose text `lbfast_backend_status_text`
gives. A failed creation or allocation leaves nothing allocated (the handle is
0) and no pending error of the CUDA runtime; a null context, an unknown field,
a field not allocated or a transfer of the wrong size are refused with a
message. A failed allocation during the setup destroys the context before the run stops.
The context refuses to be destroyed while a halo exchange created from it
exists.

During the port (commits C3 to C6 of the branch) the fields of the context were
also associated with the OpenACC runtime (`acc_map_data`, removed with
`acc_unmap_data` before their release), so that the OpenACC operations not yet
ported ran on the memory of the context. The association was removed with the
last of them; the setup and the start of the time loop now check, with
`acc_is_present`, that the OpenACC runtime holds no copy of any field.

### Transfers

The context counts every transfer per field, per direction and per kind:
productive (setup, restart, output) or diagnostic (probes). With
`LBFAST_CUDA_CPP_FIELDS_REPORT=1`, rank 0 prints the device memory after the
setup and at the end of the loop, and the transfers of every field in three
phases: setup, time loop, after the loop. In a run without output the time
loop has no transfer; each output step (`stamp`, `stamp2D` or `stamp_term`)
downloads `rhoprint` and `velprint`; the setup uploads the two buffers of the
moments and `isfluid`, and, with `lprint`, downloads the output arrays of the
initial state (frame 0 and the references of the benchmark diagnostics, as
before). At a restart the setup uploads are followed by the uploads of the
loaded state, as the copy into the data region was followed by `update device`
before.

| Event | Uploads | Downloads |
|---|---|---|
| setup | `hfields_flip`, `hfields_flop`, `isfluid` | `rhoprint`, `velprint` (with `lprint`: the initial state) |
| restart load | `hfields_flip`, `hfields_flop` | |
| time step without output | | |
| output step | | `rhoprint`, `velprint` |
| restart write | | the newest buffer, and the other one when the file holds it (`lrestart_full`) |
| end of the run | | |

### Output arrays

`copy_print` (`print_module.f90`) calls `lbfast_print_moments` through
`fields_print`: a kernel of the backend (`fields_print_kernel`,
`backends/common/lbfast_fields_kernels.h`) computes `rhoprint` and `velprint`
on the output grid (every `stepskip`-th node) from the buffer of the moments
and `isfluid`, with the velocity after the moment update at fluid nodes when
the integrator asks for it (`u + 0.5*fx/1` in single precision, each operation
rounded as in the Fortran expression, no contraction); the two arrays are then
downloaded. The writers of the frames, of the planes, of `taylorgreen.dat` and
of the probe line run on the host arrays as before.

### Stream and synchronization

The context creates its own non-blocking stream (`stream_mode` 1), on which
the fused kernel, the halo exchange, the output kernel, the transfers and the
diagnostic kernels run; up to commit C7 of the branch it used the default
stream of CUDA Fortran, which the C++ path no longer queries
(`cuda_cpp_default_stream` was removed). Every function of the context returns
when its work is complete; `lbfast_fused_lb_step` also waits for the whole
device before and after the launch, as `fused_LB_cuda` does around the CUDA
Fortran kernel. The ordering with OpenACC therefore rests on host waits only,
as for the halo exchange ([Sequence and synchronization](#sequence-and-synchronization)).
No device code of the C++ path reads the scalars `step`, `flip` and `flop`: in
`cuda_cpp` builds they are no longer updated on the device at every half step,
and they are not in the OpenACC data region, whose copy back at its end would
otherwise restore their initial values on the host (the default build is
unchanged).

### Diagnostics

| Environment variable | Values | Effect |
|---|---|---|
| `LBFAST_CUDA_CPP_FIELDS_PROBE` | `0` (default), `1` | layout probe at the setup: every element of the host arrays gets a code of its Fortran indices (`backends/lbfast_backend.h`), which a kernel of the backend recomputes over every element after the upload, and which a download returns unchanged; sizes, element sizes, memory type and GPU of every field; then the state is restored (diagnostic transfers) |
| `LBFAST_CUDA_CPP_FIELDS_POISON` | `none` (default), `host`, `device`, `both` | `host`: after the uploads the host arrays of the moments and of `forces` hold a NaN pattern, which no result, output or restart may show (no host read without a download); `device`: `forces` holds a NaN pattern on the GPU (no read of `forces` in this configuration) |
| `LBFAST_CUDA_CPP_FIELDS_REPORT` | `0` (default), `1` | device memory and transfers (above) |

The values are read once on every rank and must be the same on all of them;
a difference or an unknown value stops the run at start-up. The unit tests of
the C interface (life cycle of the context, of the fields and of the halo
exchange, refusals, failed allocations, transfer counters) are in
`tests/backend/`:

```bash
tests/backend/run_unit_tests.sh --gpucc 80 [--sanitizer]
```

builds each test with `nvcc` and the sources of `backends/cuda/` in a
temporary directory and runs it on the current GPU; `defines.h` must be
configured as for a `cuda_cpp` build (the tests include it).

The checks of the device memory read it after a synchronization of the
device, and run after a warm-up: one cycle of the measured operations through
the backend, not measured, every status checked. A GPU runtime keeps device
memory once per process at the first use of some of its features; with ROCm
6.3.4 on an MI250X GCD (LUMI, job 24517401) 146 MiB at the first work
submitted to the GPU, 2 MiB at the first launch of a kernel of each
translation unit (its code object), 2 MiB for the first stream created and
4 MiB at the first copy from pageable memory, the same amounts with or
without LBFAST; CUDA 12.2 and later also load a module at the first launch of
one of its kernels. The tests print the memory kept by the warm-up and do not
check it; every check after it keeps its criterion (the memory given back
equal to the byte, the allocation within the bytes of the fields plus 32 MiB).
The failed allocation uses the moments of the smallest cube whose moments
exceed the total memory of the GPU (computed in 64-bit integers with an
overflow check), so that it fails on any GPU, and checks the out-of-memory
status, read with its message right after the call. An allocation that the
backend made once and never freed would be hidden by the warm-up: on CUDA
`--sanitizer` looks for it, on AMD the supplementary test
`tests/backend/amd/run_alloc_balance.sh`, which counts every `hipMalloc`,
`hipFree` and stream of the backend through the linker (`--wrap`) over
repeated cycles of the fields, of the halo exchange and of a failed
allocation.

### Verification

Taylor-Green D3Q19 single precision, NVIDIA A30, NVHPC 24.3, against `61fbe19`
built with `LBFAST_BACKEND=cuda_cpp` (the baseline: the same kernels and halo
exchange, device fields of OpenACC). Final code commit `e48c887`; the jobs of
the final review ran on `908d330`, which adds documentation and comments only;
the jobs of the default build ran on `6385250`, whose default build has the
same code (its preprocessed sources differ only in two `__LINE__` values inside
comments).

| Test | Cases | Result | Job |
|---|---|---|---|
| Moments against the baseline | the eight decompositions of one node (1, `1x1x2`, `2x1x1`, `1x2x1`, `2x2x1`, `2x1x2`, `1x2x2`, `1x1x4`); after steps 1-2, 9-10 (with and without body force) and 1999-2000, and the energy history; `256^3`, 2000 steps, at 1 rank and `1x1x2`; the serial build; every decomposition against one rank | identical bit for bit, 54 comparisons | 1371722 |
| Two nodes | 8 ranks (`2x2x2`, `1x1x8`), and 4 ranks two per node on free GPUs (`2x2x1`, `1x1x4`); 10 and 2000 steps; halo and fields probes; poisoning | identical; probes PASS | 1371730 |
| Restart | see [Restart](#restart) | exact, byte-identical, 468 comparisons | 1371723 |
| Restart with time-limit exits after an even and an odd number of steps | first legs stopped by the time limit at step 104 (FLOP half) and 105 (FLIP half), and at 104 by `nsteps`; second legs stopped by the time limit after 96 and 95 steps from 104, after 95 and 94 steps from 105; `lrestart_full` on and off; 1 rank, `1x1x2`, `2x2x1`; within each build and crossed with the baseline | exact, byte-identical to the uninterrupted runs of both builds and to the same procedure on the baseline, 516 comparisons; the time-limit exit at 104 writes the file of the normal end at 104 | 1371734 |
| `lreadinit` | `rho.raw` (p*), `u.raw`, `v.raw`, `w.raw` of a perturbed Taylor-Green field, 20 steps with body force; 1 rank, `1x1x2`, `2x2x1` | moments, `taylorgreen.dat` and frame 0 identical to the baseline (and the default build to its baseline); frame 0 equal to the input files; the run differs from the one without `lreadinit` | 1371735 |
| Output, byte for byte against the baseline | 3D frames (`.raw` with `.xdmf`; `.vti` at one rank only: on two ranks the parallel VTK writer stops in `MPI_Type_free` with both backends, already at `61fbe19`), 2D planes along x, y, z, the `isfluid` frame, `taylorgreen.dat`, `taylorgreen_theory.dat`, the probe lines; frames at odd and even steps; `stepskip` 1 and 2; with and without body force; `lprint` off; continued runs from even and odd checkpoints (frame numbers continue, files identical to the uninterrupted run); 1 rank, `1x1x2`, `2x2x1`; the same for the default build against `61fbe19` | every file identical, 48 comparisons; the line of the steps executed identical | 1371731 |
| Body force | `64^3`, force (1.0e-5, -0.7e-5, 0.4e-5), mean velocity of the 3D frames of steps 3 to 18 (the frame of step 0 precedes the first moment update); zero force | slope of the mean velocity over the force 0.99997, 1.00000, 1.00000 (x, y, z), mean velocity at step 18 equal to 17.5 times the force; below 1e-12 without force; the baseline and the CUDA Fortran build give the same means | 1371733 |
| `lprint` off | `64^3`, 20 steps, 1 rank and `1x1x2` | moment arrays of the last two steps and mask identical to the run with output (the restart file differs only in its frame counters), and to the baseline; no frame written | 1371733 |
| Layout probe of the fields | every element of the six fields, the eight decompositions, subdomains `32x24x16`, `8x8x8` and the `128^3` grid | PASS on every rank | 1371721 |
| Halo probe and poisoning, fields poisoning (host arrays of the moments and of `forces`; `forces` on the GPU), all the probes together | `128^3`, 10 steps with body force, 1 rank, `1x1x2`, `2x2x1`, `1x2x2` | identical to the baseline; probes PASS | 1371721 |
| Selection and scope | `LBFAST_CUDA_CPP_HALOS=openacc`, invalid values, different settings on the ranks; `isfluid.raw` with one solid node (a build without `DOBENCHMARK`), 1 rank and `1x1x2` | stopped at start-up with a message; the same build runs with an all-fluid `isfluid.raw` | 1371721 |
| Commits C1 to C9 | each one built in both backends, 10 steps at 1 rank and `1x1x2` | identical to the baseline of its backend | 1371724 |
| `compute-sanitizer` | `memcheck` at `1x1x2` and `2x2x1`, with and without the probes; `initcheck` at 1 rank and `1x1x2`, this branch and the baseline | `memcheck`: only the 4 reports per rank of `cuCtxGetDevice` inside `MPI_Init` (UCX), as in step 2; `initcheck`: 0 errors | 1371724 |
| `memcheck --leak-check full`, every report classified by its backtrace, no suppression (`memcheck_classify.py` of the work area) | 10 steps with output and restart; 1 rank, `1x1x2`, `2x2x1`; this branch and the baseline | the same API-error reports in both builds (4 per rank, `cuCtxGetDevice` in UCX during `MPI_Init`); no invalid device access; no report from the backend; leaks only of the OpenACC runtime (the pool of the data region, not returned at exit: 3.1 MB at one rank against 54.7 MB for the baseline, whose fields were in it) and of UCX (CUDA IPC mappings of the MPI transfers, the same in both) | 1371735 |
| State after the time loop (quick check, kept permanently) | steps executed, GLUPS, `taylorgreen_theory.dat` against the baseline, 13 pairs (runs, serial build, default build, restart legs) | 13 of 13 pass; on `6385250`, the commit with the regression fixed by `e48c887`, 11 fail | 1371736, 1371737 |
| Unit tests (`tests/backend`) | life cycle of the context and fields (21 checks) and of the halo exchange (27), under `compute-sanitizer --leak-check full` | all pass; no leak; under the sanitizer the device-memory comparisons are shifted by its own allocations and its 2 errors are the failed allocations the tests provoke | 1371725 |
| Taylor-Green case of the full suite in D3Q19 FP32 | `cuda_cpp` serial, 1 rank, `1x1x2`, `1x1x4`; the baseline at `1x1x4`; `cuda_fortran` serial, `1x1x2`, `1x1x4` | PASS: viscosity error 1.666 %, fit RMS 4.83e-4; `taylorgreen.dat` of this branch and of the baseline byte-identical | 1371725 |
| Default build | preprocessed sources against `61fbe19`; runs at 1, `1x1x2`, `2x2x1`, `1x1x4`; 14 negative builds; CMake against make | code identical (comments and `__LINE__` only), one new empty module; runs identical; refusals as before | 1371724 |
| Full validation suite, default build | 1, 2 and 4 ranks | 5 of 5 at each rank count, every metric equal in all printed digits to the `v1.2.0` runs | 1371711, 1371716, 1371705 |
| Smoke suite, obstacle rank-layout regression, build matrix | default build | 6 of 6; PASS; `compile.sh` and `compile_cmake.sh` 24 of 24 | 1371717, 1371718 |

### Memory and transfers

Taylor-Green `256^3` per rank, jobs 1371726 (context counters, `nvidia-smi`
sampled every 100 ms) and 1371727 (Nsight Systems, one rank, the 179 steps
after the first 20 of a 200-step run):

| Quantity | Baseline | This branch |
|---|---|---|
| device memory of the six fields per rank | (in the OpenACC data region) | 2037.99 MiB |
| peak device memory, one rank | 2403 MiB | 2403 MiB |
| peak device memory per rank, `2x2x1` | 2461 MiB | 2437 MiB (the OpenACC buffers of the moment exchange are no longer created) |
| field copies per time step without output (traced) | none | none |
| copies per output step | `rhoprint`, `velprint` | the same, 2 downloads (counted) |
| host-to-device copies before the loop (traced) | 2102 MiB | 1616 MiB (no copy of `forces` and of the output arrays) |
| device-to-host copies after the loop (traced) | 2102 MiB (copy back of the data region) | 64 MiB (`arr_3d`, still in the data region) |
| restart write (`lrestart_full`) | `update host` of both buffers | 2 downloads, 1535 MiB |
| restart load | copy-in, then `update device` | the setup uploads, then 2 uploads of the loaded buffers |
| memsets per time step (traced) | 3 (the scalar updates) | none |

### Performance

Paired runs, builds made with the same command (`make nvfortran-mpi
GPUCC=80 LBFAST_BACKEND=cuda_cpp`), back to back on the same GPUs in
alternated order, 10 rounds, gnode01 exclusive, no probe, sanitizer or
profiler: **O** `61fbe19`, **N** `e48c887` (jobs 1371728 and 1371729). The
time step is the elapsed time of the loop over the steps; `post` is the time
from the end of the loop to the end of the run (restart write, release),
`setup` from the start of the setup to the start of the loop.

| Case | Step O (ms) | Step N - O | End of run (`post`) N - O | Whole run N - O |
|---|---:|---:|---:|---:|
| `256^3`, 1 rank, 500 steps | 4.515 | +0.36 % [+0.11, +0.61] | -0.38 s (-91 %) | -6.3 % |
| `256^3`, `1x1x2` | 2.615 | -0.36 % [-0.76, +0.04] | -0.23 s | -6.6 % |
| `256^3`, `2x2x1` | 2.087 | -0.64 % [-2.18, +0.90] | -0.11 s | -3.1 % [-8.1, +2.0] |
| `256x256x512`, `1x1x2` | 4.761 | +0.06 % [-0.31, +0.43] | -0.39 s | -6.5 % |
| `512x512x256`, `2x2x1` | 6.156 | +1.53 % [+0.56, +2.51] | -0.42 s | -4.5 % |
| `256^3`, 1 rank, output every 10 steps | 9.492 | +0.34 % [-0.47, +1.15] | -0.39 s | -4.7 % |
| `256^3`, 1 rank, raw frames every 50 steps | 6.779 | +0.23 % [-0.83, +1.28] | -0.38 s | -7.5 % |
| `256^3`, 1 rank, 20 steps, restart written | | | 1.50 -> 1.15 s | -7.1 % |
| `256^3`, 1 rank, 20 steps from a restart file | | | -0.38 s | -7.8 % |

- The end of the run is 0.1 to 0.4 s shorter: the data region no longer
  copies the fields back to the host.
- The output step does not change (`print` timer, 51 and 107 ms per call,
  differences within the noise), and the setup is 1 % shorter in the output
  cases and unchanged otherwise.
- The time step does not change in five of seven cases; it was 0.36 % longer
  at one rank and 1.5 % longer at `512x512x256` on `2x2x1` in this job. A
  second job with three builds (12 rounds, job 1371732: O, **M** `73e192e`,
  the device fields of the context still on the default stream of CUDA
  Fortran, and N) does not reproduce these two differences: N - O is +0.08 %
  [-0.12, +0.29] at one rank and +0.59 % [-0.46, +1.64] at `512x512x256`
  (M - O +0.23 % and +1.10 % [+0.37, +1.84], N - M -0.15 % and -0.50 %, both
  within the noise). The time step changes by less than about 1 %, with no
  consistent sign.
- At one rank the halo exchange (26 periodic copies) takes 5 to 7 us more per
  call (+1.2 to +1.7 %, 12 of 12 rounds in both jobs): about two thirds of it
  appear with the device fields of the context (M - O +1.19 %), the rest with
  the stream of the context (N - M +0.53 %). The cause is not identified; the
  host work per call grew (the identifier is resolved and checked by the
  context at each call).

### Known problems found during step 3, outside its changes

Each is a separate problem, present before step 3, recorded and not changed:

- **`forces` uninitialized in the default backend (fixed).** It was
  allocated without initialization and written only at fluid nodes (by
  `moments_LB_kernel`; with `FUSED_MOMENTS` not at all), while the CUDA
  Fortran fused kernel reads it also at the nodes that are not fluid. Default
  builds without `INTERNAL_OBSTACLES` that read solid nodes from
  `isfluid.raw` depended on that memory: with the heap filled with nonzero
  bytes (`MALLOC_PERTURB_`), such runs, with one component (`FUSED_MOMENTS`)
  or two, became NaN at every node. `forces` is now set to zero once, right
  after its allocation and before the OpenACC copy to the GPU (the force those
  nodes receive); the kernels are unchanged. The `cuda_cpp` build zero-fills
  its own device copy of `forces` and refuses solid nodes. This does not
  qualify the configurations that read other fields nobody writes: the
  non-periodic faces without `INTERNAL_OBSTACLES` and the face planes of the
  open faces (`openbc = 1`), whose halo is never written (README, "Periodic
  Boundary Conditions"), and `MULTIHIT`, whose forcing arrays `ABCx`, `ABCy`,
  `ABCz` were allocated but never set. All three were closed in 2026-12: a
  non-periodic axis without `INTERNAL_OBSTACLES` is refused at start-up, and
  the halo beyond every non-periodic face is solid and never read, so the
  open-face and wall-face runs no longer depend on the content of memory (O8);
  the ABC forcing of `MULTIHIT` is set at start-up on the default backend
  (O9; `cuda_cpp` refuses `MULTIHIT`).
- **A build without `DOBENCHMARK` did not compile (fixed).** `LBFAST.f90`
  used `MYSIDE` in its weak-scaling block but defined it only under
  `DOBENCHMARK`. The default is now defined in every build, and such builds
  compile with both backends and both host compilers; their input is checked
  at start-up (README, "Required Parameters, Defaults and Checks").
- **Intermittent compiler crash on gnode02.** Under the four parallel builds
  of `compile_cmake.sh`, `nvfortran` sometimes stops with a segmentation fault
  on a file the change does not touch; the preset builds alone, and the whole
  matrix builds on gnode01.
- **Parallel VTK writer.** With `lvtk = .true.` on two or more ranks the
  `.vti` files are 8 times too large and the run stops in `MPI_Type_free`,
  with both backends; one rank and the raw writers are not affected.

### Residual dependencies of the `cuda_cpp` build after step 3

This is the inventory made at the end of step 3; step 4 removed the OpenACC
items ([Build without OpenACC](#build-without-openacc)). After step 3 no OpenACC construct and no CUDA Fortran kernel acts on a field
at run time, but the `cuda_cpp` build still needs `nvfortran -acc -cuda`. The
list below comes from the sources preprocessed with the flags of
`make nvfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp` and the Taylor-Green
D3Q19 single-precision configuration; "removable" means that nothing in this
configuration needs it, "needed" that a replacement is required before the
dependency can go.

| Dependency | Where | Role in `cuda_cpp` | Status |
|---|---|---|---|
| `-acc` at compile and link time | `lbfast_build.mk` (`LBFAST_FFLAGS`, `LBFAST_LDFLAGS`), `CMakeLists.txt` | every Fortran source; `use openacc` in `vars_module.f90`, `mpi_module.f90`, `profiling_m.f90`, `integrator_module.f90`, `LBFAST.f90`, `use accel_lib` in `print_module.f90` | removable once the items below are replaced or guarded |
| OpenACC data region | `integrator_module.f90` (`!$acc data copy(...) create(...)`) | copies scalars and tables (`step`, sizes, `arr_3d`, `intpbc_dir`, `links_pops`, the `*_extr` tables, `auxfields`, `locauxfields`, ...) and creates the MPI buffers of the other exchanges; no kernel of this configuration reads them (no OpenACC kernel is launched); at the end of the run it copies `arr_3d` back (64 MiB at `256^3`) | removable |
| `!$acc wait` | integrator (after the region entry, time-limit checks), `fused_LB_cuda`, `halo_hfields_wait`, `fields_finalize`, `restart_load`, `write_restart`, `current_time`, the reductions of `mpi_module.f90` | no OpenACC work is pending in this configuration | removable |
| `!$acc routine seq` | six functions of `vars_module.f90` | device versions not called | removable |
| GPU selection | `start_mpi`, `setup_mpi` (`acc_get_num_devices`, `acc_set_device_num`, `mydev`) under `_OPENACC` | `mydev`, the GPU of the rank, given to the context | **needed**: a backend device count and selection (without it every rank uses GPU 0) |
| device queries | `acc_get_device_type`, `acc_get_device_num`, `acc_get_num_devices` (`LBFAST.f90`), `printDeviceProperties` and `get_memory_gpu` (`accel_lib`) of `print_module.f90` | the device printout and the "DEVICE memory occupied" lines | removable (diagnostics) or replaced by `lbfast_ctx_memory` |
| `acc_is_present` | `check_not_present` of `backend_fields_module.f90` (under `_OPENACC`) | proves that OpenACC holds no field | removable with `-acc` |
| `acc_get_cuda_stream` | `backend_halo_module.f90`, a `bind(C)` binding not guarded | printed by the halo probe | removable; must be guarded before linking without the OpenACC runtime |
| OpenACC exchanges | `mpi_module.f90` (`packaging_*`, `depackaging_*`, `exchange_*_intpbc`, `exchange_*_wait`) | not called (the moments by the backend, no other exchange in this configuration) | without `-acc` they compile into host loops that nothing calls |
| `-cuda` and `use cudafor` | the eight `lb_cuda_*.f90` modules | the CUDA Fortran kernels of the default backend, compiled and not launched | removable from a `cuda_cpp` build after the split below |
| `setup_cuda` | `lb_cuda_driver_module.f90` | `cudaSetDevice(mydev)` (the context sets the device again), `cudaGetDeviceProperties` (printout, `mshared`), the `constant` sizes of `lb_cuda_vars_module.f90` (read only by CUDA Fortran kernels), tile checks and grids | tile checks needed (vendor-neutral); the rest removable |
| `fused_LB_cuda` | `lb_cuda_driver_module.f90` (uses `cudafor`) | the C++ branch uses only `cudaSuccess` and the `!$acc wait`; the launch is in the backend | needed as a wrapper, to move into a module without `cudafor` |
| `cuda_cpp_probe` and `printDeviceProperties(prop)` | `lb_cuda_driver_module.f90` | the interface probe (`LBFAST_CUDA_CPP_PROBE=1`); `type(cudaDeviceProp)` | the probe to move with the wrapper; the printout removable |
| link by `nvfortran -cuda` | `LBFAST_LDFLAGS`; CMake `CMAKE_CUDA_RUNTIME_LIBRARY None` | provides the CUDA runtime to the `.cu` objects | needed as long as CUDA Fortran objects are linked; otherwise `-lcudart` with any linker |
| CUDA runtime in the backend | `backends/cuda/*.cu` (`cudaMalloc`, streams, `cudaMemcpyAsync`, `cudaMemGetInfo`, `cudaPointerGetAttributes`, `cudaFuncSetAttribute`) | the backend itself | needed (the CUDA backend); a HIP backend replaces the host file |
| NVTX | `backends/cuda/lbfast_halo_cuda.cu`, only with `LBFAST_NVTX=1` | profiling ranges | optional, off by default |
| NVML | `nvml_wrapper.c`, `nvml_interface_module.f90`, only with `_NVML` (`make nvfortran-nvml*`, `-DLBFAST_NVML=ON`) | power and energy | optional, off by default; not exercised with `cuda_cpp` |
| GPU-aware MPI | `MPI_Isend`/`MPI_Irecv` on the device buffers of the halo exchange | the transfers between ranks | needed (or host staging, `lbfast_halo_buffer_location` = 2) |

A build without OpenACC (step 3b) therefore needs, in this order: a device
count and selection in the backend; the guard of `acc_get_cuda_stream`;
backend replacements or guards for the device printout and the memory lines;
a make and CMake variable that drops `-acc` for `cuda_cpp`; then the proof
that the executable has no `acc_` symbol, that `NVCOMPILER_ACC_NOTIFY` is
silent and that the results are identical bit for bit to the build with
`-acc`. A build without CUDA Fortran (for HIP) also needs the vendor-neutral
part of `lb_cuda_driver_module.f90` (tile geometry, the wrapper of the fused
step, the probe) in a module without `cudafor`, the `lb_cuda_*` modules left
out of the build, and a link without `nvfortran -cuda`.

## Build without OpenACC

Since step 4 the `cuda_cpp` build compiles and links without OpenACC (`-acc`).
In step 4 the CUDA Fortran modules `lb_cuda_*.f90` were still compiled (with
`-cuda`) and linked, and `setup_cuda`, `fused_LB_cuda` and the interface probe
still lived in `lb_cuda_driver_module.f90`; step 5 removed them from the C++
build ([Build without CUDA Fortran](#build-without-cuda-fortran)). The default
backend is unchanged: its sources preprocess to the same code and its `make`
command lines are the same.

### Build features

Before step 4 the macro `_OPENACC`, which `nvfortran -acc` defines, also meant
"this build runs on a GPU": without `-acc` the preprocessor would have removed
the call of `setup_cuda`, the selection of the GPU of each rank and the import of
`fused_LB_cuda`. `defines.h` now derives build features, and every condition of
the sources names the feature it needs:

| Feature | Defined when | Meaning | Used by |
|---|---|---|---|
| `LBFAST_GPU` | `_OPENACC` or `LBFAST_CUDA_CPP` | the build runs on a GPU (every supported build) | the call of `setup_cuda`, the printouts `GPU VERSION COMPILED` and `TILE_DIM*` (`LBFAST.f90`) |
| `LBFAST_CUDA_FORTRAN` | `LBFAST_GPU` and not `LBFAST_CUDA_CPP` (since step 5; `LBFAST_GPU` in step 4) | the CUDA Fortran modules `lb_cuda_*.f90` are part of the build | the import of `setup_cuda` and of `fused_LB_cuda`; the guard at the top of each `lb_cuda_*.f90` |
| `LBFAST_DEVICE_API` | `LBFAST_CUDA_CPP` | the GPUs are counted, selected and described through the [device interface](#devices) of the backend, not through OpenACC | `start_mpi`, `setup_mpi`, the device printout and the memory lines |
| `LBFAST_OPENACC_FIELDS` | `_OPENACC` and not `LBFAST_CUDA_CPP` | the fields and tables of the time loop have device copies in the OpenACC data region of the integrator | the data region (default backend only) |
| `_OPENACC` (compiler) | `-acc` | the OpenACC runtime and its API: `acc_*` calls, directives, `host_data` | the OpenACC calls; the CUDA Fortran wrappers that pass OpenACC device copies to their kernels |

Without OpenACC, the wrappers of `lb_cuda_driver_module.f90` that pass the
OpenACC device copies of the arrays to CUDA Fortran kernels (`host_data`)
cannot be compiled. The five that the configuration of the C++ backend would
compile (`test_LB_cuda`, `moments_LB_cuda`, `moments_LB_cuda_int`,
`moments_LB_cuda_ext`, `LB_int_boundary_cuda`) exist only with `_OPENACC`, and
the integrator and `boundary_cds_module.f90` import them only then. None of
them is called by the C++ backend.

### Devices

`backends/lbfast_backend.h`, section "Devices", is a C interface independent of
any context; `backends/cuda/lbfast_device_cuda.cu` implements it for CUDA.

| Function | Does | GPU context |
|---|---|---|
| `lbfast_device_count` | number of visible GPUs (none: 0, a success) | none created |
| `lbfast_device_select` | makes a GPU current and records it; refuses a GPU out of range, and another GPU once one is selected | creates the context of that GPU only (`cudaSetDevice`, which initializes the primary context since CUDA 12.0) |
| `lbfast_device_current` | the current GPU, which must be the selected one | refused before a selection |
| `lbfast_device_query` | a `lbfast_device_info` structure: name, UUID, PCI address, memory, compute capability, attributes, driver and runtime versions | none created |
| `lbfast_device_memory` | free and total memory of the selected GPU | refused before a selection |
| `lbfast_device_contexts` | diagnostic: the GPUs with an active primary context in the process (`cuDevicePrimaryCtxGetState`, obtained through `cudaGetDriverEntryPoint`: no link to `libcuda`) | none created |
| `lbfast_device_driver_mapped` | diagnostic: whether `libcuda` is mapped in the process (`/proc/self/maps`, no call of the GPU runtime) | none |

Once a GPU is selected, `lbfast_ctx_create` refuses a context on another GPU.
The Fortran interfaces and the interoperable `lbfast_device_info` type are in
`backend_interface_module.f90`; `tests/backend/test_device_api.cu` is the unit
test.

### Selection of the GPU of each rank

The policy stays in Fortran and is unchanged: the rank uses the GPU
`mod(node_rank, ndev)` among those it sees, `node_rank` being its rank in the
communicator of the ranks of its node (`MPI_Comm_split_type`). With
`LBFAST_DEVICE_API`, `start_mpi` does:

1. `MPI_Init` and `node_rank`, as before;
2. `lbfast_device_count`: the first call of LBFAST to the GPU runtime, which
   creates no context; no visible GPU stops every rank with
   `ERROR: rank R: no GPU visible to this rank`;
3. `mydev = mod(node_rank, ndev)`;
4. `lbfast_device_select(mydev)`: the context of that GPU, and of no other.

`setup_mpi` selects the same GPU again and checks that it is current, as the
default build does with OpenACC; `fields_setup` creates the context of the
fields on it. During the transition, while the C++ backend was still built
with OpenACC, the OpenACC runtime was also told the selected GPU
(`acc_set_device_num`); without `-acc` that call does not exist.

### Device report

With `LBFAST_CUDA_CPP_DEVICE_REPORT=1` every rank prints, after the selection
and at the end of the run, in rank order, one line of key-value fields:

```text
device report after the selection: rank 1 node_rank 1 pid 3347432 host gnode01 CUDA_VISIBLE_DEVICES=3,2,1,0
 ndev 4 device 1 uuid GPU-fea8534f-... pci 0000:CA:00.0 contexts_after_MPI_Init 0000 contexts_now 0100
 driver_mapped_at_start 1 driver_mapped_after_MPI_Init 1 name NVIDIA A30
```

(one line in the output). `device` is the logical index among the visible
GPUs (after `CUDA_VISIBLE_DEVICES`), `uuid` and `pci` identify the physical
GPU. `contexts_after_MPI_Init` is the state recorded after `MPI_Init` and the
count, before the selection: a GPU context created by the MPI library during
`MPI_Init` would appear there, apart from the one LBFAST creates;
`contexts_now` must show the selected GPU only. The two vendors activate the
primary context at different moments. With CUDA (12.0 and later)
`cudaSetDevice` initializes the primary context, so the selected GPU is
already active in the line after the selection, as in the example. With HIP on
AMD there is no context of the driver: `hipDevicePrimaryCtxGetState`
(deprecated) reports an "active" flag of the runtime's device, which the first
allocation sets (not `hipSetDevice`, not `hipMemGetInfo`) and which stays set
after every release (measured with ROCm 6.3.4, LUMI, job 24517401). On AMD
`contexts_now` is therefore 0 in the line after the selection and shows the
selected GPU in the line at the end of the run (the context of the fields
allocates at the setup); with the `select_gpu` wrapper of LUMI every rank sees
one GCD, so the field has one digit. `driver_mapped_*` tell whether
`libcuda` was mapped before and after `MPI_Init`; with `nvfortran -cuda` it is
mapped at start-up (a dependency of the executable), so the context fields are
the evidence. The work area of step 4 compares the report with the launcher
(rank, node-local rank, process id, `CUDA_VISIBLE_DEVICES`, through a wrapper)
and with `nvidia-smi --query-compute-apps`, also with `CUDA_VISIBLE_DEVICES`
reversed and given as UUIDs.

### Make and CMake

`lbfast_build.mk` separates the OpenACC flag (`LBFAST_ACCFLAGS = -acc`) from
the common Fortran flags (`LBFAST_FFLAGS = -cpp`) and from the link flags
(`LBFAST_LDFLAGS = -cuda`). The default backend puts it back where it was, at
compile and link time; `cuda_cpp` builds without it, and in step 4 only the CUDA
Fortran sources and the link got the GPU options (the lines of step 4; those
of step 5 are in [Sources and link](#sources-and-link)):

```text
mpif90 -O3 -cpp -DLBFAST_CUDA_CPP -DMPI -c integrator_module.f90
mpif90 -O3 -cpp -DLBFAST_CUDA_CPP -cuda -gpu=cc80,lineinfo,ptxinfo,maxregcount:64 -Minfo=accel -c vars_module.f90
mpif90 -O3 -cpp -DLBFAST_CUDA_CPP -cuda -gpu=cc80,lineinfo,ptxinfo,maxregcount:64 -Minfo=accel -c lb_cuda_fused_module.f90
mpif90 -O3 -cuda -gpu=cc80,lineinfo -Minfo=accel -DMPI -o main.x ...
```

In step 4 one host source kept the flags of the CUDA Fortran sources in the
`cuda_cpp` build: `vars_module.f90` (`LBFAST_CUDA_CONST_SOURCES`), whose named
constants (the parameter arrays of the lattice: `p`, `ex`, `dex`, `opp`, ...)
the CUDA Fortran kernels read on the GPU. nvfortran gives module constants a
device image only in a module compiled with `-acc` or `-cuda`: with
`vars_module.f90` compiled for the host only, nvfortran 24.3 stops with a
segmentation fault in `fort2` on `lb_cuda_boundary_module.f90`, whose kernel
indexes them. The exception ended with the CUDA Fortran sources in step 5.

`tests/check_build_systems.py --backend cuda_cpp` compares the make and CMake
builds of `cuda_cpp`, CUDA sources included.

## Build without CUDA Fortran

Since step 5 the `cuda_cpp` build compiles no CUDA Fortran source: the GPU
code of the C++ build is the backend alone, and the host code is Fortran
without GPU extensions, built by nvfortran without `-acc` and `-cuda` or by
gfortran. The default backend is unchanged (its sources preprocess to the same
code; its only new file is the empty `backend_driver_module.f90`).

### Host side of the fused step

`backend_driver_module.f90` (an empty module without `LBFAST_CUDA_CPP`, like
the other `backend_*` modules) holds what the C++ build needs from
`lb_cuda_driver_module.f90`, without CUDA Fortran or OpenACC:

- `setup_tiles`, the part of `setup_cuda` that does not depend on the GPU
  language: the checks of the tile sizes, the number of array blocks and the
  printouts of rank 0, with the description of the GPU from the
  [device interface](#devices) in the lines of `printDeviceProperties`;
- `fused_LB_backend`, the step of the fused kernel through the backend (the C++
  branch of `fused_LB_cuda`; the success status is compared with 0);
- the [interface probe](#interface-probe) `cuda_cpp_probe`, which also prints
  the bits of `omega`, `fx`, `fy`, `fz` as the launcher received them
  (`lbfast_fused_lb_last_scalars`).

The main program and the integrator import them under the names of
`lb_cuda_driver` (`setup_cuda`, `fused_lb_cuda`), so the calls do not change.
`lb_cuda_driver_module.f90` has the code of the default backend again.

### Sources and link

make leaves the `lb_cuda_*.f90` sources out of the build of `cuda_cpp`
(`F_SOURCES`), and `defines.h` does not define `LBFAST_CUDA_FORTRAN` for it, so
an `lb_cuda_*.f90` compiled by mistake stops with its `#error`. No Fortran
source gets `-acc`, `-cuda` or a GPU option (the debug checks stay). The
executable is linked by the Fortran compiler alone, with the static CUDA
runtime of the toolkit of `NVCC`: `-L$(CUDA_LIBDIR) $(LBFAST_CUDART_LIBS)`,
`LBFAST_CUDART_LIBS = -lcudart_static -ldl -lrt -lpthread`, `CUDA_LIBDIR` being
the `lib64` directory of the toolkit that `nvcc --dryrun` names (`TOP`); set
`CUDA_LIBDIR` to use another. `cudart-check` stops the build before the link
when `libcudart_static.a` is not there. The debug builds also link the C++ run time
(`LBFAST_CXX_RUNTIME_LIBS = -lstdc++`): the backend objects that `nvcc`
compiles without optimization keep exception tables that name
`__gxx_personality_v0`; the optimized ones do not. With `make nvfortran-mpi`:

```text
mpif90 -O3 -cpp -DLBFAST_CUDA_CPP -DMPI -c integrator_module.f90
nvcc -O3 -std=c++17 -lineinfo -Xptxas -v -maxrregcount=64 -arch=compute_80 -code=sm_80 -DLBFAST_CUDA_CPP -c backends/cuda/lbfast_fused_cuda.cu -o backends/cuda/lbfast_fused_cuda.o
mpif90 -O3 -DMPI -o main.x ... -L<toolkit>/lib64 -lcudart_static -ldl -lrt -lpthread
```

CMake leaves the same sources out and links `CUDA::cudart_static` of
`FindCUDAToolkit`, the toolkit of the CUDA compiler; `CMAKE_CUDA_RUNTIME_LIBRARY`
stays `None`, so the runtime is linked once. CMake does not add to the link the
implicit link directories and libraries it detects for the CUDA compiler (those
of the toolkit and of the host compiler of `nvcc`): with gfortran and an `nvcc`
whose host compiler is another gcc, the directories of that gcc would come first
and give the linker an older libgfortran. The compile options of the MPI
Fortran wrapper (`-fexceptions -pthread` with an Open MPI built by gcc) are
given to the Fortran sources and the C helpers, as `mpif90` and `mpicc` give them in make,
but not to the CUDA sources, which make compiles with `nvcc` and no wrapper.
`tests/check_build_systems.py --backend cuda_cpp` compares the two, also for the
gfortran targets; it compares the `nvcc` binary and its host compiler by their
resolved paths, and a make command through an MPI wrapper with the flags the
wrapper adds (`--showme:compile`).

The objects of the backend are not reproducible byte for byte, even with the
same command in another build tree: `nvcc` embeds the names of its temporary
files, a hash per compilation in the names of anonymous-namespace symbols and,
with `-lineinfo`, absolute paths. Their device code is: the SASS of every
kernel is the same in such builds, and in the nvfortran and gfortran builds.

### Link dependencies

The executables of the C++ build on Medooza (`readelf -d`, `ldd`, `nm`, and the
libraries loaded in a run, `LD_DEBUG=libs,files`):

| | nvfortran, HPC-X (`nvfortran-mpi`) | gfortran, Open MPI 4.1.6 (`gfortran-mpi`) |
|---|---|---|
| CUDA runtime | static (`libcudart_static.a` of the CUDA 12.3 of NVHPC 24.3): one definition of each `cuda*` function, no `libcudart.so` needed | the same |
| CUDA driver | `libcuda.so.1`, loaded at run time by the runtime | the same |
| Fortran run time | `libnvf`, `libnvomp`, `libnvcpumath`, `libnvc` (and `libnvhpcatm`) | `libgfortran.so.5`, `libquadmath`, `libmvec` (glibc vector math) |
| MPI | `libmpi*` of HPC-X 2.17.1 | `libmpi*` of the Open MPI built by gcc 12.2.1, `libxpmem` |
| OpenACC, CUDA Fortran | none | none |
| loaded at run time by MPI | UCX transports; `libuct_cuda` loads the shared `libcudart.so.12` of NVHPC | UCX transports; the CUDA plugin of hwloc loads the shared `libcudart.so.12` of the CUDA 12.3.2 module (and its OpenCL plugin `libOpenCL`) |

The build itself links the CUDA runtime once; the MPI libraries load a second,
shared CUDA runtime for their own use at run time, as they do with any CUDA
application. The backend uses the static one (`compiled with CUDA 12030, CUDA
runtime 12030` at start-up). Serial builds have the same list without MPI.



### Host compilers

| | nvfortran | gfortran |
|---|---|---|
| make targets | `nvfortran`, `nvfortran-mpi`, `nvfortran-debug`, `nvfortran-mpi-debug` (and the NVML targets) | `gfortran`, `gfortran-mpi`, `gfortran-debug`, `gfortran-mpi-debug` |
| CMake | NVHPC Fortran compiler | GNU Fortran compiler (`FC=gfortran`) |
| Backends | both | `cuda_cpp` only: the targets (`gnu-check`) and CMake refuse the default backend, which needs OpenACC and CUDA Fortran |
| Fortran flags | `LBFAST_FFLAGS` and the options of the build type | `LBFAST_GNU_FFLAGS = -cpp`; `-O3`, or `-O0 -g` with `-fcheck=all -fbacktrace -finit-real=snan -finit-integer=-99999999 -ffpe-trap=invalid,zero,overflow`; no `-march`, no fast-math option, the standard line length |
| C helpers | `nvc` (`mpicc`) | `gcc` (`mpicc`) |
| MPI | the MPI library of the NVIDIA HPC SDK | an MPI library built with gfortran: its `mpif90` wrapper and its Fortran module `mpi` (make: `gnu-check` refuses a wrapper that does not call gfortran; CMake: `MPI_Fortran_HAVE_F90_MODULE`). The module of another compiler cannot be used |
| Backend | `nvcc` (`NVCC`) | the same `nvcc` |

The backend objects do not depend on the host compiler of the Fortran code, but
they do depend on `nvcc` and on its own host compiler. On Medooza the modules of
the gcc Open MPI load another CUDA 12.3 toolkit (12.3.2, `nvcc` V12.3.107) and
put the g++ 12 of gcc-toolset-12 first in the PATH; to obtain the backend
objects of the nvfortran builds, give the `nvcc` of NVHPC 24.3 and the system
g++ explicitly:

```bash
module purge
module load intel/gcc/gcc-12 intel/gcc-12.2.1/openmpi-4.1.6
make gfortran-mpi GPUCC=80 LBFAST_BACKEND=cuda_cpp \
  NVCC="/opt/share/sdk/intel/nvidia_hpc_sdk/Linux_x86_64/24.3/cuda/12.3/bin/nvcc -ccbin /usr/bin/g++"
```

and, with CMake, `CUDACXX=<the same nvcc>` and `CUDAHOSTCXX=/usr/bin/g++`.

Five constructs that nvfortran tolerates and gfortran refuses, or that its
checks stop, were fixed without changing what any build computes:

- `coordblock` (`vars_module.f90`), which returns an array, was declared
  `elemental` and is now `pure` (nothing calls it);
- the `use vars` list of `mpi_module.f90` named `rho` and `f`, and the
  `use mpi_template` list of `integrator_module.f90` named `lbuff`, none of
  which exists;
- `driver_read_init_raw` (`lreadinit`) copied the phase field, which is
  allocated only with `TWOCOMPONENT`, in every build; gfortran stopped with a
  segmentation fault in the copy of the unallocated array;
- the two-droplet initial condition, computed in every build before the
  benchmark one overwrites it, divided by `rhophi_loc`, undefined without
  `TWOCOMPONENT`; it raised the IEEE invalid flag and stopped the gfortran
  debug build (`-ffpe-trap=invalid`). One-component builds now use 1.

`PRINTHALF` (half-precision output, `real(kind=2)`) stops a build with a
compiler other than nvfortran. The gfortran debug build
(`-fcheck=all -finit-real=snan -ffpe-trap=invalid,zero,overflow`) runs the
paths of the scope (analytic and `lreadinit` initial conditions, output,
restart and continuation, time-limit exit, every diagnostic of the backend, 1
to 4 ranks and serial) with no run-time error and no trap.

### Results across host compilers

The GPU code is the same with both host compilers (the same backend objects or
the same SASS), and so are the scalars the launcher receives (`omega`, `fx`,
`fy`, `fz`, bit for bit: interface probe). What differs is computed on the host:

- **Analytic initial conditions.** The Taylor-Green initial state is computed
  on the host in single precision with the scalar `sincos`, `cos` and `tanh`
  of each run time (`__fs_*` of NVHPC, glibc for gfortran), whose results
  differ by an ulp at some arguments; gfortran vectorizes none of these calls
  (the initial condition is the same with `-fno-tree-vectorize`; `libmvec` is
  used elsewhere in `vars_module.f90`). At 64^3
  and 128^3 about half of the nodes of p*, u, v, pxx, pyy, pxy differ at step 0,
  by 3-8 ulp of the field scale; the GPU then carries the difference (after 1000
  steps u within about 10 ulp of its scale; the energy within 3e-8).
- **`lreadinit`.** p*, u, v, w are read from the files bit for bit by both
  builds. Until 2026-12 the second-order moments kept the analytic initial
  condition of each build, so the two builds differed from step 0; since O10-B
  they are set to `u_a u_b` of the velocity read (one rounded product per
  moment), the same in both builds.
- **Restart.** Continuing from the same checkpoint, the two builds compute the
  same state bit for bit ([Restart across host compilers](#restart-across-host-compilers)),
  with `MULTIHIT` since revision 2 of its ABC forcing (next item).
- **The ABC forcing of `MULTIHIT`.** `setup_abc_forcing` computes the field on
  the host at every start, restarts included (the field is not in the restart
  file), and rounds it once to the arithmetic kind. Revision 1 (up to
  `955c3c8`) worked in real64 with the `sin` and `cos` of each run time
  (`__fd_sincos` of NVHPC, `sincos` of glibc for gfortran). For the `64^3`
  deck of the tests (amplitude 1e-5, mode 1), 191,424 of the 786,432 values
  differed by at most 4 ulp of the amplitude; in real32 only 9,216, all at the
  zeros of the field. In FP64 the two builds therefore differed from the first
  step, even when they continued the same checkpoint (4.5-12.2 ulp of the field
  scale after one step, 83-126 after 100 steps, D3Q15, D3Q19, D3Q27; job cl
  1382417 of the notes repository), and the restart rules did not see it.
  **Revision 2** (2026-12-31, [The ABC field, revision 2](#the-abc-field-revision-2-2026-12-31-experimental))
  computes the field without the math library of the host compiler and records
  its fingerprint in the restart file (scalar id 61, X17). The two builds now
  compute the same field and continue the same checkpoint bit for bit in every
  precision, the 18 AMD checkpoints of revision 1 included.
- **Diagnostics and output.** On the same fields the host reductions give the
  same results; the order of the MPI reductions changes the last digits with
  the decomposition in the same way with both compilers. The standard output
  differs only in the list-directed lines (gfortran writes other widths and
  digits), and at the end nvfortran prints `FORTRAN STOP` per rank while
  gfortran reports the IEEE flags raised (underflow only).
- **Representation.** The kinds of the C interface are the same (`c_int` 4,
  `c_float` 4, `c_double` 8, `c_intptr_t` and `c_size_t` 8). `.true.` is -1
  (all bits) with nvfortran and 1 with gfortran; no logical crosses the C
  interface or enters the restart file (the trailer stores integers). The count
  rate of `system_clock` differs (gfortran 1e9/s with 64-bit integers); the
  timers use 64-bit counts. `random_seed` and `random_number` are those of each
  run time (not used in the scope).

### Restart across host compilers

A restart file of the C++ build can be continued by the build of the other
host compiler. Two things are distinguished, and they are not reproduced to the
same degree:

- **The dynamic state is bit-identical** (with `MULTIHIT` since revision 2 of
  its ABC forcing: [Results across host compilers](#results-across-host-compilers)).
  A checkpoint written by one host
  compiler and continued by the other gives, in both directions, the moment
  arrays of both buffers, the mask and the trailer of the uninterrupted run of
  the writer bit for bit. The GPU computes the state with the same backend
  objects, and the file holds all of it. This was checked with even and odd
  checkpoints, full and ordinary restart files, a body force, and normal and
  time-limit exits: on one node at 1 rank, `1x1x2` and `2x2x1` (96
  continuations, job 1371815), and on two nodes with 8 ranks, `2x2x2` and
  `1x1x8` (64 continuations, job 1371916).
- **The normalized Taylor-Green diagnostic reproduces only to about 1e-7.** At
  a restart `open_taylorgreen` recomputes its reference energy `Ekin0` from the
  analytic initial condition of the continuing build. That initial condition
  is computed on the host with the single-precision `sin` and `cos` of each run
  time (NVHPC or glibc), which differ by one ulp at some arguments, and `Ekin0`
  is not stored in the file. After a cross-compiler restart the energy E is
  the same, but every later row of `taylorgreen.dat` has E/E0 scaled by a
  constant factor: it differed from 1 by 9.4e-8 on `64^3` and by 9.8e-8 on
  `64x64x128`. log(E/E0) is shifted by the same amount. The rows before the
  checkpoint are unchanged. With one compiler the continuation is exact,
  diagnostics included.

This is the contract adopted (no change of the restart format; see
[`RESTART.md`](RESTART.md), section 2, "State and diagnostics across host
compilers"). The file records neither the host compiler nor `Ekin0`, so no
check or message tells the two cases apart. A continuation that must also
reproduce the Taylor-Green diagnostic bit for bit has to use the host
compiler of the writer.

On two nodes (job 1371916) the comparison was also made directly between the
two builds. A full checkpoint at step 104, written by either build, was
continued by both for 96 steps with 3D frames every 24 steps. The final
restart files of the two continuations and all their frame files are
byte-identical, at `2x2x2` and at `1x1x8`. Started from their own analytic
initial conditions, each build gives on 8 ranks over two nodes the state of
its own one-rank run bit for bit. The gcc Open MPI used UCX: `cuda_ipc`
within a node, and `rc_mlx5` with `cuda_copy` staging between the nodes, as
HPC-X did.

## HIP backend

`LBFAST_BACKEND=hip_cpp` (experimental, 2026-12; in `development` since 2026-12-15) builds the same backend
sources for AMD GPUs through HIP, with the scope of `cuda_cpp` ([Scope](#scope)): D3Q15, D3Q19 and D3Q27 with the
second-order kernel, single precision, one component without obstacles (`FUSED_MOMENTS`), 8 x 8 x 8 tiles, fully
periodic domain. The Fortran host is the
one of `cuda_cpp` (gfortran is the first host compiler of the port), the C interface `backends/lbfast_backend.h`
is unchanged. CUDA Fortran stays the default backend; `cuda_cpp` is unchanged (below). On AMD the backend is
qualified in that scope on MI250X GCDs with ROCm 6.3.4, up to 16 GCDs on two nodes: D3Q19 since 2026-12-15
([Verification on AMD](#verification-on-amd-2026-12-15-lumi-g)), D3Q15 and D3Q27 since 2026-12-16, together with the
code of `development` they were integrated into
([Verification on AMD of the lattices](#verification-on-amd-of-the-lattices-2026-12-16-lumi-g)); no other AMD
configuration is qualified.

| | status (2026-12-15) |
|---|---|
| implementation | the four host sources of `backends/cuda/` through `backends/common/lbfast_gpu_runtime.h`, make and CMake, the Fortran host of `cuda_cpp`, the backend identity of the restart file (backend code 2 and the platform bit); any configuration outside the scope is refused at build time (`backends/lbfast_backend_check.h`) or at start-up |
| compilation for AMD | ROCm 6.3.4 (hipcc, AMD clang 18) with GNU Fortran 14.3 through the Cray wrapper `ftn`, make and CMake (LUMI-G); ROCm 7.2.4 of conda-forge for gfx90a with gfortran 12.2.1, compile and link only (Medooza) |
| qualification on AMD hardware | MI250X GCDs (gfx90a), ROCm 6.3.4, Cray MPICH 8.1.32, up to 16 GCDs on two nodes: unit tests, device mapping, GPU-aware MPI, decompositions, split restarts on one node, Taylor-Green; performance measured without a threshold ([Verification on AMD](#verification-on-amd-2026-12-15-lumi-g)); D3Q15 and D3Q27 and the integrated code: single-step oracle, uniform flow, conservation, probes and poisoning, decompositions up to 2x2x4 on two nodes, restarts on and across grids (between one GCD and two nodes for D3Q19 and D3Q27), XDMF of frames and planes under Cray MPICH, Taylor-Green `128^3` ([Verification on AMD of the lattices](#verification-on-amd-of-the-lattices-2026-12-16-lumi-g)) |
| HIP on NVIDIA (`LBFAST_HIP_PLATFORM=nvidia`) | a verification build, not a platform for production runs: on the A30 its device code is the SASS of `cuda_cpp` compiled by the same nvcc, and its results are those of `cuda_cpp` except the backend word of the restart file ([Verification](#verification-2026-12-09-medooza-no-amd-gpu), [Verification of the integration](#verification-of-the-integration-on-nvidia-2026-12-15-medooza)) |
| supported | D3Q15, D3Q19 and D3Q27 with the second-order kernel (D3Q15 and D3Q27: verified on NVIDIA on 2026-12-15, qualified on AMD on 2026-12-16), one component, `PRC 4` without `MIXEDPRC`, `FUSED_MOMENTS`, 8x8x8 tiles, a fully periodic domain without solid nodes, the analytic and `lreadinit` initial conditions, output, exact restart within one build and platform, the GPU-aware MPI halo exchange |
| not supported, or not qualified (later phases) | two components, walls, open faces, obstacles, `MULTIHIT`, other precisions (FP64 needs 80,000 B of shared memory per block), `HIGHORDER`, `STRPRC 2`; other ROCm versions, other AMD GPUs, more than two nodes, restarts across nodes other than those of D3Q19 and D3Q27 between one GCD and 2x2x4; no AMD-specific optimisation (the shared-memory layout and the tiles are those of `cuda_cpp`) |

### One source for CUDA and HIP

The four host sources of `backends/cuda/` and the unit tests call the GPU runtime through the names of
`backends/common/lbfast_gpu_runtime.h` (`gpuMalloc`, `gpuError_t`, `gpuSuccess`, ...), plain macros: with
`LBFAST_CUDA_CPP` each name is the CUDA name it replaces, with `LBFAST_HIP_CPP` the HIP name with the same
semantics for these uses. The kernels (`fused2_stages_c.h`, `lbfast_halo_kernels.h`,
`lbfast_fields_kernels.h` and the fused kernel of `lbfast_fused_cuda.cu`) are the same source for both: no
warp-level operation (no shuffle, ballot, mask or `warpSize`), one `__syncthreads`, dynamic shared memory;
a 512-thread block is 16 warps of 32 threads on NVIDIA and 8 wavefronts of 64 on AMD, and nothing depends
on that. What is not a rename stays in the sources under `#if`, each with its reason:

| point | CUDA (and HIP on NVIDIA) | HIP on AMD |
|---|---|---|
| state of the primary contexts (device report) | driver entry points `cuDeviceGet`, `cuDevicePrimaryCtxGetState` | `hipDevicePrimaryCtxGetState` (deprecated in HIP; active from the first allocation, not from `hipSetDevice`) |
| driver library of the device report | `libcuda.so` mapped | `/dev/kfd` open (the HIP and HSA runtimes are linked, so their mapping says nothing) |
| vendor, name | `NVIDIA` | `AMD`, the name followed by the target (`gcnArchName`, e.g. `gfx90a:sramecc+:xnack-`); `cc_major.cc_minor` is what HIP reports (9.0 for gfx90a) |
| kernel attribute (dynamic shared memory) | `cudaFuncSetAttribute(kernel, ...)` | `hipFuncSetAttribute((const void*)&kernel, ...)` (`LBFAST_GPU_KERNEL`); the carveout preference is ignored on AMD |
| compiled runtime version | `CUDART_VERSION` | `HIP_VERSION` (major * 10^7 + minor * 10^5 + patch), compared with `hipRuntimeGetVersion` |
| NVTX ranges | `LBFAST_NVTX` | refused at build time |
| status 800 (`cudaErrorNotPermitted`) | 800 | 800 kept (no HIP status; the detail text names the refusal) |

Every other status the backend returns has the same number in the two runtimes (1, 2, 9, 17, 100, 101, 201,
400, 500, 999). Messages name the call of the runtime in use (`"..." LBFAST_GPU_PREFIX "SetDevice"`); for
CUDA they compile to the same bytes as before. `hipGetLastError` before ROCm 7.0 returns the status of the
last call rather than the last error; the backend calls it after a launch and to clear a failed call, where
both semantics give the same result.

On the Fortran side `defines.h` derives `LBFAST_CPP_BACKEND` from `LBFAST_CUDA_CPP` or `LBFAST_HIP_CPP`; the
conditions that hold for both C++ backends use it, and the messages name the backend and its runtime
(`lbfast_cpp_name`, `lbfast_cpp_label`, `lbfast_cpp_runtime` of `backend_interface_module.f90`). The
environment variables of the diagnostics keep their names (`LBFAST_CUDA_CPP_PROBE`, `..._HALO_PROBE`,
`..._FIELDS_PROBE`, `..._DEVICE_REPORT`) for both backends. The device report of HIP on AMD shows
`ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES`.

### Building

| | make | CMake |
|---|---|---|
| AMD (default platform) | `make gfortran-mpi LBFAST_BACKEND=hip_cpp HIP_OFFLOAD_ARCH=gfx90a` (or `ftn-mpi` with the Cray wrappers of PrgEnv-gnu); `HIPCC` (default `hipcc`), `HIP_LIBDIR` (default `$ROCM_PATH/lib`) | `-DLBFAST_BACKEND=hip_cpp -DHIP_OFFLOAD_ARCH=gfx90a -DCMAKE_HIP_COMPILER=<ROCm clang++>` (CMake >= 3.21), `LBFAST_HIP_LINK_OPTIONS` for site options |
| NVIDIA (verification) | `make ... LBFAST_BACKEND=hip_cpp LBFAST_HIP_PLATFORM=nvidia HIP_INCLUDE=<HIP headers with hip/nvidia_detail/> NVCC=<nvcc>` | `-DLBFAST_BACKEND=hip_cpp -DLBFAST_HIP_PLATFORM=nvidia -DHIP_INCLUDE=...` |

On AMD the sources are compiled with `-x hip --offload-arch`, `-ffp-contract=fast-honor-pragmas` (the
default of hipcc, stated) and the resource report of every kernel (`-Rpass-analysis=kernel-resource-usage`:
VGPRs, SGPRs, spills, scratch, LDS) in place of `ptxas -v`; the Fortran compiler links `libamdhip64`
(shared: the run-time environment provides it; there is no static HIP runtime). Through the Cray wrapper
`ftn` (make `ftn-mpi`, CMake with `ftn`) gfortran also gets `-fallow-argument-mismatch`
(`LBFAST_GNU_CRAY_FFLAGS` of `lbfast_build.mk`): the Fortran module `mpi` of Cray MPICH declares no
interface for the routines with a choice buffer, and gfortran >= 10 otherwise stops on the different
types of the buffers of one file. On NVIDIA, HIP is a layer
of headers over the CUDA runtime (HIP for NVIDIA, `hipother`): the sources are compiled by `nvcc` with
`__HIP_PLATFORM_NVIDIA__` and linked with the static CUDA runtime, as `cuda_cpp`; the headers of HIP 7.2
need CUDA >= 12.8. The build system states the platform (`LBFAST_HIP_NVIDIA`), and the portability header
stops the build if the compiler targets the other one. `tests/backend/run_unit_tests.sh --backend
hip-amd|hip-nvidia` builds the unit tests for HIP (`--build-only` on a node without the GPU);
`tests/backend/amd/run_alloc_balance.sh` builds and runs the supplementary test of AMD, the balance of the
backend's device allocations and streams (see the unit tests under "Diagnostics" of the device fields).

### Restart

A file records the backend as a code in bits 16-19 of its build word, and the platform of HIP in bit 20
(code 2 only): `cuda_fortran` 0, `cuda_cpp` 1, `hip_cpp` 2 (docs/RESTART.md, section 3). Codes 0 and 1 are
the bits of every earlier file. A continuation across two backends, or across the two platforms of HIP, is
refused (X4c) and is a warm start with `lrestart_exact = .false.`; a split run within one build is exact.
At every load rank 0 prints the admission-limits line of `docs/RESTART.md` (section 6) for `hip_cpp`: on
AMD it states the extent of the qualified split runs (Taylor-Green D3Q19 single precision, 1 and 8 GCDs of
one MI250X node, ROCm 6.3.4; LUMI, job 24523220) and leaves the other runs to be qualified; on NVIDIA it
says that the split runs are still to be qualified. The line is a message: no check depends on it.

### Verification (2026-12-09, Medooza; no AMD GPU)

What ran where (job r6_H1 1372521 unless stated):

| | result |
|---|---|
| `cuda_cpp` after the port (header, renames) against `06517bc` | SASS, host disassembly, registers and shared memory of the four objects identical (nvcc 12.3); Taylor-Green `64^3` with a body force, 1 rank, 1x1x2, 2x2x1: restart file and `.dat` files byte-identical; unit tests PASS; restart files of the two builds byte-identical; step time -0.03 % [-0.7, +0.7] |
| `cuda_fortran` (default) after the port against `06517bc` | byte-identical (same runs); restart files byte-identical |
| HIP on NVIDIA (A30, nvcc 12.9 with the HIP 7.2.4 headers; nvfortran and gfortran hosts; make and CMake) | builds and runs; SASS of the fused kernel identical to `cuda_cpp` compiled by the same nvcc; unit tests PASS (device, fields, halo), no leak under compute-sanitizer; decompositions 1x1x2 and 2x2x1 identical to one rank; interface, fields and halo probes PASS at 2x2x1 (19 lines), the run with probes identical to the run without; CMake = make; Taylor-Green `128^3` of the suite (2 ranks) viscosity error 1.66563 %, the same digits as `cuda_cpp`; step +0.37 % [-0.03, +0.77] against `cuda_cpp` of the same nvcc |
| HIP on NVIDIA against `cuda_cpp` of the same nvcc, Taylor-Green `64^3` with frames (job r6_H3 1372533) | frames, `taylorgreen.dat` and the ten arrays of the restart file byte-identical; the files differ only in the build word of the trailer (backend code 1 against 2 with the platform bit) |
| GPU-aware MPI oracle of the LUMI kit (device buffers, ring and all pairs), HIP on NVIDIA with the CUDA-aware HPC-X, 4 ranks (r6_H3) | PASS; negative control (Open MPI without its CUDA support): segmentation fault, no PASS |
| HIP on AMD (gfx90a, hipcc 7.2.4 of conda-forge, compile and link only) | make (`gfortran-mpi`) and CMake build and link (one MPI library, one libgfortran, libamdhip64 7.2); fused kernel 42 VGPRs, 36 SGPRs, no spill, no scratch; unit tests built; on a node without an AMD GPU the executable stops with exit status 6, "no GPU visible to this rank" |
| restart (H1) | files of `cuda_fortran` and `cuda_cpp` of `06517bc` continued exactly (byte-identical to the uninterrupted runs); split runs of HIP on NVIDIA exact; across backends (HIP/CUDA C++, HIP/CUDA Fortran, both directions) and across the platforms of HIP (the platform bit mutated): refused with exit status 2 and the X4c line, continued with `lrestart_exact = .false.`; a reader of `06517bc` on a file of HIP: refused (cuda_cpp: X4c naming the file `cuda_fortran` and X4 `build bit 17`, `build bit 20`; cuda_fortran: X4) and continued as a warm start with `.false.`; an unknown code (7), a named code without backend (3, OpenCL) and a reserved bit (21) refused by name |

Not verified on Medooza: anything on an AMD GPU; it was verified on LUMI-G afterwards (next section).

### Verification on AMD (2026-12-15, LUMI-G)

LBFAST `ca3c9f8` (its restart line revised in `6f0c615`, checked by job 24523845); AMD Instinct MI250X GCDs
(gfx90a), ROCm 6.3.4 (HIP 6.3.42134, AMD clang 18), PrgEnv-gnu 8.6.0 with GNU Fortran 14.3.0 through the Cray
wrapper `ftn`, Cray MPICH 8.1.32 with its GTL for GPU-aware MPI, CMake 3.28.3; make (`ftn-mpi`) and CMake
builds; one MPI rank per GCD, LUMI's `select_gpu` wrapper (`ROCR_VISIBLE_DEVICES=$SLURM_LOCALID`) and the CPU
binding of the LUMI-G documentation; Taylor-Green D3Q19 single precision. The jobs, logs and the analysis are
in the notes repository (`hip_cpp_2026-12/lumi_2026-12-15/REPORT.md` of LBFAST_ai).

| | result |
|---|---|
| unit tests (device, fields, halo) and the allocation balance of `tests/backend/amd/` | PASS: 20/20, 23/23, 28/28, 18/18 (job 24523173); the backend leaves no allocation or stream after any cycle; the GPU runtime keeps memory once per process (146 MiB at the first work, 2 MiB per code object, 2 MiB for the first stream, 4 MiB at the first pageable copy), paid by the warm-ups of the tests |
| device mapping, 8 ranks on the 8 GCDs of a node | 8 distinct PCI addresses, `ROCR_VISIBLE_DEVICES` equal to the node-local rank; `contexts_now` 0 after the selection and 1 at the end (device report above) |
| GPU-aware MPI oracle (device buffers, ring and all pairs) | PASS on 8 ranks of one node and on 16 ranks of two nodes; negative control (`MPICH_GPU_SUPPORT_ENABLED=0`): MPICH error, no PASS (jobs 24523173, 24523298) |
| Taylor-Green `64^3`, 200 steps: decompositions 1x1x2, 2x2x1, 2x2x2 against one GCD; CMake against make; interface, fields and halo probes at 2x2x2 | restart file and `.dat` files byte-identical; probes PASS, the run with probes identical to the run without (job 24523220) |
| Taylor-Green `128^3`, 200 steps, 2x2x4 over two nodes | byte-identical to one GCD; halo probe PASS on the 16 ranks (job 24523298) |
| restart | split runs (100 + 100) exact at 1 GCD and 2x2x2; a file of `cuda_cpp` (A30, nvcc 12.3) refused with X4c (exit status 2) and continued with `lrestart_exact = .false.` (job 24523220); files of HIP on NVIDIA, `cuda_fortran`, code 3 and `v1.1.2` (made from a file of this build) refused and continued as warm starts, the same with and without `6f0c615` (job 24523845) |
| Taylor-Green `128^3` of the suite (2 ranks, 1x1x2) | viscosity error 1.6656346 %, fit RMS 4.830e-4 (A30, `cuda_cpp` and HIP on NVIDIA: 1.66563 %, 4.830e-4) |
| performance, measured without a threshold (job 24523356) | `256^3` on one GCD: 3.63 ms per step, 4.62 GLUPS; fused kernel 3.127 ms (87.5 % of the GPU time), 429 GB/s effective (80 B per node per step), 7.4 resident waves per CU (one block of 512 threads per CU: the 40,000 B of LDS); weak scaling (`256^3` per GCD) to 61.2 GLUPS on 16 GCDs (efficiency 0.82), strong scaling of `512^3` to 54.3 GLUPS on 16 GCDs (0.68) |

Not verified on AMD: other ROCm versions (ROCm 7 and the programming environment paired with it),
`PrgEnv-cray`, more than two nodes, split restart runs on more than one node, other cases than Taylor-Green,
other AMD GPUs than the MI250X, the achievable bandwidth of the HBM.

### Verification on AMD of the lattices (2026-12-16, LUMI-G)

D3Q15 and D3Q27 of `efa4cc0` (the branch `cpp-lattice-extension`) and the code they were integrated with: the merge of
`efa4cc0` into `development` `99a1b74` (the tree `4719914e`, taken into `development` unchanged). AMD Instinct MI250X
GCDs, ROCm 6.3.4, PrgEnv-gnu 8.6.0 with GNU Fortran 14.3.0, Cray MPICH 8.1.32 with its GTL, the environment of the
qualification of 2026-12-15; Taylor-Green and uniform flow in single precision, one component, `FUSED_MOMENTS`, the
ten-slot kernel. Jobs and logs in the notes repository (`hip_cpp_2026-12/lumi_2026-12-16/REPORT.md` of LBFAST_ai).

| | result |
|---|---|
| builds | make and CMake, the three lattices; the fused kernel has 44 VGPRs, 34 SGPRs, no spill, no scratch for each lattice; the configurations outside the scope stop the build |
| single-step oracle (`tests/fused_step_oracle.py`, 1 and 10 steps) | PASS for D3Q15, D3Q19, D3Q27; worst difference over the a priori bound 0.123-0.161; the wrong references detected (job 24561926) |
| D3Q19 against the code before the lattices | byte-identical (`b938424`; on the integrated code `99a1b74`: 53 files of 200 steps with frames, planes and `.xdmf`) |
| uniform flow `32^3`, 100 steps, without and with `fz = 1e-6` | every field exactly uniform; oracle PASS |
| conservation over 199 steps | `p*` changes by at most 3.94e-6 of the sum of its magnitudes; the momentum increase with `fx = 1e-6` differs from `n steps F` by -1.49e-2 to -1.51e-2 of it, as on the A30 (-1.49e-2) |
| probes and halo poisoning before and after every exchange | 35 PASS lines and no FAIL per lattice; the runs identical to the runs without |
| decompositions | 1x1x2, 2x2x1, 2x2x2, 1x1x8 on one node and 2x2x4 over two nodes (16 GCDs): byte-identical to one GCD, three lattices; CMake = make (jobs 24561926, 24562007; on the integrated code 24562346, 24565383) |
| restart | split runs 100 + 100 at one GCD and at 2x2x2; a checkpoint of one GCD continued at 2x2x2 and one of 2x2x2 at 1x1x2; an odd checkpoint (time limit at step 105) continued to 199 and 200: exact, three lattices; a file of another lattice refused (exit status 2) and continued as a warm start; D3Q19 and D3Q27: a checkpoint of one GCD continued at 2x2x4 over two nodes and one of 2x2x4 continued on one GCD, exact, and the file written by 16 ranks equal to the one of one GCD (job 24565383) |
| MPI under Cray MPICH | the datatype checks at start-up pass in every run (no `ERROR: MPI datatype` line); the GPU-aware MPI oracle PASS on 16 ranks over two nodes |
| `.xdmf` of frames and planes (MPI-IO of Cray MPICH) | 25 `.xdmf` per run, every one consistent with its RAW files on every grid and lattice, also for the planes that rank 0 does not hold; byte-identical to one GCD |
| Taylor-Green `128^3` of the suite (1x1x2) | viscosity error 1.6095064 %, 1.6656346 %, 1.6523033 % (D3Q15, D3Q19, D3Q27; criterion 3 %), fit RMS 4.830e-4; A30 `cuda_cpp`: 1.6095066 %, 1.6656341 %, 1.6523021 % (rounding: the contraction differs across vendors) |
| performance (`256^3`, one GCD; job 24562031) | 3.995, 3.623, 4.645 ms per step (4.20, 4.63, 3.61 GLUPS); one A30: 5.01, 4.56, 5.89 ms |

Not verified on AMD: other ROCm versions, more than two nodes, other grids on two nodes, D3Q15 restarts across nodes,
other cases than Taylor-Green and the uniform flow, other precisions than single precision (refused by the build).

### Verification of the integration on NVIDIA (2026-12-15, Medooza)

The commits made on LUMI after `fe8821b` (two build fixes for the LUMI toolchain, under the AMD-only condition
`LBFAST_HIP_CPP && !LBFAST_HIP_NVIDIA` or for the Cray wrapper only; the changed common unit tests and the
supplementary test of `tests/backend/amd/`; the restart line of AMD; documentation) were verified on the A30
GPUs of Medooza before the merge into `development`, on the candidate `3a0893d`, against the published
`06517bc` and against `fe8821b` (jobs hm_M1-hm_M8; the scripts, logs and the analysis are in the notes
repository, `hip_merge_2026-12/REPORT.md` of LBFAST_ai). Toolchains: nvfortran 24.3 with HPC-X and nvcc 12.3;
gfortran 12.2.1 with Open MPI 4.1.6; HIP for NVIDIA with nvcc 12.9 and the HIP 7.2.4 headers.

| | result |
|---|---|
| build commands | `make -n` of `nvfortran-mpi` and `gfortran-mpi` for every backend, and the CMake compile commands, flags and link lines, identical to `fe8821b`: `-fallow-argument-mismatch` is added only with the Cray wrapper |
| compiled code | each build made from `fe8821b` and from the candidate in the same directory: SASS, registers (40 in the fused kernel, no local memory), shared memory and host disassembly of every object identical, except `mpi_module.o` and `print_module.o`, which differ only in the source line numbers passed to the Fortran runtime (+8 after line 559, +11 after line 2824: the lines under the AMD-only condition); the preprocessed sources are identical once line markers and comments are removed. The SASS of the four backend objects is that of `06517bc`, and that of HIP for NVIDIA equals that of `cuda_cpp` compiled by the same nvcc. On AMD (ROCm 7.2.4, compile only) only these two objects change, by the two AMD-only commits |
| outputs | Taylor-Green `64^3` with a body force, 1 rank, 1x1x2 and 2x2x1: `cuda_fortran` and `cuda_cpp` (nvfortran and gfortran hosts) byte-identical to `06517bc`; HIP for NVIDIA byte-identical to `fe8821b` and, but for the backend word of the restart file, to `cuda_cpp` of the same nvcc; CMake = make; the decompositions identical to one rank; probes PASS. `compile.sh` (the 24 configurations of the default backend) byte-identical to `06517bc` on the benchmark decks, `compile_cmake.sh` = `compile.sh`; smoke suite 8/8; full suite at 1, 2 and 4 ranks PASS with every metric identical to `06517bc`; obstacle decomposition, checkpoints of `06517bc` and of the candidate continued by both (Laplace FP64, Taylor-Green `cuda_fortran` and `cuda_cpp`, face walls), `MALLOC_PERTURB_` and the qualified face-wall wetting decks: identical |
| unit tests | `cuda` and `hip-nvidia`: device 20/20 (23/23 with HIP), fields 23/23, halo 28/28; under `compute-sanitizer` no leak and only the out-of-memory errors that the tests provoke; the warm-up keeps 0 B of device memory with the CUDA runtime; impossible allocation: n 848, 1.018 x the 25.3 GB of an A30, status 2 (`cudaErrorMemoryAllocation`), no pending error, the next allocation works; built for `hip-amd` without warnings (ROCm 7.2.4) |
| Taylor-Green `128^3` of the suite (2 ranks) | `cuda_cpp` and HIP for NVIDIA: viscosity error 1.6656341487754966 %, fit RMS 4.829962e-4, the digits of `fe8821b` |
| restart | files of `06517bc` continued exactly; split runs exact for `cuda_fortran`, `cuda_cpp` (both hosts) and HIP for NVIDIA (1 rank and 2x2x1); refusals across backends, across the platforms of HIP, of reserved and unknown codes and of a reserved bit, with their warm starts, and the readers of `06517bc` on new files: as documented in [`RESTART.md`](RESTART.md); the admission line of HIP for NVIDIA unchanged |
| GPU-aware MPI oracle, HIP for NVIDIA, 4 ranks | PASS; negative control (Open MPI without its CUDA support): segmentation fault, no PASS, no core file |
| out of the scope | HIP for NVIDIA and for AMD: D3Q27, D3Q15, FP64, `MIXEDPRC`, two components and `INTERNAL_OBSTACLES` stop the build; a run that is not fully periodic stops at start-up |
| performance (one and two A30s, Taylor-Green `256^3`, 6 alternated rounds) | step, fused kernel, halo phases and device memory of the candidate against `06517bc` (`cuda_fortran`, `cuda_cpp`) and of HIP for NVIDIA against `cuda_cpp` of the same nvcc: every difference within the spread of the measurements (at most 0.9 %); device memory identical. The 64 cores of the node were busy with processes of another user during the measurements: the comparisons are paired, the absolute times indicative |

CUDA Fortran stays the default backend of make and CMake.

### Integration of D3Q15 and D3Q27 into `development` (2026-12-16, Medooza)

The qualified tree `4719914e` (the merge of `efa4cc0` into `99a1b74`, unchanged) entered `development`, followed by a
change of the restart admission lines (messages only, [`RESTART.md`](RESTART.md) section 6) and this documentation.
The regression on the A30 GPUs of Medooza, against `99a1b74` (D3Q19 and every `cuda_fortran` build) and `efa4cc0`
(the D3Q15 and D3Q27 C++ builds):

| | result |
|---|---|
| compiled code | SASS of the four backend objects identical to `99a1b74` (D3Q19) and to `efa4cc0` (D3Q15, D3Q27), for `cuda_cpp` and HIP for NVIDIA; the CUDA Fortran fused kernel identical to `99a1b74`; the gfx90a assembly of the fused kernel identical to `99a1b74` and `efa4cc0` (ROCm 7.2.4, compile only); `make -n` of the default backend identical; the configurations outside the scope refused at build time (23 of 23) |
| default backend | `compile.sh` (24 executables) byte-identical to `99a1b74` on the benchmark decks, `.xdmf` included; `compile_cmake.sh` = `compile.sh`; smoke suite 8 of 8; complete suite at 1, 2 and 4 ranks: every metric identical to `99a1b74`; the rank-layout regression with an obstacle PASS; decomposition tests: extended tier 597 PASS, 0 FAIL (the 135 field comparisons bit for bit) |
| C++ backends, three lattices | single-step oracle PASS; CUDA Fortran = `cuda_cpp` without fused multiply-add, and = `cuda_cpp` compiled by nvc++ with it; CMake = make; the gfortran host = the nvfortran host from the same checkpoint; decompositions 1x1x2, 2x1x1, 2x2x1, 2x2x2 and 1x1x8 byte-identical to one rank (restart files, frames, planes and their `.xdmf`; `taylorgreen.dat` as recorded in [Lattices](#lattices)); probes and halo poisoning PASS and identical to the runs without; GPU-aware MPI oracle PASS; split runs, changes of grid and odd checkpoints exact; refusals across backends and lattices with their warm starts; uniform flow and conservation as on `efa4cc0`; unit tests (with `compute-sanitizer`: no leak) PASS; Taylor-Green `128^3` 1.6095065594 %, 1.6656341488 %, 1.6523020863 % |
| restart admission lines | only the text changes: the preprocessed `print_module.f90` differs only in `restart_q_lines`, every other object and every function of `print_module.o` but `restart_q_lines` is identical (line numbers passed to the Fortran runtime aside), the runs give the same exit status and files and the same `out.log` but for the admission lines |

## Precisions and compute geometries (EXPERIMENTAL)

**Experimental features of `development` since 2026-12-17 (the branch `cpp-precision-tp` = `68209e1`, integrated
unchanged), qualified within the scope verified, and only there.** 8-byte arithmetic in the C++ backends (double
precision, `PRC 8`, and mixed precision 8/4, `PRC 8` `MIXEDPRC` `STRPRC 4`) and the compute tile Tp of the fused
kernel. Single precision with the kernel S stays the qualified default: its device code is the code before the
integration, instruction for instruction.

| qualified scope | |
|---|---|
| model | D3Q15, D3Q19 and D3Q27 at second order (not `HIGHORDER`); one component, `FUSED_MOMENTS`, fully periodic; storage tiles 8x8x8 |
| precisions | FP32 (S and Tp), FP64, mixed 8/4 |
| NVIDIA | A30 (sm_80), nvcc 12.3: `cuda_cpp` with the nvfortran 24.3 host (HPC-X) and with the gfortran 12.2.1 host (Open MPI 4.1.6); HIP for NVIDIA (nvcc 12.9 with the HIP 7.2.4 headers) as a verification build; one node, up to 8 ranks on 2 to 4 GPUs |
| AMD | MI250X GCDs (gfx90a), ROCm 6.3.4, PrgEnv-gnu 8.6.0 (GNU Fortran 14.3.0), Cray MPICH 8.1.32 with GPU-aware MPI (GTL), LUMI-G; Tp with 8-byte arithmetic (S refused: 80,000 B > 64 KiB of LDS); up to 16 GCDs on two nodes (2x2x4) for D3Q19 and D3Q27, D3Q15 within one node |
| not qualified | scaling (strong and weak) in FP64 and mixed, which was not run; more than two nodes; ROCm other than 6.3.4; other cases than Taylor-Green and the uniform flow; `STRPRC 2`, `HIGHORDER`, two components, walls, open faces and obstacles in the C++ backends (refused at build or at start-up; `HIGHORDER` EXPERIMENTAL since 2026-12-19 and qualified separately, [High order](#high-order-experimental)) |

| | content |
|---|---|
| C interface version 2 | `LBFAST_ABI_VERSION 2` (`backends/lbfast_backend.h`): the kinds of the backend queried at start-up (`lbfast_backend_precision`: bytes of the arithmetic and storage types, interface version) and compared with the host (`db`, `strdb`), which stops on any mismatch; the scalars of the step and of the output (`omega`, `fx`, `fy`, `fz`) as `double`, converted explicitly to the arithmetic type by the backend; fields and probe values as untyped pointers with their element size, checked against the storage type; versioned descriptors (`lbfast_ctx_desc` with `abi_version`, `real_bytes`, `host_elem_bytes`); the shared memory of the fused kernel from the backend, in the arithmetic type (the size of the storage type was used by the step of a context: a latent defect for `MIXEDPRC`, corrected); bit patterns of the diagnostics as 64-bit integers of the width of the element (no implicit truncation or widening) |
| compute geometries | the fused kernel is a template on its compute extent along z: **S** (8x8x8, one block of 512 threads per storage tile, the kernel of CUDA Fortran) and **Tp** (8x8x4, half a storage tile, 256 threads, the two halves consecutive in the block order); the storage tiles, the layout of every field, the halo tiles, the MPI buffers and every other kernel are unchanged; one source of the per-node algebra (collision, stores, generated gather stages) for both |
| shared memory | ten coefficients of the compute tile and its halo, in the arithmetic type: S 40,000 B (FP32) / 80,000 B (8-byte arithmetic), Tp 24,000 B / 48,000 B |
| selection | `LBFAST_FUSED_TILE`: unset = the default of the build (S in single precision; with 8-byte arithmetic S on NVIDIA, Tp on AMD), `8x8x8` or `S`, `8x8x4` or `Tp`; the same on every rank; the host checks the shared memory of the backend against its own value and against the limit of the device (CUDA: the opt-in limit; AMD: the 64 KiB of LDS of a workgroup) and stops with a message, never falling back to another geometry or precision; rank 0 prints the variant, the compute tile, the threads, the shared memory and the kinds |
| precisions | `PRC 4` (qualified); EXPERIMENTAL `PRC 8` and `PRC 8` `MIXEDPRC` `STRPRC 4`; refused: `PRC 4` with `MIXEDPRC`, `STRPRC 8` with `MIXEDPRC`, `STRPRC 2` |
| mixed precision | the operations of `fused_LB_kernel` of CUDA Fortran: moments read from 4-byte storage and widened exactly; the moment update in 8 bytes with the force of the arithmetic kind, its results rounded to the storage kind; the collision with the force rounded to the storage kind; the coefficients, the shared buffer and the gather in 8 bytes; the ten outputs rounded once to the storage kind; halo buffers and MPI messages of 4-byte values; restart files of 4-byte values (trailer: `strdb` 4, `db` 8); the output velocity as `copy_print` |
| restart | no change of format; files of 8-byte arithmetic carry `db = 8` (and `RB = 8` in FP64); a switch of precision is refused (exit status 2) and continued as a warm start; the compute geometry is not in the file: S and Tp give byte-identical results in every case measured, so a continuation across them is exact there (section Verification below); the admission lines name the restart tests of each backend in the three precisions ([`RESTART.md`](RESTART.md), section 6; until 2026-12-17 a C++ build with 8-byte arithmetic printed `8-byte arithmetic (PRC 8) in the C++ backends (EXPERIMENTAL) has no restart test`) |

### Verification on NVIDIA (A30, Medooza, 2026-12-16)

Builds of D3Q15, D3Q19, D3Q27 in single precision, double precision and mixed 8/4: `cuda_cpp` (nvfortran and gfortran
hosts, make and CMake), HIP for NVIDIA, CUDA Fortran (the reference), the builds without fused multiply-add, and hip_cpp
for gfx90a (compile only); Taylor-Green with a body force on three axes. Jobs pt_B1-B3, pt_V1-V5 (notes repository,
`precision_tp_2026-12/`).

| | result |
|---|---|
| single precision | every GPU function of `development` has the same SASS in the branch (the S instantiation of the fused kernel included); S and Tp byte-identical to `development` (17 files of 200 steps, three lattices, `cuda_cpp` and HIP for NVIDIA); the oracle of the branch gives the output of the oracle before the change |
| resources (nvcc 12.3, sm_80; ROCm 7.2.4, gfx90a) | no spill in any configuration; registers / VGPRs of the fused kernel: FP32 S 40 / 42, Tp 39-40 / 44; FP64 S 54 / 54, Tp 48 / 58; mixed S 56 / 58, Tp 53 / 62 (D3Q27) |
| single-step oracle | PASS in every precision, lattice, geometry and build, CUDA Fortran included (102 single-step runs and 24 uniform-flow checks, 126 PASS lines; until 2026-12-17 this row read "126 runs"): worst difference over the a priori bound 0.10-0.16 in FP64, 0.70-0.76 in mixed (where the storage roundings dominate); the wrong references detected |
| S against Tp | byte-identical in every case measured: every file of 200 steps at one rank and 2x2x2, for `cuda_cpp`, HIP for NVIDIA and the gfortran host, FP32, FP64 and mixed, three lattices; uniform flow; Taylor-Green `128^3` |
| CUDA Fortran against C++ | bit for bit without fused multiply-add after 1, 10, 200 steps (S and Tp, FP64 and mixed, three lattices); with it, FP64 within 6-150 ulp of the scale of each field after 200 steps (contraction); in mixed precision the FP64 differences are usually rounded away by the 4-byte storage (D3Q19: identical after 200 steps) |
| uniform flow | every field exactly uniform, with and without a body force; FP64: `w` = `0.04 + 100 fz` within 6e-16 |
| conservation (200 steps) | FP64: `p*` within 1.3e-14 of the sum of its magnitudes, momentum increase equal to `n steps F` within 8e-15 (relative); mixed: `p*` 7.5e-10, momentum increase -1.45e-4 of `n steps F` (the rounding of the velocity update to 4-byte storage under a weak force; FP32 -2.9e-4) |
| decompositions | 1x1x2, 2x1x1, 2x2x1, 2x2x2, 1x1x8 byte-identical to one rank (restart files, frames, planes, `.xdmf`), S and Tp; `taylorgreen.dat` differs at most by one unit of the last printed digit of `log(E/E0)` (1e-11), within the a priori bound of the reordering of its real64 sums (1.2e-10) |
| restart | split runs, changes of grid, odd checkpoints, S -> Tp and Tp -> S (also with a change of grid): exact (restart file and frames), FP64 and mixed, three lattices; across precisions and backends refused (exit status 2) and continued as warm starts |
| probes, poisoning | interface, fields and halo probes PASS (35 lines, no FAIL) and runs identical to the runs without; halo poisoning before and after every exchange and fields poisoning on host and device: identical (72 of 72) |
| unit tests | device 26, fields 23, halo 28 checks PASS in every precision (`cuda`, `hip-nvidia`); under `compute-sanitizer` no leak and only the out-of-memory errors the tests provoke; built for `hip-amd` |
| `compute-sanitizer` on the solver | racecheck 0 hazards (18 runs: three precisions, three lattices, S and Tp), synccheck 0 errors; memcheck no leak and no invalid access (4 API errors per run, all from the device query of UCX in `MPI_Init`) |
| Taylor-Green `128^3` of the suite | FP64: viscosity error 1.6222498757 % (D3Q15), 1.6734469977 % (D3Q19), 1.6563818008 % (D3Q27), CUDA Fortran, S and Tp identical; mixed 1.6222503 %, 1.6734451 %, 1.6563834 % (S = Tp; CUDA Fortran within 7e-7 points); criteria 3 % and 2e-3 met |
| start-up refusals | an invalid `LBFAST_FUSED_TILE` and values that differ between ranks stop the run (exit 6); `pbc_x = 0` refused |

### Verification on AMD (MI250X, LUMI-G, 2026-12-16)

The candidate `68209e1` (tree `fb0e4416`) built from its SHA on LUMI (ROCm 6.3.4, PrgEnv-gnu 8.6.0, Cray MPICH 8.1.32;
20 executables, no scratch or spill: Tp 46 / 58 / 60-62 VGPRs in FP32 / FP64 / mixed); notes repository,
`precision_tp_2026-12/lumi_fp64/REPORT.md` (jobs 24569764, 24569927, 24570009, 24570129).

| | result |
|---|---|
| defaults and refusals | Tp the default with 8-byte arithmetic; S refused at start-up (exit 6, 80,000 B > 65,536 B of LDS); an invalid `LBFAST_FUSED_TILE` refused; unit tests (`hip-amd`) 26 / 23 / 28 PASS in s, d, m |
| single precision | S and Tp byte-identical to `development` (three lattices, 1 GCD and 2x2x2, every file) |
| single-step oracle | PASS in d and m, three lattices, Tp (worst ratio 0.10-0.15 FP64, 0.70-0.76 mixed, as on the A30); controls detected |
| uniform flow, conservation | exactly uniform; FP64 `p*` 1.3e-14, momentum within 8e-15; mixed as on the A30 |
| decompositions | 1x1x2, 2x2x1, 2x2x2, 1x1x8 and 2x2x4 over two nodes (16 GCDs, D3Q19 and D3Q27) byte-identical to 1 GCD, planes and `.xdmf` included; CMake = make |
| frames | 46 independent checks PASS (frame of step N against the moments that step read, frame 0 against the analytic state, planes, d and m against FP32; the historical defect of the output kernel detected) |
| restart | split runs, changes of grid, odd checkpoints, 1 GCD <-> 2x2x4 over two nodes: exact; across precisions refused and continued as warm starts |
| GPU-aware MPI | oracle on 16 ranks over two nodes, 0 wrong elements; no datatype error |
| Taylor-Green `128^3` | FP64 1.6222498757 / 1.6734469977 / 1.6563818008 %, identical to the A30; mixed identical for D3Q19 and D3Q27, D3Q15 at the seventh digit |
| performance (complete solver, `256^3`, 1 GCD) | D3Q19 FP32 S 3.629 ms, Tp 3.534; FP64 Tp 6.771 (2.48 GLUPS); mixed Tp 5.699 (2.94); D3Q27 FP32 S 4.630, Tp 4.155, FP64 Tp 8.308, mixed Tp 7.324 |

Not run on AMD: D3Q15 over two nodes (by design), scaling, a restart across S and Tp as a separate case (with 8-byte
arithmetic S cannot run), a restart of an A30 FP64 file, ROCm other than 6.3.4, compute-sanitizer-like checks.
**Not run: the checkpoints written on LUMI read on NVIDIA** (a refused exact restart, an admitted warm start and its
evolution): the files are kept on LUMI (`keep/amd_checkpoints_2026-12-16/`, `keep/amd_checkpoints_fp64_2026-12-16/`)
and could not be transferred to Medooza on 2026-12-17 (its access certificate to LUMI had expired); the test is
prepared (notes repository, `precision_integration_2026-12/jobs/pix2.sh`) and pending. The restart policy does not
depend on it: a file of another backend is refused for an exact restart in any case (X4c).

### Completion on NVIDIA: gfortran host and HIP for NVIDIA (A30, Medooza, 2026-12-17)

The candidate `68209e1` itself (builds of every lattice and precision, make and CMake; jobs pi_B1, pi_V1-pi_V4, pi_D1,
notes repository `precision_integration_2026-12/`). G = `cuda_cpp` with the gfortran 12.2.1 host (Open MPI 4.1.6), H =
HIP for NVIDIA (nvcc 12.9, HIP 7.2.4 headers), F = CUDA Fortran, N = `cuda_cpp` with the nvfortran host.

| | result |
|---|---|
| single-step oracle | G and H, three lattices, s, d, m, S and Tp, steps 1 and 10 and the uniform flow: 144 PASS, 0 FAIL; worst ratio to the bound 0.76 (mixed); the wrong references detected |
| CUDA Fortran without fused multiply-add | from one CUDA Fortran checkpoint (step 5), 1, 10 and 200 warm-start steps: every array of G and H equal to CUDA Fortran, S and Tp, FP64 and mixed, three lattices (72 comparisons) |
| with fused multiply-add, 200 steps | H against F: FP64 within 123-152 ulp of the scale of each field, mixed identical (D3Q19, D3Q27) or within 44 ulp (D3Q15); G against F from a fresh start adds the difference of the initial state below |
| host compilers | N and G from the same checkpoint: every array identical (three lattices, s, d, m); from a fresh start G differs from N by the initial state its host computes (gfortran against nvfortran: `u`, `v` within 5 ulp at step 0), which is the behaviour of `97a5576` too: G = the gfortran build of `97a5576` byte for byte, and the Taylor-Green `128^3` viscosity error of G in single precision (1.6095047 %, 1.6656349 %, 1.6523025 %) is that of `97a5576` |
| single precision | G and H, S and Tp, every file of 200 steps byte-identical to the same builds of `97a5576` (three lattices) |
| S against Tp | byte-identical for G and H in every precision and lattice (200 steps; Taylor-Green `128^3`) |
| CMake | H by CMake = H by make, every file (d, m, three lattices) |
| uniform flow | G and H, 72 runs: every field exactly uniform; G = N |
| conservation (200 steps) | as N: FP64 `p*` within 1e-14 of `sum |p*|`, momentum increase = n steps F within 8e-15 |
| decompositions | G and H, 1x1x2, 2x1x1, 2x2x1, 2x2x2, 1x1x8, s, d, m, S and Tp: restart files, frames, planes and `.xdmf` byte-identical to one rank (180 comparisons); `taylorgreen.dat` differs in 96 of them by the reordering of its real64 sums, as with N |
| probes, halo poisoning | G (s, d, m) and H (s): 24 runs with the interface, fields and halo probes, 35 PASS lines each, identical to the runs without; 24 poisoned runs identical |
| GPU-aware MPI | the oracle of the LUMI kit with device buffers, 2 ranks: PASS with HPC-X (UCX) and with the Open MPI 4.1.6 of the gfortran host; the negative control (CUDA support off) fails as it must |
| restart | G, H and F, three lattices, s, d, m: split runs, changes of the grid (1 rank -> 2x2x2, 2x2x2 -> 1x1x2), odd checkpoints with and without `lrestart_full`, S -> Tp and Tp -> S: restart files and frames exact (`taylorgreen.dat` as above where a leg runs on 2x2x2); across precisions and backends (F, N, G, H) refused with exit status 2 and admitted as warm starts; N <-> G (the same backend, the host compiler is not in the file) admitted and exact |
| Taylor-Green `128^3` | G and H, S = Tp; FP64 identical to N and CUDA Fortran (1.6222498757 %, 1.6734469977 %, 1.6563818008 %); H = N in every precision |
| `compute-sanitizer` | G and H (and N memcheck), three lattices, s, d, m: racecheck 36 and synccheck 36 runs without hazard or error; memcheck 54 runs with leak check: no invalid access, no leak; the only records, 4 per run, are `cuCtxGetDevice` errors of the UCX transport inside `MPI_Init` (classified one by one by `tools/sanclass.py` of the notes repository; also with the Open MPI of the gfortran host) |
| performance (complete solver, `256^3`, 1 GPU, 6 rounds, paired 95 % intervals) | G against N: 1 significant difference in 18 (+0.7 %, D3Q27 FP32 S); H against N: 3 in 18 (+1.3 %, +1.4 %, -1.4 %, single precision); the others within their intervals; S against Tp as for N (D3Q19 FP64: Tp +2.5 % to +4.4 %; D3Q27 FP32: Tp -5 % to -6 %). The CPUs of the node were loaded by about 60 processes of other users (load 62-67 on 64 cores; GPUs free), which widened some intervals (D3Q19 mixed S of N: 8 % spread) |

### Integration into `development` (2026-12-17)

`cpp-precision-tp` = `68209e1` (tree `fb0e4416`) was integrated by fast-forward, unchanged, followed by two commits:
the restart admission lines (text only) and this documentation. The cumulative regression of `68209e1` against
`97a5576` on the A30 GPUs of Medooza (jobs pi_B1, pi_G1-pi_G4, pi_S1, pi_M1 of the notes repository,
`precision_integration_2026-12/`):

| | result |
|---|---|
| builds | 123 builds of the candidate (CUDA Fortran, `cuda_cpp` with the nvfortran and the gfortran hosts, HIP for NVIDIA, `hip_cpp` for gfx90a, CMake, without fused multiply-add, uniform-flow builds; three lattices, s, d, m), 0 failed; refusals of the configurations outside the scope 14/14; unit tests built |
| single precision unchanged | the SASS of every GPU function of `cuda_cpp`, HIP for NVIDIA and the gfortran host identical to `97a5576` (the S instantiation of the fused kernel included); every file of 200-step runs identical (three lattices, S and Tp) |
| `compile.sh` and CMake | the 24 executables of `compile.sh`: every output file identical to `97a5576` (`.xdmf` aside: identical too); CMake = make for the 24 |
| smoke suite | default configuration 8/8 PASS; single precision (`--prc 4`), 1 rank and 1x1x2: every outcome line identical to `97a5576`, the two failures of single precision known since `e374714` included (`laplace_csf`: the IEEE `divide_by_zero` flag of the second leg with `radius = 0`; `open_faces`: the uniform stream deviates by 1.614e-06 of its speed), not reopened |
| complete physics suite | 1, 2 and 4 ranks: the five cases PASS with metrics identical to `97a5576` to all printed digits |
| decomposition tests | test tools PASS; smoke tier 33 PASS, 0 FAIL; extended tier 597 PASS, 0 FAIL, 16 not run (as for `97a5576`); with `cuda_cpp`: 30 PASS, frames and planes identical to `97a5576`, 25 `.xdmf` without problems; the `STRPRC 2` smoke failure of `capillary_wave` (phase-mass error) as for `97a5576` |
| obstacle decomposition | 2x1x1 and 1x1x2 against 1 rank: restart arrays and solid mask byte-identical |
| restart admission lines | the commit changes `restart_q_lines` only: every other object identical (`lbfast_device_cuda.o` differs only by the build-directory hash in the names of its anonymous-namespace symbols, as in the earlier rounds), 97 runs with the same exit status, every file identical and `out.log` identical but for the admission lines and the timings |

## High order (EXPERIMENTAL)

The high-order D3Q27 kernel of CUDA Fortran (`fused_LB_kernel_h`, `HIGHORDER`) ported to the C++ backends (`cuda_cpp`,
`hip_cpp`) without a new formulation: the same model, the same operations in the same order, the moments in global
memory unchanged. Developed on the branch `cpp-highorder` and integrated into `development` on 2026-12-19
([Integration into `development` and qualified scope](#integration-into-development-and-qualified-scope-2026-12-19)).
Verified on NVIDIA A30 GPUs in single precision, double precision and mixed precision 8/4; the candidate of 2026-12-18
(`7b577f0`) is qualified on AMD MI250X GPUs with ROCm 6.3.4 in single precision with T19 (Tg and Sg byte-identical to it)
and with 8-byte arithmetic with Tg, within the scope of the LUMI package `lumi_ho2` of the notes repository
([Candidate of 2026-12-18](#candidate-of-2026-12-18)); the defaults and the restart revision that follow it change no
kernel ([Defaults and restart revision](#defaults-and-restart-revision-2026-12-18-evening)), and the final candidate
(`0e035f9`) is qualified on the MI250X with the new defaults by the package `lumi_ho3`
([Verification on AMD of the final candidate](#verification-on-amd-of-the-final-candidate-2026-12-19)). Scope otherwise
that of the second-order kernel ([Scope](#scope)): one component, `FUSED_MOMENTS`, fully periodic, 8x8x8 storage tiles;
the bounce-back variant `fused_LB_kernel_bb_h` is not ported (`BOUNCE_BACK` stays refused). The messages of the kernel
and of the restart keep the word EXPERIMENTAL.

### The model (from `lb_cuda_fused_module.f90`, `fused_LB_kernel_h`)

| item | content |
|---|---|
| basis | the 27 tensor-product Hermite polynomials of D3Q27, `H_k(c) = h_ex(c_x) h_ey(c_y) h_ez(c_z)`, `h_0 = 1`, `h_1 = c`, `h_2 = c^2 - cs^2`, `cs^2 = 1/3`; orthogonal with the D3Q27 weights, norms `N_k = prod n_e`, `n_0 = 1`, `n_1 = cs^2`, `n_2 = 2 cs^4` (checked in exact arithmetic by the generator) |
| coefficients | 27 per node: the ten of orders zero to two (`A0'` with the trace of `A2` moved into it, `A1`, `A2`, with the Guo forcing terms) and the 17 of orders three to six, one per multi-index `k = (ex, ey, ez)`, every exponent at most 2, `ex + ey + ez >= 3`: order 3 `xxy xxz xyy xzz yzz yyz xyz` (7), order 4 `xxyy xxzz yyzz xyzz xyyz xxyz` (6), order 5 `xxyzz xxyyz xyyzz` (3), order 6 `xxyyzz` (1) |
| orders three to six | `h_k = E_k + N_k`: `E_k = u^ex v^ey w^ez`, the equilibrium Hermite coefficient of a unit density; `N_k = sum over the pairs of indices of k of B_ab times the velocity components of the other indices`, `B = (1 - omega) Pi_neq`, the regularized non-equilibrium part (recursive relation of Malaspinas); the forcing term is of second order only |
| normalization | the population of direction `l` receives `Minv_mrt(k,l) h_k`, `Minv_mrt(k,l) = w_l H_k(c_l) / N_k`, exact fractions (`-1/3`, `1/6`, ..., `1/216`) rounded once to the arithmetic type |
| order of the collision | per node: the moments read; the update of `FUSED_MOMENTS` (velocity plus half the force, second-order moment plus the force term, rounded to the storage kind); `Pi_neq = a2 - u u`; the nine values `u, v, w, (1 - omega) Pi_neq`; the ten second-order coefficients; then the 17 `h_k` from the nine values |
| order of the accumulation | the ten output moments `o0, ox, oy, oz, qxx, qyy, qzz, oxy, oxz, oyz` first receive the ten second-order stages (coefficient by coefficient, direction pair by direction pair); the 17 high-order stages add, coefficient by coefficient, to separate accumulators `ho0, ..., hoz`, each direction pair as `C (fa + fb - 2 fc)` or `C (fa - fb)` (`fc` the value of the node: exact by orthogonality, it removes cancellation in single precision); the accumulators are added to the output moments once, after the last stage |
| in global memory | the ten moments per node (`p*`, `u`, `Pi`), two buffers, as at second order; **no coefficient is stored globally**: the 27 coefficients are reconstructed per compute tile in shared memory and never leave the block. The memory footprint of LBFAST is unchanged |
| `HIGHORDER` | a build macro, `LATTICE 27` only (the build stops otherwise); the restart trailer marks it (build bit 11), so a file of the second-order kernel and one of the high order are not continued exactly into each other (X4, exit status 2) but only as warm starts |

### Shared memory: slots resident per phase

A slot holds one value per node of the compute tile and its one-node halo: S 10 x 10 x 10 = 1000 nodes, Tp 10 x 10 x 6
= 600 nodes; 4,000 / 8,000 B (S) and 2,400 / 4,800 B (Tp) in FP32 / with 8-byte arithmetic.

| phase (barriers between) | CUDA Fortran and the resident layout (`19`) | grouped layout (`10`, groups `1-9` and `10-17`) |
|---|---|---|
| 1 per node: ten coefficients and nine values | writes slots 1-19 (resident 19) | writes slots 1-10; the nine values in registers (resident 10) |
| barrier 1 | | |
| 2 second-order gather | reads 1-10 (resident 19: 11-19 kept) | reads 1-10 (resident 10) |
| barrier 2 (the slots are reused) | | |
| 3 per node: h_k | reads 11-19 of its own nodes, writes `h_1..h_17` into 1-17 (the thread rereads only what it wrote) | computes `h_1..h_17` in one pass, as the resident layout (the same expressions in one block); writes `h_1..h_9` into 1-9, keeps `h_10..h_17` in registers |
| barrier 3 | | |
| 4 high-order gather | reads 1-17 (resident 17) | group 1: stages 1-9 (reset of the accumulators first) |
| barrier 4 (reuse) | - | |
| 3b | - | group 2: copies `h_10..h_17` from registers into 1-8 |
| barrier 5 | - | |
| 4b | - | group 2: stages 10-17, then the addition to the output moments |
| peak, slots | **19** in every precision (the precision changes the bytes, not the slots) | **10** |
| bytes, S / Tp, FP32 | 76,000 / 45,600 | 40,000 / 24,000 |
| bytes, S / Tp, 8-byte arithmetic | 152,000 / 91,200 | 80,000 / 48,000 |
| barriers | 3 | 5 |

The one-pass phase 3 of the grouped layout dates from 2026-12-18. Before, the grouped layout computed the
coefficients in two passes, one per group, each with its own block of `fusedh_coef_c.h`: the compiler then shared
products (`u*u`, ...) and contracted multiply-adds differently from the resident layout, so with fused multiply-add the
grouped and the resident layouts rounded differently in FP32 and FP64. In one pass the grouped layout evaluates the
same block as the resident one; it keeps `17 - LBFAST_HO_SPLIT` more values per node in registers.

**AMD: no contraction in the per-node blocks.** In the HIP build for AMD the blocks that run once per node of the
shared buffer, the body of `node_phase1` (phase 1) and the seventeen coefficients of `fusedh_coef_c.h` (phase 3), are
compiled without contraction of multiply and add (`LBFAST_HO_NODE_NOCONTRACT` in `lbfast_fused_cuda.cu`, `#pragma
clang fp contract(off)` to the end of the block that it opens); the gathers keep the contraction of the build
(`-ffp-contract=fast-honor-pragmas`). The node loop of these phases is unrolled (`inode` 0 the node of the thread,
`inode` 1 and 2 its halo nodes), and hip-clang contracted the copies differently: with ROCm 6.3.4 on gfx90a an operand
paired into a packed instruction by the SLP vectorizer in one copy only changed which product was fused, so a node of
the top halo plane of a compute tile got coefficients 1 ulp away from those of the same node as an interior node of the
next tile. A uniform flow then lost its exact uniformity with a period of 4 in z (Tp), and the resident and grouped
layouts differed (diagnostic campaign `lumi_hod` of 2026-12-18, notes repository). Without contraction each operation of
these blocks is rounded once, in the order of the source, in every copy. On NVIDIA (`cuda_cpp`, HIP for NVIDIA) the
macro is empty: nvcc contracts the copies alike, and its code is unchanged.

The 17-slot figure of the plan (`HIGHORDER_TP.md`) is the peak with the nine values in registers and all 17
coefficients resident: 40,800 / 81,600 B with Tp; it is not implemented (neither its FP32 nor its FP64 size gains
anything over the two layouts above: in FP32 the resident 19 already fits AMD with Tp, in FP64 81,600 B does not).


### Selection

`LBFAST_FUSED_TILE` (S or Tp, as at second order) and `LBFAST_FUSED_HO_SLOTS` (`19`: every slot resident, the layout of
CUDA Fortran; `10`: the grouped buffer), the same on every rank; unset, the default of the build and platform: on NVIDIA
S with 19 slots (S19) in every precision; on AMD Tp grouped (Tg) in every precision (with 8-byte arithmetic Tg is the
only layout whose shared memory fits the 64 KiB of LDS of a workgroup; in FP32 T19, Sg and Tg fit, S19 does not, and Tg,
with 24,000 B, runs two workgroups per CU where T19 runs one). Until `f049ace` (2026-12-18) the AMD default in FP32 was
T19; `LBFAST_FUSED_HO_SLOTS=19` selects it, `LBFAST_FUSED_TILE=8x8x8` Sg. A layout whose shared memory exceeds the limit of the device stops the run (exit 6) with
the message of the second order, which in a `HIGHORDER` build also names `LBFAST_FUSED_HO_SLOTS=10`; there is no
fallback. `LBFAST_FUSED_HO_SLOTS` in a
build of the second-order kernel, an invalid value, or values that differ between ranks stop the run. Rank 0 prints the
compute tile, the threads, the bytes of shared memory and the layout. The variant codes of the C interface:
`LBFAST_FUSED_S`, `LBFAST_FUSED_TP` (19 slots in a `HIGHORDER` build), `LBFAST_FUSED_S_GROUPED`, `LBFAST_FUSED_TP_GROUPED`
(refused in a second-order build); interface version 2 unchanged.

### Verification on NVIDIA (A30, Medooza, 2026-12-17)

This table is the verification of the revision `b92050d`; the candidate of 2026-12-18 is verified in
[Candidate of 2026-12-18](#candidate-of-2026-12-18).

Builds of D3Q27 `HIGHORDER` in FP32, FP64 and mixed 8/4: `cuda_cpp` (nvfortran and gfortran hosts, make and CMake), HIP
for NVIDIA, CUDA Fortran (the reference, with and without fused multiply-add), the C++ builds without fused multiply-add;
`hip_cpp` for gfx90a compiled only. Taylor-Green with a body force on three axes. Jobs ho_B1-B3, ho_V1-V4, ho_D1, ho_P1
(notes repository, `highorder_2026-12/`).

| | result |
|---|---|
| CUDA Fortran unchanged | the preprocessed `lb_cuda_fused_module.f90` with the generated `fusedh_coef.h` equal to the module with the lines written by hand (comments and line markers aside) and its SASS identical, FP32, FP64, mixed; every file of 200 steps identical |
| second order unchanged | the SASS of every function of `lbfast_fused_cuda.o` identical to the integrated `development` (three lattices, s, d, m, `cuda_cpp` and HIP for NVIDIA), the gfx90a assembly identical (ROCm 7.2.4) |
| independent single-step oracle (`tests/highorder_step_oracle.py`) | PASS for every layout, build and precision after 1 and 10 steps and on random fields (78 + 12): worst ratio to the a priori bound 0.03-0.04 (FP32, FP64), 0.64 (mixed); the wrong references (no high-order terms, no non-equilibrium part, no factor 1-omega, the sign of one coefficient, omega by 1e-4) detected; the sixth-order coefficient alone is below the FP32 bound on a smooth state (u ~ 0.04), detected on random fields of large amplitude and in FP64 |
| CUDA Fortran against C++ | **bit for bit without fused multiply-add**, every layout, after 1, 10 and 200 steps, FP32, FP64 and mixed (the sums of the coefficients written in the association nvfortran gives them, section above); with it, after 200 steps, 7-134 ulp of the scale of each field in FP32 and FP64, identical in mixed |
| layouts | S19 = T19 bit for bit; without fused multiply-add the grouped layouts equal the resident ones bit for bit; with it they differ by the contraction (FP32, FP64; identical in mixed): Taylor-Green `128^3` FP32 viscosity error 1.64562740 % (S19, T19) against 1.64562982 % (Tg) |
| uniform flow | every field exactly uniform in every layout, with and without a body force; FP64 `w = 0.04 + 100 fz` within 6e-16 |
| conservation (200 steps) | FP64 `p*` within 1.3e-15 of the sum of its magnitudes, momentum increase = n steps F within 8e-15; mixed as at second order |
| Taylor-Green `128^3` of the suite | FP64 1.6497330810 % and mixed 1.6497317549 %, identical for CUDA Fortran and every C++ layout; FP32 1.6456 %; criteria 3 % and 2e-3 met |
| decompositions | 1x1x2, 2x1x1, 2x2x1, 2x2x2, 1x1x8 byte-identical to one rank (restart file, frames, planes, `.xdmf`), S19 and Tg, s, d, m; `taylorgreen.dat` as at second order: its real64 sums reordered by the grid, within the a priori bound of the reordering (1e-12 and 1e-11 against 1.16e-10) |
| frames | `framecheck.py`: 47 PASS (restart, frame 0, planes, d and m against FP32, controls) |
| restart | split runs, changes of grid, odd checkpoints exact within a layout (S19, Tg; `cuda_cpp` with both hosts, HIP for NVIDIA); S19 <-> T19 exact; S19 <-> Tg exact in mixed precision, not bitwise in FP32 and FP64 (fused multiply-add); a file of one host compiler continued by the other: state exact; second order <-> high order refused (build bit 11, exit 2), across backends and precisions refused, warm starts admitted; the admission line below |
| probes, poisoning | interface, fields and halo probes PASS (35 lines), halo and fields poisoning: runs identical to the runs without |
| unit tests | device 28, fields 23, halo 28 PASS (`cuda`, `hip-nvidia`, s, d, m) |
| `compute-sanitizer` | racecheck 0 hazards, synccheck 0 errors, memcheck no leak and no invalid access (the 4 API errors of UCX in `MPI_Init` per run), 72 runs |
| start-up refusals | invalid `LBFAST_FUSED_HO_SLOTS`, values that differ between ranks, the variable in a second-order build: exit 6 |
| restart admission line | a `HIGHORDER` build of a C++ backend prints, at an accepted load, `the high-order D3Q27 kernel in the C++ backends (EXPERIMENTAL) has restart tests only for one-component Taylor-Green runs on A30 GPUs within one node, in single precision and with 8-byte arithmetic (...): split runs, odd checkpoints and changes of the process grid with one layout of the shared buffer (LBFAST_FUSED_HO_SLOTS), and changes of the compute tile with 19 slots; ...` (and not the lines of the second-order kernel) |
| performance (complete solver, Taylor-Green `256^3`, one A30, paired) | `cuda_cpp` S19 against CUDA Fortran: step -1.5 % (FP32), -1.3 % (FP64), -1.6 % (mixed), fused kernel within 0.1-0.8 %; FP32 12.6 ms per step (1.33 GLUPS), FP64 24.4 ms (0.69), mixed 23.3 ms (0.72); T19 -2.2 % in FP32, +9 % with 8-byte arithmetic (Tp halves the occupancy); Sg +7.6 % in FP32, +1-1.5 % with 8-byte arithmetic; the high order costs 2.1 to 2.6 times the second order: the same DRAM traffic, 2.7 times the instructions (Nsight Compute) |
| resources (nvcc 12.3, sm_80) | registers of the high-order kernel: FP32 S19 54, T19 56, Sg 72, Tg 95; FP64 and mixed S19 94, T19 96, Sg 128 with 32 B of spill, Tg 155; no other spill (CUDA Fortran: 55 and 92) |
| resources (gfx90a, ROCm 7.2.4, compile only) | FP32 T19 252 VGPRs, no scratch; FP32 Tg 256 VGPRs + 162 AGPRs, no scratch; **FP64 and mixed Tg 256 VGPRs + 256 AGPRs and 2,180 B per lane of scratch (614 VGPRs spilled)**. Cause (study of 2026-12-18, notes repository, `highorder_2026-12/`): the optimizer moves the arithmetic of the gathers, whose results are used only by the final stores, past the barriers that follow them, while the reads of shared memory must stay before those barriers; every value read by the second-order gather and by the first high-order group then stays live across the later phases (in the optimized IR the two gather regions hold their 171 and 177 reads and no floating-point operation). Scheduling barriers, occupancy targets, volatile reads and other splits (7 + 10: 1,272 B) do not remove it; an empty asm on the accumulators before each barrier does (FP64 Tg 193 VGPRs, no scratch; the same floating-point operations, compared on the instruction-selection dataflow; the SASS on NVIDIA unchanged), and it is now adopted on this branch (`HO_PIN10` in `lbfast_fused_cuda.cu`: the ten second-order accumulators before the barrier that follows their gather, and in the grouped layout the high-order accumulators of the first group before theirs; the figures of this row are those of the kernel without the pins). FP32 T19 is affected in the same way without scratch. The kernel is correct; its cost on AMD, and the resources with ROCm 6.3.4, are not measured |

### Generator

One mathematical source (`gen_fused2_stages.py`): `stage_ops_high` (the 17 gather stages, operations as data) and
`coef_terms_high` (the terms of every `h_k`, from the pairs of indices, checked in exact arithmetic against
`(1/2) sum_ab Pi_ab d^2 E_k / du_a du_b`), each rendered in Fortran (`fusedh_stages.h`, unchanged byte for byte;
`fusedh_coef.h`, which replaces the two blocks written by hand in `fused_LB_kernel_h` and `fused_LB_kernel_bb_h`:
the preprocessed module and its SASS identical) and in C (`backends/common/fusedh_stages_c.h`,
`backends/common/fusedh_coef_c.h`: every stage and coefficient guarded by `LBFAST_GATHER_STAGE_H(s)` /
`LBFAST_COEF_H(s)`, the slot by `HSLOT(s)`, the reset and the final addition of the accumulators by
`LBFAST_GATHER_H_BEGIN` / `LBFAST_GATHER_H_END`, so one generated file serves the resident layout and every grouping).
Fortran `x**TWO` is a product in the SASS of nvfortran (no call, no MUFU); the C writes `(x*x)`. The second-order
stages are unchanged.

Not verified: more than one node on NVIDIA, more than two on AMD, other cases than Taylor-Green and the uniform flow,
`STRPRC 2`, bounce-back. On AMD the revision `b92050d` ran on MI250X GCDs in single precision with T19 (LUMI package
`lumi_ho` of the notes repository, q1, 2026-12-18): every criterion but the uniform flow, which was not exactly uniform;
the cause was found by the diagnostic package `lumi_hod` and is removed by the candidate of 2026-12-18 below, qualified
on MI250X by `lumi_ho2`.

Restart across layouts: the file does not record the layout of the shared buffer (`LBFAST_FUSED_HO_SLOTS`) nor the
compute tile, so a continuation that changes them is admitted as exact. For `b92050d` it was bitwise between S19 and T19,
and between the resident and the grouped layouts in mixed precision and without fused multiply-add; with fused
multiply-add in FP32 and FP64 the resident and the grouped layouts rounded differently. Since the candidate of
2026-12-18 the four layouts are bitwise equivalent on NVIDIA in every precision and every continuation across layouts
tested there is bitwise (below); on AMD (MI250X, ROCm 6.3.4, `lumi_ho2`) T19, Tg and Sg are byte-identical in single
precision and every continuation across them tested is bitwise (10 of 10), and with 8-byte arithmetic only Tg fits.
Since 2026-12-18 the trailer records the numerical revision of this kernel (build bit 24, not the layout): the files
of the revisions up to `7b577f0` are refused as exact restarts and continue as warm starts ([`RESTART.md`](RESTART.md)
section 6).

### Candidate of 2026-12-18

Three commits after `b92050d`, the formulation, the stored moments and the restart format unchanged:

| commit | change | effect |
|---|---|---|
| `ad9ef54` | the ten accumulators of a gather pinned before the barrier that follows it (`HO_PIN10`) | on gfx90a the arithmetic of the gathers is no longer sunk past the barriers: no scratch; the floating-point operations unchanged; the code compiled by nvcc unchanged |
| `bfbbc47` | the grouped layout computes the seventeen coefficients of a node in one pass, as the resident layout | the four layouts evaluate the same expressions; with fused multiply-add they are now bitwise equal on NVIDIA |
| `8627459` | HIP for AMD only: no contraction of multiply and add in the per-node blocks (`LBFAST_HO_NODE_NOCONTRACT`) | every unrolled copy of the node loop rounds alike on AMD (the cause of the non-uniform flow of `b92050d` on MI250X); the gathers keep the contraction; empty for nvcc |

Verification on NVIDIA (A30, Medooza, 2026-12-18; each commit separately and the cumulative candidate; jobs r2_B, r2_S,
r2_V1-V4, r2_R, r2_P of the notes repository, `highorder_2026-12/cand2/`):

| | result |
|---|---|
| code compiled by nvcc | `ad9ef54`: the SASS of every function of `lbfast_fused_cuda.o` identical to `b92050d` (`cuda_cpp` and HIP for NVIDIA, with and without fused multiply-add, FP32, FP64, mixed, the uniform-flow builds; the PTX text differs, the empty asm statements reorder and rename its virtual registers, and ptxas gives the same SASS); `bfbbc47`: only the SASS of the grouped kernels (Sg, Tg) changes; `8627459`: SASS and PTX identical to `bfbbc47` in every build (the commit has no effect on NVIDIA) |
| second order | the SASS of every second-order kernel identical to `b92050d` (D3Q15, D3Q19, D3Q27; FP32, FP64, mixed; `cuda_cpp` and HIP for NVIDIA); D3Q27 runs of 200 steps (S and Tp) byte-identical; the gfx90a assembly of the second-order kernels identical (ROCm 6.3.4 and 7.2.4) |
| layouts | **S19 = T19 = Sg = Tg byte for byte with fused multiply-add in FP32, FP64 and mixed precision** (every file of 200 steps, `cuda_cpp` and HIP for NVIDIA; the uniform flow; Taylor-Green `128^3` FP32 1.6456273981 % in every layout); against `b92050d`: the resident layouts identical, the grouped layouts changed in FP32 and FP64, identical in mixed precision |
| restart across layouts | every ordered pair of S19, T19, Sg, Tg, 100 + 100 steps: byte-identical to the uninterrupted run of the second layout in FP32, FP64 and mixed precision; also 1 rank -> 2x2x2 across layouts, an odd checkpoint (step 105) across layouts, HIP for NVIDIA S19 <-> Tg |
| checkpoints of `b92050d` | admitted as exact (no revision in the trailer); files of S19 and T19, and every file in mixed precision, continue byte for byte; files of Sg and Tg in FP32 and FP64 continue to valid states equal neither to the old nor to the new uninterrupted run ([`RESTART.md`](RESTART.md) section 6) |
| uniform flow | every array of the restart file (the ten moments of both buffers) exactly uniform at every node, every layout, FP32, FP64, mixed, `cuda_cpp`, HIP for NVIDIA and CUDA Fortran, with and without a body force, after 2 and 100 steps: 84 of 84 per revision |
| oracle, CUDA Fortran | the independent oracle PASS everywhere, the controls as for `b92050d`; bit for bit with CUDA Fortran without fused multiply-add (1, 10, 200 steps, every layout, FP32, FP64, mixed); with it the digest of 200 steps within 98 ulp of the scale in FP32, 70.2 in FP64, 0 in mixed (gfortran host 82, 76, 0), the same in every layout |
| decompositions, frames, probes, poisoning, unit tests, refusals, `compute-sanitizer` | as for `b92050d`: decompositions 1x1x2, 2x1x1, 2x2x1, 2x2x2, 1x1x8 byte-identical to one rank (with 8-byte arithmetic `taylorgreen.dat` aside: its real64 sums are reordered by the grid), `framecheck.py` PASS (47), probes PASS and the poisoned runs identical, unit tests 28/23/28 PASS, racecheck, synccheck and memcheck clean (72 runs per revision) |
| registers (nvcc 12.3, sm_80) | FP32: S19 54, T19 56 (unchanged), Sg 72 -> 64, Tg 95 -> 80; FP64 and mixed: S19 94, T19 96 (unchanged), Sg 128 with 32 B of spill -> 122 without spill, Tg 155 -> 134 |
| performance | complete solver, Taylor-Green `256^3`, 500 steps, one A30 per precision, five paired rounds (job r2_P 1374364): the resident layouts unchanged by every commit (every 95 % interval contains 0); the grouped layouts faster from `bfbbc47` on: FP32 Sg -13.3 %, Tg -6.3 % per step (now 11.72 and 12.03 ms against S19 12.52 ms), FP64 Sg -1.0 %, Tg unchanged, mixed Sg -0.9 %, Tg unchanged; `8627459` = `bfbbc47`. Nsight Compute: the same DRAM bytes in every layout and revision; FP32 Sg and Tg now limited to 2 and 3 blocks per multiprocessor by the registers (were 1 and 2), achieved occupancy 49 % and 37 % (were 25 % and 25 %). The high order costs 2.1 (FP32), 2.5 (FP64), 2.65 (mixed) times the second order (S19 against S) |

AMD (gfx90a, compile only; ROCm 6.3.4 on the LUMI login node, the toolchain of the qualification, and ROCm 7.2.4 on
Medooza):

| kernel | ROCm 6.3.4: VGPRs, scratch, occupancy (`b92050d`) | ROCm 7.2.4 (`b92050d`) |
|---|---|---|
| FP32 T19 | 139, 0, 3 (256 + 57 AGPRs, 0, 1) | 67, 0, 7 (252, 0, 2) |
| FP32 Tg | 168, 0, 3 (256 + 228 AGPRs, 0, 1) | 105, 0, 4 (256 + 162 AGPRs, 0, 1) |
| FP32 Sg | 162, 0, 3 (256, 892 B, 2) | 117, 0, 4 (256, 664 B, 2) |
| FP64 and mixed Tg | 212, 0, 2 (256 + 256 AGPRs, 1,988 / 1,992 B, 1) | 150, 0, 3 (256 + 256 AGPRs, 2,180 B, 1) |

On both toolchains no high-order kernel has scratch, in any layout or precision. In the machine IR after instruction
selection the per-node phases hold no instruction with the contract flag and no fused multiply-add, while the gathers
keep theirs (1,929 per kernel); every value stored to the shared buffer and every value kept in registers has the same
floating-point dataflow in every unrolled copy of the node loop (ROCm 6.3.4: every kernel and precision; ROCm 7.2.4: the
same, except three groups of the FP32 grouped kernels that the analysis does not resolve, a value carried around a loop
the compiler kept; notes repository, `highorder_2026-12/cand2/`).

Verification on AMD (MI250X GCDs, ROCm 6.3.4, PrgEnv-gnu 8.6.0, Cray MPICH 8.1.32; LUMI package `lumi_ho2` of the notes
repository, jobs 24607713, 24607938, 24608018, 2026-12-18; the candidate built from its SHA on LUMI, the static checks
above repeated there first). **Qualified: FP32 with T19, FP64 with Tg and mixed 8/4 with Tg**, one component,
`FUSED_MOMENTS`, fully periodic, Taylor-Green with a body force on three axes and the uniform flow, up to 16 GCDs on two
nodes:

| | result |
|---|---|
| second order | byte-identical to `development` (D3Q15, D3Q19, D3Q27; FP32, FP64, mixed; 1 GCD and 2x2x2) |
| CUDA Fortran of the A30 | digest of 200 steps within 83.4 (FP32), 99.0 (FP64), 0.0 (mixed) ulp of the scale of each field (criterion 1000); Taylor-Green `128^3` FP32 1.6456312608 % (1.21e-6 from CUDA Fortran), FP64 1.6497330810 % and mixed 1.6497317549 % (equal to it to the digits printed) |
| independent oracle | PASS in 30 of 30 cases (2 and 10 steps, random fields of small and large amplitude, the uniform states); the controls as on the A30 |
| uniform flow | every array of the restart file (the ten moments of both buffers) exactly uniform at every node, with and without force, after 2 and 100 steps: 20 of 20 (FP32 T19, Tg, Sg, FP64 Tg, mixed Tg); the non-uniform flow of `b92050d` is gone |
| layouts | FP32 T19 = Tg = Sg byte for byte (64^3, the uniform flow, 4x2x2 on two nodes) |
| decompositions, restarts | 1x1x2, 2x2x1, 2x2x2, 1x1x8, 4x2x1 within one node and 2x2x4, 4x2x2, 1x2x8 on two nodes byte-identical to 1 GCD (FP64: `taylorgreen.dat` within its bound); split runs, changes of grid and of node, odd checkpoints exact; the checkpoint of 16 GCDs = 1 GCD; FP32 restarts across T19, Tg, Sg byte-identical (10 of 10) |
| probes, poisoning, frames, refusals | as on the A30 |
| performance (`256^3`, one GCD) | FP32 T19 12.49 ms per step (1.34 GLUPS), FP32 Tg 8.47 ms (1.98), FP64 Tg 15.46 ms (1.09), mixed Tg 15.46 ms (1.09); high order / second order 2.69 (FP32, T19 / S), 1.86 (FP64), 2.11 (mixed); `b92050d` -> `7b577f0`: FP32 -2.3 %, FP64 and mixed 6 times faster (no scratch); HBM bytes per node as at second order; occupancy limited by the LDS (one workgroup per CU with T19 and with 8-byte Tg, two with FP32 Tg) |

Not tested on AMD: S19, and T19 and Sg with 8-byte arithmetic (refused at start-up by their LDS), walls, obstacles, two
components, `STRPRC 2`, more than two nodes, scaling.

### Defaults and restart revision (2026-12-18, evening)

Three commits after `7b577f0`; no kernel changes:

| commit | change |
|---|---|
| `f049ace` | the AMD default of the high order is Tg in every precision (it was T19 in FP32): byte-identical to T19 and 32 % faster per step on the MI250X (`lumi_ho2`); NVIDIA keeps S19 in every precision; the second order keeps its defaults; the other layouts stay selectable where they fit |
| `2882e00` | the restart trailer records the numerical revision of this kernel (build bit 24, [`RESTART.md`](RESTART.md) section 6); the admission line of the high order split per platform, with the restart tests of this revision on the A30 and on the MI250X |
| `0e035f9` | documentation |

Verification on NVIDIA (A30, Medooza; jobs r3_B, r3_V1-V4, r3_R, r3_X, r3_X2 1374427-1374439 of the notes repository,
`highorder_2026-12/cand3/`):

| | result |
|---|---|
| code compiled | the SASS of every function of every backend object identical to `7b577f0` (`cuda_cpp`, HIP for NVIDIA, with and without fused multiply-add, the uniform-flow builds, FP32, FP64, mixed; 159 comparisons), the second order identical to `development` (SASS of the C++ backends and of CUDA Fortran), the CUDA Fortran high order identical to `b92050d`; the gfx90a assembly (ROCm 7.2.4) of every high-order and second-order kernel identical to `7b577f0` and, for the second order, to `development`; the AMD host function of the default stores Tg in every precision |
| runs against `7b577f0` | every file of 200 steps identical in every layout and the default, `cuda_cpp` with both hosts and HIP for NVIDIA, FP32, FP64, mixed, the restart file but for bit 24; the second order and CUDA Fortran identical, restart file included |
| second order and CUDA Fortran against `development` | D3Q15, D3Q19, D3Q27 (`cuda_cpp`, HIP for NVIDIA, CUDA Fortran) and the CUDA Fortran high order: every file identical, 1 rank and 2x2x2; restarts from one to the other exact in both directions |
| the suite of `7b577f0` repeated | unit tests, oracle, bit for bit with CUDA Fortran without fused multiply-add, uniform flow, conservation, random fields, decompositions, frames, probes, poisoning, restarts within and across layouts, Taylor-Green `128^3`, `compute-sanitizer` (72 runs): the same results as `7b577f0` |
| restart revision | bit 24 set in the files of the C++ high order, clear in CUDA Fortran and the second order; the files of `7b577f0` and `b92050d` refused (X4d, exit status 2, run directory unchanged) and admitted as warm starts, a file of `7b577f0` then byte-identical to its own chain but for bit 24; the files of this revision refused by the readers of `7b577f0`, `b92050d`, `development`, `v1.2.1` and `9e5b129` and admitted as warm starts (`9e5b129` leaves an empty `time.dat` at every refusal, a property of that version); the historical files without `HIGHORDER` (CUDA Fortran of `v1.2.1` and `9e5b129`, the AMD checkpoints of 2026-12-16) read by this revision with the same lines and continuations as by `development` |
| selection | NVIDIA: S19 by default in every precision, T19, Sg, Tg selectable; invalid values and the variable in a second-order build refused (exit 6) |

AMD: compile only on Medooza (no AMD GPU); verified on the MI250X by the LUMI package `lumi_ho3` (next section).

### Verification on AMD of the final candidate (2026-12-19)

LUMI package `lumi_ho3` of the notes repository (MI250X GCDs, ROCm 6.3.4, PrgEnv-gnu 8.6.0, Cray MPICH 8.1.32; jobs
24622889 and 24622977, 0.42 GPU-hours, and the diagnostic job 24624001), the candidate `0e035f9` built from its SHA on
LUMI, compared with the executables of `7b577f0` that `lumi_ho2` qualified:

| | result |
|---|---|
| code compiled (login node, before any job) | the device assembly of `0e035f9` identical to `7b577f0` with ROCm 6.3.4 in 12 of 12 builds (the high order in every layout, the second order of D3Q15, D3Q19, D3Q27; FP32, FP64, mixed); in the executables `.text`, `.rodata` and `.note` of the 18 gfx90a code objects of the six high-order builds identical (only the name of the `__hip_cuid` symbol differs); no scratch (FP32 Tg 168 VGPRs, T19 139, Sg 162; FP64 and mixed Tg 212); the host function of the default stores Tg in every precision |
| default and selection | Tg in FP32, FP64 and mixed (identity lines; unit test of the default variant); FP32 T19 and Sg selectable; S19 in FP32, T19 in FP64 and mixed, Sg in FP64, `LBFAST_FUSED_HO_SLOTS=17` and the variable in a second-order build refused at start-up (exit 6), 7 of 7 |
| against `7b577f0` | every file of 200 steps identical, 1 GCD and 2x2x2, FP32 against T19 and Tg, FP64 and mixed against Tg, the restart file but for bit 24; the state at step 200 identical to the authentic checkpoint of `7b577f0` (`lumi_ho2`) but for bit 24 in the three precisions |
| CUDA Fortran, oracle, uniform flow | digest of 200 steps within 83.4 / 99.0 / 0.0 ulp of the scale (criterion 1000); the independent oracle 15 of 15 with its controls; `UNIFORM10` (the ten moments of both buffers exactly uniform, 2 and 100 steps, with and without force) 12 of 12 |
| restart with bit 24 | build word `0x01020810` in every file; split runs at 1 GCD and 2x2x2, 1 GCD -> 2x2x2, odd checkpoint 105 -> 200 exact (FP64 1 GCD -> 2x2x2: `taylorgreen.dat` within its bound, as for `7b577f0`); FP32 Tg = T19 = Sg and the continuations Tg -> T19, T19 -> Tg, Tg -> Sg exact; high order <-> second order and FP32 -> FP64 refused (exit status 2) and admitted as warm starts |
| the six authentic checkpoints of `7b577f0` (`lumi_ho2`: FP32 T19, FP64 and mixed Tg, steps 100 and 200) | exact restart refused (exit status 2, one line, X4d, no new file); warm start with `nsteps = 0`: the 20 arrays of both buffers byte-identical; warm start + 100 steps from step 100: the authentic step 200 but for bit 24, and its oracle PASS; a FP32 file of `b92050d` refused and admitted as a warm start; a file of `0e035f9` refused by `7b577f0` (`build bit 24 (file 1, build 0)`) and continued by it as a warm start to the state of `0e035f9` |
| FP32 Tg on 16 GCDs over two nodes | GPU-aware MPI oracle PASS; 2x2x4, 4x2x2, 1x2x8 byte-identical to 1 GCD (53 files each), `.xdmf` without problems, frames, halo probe and poisoning; restarts 1 GCD -> 2x2x4, 2x2x4 -> 1 GCD, 2x2x4 -> 4x2x2 exact; the checkpoint of 16 ranks = 1 GCD, with bit 24; the authentic FP32 step 100 of `7b577f0` on 16 ranks: exact restart refused (one line, no new file; exit status 255, [`RESTART.md`](RESTART.md) section 4), warm start + 100 steps = the authentic step 200 but for bit 24 |
| final checkpoints | six files (FP32, FP64, mixed Tg; steps 100 and 200; both buffers; bit 24), each byte-identical to the authentic checkpoint of `7b577f0` of the same precision and step but for bit 24, with manifest and SHA256, kept on LUMI (no binary file in a repository) |

The exit status of a refused restart: with one rank `srun` returned 2; with 16 ranks it returned 255. A diagnostic job
showed that on LUMI (Cray MPICH 8.1.32, Slurm) `MPI_Abort(MPI_COMM_WORLD, 2)` gives 255 through `srun` in every step of
more than one task, for a minimal MPI program and for `development` alike: a property of the environment, not of this
kernel ([`RESTART.md`](RESTART.md) section 4).

### AMD checkpoints read on NVIDIA (2026-12-19)

The twelve authentic AMD checkpoints kept on LUMI, retrieved with their manifests (`sha256sum -c` 37 of 37 per
directory, on LUMI and after the transfer): the six of `7b577f0` (`lumi_ho2`: FP32 T19, FP64 Tg, mixed Tg, steps 100 and
200, both buffers, bit 24 clear) and the six of `0e035f9` (`lumi_ho3`: FP32, FP64, mixed Tg, bit 24 set), read on an A30
by the final candidate and by `7b577f0` with `cuda_cpp` (nvfortran and gfortran hosts), HIP for NVIDIA and CUDA Fortran
(job r4_K 1375126 of the notes repository, `highorder_2026-12/final/`; 341 verdict lines PASS, 0 FAIL):

| | result |
|---|---|
| files | the trailer of each: D3Q27, 64^3, step 100 or 200, 20 arrays (both buffers), backend code 2, platform bit 0 (AMD), `HIGHORDER`, `FUSED_MOMENTS`, bit 24 clear (`7b577f0`, build word `0x20810`) or set (`0e035f9`, `0x1020810`); each file of `0e035f9` byte-identical to the file of `7b577f0` of the same precision and step but for bit 24 (FP32 Tg against T19) |
| independent oracle | PASS on the twelve AMD files (worst difference over the bound 0.037-0.044 in FP32 and FP64, 0.73-0.81 in mixed precision, as on the A30) |
| exact restart | refused by the eight readers of every file (96 of 96): exit status 2, the X4c line (`file hip_cpp on AMD`), and a line of bit 24 exactly where the bit of the file and of the reader differ (the C++ high order of the candidate reading `7b577f0`; CUDA Fortran and `7b577f0` reading `0e035f9`), no other line, no new file |
| warm start, `nsteps = 0` | the 20 arrays of both buffers byte-identical to the AMD file, every trailer word but the build word equal, the scalars equal; the build word of the reader written (`cuda_cpp` `0x1010810`, HIP for NVIDIA `0x1120810`, CUDA Fortran `0x810`; without bit 24 for `7b577f0`) (96 of 96) |
| evolution | 100 steps from each file: finite; `7b577f0` and the candidate identical but for bit 24, S19 = Tg; the oracle of the first NVIDIA step PASS; from step 100, the state at step 200 within 81 (FP32), 90 (FP64), 0 (mixed) ulp of the scale of the CUDA Fortran digest of the A30 (CUDA Fortran continuing the AMD state: 75.5, 77, 0; criterion 1000); against the AMD step 200: at most 141 ulp in FP32 and 128 in FP64 (no bitwise criterion across vendors), byte-identical in mixed precision; the continuations of the files of `7b577f0` and `0e035f9` identical |

An AMD checkpoint therefore continues on NVIDIA only as a declared warm start, which loads its state unchanged.

### Integration into `development` and qualified scope (2026-12-19)

`cpp-highorder` was integrated into `development` by fast-forward (`49b351b` is its ancestor): the generator of the
high-order stages and coefficients (`fc38e2c` and earlier), the kernel and its layouts, the defaults (`f049ace`), the
restart revision identifier (`2882e00`) and the documentation. The cumulative regression of the integrated code against
`49b351b` on the A30 GPUs of Medooza is in the notes repository (`highorder_2026-12/final/`). The qualified scope of the
high-order D3Q27 kernel of the C++ backends:

| | scope |
|---|---|
| model | `LATTICE 27` with `HIGHORDER`, one component, `FUSED_MOMENTS`, fully periodic, 8x8x8 storage tiles; Taylor-Green with a body force on three axes and the uniform flow, with and without force; the same formulation as CUDA Fortran, bit for bit with it without fused multiply-add on the A30 |
| precisions | FP32 (`PRC 4`), FP64 (`PRC 8`), mixed 8/4 (`PRC 8` `MIXEDPRC` `STRPRC 4`) |
| NVIDIA | A30 (sm_80), nvcc 12.3: `cuda_cpp` with the nvfortran 24.3 and the gfortran 12.2.1 hosts, HIP for NVIDIA (a verification build); one node, up to 8 ranks; default S19 in every precision, T19, Sg and Tg selectable and byte-identical to it |
| AMD | MI250X GCDs (gfx90a), ROCm 6.3.4, PrgEnv-gnu 8.6.0, Cray MPICH 8.1.32 with GPU-aware MPI, LUMI-G; up to 16 GCDs on two nodes; default Tg in every precision; in FP32 T19 and Sg selectable and byte-identical to Tg; with 8-byte arithmetic only Tg fits the 64 KiB of LDS (the others refused at start-up) |
| restart | format 2 unchanged; build bit 24 marks this revision of the kernel; exact within the revision across decompositions, nodes, layouts and odd checkpoints where tested ([`RESTART.md`](RESTART.md) section 7); refused across revisions of the kernel, precisions, backends and platforms, the warm start admitted |
| not qualified | more than one node on NVIDIA, more than two nodes on AMD; ROCm other than 6.3.4 and other GPUs; other flows than Taylor-Green and the uniform flow; scaling; `STRPRC 2`, two components, walls, open faces, obstacles, `BOUNCE_BACK` (`fused_LB_kernel_bb_h` not ported), `SMAGORINSKI` (refused at build or at start-up) |

CUDA Fortran stays the default backend, and its high-order kernel is unchanged.

## Moment kernel (EXPERIMENTAL)

The moment kernel `moments_LB_kernel` of CUDA Fortran
(`lb_cuda_moments_module.f90`) ported to the C++ backends, so that one-component
runs with the ABC forcing of `MULTIHIT` (forced homogeneous turbulence, O9) run
with `cuda_cpp` and `hip_cpp`. Developed on the branch `cpp-moments` (from
`development` `20676e9`), verified on NVIDIA A30 GPUs, qualified on AMD MI250X
GPUs (2026-12-30) and integrated into `development` on 2026-12-31 as an
experimental feature ([Integration and qualified scope](#integration-into-development-and-qualified-scope-2026-12-31)).
The plan, the inventory of the dependencies and the decisions are in the notes
repository (`cpp_lds_precision_2026-12/MOMENTS_KERNEL_PLAN.md`); the validation
jobs are in `cpp_moments_2026-12/REPORT.md` there, the LUMI package in
`cpp_moments_2026-12/lumi_mom/`.

### Scope

| Item | Moment kernel of the C++ backends |
|---|---|
| Flow | one component without internal obstacles and without `FUSED_MOMENTS`, that is `MULTIHIT` (`defines.h` switches `FUSED_MOMENTS` off); two components, `DENSRATIO`, `INTERNAL_OBSTACLES`, walls and open faces stay refused at build time or at start-up |
| Lattice | D3Q15, D3Q19, D3Q27 with the second-order kernel; `HIGHORDER` with `MULTIHIT` refused at build time in `development` (`lbfast_backend_check.h`), admitted on the branch `cpp-highorder-multihit` ([High order with `MULTIHIT`](#high-order-with-multihit-experimental-branch-cpp-highorder-multihit)) |
| Precision | `PRC 4`; `PRC 8`; `PRC 8` `MIXEDPRC` `STRPRC 4` (the scope of [Precisions](#precisions-and-compute-geometries-experimental)) |
| Builds | `cuda_cpp` with the nvfortran and gfortran hosts, HIP for NVIDIA, make and CMake; `hip_cpp` for AMD (gfx90a), qualified on MI250X GPUs ([Verification on AMD](#verification-on-amd-mi250x-lumi-g-2026-12-30)) |
| Decks | the benchmark builds (`DOBENCHMARK`, Taylor-Green with a body force and the ABC forcing) and the builds without `DOBENCHMARK` (`lreadinit`, the laminar Beltrami flow and the HIT of O9) |
| MPI | every decomposition, with and without `ASYNCMPI` |

### Design

- **One kernel for CUDA and HIP** (`backends/cuda/lbfast_moments_cuda.cu`,
  D-M3): the one-component branches of the Fortran body
  (`lb_cuda_moments_body.h`, the include shared since M2 by the eight
  Fortran kernels): the total force `F = (fx, fy, fz) + ABC(x)` (the
  acceleration fields `ABCx`, `ABCy`, `ABCz` of `MULTIHIT`), the update
  `u' = RN_st(u + F/2)` of the velocity and `Pi' = RN_st(Pi + sym(F u))` of
  the six second-order moments with the unrounded velocity, and the force
  `RN_st(F)` stored for the fused kernel. `p*` is never written. The
  operations, their order and parentheses and the twelve roundings to the
  storage kind are those of the Fortran body; no explicit rounding intrinsic
  is used (D-M7).
- **In place, not idempotent.** The kernel updates the input buffer of the
  fused kernel at every fluid node; a node updated twice would be wrong.
- **Tile ranges** (`ASYNCMPI`, D-M4): one C entry
  `lbfast_moments_lb_step(ctx, field_old, field_in, range, fx, fy, fz)` with
  `range` = `LBFAST_MOMENTS_ALL`, `_INT` or `_EXT`. The three ranges are the
  eight Fortran kernels: all the tiles; the interior tiles; and the six faces
  in the order and with the guards of `setup_cuda` (z faces as whole planes,
  y faces without the z layers, x faces without both; the plus face only with
  at least two tiles along its axis). `int` and `ext` partition the tiles
  exactly: `lbfast_moments_range_test` counts, for 64 shapes of 1 to 4 tiles
  per axis, every interior tile updated once and no halo tile touched
  (`tests/backend/test_moments.cu`).
- **Fields** (M3): the ABC fields are device fields 7, 8, 9 of the context
  (`LBFAST_FIELD_ABCX`, `_ABCY`, `_ABCZ`), in the arithmetic kind (`db`, not
  the storage kind) and not tiled (`nx*ny*nz`). A `MULTIHIT` build allocates
  and uploads them once in `fields_setup`; nothing is transferred per step.
  The layout probe (`LBFAST_CUDA_CPP_FIELDS_PROBE`) checks them too.
- **Two halo sets** (M4): `backend_halo_module.f90` keeps one state per set,
  the moments (the `b_` tables, 10 components) and the forces (the `c_`
  tables with the `b_` boxes, 3 components, 26 directions, corners
  included). The two exchanges are independent and may be pending at the
  same time (`ASYNCMPI`: the forces of the faces are exchanged while the
  interior tiles are updated). The probe and the poisoning before and after
  the exchange work on both sets; the messages of the moments are those of
  `development`.
- **`FUSED_MOMENTS` builds** (review of 2026-12-19, fixed 2026-12-27): the
  fused kernel updates the moments, so the moment kernel and its helpers
  are not compiled, and `lbfast_moments_lb_step` returns
  `gpuErrorNotPermitted` (800 in both runtimes) with a detail that names
  `FUSED_MOMENTS`, launching nothing and touching no field. The integrator
  never called it there; the refusal closes the C entry point.
  `lbfast_moments_range_test` (launch geometry only) stays in every build.
- **Nodes that are not fluid** are skipped, as by the Fortran body: their
  moments and forces keep their values. The C++ runs refuse solid nodes at
  start-up, so in the scope every node is fluid; the unit test exercises
  the skip.
- **Fused kernel without `FUSED_MOMENTS`**: the second-order fused kernel
  reads the stored force at every node of the tile and of its halo, as
  `fused_LB_kernel` of CUDA Fortran without `FUSED_MOMENTS`. With
  `FUSED_MOMENTS` the device code is unchanged (SASS of `lbfast_fused_cuda.o`
  equal to `development` for D3Q15, D3Q19, D3Q27 and the high order in s, d,
  m on NVIDIA; device assembly for gfx90a equal with ROCm 7.2.4).
- **Fixes of latent problems** in the C++ path without `FUSED_MOMENTS`:
  `copy_print` did not compile (the update flag exists only with
  `FUSED_MOMENTS`; without it the stored velocity is already updated, and
  `fields_print_adds_update` of `backend_fields` is `.false.`); the six calls
  of the moment kernel named the buffers by `HF_FLIP`/`HF_FLOP` identifiers in
  the C++ build; the exchange of the forces called the OpenACC host loops of
  `mpi_template` and now uses the backend path. `print_module.f90` keeps the
  line numbering of `development` (nvfortran names its generated kernels
  after their source line).

### Verification on NVIDIA (A30, Medooza, 2026-12-19)

The matrix V1-V11 of the plan for D3Q15, D3Q19 and D3Q27 in `PRC 4`, `PRC 8`
and `PRC 8` `MIXEDPRC` `STRPRC 4` (jobs mv 1375303-1375305 at `dc79d4a`: 340,
334 and 328 checks PASS, 0 FAIL; the first job of D3Q19 FP32, 1375273, found
the defect of the probe message). The two later commits (`copy_print`, the
restart line) leave every result of the C++ builds byte for byte unchanged
(job fin 1375381). Bitwise where the arithmetic is the
same; numerical where it is not.

| id | check | result |
|---|---|---|
| M1 | CUDA Fortran reference: `FUSED_MOMENTS` against `MULTIHIT` with `abc_ampl = 0` (Taylor-Green `64^3`, body force, 200 steps; 1 rank and 1x1x2; s, d, m; with and without FMA) | newest buffer, frames, planes, `.xdmf`, `.dat` and probe lines identical. The other buffer holds another phase of the update: pre-update with `FUSED_MOMENTS`, post-update with `MULTIHIT`, the second the exact update of the first (every rounding enumerated). Steps are counted as executed: an odd `nsteps` runs one more step; odd checkpoints come from a time-limit exit |
| V1 | C++ `MULTIHIT` `abc_ampl = 0` against C++ `FUSED_MOMENTS`, with and without FMA, 1 rank and 1x1x2, the nvfortran and gfortran hosts | newest buffer and outputs bitwise, also with FMA (nvcc contracts the separate and the fused update as nvfortran does, M1); other buffer = the exact update |
| V2 | C++ against CUDA Fortran, `abc_ampl = 1e-5`, 2, 10, 105 and 200 steps, both buffers | bitwise without FMA: the benchmark builds at every step count, and the builds without `DOBENCHMARK` (laminar flow; HIT `128^3` over 100000 steps, 21 frames). With FMA not bitwise: nvcc and nvfortran contract differently, as in the fused kernel of `development` ([Verification](#verification)); the benchmark files of 200 steps differ at rounding level, 25 to 115 ulp of the scale in the worst field, except D3Q19 in mixed precision, identical; the builds without `DOBENCHMARK` a few ulp apart after two steps (below). Corrected on 2026-12-31: until then this row said "benchmark builds bitwise with and without FMA", which the lines of the job with FMA (printed as information, not as checks) contradict |
| V3 | independent oracle (`tests/fused_step_oracle.py`, mode `MULTIHIT`: the force `RN_st(fx + ABC)` from scalars 56-60) on files of `cuda_cpp`, HIP for NVIDIA and CUDA Fortran, with and without FMA | PASS; worst ratio to the bound 0.10-0.15 (FP32), 0.12-0.18 (FP64), 0.997-0.999 (mixed: the bound of a step from already-updated moments is one rounding to the 4-byte storage, which the result attains; CUDA Fortran has the same ratio); controls detected |
| V4 | consecutive files: other(106) = update(newest(105)) | exact, every rounding listed; the control newest(106) = update(newest(105)) fails as it must |
| V5 | laminar Beltrami flow `32^3` (4000 steps) and `64^3` (16000 steps), nu 0.1, a0 1e-6 | relative L2 error equal to CUDA Fortran to 3-4 digits (D3Q19 FP32: 2.559e-3 and 6.260e-4 against 2.559e-3 and 6.259e-4); D/P 0.9974 and 0.9994; frames bitwise in mixed precision |
| V6 | 1x1x2, 2x1x1, 2x2x2 against 1 rank, with and without `ASYNCMPI`; boxes with 1, 2, 3 tiles per axis on 1 rank and on 2x2x2 | both buffers of the restart file, frames, planes and `.xdmf` byte for byte; `taylorgreen.dat` byte for byte except, for D3Q15 in FP32 and D3Q27 with 8-byte arithmetic, the last digit of `log(E/E0)` in some rows (the order of the FP64 energy sums, as in every backend, [Lattices](#lattices)) |
| V7 | poisoning of both halo sets and of the forces on the GPU; halo probes of moments and forces; layout probe of the fields (ABC included) | results identical; every first-layer node written by each exchange; every probe PASS |
| V8 | unit tests (`test_moments`, `test_fields_lifecycle`, `test_halo_lifecycle`, `test_device_api`), `cuda` and `hip-nvidia` | PASS; `test_moments` strengthened after the review ([Review fixes](#review-fixes-2026-12-27)) |
| V9 | restart: split 100 + 100 on 1 rank and on 2x2x2; 1 rank -> 2x2x2; odd checkpoint (time limit at 105, 96 more steps) against a run stopped by the time limit at 201, for C++ and CUDA Fortran; the same for the gfortran host and HIP for NVIDIA (D3Q19 s and d, job fin 1375381); refusals | exact; a file of the other backend refused (X4c), another `abc_ampl` refused (X16), `FUSED_MOMENTS` <-> `MULTIHIT` refused (X4); each continued as a warm start |
| V10 | HIP for NVIDIA against `cuda_cpp` | identical but for the backend word |
| V11 | HIT `128^3` FP32 (the deck of O9), 100000 steps, statistics from step 30000 (accLB `tests/hit_post.py`) | C++ `Re_lambda` 134 +- 23, CUDA Fortran 131 +- 34 (O9: 141 +- 18), the other quantities within one standard deviation; 1.75 GLUPS (C++) and 1.23-1.26 GLUPS (CUDA Fortran) on one A30 |
| other | frames (`framecheck`: restart, analytic0, planes, control), compute-sanitizer (racecheck, synccheck, memcheck with one log per process), CMake = make | PASS; memcheck: only UCX records (`cuCtxGetDevice` in `MPI_Init`; with two ranks the CUDA IPC mappings of the peer, not released at finalize), none of the backend, no device access |

**The builds without `DOBENCHMARK` with FMA.** C++ and CUDA Fortran differ by a
few ulp after two steps, with `FUSED_MOMENTS` as with `MULTIHIT`, already in
`development` (`20676e9`): the fused kernel of those builds contracts
differently in nvcc and nvfortran. Without FMA, `MULTIHIT` is bitwise;
`FUSED_MOMENTS` differs at step 2 in 32 nodes of the other buffer and is
bitwise at step 10, also in `development`. The branch changes none of this:
its builds without `DOBENCHMARK` equal those of `development` byte for byte,
and the HIT `128^3` of CUDA Fortran is the same, frame for frame.

**Regression** (jobs rg 1375275 and, at the tip, rg 1375382: 100 PASS, 0
FAIL). Every configuration qualified before the branch is unchanged: the SASS
of every object of the default backend (five configurations; the host code is
the same but for `print_module.o` of the `MULTIHIT` configuration, the restart
line of D-M6) and of
`lbfast_fused_cuda.o` of the C++ backends (D3Q15, D3Q19, D3Q27 and the high
order, s, d, m, `cuda_cpp` and HIP for NVIDIA), the device assembly for gfx90a
of the `FUSED_MOMENTS` and high-order builds; the smoke suite and the runs of
the C++ builds with `FUSED_MOMENTS` at 1 and 8 ranks byte for byte.

### Review fixes (2026-12-27)

The review of 2026-12-19 (notes repository, `cpp_moments_2026-12/REPORT.md`)
asked for two changes before the qualification on AMD. Neither changes the
code that a run executes.

- **`lbfast_moments_lb_step` in `FUSED_MOMENTS` builds** (`cd98181`): the
  entry point was callable there and launched the moment kernel on moments
  that the fused kernel already updates. It is now refused ([Design](#design-1)).
- **`test_moments` strengthened** (`99de01c`). The test of before accepted, at
  each node separately, any evaluation of a second-order moment (with or
  without contraction), and every node of its box was fluid: a kernel that
  updated the solid nodes, or that contracted at some nodes only, passed. Now:
  - `isfluid` is random over the box and its halo (16 x 24 x 8 nodes: 2311
    fluid, 761 not; about 60 % `1`, 15 % `-1`, 25 % one of 0, 2, -2, 3, 4,
    127, -128). The fluid nodes are checked against the host; the other
    nodes and the halo tiles must keep their moments and their forces, which
    are allocated with a sentinel (fill mode 2).
  - Each component has one evaluation, the same at every fluid node. The
    diagonal components are evaluated without contraction or as
    `fma(F, u, p)`, the off-diagonal ones without contraction, as
    `fma(Fb, ua, Fa ub)` or as `fma(Fa, ub, Fb ua)`. The ABC amplitude is 0.5
    (before 1e-3), so that in FP32 and FP64 at least 100 nodes per component
    tell the evaluations apart. In the mixed precision they round to the same
    4-byte value, so the count is printed, not required.
  - In a `FUSED_MOMENTS` build the test checks the refusal: status 800, a
    detail that names `FUSED_MOMENTS`, and the moments of both buffers and
    the forces untouched.

Validation on the A30 against `c65d128`, the candidate rehearsed for the LUMI
package (jobs rvc 1379803 and 1379805, rvg 1379804, rvx 1379845; the script
and the logs are in the notes repository):

| check | result |
|---|---|
| unit tests | `test_moments` PASS: `MULTIHIT` D3Q15, D3Q19, D3Q27 in s, d, m (`cuda`) and D3Q19 in s, d, m (HIP for NVIDIA). nvcc contracts the diagonal components and evaluates the off-diagonal ones as `fma(Fb, ua, Fa ub)`, the same at every node, with 449 to 612 discriminating nodes per component. The refusal PASS in `FUSED_MOMENTS` D3Q15, D3Q19, D3Q27 s, D3Q19 d and m, the high order D3Q27 s, and HIP for NVIDIA D3Q19 s. The four tests with memcheck (`MULTIHIT` and `FUSED_MOMENTS` D3Q19 s) PASS, with one process per GPU (rvx 1379845; `c65d128` the same): only the two API errors of the allocation larger than the GPU, which the test asks for. rvg 1379804 had run two processes on each GPU, and three checks of `test_fields_lifecycle`, which compare the free memory of the whole GPU, failed there because the other process moved it |
| controls | the new test detects three mutants of the kernel: the skip of the nodes that are not fluid removed, `pxx` contracted at odd `i` only, the refusal removed. The test of `c65d128` passes the first two: those are the weaknesses the review found. Built with `--fmad=false`, the new test passes and finds every component without contraction |
| objects | SASS of every function of the backend objects and host code of every object. `MULTIHIT` (D3Q19 s, d, m, D3Q15 s, D3Q27 s, HIP for NVIDIA D3Q19 s, the gfortran host D3Q19 s): equal to `c65d128`. `FUSED_MOMENTS` (D3Q19 s, the high order D3Q27 s, HIP for NVIDIA D3Q19 s): only `lbfast_moments_cuda.o` differs, by the absence of `moments_LB_kernel`; its other function is equal |
| gfx90a | device assembly (ROCm 7.2.4, the flags of the make build) of `lbfast_moments_cuda.cu` and `lbfast_fused_cuda.cu`, D3Q15, D3Q19, D3Q27 in s, d, m: `MULTIHIT` equal. `FUSED_MOMENTS`: `moments_LB_kernel` absent, the other kernels equal once the local labels are numbered alike |
| runs | `cuda_cpp` `MULTIHIT` D3Q19 s, d, m (ABC amplitude 1e-5, 200 steps; s also on 2x2x2), `FUSED_MOMENTS` s, HIP for NVIDIA `MULTIHIT` s: every output and the restart file byte for byte equal to `c65d128`. The three A30 checkpoints of the LUMI package: sha256 unchanged |

### Performance (A30, `256^3`, 500 steps, median of three rounds)

Milliseconds per step (the section times of LBFAST).

| build | fused kernel | moment kernel (int + ext) | forces: pack, copy, unpack | loop | GLUPS |
|---|---|---|---|---|---|
| C++ D3Q19 s, `FUSED_MOMENTS` | 4.13 | - | - | 4.53 | 3.71 |
| C++ D3Q19 s, `MULTIHIT` | 4.62 | 1.69 + 0.42 | 0.18 | 7.30 | 2.30 |
| CUDA Fortran D3Q19 s, `MULTIHIT` | 4.70 | 1.71 + 0.48 | 0.36 | 8.51 | 2.14 |
| C++ D3Q19 d, `MULTIHIT` | 7.67 | 3.31 + 0.76 | 0.21 | 12.43 | 1.35 |
| C++ D3Q19 m, `MULTIHIT` | 5.87 | 1.85 + 0.45 | 0.18 | 8.75 | 1.92 |
| C++ D3Q27 s, `MULTIHIT` | 5.50 | 1.69 + 0.42 | 0.19 | 8.19 | 2.05 |

The moment kernel moves about 89 bytes per node in FP32 (reads: 10 moments, 3
ABC values, `isfluid`; writes: 9 moments, 3 forces): 2.09 ms per step at
`256^3` (Nsight Systems, seven launches per step) is about 710 GB/s, three
quarters of the A30 peak. Without `FUSED_MOMENTS` the fused kernel reads the
stored force instead of computing it (+0.5 ms in FP32). The ABC fields take
192 MiB (FP32) or 384 MiB (8-byte arithmetic) at `256^3`; no array is
duplicated and nothing is transferred per step. On two GPUs (1x1x2, one
round) the sendrecv and wait of the forces take 0.18 ms per step (C++)
against 0.48 ms (CUDA Fortran). No optimization changes the algorithm.

### Verification on AMD (MI250X, LUMI-G, 2026-12-30)

LUMI package `lumi_mom` of the notes repository (MI250X GCDs, ROCm 6.3.4,
PrgEnv-gnu 8.6.0, Cray MPICH 8.1.32; jobs q1 24790895, d1 24791632, q4
24793021, q2 24793120, q3 24793212; 1.321 GPU-hours): `0d379d8` built from its
SHA on LUMI, with `development` `20676e9` as the reference. The owner approved
the qualification on 2026-12-30, with the criterion V1 amended for AMD (below).

| | result |
|---|---|
| code compiled (login node, before any job) | `STATIC PASS`, 22 of 22: the device assembly of the fused kernels with `FUSED_MOMENTS` and of the high order equal to `20676e9` in 12 of 12 builds (D3Q15, D3Q19, D3Q27, the high order; s, d, m); no scratch in `moments_LB_kernel` (24, 36 and 34 VGPRs in s, d and m) and in the fused kernels without `FUSED_MOMENTS`, every lattice and precision |
| unit tests | 4 of 4 in s, d and m (`test_moments` with its 64 tile shapes); in a `FUSED_MOMENTS` build the refusal of `lbfast_moments_lb_step` |
| oracle | the independent oracle PASS for D3Q15, D3Q19, D3Q27 in s, d, m: worst ratio to the bound 0.103-0.149 in s and d, 0.9966-0.9987 in mixed precision (as on the A30); on 16 GCDs 0.147 (s) and 0.149 (d) |
| V1 | `MULTIHIT` with `abc_ampl = 0` against `FUSED_MOMENTS`, 200 steps: identical in mixed precision; in FP32 and FP64 different at rounding level (at most 152 and 168 ulp of the scale, in `pxy`). hipcc contracts the off-diagonal force term of the collision (`(u Fy + v Fx)/2` and the like) in a different order in the two builds, and in FP32 also the `pxy` update; read in the code that ran, nothing else differs. Without contraction (`-ffp-contract=off`, diagnostic job d1) the two are identical in FP32 and FP64, newest buffer and outputs, and the other buffer is the exact update; both contracted results are within the oracle bound (0.143 `FUSED_MOMENTS`, 0.153 and 0.137 `MULTIHIT`). On AMD V1 is therefore bitwise without contraction only: the criterion as amended by the owner |
| decompositions and halos | V4 other(106) = update(newest(105)) exact in s, d, m; 1x1x2, 2x1x1, 2x2x2, 1x1x8 byte-identical to 1 GCD, with and without `ASYNCMPI`, boxes of 1, 2, 3 tiles per axis; D3Q15 and D3Q27 2x2x2 = 1 GCD; poisoning of both halo sets and the probes of moments and forces |
| restart | split runs 100 + 100 exact for D3Q15, D3Q19, D3Q27 in s, d, m; D3Q19: 1 GCD -> 2x2x2 and an odd checkpoint (105 + 96) exact in both buffers; a file of `cuda_cpp` (A30) refused (X4c) and admitted as a warm start; another `abc_ampl` refused (X16) |
| laminar flow | Beltrami `32^3`, 4000 steps: relative L2 error and D/P equal to the A30 (2.559e-3 and 0.99744 in s, 2.564e-3 and 0.99744 in d) |
| qualified kernels unchanged | `FUSED_MOMENTS` D3Q19 and the high order D3Q27, s, d, m, 1 GCD and 2x2x2: every file equal to `20676e9` byte for byte, the restart file included (12 of 12) |
| HIT `128^3` (FP32, 100000 steps) | 2x2x2 = 1 GCD, 21 frames byte-identical; statistics of frames 6-20 within the A30 bands: `Re_lambda` 133.1 (A30 133.6 +- 23.4), K 2.511e-4, dissipation 2.513e-8, skewness -0.400; largest divergence 1.20e-3 (criterion 2e-3) |
| two nodes, 16 GCDs (D3Q19 s and d) | GPU-aware MPI oracle PASS; 2x2x4, 4x2x2, 1x2x8 byte-identical to 1 GCD, both buffers and every file; restarts 1 GCD -> 2x2x4, 2x2x4 -> 1 GCD, 2x2x4 -> 4x2x2 exact; poisoning and probes |
| performance (`256^3`, one GCD, measured only) | `MULTIHIT` 2.77, 1.53, 2.12 GLUPS in s, d, m and 2.34 for D3Q27 s (A30: 2.30, 1.35, 1.92, 2.05); a step of `MULTIHIT` takes 1.55, 1.56, 1.32 times one of `FUSED_MOMENTS`; the moment kernel 1.62 ms per step in D3Q19 s, 28 % of the kernel time |

With ROCm 7.2.4 (Medooza, compile only) `moments_LB_kernel` has 24, 40 and 34
VGPRs in s, d and m and no scratch. The 18 checkpoints of q1 are kept on LUMI
and on Medooza and were read on NVIDIA (next section).

### AMD checkpoints read on NVIDIA (2026-12-31)

The 18 checkpoints of `lumi_mom` (job q1 24790895: `hip_cpp` on MI250X, `MULTIHIT`,
D3Q15, D3Q19 and D3Q27 in s, d and m, steps 100 and 200, Taylor-Green `64^3`
with a body force and `abc_ampl = 1e-5`, both buffers) were retrieved from LUMI
with their manifest: `sha256sum -c` 109 of 109, the manifest written again from
the files equal to the original, and every trailer and provenance record as
expected. On an A30 the tip read them with four `MULTIHIT` readers per lattice
and precision: `cuda_cpp` with the nvfortran host (NM) and with the gfortran
host (GM), HIP for NVIDIA (HM) and CUDA Fortran (FM). The jobs are cl 1382389,
1382390 and 1382417 of the notes repository (`cpp_moments_2026-12/`, section
14). Over the 18 files there are 396 verdict lines PASS and 9 FAIL; the FAIL
lines are those of the gfortran host in FP64, explained in the last row.

| | result |
|---|---|
| files | the trailer of each: the lattice and precision of its name, `64^3`, step 100 or 200, 20 arrays (both buffers), build word `0x20200` (backend code 2, platform bit 0, `MULTIHIT`); the independent oracle PASS on each (worst ratio to the bound 0.141 in s, 0.151 in d, 0.9991 in m) |
| exact restart | refused by the four readers of every file (72 of 72): exit status 2, one X4c line (`file hip_cpp on AMD`), `RESTART ERROR`, no new file |
| warm start, `nsteps = 0` | the 20 arrays of both buffers byte-identical to the AMD file, the scalars equal, only the build word differs; each reader writes its own (`cuda_cpp` `0x10200`, HIP for NVIDIA `0x120200`, CUDA Fortran `0x200`) (72 of 72) |
| both buffers, first NVIDIA step | with `abc_ampl = 0` (X16, a warm start), NM, HM and FM: the other buffer of step N+1 is exactly the moment kernel's update of the newest buffer N of the AMD file (`tools/mpair.py upd`: at each node one of the roundings the source admits), and the control (the newest buffer N+1) fails (54 of 54); with the ABC of the file, step N+1 (a time-limit exit, an odd checkpoint) of each of the four readers passes the oracle; HIP for NVIDIA = `cuda_cpp` but the build word; CUDA Fortran within 10.5 ulp of the scale of `cuda_cpp` (identical in mixed precision) |
| evolution | 100 steps from each step-100 file, four readers: finite, step 200, the oracle of the last step PASS. Against A30 references run from step 0 with the same deck (criterion 1000 ulp of the scale): the AMD steps 100 and 200 within 170 ulp of the scale; the NVIDIA continuations within 177 (`cuda_cpp`) and 133 (CUDA Fortran). In mixed precision the newest buffer of the AMD files and of the `cuda_cpp` continuations is identical to the A30 references. The NVIDIA continuation against the AMD step 200 is within 139 ulp in FP32 and FP64 and identical in mixed precision |
| the gfortran host | NM = GM byte for byte in FP32 and mixed precision, **not in FP64** (the 9 FAIL lines). The ABC field is computed on the host at start-up with the real64 `sin` and `cos` of each run time ([Results across host compilers](#results-across-host-compilers)). With `abc_ampl = 0`, NM = GM byte for byte (9 of 9 runs); with the ABC of the file the two differ by 4.5-12.2 ulp of the scale after one step and 83-126 after 100 steps. Each passes the oracle. With revision 2 of the ABC field (2026-12-31) the same 18 files continue with NM = GM byte for byte in every precision ([The ABC field, revision 2](#the-abc-field-revision-2-2026-12-31-experimental)) |

An AMD checkpoint therefore continues on NVIDIA only as a declared warm start, which loads its state unchanged, both
buffers included.

### Integration into `development` and qualified scope (2026-12-31)

`cpp-moments` was integrated into `development` by fast-forward (`20676e9` is
its ancestor): the moment kernel and its fields, halos and tests (`7d6d37e` and
earlier), the restart admission line of `MULTIHIT` (`c65d128`), the two fixes of
the review (`cd98181`, `99de01c`), the line of the extent of the restart tests
on AMD (`2c6b58d`) and the documentation. The cumulative regression of the tip
against `20676e9` on the A30 GPUs of Medooza passed (job rg 1382391: 100 PASS,
0 FAIL; the SASS and host code of CUDA Fortran, the smoke suite of the default
backend, the runs of the C++ `FUSED_MOMENTS` and high-order kernels byte for
byte). The numerical code is that of `0d379d8`, the revision qualified on AMD:
the SASS and host code of every object of 14 NVIDIA builds and the gfx90a
device assembly of 18 configurations are equal, and the Fortran host code of
the AMD builds is equal except for the new line (job cl 1382389). The qualified scope of the moment
kernel of the C++ backends:

| | scope |
|---|---|
| model | one component with `MULTIHIT` (the ABC forcing; `moments_LB_kernel`, then the fused kernel without `FUSED_MOMENTS`), the second-order kernel of D3Q15, D3Q19 and D3Q27, fully periodic, no solid node, 8x8x8 storage tiles; Taylor-Green with a body force and the ABC forcing, the laminar Beltrami flow and the HIT `128^3` of O9; the formulation of CUDA Fortran, bit for bit with it without fused multiply-add on the A30 |
| precisions | FP32 (`PRC 4`), FP64 (`PRC 8`), mixed 8/4 (`PRC 8` `MIXEDPRC` `STRPRC 4`) |
| NVIDIA | A30 (sm_80), nvcc 12.3: `cuda_cpp` with the nvfortran 24.3 and the gfortran 12.2.1 hosts, HIP for NVIDIA (a verification build); one node, up to 8 ranks |
| AMD | MI250X GCDs (gfx90a), ROCm 6.3.4, PrgEnv-gnu 8.6.0, Cray MPICH 8.1.32 with GPU-aware MPI, LUMI-G; one node (up to 8 GCDs) for the three lattices and precisions, 16 GCDs on two nodes for D3Q19 in s and d; with contraction `MULTIHIT` and `FUSED_MOMENTS` agree to rounding, not bit for bit, in FP32 and FP64 |
| restart | format 2 unchanged, no new build bit; exact within one build and platform where tested ([`RESTART.md`](RESTART.md) section 7); refused across backends and platforms (X4c), the warm start admitted and exact in its loading ([AMD checkpoints read on NVIDIA](#amd-checkpoints-read-on-nvidia-2026-12-31)); across the two host compilers of `cuda_cpp` admitted as before, bitwise in FP32 and mixed precision where tested but not in FP64, where each host computes its own ABC field ([Results across host compilers](#results-across-host-compilers)); bitwise in every precision with revision 2 of the ABC field (integrated on 2026-12-31: [The ABC field, revision 2](#the-abc-field-revision-2-2026-12-31-experimental)) |
| not qualified | `HIGHORDER` with `MULTIHIT` (refused at build time in `development`; verified on NVIDIA on the branch `cpp-highorder-multihit`, [High order with `MULTIHIT`](#high-order-with-multihit-experimental-branch-cpp-highorder-multihit)); more than one node on NVIDIA; on AMD more than two nodes, two nodes for D3Q15, D3Q27 and the mixed precision, the HIT in FP64 and mixed precision; ROCm other than 6.3.4 and other GPUs; scaling; two components, walls, open faces, obstacles, `BOUNCE_BACK`, `SMAGORINSKI`, `STRPRC 2`, FP16 |

CUDA Fortran stays the default backend, and its moment kernel is unchanged.

### Restart

A `MULTIHIT` file records bit 9 and the scalars 56-60 (O9); the moment
kernel adds no state and no build bit (the backend code, X4c, separates the
files of `cuda_cpp`, `hip_cpp` and CUDA Fortran). Since the restart tests of
V9, CUDA Fortran and the C++ backends on NVIDIA no longer print the line
"`MULTIHIT` has no restart test" (D-M6) in the extent qualified: one component
of second order without `INTERNAL_OBSTACLES`. Since the qualifications on AMD
(`lumi_mom` 2026-12-30, `lumi_abc` 2026-12-31) `hip_cpp` for AMD prints instead
a line with the extent of its restart tests on MI250X with a GNU host
([`RESTART.md`](RESTART.md), admission limits): split runs of D3Q15, D3Q19 and
D3Q27 in s, d, m; for D3Q19 odd checkpoints, 1 <-> 2x2x2 and 2x2x2 -> 1x1x8
GCDs, and in s and d only the changes between 1 and 2x2x4 GCDs on two nodes and
from 2x2x4 to 4x2x2. A message only: the rules of the restart are
unchanged. A `MULTIHIT` build with two components or internal obstacles (CUDA
Fortran; outside the scope of the C++ backends) still prints the line, as no
restart test covers it; with the high order see [High order with
`MULTIHIT`](#high-order-with-multihit-experimental-branch-cpp-highorder-multihit) (until 2027-01-01 every `MULTIHIT` build with
the high order printed it).

### The ABC field, revision 2 (2026-12-31, EXPERIMENTAL)

Branch `abc-field-rev2` (from `955c3c8`), integrated into `development` on 2026-12-31 by fast-forward: the
deterministic field and its fingerprint together, never apart. Revision 1 of the ABC forcing computed the field on the host with the `sin` and
`cos` of each run time ([Results across host compilers](#results-across-host-compilers)): the nvfortran and the
gfortran builds of `cuda_cpp`, and one compiler with other options, gave different fields (up to 9 distinct real64
fields in 11 builds of nvfortran 24.3 and gfortran 12.2.1; the study `abc_restart_2026-12` of the notes repository),
and nothing in the restart file told them apart. Revision 2:

- **The field** (`abc_field_module.f90`, called by `setup_abc_forcing`): the phase of a node along an axis of length
  `l` is the integer `mod(abc_mode (g-1), l)` (int64), so the angle `2 pi j/l` is exact; an octant reduction in
  integers, `x = fl(r/l)` by integer long division, the Taylor polynomials of `sin((pi/4) x)` and `cos((pi/4) x)`
  with coefficients given by their bits, evaluated by Horner with every product and sum stored in a volatile
  variable (no contraction into fused multiply-adds, no reordering, whatever the options), the combination
  `a0 (c1 t1 + c2 t2)` in the order of revision 1, `-0` replaced by `+0` on the bits, one rounding to the kind of the
  arrays. Three temporary 2-D tables of the block, freed before the return; no array of the size of the domain.
- **The fingerprint** (`abc_fingerprint.c`): two 64-bit lanes, each the XOR over the nodes of a hash of the global
  node, the component and the bits of the value (unsigned arithmetic, defined in C); the lanes of the domain are the
  XOR of those of the ranks (`MPI_BXOR` on `MPI_INTEGER8`, its size checked), so the fingerprint does not depend on
  the decomposition. Folded to 52 bits, printed at start-up (`ABC field (forcing revision 2): fingerprint ...`) and
  written as scalar id 61 of the restart file; a restart is exact only when it equals the reader's (X17,
  [`RESTART.md`](RESTART.md) sections 3 and 4). Not free of collisions (about `2**-52` for differences not chosen to
  collide).
- **The field on the host** (`tests/abc_field_check.sh` and `tests/abc_field_check.ref`; jobs fx 1382713 and
  1382714): the same bytes in 11 builds (nvfortran and nvc 24.3 at `-O3`, `-O3 -Mnofma`, `-O0`, `-O3 -Kieee`,
  `-fast`, `-O3 -tp=px`; gfortran and gcc 12.2.1 at `-O3`, `-O0`, `-O3 -march=native`, `-Ofast -march=native`, and
  `-O3` with the FMA variants of glibc disabled) for 11 cases in real64 and real32: the deck of the restart tests,
  unequal and signed coefficients, a high mode on a non-cubic box, the largest mode, prime sides, zero coefficients,
  no forcing, overflow to Inf; every decomposition tried reproduces the one-rank field and fingerprint; no fused
  multiply-add in the object code of the module and no call to the math library. The exceptions are values below
  the normal range (inputs near the underflow threshold), which follow the flush-to-zero setting of the build
  (nvfortran flushes by default, gfortran without `-Ofast` does not): their fingerprints differ, and X17 refuses.
  The phase is exact for lengths up to `2**31 - 1` and modes up to `2**30 - 1` (checked against the exact angle).
  On LUMI (`lumi_abc`, 2026-12-31) GNU Fortran 14.3.0, through `ftn` and `cc` of `PrgEnv-gnu` and directly, gave the
  27 lines of the reference. **The qualified host toolchains are these three** (gfortran 12.2.1 and nvfortran 24.3 on
  Medooza, GNU Fortran 14.3.0 of `PrgEnv-gnu` on LUMI); the field is not claimed to be the same for every compiler.
  Two others were tried on LUMI and are not qualified: flang-classic (`PrgEnv-amd`) removes, from `-O1` on, the
  integer test that turns `-0` into `+0` and leaves `-0` where the others give `+0` in 16 of 18 cases (equal values,
  another fingerprint, so X17 refuses exact restarts between its builds and the others; the generator is unchanged);
  Cray Fortran 19 (`PrgEnv-cray`) gave the same bits and fingerprints in the 18 cases compared, but its test reported
  false decomposition failures, as it printed the verdict `trim(merge('equal ', ...))` as `e`; the driver now writes
  the verdict as a literal (`4c30982`; not repeated with Cray).
- **Accuracy, as measured** (against mpmath at 40 digits; not a bound proved for every input): the tables of sin
  and cos of every length 2-1024 and of 4096 and 65536 (1.19 million values) within 0.78 ulp of 1 and 2.12 ulp of the
  value above 1e-3, 76 % correctly rounded; 0, +-1, +-1/2 and +-sqrt(2)/2 exact. The fields of the seven regular
  cases within 2 ulp of the amplitude (4 ulp, that is 1.6 ulp of `a0 max|c|`, with a coefficient 2.5), every zero of
  the field exactly zero (revision 1 left residues up to 2.9e-15 of the amplitude, and up to 28.5 ulp of error); in
  real32 100 % correctly rounded, the single rounding of the real64 field. Cost: 2.1-2.6 ns per node for the field
  and 8-15 ns per node for the fingerprint, once per start (a `256^3` block: 0.04 s and 0.14-0.25 s).
- **NVIDIA** (A30; job bd 1382712 built 54 executables): every reader (NM, GM, HM, FM; D3Q15, D3Q19, D3Q27; s, d, m)
  prints the fingerprint of `tests/abc_field_check`, on 1, 1x1x2, 2x1x1, 2x2x2, 4x2x1 and 1x1x8 ranks too (job qv
  1382720, section B); restarts across the two host compilers, both directions, admitted as exact and byte-identical
  to the uninterrupted run of the writer in the restart file (both buffers) and every frame and plane, for two ABC
  decks (coefficients 1, and 1, 0.7, 0.3 with mode 3), 36 of 36 (section C; `taylorgreen.dat` differs by the host
  `Ekin0`, as before); across hosts and decompositions (2x2x2 <-> 1 rank) and the odd checkpoint, both buffers
  (section D, job qv 1382731, which repeated D and E with three checks of run 1382720 corrected: they compared the frame counters, counted the start-up line as X17, gave a `FUSED_MOMENTS` reader a deck with the `abc_*` inputs); the refusals of [`RESTART.md`](RESTART.md) section 7; the oracle 36 of 36 (worst ratio 0.9987
  in mixed precision, as before) and the moments pair; the 18 AMD checkpoints and the 3 A30 checkpoints of revision
  1 refused as exact by every reader with X17 (and X4c where the backend differs), continued as warm starts with
  both buffers byte for byte and scalar id 61 written, NM = GM byte for byte after the first step and after 100
  steps in every precision (the 9 FP64 differences of revision 1 are gone), within 1000 ulp of the scale of the run
  of revision 2 from step 0 (job ck 1382721: 351 PASS, 0 FAIL; the largest distance 176.5 ulp of the scale); the laminar Beltrami flow (`32^3`, `64^3`; s, d, m) and the HIT `128^3`
  (100000 steps; s, d) with NM = GM byte for byte in every frame, the laminar errors equal to those of revision 1 to
  the digits printed, the HIT of revision 2 equal to revision 1 byte for byte in FP32 and, in FP64, statistics within
  the spread (Re_lambda 132.9 +- 17.5 against 136.5 +- 16.7 for revision 1 and 128.1 +- 16.6 for CUDA Fortran; job hl
  1382717).
- **Unchanged** (job rg2 1382725: 78 PASS, 0 FAIL; job am 1382732): the SASS of every kernel and object, the host code of every build
  without `MULTIHIT` (with `MULTIHIT` the host code changes only in `init_conditions_module.o`, `mpi_module.o` and
  `print_module.o`), the smoke suite, the C++ `FUSED_MOMENTS` and high-order runs byte for byte, the gfx90a device
  code of the moment, fused, halo and field kernels, make = CMake for a `MULTIHIT` build. Builds without `MULTIHIT`
  compile the same code (SASS and host code) as `955c3c8` plus two objects: an empty module and the C function of the
  fingerprint, which they do not call. (NVHPC and nvcc objects are not reproducible byte for byte from one compilation
  to the next, even of the same source: they carry temporary names, the compilation time and per-compilation
  symbol suffixes; hence the comparison of the code.)
- **AMD** (LUMI package `lumi_abc` at `b325db7`, 2026-12-31; 135 PASS, 0 FAIL, 0.511 GPU-hours; AMD qualification
  approved by the owner within the verified scope): MI250X, ROCm 6.3.4, `PrgEnv-gnu/8.6.0`, Cray MPICH 8.1.32. The
  gfx90a assembly of the moment and fused kernels equal to `955c3c8` (36 of 36); the field of the host equal to
  Medooza (27 of 27 lines); the fingerprint printed and stored equal to Medooza on both decks, D3Q15/19/27 x s, d, m,
  on 1 GCD, 2x2x2, 1x1x8 and 2x2x4 over two nodes; split runs, process-grid changes within a node (D3Q19, s, d, m) and
  across two nodes (D3Q19, s and d) exact in both buffers; the refusals X17, F17, F11, X4c with exit 2 on one rank;
  warm starts from the revision-1 files of AMD and from the A30 files of revision 2 with both buffers byte for byte
  (the A30 files refused by X4c alone, no X17: the field of LUMI is the field of the A30). Not verified: mixed
  precision on two nodes, D3Q15 and D3Q27 on more than one GCD, refusals on several ranks (LUMI returns 255 there,
  not 2), other boxes and long runs, GPU runs without `MULTIHIT` (their objects are those of `955c3c8`). The admission
  line of `hip_cpp` for AMD states this extent ([`RESTART.md`](RESTART.md), admission limits).
- **The AMD checkpoints of revision 2 on NVIDIA** (21 files of `lumi_abc` a1, manifest, provenance and 127 sha256
  verified on Medooza; jobs ar 1382889 and 1382890, the four readers NM, GM, HM, FM at the integrated tip):
  scalar id 61 of every file equal to the fingerprint each reader prints and to `tests/abc_field_check` (84 of 84);
  the exact restart refused by X4c alone, with no X17, nothing changed (84 of 84); the warm start with `nsteps = 0`
  loads both buffers byte for byte and writes the same id 61 (84 of 84); the first NVIDIA step from each file passes
  the oracle, with NM = GM byte for byte and HM = NM, and with `abc_ampl = 0` continues the update of the moment
  kernel exactly; from the nine step-100 files, 100 steps on NM and GM: NM = GM byte for byte, within 166.0 ulp
  of the scale of the NVIDIA run from step 0 (criterion 1000; in mixed precision byte-identical to it and to the AMD
  step-200 file); the oracle of every AMD file PASS on Medooza too.
  The final regression before the integration (Medooza, at `e96d436`): jobs ar 462 PASS, fx 1382892 43 PASS, qv 1382891 203 PASS, am 1382893 4 PASS, rg2 1382894 78 PASS against `955c3c8` and rg2 1382897 58 PASS against `b325db7` (no SASS and no host code of any NVIDIA build differs from the qualified tip); 0 FAIL.

### High order with `MULTIHIT` (EXPERIMENTAL, branch `cpp-highorder-multihit`)

Since 2027-01-01, on the experimental branch `cpp-highorder-multihit` (from `development` `788596c`, not integrated),
`backends/lbfast_backend_check.h` admits `HIGHORDER` with `MULTIHIT` in `cuda_cpp` and `hip_cpp`. The combination is
verified on NVIDIA A30 GPUs against the CUDA Fortran reference, which was qualified on the A30 first (notes repository,
`highorder_multihit_2026-12/REPORT.md` sections 1-4). On AMD GPUs the build is admitted so that the LUMI package
`lumi_homh` can qualify it; until then nothing has run on AMD, and the restart line of `hip_cpp` for AMD says that the
combination has no restart test.

**What runs.** At every half step the moment kernel (`backends/cuda/lbfast_moments_cuda.cu`, the one of the second
order, unchanged) adds the total force `F = (fx, fy, fz) + ABC(x)` to the velocity and to the second-order moments of
the input buffer in place and stores `RN_st(F)`; the forces halo is exchanged; then the high-order kernel takes the
branch of `node_phase1` without `FUSED_MOMENTS` (written with the port of the high order and compiled so far only behind
the refusal): the stored force at every node of the tile and of its halo, and the updated moments read as they are, as
`fused_LB_kernel_h` of CUDA Fortran without `FUSED_MOMENTS`. No formula was added: the 17 coefficients of orders three to
six and their gather stages come from `gen_fused2_stages.py` as before (they read only `u` and `(1 - omega) Pi_neq`:
the forcing is of second order), and one source serves CUDA and HIP. The other buffer holds the moments of the previous
step after the update (before it with `FUSED_MOMENTS`), as in CUDA Fortran; the newest buffer has the same meaning.

| | scope (NVIDIA, verified; AMD, admitted and not qualified) |
|---|---|
| model | one component with `MULTIHIT`, D3Q27 `HIGHORDER`, fully periodic, no solid node, 8x8x8 storage tiles; Taylor-Green with a body force and the ABC forcing (revision 2), the laminar Beltrami flow and the HIT `128^3` |
| precisions | FP32, FP64, mixed 8/4 |
| layouts | S19 (the default on NVIDIA), T19, Sg, Tg (`LBFAST_FUSED_TILE`, `LBFAST_FUSED_HO_SLOTS`); on AMD Tg is the default in every precision |
| NVIDIA | A30 (sm_80), nvcc 12.3: `cuda_cpp` with the nvfortran 24.3 and the gfortran 12.2.1 hosts, make and CMake, HIP for NVIDIA (nvcc 12.9, HIP 7.2.4 headers); one node, up to 8 ranks |
| AMD | `hip_cpp` for gfx90a: builds with ROCm 7.2.4 on Medooza (compile and link only); qualification on MI250X by `lumi_homh` (prepared, not run) |
| restart | format 2, scalar id 61 and build bit 24 unchanged; see Restart below |

**Verification on the A30 (2027-01-01, jobs pb, v1, v2, v3, vf, rg of `highorder_multihit_port_2027-01` in the notes
repository).** The criteria of the plan (`highorder_multihit_2026-12/PLAN.md` there), no tolerance changed:

| check | result |
|---|---|
| V1 C++ = CUDA Fortran without fused multiply-add | `cuda_cpp` and HIP for NVIDIA in the four layouts against CUDA Fortran: every array of both buffers byte for byte after 2, 10 and 200 steps, ABC decks a, b and zero amplitude, s d m (216 comparisons); frames and planes identical |
| V2 with fused multiply-add | 200 steps against CUDA Fortran: 51.0-77.3 ulp of the scale of each field in FP32 and FP64 (criterion 1000), byte for byte in mixed 8/4; the gfortran host and HIP for NVIDIA alike |
| V3 the oracle | `tests/highorder_step_oracle.py` in the mode of `MULTIHIT` (exact field of `tests/abc_field_check`, and the formula): PASS on every file (2 and 10 steps, decks a b z, four layouts, both hosts, HIP for NVIDIA; random fields small and large), worst ratio to the bound 0.043 (FP32), 0.039 (FP64), 0.9995 (mixed 8/4: the final rounding to the 4-byte storage alone, 0.99 for CUDA Fortran too); the three controls of `MULTIHIT` detected; the `FUSED_MOMENTS` mode of the oracle unchanged, byte for byte |
| V4 `abc_ampl = 0` against `FUSED_MOMENTS` | the newest buffer, frames, planes, `.dat` and probes byte for byte, with and without fused multiply-add, 1 rank and 1x1x2, s d m; the other buffer equal to the update of the other buffer of `FUSED_MOMENTS` |
| V5 layouts | S19 = T19 = Sg = Tg with fused multiply-add, every file of 200 steps, `cuda_cpp` and HIP for NVIDIA, s d m |
| V6 uniform flow, conservation | every moment of both buffers uniform at every node (`VELUNIFORMV` with `MULTIHIT`, with and without force, four layouts, both C++ builds); `p*` and the momentum against the sum of the force over 200 steps within the tolerances of the first phase |
| V7 decompositions | 1x1x2, 2x1x1, 2x2x1, 2x2x2, 4x2x1, 1x1x8 = 1 rank (restart, frames, planes); `ASYNCMPI` off = on; the tile ranges of the moment kernel with 1, 2, 3 tiles per axis; HIP for NVIDIA 2x2x2 = 1 rank |
| V8 restarts | split runs (1 rank, 2x2x2), odd checkpoint, 1 rank -> 2x2x2 -> 1x1x8, every ordered pair of layouts tested (S19 <-> Tg, T19 <-> Sg), across the hosts, HIP for NVIDIA: exact; refusals X16, X17 (one bit, id 61 removed), X4d (build bit 24), X4c (CUDA Fortran <-> C++), `FUSED_MOMENTS` <-> `MULTIHIT`, second order <-> high order, FP32 -> FP64, each with its warm start |
| V9 the ABC field, the hosts | fingerprint and scalar id 61 = `tests/abc_field_check` on every decomposition; from the same checkpoint the nvfortran and gfortran hosts give the same restart arrays and frames (in FP32 `taylorgreen.dat` differs after a restart, by the reference energy the host recomputes: the same in every FP32 configuration of the C++ backends) |
| V10 Beltrami, HIT | laminar Beltrami at `64^3`: L2 6.40e-4 / 6.46e-4 / 6.62e-4 (s d m), ratio 32/64 4.0 / 3.97 / 3.88, D/P 0.99936-0.99934; against CUDA Fortran +1.6e-4 relative in FP32, equal to the digits printed in FP64 and mixed; HIT `128^3`: 21 finite frames, statistics within the combined spread of CUDA Fortran (s d m) and of the second order (s d) |
| V11 sanitizers | memcheck (no invalid access, no leak; only the four records of UCX in `MPI_Init`), racecheck 0 hazards, synccheck 0 errors: `cuda_cpp` s d, HIP for NVIDIA s |
| V12 regression | against `development` `788596c` (objects of both revisions built in one directory): the SASS and the host code of every configuration identical (CUDA Fortran: the default `defines.h`, four D3Q19 configurations and the high order with `FUSED_MOMENTS`, s d m; `cuda_cpp` D3Q15/19/27 and the high order, HIP for NVIDIA, the gfortran host; `MULTIHIT` at second order), except `print_module.o` of CUDA Fortran `HIGHORDER` + `MULTIHIT` (the restart message); runs of 200 steps identical; the three A30 checkpoints of the ABC field revision 2 reproduced byte for byte; the gfx90a assembly of the moment and fused kernels identical in 21 configurations; the smoke suite of the default backend identical; the CUDA Fortran high order at 0 ulp of the references of `lumi_ho`; make = CMake for the combination; the smoke suite with `--backend cuda_cpp` (defaults, PRC 4, LATTICE 19 with `HIGHORDER`) and `hip_cpp` for NVIDIA: 0 FAIL |
| static | 51 builds; ptxas: no spill and no stack in any instance; the refusals outside the scope (LATTICE 19, STRPRC 2, `BOUNCE_BACK`, obstacles, two components) for `cuda_cpp` and `hip_cpp`; unit tests 4 of 4 with `HIGHORDER` + `MULTIHIT` (cuda, hip-nvidia; s d m; built for hip-amd) |

**Resources.** Registers per thread (ptxas, nvcc 12.3; `FUSED_MOMENTS` -> `MULTIHIT`): S19 54 -> 54 / 94 -> 94 /
94 -> 94 (s d m), T19 56 / 96 / 96 unchanged, Sg 64 / 122 / 122 unchanged, Tg 80 -> 80 / 134 -> 136 / 134 -> 134; the
moment kernel 28 / 38 / 32; no spill. gfx90a (ROCm 7.2.4, VGPRs `FUSED_MOMENTS` -> `MULTIHIT`): S19 94 -> 85 / 134 ->
132 / 134 -> 138, T19 67 -> 61 / 109 -> 106 / 109 -> 105, Sg 117 -> 110 / 158 / 160, Tg 105 -> 104 / 150 -> 148 / 150
-> 148; no scratch, no VGPR spill, no AGPR. The shared memory (LDS) of the launch is unchanged: the force is read from
global memory in phase 1 and enters only the ten second-order coefficients (S19 76,000 / 152,000 B, Tg 24,000 / 48,000
B for 4- / 8-byte arithmetic). These are the values the plan predicted from a compile-only probe, now measured on the
builds of the branch.

**Cost and memory** (Taylor-Green `256^3`, one A30, 400 steps, two repetitions). Time per step of `MULTIHIT` against
`FUSED_MOMENTS` in `cuda_cpp`: +14.5 % (FP32), +20.3 % (FP64), +11.0 % (mixed 8/4); against CUDA Fortran with
`MULTIHIT`, `cuda_cpp` is 1.8-2.6 % faster in FP32, 0.4-0.6 % in FP64, 1.3-1.4 % in mixed. Per step (Nsight Systems,
median): the high-order kernel 11.33 / 24.09 / 22.65 ms (with `FUSED_MOMENTS` 11.83 / 23.67 / 22.70 ms: faster without
the update in FP32, slower by 0.4 ms in FP64, where the three loads of the force weigh more), the moment kernel 2.10 /
4.05 / 2.29 ms, the forces halo 0.15-0.19 ms. Device memory at start grows by exactly 12 / 24 / 24 bytes per node
(the three arrays of the ABC field in the arithmetic kind): 2.228 -> 2.416 GiB (FP32), 3.953 -> 4.328 GiB (FP64), 2.228
-> 2.603 GiB (mixed), below CUDA Fortran (2.539, 4.451, 2.726 GiB).

**Restart.** The files record bits 9, 11 and 24 and the scalars 56-61; no new bit (bit 24 keeps its meaning: the
numerical revision of 2026-12-18 of the C++ high-order kernel, whose code did not change). On NVIDIA (`cuda_cpp` with
either host, HIP for NVIDIA) a restart prints, before the line of the high order, `WARNING: restart: MULTIHIT with the
high-order D3Q27 kernel in the C++ backends on NVIDIA GPUs (EXPERIMENTAL) has restart tests only for one-component
Taylor-Green runs with the ABC forcing on A30 GPUs within one node, in single precision and with 8-byte arithmetic ...:
split runs, odd checkpoints, changes of the process grid, of the host compiler and of the layout of the shared buffer`
([`RESTART.md`](RESTART.md), admission limits). On AMD (`hip_cpp`) the line `MULTIHIT has no restart test` stays until
`lumi_homh`. CUDA Fortran with `HIGHORDER` + `MULTIHIT` no longer prints that line since the same date, in the extent
its first phase qualified (one component, no obstacles; A30, one node, PRC 4, 8, 8/4).

**Not qualified.** AMD GPUs (pending `lumi_homh`); more than one node; other GPUs and toolchains; two components,
obstacles, walls, open faces, `BOUNCE_BACK`, `SMAGORINSKI`, `STRPRC 2`, FP16 (refused at build time as before).

## Limitations

- Only the configuration of the [Scope](#scope) is supported. With 8-byte
  arithmetic the kernel S needs 80,000 B of shared memory per block, more than
  the 64 KiB of LDS of an AMD MI250X workgroup: there the compute tile Tp is
  the default and S is refused at start-up (EXPERIMENTAL, [Precisions and
  compute geometries](#precisions-and-compute-geometries-experimental)).
- The `cuda_cpp` build needs neither OpenACC nor CUDA Fortran; it needs the
  CUDA toolkit of the backend (`nvcc` and its static runtime) and an NVIDIA
  driver that supports it. The host compilers verified are nvfortran 24.3 (with
  its HPC-X Open MPI) and gfortran 12.2.1 (with an Open MPI 4.1.6 built by it),
  on the A30 nodes of Medooza.
- The OpenACC exchange of the moments was retired from the `cuda_cpp` build in
  step 3; it stays in the default build. The other halo exchanges and the
  synchronizations around the fused kernel and `MPI_Waitall` are unchanged.
- Solid nodes are refused at start-up: the fused kernel reads `forces` only
  at nodes that are not fluid, and in this configuration nothing computes it
  (the device field is zero).
- The halo exchange has been tested on one node (up to four ranks) and on two
  nodes, with NVHPC 24.3 and its HPC-X Open MPI and with gfortran 12.2.1 and
  the Open MPI 4.1.6 built by it (two nodes: 8 ranks, `2x2x2` and `1x1x8`,
  halo and fields probes, restart; job 1371916), on A30 GPUs only. On two
  nodes the eight ranks ran on eight distinct GPUs, but two of them (GPUs 0
  and 1 of the second node) also held 22.4 GB each of two idle processes of
  other users; the runs with four ranks, two per node, used only free GPUs.
  The two-node timings are therefore indicative, and the benchmark was not
  repeated under clean conditions.
  With `hip_cpp` the exchange was also verified on the MI250X GCDs of LUMI-G
  (Cray MPICH 8.1.32, GNU Fortran 14.3.0): 8 ranks on one node and 16 ranks
  on two nodes ([Verification on AMD](#verification-on-amd-2026-12-15-lumi-g)).
