# C++ CUDA backend: fused kernel and halo exchange of the moments

## Purpose

LBFAST runs on NVIDIA GPUs through CUDA Fortran kernels and OpenACC
directives. To reach AMD (HIP) and Intel (OpenCL) GPUs, the plan is to keep
the Fortran code as the host, which runs the time loop, the MPI exchanges and
the output, and to move the GPU kernels into C++ backends behind a common C
interface, as OpenMM does with its CUDA, HIP and OpenCL platforms.

This document describes the first two steps, for one configuration, D3Q19 in
single precision, selected with a build option:

1. the second-order fused collide-and-stream kernel `fused_LB_kernel` of
   `lb_cuda_fused_module.f90`, ported to CUDA C++;
2. the halo exchange of the moments: the backend owns the exchange buffers and
   does the packing, unpacking and periodic copies, while Fortran keeps the
   decomposition and the MPI communication
   ([Halo exchange of the moments](#halo-exchange-of-the-moments)).

The default build still uses CUDA Fortran and is unchanged.

## Scope

| Item | C++ backend (`LBFAST_BACKEND=cuda_cpp`) |
|---|---|
| Lattice | `LATTICE 19` |
| Precision | `PRC 4` without `MIXEDPRC` (storage and arithmetic in single precision) |
| Flow | one component without internal obstacles, that is with `FUSED_MOMENTS` (`noTWOCOMPONENT`, `noDENSRATIO`, `noINTERNAL_OBSTACLES`, no `MULTIHIT`) |
| Other macros | no `BOUNCE_BACK`, no `SMAGORINSKI` |
| Tiles | `GPUTILEX = GPUTILEY = GPUTILEZ = 8` |
| Domain | fully periodic (`pbc_x = pbc_y = pbc_z = 1`) |
| Ported | `fused_LB_kernel` and its setup (dynamic shared memory, carveout); the halo exchange of the moments (`hfields`): buffers, packing, unpacking, periodic copies |
| Not ported | every other kernel, the OpenACC data region (the moments stay in it), the other halo exchanges (not used in this configuration, except that of `isfluid`, done on the host) and the output |

The build stops for any other configuration (see [Building](#building)), and a
run that is not fully periodic stops at start-up with a message.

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

It also defines `LBFAST_CUDA_CPP` for every Fortran and CUDA source. The
executable is linked by `nvfortran -cuda`, which provides the CUDA runtime,
and CMake is told not to add a second copy (`CMAKE_CUDA_RUNTIME_LIBRARY
None`). `nvcc` must be at least as old as the CUDA runtime that `nvfortran`
links: with NVHPC 24.3 both are CUDA 12.3 on the A30 nodes. At start-up rank 0
prints the two versions, and the run stops if the backend was compiled with a
newer CUDA than the runtime.

`LBFAST_NVTX=1` (`make`) or `-DLBFAST_NVTX=ON` (CMake) adds NVTX ranges to
the host functions of the halo exchange of the backend, for Nsight Systems.
It is off by default: the ranges use the header-only NVTX 3 of the CUDA
toolkit (and `libdl`), and nothing in the common C interface depends on it.

Configurations outside the [Scope](#scope) stop the build with a message from
`backends/lbfast_backend_check.h`, which is included both by the CUDA source
and by `lb_cuda_driver_module.f90`. For example, with the default `defines.h`
(two components, high-order D3Q27, double precision):

```text
#error "LBFAST_BACKEND=cuda_cpp supports only LATTICE 19 (D3Q19) so far; build this
configuration with LBFAST_BACKEND=cuda_fortran (the default)."
```

The other messages cover double and mixed precision, two-component flows and
internal obstacles, `BOUNCE_BACK` and `SMAGORINSKI`, and tiles other than
`8 x 8 x 8`. An unknown value of the option stops `make` and the CMake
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
| `backend_interface_module.f90` | `bind(C)` interfaces of all the C functions (an empty module without `cuda_cpp`) |
| `lb_cuda_driver_module.f90` | The call in `fused_LB_cuda`, the probe |
| `backend_halo_module.f90` | Halo exchange of the moments: path selection, MPI on the backend buffers, diagnostics (an empty module without `cuda_cpp`) |

**Calls from Fortran.** `fused_LB_cuda` keeps its structure: it waits for the
OpenACC queues and synchronizes the device, sets up the kernel at the first
call, launches, checks the launch status, synchronizes and checks again. With
`LBFAST_CUDA_CPP` the setup and the launch call the C functions
`lbfast_fused_lb_setup` and `lbfast_fused_lb_launch` through `bind(C)`
interfaces. The arrays (`isfluid`, `hfields_in`, `hfields_out`, `forces`) are
passed inside `!$acc host_data use_device`, so C receives the device
addresses of the arrays of the OpenACC data region, in their Fortran layout,
and nothing is copied through the host. The corresponding dummies are
assumed-type (`type(*), dimension(*)`): inside `host_data` the actual
arguments carry the `device` attribute of CUDA Fortran, which a typed dummy
would refuse. Scalars (`omega`, `fx`, `fy`, `fz`, sizes, launch
configuration) are passed by value. The kernel is launched on the default
stream of CUDA Fortran (`cudaforGetDefaultStream`), and the launcher returns
the status of `cudaGetLastError`. At its first call the launcher also checks
that the four arrays are device memory of the current GPU.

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
same order, with the same parentheses. After a change of the lattice
definitions or of the generator, run it from the repository root; the
regenerated files must be committed together:

```bash
python3 gen_fused2_stages.py
git diff --stat fused2_stages.h fusedh_stages.h backends/common/fused2_stages_c.h
```

## Interface probe

With the environment variable `LBFAST_CUDA_CPP_PROBE=1`, a `cuda_cpp`
executable checks the interface before the time loop, on every rank, at eight
nodes of its subdomain (interior, face, edge and corner nodes of the halo
included), with sentinel values:

1. inside `host_data use_device` the four arrays reach C as device memory of
   the rank's GPU, at addresses different from the host copies;
2. the values read on the GPU by a kernel of the backend, with the index
   functions of the fused kernel, at all components of the eight nodes of
   `hfields_flip`, `hfields_flop`, `forces` and `isfluid`, equal bit for bit
   the host copies indexed in Fortran;
3. distinct sentinels written by the backend into `hfields_flop`, `forces`
   and `isfluid` on the GPU leave the host copies unchanged, appear at the
   same Fortran indices after `!$acc update host`, and nowhere else (the whole
   arrays are compared);
4. the original values are written back on the GPU and read back, and the host
   copies of `forces` and `isfluid` are restored;
5. at its first call, the launcher of the fused kernel receives the
   addresses of point 1.

Each rank prints its counts and `PASS` or `FAIL`; a failure stops the run.
The state of the run is unchanged: the moments after two steps of runs with
and without the probe are identical bit for bit, on one rank and on two.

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
  LBFAST_NVCC_FLAGS="-std=c++17 -cuda" \
  LBFAST_NVCC_RELEASE_GPU_OPTS="-gpu=cc80,lineinfo,ptxinfo,maxregcount:64"
```

It must give the bits of the default CUDA Fortran build, with fused
multiply-add on in both. Replace `80` by the compute capability of the GPU.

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

The builds of job 1371590 are made with the commands above; jobs 1371572 and
1371573 obtained the same flags by editing a copy of `lbfast_build.mk` and of
the `Makefile` rule. Not covered: these builds on two ranks with `nvc++`, with
a body force with `nvc++`, runs longer than 10 steps, other lattices or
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
options ([`RESTART.md`](RESTART.md), section 2).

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
| the OpenACC data region that holds the moments | nothing else: it borrows the device address of the moments at each call |

The integrator keeps its calls `exchange_hfields_sendrecv`,
`exchange_hfields_intpbc` and `exchange_hfields_wait` at the same places;
with `cuda_cpp` these names refer, through use renaming, to the routines of
`backend_halo_module.f90`. Before the first exchange, `halo_hfields_setup`
builds the descriptor of the exchange from the tables of `setup_mpi` and the
backend checks it: the send boxes must be the interior layer and the receive boxes
the first halo layer of their direction (against its own table of the 26
directions), the segments must not overlap, every direction must be
exchanged or copied (fully periodic domain). The buffers keep the layout and
the offsets of the OpenACC buffers of `mpi_module.f90`, so the MPI datatypes,
tags and partners are those of the OpenACC exchange.

### Sequence and synchronization

One exchange, as the backend path runs it (the same in the three calls of
every time step and before the time loop):

| Call | Fortran | Backend | Returns when |
|---|---|---|---|
| `exchange_hfields_sendrecv` | `host_data use_device` of the moments | `lbfast_halo_pack`: one packing kernel per send direction, enqueued | |
| | | `lbfast_halo_send_ready`: waits for the stream | the send buffer is complete |
| | `MPI_Isend`, `MPI_Irecv` for l = 1..26 on the segment addresses | | the requests are posted |
| `exchange_hfields_intpbc` | | `lbfast_halo_periodic`: one copy kernel per periodic direction, then `lbfast_halo_synchronize` | the copies are complete |
| `exchange_hfields_wait` | `MPI_Waitall` | | the messages have arrived |
| | | `lbfast_halo_unpack`: one kernel per receive direction, then `lbfast_halo_synchronize` | the halo is complete |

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

**OpenACC and CUDA.** The backend orders its work only within its own stream
(the default stream of CUDA Fortran, `cudaforGetDefaultStream`, on which the
fused kernel is launched); it does not wait for any other stream or OpenACC
queue, and nothing else waits for it. The synchronous OpenACC queue of NVHPC
24.3 uses another CUDA stream (stream 2, printed by the halo probe). The
ordering between them therefore rests on host waits on both sides, as the
contract of `backends/lbfast_backend.h` states:

- **Before the backend reads or writes the moments**, the work that wrote them
  is complete. They are written only by the fused kernel (`fused_LB_cuda`
  waits for the device after the launch) and by synchronous OpenACC constructs
  (the code has no `async` clause), so no work on them is pending when the
  integrator calls the exchange.
- **Before anything else reads the halo or the interior again, or MPI reads
  the send buffer**, the backend work is complete: every routine of
  `backend_halo_module.f90` returns only after `lbfast_halo_send_ready` or
  `lbfast_halo_synchronize`, as the synchronous OpenACC regions of the other
  path do.

Correctness depends neither on the stream that the OpenACC queue uses nor on
the implicit synchronization of the legacy default stream of CUDA: by
construction a non-blocking stream given to the backend would work the same
(not exercised). Running on the
stream of the fused kernel only prepares the removal of some waits
(optimization 2 below). The waits that are redundant today (the `!$acc wait`
around `MPI_Waitall`, the synchronization at the entry of `fused_LB_cuda`) are
kept.

### Buffers, pointers and MPI

- **Ownership.** The backend allocates the two buffers (`cudaMalloc`), zeroes
  them, and frees them; Fortran never reads or writes them. The moments are
  owned by the OpenACC data region of the integrator and only borrowed: their
  device addresses reach the backend through `host_data use_device` at every
  call, nothing is copied through the host. The backend accepts the two
  addresses of the double buffering and checks at their first use that they
  are device memory of the rank's GPU.
- **Lifetime.** The exchange is created once, inside the data region, after
  `setup_cuda` and before the first exchange, and destroyed after the last
  `MPI_Waitall`, before the end of the data region and before `MPI_Finalize`
  (a second `halo_hfields_setup` stops the run). The buffers are never moved
  or resized. The handle (`calloc`) and the descriptor stay in host memory;
  the two buffers and the counter of the diagnostics are device memory
  (`cudaMalloc`).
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
| `LBFAST_CUDA_CPP_HALOS` | `backend` (default), `openacc` | path of the exchange: the backend, or the OpenACC routines of `mpi_module.f90`, kept in the `cuda_cpp` build to compare the two paths in the same executable |
| `LBFAST_CUDA_CPP_HALO_PROBE` | `0` (default), `1` | before the time loop, on both buffers and both paths: the interior gets values that encode the component and the global node, the halo tiles a sentinel; after one exchange every node is checked on the host (interior unchanged, every node of the first halo layer equal to its periodic image, corners included, deeper halo tiles unchanged) and the two paths must agree; the state of the run is then restored |
| `LBFAST_CUDA_CPP_HALO_POISON` | `none` (default), `before`, `after`, `both` | `before`: before every exchange the first halo layer (and the receive buffer) is filled with a NaN pattern, and after it no component may still hold it (completeness); `after`: after every exchange the corners of the first halo layer, the halo-tile nodes beyond it and the buffers are filled with NaN, so that any read of them would change the results (regions not to be read) |
| `LBFAST_CUDA_CPP_HALO_ORDER` | `normal` (default), `serial` | the periodic copies run after `MPI_Waitall` instead of before: a control run for the overlap measure |

The values are read once, on every rank, and must be the same on all of them
(the paths and the diagnostics contain collective operations): a difference,
or an unknown value, stops the run at start-up with a message. Without the
diagnostic variables the routines do no work beyond a few logical tests per
call.

### Verification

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
headers. To be verified on LUMI-G: the CCE Fortran counterpart of `host_data
use_device` with `type(*)` dummies, the HIP stream of the CCE OpenACC queue
(the host waits make the design independent of it), and Cray MPICH with
`MPICH_GPU_SUPPORT_ENABLED=1` on `hipMalloc` buffers.

OpenCL needs more: a `cl_mem` is a handle without an address that MPI can
use, so the buffers need the Intel unified shared memory extension (and an
MPI that accepts those allocations) or host staging
(`lbfast_halo_buffer_location` = 2, two more copies per exchange); there is
no OpenACC for Intel GPUs in this toolchain, so the moments cannot come from
OpenACC `host_data` and the backend must own them first; the kernels must
become OpenCL C (no C++ in the kernels, address-space qualifiers, built at run
time); in-order command queues and `clFinish` take the place of the stream and
its waits.

### Possible optimizations, not implemented

1. One launch per operation instead of one per direction (up to 26 launches
   per call today).
2. Removal of the synchronizations that are redundant (the waits after the
   periodic copies and after the unpacking, if the fused kernel is ordered
   after them on the same stream; the `!$acc wait` around `MPI_Waitall`).
3. Posting `MPI_Irecv` before the packing.
4. A split of the fused kernel into tiles at the faces of the subdomain and
   interior tiles, so that the interior is computed while the messages travel
   (the only overlap available today is with the periodic copies).
5. No exchange of the directions that a velocity set does not read (for
   D3Q19 the 8 corners, whose values do not reach the results, as the
   poisoning after the exchange shows), after checking every reader of the
   halo, including the moment update of `FUSED_MOMENTS`.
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

## Limitations

- Only the configuration of the [Scope](#scope) is supported. Double
  precision needs 80 KB of shared memory per block with the same tiling,
  more than the 64 KB of an AMD MI250X compute unit.
- The CUDA Fortran kernels stay compiled in the `cuda_cpp` build; only the
  call of `fused_LB_cuda` and the halo exchange of the moments change.
- The OpenACC exchange of the moments stays in the `cuda_cpp` build, selectable
  at run time, for verification; the other kernels, the OpenACC data region,
  the other halo exchanges and the synchronizations are unchanged.
- The halo exchange has been tested on one node (up to four ranks) and on two
  nodes, with NVHPC 24.3 and its HPC-X Open MPI, on A30 GPUs only. On two
  nodes the eight ranks ran on eight distinct GPUs, but two of them (GPUs 0
  and 1 of the second node) also held 22.4 GB each of two idle processes of
  other users; the runs with four ranks, two per node, used only free GPUs.
  The two-node timings are therefore indicative, and the benchmark was not
  repeated under clean conditions.
