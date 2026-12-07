# Budget of the phase update (`PHASE_BUDGET`)

`PHASE_BUDGET` is a development diagnostic of two-component builds. It is off
by default: `defines.h` has no line for it and neither `make` nor CMake sets
it. It measures, in real64, every term of each update of the phase field, so
that a change of the phase mass `S = sum phi` can be attributed to its
causes. It does not correct anything.

## What it measures

The phase update of each half step is

```text
phi^(n+1) = phi^n - u.(n |grad phi|) + tau_diff lap_s - sharp_c divtheta_s
```

with `n`, `|grad phi|`, `lap_s` and `divtheta_s` computed from `phi^n` earlier
in the half step and stored in the storage kind. After the update and its halo
exchange, `phase_budget_kernel` reads (never writes) the fields of the half
step and sums over the fluid nodes (`|isfluid| = 1`):

- the kernel terms, from the stored inputs as the update combines them:
  advection `A_k`, diffusion `D_k = tau_diff lap_s`, sharpening `H_k`;
- the rounding: `E_store`, the rounding of the exact real64 update once to the
  storage kind, and `E_round`, what the arithmetic of the kernel adds; by
  construction `S_out - S_in = A_k + D_k + H_k + E_round + E_store`;
- the exact-operator terms, real64 D3Q27 stencils of the stored `phi^n`, `u`
  and `theta`: `D_ex`, `A_ex`, `sum phi div_h u` and `H_ex`, and the
  differences `A_k - A_ex`, `D_k - D_ex`, `H_k - H_ex`;
- the error of the stored Laplacian against the real64 stencil (sum and
  maximum), and the updates rounded away entirely (`phi^(n+1) = phi^n` although
  the increment is not zero), with the sum of their increments.

In exact arithmetic on a periodic box without solids, diffusion and
sharpening conserve `S`, and the advective form changes it by
`sum phi div_h u` per update (summation by parts of the discrete gradient).
Near solid nodes the closures of the code differ from the plain stencils, so
the exact-operator columns are meaningful only without solids; the kernel
terms and the rounding columns are exact in every case.

## Output

Rank 0 writes `phase_budget.dat` in the working directory: a row at the first
update and then every `LBFAST_PHASE_BUDGET_EVERY` steps (environment variable,
default 1). The sums are reduced over the ranks in real64. Columns:

| Columns | Content |
|---|---|
| 1 | step |
| 2, 3 | `S_in = sum phi^n`, `S_out = sum phi^(n+1)` |
| 4, 5, 6 | `A_k`, `D_k`, `H_k` |
| 7, 8 | `E_round`, `E_store` |
| 9, 10, 11, 12 | `D_ex`, `A_ex`, `sum phi^n div_h u`, `H_ex` |
| 13, 14, 15 | `sum |lap_s - lap64|`, `sum |E_round|`, `sum div_h u` |
| 16, 17 | number of fluid nodes, `sum |phi^(n+1) - phi^n|` |
| 18, 19, 20 | `sum (A_k - A_ex)`, `sum (D_k - D_ex)`, `sum (H_k - H_ex)` |
| 21, 22 | updates rounded away, and the sum of their increments |
| 23, 24, 25 | `max |lap_s - lap64|`, `max |lap_s|`, `max |E_round|` |
| 26 | change of `S` between two updates (0 at the first row) |
| 27 | cumulative `S_out - S_in` |
| 28-46 | cumulative sums of columns 4-22 |

## Enabling it

With `make`, add `#define PHASE_BUDGET` to `defines.h`; with CMake, add
`-DLBFAST_EXTRA_DEFINES=PHASE_BUDGET`. Only two-component builds of the
default backend compile it.

The diagnostic only observes: it reads the phase field and the moments and
writes `phase_budget.dat`, and changes no field, no initial condition and no
step of the run, which is the same byte for byte with and without it (with and
without `lreadinit`). Its file is not reproducible bit for bit from run to run
(the real64 sums are atomic additions, whose order varies: about `1e-14` of
`S0`), while the state of the run is. Until 2026-12 it also set the
second-order moments of an `lreadinit` start to the equilibrium `u_a u_b` of
the velocity read; that initialization is now part of `lreadinit` itself, in
every build (O10-B), and was removed from the diagnostic.

At a restart the diagnostic keeps no state of its own in the restart file: `phase_budget.dat` is
written anew by the continued run, its first row at the step of the restart and its cumulative
columns summed from there, so the rows of the two legs are not one series. The run itself
continues exactly, with the diagnostic on or off (the same restart file continued by a build with
and one without `PHASE_BUDGET` gives the same state, byte for byte).

## Cost

Switched on, it adds one kernel and two reductions over the ranks per half
step, and the file. Switched off it adds no code: the preprocessed sources of
the solver are the same as without the diagnostic except for the line numbers
written in the messages of the CUDA error checks, and the device code is the
same instruction for instruction.

The sums of a half step are accumulated with atomic additions in real64, whose
order varies from run to run: `phase_budget.dat` is not bitwise reproducible
(the state of the run is). Between two identical runs of a `32^3` drop (2000
steps) the columns differed by at most `7e-16` of `S0` in a row and `1.3e-14`
of `S0` in the cumulative change of `S`, far below the terms it measures.
