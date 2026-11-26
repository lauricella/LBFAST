# Phase Field at Walls and Phase-Mass Correction

This document describes how LBFAST treats the conservative Allen-Cahn phase field `phi` at the
walls of the domain and at internal obstacles (`INTERNAL_OBSTACLES` with `TWOCOMPONENT`), how the
total amount of `phi` can be corrected with a Lagrange multiplier (`llagrange`), what has been
verified, and where the method is not qualified. The design follows ASTER-LB, the group's other
lattice Boltzmann code (main `b100bd63`, `v0.23.0`): its wetting writer, its planar wall closure
and its phase-mass projection. Section 8 lists the ASTER-LB sources.

`wettab_r` is the contact angle measured through the `phi = 1` (`rho_r`) phase, as in ASTER-LB.

## 1. Scope

| geometry | wall treatment of `phi` | status |
|---|---|---|
| planar channel: exactly one non-periodic axis, walls on both of its faces (`openbc = 0`), the other two axes periodic | face-wall closure (section 3): wetting ghost of `phi`, closure of the diffusive and sharpening wall flux, CSF normal ghost | qualified (sections 5 and 6) |
| two or three non-periodic axes (`openbc = 0`): boxes with edges and corners | face-wall closure on the wall nodes of a single face; the edge and corner nodes keep the gradient ghost of `v1.1.2` (`PHI_int_boundary_kernel`) without flux closure; start-up warning | measured only (section 7) |
| internal obstacles (`lreadisfluid`, `KARMANN`) | gradient ghost of `v1.1.2`; start-up warning | measured only (section 7) |
| non-periodic faces with `openbc = 1` | zero-gradient copy of `phi` (unchanged) | unchanged |

The gradient ghost of `v1.1.2` never reached the face walls in `v1.1.2` (section 2); with the
solid halo it now acts on the edge and corner nodes of boxes with two or three non-periodic axes.
The phase-mass
correction (section 4) is an explicit option (`llagrange = .true.`, default `.false.`) and acts in
every geometry.

## 2. Wall geometry

With `INTERNAL_OBSTACLES` the first and last global planes of every non-periodic axis are solid
(`isfluid = 0`). The halo layers beyond a non-periodic face are filled by no exchange. Beyond a
wall face (`openbc = 0`) they are marked solid at start-up, tangential halo columns included
(ASTER-LB `mark_exterior_solid`), in every `INTERNAL_OBSTACLES` build (also single-component).
In `v1.1.2` they kept `isfluid = 1`, so a face node saw opposite fluid links, its wall normal
cancelled and the contact-angle ghost was never written on the faces. Open faces (`openbc = 1`)
keep the fluid halo of `v1.1.2`: their face-plane nodes keep a degenerate normal and the
zero-gradient copy of `phi`.

In two-component builds, at start-up every solid node with a non-solid neighbour is checked with the normal and donor
rules of the ghost kernel (ASTER-LB `solid_geometry_m`): normal `n_w = -sum s_l c_l` over the
non-solid neighbours (`s_l = 1, 1/2, 1/3` for squared link lengths 1, 2, 3), degenerate below
`1e-14`, and a donor among the fluid neighbours. Rank 0 prints

    wall geometry: face nodes N (degenerate D, no donor E); other boundary solid nodes M (...)
      other boundary solid nodes: edges and corners Me, other face-plane nodes Mf, obstacle nodes Mo; open-face nodes Mopen

A face-wall node (on exactly one wall face, its inward neighbour fluid) with a degenerate normal
or no donor stops the run (`doerror`); on the other nodes it is reported only, and the nodes of
open faces (`openbc = 1`) are counted apart. A missing donor cannot occur while `isfluid` takes
only the values 0 and +-1; the count guards against other values read from `isfluid.raw`.

## 3. Face-wall closure

The closure acts on every face-wall node of the walls with `openbc = 0`, i.e. on the wall nodes
that belong to exactly one wall face and whose inward neighbour is fluid; it is qualified in the
planar channel (section 1). For a face-wall node `w` of face `f` (axis `a`, side `s = -1` on the rear face and `+1` on the
front face, wall normal `n_w = s e_a` pointing from the fluid into the solid) the donor is the
inward neighbour `d = w - s e_a`, and `b`, `c` are the tangential axes. In every half step:

1. phase-mass correction, if due (section 4), and the `phi` halo;
2. **phi ghost** (`face_wall_phi_ghost_kernel`), then the `phi` halo:
   - at 90 degrees, the exact donor copy `phi(w) = phi(d)`;
   - otherwise the characteristic law of ASTER-LB's wetting writer with a one-node offset: for a
     planar interface `phi = f(s - z cot(theta))`, `phi(s, z - 1) = phi(s + cot(theta), z)`, so
     the ghost is the donor-plane value at `d + cot(theta) t`, interpolated bilinearly on the
     donor plane;
   - `t` is the direction of the tangential gradient at `d` from a neutral D3Q27 predictor (every
     non-fluid sample replaced by `phi(d)`); a tangential gradient below `100 tiny` gives the
     donor copy;
   - a non-fluid interpolation corner (next to an obstacle on the wall) is dropped and the fluid
     weights renormalised; an empty support, or an offset beyond the one-node halo, increments a
     device counter, and a nonzero counter stops the run (`doerror`, MPI_Abort);
   - no weight `4 phi (1 - phi)` and no clamp (ASTER-LB: both bias the angle);
3. `compute_norm` (unit normal, `|grad phi|`, `theta = phi (1 - phi) n`, Laplacian);
4. **n and theta ghosts** (`face_wall_aux_ghost_kernel`), then the auxfields halo:
   - sharpening flux: tangential components copied from `d`, normal component
     `theta_a(w) = -theta_a(d) + s (2 tau_diff/sharp_c) (phi(w) - phi(d))`. Per node, the
     wall-phi terms of `tau_diff lap(phi)` cancel those of `-sharp_c div(theta)`: the wall-link
     terms of the diffusive and sharpening flux do not depend on the wall value of `phi` (the
     counterpart of ASTER-LB's property WR3). The wall `phi` still enters the update through `n`
     and `theta` at the fluid nodes and through the advection gradient. What
     remains on the first fluid plane is a lateral exchange among its nodes, which sums to zero
     when the tangential axes are periodic; so the global diffusive and sharpening wall flux
     vanishes in the planar channel (it is not a zero flux per column);
   - CSF interface normal: `n(w) = 2 n_face - n(d)`, `n_face = sin(theta) t + cos(theta) n_w`,
     `t` the tangential direction of `n(d)`; `n(d)` is copied when its tangential part is below
     `100 eps`;
5. boundary conditions of `bcs_mesoscopic_phifields` (the gradient ghost on obstacles, edges and
   corners; it skips the face-wall nodes), `div theta`, CSF force, moments, fused kernel, phase update, `phi` halo.

No stencil reads a face-wall value older than the field it acts on, so the face-wall ghosts carry
no state between steps.

Provenance. The `phi` law is the wetting writer of ASTER-LB's regularized-wall stage (WR);
the theta closure, the exact copy at 90 degrees and the CSF tangent tolerance come from ASTER-LB's
planar half-way path, moved by one plane, because LBFAST's Laplacian and divergence are D3Q27
stencils and not face fluxes. ASTER-LB's stage WR instead drops every finite-difference face to a
solid cell; that route would close the flux exactly on edges, corners and obstacles too, at the
cost of changing the hot stencils (decision O7 of the plan, left for a follow-up).

Admission (start-up, `doerror`), wherever the closure acts (every box whose non-periodic faces
are walls, also with two or three non-periodic axes): `0 < wettab_r < 180` and
`|cot(wettab_r)| < 1`, i.e. `45 < wettab_r < 135` (the characteristic donor must stay within the
one-node halo); the neutral copy is used for `|wettab_r - 90| <= 1e-6`.

## 4. Phase-mass correction (`llagrange`)

The correction follows ASTER-LB's phase-mass projection (its D3Q19 phase path):

- target `M_target`: the real64 sum of `phi` over the fluid nodes of the actual initial field,
  taken once before the time loop, after `lreadinit` if used (plus, with `BCPHIFLUX`, the inflow
  through the non-periodic faces). A restart from a file that does not carry the target adopts
  the mass of the loaded field and says so;
- every `lagrange_every` steps, at the start of the step, before any stencil reads `phi`: real64
  sums `M = sum phi` and `S = sum w`, `w = max(0, phi (1 - phi))`, over the fluid nodes;
  `lambda = (M_target - M)/S`; with `llagrange`, `phi <- phi + lambda w` on every fluid node and a
  `phi` halo exchange. It acts at every contact angle;
- for a tanh profile `dphi/dd = (4/W) phi (1 - phi)`, so to first order in `lambda` the
  correction translates the interface by `lambda W/4` along its normal (the second-order term
  changes the shape);
- stops: a correction before the target exists, and `S <= tiny`.

ASTER-LB does not correct its finite-difference phase field: there every term of the update,
the advection included, is a flux through shared faces, so the total is conserved by
construction. LBFAST's advection `-u . grad(phi)` is not in flux form, so the total drifts also
with closed walls (section 6); this is why the multiplier is kept, as an explicit option. A flux
form of the advection is a separate, later item.

`phase_mass.dat` (rank 0) has one row at step 0 and every `lagrange_every` steps, also with the
correction off:

| column | content |
|---|---|
| 1 | step |
| 2, 3 | `M1 = rho_r sum(phi)`, `M2 = rho_b sum(1 - phi)` on the fluid nodes, before the correction |
| 4, 5 | relative deviation of `M1`, `M2` from the target, before the correction |
| 6, 7 | the same after the correction |
| 8 | 1 if the correction was applied at this step, else 0 |
| 9 | `lambda`; with the correction off, the multiplier that would be applied (the drift measure) |
| 10, 11 | minimum and maximum of `phi` over the fluid nodes, before the correction |

## 5. Admission limits

- The face-wall closure acts on the faces with `openbc = 0`; there `45 < wettab_r < 135` is
  required (start-up stop otherwise), also in boxes with two or three non-periodic axes. Faces
  with `openbc = 1` keep the zero-gradient copy, and the correction then also compensates the
  outflow.
- z walls follow ASTER-LB, which has z walls only; x and y walls of a planar channel use the same
  code with the axes exchanged (`twopoiseuille.inp` is an x channel).
- Not qualified (start-up warning): boxes with two or three non-periodic axes, where the
  single-face wall nodes get the closure and the edge and corner nodes keep the gradient ghost of
  `v1.1.2` without flux closure; and internal obstacles (gradient ghost). Section 7 gives the
  measured behaviour.
- Multi-rank corrected runs differ from one-rank runs in the last bits (global sums,
  `<= 1.3e-15` measured); runs without correction are bitwise independent of the layout.
- Storage in single precision (`MIXEDPRC`, `STRPRC 4`): the residual after a correction is about
  `5e-10` of the target (measured) instead of `<= 2.5e-16`. `STRPRC 2` is not admitted for the
  correction (not tested; the half-precision ulp near `phi = 1` is about `1e-3`).
- `PRC 4`, `LATTICE 19` and `15`, `REPULSIVE_FLUX` and `BCPHIFLUX` are compiled only. With
  `BCPHIFLUX` the target of a correction at step `n` contains the inflow up to step `n - 1`.
- `DENSRATIO` with `rho_r /= rho_b` and different viscosities have no ASTER-LB reference: the
  `r4` results below are LBFAST-only evidence.
- Restart: `phase_mass.dat` is appended after a comment line that marks the restart, and the
  step counter restarts at 0, so the step values of the appended rows repeat (the global step
  will be restored by the separate restart item, which will also store the target).
- Restart: the target is not yet stored in the restart file (separate restart item); a restart
  adopts the mass of the loaded field and restarts the step counter at 0.
- Pre-existing, unchanged: the initial `phi` of solid nodes without a fluid neighbour (inside
  thick obstacles, wall nodes under an obstacle) is `0/0 = NaN`, and the moments of all obstacle
  nodes become `NaN`; no fluid node reads them, but outputs and dumps show `NaN` on those solid
  nodes.

## 6. Verification and results

All runs on one NVIDIA A30 (two for the layout tests), FP64, D3Q27 high order, `DENSRATIO`,
`CSF`, `ASYNCMPI`, 8x8x8 tiles. The physics deck is ASTER-LB's W1 sessile drop
(`cases/contact_angle_sessile_drop`): `64 x 64 x 48`, x and y periodic, z walls, cap of radius
`22` on the lower wall, `width = 4`, `tau_diff = 0.05` (ASTER-LB's mobility), `sigma = 0.001`,
`visc1 = visc2 = 0.05`, `rho_r = rho_b = 1` (`r1`) or `rho_r = 4`, `visc2 = 0.025` (`r4`). The
angle is measured as ASTER-LB does (`contact_angle_diagnostics_m`): `phi = 0.5` crossings on the
x-z plane through the drop axis, least-squares circle on the levels at least `max(1.5, W/2)`
above the reference plane, `theta = acos(-z_c/R)`. The reference plane is `z_w = 1.5` in node
units, half-way between the wall node `gk = 1` and the first fluid node `gk = 2`; moving it by
half a node changes the angle by about 1.5 degrees, so every result gives `z_w` and the
sensitivity at `z_w = 1.0` and `2.0`.

Checks of the implementation:

| check | result |
|---|---|
| wall flux, `sigma = 0` (u = 0), 1000 steps, relative change of `sum(phi)` | `1.6e-14` at 60, 90 and 120 degrees (the same run without the closure: `1.2e-2`, `2.3e-3`, `5.6e-3`) |
| ghosts against an independent numpy re-implementation (dump after step 1) | `phi`: `<= 3.3e-16`; `n`, `theta`: `<= 8.9e-16`; exact donor copy at 90 degrees; renormalised fallback (obstacle on the wall) `2.2e-16` |
| per-node independence of the diffusive and sharpening wall-link terms from the wall `phi` (fluid `phi` and `theta` held, wall values replaced by random numbers in `[-1, 2]`) | change `<= 2e-15` of the cancelled wall terms with the closure; `80-170 x max|rate|` without it |
| layouts 1x1x1, 2x1x1, 1x1x2 | without correction bitwise identical (wall nodes included); corrected `<= 1.3e-15` |
| serial build, build without `ASYNCMPI`, repeated run | bitwise identical |
| residual after a correction (column 6) | `<= 2.5e-16` (`STRPRC 8`); `5.4e-10` (`STRPRC 4`) |
| `POISEUILLE`, `LAPLACE` against `v1.1.2` | bitwise identical |
| `TWOPOISEUILLE`, `llagrange = .false.`, against `v1.1.2` | round-off only (`phi` `2.2e-16` on the wall planes, moments `<= 8.7e-18`): the bulk `phi` next to the walls is `1 - 2.2e-16`, which `v1.1.2` rounded to `1` on the wall nodes; benchmark profile unchanged |
| throughput, `128 x 128 x 64` | `0.952` of the build without the closure |
| stops (angle guards, wall geometry, zero weight, ghost counter) | exit status 6, serial and MPI |

Contact angle on the W1 deck (L3 = this version; ASTER-LB WR5: FD 60.264 / 89.976 / 119.985,
D3Q19 60.209 / 89.992 / 120.012 after 2000 steps):

| wettab_r | correction | theta at 2000 steps, z_w = 1.5 (1.0 / 2.0) | theta at 20000 steps, z_w = 1.5 (1.0 / 2.0) | spread of the last five samples | max abs u |
|---|---|---|---|---|---|
| 60 | off | 60.314 (61.902 / 58.795) | 61.421 (62.973 / 59.885) | 0.0017 | 5.7e-5 |
| 60 | every 100 | 60.318 (61.906 / 58.799) | 61.436 (62.986 / 59.904) | 0.0017 | 5.7e-5 |
| 90 | off | 89.990 (91.294 / 88.688) | 90.054 (91.357 / 88.751) | 0.0003 | 4.1e-6 |
| 90 | every 100 | 89.990 (91.294 / 88.688) | 90.054 (91.357 / 88.751) | 0.0003 | 4.1e-6 |
| 120 | off | 120.002 (121.513 / 118.509) | 119.999 (121.509 / 118.506) | 0.0001 | 2.5e-5 |
| 120 | every 100 | 120.003 (121.513 / 118.510) | 120.001 (121.511 / 118.508) | 0.0000 | 2.5e-5 |

After 2000 steps the angles agree with ASTER-LB within 0.05 degrees at the same reference plane.
At 60 degrees the cap keeps relaxing and reaches 61.4 degrees after 20000 steps, with or without
the correction; the zmin probes (levels from 0.5 W to 2 W above the wall) agree within 0.07
degrees, so the deviation is not confined to the contact-line region. With `rho_r = 4` the final
angles are 61.33, 89.996 and 120.03 degrees. A hemisphere of radius 16 with `sigma = 0.01`
relaxes in 40000 steps to 60.30 and 120.41 degrees (wettab_r 60 and 120).

Mass drift with the correction off (20000 steps; column 4 of `phase_mass.dat`, per 1000 steps):

| deck | `r1` | `r4` |
|---|---|---|
| 60 degrees | `-3.3e-4` | `-1.5e-4` |
| 90 degrees | `-1.6e-6` | `-4e-8` |
| 120 degrees | `+1.4e-5` | `+4.9e-6` |
| free drop, no wall contact | `+5.0e-7` | |
| 60 / 90 / 120 degrees without the closure (previous wall treatment) | `-1.6e-3` / `-1.9e-3` / `-3.0e-3` | |

With the closure, this drift equals, within about 1 % at late times, the sum over the fluid nodes
of the advection term `-u . grad(phi)` computed from the output fields: it is the
non-conservative advection, not a wall flux. Without the closure the observed rate is about ten
times the advection term. Without correction, the multiplier that would restore the mass after
20000 steps (column 9) is `3.1e-2` at 60 degrees, i.e. an interface displacement `lambda W/4` of
0.03 node. With the correction every 100 steps, each correction applies `|lambda| <= 1.6e-4` on
the static caps (`<= 5.1e-3` on the faster dynamic deck); it changes the final angle by at most
0.015 degrees, the interface width by less than `1e-5` relative and the maximum velocity by less
than 0.2 %, and every 10 steps instead of 100 gives the same angle within `1e-4` degrees.

## 7. Measured limits outside the qualified scope

Box with x and z walls (y periodic), drop of radius 16 in the edge, `wettab_r = 60`; angles on
the y-z plane `gi = 9` (z wall) and on the x-y plane `gk = 9` (x wall), `z_w = 1.5`:

| case | `sum(phi)` change in 1000 steps, `sigma = 0` | drift per 1000 steps, correction off |
|---|---|---|
| this version: closure on the single-face wall nodes, gradient ghost on the 256 edge nodes | `3.4e-4` | `-4.6e-4` |
| earlier reading (commit `a53df68`): closure not applied, gradient ghost on every wall | `8.6e-2` | `+1.35e-2` |

Internal obstacle: a floating `20 x 20 x 8` block in the W1 box, drop of radius 8 on its top
face, `wettab_r = 60`: with `sigma = 0` the total changes by `3.5e-2` in 1000 steps; with the
drop, by `+3.3e-2` per 1000 steps with the correction off; with the correction every 100 steps
the multiplier is `|lambda| <= 1.6e-2`.

These geometries are not qualified: the gradient ghost of `v1.1.2` on edges, corners and
obstacles has no flux closure and a two-step lag. Applied to every wall of the edge box it leaks
250 times more than with the closure on the single-face wall nodes. A follow-up item would port ASTER-LB's solid-aware face fluxes (closure on every
geometry) or its embedded wetting machinery for obstacles.

## 8. ASTER-LB sources

ASTER-LB `b100bd63` (`v0.23.0`):
- wetting writer (characteristic ghost, predictor, fallback, fail-closed counter):
  `src/phase_wetting_m.F90:409-457, 1040-1178`; reach guard `src/wall_wetting_m.F90:52-67`;
- halo beyond the wall marked solid: `src/wall_wetting_m.F90:44-105`; degenerate normal and
  donor checks: `src/solid_geometry_m.F90:185-219`;
- planar sharpening ghost, neutral copy at 90 degrees, CSF normal ghost:
  `src/phase_wetting_m.F90:33-36, 123-128, 1351-1632`, `src/capillary_m.F90:224-253`;
- phase-mass projection: `src/phase_kernels_m.F90:398-477`, `src/phase_state_m.F90:69-170`,
  `src/phase_mass_projection_site.inc`;
- W1 deck and angle fit: `cases/contact_angle_sessile_drop/`,
  `src/contact_angle_diagnostics_m.F90:208-449`; regularized-wall results (WR3, WR5):
  `docs/models/PHASE_WETTING_REGULARIZED_WALLS.md`.
