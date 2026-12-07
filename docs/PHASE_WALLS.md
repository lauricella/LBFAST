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
| planar channel: exactly one non-periodic axis (x, y or z), walls on both of its faces (`openbc = 0`), the other two axes periodic | face-wall closure (section 3): wetting ghost of `phi`, closure of the diffusive and sharpening wall flux, CSF normal ghost | qualified as verified in section 5 (tested at 60, 90 and 120 degrees) |
| two or three non-periodic axes (`openbc = 0`): boxes with edges and corners | face-wall closure on the wall nodes of a single face; the edge and corner nodes keep the gradient ghost of `v1.1.2` (`PHI_int_boundary_kernel`) without flux closure; start-up warning | measured only (section 7) |
| internal obstacles (`lreadisfluid`, `KARMANN`) | gradient ghost of `v1.1.2`; start-up warning | measured only (section 7) |
| non-periodic faces with `openbc = 1` | zero-gradient copy of `phi`; the halo beyond the face is solid, as at a wall face (since O8b, 2026-12) | re-qualified in 2026-12 (O8b): before, the halo stayed fluid and the ghosts next to obstacles read it (never written memory) |

The gradient ghost of `v1.1.2` never reached the face walls in `v1.1.2` (section 2); with the
solid halo it now acts on the edge and corner nodes of boxes with two or three non-periodic axes.
The phase-mass
correction (section 4) is an explicit option (`llagrange = .true.`, default `.false.`) and acts in
every geometry.

The table describes the previous closure of the diffusive and sharpening wall flux. The link
closure (section 3b) replaces it by link fluxes with zero flux on the fluid-solid links, in every
geometry of the table but the open faces. It is the default of two-component runs in a closed
domain (`openbc = 0`) with walls or obstacles; runs with `openbc = 1` keep the previous closure by
default; the input `phase_link_closure` selects either path explicitly. The wetting ghosts of
`phi` and the CSF normal ghost are the same on both paths.

## 2. Wall geometry

With `INTERNAL_OBSTACLES` the first and last global planes of every non-periodic axis are solid
(`isfluid = 0`). The halo layers beyond a non-periodic face are filled by no exchange. They are
marked solid at start-up, tangential halo columns included (ASTER-LB `mark_exterior_solid`), in
every `INTERNAL_OBSTACLES` build (also single-component). In `v1.1.2` they kept `isfluid = 1`, so
a face node saw opposite fluid links, its wall normal cancelled and the contact-angle ghost was
never written on the faces. Until 2026-12 open faces (`openbc = 1`) kept that fluid halo: most of
their face-plane nodes had a degenerate normal, but next to an obstacle the ghost of `phi` took
its donor in the halo, which no routine writes (O8b: the run depended on the content of that
memory). Now the halo of an open face is solid too: the normal of its face-plane nodes points out
of the domain, the ghost comes from an interior donor, and the zero-gradient copy of `phi`
replaces it on the rows the copy covers: every row of the face plane along a periodic transverse
axis, and along a non-periodic transverse axis every row but those on its face planes (the edges
and corners, which keep the ghost). Until 2026-12 the copy also skipped the rows on the transverse
boundaries of periodic axes (`gj = 1, ly`, `gk = 1, lz` on an `x` face), whose nodes kept their
start-up value or the ghost (O8b, B2).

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
4. **n and theta ghosts** (`face_wall_aux_ghost_kernel`; on the link-closure path of section 3b
   `face_wall_n_ghost_kernel`, the n ghost alone), then the auxfields halo:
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

Before the time loop (not at a restart) the gradient ghost of item 5 is written once from the
initial field. The `phi` halo is exchanged before it, because the donor of a solid node can be a
node of the neighbour rank, and again after it, so that the neighbour ranks see the new ghosts.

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

## 3b. Link closure of diffusion and sharpening (`phase_link_closure`)

On the link-closure path the diffusive and sharpening terms of the phase update are written as
D3Q27 link fluxes with zero flux on the fluid-solid links, on every wall geometry: face walls,
edges, corners and internal obstacles; open faces keep the previous closure (below). This is the
conservative closure of ASTER-LB's regularized-wall stage (WR: every face flux to a solid cell is
dropped), on LBFAST's D3Q27 stencils. It makes the diffusion and the sharpening conservative: no
`phi` crosses a solid through these two terms. The advection is not touched and can still make
the total of `phi` drift (below and section 6); the phase-mass correction (section 4) is the
option that removes that drift, globally.

Selection (input `phase_link_closure` of the `fluid` namelist, two-component builds; the path is
resolved once at start-up by `setup_phase_link_closure`, bcs3D):

| `phase_link_closure` | path |
|---|---|
| `-1` (default) | automatic: the link closure when the domain is closed (`openbc = 0`) and at least one fluid node has a non-fluid neighbour (wall faces, edges, corners or obstacles); the previous closure otherwise (`openbc = 1`, or a domain without solids, where the two paths compute the same) |
| `1` | the link closure, in any domain (with `openbc = 1`, on the links to walls and obstacles; open faces below) |
| `0` | the previous closure of sections 2-3 (the ghosts of `v1.1.2` and of the face-wall law), bit for bit the code before the link closure |

Rank 0 prints the path and why it was chosen, for instance

    phase link closure: diffusion and sharpening closed by zero link fluxes at the solids (automatic: closed domain, openbc = 0, with solids)
    phase link closure: off, previous closure of diffusion and sharpening at the solids (automatic: open faces, openbc = 1)

Until `78d8d04` the link closure was a build option (`PHASE_LINK_CLOSURE`, off by default); the
macro no longer exists, and both paths are compiled in every two-component build.

Marked nodes. At start-up `setup_phase_link_closure` (bcs3D) lists the owned fluid nodes
(`|isfluid| = 1`) that have a non-fluid node (`|isfluid| /= 1`) among their 26 D3Q27 neighbours,
with a 26-bit mask of those neighbours. The 26-neighbourhood is the stencil of the phase gradient,
Laplacian and `div theta`, whatever `LATTICE` is; the list does not use the `isfluid = -1` mark of
the LB, which follows the links of the lattice (with `LATTICE 19` or `15` it misses the fluid nodes
whose only solid neighbours are corner or edge diagonals). The list is built after the `isfluid`
halo is complete (neighbouring ranks, periodic images, solid halo beyond the wall faces), so a
node next to a rank boundary gets the same mask on both sides. Rank 0 prints

    phase link closure: N fluid nodes next to a non-fluid node over the D3Q27 links, M of them with isfluid = 1 (not marked by the LB stencil)

(`M = 0` with `LATTICE 27`). The nodes are counted on both paths (the automatic choice uses the
global count); the list is kept on the link-closure path only.

Update. With `m_i = 1` when the neighbour `x + c_i` is a fluid node (of the sub-domain, of a
neighbouring rank's halo or of a periodic image) and `m_i = 0` otherwise, the marked nodes use

    lap phi(x)   = 6 sum_i w_i m_i (phi(x + c_i) - phi(x))
    div theta(x) = 3 sum_i w_i m_i c_i . (theta(x) + theta(x + c_i))

(`phase_link_closure_kernel`, one thread per listed node, launched after
`compute_div_theta_n_kernel`; it replaces `locauxfields` 1-2 of those nodes). Every other fluid
node keeps the stencils of `compute_norm_interface_kernel` and `compute_div_theta_n_kernel`, bit
for bit: with all `m_i = 1` they are the same sums (`sum_i w_i c_i = 0`). Each link term is
antisymmetric in its two end nodes and both ends read the same values (the halos carry the bits of
the owning rank), so the sums of `tau_diff lap(phi)` and of `-sharp_c div(theta)` over the fluid
nodes vanish to round-off, separately: no diffusive or sharpening flux crosses a fluid-solid link,
whatever value the solid node holds.

What is unchanged:
- the advection `-u . (n |grad phi|)`, pointwise, with the gradient and the normal from the
  D3Q27 stencil that reads the wall ghosts of `phi`;
- the contact angle: it acts through the `phi` ghost (face-wall law of section 3, gradient ghost
  of `PHI_int_boundary_kernel` elsewhere), hence through `n`, `|grad phi|` and `theta` at the fluid
  nodes, and through the CSF normal ghost;
- the phase-mass correction (`llagrange`, section 4), which remains the exact global option: the
  advection is still not in flux form, so the total drifts through the advection term only.

What changes besides the two stencils:
- the theta closure ghost of the face walls (section 3, step 4) is not written: no result depends
  on `theta` at a solid node any more. The host launches `face_wall_n_ghost_kernel`, the n part
  of `face_wall_aux_ghost_kernel`, which reads neither `theta` nor `phi`; on the previous-closure
  path it launches `face_wall_aux_ghost_kernel` as before;
- the interface-incompressibility source of the moment kernels (`INTERFACE_INCOMP`,
  `q = (rho_r - rho_b)(tau_diff lap(phi) - sharp_c div(theta))`) reads the same values as the
  phase update, so it stays the density change of the phase update. It vanishes for
  `rho_r = rho_b`;
- without `CSF`, the Jacqmin chemical potential `mu = 4 beta phi (phi - 1)(phi - 1/2) - kapp
  lap(phi)` keeps the Laplacian closed by the wall ghosts: on the link-closure path
  `compute_div_theta_n_kernel` copies it to the separate array `lapmu` before the link closure
  replaces slot 1 of `locauxfields`, and the moment kernels read it from there. `lapmu` covers the
  sub-domain only on the link-closure path (one more field in memory); on the previous-closure
  path it holds one tile and is not used, and the moment kernels read slot 1, as before.

Open faces (`openbc = 1`) keep the previous closure. Their face planes are solid in `isfluid`;
`bcs_mesoscopic_phifields` copies `phi` there from the adjacent fluid plane (zero normal gradient;
the rows on the first and last planes of the other axes are not copied), and `theta`, `n` and
`|grad phi|` are never written there (0). The zero normal gradient justifies a zero diffusive flux
through the plane but not a zero sharpening flux, so the links to the nodes of these planes,
edge lines included (`open_face_plane_node`), are not masked (`m = 1`): they read the same values as
the stencils of the previous closure. A fluid node whose only non-fluid neighbours lie on
open-face planes is not listed and keeps those stencils bit for bit; a node next to both an
open-face plane and a wall or obstacle node is listed, with `m = 1` on the open-face links and
`m = 0` on the others. On a deck with open faces and no other solid nodes the link closure
therefore changes nothing. With `openbc = 1` the automatic choice is the previous closure;
`phase_link_closure = 1` gives the behaviour just described, and rank 0 adds `phase link closure:
open faces keep the previous closure (links to their face planes not masked); K fluid nodes next
to open-face planes only are not listed`. Extending the link closure to open faces is left to a
later decision: in a test with a drop leaving through an outlet, the sharpening flux through the
open plane returned about 1 % of the drop's mass into the domain.

Cost: one small kernel over the listed nodes, nothing on a rank without solids or on the
previous-closure path; the stencils of the other nodes are unchanged. The list is kept in the order of the field storage (tile by tile),
which makes the kernel's reads of neighbouring nodes local; the order does not change any result.
Measured on one A30 in FP64, on a node with no other job (256^3, walls on x and z, drop of radius
64, 7 alternated runs of 200 steps per build), the full step costs +3.02 % with 9.41 % of the fluid
nodes listed (6^3 solid blocks every 16 nodes) and +4.07 % with 14.83 % listed (5^3 blocks every 12
nodes), against the version before the link closure (`f2eade7`; the build without the
link-closure code was within 0.03 % of it); these figures hold for the geometries measured. The
default in closed domains accepts this cost to remove the numerical diffusive and sharpening
flux through the solids.

On the 256^3 wall benchmark in FP64 on one A30 (job 1370773), the measured step-time difference
was 0.006 % with link closure enabled (95 % CI: -0.035 % to +0.048 %) and 0.029 % with the previous
closure in the build without `CSF` (95 % CI: +0.003 % to +0.055 %), relative to the corresponding
builds of `78d8d04`. GPU memory usage matched those builds in the tested configurations.

Restart: the path in use is build bit 15 of the restart file ([`RESTART.md`](RESTART.md)). An
exact restart is refused when the path of the run differs from the path of the file, in both
directions, with

    RESTART NOT EXACT: phase closure path at the solids (1 link closure, 0 previous closure): file 0, this run 1; set phase_link_closure = 0 in the fluid namelist to continue exactly

Files written before the selection at run time (`78d8d04` and earlier) carry the previous
closure, unless their build had the `PHASE_LINK_CLOSURE` macro: a closed-domain run with solids
written by those versions continues exactly with `phase_link_closure = 0`. With
`lrestart_exact = .false.` a switch is accepted as a declared warm start.

## 4. Phase-mass correction (`llagrange`)

`llagrange = .true.` (default `.false.`; `lagrange_every`, default 100) switches on a global
correction at scheduled steps: every `lagrange_every` steps it adds to `phi` the same multiple of
the interface weight on every fluid node, so that the total of `phi` returns to its target. It
does not act where the drift is produced, and with several drops it can move `phi` from one to
another. Between two corrections the total drifts with the advection term (the link closure of
section 3b removes the diffusive and sharpening part at the solids); `phase_mass.dat` reports
that drift before every correction (columns 4 and 5, and `lambda` in column 9). The correction
acts at every contact angle, 90 degrees included.

Recommended configuration for the imposed-volume benchmark with a single drop in a closed domain
(`openbc = 0`, walls or obstacles): the link closure (the default there, `phase_link_closure =
-1` or `1`) with `llagrange = .true.`. The link closure keeps the diffusion and the sharpening
from moving `phi` through the solids, and the correction restores at every scheduled step the
total that the advection has moved.

The correction follows ASTER-LB's phase-mass projection (its D3Q19 phase path):

- target `M_target`: the real64 sum of `phi` over the fluid nodes of the actual initial field,
  taken once before the time loop, after `lreadinit` if used (plus, with `BCPHIFLUX`, the inflow
  through the non-periodic faces). A restart restores the target and the inflow from the restart
  file exactly (scalar records 1 and 2, [`RESTART.md`](RESTART.md)) and prints how far the loaded
  field is from the target; only a restart from a file without target (a `v1.1.2` file, read as a
  declared migration with `lrestart_exact = .false.`) adopts the mass of the loaded field and says
  so;
- every `lagrange_every` steps, at the start of the step, before any stencil reads `phi`: real64
  sums `M = sum phi` and `S = sum w`, `w = max(0, phi (1 - phi))`, over the fluid nodes;
  `lambda = (M_target - M)/S`; with `llagrange`, `phi <- phi + lambda w` on every fluid node and a
  `phi` halo exchange. It acts at every contact angle, 90 degrees included;
- for a tanh profile `dphi/dd = (4/W) phi (1 - phi)`, so to first order in `lambda` the
  correction translates the interface by `lambda W/4` along its normal (the second-order term
  changes the shape);
- stops: `S <= tiny` with the correction on; a correction before the target exists (a guard
  that the order of the calls makes unreachable).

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

## 5. Qualification and admission limits

What is qualified, and exactly what was verified (FP64 unless stated):

| item | verified | not verified or not qualified |
|---|---|---|
| geometry | planar channel with z walls (ASTER-LB's W1 deck, `64 x 64 x 48`) and with x walls and y walls (the same deck rotated); at 60 and 120 degrees the angle after 2000 steps is the same on x, y and z walls to `1e-4` degree, and the wall flux with `sigma = 0` is `1.6e-14` on all three | boxes with two or three non-periodic axes and internal obstacles: measured only (section 7) |
| contact angle | admitted `45 < wettab_r < 135` wherever the closure acts; tested at 60, 90 and 120 degrees (z walls; x and y walls at 60 and 120); 40, 140, 0 and 180 degrees are refused (tested) | other angles inside the range |
| density ratio | `rho_r = rho_b` (ASTER-LB's deck) and `rho_r = 4` (LBFAST only, no ASTER-LB reference) at 60, 90, 120 degrees | |
| precision | `PRC 8`, `STRPRC 8`; `MIXEDPRC` with `STRPRC 4`: one corrected run of 200 steps, residual after a correction `5.4e-10` | `PRC 4`, `LATTICE 19`, `REPULSIVE_FLUX`, `BCPHIFLUX`: compiled only; `LATTICE 15`: not built; `STRPRC 2`: `llagrange = .true.` is refused at start-up (tested), without the correction a run starts (2 steps tested), not qualified |
| ranks and builds | 1 rank, 2 ranks (`1x1x2`, `2x1x1`, one rank per GPU), with and without `ASYNCMPI`, serial build | more than 2 ranks |
| phase-mass correction | face-wall decks, `lreadinit` decks, a restart from a `v1.1.2` file (target adopted), edge and obstacle decks; residual after a correction `<= 4.1e-16` (FP64) | `openbc = 1` and `BCPHIFLUX` with the correction: never run |
| open faces (`openbc = 1`) | halo kept fluid as in `v1.1.2`; a two-component `openbc = 1` deck is bitwise identical to `v1.1.2` | |

Stops (`doerror`, `MPI_Abort`, exit status 6, serial and MPI; the 2-rank cases tested with the
failing condition on one rank only where it is rank-local): angle outside `(0, 180)`; `|cot| >= 1`;
degenerate normal or missing donor on a face-wall node (tested by compiling out the solid halo);
zero interface weight with the correction on; the contract counter of the phi ghost (tested by a
mutation that turns every renormalised fallback into an empty support); `llagrange` with
`STRPRC 2`. The guard "correction before the target is seeded" is unreachable by construction
(the integrator seeds the target before any call) and is not counted as a tested refusal.

Warnings: boxes with two or three non-periodic axes, internal obstacles (both printed in the
tests). The warning for a degenerate normal or a missing donor on a node that is not a face-wall
node was never exercised: no test deck has such nodes.

Other limits:
- Multi-rank corrected runs differ from one-rank runs in the last bits (global sums,
  `<= 1.3e-15` measured); runs without correction are bitwise independent of the layout.
- With `BCPHIFLUX` the target of a correction at step `n` contains the inflow up to step `n - 1`.
- Restart: the target, the BCPHIFLUX inflow, the other `phi` buffer (the obstacle ghosts with
  memory), `wettab_r`, `llagrange` and `lagrange_every` are in the restart file, and the step is
  global, so the correction schedule continues exactly ([`RESTART.md`](RESTART.md));
  `phase_mass.dat` is cut after its rows up to the restart step and continues as in the
  uninterrupted run. Only a `v1.1.2` restart file, read as a declared migration, has no target:
  the mass of the loaded field is adopted.
- Pre-existing, unchanged: the initial `phi` of solid nodes without a fluid neighbour (inside
  thick obstacles, wall nodes under an obstacle) is `0/0 = NaN`, and the moments of all obstacle
  nodes become `NaN`; no fluid node reads them, but outputs and dumps show `NaN` on those solid
  nodes.

## 6. Verification and results

All runs on NVIDIA A30 GPUs, FP64, D3Q27 high order, `DENSRATIO`, `CSF`, `ASYNCMPI`, 8x8x8
tiles. The physics deck is ASTER-LB's W1 sessile drop (`cases/contact_angle_sessile_drop`):
`64 x 64 x 48`, x and y periodic, z walls, cap of radius `22` on the lower wall, `width = 4`,
`tau_diff = 0.05` (ASTER-LB's mobility), `sigma = 0.001`, `visc1 = visc2 = 0.05`,
`rho_r = rho_b = 1` (`r1`) or `rho_r = 4`, `visc2 = 0.025` (`r4`). The angle is measured as
ASTER-LB does (`contact_angle_diagnostics_m`): `phi = 0.5` crossings on the plane through the
drop axis, least-squares circle on the levels at least `max(1.5, W/2)` above the reference plane,
`theta = acos(-z_c/R)`. The reference plane is `z_w = 1.5` in node units, half-way between the
wall node and the first fluid node; moving it by half a node changes the angle by about 1.5
degrees, so every result gives `z_w` and the sensitivity at `z_w = 1.0` and `2.0`.

Checks of the implementation:

| check | result |
|---|---|
| wall flux, `sigma = 0` (u = 0), 1000 steps, relative change of `sum(phi)` | `1.6e-14` at 60, 90 and 120 degrees on z walls and at 60 and 120 degrees on x and y walls (the same run with the previous wall treatment: `1.2e-2`, `2.3e-3`, `5.6e-3`) |
| ghosts against an independent numpy re-implementation (dump after step 1) | `phi`: `<= 3.3e-16`; `n`, `theta`: `<= 8.9e-16`; exact donor copy at 90 degrees; the renormalised fallback on 68 face-wall nodes next to the edges of the edge box and on 18 nodes next to an obstacle on a wall, within `2.2e-16` |
| per-node independence of the diffusive and sharpening wall-link terms from the wall `phi` (fluid `phi` and `theta` held, wall values replaced by random numbers in `[-1, 2]`) | change `<= 2e-15` of the cancelled wall terms with the closure; `27-170 x max|rate|` without it |
| layouts 1x1x1, 2x1x1, 1x1x2 | without correction bitwise identical (wall nodes included); corrected `<= 1.3e-15` |
| serial build, build without `ASYNCMPI`, repeated run | bitwise identical |
| residual after a correction (column 6) | `<= 4.1e-16` (`STRPRC 8`); `5.4e-10` (`STRPRC 4`, one run) |
| `POISEUILLE`, `LAPLACE` against `v1.1.2` | bitwise identical |
| `TWOPOISEUILLE`, `llagrange = .false.`, against `v1.1.2` | bitwise identical up to step 216; the first difference, at step 218 (comparison of the fields after every even number of steps), is `phi` on the first fluid plane next to the x-front wall, by `5.6e-235` on values of `1e-231`. The initial `phi` next to the walls is exactly 1 and 0; when round-off of the update first moves the fluid value next to a wall away from it, `v1.1.2` keeps the initial wall value (it never rewrites the face-wall `phi`, M1) while this version copies the donor (the designed exact copy at 90 degrees). After 500 steps: `phi` `2.2e-16` on the wall planes, moments `<= 8.7e-18`; benchmark profile unchanged |
| `twopoiseuille.inp` as shipped (`llagrange = .true.`, 90 degrees) | now corrected every 100 steps (`|lambda| <= 2.8e-8`): `phi` differs from `v1.1.2` by `8.5e-9`; benchmark profile unchanged |
| two-component deck with `openbc = 1` against `v1.1.2` | bitwise identical (boundary lines of the open faces included) |
| throughput, `128 x 128 x 64` | `0.952` of the build without the closure |
| stops | exit status 6, serial and MPI, 1 and 2 ranks |

Contact angle on the W1 deck (ASTER-LB WR5 after 2000 steps: FD 60.264 / 89.976 / 119.985,
D3Q19 60.209 / 89.992 / 120.012):

| wettab_r | correction | theta at 2000 steps, z_w = 1.5 (1.0 / 2.0) | theta at 20000 steps, z_w = 1.5 (1.0 / 2.0) | spread of the last five samples | max abs u |
|---|---|---|---|---|---|
| 60 | off | 60.314 (61.902 / 58.795) | 61.421 (62.973 / 59.885) | 0.0017 | 5.7e-5 |
| 60 | every 100 | 60.318 (61.906 / 58.799) | 61.436 (62.986 / 59.904) | 0.0017 | 5.7e-5 |
| 90 | off | 89.990 (91.294 / 88.688) | 90.054 (91.357 / 88.751) | 0.0003 | 4.1e-6 |
| 90 | every 100 | 89.990 (91.294 / 88.688) | 90.054 (91.357 / 88.751) | 0.0003 | 4.1e-6 |
| 120 | off | 120.002 (121.513 / 118.509) | 119.999 (121.509 / 118.506) | 0.0001 | 2.5e-5 |
| 120 | every 100 | 120.003 (121.513 / 118.510) | 120.001 (121.511 / 118.508) | 0.0000 | 2.5e-5 |

After 2000 steps the angles agree with ASTER-LB within 0.05 degrees at the same reference plane,
and the x-wall and y-wall channels give the same angles (60.3142, 120.0022). At 60 degrees the
cap keeps relaxing and reaches 61.4 degrees after 20000 steps, with or without the correction;
the zmin probes (levels from 0.5 W to 2 W above the wall) agree within 0.07 degrees, so the
deviation is not confined to the contact-line region. With `rho_r = 4` the final angles are
61.33, 89.996 and 120.03 degrees. A hemisphere of radius 16 with `sigma = 0.01` relaxes in 40000
steps to 60.30 and 120.41 degrees (wettab_r 60 and 120).

Open defect against the declared threshold: with `rho_r = 4` at 60 degrees and the correction
every 100 steps, the fitted cap volume `V_fit` (the cap fitted on one slice) departs from its
initial value by more than `2e-3` on 203 of 801 samples (steps 1950 to 7025; peak `2.195e-3` at
step 3600; final `1.41e-3`). Without the correction the peak is `1.84e-3` (step 2575), while that
run is losing mass. Over all samples `V_fit` of the corrected run equals `V_fit` of the
uncorrected run minus the mass the uncorrected run has lost by then, within `1.4e-4`: the
excursion is the shape transient of the cap, present without any correction, plus the mass the
correction restores. The correction itself keeps the mass to `4e-16` per correction.

Mass drift with the correction off (20000 steps; column 4 of `phase_mass.dat`, per 1000 steps):

| deck | `r1` | `r4` |
|---|---|---|
| 60 degrees | `-3.3e-4` | `-1.5e-4` |
| 90 degrees | `-1.6e-6` | `-4e-8` |
| 120 degrees | `+1.4e-5` | `+4.9e-6` |
| free drop, no wall contact | `+5.0e-7` | |
| 60 / 90 / 120 degrees with the previous wall treatment | `-1.6e-3` / `-1.9e-3` / `-3.0e-3` | |

The per-step budget of the update (the sums over the fluid nodes of the advection
`A = -u . grad(phi)`, the diffusion `D = tau_diff lap(phi)` and the sharpening
`S = -sharp_c div(theta)`, from a read-only test instrumentation) closes against the mass change
of every step to `1.7e-13` in absolute value. On the W1 decks at 60, 90 and 120 degrees the sum of `D + S` over all fluid nodes is at most `1.3e-13` / `3.9e-13` / `6.4e-13` per step (against `D` and `S` terms up to `4.1` / `0.6` / `3.4`), i.e. round-off, and `A` equals the mass change of every step within `7.6e-13`.
The drift is therefore entirely the advection term. Without the correction, the multiplier that
would restore the mass after 20000 steps (column 9) is `3.1e-2` at 60 degrees, an interface
displacement `lambda W/4` of 0.03 node. With the correction every 100 steps, each correction
applies `|lambda| <= 1.6e-4` on the static caps (`<= 5.1e-3` on the faster dynamic deck); it
changes the final angle by at most 0.015 degrees, the interface width by less than `1e-5`
relative and the maximum velocity by less than 0.2 %, and every 10 steps instead of 100 gives
the same angle within `1e-4` degrees.

Comparison with ASTER-LB. ASTER-LB's finite-difference phase path conserves the phase mass by
construction: diffusion, sharpening and advection are all fluxes through shared faces, with zero
flux through the faces of solid cells; its regularized-wall tests report the fluid phase mass
within `4.0e-16` (relative) at rest, `|dM/M| <= 4.8e-13` with moving walls, and a late mass slope of
about `1e-19` per step over 20000 steps. LBFAST takes over ASTER-LB's wall closure (the wall-link
diffusive and sharpening flux sums to zero, the `D + S` line above) and its phase-mass projection,
but its advection is still the non-conservative `-u . grad(phi)`. The flux form of the advection
is a separate item; until it is done, the correction (`llagrange`) compensates the drift.

## 7. Measured limits outside the qualified scope

Edge and vertex boxes. Box `64 x 64 x 48`; edge: x and z walls, y periodic, drop of radius 16
centred on the edge line `(1.5, 32.5, 1.5)`; vertex: walls on all six faces, drop of radius 16
centred on the corner `(1.5, 1.5, 1.5)`; correction off. "Before" is commit `a53df68` (every wall
of these boxes had the gradient ghost), "after" this version (closure on the single-face wall
nodes, gradient ghost on the edge and corner nodes). Drift = relative change of `sum(phi)` per
1000 steps, mean over the run; `D + S` = diffusive and sharpening flux through the fluid-solid
links (pair form), split by the solid node of the link; `A` = advection.

| deck | sigma | drift before | drift after | after: `D + S` face links | after: `D + S` edge and corner links | after: `A` |
|---|---|---|---|---|---|---|
| edge 60 | 0.001 | `+1.80e-02` | `-5.16e-04` | `-3.2e-19` | `+4.92e-06` | `-5.21e-04` |
| edge 60 | 0 | `+5.57e-02` | `+2.53e-04` | `-1.3e-18` | `+2.53e-04` | `+0.00e+00` |
| edge 90 | 0.001 | `-1.03e-02` | `-1.29e-04` | `-2.7e-20` | `-1.06e-04` | `-2.33e-05` |
| edge 90 | 0 | `-1.06e-02` | `-1.09e-04` | `-1.3e-19` | `-1.09e-04` | `+0.00e+00` |
| edge 120 | 0.001 | `-2.70e-02` | `+3.11e-04` | `+2.0e-19` | `-2.83e-04` | `+5.94e-04` |
| edge 120 | 0 | `-6.29e-02` | `-4.94e-04` | `+2.0e-19` | `-4.94e-04` | `+0.00e+00` |
| vertex 60 | 0.001 | `+2.87e-02` | `-5.73e-04` | `-9.0e-19` | `-1.70e-04` | `-4.03e-04` |
| vertex 60 | 0 | `+8.55e-02` | `+7.57e-04` | `-2.5e-18` | `+7.57e-04` | `+0.00e+00` |
| vertex 90 | 0.001 | `-1.58e-02` | `-3.64e-04` | `+8.1e-21` | `-3.18e-04` | `-4.61e-05` |
| vertex 90 | 0 | `-1.60e-02` | `-3.27e-04` | `-1.5e-19` | `-3.27e-04` | `+0.00e+00` |
| vertex 120 | 0.001 | `-3.88e-02` | `-4.56e-05` | `-8.3e-19` | `-8.04e-04` | `+7.58e-04` |
| vertex 120 | 0 | `-9.18e-02` | `-1.48e-03` | `+3.9e-18` | `-1.48e-03` | `+0.00e+00` |

With the closure, the face-wall links carry no net diffusive and sharpening flux (round-off),
and the whole wall loss goes through the edge and corner links, which keep the gradient ghost of
`v1.1.2`: `1e-4` to `1.5e-3` of the mass per 1000 steps, comparable to the advection drift at 60
and 120 degrees and larger at 90 degrees. Before, the face links leaked `1e-2` to `4e-2` per 1000
steps. With `sigma = 0` the velocity stays exactly zero (checked on the 3D frames every 500 steps
and on the final double-precision fields), so these runs isolate the wall loss.

Contact angles after 20000 steps (z_w = 1.5): edge, circle fit on the plane `gj = 33` through the
drop axis (angle with the x wall / z wall); vertex, sphere fit on all `phi = 0.5` crossings at
least 2 nodes from every wall (the same angle on the three walls by symmetry):

| wettab_r | edge before | edge after | vertex before | vertex after |
|---|---|---|---|---|
| 60 | 56.90 / 56.91 | 59.50 / 59.51 | 56.70 | 61.96 |
| 90 | 93.17 / 93.17 | 90.03 / 90.03 | 94.34 | 90.36 |
| 120 | 135.10 / 135.11 | 120.46 / 120.46 | 156.09 | 120.46 |

For the edge, a sphere fit on the whole 3D drop gives 68.7 and 118.9 degrees at 60 and 120
degrees (rms residual 0.15 and 0.03): away from the central plane the drop is not yet a sphere
after 20000 steps at 60 and 120 degrees. At 60 degrees the equilibrium vertex drop is a flat cap
of radius about 100 near the corner, and the fit is less well conditioned (fitted R 75).

Internal obstacle: a floating `20 x 20 x 8` block in the W1 box, drop of radius 8 on its top
face, `wettab_r = 60`: with `sigma = 0` the total changes by `3.5e-2` in 1000 steps; with the
drop, by `+3.3e-2` per 1000 steps with the correction off; with the correction every 100 steps
the multiplier is `|lambda| <= 1.6e-2`.

These geometries are not qualified: the gradient ghost of `v1.1.2` on edges, corners and
obstacles has no flux closure and a two-step lag. A follow-up item would port ASTER-LB's
solid-aware face fluxes (closure on every geometry) or its embedded wetting machinery for
obstacles.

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
