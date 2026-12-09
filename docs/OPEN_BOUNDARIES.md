# Open boundaries (`openbc = 1`): links, closures, phase field and the channel metrics

This document describes how the open faces rebuild the populations of the boundary nodes, the rule
that decides which boundary owns each population (O12, 2026-12), the closure of the phase field, the
combinations refused at start-up, and how the channel decks of the validation are measured. The input
variables are in the README ("Open Boundary Conditions").

## 1. Where a face acts

With `INTERNAL_OBSTACLES`, the first and last planes of every non-periodic axis are solid (the face
planes), and so is the halo beyond them. A population of a fluid node `x` is missing when the node it
comes from, `y = x - c`, is solid. The regularized wall (`LB_int_boundary_kernel`) gives every missing
population the population of a wall at rest, `W = w p* + (1 - omega) w H:Pi/(2 cs^4)`, with `p*` and
`Pi = a2 - u u` of `x` (the decision D2 of ASTER-LB: the pressure of the fluid node, an open-boundary
semantics that admits a normal flux of the order of a wall-normal body force). With `openbc = 1`, one
loop per non-periodic face then replaces, on the first fluid plane of that face, the populations that
the face owns by

    O = f^eq(p_b, u_b) + (1 - omega) f^neq(Pi; u_b),

the equilibrium of the boundary state `(p_b, u_b)` with the Hermite order of the build (D3Q27
`HIGHORDER`: all 27 tensor-product functions, equilibrium to sixth order in `u_b`, the recursive
non-equilibrium terms of Malaspinas with `u_b`), and changes the moments of `x` by
`(O - W) (1, c, c c - cs^2 I)`. Face types: `2` zero gradient (`p_b`, `u_b` of the node), `1` imposed
pressure (`p_b` imposed, `u_b` of the node), any other value imposed velocity (`u_b` imposed, `p_b` of the
node); a velocity face whose velocity has no normal component is a wall (at rest or moving).

## 2. Ownership of the missing populations (O12)

A missing population belongs to the boundaries of its upwind node `y`: the face planes `y` lies on
(one face; two at an edge line; three at a vertex) and the geometry, if `isfluid.raw` marks `y` solid,
on a face plane too (recorded at start-up before the face planes are made solid). Its closure depends
only on the set of owners:

| owners | closure |
|---|---|
| one face | the condition of that face |
| a material wall among them (the geometry at rest; a velocity face without normal velocity) | the wall: `p*` of the node, the wall velocity; at rest `W` stays |
| open faces only | the union of their prescriptions |
| two different wall velocities, imposed velocities or imposed pressures | none: refused at start-up |

Every missing population is rebuilt exactly once (by the first owning face in the order of the loops,
which does not change the value), a population owned only by a wall or an obstacle is never replaced by
an open condition, and the result does not depend on the order of the faces nor on the decomposition.
The faces need two bytes per node of their planes, halo rows included (`2 (max(nx,ny,nz)+2)^2 x 6`
bytes per rank): the geometry of the face plane, and a flag of the nodes of the first fluid plane whose
missing links all belong to their own face alone, which take the loop of a single face (the condition of
the face, its state computed once per node) instead of the per-link closure; and a table of 128 closure
classes. Nothing is stored per volume node, no population is stored, and the bulk kernels and the
regularized wall are not changed. Runs with `openbc = 0` do not reach this code.

The single-face loop (commit `87024a3`) is an optimization of the per-link closure (`fc5fec4`): the rule
and the values are the same, but the compiler contracts multiply-adds differently in the restructured
loops, so the two versions differ at the level of rounding. Measured on an A30 (jobs 1372230, 1372231):
largest difference of the restart arrays 5.4e-15 of each field's maximum after 2000 steps (pressure
channel) and 5.3e-15 after 200 steps (`obcw`, two components); against `85ad42d` on a single open axis
with two components (where `fc5fec4` is bit-identical to `85ad42d`) 1.1e-13 after 300 steps, while the
one-component single-axis stream stays byte-identical. Accuracy and stability are unchanged (the
node-by-node oracle of every case within 1.2e-13, the channel balances identical to the digits of
section 6, the uniform streams exact). Within one build the results are reproducible: decompositions,
split restarts and `MALLOC_PERTURB_` give identical files, so the exact restart holds. Cost of the two
versions against `85ad42d` (step time, 64x64x256 pressure channel / 128^3 open box): `fc5fec4` +5.5 % /
+9.7 %, with the single-face loop +1.1 % / +5.6 %.

Before O12 each face loop replaced every missing population of the nodes of its first fluid plane: at
an edge between two non-periodic faces the populations were replaced twice (`W + O^1 + O^2 - 2 W`), so
two open axes diverged, and next to a wall the open condition replaced the wall's populations (the
side walls of a channel took the inlet or pressure state on their edge rows).

## 3. Combinations

| at an edge line or a vertex | |
|---|---|
| a wall and an open face (channel with side walls; an obstacle reaching an open face) | admitted: the wall holds on the edge |
| walls with the same velocity | admitted |
| walls with different velocities (a lid against walls at rest) | refused: a singular corner |
| open faces with compatible prescriptions (inlet and outlet, pressure and inlet, two inlets with the same velocity, two pressures with the same `p*`) | admitted: the union |
| two inlets with different velocities, two pressures with different `p*` | refused |

A refused combination stops every rank before the time loop with one
`ERROR: input: the boundaries ... meet at N missing links with different prescriptions ...` line per
combination and exit code 6, only when the run has such a link.

## 4. Phase field

Every face of `openbc = 1` is a zero-gradient face for `phi`: a node of a face plane takes the value of
the fluid node along the inward normal; a node on an edge line or at a vertex the value of the fluid
node along the sum of the inward normals of its faces (the value with a zero normal gradient on each of
them), written once; a node of the face plane that the geometry marks solid keeps the contact-angle
ghost of the wall (`PHI_int_boundary`), as the moments keep the wall populations of its links. The
phase closure is kept separate from the hydrodynamic one: a velocity face without normal velocity is a
wall for the moments and a neutral (90 degrees) wall for `phi`, so `wettab_r /= 90` with such a face is
refused (a wall of `isfluid.raw` on a periodic axis takes `wettab_r` next to open faces). The closures
of `openbc = 0` (the face-wall law of a single face, the gradient ghost of `v1.1.2` at edges and
corners, the link closure of `phase_link_closure`) are not changed.

What the `wettab_r` refusal excludes (checked on 2026-12-09, job 1372509, two components, the `obcw`
deck of O8 with y made non-periodic; before O12 every one of these runs started):

| configuration with `openbc = 1` and `wettab_r = 60` | before O12 | now | |
|---|---|---|---|
| a velocity face at rest, its plane free of geometry | runs; `phi` zero-gradient on that face, so its angle is 90 degrees whatever `wettab_r` | refused | necessary: no contact-angle closure exists on such a face; the run was silently wrong |
| the same face plane covered by `isfluid.raw` on part of its nodes | runs, the uncovered nodes neutral | refused | necessary, for the uncovered nodes |
| the same face plane covered by `isfluid.raw` on all its nodes | runs; the face copies overwrote the contact-angle ghosts of the geometry | refused | stricter than necessary: since O12 every node of such a plane keeps the ghost of the geometry and every link is a wall link, so the face condition acts nowhere; the same geometry with that axis periodic (the walls of `isfluid.raw` on its end planes) runs, with the contact angle on the walls |
| zero-gradient or pressure faces, velocity faces with a normal velocity, `wettab_r = 90` | runs | runs | not concerned (`obcw`, `obc_s060`, the open-face channels) |

No configuration qualified before O12 is excluded: the qualified wetting configurations have `openbc =
0` (`docs/PHASE_WALLS.md` section 5), and the qualified decks with `openbc = 1` (`obc_s060` of the
phase-wall qualification and `obcw` of O8, both with zero-gradient faces and `wettab_r = 60`) run as
before (`obc_s060` byte-identical to `85ad42d`, single open axis).

## 5. Channel metrics

The validation decks of the open faces (from accLB's comparison of 2026-10-01): flow along z between
the face planes `z = 1` and `z = lz`, regularized walls on the solid planes `x = 1` and `x = lx` (no-slip
plane on the node), y periodic, one component, D3Q27 `HIGHORDER`, `nu = 0.1`. `tools/chanbal.py` of the
O12 work area computes, from the last frame (`out_rho` = `p*`, `p = cs^2 p*`):

- `G`, the core gradient `-dp*/dz` (least squares over nine central planes), and `Q`, the mean velocity
  over the fluid nodes of those planes;
- `Q/Q_th(G)`, the flux against the steady Poiseuille profile of the scheme for the gradient `G`,
  `u(x) = g/(2 nu)(x-1)(lx-x) + s`, `g = cs^2 G`, with the exact slip of the regularized wall of LBFAST,
  `s = g [3 (tau-1)/(tau-1/2) - 1/2]`: the momentum balance of the core (1 in a developed flow);
- pressure channel: `L_eff = (p_in - p_out)/G`, normalized by the distance of the face planes
  `lz - 1` (where the rebuilt populations carry the imposed `p*`) and, as accLB's report did, by the
  distance of the first fluid planes (`(lz-3)/L_eff`, the "felt fraction"); the jumps between the
  imposed pressures and the core line extrapolated to the face planes; `Q` against the developed flux
  of the imposed drop over `lz - 1`;
- inlet channel: `Q/w_in` (the mass balance of the inlet), the flux of every plane against `Q` (mass
  conservation), `G` against the gradient that the measured flux needs.

## 6. Measured (2026-12-08; D3Q27 `HIGHORDER`, FP64, 16x8x32 and refinements of the same shape)

| deck | before O12 | O12 |
|---|---|---|
| inlet channel: `Q/w_in` | 1.0115 | 0.9981 |
| inlet channel: `G` against the gradient of the measured flux | 1.0025 | 1.0025 |
| core balance `Q/Q_th(G)`, every steady deck | 0.998-1.001 | 0.998-1.001 |
| pressure channel 16x8x32: `L_eff/(lz-1)` | 0.629 | 0.870 |

Pressure channel in diffusive scaling (the Reynolds number `Q W/nu` constant, 0.6-0.7: the drop divided
by 4 and the steps multiplied by 4 at each doubling; steady: the frames at half and full time agree to
1e-5):

| `L_eff/(lz-1)` | 16x8x32 | 32x8x64 | 64x8x128 | 128x8x256 |
|---|---|---|---|---|
| before O12 | 0.629 | 0.685 | 0.739 | 0.771 |
| O12 | 0.870 | 0.829 | 0.813 | 0.806 |

Both converge to about 0.80. The difference that refinement removes came from the edge rows (before
O12 they took the imposed pressure on the links of the side walls). The difference that remains does
not depend on the resolution: about 0.2 channel widths per face (the core gradient is steeper than
the imposed drop over the face distance, and the jumps at the faces are -0.13 and -0.11 of the drop at
the inlet and the outlet). It is a property of the pressure face, which imposes `p*` on the rebuilt
populations with the velocity of the node, at the corner with the wall; it is not a property of the
ownership of the links. For a pressure-driven channel the imposed drop is therefore not the drop of a
developed Poiseuille flow over the face distance: measure the gradient in the core, or use a velocity
inlet (mass balance within 0.2 %).
