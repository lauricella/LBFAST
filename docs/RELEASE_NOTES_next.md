# LBFAST (next release): Changes Since v1.1.2 (draft)

Draft of the release notes of the next LBFAST version. It collects the changes of the local
branches as they are completed; the version number, the date and the verification of the release
are filled in when it is tagged.

## Phase field at walls and phase-mass correction

Branch `lagrange-aster` (implementation plan following ASTER-LB, the group's other lattice
Boltzmann code; documentation in [`PHASE_WALLS.md`](PHASE_WALLS.md)).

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
  every contact angle (in `v1.1.2` only when `wettab_r` differed from `90`).
- **`phase_mass.dat`:** written at step 0 and every `lagrange_every` steps also with the
  correction off; new column 9 = `lambda` (with the correction off, the multiplier that would be
  applied: the drift), columns 10-11 = minimum and maximum of `phi` over the fluid nodes. The
  file is appended at a restart.
- **Smaller changes that can alter obstacle, edge and open-face results:** a ghost donor at
  local index 0 (a halo node, for instance an obstacle crossing a rank boundary) is now accepted
  by `PHI_int_boundary_kernel` (it was taken as "no donor" and the ghost was skipped); and
  `auxfields` and `locauxfields` start at zero, so the solid nodes that no kernel writes read 0
  instead of an undefined value.
- **Initial sphere next to a wall:** the minimum-image distance of the default sphere (and of
  `LAMBTEST`) is taken along the periodic axes only, so a drop on a wall no longer reappears at
  the opposite wall.

## Upgrade notes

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
  restart the file is appended after a comment line that marks it, and the step counter restarts
  at 0, so step values repeat.
