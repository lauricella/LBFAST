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
  halo beyond a non-periodic face is now solid (`INTERNAL_OBSTACLES` builds), and a start-up check
  stops the run if a face-wall node still has a degenerate normal or no fluid neighbour; rank 0
  prints the number of wall nodes by class.
- **Face-wall wetting law in the planar channel.** With exactly one non-periodic axis, walls on
  both of its faces (`openbc = 0`) and the other two axes periodic, the wall nodes of the two
  faces get, before every stencil of every step, the wetting ghost of ASTER-LB (characteristic
  interpolation of `phi` at the contact angle, exact donor copy at 90 degrees), a ghost of the
  sharpening flux that closes the diffusive and sharpening wall flux, and the CSF interface-normal
  ghost. The phase field near the wall no longer depends on the wall values (the total of `phi`
  is conserved to round-off by these terms with `sigma = 0`), and the contact angle is imposed.
  `45 < wettab_r < 135` is required there (the run stops otherwise).
- **Not qualified, kept as in `v1.1.2`:** internal obstacles, and every wall of a box with two or
  three non-periodic axes (edges and corners), keep the gradient ghost of `v1.1.2` without flux
  closure (on the face walls of such boxes it now acts, since the halo beyond the faces is
  solid); a warning is printed at start-up. Their measured behaviour, a mass leak one to two
  orders of magnitude above that of the planar channel, is documented in
  [`PHASE_WALLS.md`](PHASE_WALLS.md).
- **Phase-mass correction rebuilt** (`llagrange`): the correction follows ASTER-LB's phase-mass
  projection: real64 sums, weight `phi (1 - phi)` on every fluid node, multiplier
  `lambda = (M_target - M)/sum(phi (1 - phi))`, applied at the start of the step and followed by
  a halo exchange (in `v1.1.2` it was a uniform increment on the nodes with `0.5 < phi < 0.9`,
  applied after the interface geometry had been computed, and the corrected values did not reach
  the halo). The target is the sum of `phi` of the actual initial field, also after `lreadinit`
  (in `v1.1.2` it was the sum of the analytic field, before `lreadinit` replaced it). It acts at
  every contact angle (in `v1.1.2` only when `wettab_r` differed from `90`).
- **`phase_mass.dat`:** written at step 0 and every `lagrange_every` steps also with the
  correction off; new column 9 = `lambda` (with the correction off, the multiplier that would be
  applied: the drift), columns 10-11 = minimum and maximum of `phi` over the fluid nodes. The
  file is appended at a restart.
- **Initial sphere next to a wall:** the minimum-image distance of the default sphere (and of
  `LAMBTEST`) is taken along the periodic axes only, so a drop on a wall no longer reappears at
  the opposite wall.

## Exact restart (format 2)

Branch `restart-v2` (documentation in [`RESTART.md`](RESTART.md)).

- **A restart continues the run exactly.** In `v1.1.2` the restart file held the buffer of the
  step before the one the run had reached (and, without `FUSED_MOMENTS`, moments that already
  carried the force update of the next step), the moments rounded to 4-byte reals, no
  previous-step velocity, no wall ghosts of `phi`, and no step counter. The new file holds the
  newest state in the storage kind (4-byte reals with `STRPRC = 2`), the parts of the other
  buffers that the next steps read, the phase-mass target and the global step: a split run is
  bit-identical to the uninterrupted run on the same build, input and process grid. Verified on
  one node with A30 GPUs, 1 and 2 ranks, on instrumented test copies (state of both buffers,
  loaded state against written state, every `.dat` file, frames, restart file) and on plain
  builds of the unchanged sources (restart file, every `.dat` file and frames byte for byte), for
  Taylor-Green, Lamb, Laplace, forced Poiseuille and a two-layer channel with walls, an obstacle
  and the phase-mass correction, in 8-, 4- and 2-byte storage ([`RESTART.md`](RESTART.md),
  section 7); `capillary_wave.dat` restarts its rate at 0.
- **Global step.** The step counter, the output frames, the benchmark `.dat` files and
  `phase_mass.dat` continue after a restart; every schedule runs on the global step. `nsteps`
  still counts the steps of the current run.
- **Self-describing, checked file.** A trailer records the counters, the kinds, the grid, the
  build options, the lattice, the periodicity, the open faces, the Lagrange settings, the solid
  mask (one bit per node) and the physical parameters read in the time step. A file that does not
  match the build and the input is refused before anything in the run directory changes, unless
  `lrestart_exact = .false.` (a declared warm start). Malformed files are always refused.
- **Safe writing.** The file is written to `output/restart.raw.tmp`, checked and renamed; a failed
  write stops the run and keeps the previous file. Every MPI-IO and Fortran I/O call is checked,
  byte offsets are 64-bit (the 32-bit trailer offset of `v1.1.2` wrapped from `304^3` on: at
  `384^3` the counters were written inside the velocity array), and the file no longer depends on
  the number of ranks (with 8-byte `db` the `v1.1.2` parallel writer left a hole and rank 1 read
  frame counters 0), except for the solid mask, which is written one byte per node instead of one
  bit when `lx/proc_x` is not a multiple of 8 (tiles narrower than 8 along x). `output/` is
  created whenever a restart file is written (`v1.1.2` crashed without `lraw`).
- **Diagnostic files after a restart.** They are appended, and first cut after their last row at
  or before the restart step, so rows written by a run that stopped before its next restart file
  are not duplicated when the same file is restarted again.
- **Errors stop every rank.** Restart refusals and I/O errors end through `MPI_Abort` with exit
  status 2, also in serial builds.
- **Benchmark comparisons after a time-limit exit.** `taylorgreen_theory.dat` and the rows read
  from `lamb.dat` end at the step reached (they followed the requested `nsteps`), and the profiles
  of `plot_poiseuille.dat` and `plot_twopoiseuille.dat` are taken from the newest buffer (after a
  time-limit exit at an odd number of steps they showed the step before). `time.dat` is created
  when the timings are written, at the end of the run.

## Upgrade notes

- **Restart files of `v1.1.2` are refused by default.** They carry no identity, no step and no
  previous-step state. With `lrestart_exact = .false.` they are read once as a declared migration
  (the step counter restarts at 0; the next file written is format 2). `v1.1.2` cannot read the
  new files.
- A restart now refuses a changed physical parameter (`visc1`, `fx`, `fy`, `fz`, and where the
  build uses them `visc2`, `tau_diff`, `sigma`, `width`, `rho_r`, `rho_b` and the `REPULSIVE_FLUX`
  and `MONOD` parameters), other build options or kinds, another geometry, periodicity, open-face
  setting, `llagrange` or `lagrange_every`. Set `lrestart_exact = .false.` to continue anyway.
- The diagnostic files are appended at a restart (they were overwritten), with no row at the
  restart step; frame numbers continue.
- The restart file is larger: 8-byte reals with 8-byte storage, plus the previous-step velocity
  with `DENSRATIO` (three arrays) and the other `phi` buffer with walls (one array).

- **`llagrange` now defaults to `.false.`** (it was `.true.`). In `v1.1.2` the default `.true.`
  had an effect only with `wettab_r` different from `90`, because the correction was skipped at
  `90`. A deck that omits `llagrange` and relies on the correction must now set
  `llagrange = .true.`; a deck that omits it with `wettab_r = 90` behaves as in `v1.1.2` (no
  correction). The reference decks were checked: no input of the repository root or of
  `tests/inputs` sets `wettab_r` different from `90` (the `wettab_r = 0.85` lines are commented
  out), so none of them relied on the correction, and only `twopoiseuille.inp` sets
  `llagrange = .true.`, explicitly. Since the correction now acts at every angle,
  `twopoiseuille.inp` is corrected every 100 steps at 90 degrees; its benchmark profile is
  unchanged (see the verification of the branch).
- With `INTERNAL_OBSTACLES` and two components, a planar channel with `wettab_r` outside
  `(45, 135)` now stops at start-up; obstacle-only runs and boxes with two or three non-periodic
  axes accept every angle, as before.
- Two-component runs with non-periodic faces change their results: the walls now impose
  `wettab_r` (they did not in `v1.1.2`). Runs at 90 degrees in a planar channel differ from
  `v1.1.2` only at round-off level when `phi` is uniform next to the walls.
- Scripts that read `phase_mass.dat` must accept eleven columns (eight in `v1.1.2`).
