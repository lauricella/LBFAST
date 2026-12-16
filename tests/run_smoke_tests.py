#!/usr/bin/env python3
"""Compile and run short regression checks for documented LBFAST cases."""

import argparse
import csv
import math
import re
import shutil
import subprocess
import sys
import time
from array import array
from pathlib import Path

import storage_model
import suite_config

# The suite's own configuration (the defaults of --lattice, --highorder, --prc, --strprc)
DEFAULTS = {"LATTICE": "27", "HIGHORDER": True, "PRC": "8", "STRPRC": "8"}
# Set by main: the configuration (suite_config.resolve) and the MPI options (validation_mpi)
CONFIG = None
MPI_ARGS = None


CASE_MACROS = ("LAPLACE", "CAPILLARYWAVE", "LAMBTEST", "TAYLORGREEN",
               "POISEUILLE", "POISEUILLESTARTREST", "TWOPOISEUILLE")


def set_macro(text, name, value=None, enabled=True):
    replacement = "#define {}{}".format("" if enabled else "no", name)
    if enabled and value is not None:
        replacement += " " + value
    pattern = re.compile(
        r"(?m)^[ \t]*#define[ \t]+(?:no)?{}(?:[ \t]+[^\n]*)?[ \t]*$".format(
            re.escape(name)))
    updated, count = pattern.subn(replacement, text, count=1)
    return updated if count else text.rstrip() + "\n" + replacement + "\n"


def configure(original, selected):
    """defines.h for a case: selected is its benchmark macro, or None for the ordinary run
    without DOBENCHMARK (generic initial condition, every parameter from the input). LATTICE,
    HIGHORDER, PRC, STRPRC and MIXEDPRC come from the configuration (by default LATTICE 27 with
    HIGHORDER, PRC 8, STRPRC 8, no MIXEDPRC)."""
    config = CONFIG or suite_config.resolve(argparse.Namespace(
        backend=None, make_var=[], lattice=None, highorder=None, prc=None, strprc=None), DEFAULTS)
    text = suite_config.apply_macros(original, config)
    # OPENFACES is not a macro: the ordinary run of one component with INTERNAL_OBSTACLES, which
    # the open faces need (openbc = 1)
    text = set_macro(text, "DOBENCHMARK", enabled=selected not in (None, "OPENFACES"))
    text = set_macro(text, "USEGNUPLOT", enabled=False)
    for name in CASE_MACROS:
        text = set_macro(text, name, enabled=(name == selected))
    one_component = selected in ("TAYLORGREEN", "POISEUILLE", "OPENFACES")
    for name in ("TWOCOMPONENT", "DENSRATIO", "CSF"):
        text = set_macro(text, name, enabled=not one_component)
    if selected == "OPENFACES":
        text = set_macro(text, "INTERNAL_OBSTACLES")
    text = set_macro(text, "PRINTPHI",
                     enabled=selected in ("LAPLACE", "CAPILLARYWAVE", "LAMBTEST", None))
    if selected == "POISEUILLE":
        text = set_macro(text, "POISEUILLESTARTREST")
    return text


def rows(path, minimum_columns):
    result = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#") or len(fields) < minimum_columns:
            continue
        try:
            values = [float(value.replace("D", "E").replace("d", "e"))
                      for value in fields]
        except ValueError:
            continue
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("non-finite value in " + path.name)
        result.append(values)
    if not result:
        raise RuntimeError("no numerical rows in " + path.name)
    return result


def check_laplace(directory):
    last = rows(directory / "laplace.dat", 4)[-1]
    if last[1] <= 0.0 or last[2] <= 0.0 or not 4.0 < last[3] < 12.0:
        raise RuntimeError("invalid pressure jump, surface tension, or radius")
    return "positive Laplace jump; sigma_eff={:.4g}".format(last[1]), last[1]


def check_capillary(directory):
    data = rows(directory / "capillary_wave.dat", 7)
    ratio = rows(directory / "capillary_force_projection.dat", 4)[0][3]
    mass_error = max(abs(row[4]) for row in data)
    if mass_error > 1.0e-4:
        raise RuntimeError("relative phase-mass error exceeds 1e-4")
    if not 0.5 < ratio < 1.5:
        raise RuntimeError("CSF projection ratio is outside [0.5, 1.5]")
    return "mass conserved; CSF projection={:.4g}".format(ratio), ratio


def check_lamb(directory):
    last = rows(directory / "lamb.dat", 7)[-1]
    if last[2] <= 0.0 or last[3] <= 0.0 or abs(last[1]) >= 1.0:
        raise RuntimeError("invalid droplet dimensions or deformation")
    return "finite interface; deformation={:.4g}".format(last[1]), last[1]


def check_taylor_green(directory):
    data = rows(directory / "taylorgreen.dat", 3)
    if len(data) < 3:
        raise RuntimeError("fewer than three Taylor-Green samples")
    if data[-1][2] >= data[0][2]:
        raise RuntimeError("kinetic energy did not decay")
    return "energy decays; log(E/E0)={:.4g}".format(data[-1][2]), data[-1][2]


def check_poiseuille(directory):
    data = rows(directory / "plot_poiseuille.dat", 3)
    velocity = [row[1] for row in data]
    maximum = max(velocity)
    if maximum <= 0.0:
        raise RuntimeError("body force did not generate positive flow")
    if abs(velocity[0]) > 1.0e-12 or abs(velocity[-1]) > 1.0e-12:
        raise RuntimeError("solid-wall velocities are not zero")
    symmetry = max(abs(velocity[i] - velocity[-1-i]) for i in range(len(velocity)))
    if symmetry > max(1.0e-10, 1.0e-5 * maximum):
        raise RuntimeError("velocity profile is not symmetric")
    return "force generates symmetric flow; umax={:.4g}".format(maximum), maximum


def raw_values(path):
    """The 4-byte reals of a RAW frame."""
    values = array("f")
    values.frombytes(path.read_bytes())
    return values


def check_generic(directory):
    """Ordinary run without DOBENCHMARK: two droplets of the generic initial condition. With
    PRINTPHI the rho frames hold phi (about 1 inside the droplets, 0 outside). Every frame
    finite; the droplets move; the phase-mass check below.

    Phase-mass check. S is the sum of phi over all the nodes of a RAW frame (its 4-byte values
    summed with math.fsum): the volume of the droplet phase in lattice units, 1460.55 at step 0
    over the 48*32*32 = 49152 nodes of this case. The check is drift = |S_last - S_first| /
    S_first <= 5e-3, a relative change of the mass of the droplet phase. It is not the change of
    phi averaged over the domain, which is drift * S_first / 49152: here 5e-3 of S is 1.5e-4 of
    the volume average.

    The bound is an empirical regression check, not a guarantee of mass conservation: this
    configuration does not conserve S exactly. Over the first 40 steps S/S_first - 1 stays
    between -3.2e-4 and +1.5e-3, identically at 1 rank and with MPI (O2 validation, job
    1372010); the bound is about three times the largest value seen. A plausible cause is the
    advective form of the transport of phi with the initial velocity of the generic condition,
    which is not solenoidal. It has not been shown quantitatively to be the only cause: the
    contributions of advection, diffusion and sharpening to the change of S have not been
    measured separately."""
    output = directory / "output"
    phi = sorted(output.glob("out_rho_*.raw"))
    vel = sorted(output.glob("out_vel_*.raw"))
    if len(phi) < 2 or len(vel) < 2:
        raise RuntimeError("fewer than two frames of phi and velocity")
    for path in phi + vel:
        if not all(math.isfinite(value) for value in raw_values(path)):
            raise RuntimeError("non-finite value in " + path.name)
    first, last = math.fsum(raw_values(phi[0])), math.fsum(raw_values(phi[-1]))
    drift = abs(last - first) / abs(first)
    if drift > 5.0e-3:
        raise RuntimeError("phase mass changed by {:.3g} (relative)".format(drift))
    if max(abs(value) for value in raw_values(vel[-1])) <= 0.0:
        raise RuntimeError("the velocity of the last frame is zero")
    return "finite fields; phase-mass drift={:.3g}".format(drift), drift


def remove_input(text, *names):
    """Remove the assignments of names from a namelist text."""
    for name in names:
        text = re.sub(r"(?im)^[ \t]*{}[ \t]*=[^\n]*\n".format(name), "", text)
    return text


# Refusals of the input (LBFAST.f90 check_input and check_input_file): each run must stop with a
# nonzero status and print exactly these lines (prefixes), before the setup.
REFUSALS = (
    ("refusal_parameters", {"pbc_x": "2", "stamp": "0"}, ("visc1", "radius", "sigma"),
     ("ERROR: input: stamp and stamp2D (simulation) must be >= 1 when lprint is .true.",
      "ERROR: input: pbc_x, pbc_y, pbc_z (simulation) must be 0 or 1",
      "ERROR: input: visc1 (fluid) is required and must be > 0",
      "ERROR: input: sigma (fluid) is required and must be >= 0",
      "ERROR: input: radius (fluid) is required and must be > 0",
      "ERROR: input: 5 problem(s) in the input file, stop")),
    ("refusal_isfluid", {"lreadisfluid": ".true."}, (),
     ("ERROR: input: isfluid.raw (read with lreadisfluid = .true.) does not exist",)),
    # a radius given but not positive (O13)
    ("refusal_radius", {"radius": "-5.0"}, (),
     ("ERROR: input: radius (fluid) is required and must be > 0 and finite",
      "ERROR: input: 1 problem(s) in the input file, stop")),
    # a non-periodic axis in a build without INTERNAL_OBSTACLES (this case's build): no boundary
    # model, nothing would write the halo beyond the faces (O8a)
    ("refusal_nonperiodic", {"pbc_y": "0"}, (),
     ("ERROR: input: pbc_x, pbc_y, pbc_z (simulation) must be 1 in a build without "
      "INTERNAL_OBSTACLES",
      "ERROR: input: 1 problem(s) in the input file, stop")),
)


def check_refusals(case_dir, binary, input_name):
    text = (case_dir / input_name).read_text()
    for leg, values, removed, lines in REFUSALS:
        directory = case_dir / leg
        if directory.exists():
            shutil.rmtree(str(directory))
        directory.mkdir()
        (directory / input_name).write_text(remove_input(set_input(text, **values), *removed))
        code = command(solver(binary, input_name), directory, directory / "run.log")
        log = (directory / "run.log").read_text(errors="replace").splitlines()
        missing = [line for line in lines if not any(row.startswith(line) for row in log)]
        if code == 0 or missing:
            raise RuntimeError("{}: status {}, missing lines {}".format(leg, code, missing))
    return ("refusals of an incomplete input, of a missing isfluid.raw, of a negative radius and "
            "of a non-periodic axis without INTERNAL_OBSTACLES")


def lreadinit_fields(size):
    """RAW fields of check_lreadinit: phi a sphere of radius 8 at the centre, p* = 0.002 phi and
    a velocity with all three components and products nonzero."""
    fields = {name: array("f") for name in ("rho.raw", "u.raw", "v.raw", "w.raw", "phi.raw")}
    for k in range(1, size[2] + 1):
        for j in range(1, size[1] + 1):
            for i in range(1, size[0] + 1):
                distance = math.sqrt((i - size[0] / 2.0) ** 2 + (j - size[1] / 2.0) ** 2 +
                                     (k - size[2] / 2.0) ** 2)
                phi = 0.5 + 0.5 * math.tanh(2.0 * (8.0 - distance) / 4.0)
                fields["phi.raw"].append(phi)
                fields["rho.raw"].append(0.002 * phi)
                fields["u.raw"].append(0.01 * math.sin(2.0 * math.pi * j / size[1]))
                fields["v.raw"].append(0.005 * math.cos(2.0 * math.pi * k / size[2]))
                fields["w.raw"].append(0.004 * math.sin(2.0 * math.pi * i / size[0]) + 0.001)
    return fields


def storage_kind():
    """strdb of the configuration of the run: STRPRC (MIXEDPRC) or PRC (8 by default)."""
    if CONFIG is None:
        return 8
    return int(CONFIG["strprc"])


def restart_moments(path):
    """Arrays 101-110 (the newest state) of a restart file, in file order (x fastest), as floats, and the
    storage kind the trailer records. The file holds 8-byte reals with 8-byte storage and 4-byte reals
    with 4- and 2-byte storage (binary16 values widened exactly, docs/RESTART.md)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from restart_v2 import parse
    data = path.read_bytes()
    desc = parse(str(path), data=data)
    if desc["rb"] not in (4, 8):
        raise RuntimeError("lreadinit: the restart file holds {}-byte reals".format(desc["rb"]))
    n = desc["lx"] * desc["ly"] * desc["lz"]
    out = {}
    for ident, offset in zip(desc["ids"], desc["offsets"]):
        if 101 <= ident <= 110:
            values = array("d" if desc["rb"] == 8 else "f")
            values.frombytes(data[offset:offset + desc["rb"] * n])
            out[ident] = values
    return out, desc["strdb"], desc["rb"]


def check_lreadinit(case_dir, binary, input_name):
    """The same case started from RAW files (lreadinit = .true., lreadinit_fields). Three runs
    with the same files: with radius (the deck's), without radius, and with nsteps = 0 and
    lwriterestart, which writes the initial state. The runs must end with status 0, every frame
    must be finite, frame 0 of phi (PRINTPHI) must be phi.raw itself, the runs with and without
    radius must write the same frames byte for byte (nothing the generic condition computes from
    radius survives the files, O10-B), and the second-order moments of the initial state (restart
    arrays 105-110) must be u_a u_b of the velocity read (arrays 102-104), bit for bit: the
    equilibrium of the stored Hermite coefficients. Until O10-B they were those of the generic
    condition (with radius absent the run was NaN from frame 1, O7)."""
    text = (case_dir / input_name).read_text()
    size = [int(re.search(r"(?im)^[ \t]*{}[ \t]*=[ \t]*(\d+)".format(name), text).group(1))
            for name in ("lx", "ly", "lz")]
    fields = lreadinit_fields(size)
    runs = (("lreadinit", set_input(text, lreadinit=".true.")),
            ("lreadinit_noradius", remove_input(set_input(text, lreadinit=".true."), "radius")),
            ("lreadinit_state", set_input(text, lreadinit=".true.", nsteps=0,
                                          lwriterestart=".true.")))
    for name, deck in runs:
        directory = case_dir / name
        if directory.exists():
            shutil.rmtree(str(directory))
        directory.mkdir()
        (directory / input_name).write_text(deck)
        for file_name, values in fields.items():
            (directory / file_name).write_bytes(values.tobytes())
        code = command(solver(binary, input_name), directory, directory / "run.log")
        if code:
            raise RuntimeError("{}: status {}".format(name, code))
    directory = case_dir / "lreadinit"
    frames = sorted((directory / "output").glob("out_*.raw"))
    phi_frames = sorted((directory / "output").glob("out_rho_*.raw"))
    if len(phi_frames) < 2:
        raise RuntimeError("lreadinit: fewer than two frames of phi")
    for path in frames:
        if not all(math.isfinite(value) for value in raw_values(path)):
            raise RuntimeError("lreadinit: non-finite value in " + path.name)
    # frame 0 of phi is phi.raw stored in the storage kind and written as 4-byte reals: phi.raw itself
    # with 8- and 4-byte storage, its binary16 image (round to nearest even, storage_model) with 2-byte
    # storage; the image comes from an oracle independent of the solver
    strdb = storage_kind()
    expected = array("f", (storage_model.stored(v, strdb) for v in fields["phi.raw"]))
    if phi_frames[0].read_bytes() != expected.tobytes():
        raise RuntimeError("lreadinit: frame 0 of phi differs from phi.raw stored in {}-byte reals".format(strdb))
    other = case_dir / "lreadinit_noradius" / "output"
    if sorted(path.name for path in other.glob("out_*.raw")) != [path.name for path in frames]:
        raise RuntimeError("lreadinit: the run without radius wrote other frames")
    for path in frames:
        if (other / path.name).read_bytes() != path.read_bytes():
            raise RuntimeError("lreadinit: {} differs without radius".format(path.name))
    moments, file_strdb, rb = restart_moments(case_dir / "lreadinit_state" / "output" / "restart.raw")
    if file_strdb != strdb or rb != (8 if strdb == 8 else 4):
        raise RuntimeError("lreadinit: the restart file records strdb {} in {}-byte reals, the build "
                           "stores {} bytes".format(file_strdb, rb, strdb))
    # the fields read: p* (101), u, v, w (102-104) are the RAW values stored in the storage kind
    for ident, name in ((101, "rho.raw"), (102, "u.raw"), (103, "v.raw"), (104, "w.raw")):
        if list(moments[ident]) != [storage_model.stored(v, strdb) for v in fields[name]]:
            raise RuntimeError("lreadinit: restart array {} is not {} stored in {}-byte reals".format(
                ident, name, strdb))
    # the second-order moments of the equilibrium: u_a u_b of the stored velocity, one rounding to the
    # storage kind (the product of two stored values is exact in binary64; with 8-byte storage the
    # rounding is the identity, the check of the earlier versions)
    products = ((105, 102, 102), (106, 103, 103), (107, 104, 104), (108, 102, 103),
                (109, 102, 104), (110, 103, 104))
    for target, first, second in products:
        expected = [storage_model.stored(a * b, strdb) for a, b in zip(moments[first], moments[second])]
        if list(moments[target]) != expected:
            raise RuntimeError("lreadinit: restart array {} is not the product of {} and {} stored in "
                               "{}-byte reals".format(target, first, second, strdb))
    return ("lreadinit: {} finite frames, frame 0 = phi.raw stored in {}-byte reals, the same frames "
            "without radius, p* u v w read and second-order moments u_a u_b of the velocity read, in the "
            "storage kind").format(len(frames), strdb)


# Open faces (O12): a uniform oblique stream, inlets on x- and y- with the same velocity and
# zero-gradient outlets on x+ and y+ (z periodic), from the uniform state (lreadinit). It is an exact
# steady state when every missing population of the boundary nodes is rebuilt once, with the closure
# of the boundaries it comes from: on the edge lines between two faces the old rule replaced the links
# twice and the run became NaN. Then two inlets with different velocities, which meet at an edge
# without a well-defined closure, must be refused before the run.
OPEN_STREAM = (0.01, 0.005, 0.0)


# 2-byte storage (STRPRC 2): the stream (0.01, 0.005, 0) has no binary16 image equal to it, and the inlets impose
# it exactly while the nodes hold its image; the binary16 steady state then sits up to 1.72 spacings away from it
# near the faces (2026-12, an accuracy property of a rounded fixed point with inconsistent data, not a defect of
# the closure). The check of the implementation uses a stream of binary16 numbers instead, for the fields and the
# inlets alike, and is exact (check_open_faces_fp16).
OPEN_STREAM_FP16 = (2.0 ** -7, 2.0 ** -8, 0.0)
OPEN_INPUT_FP16 = {"nsteps": "400", "stamp": "100",
                   "openbc_u_x": "0.0078125,0.0", "openbc_v_x": "0.00390625,0.0",
                   "openbc_u_y": "0.0078125,0.0", "openbc_v_y": "0.00390625,0.0"}


def open_stream():
    return OPEN_STREAM_FP16 if storage_kind() == 2 else OPEN_STREAM


def write_uniform_fields(case_dir, input_name):
    text = (case_dir / input_name).read_text()
    size = [int(re.search(r"(?im)^[ \t]*{}[ \t]*=[ \t]*(\d+)".format(name), text).group(1))
            for name in ("lx", "ly", "lz")]
    n = size[0] * size[1] * size[2]
    for name, value in zip(("rho.raw", "u.raw", "v.raw", "w.raw"), (0.0,) + open_stream()):
        (case_dir / name).write_bytes(array("f", [value] * n).tobytes())


def check_open_faces(directory):
    if storage_kind() == 2:
        return check_open_faces_fp16(directory)
    frames = sorted((directory / "output").glob("out_vel_*.raw"))
    if len(frames) < 2:
        raise RuntimeError("open faces: fewer than two velocity frames")
    values = raw_values(frames[-1])
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError("open faces: non-finite velocity in " + frames[-1].name)
    masks = sorted((directory / "output").glob("out_isfluid_*.raw"))
    if not masks:
        raise RuntimeError("open faces: no isfluid frame")
    fluid = [v > 0.5 for v in raw_values(masks[0])]   # the solid face planes are left out
    norm = math.sqrt(sum(c * c for c in OPEN_STREAM))
    worst = max(abs(values[3 * i + a] - OPEN_STREAM[a]) for i in range(len(values) // 3) if fluid[i]
                for a in range(3))
    if worst > 1e-6 * norm:
        raise RuntimeError("open faces: the uniform stream deviates by {:.3e} of its speed".format(worst / norm))
    return "uniform oblique stream kept to {:.2e} of its speed".format(worst / norm), worst / norm


def check_open_faces_fp16(directory):
    """The uniform oblique stream with 2-byte storage (MIXEDPRC, STRPRC 2), a check of the implementation with
    tolerance zero. The stream OPEN_STREAM_FP16 = (2^-7, 2^-8, 0) and the second-order moments u_a u_b (2^-14,
    2^-15, 2^-16, zeros) are binary16 numbers (normal and subnormal; storage_model checks it), and the inlets impose
    the same values: the uniform stream is a state of the binary16 storage and a fixed point of the exact update
    with its open-face closure. Each step computes it in the arithmetic kind from stored values and stores it:
      - u and v: a computation of m operations has a relative error at most gamma_m = m u_a / (1 - m u_a);
        with m below 100, gamma_m < 6e-6 with 4-byte arithmetic (u_a = 2^-24) and < 1.2e-14 with 8-byte
        arithmetic, while the computed value rounds back to the same power of two whenever its relative
        error is below 2^-12 (half the spacing just below a power of two, 2.4e-4): the stored value is
        the stream, exactly;
      - p*, w and the moments with a z component are zero: the lattice, the geometry (z periodic) and the
        state are symmetric in z, so these moments are sums of the contributions of mirrored links,
        computed from equal values; they round to zero when their absolute error is below half the
        smallest binary16 subnormal, 2^-25 = 3.0e-8. With 8-byte arithmetic the bound of any summation
        order, gamma_m times the sum of the magnitudes (populations of the links with a z component below
        1.1e-3, at most 2 x 18 terms), is below 1e-16; with 4-byte arithmetic that bound (below 1e-7) does
        not by itself exclude one subnormal, and the exactness rests on the symmetry of the operations.
    So every velocity component of every fluid node of every frame (steps 0 to 400, frames every 100,
    about seven acoustic crossings of the box) must equal the stream bit for bit. The criteria of the other
    precisions are unchanged (check_open_faces)."""
    out = directory / "output"
    frames = sorted(out.glob("out_vel_*.raw"))
    if len(frames) < 3:
        raise RuntimeError("open faces (2-byte storage): fewer than three velocity frames")
    masks = sorted(out.glob("out_isfluid_*.raw"))
    if not masks:
        raise RuntimeError("open faces: no isfluid frame")
    stream = OPEN_STREAM_FP16
    for c in stream + tuple(a * b for a in stream for b in stream):
        if storage_model.stored(c, 2) != c:
            raise RuntimeError("open faces: {!r} is not a binary16 number".format(c))
    text = next(directory.glob("*.inp")).read_text()
    lx, ly = [int(re.search(r"(?im)^[ \t]*{}[ \t]*=[ \t]*(\d+)".format(n), text).group(1)) for n in ("lx", "ly")]
    fluid = [v > 0.5 for v in raw_values(masks[0])]
    nodes = sum(fluid)
    for frame in frames:
        values = raw_values(frame)
        bad = [(i, a) for i in range(len(fluid)) if fluid[i] for a in range(3) if values[3 * i + a] != stream[a]]
        if bad:
            i, a = bad[0]
            dev = (values[3 * i + a] - stream[a]) / storage_model.spacing16(stream[a] if stream[a] else stream[0])
            raise RuntimeError("open faces (2-byte storage): {} values of {} differ from the stream of binary16 "
                               "numbers; first: node ({},{},{}) component {} = {!r}, {:+.2f} spacings".format(
                                   len(bad), frame.name, i % lx + 1, (i // lx) % ly + 1, i // (lx * ly) + 1,
                                   "uvw"[a], values[3 * i + a], dev))
    return ("open faces (2-byte storage): the stream of binary16 numbers (2^-7, 2^-8, 0) kept bit for bit at "
            "the {} fluid nodes of the {} frames ({} to {})".format(nodes, len(frames), frames[0].name,
                                                                     frames[-1].name), 0.0)


def check_open_face_refusal(case_dir, binary, input_name):
    text = (case_dir / input_name).read_text()
    directory = case_dir / "refusal_two_inlets"
    if directory.exists():
        shutil.rmtree(str(directory))
    directory.mkdir()
    for name in ("rho.raw", "u.raw", "v.raw", "w.raw"):
        shutil.copy2(str(case_dir / name), str(directory / name))
    (directory / input_name).write_text(set_input(text, openbc_v_y="0.02,0.0"))
    code = command(solver(binary, input_name), directory, directory / "run.log")
    line = "ERROR: input: the boundaries x-rear y-rear meet at"
    found = any(row.startswith(line) for row in (directory / "run.log").read_text(errors="replace").splitlines())
    if code == 0 or not found or (directory / "output").exists():
        raise RuntimeError("open faces: two inlets: status {}, message {}".format(code, found))
    return "two different inlets at an edge refused"


def check_oracle(directory):
    """The independent single-step reference (tests/fused_step_oracle.py) on the restart file of
    the run (lrestart_full): every moment of every node within its a priori bound."""
    oracle = Path(__file__).resolve().parent / "fused_step_oracle.py"
    log = directory / "oracle.log"
    code = command([sys.executable, str(oracle), "output/restart.raw", "--json", "oracle.json"],
                   directory, log)
    text = log.read_text(errors="replace")
    if code or "ORACLE PASS" not in text:
        raise RuntimeError("oracle: status {}; see {}".format(code, log))
    worst = max((float(row.split()[5]) for row in text.splitlines()
                 if row.split() and row.split()[0] in ("p*", "u", "v", "w", "pxx", "pyy", "pzz",
                                                       "pxy", "pxz", "pyz")
                 and len(row.split()) > 5), default=float("nan"))
    return "ORACLE PASS after 10 steps with a body force; worst difference/bound {:.3f}".format(
        worst), worst


def oracle_scope(config):
    """Why the oracle does not apply to a configuration (None when it does): one component with
    FUSED_MOMENTS, D3Q15/D3Q19/D3Q27 without HIGHORDER, PRC 4 and STRPRC 4 (its a priori bound is
    that of a single-precision kernel)."""
    if not (Path(__file__).resolve().parent / "fused_step_oracle.py").exists():
        return "tests/fused_step_oracle.py is not part of this revision"
    if config["highorder"]:
        return "HIGHORDER (the oracle models the second-order kernel)"
    if config["prc"] != "4" or config["strprc"] != "4":
        return "PRC {} STRPRC {} (the oracle's bound is that of single precision)".format(
            config["prc"], config["strprc"])
    try:
        import numpy  # noqa: F401
    except ImportError:
        return "numpy is not available to " + sys.executable
    return None


# Traits of the cases for suite_config.expected_refusal: components, INTERNAL_OBSTACLES (POISEUILLE
# defines it in defines.h, as the open faces need it), solid nodes in a build without obstacles (none
# of these cases)
TRAITS = {"laplace_csf": (2, False, False), "capillary_wave": (2, False, False),
          "lamb_oscillation": (2, False, False), "taylor_green": (1, False, False),
          "poiseuille_force": (1, True, False), "generic_no_benchmark": (2, False, False),
          "open_faces": (1, True, False), "fused_step_oracle": (1, False, False),
          "build_systems": (2, False, False)}

CASES = (
    ("laplace_csf", "LAPLACE", "laplace_smoke.inp", check_laplace),
    ("capillary_wave", "CAPILLARYWAVE", "capillary_wave_smoke.inp", check_capillary),
    ("lamb_oscillation", "LAMBTEST", "lamb_smoke.inp", check_lamb),
    ("taylor_green", "TAYLORGREEN", "taylorgreen_smoke.inp", check_taylor_green),
    ("poiseuille_force", "POISEUILLE", "poiseuille_force_smoke.inp", check_poiseuille),
    ("generic_no_benchmark", None, "generic_smoke.inp", check_generic),
    ("open_faces", "OPENFACES", "open_faces_smoke.inp", check_open_faces),
)

# The single-step oracle as a smoke case (Taylor-Green 32^3, 10 steps, body force along x, the
# moments of the last two steps in the restart file): selected by default only in its scope
# (oracle_scope), so the default selection of the suite is unchanged.
ORACLE_CASE = ("fused_step_oracle", "TAYLORGREEN", "taylorgreen_smoke.inp", check_oracle)
ORACLE_INPUT = {"nsteps": "10", "lwriterestart": ".true.", "lrestart_full": ".true.", "fx": "1.0e-6"}

# Restart split checks (docs/RESTART.md): for these cases the run also writes its restart file,
# and two more runs with the same binary, LEG1 (n1 steps) and LEG2 (a copy of LEG1's directory
# that restarts from it, n2 steps), must end with the same restart file and the same .dat files
# (all of them but time.dat, which holds timings), byte for byte; the file named here must be
# among them. Every split is even, so the newest state of LEG2 is in the same buffer as in the
# uninterrupted run (plot_poiseuille.dat is written from that buffer). The Taylor-Green case
# also checks a refusal: LEG2 with another grid must stop with a nonzero status and the grid
# message, and leave every file of its directory unchanged. The case without DOBENCHMARK writes no
# .dat file: its RAW frames (output/out_*.raw) must be the same byte for byte instead.
SPLITS = {"taylor_green": (14, 16, "taylorgreen.dat"),
          "lamb_oscillation": (8, 12, "lamb.dat"),
          "laplace_csf": (12, 8, "laplace.dat"),
          "poiseuille_force": (46, 54, "plot_poiseuille.dat"),
          "generic_no_benchmark": (10, 10, None)}


def checksums(directory):
    """md5 of every file below directory (relative paths)."""
    import hashlib
    return {str(path.relative_to(directory)): hashlib.md5(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def set_input(text, **values):
    """Set variables of the simulation namelist (added before its &end if absent)."""
    for name, value in values.items():
        pattern = re.compile(r"(?im)^([ \t]*){}[ \t]*=[^\n]*$".format(name))
        text, count = pattern.subn(r"\g<1>{}={}".format(name, value), text, count=1)
        if not count:
            text = text.replace("&end", " {}={}\n&end".format(name, value), 1)
    return text


def check_no_fp_exception(log, what):
    """nvfortran reports at STOP the IEEE flags that are signaling. The serial build has no MPI
    library (whose initialization raises invalid and divide-by-zero), so any of these flags is raised
    by LBFAST itself. Other compilers word the report differently; then nothing is checked."""
    if MPI_ARGS is not None and MPI_ARGS.mpi_procs > 1:
        return   # the MPI library raises flags of its own (UCX at MPI_Init): not LBFAST's
    flags = sorted(set(re.findall(r"ieee_(invalid|divide_by_zero|overflow) is signaling",
                                  log.read_text(errors="replace"))))
    if flags:
        raise RuntimeError("{}: IEEE {} signaling at the end of the run".format(what, ", ".join(flags)))


# Refusals of radius in the benchmark builds (O13): LAPLACE needs it only when its droplet is the
# initial state (a fresh run); LAMBTEST uses it in every run (the theoretical period of the final
# comparison), so a restart without a valid radius is refused too, with the run directory unchanged.
RADIUS_REFUSALS = {
    "laplace_csf": (False, "ERROR: input: radius (fluid) must be > 0 and finite: it is the radius "
                           "of the benchmark droplet of the initial state"),
    "lamb_oscillation": (True, "ERROR: input: radius (fluid) must be > 0 and finite: it is the "
                               "equivalent radius of the droplet of LAMBTEST"),
}


def check_radius_refusals(name, case_dir, binary, input_name, steps):
    restart, line = RADIUS_REFUSALS[name]
    text = (case_dir / input_name).read_text()
    directory = case_dir / "radius_refusal"
    if directory.exists():
        shutil.rmtree(str(directory))
    if restart:
        shutil.copytree(str(case_dir / "restart_leg1"), str(directory))
        deck = set_input(text, nsteps=steps, lrestart=".true.", radius="0.0")
    else:
        directory.mkdir()
        deck = set_input(text, radius="0.0")
    (directory / input_name).write_text(deck)
    before = checksums(directory)
    log = case_dir / "radius_refusal.log"
    code = command(solver(binary, input_name), directory, log)
    found = any(row.startswith(line) for row in log.read_text(errors="replace").splitlines())
    if code == 0 or not found or checksums(directory) != before:
        raise RuntimeError("radius refusal: status {}, message {}, files unchanged {}".format(
            code, found, checksums(directory) == before))
    return "radius = 0 refused{}".format(" at a restart" if restart else " in a fresh run")


def check_restart_split(name, case_dir, binary, input_name):
    n1, n2, data_name = SPLITS[name]
    text = (case_dir / input_name).read_text()
    legs = (("restart_leg1", n1, {}), ("restart_leg2", n2, {"lrestart": ".true."}))
    for leg, steps, extra in legs:
        directory = case_dir / leg
        if directory.exists():
            shutil.rmtree(str(directory))
        if leg == "restart_leg1":
            directory.mkdir()
        else:
            shutil.copytree(str(case_dir / "restart_leg1"), str(directory))
        leg_text = set_input(text, nsteps=steps, **extra)
        if leg == "restart_leg2" and name == "generic_no_benchmark":
            # radius is not required at a restart: the file replaces every field that the
            # generic initial condition computes from it (O7), so LEG2 runs without it
            leg_text = remove_input(leg_text, "radius")
        if leg == "restart_leg2" and name == "laplace_csf":
            # nor in a benchmark build whose diagnostics do not use it (O13): the sphere of the
            # initial condition is replaced by the file, and LEG2 with radius = 0 must neither
            # divide by it nor change anything
            leg_text = set_input(leg_text, radius="0.0")
        (directory / input_name).write_text(leg_text)
        code = command(solver(binary, input_name), directory, directory / "run.log")
        if code:
            raise RuntimeError("restart split: {} exited with status {}".format(leg, code))
        if leg == "restart_leg2" and name == "laplace_csf":
            check_no_fp_exception(directory / "run.log", "restart split: LEG2 with radius = 0")
    for directory in (case_dir, case_dir / "restart_leg1", case_dir / "restart_leg2"):
        if (directory / "output" / "restart.raw.tmp").exists():
            raise RuntimeError("restart split: restart.raw.tmp left in " + str(directory))
    reference = (case_dir / "output" / "restart.raw").read_bytes()
    if (case_dir / "restart_leg2" / "output" / "restart.raw").read_bytes() != reference:
        raise RuntimeError("restart split: the restart file of LEG2 differs from the reference")
    names = sorted(path.name for path in case_dir.glob("*.dat") if path.name != "time.dat")
    if data_name is None:
        names = sorted("output/" + path.name for path in (case_dir / "output").glob("out_*.raw"))
        if not names:
            raise RuntimeError("restart split: the reference wrote no RAW frame")
    elif data_name not in names:
        raise RuntimeError("restart split: the reference wrote no " + data_name)
    for name_dat in names:
        other = case_dir / "restart_leg2" / name_dat
        if not other.exists() or other.read_bytes() != (case_dir / name_dat).read_bytes():
            raise RuntimeError("restart split: {} of LEG2 differs from the reference".format(name_dat))
    detail = "restart split {}+{} identical ({})".format(n1, n2, " ".join(names))
    if name == "generic_no_benchmark":
        detail += ", LEG2 without radius"
    if name == "laplace_csf":
        detail += ", LEG2 with radius = 0 (no division by zero)"
    if name in RADIUS_REFUSALS:
        detail += ", " + check_radius_refusals(name, case_dir, binary, input_name, n2)
    if name == "taylor_green" and MPI_ARGS is not None and MPI_ARGS.mpi_procs > 1 and \
            (40 % MPI_ARGS.decomposition[0] or (40 // MPI_ARGS.decomposition[0]) % 8):
        detail += ", refusal on another grid not checked (lx = 40 cannot be cut into 8-node tiles by {})".format(
            "x".join(str(v) for v in MPI_ARGS.decomposition))
    elif name == "taylor_green":
        directory = case_dir / "restart_refusal"
        if directory.exists():
            shutil.rmtree(str(directory))
        shutil.copytree(str(case_dir / "restart_leg1"), str(directory))
        (directory / input_name).write_text(set_input(text, nsteps=n2, lrestart=".true.", lx=40))
        before = checksums(directory)
        code = command(solver(binary, input_name), directory, case_dir / "restart_refusal.log")
        log = (case_dir / "restart_refusal.log").read_text(errors="replace")
        line = ("RESTART ERROR: output/restart.raw: grid 32 32 32 differs from the input grid "
                "40 32 32")
        if code == 0 or line not in log.splitlines() or checksums(directory) != before:
            raise RuntimeError("restart refusal: status {}, grid message {}, files unchanged {}".format(
                code, line in log.splitlines(), checksums(directory) == before))
        detail += ", refusal on another grid"
    return detail


# Makefile and CMakeLists.txt must build the same solver: same sources and
# flags, and byte-identical output of the Laplace case (tests/check_build_systems.py).
BUILD_CHECK = ("build_systems", "LAPLACE", "laplace_smoke.inp")


def solver(binary, input_name):
    """The command line of a run: the executable alone, or through the MPI launcher with the
    decomposition (--mpi-procs, --decomposition, --launcher)."""
    if MPI_ARGS is not None and MPI_ARGS.mpi_procs > 1:
        from validation_mpi import solver_command
        return solver_command(MPI_ARGS, binary, input_name)
    return [str(binary), input_name]


def command(arguments, directory, log=None):
    print("+ " + " ".join(arguments), flush=True)
    if log is None:
        return subprocess.run(arguments, cwd=str(directory), check=False).returncode
    with log.open("w") as stream:
        return subprocess.run(arguments, cwd=str(directory), stdout=stream,
                              stderr=subprocess.STDOUT, check=False).returncode


def write_summary(path, results):
    fields = ("case", "status", "seconds", "metric", "detail")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def run_build_check(root, tests, output, original, args):
    """Compare the make and CMake builds of the Laplace configuration."""
    name, macro, input_name = BUILD_CHECK
    start = time.monotonic()
    status, detail = "FAIL", ""
    if shutil.which("cmake") is None:
        status, detail = suite_config.NOT_RUN, "cmake not found"
    else:
        sys.path.insert(0, str(tests))
        import check_build_systems
        try:
            (root / "defines.h").write_text(configure(original, macro))
            failures = check_build_systems.check(
                root, output / name, args.make_target, args.gpu_cc,
                tests / "inputs" / input_name)
            if failures:
                detail = "; ".join(failures)
            else:
                status, detail = "PASS", "same sources, flags and output"
        except Exception as error:
            detail = str(error)
    return {"case": name, "status": status,
            "seconds": "{:.3f}".format(time.monotonic() - start),
            "metric": "", "detail": detail}


def main():
    global CONFIG, MPI_ARGS
    tests = Path(__file__).resolve().parent
    root = tests.parent
    sys.path.insert(0, str(root))
    from validation_mpi import add_mpi_arguments, validate_local_tiles, validate_mpi_arguments
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-cc", default="80")
    parser.add_argument("--make-target", default="nvfortran")
    parser.add_argument("--case", action="append",
                        choices=[case[0] for case in CASES] + [ORACLE_CASE[0], BUILD_CHECK[0]])
    parser.add_argument("--keep-results", action="store_true")
    suite_config.add_config_arguments(parser)
    add_mpi_arguments(parser)
    args = parser.parse_args()
    validate_mpi_arguments(args)
    CONFIG = suite_config.resolve(args, DEFAULTS)
    MPI_ARGS = args
    scope = oracle_scope(CONFIG)
    candidates = list(CASES) + [ORACLE_CASE]
    if args.case:
        selected = [case for case in candidates if case[0] in args.case]
    else:
        selected = [case for case in CASES] + ([ORACLE_CASE] if scope is None else [])
    if args.components:
        selected = [case for case in selected if TRAITS[case[0]][0] == int(args.components)]
    build_check = (not args.case or BUILD_CHECK[0] in args.case) and args.components != "1"
    if CONFIG["changed"] or args.mpi_procs > 1:
        print("configuration: {}; ranks {}{}".format(
            suite_config.describe(CONFIG), args.mpi_procs,
            " ({})".format("x".join(str(v) for v in args.decomposition)) if args.decomposition else ""),
            flush=True)
    if scope is not None and ORACLE_CASE not in selected:
        print("fused_step_oracle not selected: outside its scope, {}".format(scope), flush=True)

    defines = root / "defines.h"
    binary = root / "main.x"
    output = tests / "results"
    if output.exists() and not args.keep_results:
        shutil.rmtree(str(output))
    output.mkdir(parents=True, exist_ok=True)
    original = defines.read_text()
    results = []
    try:
        for name, macro, input_name, checker in selected:
            start = time.monotonic()
            status, metric, detail = "FAIL", float("nan"), ""
            case_dir = output / name
            case_dir.mkdir(parents=True, exist_ok=True)
            local_input = case_dir / input_name
            shutil.copy2(str(tests / "inputs" / input_name), str(local_input))
            if name in SPLITS:
                local_input.write_text(set_input(local_input.read_text(), lwriterestart=".true."))
            if name == ORACLE_CASE[0]:
                local_input.write_text(set_input(local_input.read_text(), **ORACLE_INPUT))
            if name == "open_faces" and storage_kind() == 2:
                local_input.write_text(set_input(local_input.read_text(), **OPEN_INPUT_FP16))
            refusal = suite_config.expected_refusal(CONFIG, *TRAITS[name],
                                                    lattices=suite_config.cpp_lattices(root))
            try:
                if name == ORACLE_CASE[0] and scope is not None:
                    status = suite_config.NOT_RUN
                    raise RuntimeError("outside the scope of the oracle: " + scope)
                if args.mpi_procs > 1:
                    try:
                        validate_local_tiles(local_input, args.decomposition)
                    except SystemExit as error:
                        status = suite_config.NOT_RUN
                        raise RuntimeError("grid and decomposition: {}".format(error))
                defines.write_text(configure(original, macro))
                if command(["make", "clean"], root):
                    raise RuntimeError("make clean failed")
                build_log = case_dir / "build.log"
                if binary.exists():
                    binary.unlink()   # make clean keeps main.x: a refused build must not find one
                code = command(["make", args.make_target, "GPUCC=" + args.gpu_cc] +
                               suite_config.make_arguments(CONFIG), root, build_log)
                if refusal is not None and refusal[0] == "build":
                    detail = suite_config.check_build_refusal(
                        code, binary.exists(), build_log.read_text(errors="replace"), refusal[1])
                    status = "REFUSED"
                    raise StopIteration
                if code:
                    raise RuntimeError("build failed; see {}".format(build_log))
                if name == "open_faces":
                    write_uniform_fields(case_dir, input_name)
                log = case_dir / "run.log"
                code = command(solver(binary, local_input.name), case_dir, log)
                if refusal is not None:
                    detail = suite_config.check_run_refusal(
                        code, log.read_text(errors="replace"), refusal[1])
                    status = "REFUSED"
                    raise StopIteration
                if code:
                    raise RuntimeError("solver exited with status {}; see {}".format(code, log))
                if re.search(r"CUDA error|segmentation fault|floating invalid",
                             log.read_text(errors="replace"), re.I):
                    raise RuntimeError("runtime error marker found in run.log")
                detail, metric = checker(case_dir)
                if name in SPLITS:
                    detail += "; " + check_restart_split(name, case_dir, binary, input_name)
                if macro is None:
                    detail += "; " + check_refusals(case_dir, binary, input_name)
                    detail += "; " + check_lreadinit(case_dir, binary, input_name)
                if name == "open_faces":
                    detail += "; " + check_open_face_refusal(case_dir, binary, input_name)
                status = "PASS"
            except StopIteration:
                pass
            except Exception as error:
                detail = str(error)
                if status != suite_config.NOT_RUN:
                    status = "FAIL"
            results.append({"case": name, "status": status,
                            "seconds": "{:.3f}".format(time.monotonic() - start),
                            "metric": "{:.12e}".format(metric) if math.isfinite(metric) else "",
                            "detail": detail})
            print("{:<7} {:<20} {}".format(status, name, detail) if len(status) > 5 else
                  "{:<5} {:<20} {}".format(status, name, detail), flush=True)
        if build_check:
            if CONFIG["changed"] or args.mpi_procs > 1:
                results.append({"case": BUILD_CHECK[0], "status": suite_config.NOT_RUN, "seconds": "0.000",
                                "metric": "", "detail": "the make/CMake comparison "
                                "(check_build_systems.py) runs with the default configuration only"})
            else:
                results.append(run_build_check(root, tests, output, original, args))
            print(("{:<7} {:<20} {}" if len(results[-1]["status"]) > 5 else "{:<5} {:<20} {}").format(
                results[-1]["status"], BUILD_CHECK[0],
                                             results[-1]["detail"]), flush=True)
    finally:
        defines.write_text(original)
        command(["make", "clean"], root)
        if binary.exists():
            binary.unlink()
        write_summary(output / "smoke_test_results.csv", results)

    passed = sum(result["status"] == "PASS" for result in results)
    refused = sum(result["status"] == "REFUSED" for result in results)
    skipped = sum(result["status"] == suite_config.NOT_RUN for result in results)
    failed = len(results) - passed - refused - skipped
    print("\n{} passed, {} failed{}{}".format(
        passed, failed, ", {} refused as expected".format(refused) if refused else "",
        ", {} not run".format(skipped) if skipped else ""))
    print("results={}".format(output / "smoke_test_results.csv"))
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
