#!/usr/bin/env python3
"""Quantitative decomposition tests: each configuration on several MPI process grids against the
same configuration on one rank (docs/DECOMPOSITION_TESTS.md).

  python3 tests/run_decomposition_tests.py                     # smoke tier (default), 2 GPUs
  python3 tests/run_decomposition_tests.py --tier extended     # every configuration, 4 GPUs

Five categories, reported apart:
  TRANSPORT      tests/mpi_datatype_probe.F90 on two ranks: the MPI datatypes of the halo
                 exchanges (2-byte storage type, MPI_REAL, MPI_DOUBLE_PRECISION, MPI_INTEGER1)
                 have the size of one element, and every binary16 pattern, binary32 and binary64
                 patterns of every exponent (NaNs, subnormals, infinities) and every int8 value
                 arrive bit for bit, with the byte count expected.
  DECOMPOSITION  the run on a process grid against the run on one rank: every array and the solid
                 mask of output/restart.raw (written whole, lrestart_full) and every RAW frame,
                 bit for bit.
  RESTART        a checkpoint written on one grid and continued on another against the
                 uninterrupted one-rank run, bit for bit (restart arrays, mask, RAW frames).
  NEGATIVE       the same comparison with a build whose halo messages of the moments are empty
                 (the effect of the MPI_REAL2 defect, reproduced in a scratch copy of the sources):
                 the comparison must FAIL; if it passed, the tests could not see a missing halo
                 exchange and the whole report is FAIL.
  STABILITY      exit status 0, the step reached, every value of the restart arrays and frames
                 finite.
For every grid the fields (DECOMPOSITION), the .xdmf metadata (METADATA) and the .dat diagnostics
(DIAGNOSTICS) have separate verdicts.
Accuracy against analytic solutions is not judged here (tests/run_full_validation.py).

Why bit for bit. A node is updated from its neighbours only, the halo messages carry the stored
values unchanged (contiguous MPI datatypes of the storage kind), and in the cases below no global
reduction feeds back into the fields: the state does not depend on the process grid, in every
precision, the 2-byte storage included. One differing bit is a FAIL. Cases in which a global sum
feeds back into the fields (llagrange, BCPHIFLUX, the initial condition of LAMBTEST) are not in
the matrix: their state depends on the order of the sum over the ranks (the metric for them is
defined in docs/DECOMPOSITION_TESTS.md, section 5, and not yet implemented).

A run is not counted as valid because it ended: a PASS needs the comparison of a restart file
with all its arrays and of the RAW frames, and the one-rank state must have changed from the
initial one (otherwise a missing halo exchange could not change anything).

Diagnostics and metadata. The .dat files hold global sums (the Taylor-Green energy, the Laplace
pressure jump, ...), whose last digits depend on the order of the reduction over the ranks: their
largest difference, relative to the largest value of its column, is reported, and it never decides a PASS; another number of rows or
columns, or another step column, is a DIAGNOSTICS FAIL. The .xdmf files (metadata: global dimensions,
type and file name) must have the same content: the writer of one rank puts Endian="Little" in them
(the plane writer with a line break before the value), the MPI-IO writer of several ranks no Endian
attribute, which XDMF reads as the native order, the same on a little-endian host; such a difference is
reported as equivalent, any other one (another dimension, type or byte order) is a METADATA FAIL. time.dat
and the logs are not compared.

Every configuration is built with an MPI Make target (default nvfortran-mpi) in its own copy of
the sources (OUTPUT/build/NAME): the repository and its defines.h are not modified. Every run is
launched through the MPI launcher, the one-rank reference included. One rank per GPU: the grids of
the smoke tier need 2 GPUs, those of the extended tier up to 4 (--max-ranks). Exit status 0 when
every test of the tier passes and the negative control fails as it must.
"""

import argparse
import concurrent.futures
import csv
import math
import os
import random
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from array import array
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(ROOT))
import restart_v2  # noqa: E402
import suite_config  # noqa: E402

PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT RUN"
CASE_MACROS = ("LAPLACE", "CAPILLARYWAVE", "LAMBTEST", "TAYLORGREEN", "POISEUILLE",
               "POISEUILLESTARTREST", "TWOPOISEUILLE", "VELUNIFORMV")
COMMON = {"lwriterestart": ".true.", "lrestart_full": ".true.", "lraw": ".true.",
          "lprint": ".true.", "lvtk": ".false.", "lrestart": ".false."}

# Cases: the benchmark macro (None: ordinary run without DOBENCHMARK; OBSTACLE: DOBENCHMARK with
# INTERNAL_OBSTACLES and no selector, as tests/run_obstacle_decomposition.py; OPENFACES: one
# component with INTERNAL_OBSTACLES and open faces), the input of tests/inputs, the components, the
# input edits, the files written next to the input.
CASES = {
    "tg": {"macro": "TAYLORGREEN", "input": "taylorgreen_smoke.inp", "components": 1,
           "edits": {"nsteps": "40", "stamp": "20", "stamp_term": "10",
                     "fx": "1.0e-6", "fy": "-2.0e-6", "fz": "3.0e-6"},
           "doc": "Taylor-Green 32^3 with a body force along x, y and z, 40 steps"},
    "rnd": {"macro": "TAYLORGREEN", "input": "taylorgreen_smoke.inp", "components": 1,
            "files": "random", "edits": {"nsteps": "20", "stamp": "10", "stamp_term": "10",
                                         "lreadinit": ".true.", "fx": "1.0e-5",
                                         "fy": "-2.0e-5", "fz": "3.0e-5"},
            "doc": "random p*, u, v, w read from RAW files (lreadinit), force along x, y, z, 20 steps"},
    "lap": {"macro": "LAPLACE", "input": "laplace_smoke.inp", "components": 2,
            "edits": {"nsteps": "40", "stamp": "20", "stamp_term": "10"},
            "doc": "static drop (Laplace), two components, CSF, 32^3, 40 steps"},
    "gen": {"macro": None, "input": "generic_smoke.inp", "components": 2,
            "edits": {"nsteps": "40", "stamp": "20", "stamp_term": "10"},
            "doc": "two moving droplets without DOBENCHMARK, 48x32x32, 40 steps"},
    "cap": {"macro": "CAPILLARYWAVE", "input": "capillary_wave_smoke.inp", "components": 2,
            "edits": {"nsteps": "40", "stamp": "20", "stamp_term": "10"},
            "doc": "planar capillary wave, 32x64x8, 40 steps"},
    "obs": {"macro": "OBSTACLE", "input": "obstacle_decomposition.inp", "components": 2,
            "files": "obstacle", "edits": {"nsteps": "20", "stamp": "10", "stamp_term": "10",
                                           "stamp2D": "1000000"},
            "doc": "two components, a solid block on the rank cuts, walls on z, contact angle 60, 20 steps"},
    "poi": {"macro": "POISEUILLE", "input": "poiseuille_force_smoke.inp", "components": 1,
            "edits": {"nsteps": "100", "stamp": "50", "stamp_term": "50"},
            "doc": "forced Poiseuille flow between walls, 16x8x16, 100 steps"},
    "of": {"macro": "OPENFACES", "input": "open_faces_smoke.inp", "components": 1,
           "files": "stream", "edits": {"lx": "32", "ly": "32", "lz": "16", "iprobe": "16",
                                        "jprobe": "16", "kprobe": "8", "nsteps": "60",
                                        "stamp": "20", "stamp_term": "20"},
           "doc": "open faces (inlets x-, y-, outlets x+, y+), a perturbed oblique stream read "
                  "from RAW files, 32x32x16, 60 steps"},
}

# Configurations: (case, LATTICE, HIGHORDER, PRC, STRPRC); MIXEDPRC when STRPRC differs from PRC
SMOKE = (("tg", "19", False, "4", "4"), ("lap", "27", True, "8", "8"),
         ("lap", "27", True, "8", "2"))
EXTENDED = SMOKE + (
    ("tg", "19", False, "8", "8"), ("tg", "19", False, "8", "4"), ("tg", "19", False, "8", "2"),
    ("tg", "19", False, "4", "2"), ("tg", "27", True, "8", "8"), ("tg", "27", True, "8", "2"),
    ("tg", "27", False, "4", "4"), ("tg", "15", False, "4", "4"),
    ("rnd", "19", False, "4", "4"), ("rnd", "19", False, "4", "2"), ("rnd", "27", True, "8", "2"),
    ("lap", "19", False, "4", "4"), ("lap", "27", True, "8", "4"),
    ("gen", "27", True, "8", "8"), ("gen", "27", True, "8", "2"),
    ("cap", "27", True, "8", "8"),
    ("obs", "27", True, "8", "8"), ("obs", "27", True, "8", "2"),
    ("poi", "27", True, "8", "8"), ("poi", "27", True, "8", "2"),
    ("of", "27", True, "8", "8"), ("of", "27", True, "8", "2"))
LAYOUTS = {"smoke": ((1, 1, 2), (2, 1, 1)),
           "extended": ((1, 1, 2), (2, 1, 1), (1, 2, 1), (2, 2, 1), (1, 2, 2), (1, 1, 4))}
# Restart across grids: (configuration, grid of the first half, grid of the second half)
RESTARTS = {"smoke": ((SMOKE[0], (1, 1, 2), (2, 1, 1)),),
            "extended": ((SMOKE[0], (1, 1, 2), (2, 1, 1)), (SMOKE[0], (1, 1, 1), (2, 2, 1)),
                         (("tg", "19", False, "4", "2"), (2, 2, 1), (1, 1, 2)),
                         (("lap", "27", True, "8", "2"), (1, 1, 1), (1, 2, 2)),
                         (("obs", "27", True, "8", "8"), (2, 1, 1), (1, 1, 2)))}
NEGATIVE = (("tg", "19", False, "4", "4"), (1, 1, 2))
# The negative control: the halo datatypes of the moments (family b) built with 0 elements, so their
# messages move nothing, as with the 2-byte MPI_REAL2 of size 0 before 2026-12; the start-up checks
# of the datatypes still pass (the size of a type of 0 elements is 0 bytes, as expected for it).
NEGATIVE_PATCH = ("call create_halo_type(b_num_extr(l),STRMPIREAL",
                  "call create_halo_type(0*b_num_extr(l),STRMPIREAL")


def cname(cfg):
    case, lattice, ho, prc, strprc = cfg
    return "{}_q{}{}_p{}s{}".format(case, lattice, "ho" if ho else "", prc, strprc)


def gname(dims):
    return "x".join(str(d) for d in dims)


def bkey(cfg):
    """Configurations that differ only in the input share a build."""
    case, lattice, ho, prc, strprc = cfg
    return "{}_q{}{}_p{}s{}".format(CASES[case]["macro"] or "GENERIC", lattice, "ho" if ho else "",
                                    prc, strprc)


FLUID = {"fx", "fy", "fz", "visc1", "visc2", "uwall", "radius", "width", "center", "tau_diff",
         "sigma", "wettab_r", "wettab_b", "llagrange", "lagrange_every", "phase_link_closure",
         "rho_r", "rho_b"}


def set_input(text, **values):
    """Replace the line NAME=... of the input, or add it at the end of its namelist (fluid for
    the names of FLUID, simulation otherwise)."""
    for key, value in values.items():
        pattern = re.compile(r"(?im)^([ \t]*){}[ \t]*=[^\n]*$".format(re.escape(key)))
        if pattern.search(text):
            text = pattern.sub(lambda m: "{}{}={}".format(m.group(1), key, value), text, count=1)
            continue
        owner = re.search(r"(?im)^[ \t]*&{}\b".format("fluid" if key in FLUID else "simulation"), text)
        if owner is None:
            raise RuntimeError("input without the namelist of {}".format(key))
        end = re.compile(r"(?im)^[ \t]*&end").search(text, owner.end())
        text = text[:end.start()] + "   {}={}\n".format(key, value) + text[end.start():]
    return text


def configure(original, cfg):
    case, lattice, ho, prc, strprc = cfg
    config = {"lattice": lattice, "highorder": ho, "prc": prc, "strprc": strprc,
              "mixedprc": prc != strprc}
    text = suite_config.apply_macros(original, config)
    macro = CASES[case]["macro"]
    one = CASES[case]["components"] == 1
    selected = macro if macro not in (None, "OBSTACLE", "OPENFACES") else None
    sm = suite_config.set_macro
    text = sm(text, "DOBENCHMARK", enabled=macro not in (None, "OPENFACES"))
    text = sm(text, "USEGNUPLOT", enabled=False)
    for name in CASE_MACROS:
        text = sm(text, name, enabled=(name == selected or
                                       (name == "POISEUILLESTARTREST" and selected == "POISEUILLE")))
    for name in ("TWOCOMPONENT", "DENSRATIO", "CSF"):
        text = sm(text, name, enabled=not one)
    text = sm(text, "INTERNAL_OBSTACLES", enabled=macro in ("OBSTACLE", "OPENFACES"))
    return sm(text, "PRINTPHI", enabled=not one)


def grid_of(text):
    return [int(re.search(r"(?im)^[ \t]*{}[ \t]*=[ \t]*(\d+)".format(n), text).group(1))
            for n in ("lx", "ly", "lz")]


def deck(cfg, **extra):
    case = CASES[cfg[0]]
    text = (TESTS / "inputs" / case["input"]).read_text()
    values = dict(COMMON)
    values.update(case["edits"])
    values.update(extra)
    return set_input(text, **values)


def tiles_ok(text, dims, tile=(8, 8, 8)):
    return all(n % d == 0 and (n // d) % t == 0 for n, d, t in zip(grid_of(text), dims, tile))


def write_files(cfg, directory, text):
    kind = CASES[cfg[0]].get("files")
    lx, ly, lz = grid_of(text)
    n = lx * ly * lz
    if kind == "obstacle":
        from run_obstacle_decomposition import write_isfluid
        write_isfluid(directory / "isfluid.raw")
    elif kind in ("random", "stream"):
        rng = random.Random(7)
        if kind == "random":
            spec = (("rho.raw", 0.0, 1e-3), ("u.raw", 0.0, 0.02), ("v.raw", 0.0, 0.02),
                    ("w.raw", 0.0, 0.02))
        else:
            spec = (("rho.raw", 0.0, 1e-4), ("u.raw", 0.01, 0.002), ("v.raw", 0.005, 0.002),
                    ("w.raw", 0.0, 0.002))
        for name, mean, amp in spec:
            values = array("f", (mean + amp * (2.0 * rng.random() - 1.0) for _ in range(n)))
            (directory / name).write_bytes(values.tobytes())


def command(arguments, directory, log, timeout=None):
    """Run arguments in directory, output to log. The command runs in its own session: on a timeout the
    whole process group is killed (an MPI launcher can be a shell wrapper whose ranks would otherwise
    survive on the GPUs)."""
    with log.open("w") as stream:
        proc = subprocess.Popen(arguments, cwd=str(directory), stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            stream.write("\nTIMEOUT after {} s: process group {} killed\n".format(timeout, proc.pid))
            return 124


def copy_sources(dest):
    if dest.exists():
        shutil.rmtree(str(dest))
    shutil.copytree(str(ROOT), str(dest), ignore=shutil.ignore_patterns(
        ".git", "tests", "docs", "build", "build_*", "*.x", "*.o", "*.mod", "__pycache__",
        "output", "*.raw", "*.dat", "results"))


def build(name, cfg, out, args, patch=None):
    """Build cfg in out/build/name; returns (path of the executable or None, detail)."""
    src = out / "build" / name
    copy_sources(src)
    defines = src / "defines.h"
    defines.write_text(configure(defines.read_text(), cfg))
    if patch is not None:
        mpi = src / "mpi_module.f90"
        text = mpi.read_text()
        if text.count(patch[0]) != 1:
            return None, "negative-control patch not applicable ({} matches)".format(text.count(patch[0]))
        mpi.write_text(text.replace(patch[0], patch[1]))
    log = src / "build.log"
    make = ["make", args.make_target, "GPUCC=" + args.gpu_cc] + args.make_arg
    code = command(["bash", "-c", "make clean > /dev/null 2>&1; " + " ".join(make)], src, log)
    exe = src / "main.x"
    if code or not exe.exists():
        return None, "build failed (status {}); see {}".format(code, log)
    return exe, "built"


def launch(args, binary, directory, dims, input_name):
    nprocs = dims[0] * dims[1] * dims[2]
    flag = "-np" if args.launcher == "mpirun" else "-n"
    cmd = [args.launcher, flag, str(nprocs)] + args.launcher_arg + [str(binary)] + \
        [str(d) for d in dims] + [input_name]
    return command(cmd, directory, directory / "run.log", timeout=args.timeout)


def run_case(args, cfg, binary, directory, dims, text, stage=None):
    """One run in directory (recreated; files of stage copied first). Returns the exit status."""
    if directory.exists():
        shutil.rmtree(str(directory))
    if stage is not None:
        shutil.copytree(str(stage), str(directory))
        (directory / "run.log").unlink()
    else:
        directory.mkdir(parents=True)
        write_files(cfg, directory, text)
    (directory / "run.inp").write_text(text)
    return launch(args, binary, directory, dims, "run.inp")


# ---------------------------------------------------------------------------------- comparisons
def restart_desc(path):
    data = path.read_bytes()
    return data, restart_v2.parse(str(path), data=data)


def finite_count(data, rb, offset, n):
    """Number of non-finite values (exponent all ones) among n reals of rb bytes at offset."""
    if rb == 4:
        values = array("I")
        values.frombytes(data[offset:offset + 4 * n])
        return sum(1 for v in values if v & 0x7F800000 == 0x7F800000)
    values = array("Q")
    values.frombytes(data[offset:offset + 8 * n])
    return sum(1 for v in values if v & 0x7FF0000000000000 == 0x7FF0000000000000)


def compare_restart(ref, other):
    """None if every array and the mask of the two restart files are identical, else a text."""
    da, ma = restart_desc(ref)
    db, mb = restart_desc(other)
    if (ma["lx"], ma["ly"], ma["lz"], ma["rb"]) != (mb["lx"], mb["ly"], mb["lz"], mb["rb"]) or \
            ma["ids"] != mb["ids"] or ma["step"] != mb["step"]:
        return "file layouts or steps differ ({} {} against {} {})".format(
            ma["ids"], ma["step"], mb["ids"], mb["step"])
    n = ma["lx"] * ma["ly"] * ma["lz"]
    rb = ma["rb"]
    code = "f" if rb == 4 else "d"
    bad = []
    for ident, oa, ob in zip(ma["ids"], ma["offsets"], mb["offsets"]):
        xa, xb = da[oa:oa + n * rb], db[ob:ob + n * rb]
        if xa == xb:
            continue
        va, vb = array(code), array(code)
        va.frombytes(xa)
        vb.frombytes(xb)
        nodes = [i for i in range(n) if xa[i * rb:(i + 1) * rb] != xb[i * rb:(i + 1) * rb]]
        scale = max((abs(v) for v in va if math.isfinite(v)), default=0.0) or 1.0
        worst = max((abs(va[i] - vb[i]) for i in nodes if math.isfinite(va[i]) and math.isfinite(vb[i])),
                    default=float("nan"))
        i = nodes[0]
        bad.append("array {}: {} of {} nodes, largest difference {:.2e} of the array scale, first "
                   "node ({},{},{})".format(ident, len(nodes), n, worst / scale, i % ma["lx"] + 1,
                                            (i // ma["lx"]) % ma["ly"] + 1,
                                            i // (ma["lx"] * ma["ly"]) + 1))
    if da[ma["mask_offset"]:ma["mask_offset"] + ma["mask_len"]] != \
            db[mb["mask_offset"]:mb["mask_offset"] + mb["mask_len"]]:
        bad.append("solid mask")
    if not bad:
        return None
    return "{} of {} arrays differ: {}".format(len(bad), len(ma["ids"]), "; ".join(bad[:3]))


def stability(directory, step):
    """None if the run reached step with a finite state, else a text."""
    path = directory / "output" / "restart.raw"
    if not path.exists():
        return "no output/restart.raw"
    data, m = restart_desc(path)
    if m["step"] != step:
        return "restart file at step {}, expected {}".format(m["step"], step)
    n = m["lx"] * m["ly"] * m["lz"]
    nonfinite = sum(finite_count(data, m["rb"], o, n) for o in m["offsets"])
    for frame in sorted((directory / "output").glob("out_*.raw")):
        raw = frame.read_bytes()
        nonfinite += finite_count(raw, 4, 0, len(raw) // 4)
    return None if nonfinite == 0 else "{} non-finite values in the restart arrays and frames".format(nonfinite)


def evolved(directory):
    """True if the newest state differs from the initial one: the last frame of rho (p*, or phi
    with two components) differs from the first."""
    frames = sorted((directory / "output").glob("out_rho_*.raw")) or \
        sorted((directory / "output").glob("out_vel_*.raw"))
    return len(frames) >= 2 and frames[0].read_bytes() != frames[-1].read_bytes()


def xdmf_canonical(path):
    """(elements, endians) of an .xdmf file: every element as (tag, attributes without Endian, text),
    and the Endian values found; None if the file is not XML."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(str(path)).getroot()
    except ET.ParseError:
        return None
    elements, endians = [], set()
    for el in root.iter():
        attrs = {k: " ".join(v.split()) for k, v in el.attrib.items()}
        e = el.attrib.get("Endian")
        if e is not None and e != e.strip():
            endians.add("'{}' (with white space)".format(e.strip()))
        attrs.pop("Endian", None)
        if e is not None and e == e.strip():
            endians.add(e)
        elif e is None:
            endians.add(None)
        elements.append((el.tag, tuple(sorted(attrs.items())), (el.text or "").strip()))
    return elements, endians


def compare_xdmf(a, b):
    """IDENTICAL (same bytes), EQUIVALENT (same content; only the Endian attribute differs, absent,
    Native or the byte order of this host, which are the same order) or DIFFER, with a detail."""
    if a.read_bytes() == b.read_bytes():
        return "IDENTICAL", ""
    ca, cb = xdmf_canonical(a), xdmf_canonical(b)
    if ca is None or cb is None:
        return "DIFFER", "not XML"
    if ca[0] != cb[0]:
        diff = [(x, y) for x, y in zip(ca[0], cb[0]) if x != y]
        if not diff:
            return "DIFFER", "number of elements"
        (tag, xa, _), (_, xb, _) = diff[0]
        da, db_ = dict(xa), dict(xb)
        keys = [k for k in sorted(set(da) | set(db_)) if da.get(k) != db_.get(k)]
        return "DIFFER", "{} {}: '{}' on one rank, '{}' on this grid".format(
            tag, ",".join(keys), ";".join(str(da.get(k)) for k in keys), ";".join(str(db_.get(k)) for k in keys))
    host = "Little" if sys.byteorder == "little" else "Big"
    ok = {None, "Native", host, "'{}' (with white space)".format(host)}
    if (ca[1] | cb[1]) <= ok:
        return "EQUIVALENT", "Endian attribute {} against {} (the same byte order on this host)".format(
            "/".join(sorted(str(e) for e in ca[1])), "/".join(sorted(str(e) for e in cb[1])))
    return "DIFFER", "Endian {} against {}".format(sorted(map(str, ca[1])), sorted(map(str, cb[1])))


def dat_rows(path):
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            rows.append([float(p.replace("D", "E")) for p in parts])
        except ValueError:
            rows.append(parts)
    return rows


def compare_outputs(ref, other):
    """Frames (bit for bit), .xdmf (content), .dat (structure; largest difference relative to the column scale).
    Returns (field problems, metadata problems, diagnostics problems, diagnostics report,
    metadata report, number of .xdmf files compared)."""
    fields, meta, diag, report = [], [], [], []
    fa = sorted(p.relative_to(ref).as_posix() for p in (ref / "output").glob("out_*.raw"))
    fb = sorted(p.relative_to(other).as_posix() for p in (other / "output").glob("out_*.raw"))
    if fa != fb:
        fields.append("frame lists differ ({} against {})".format(len(fa), len(fb)))
    for f in fa:
        if f in fb and (ref / f).read_bytes() != (other / f).read_bytes():
            fields.append("frame " + Path(f).name)
    xa = sorted(p.relative_to(ref).as_posix() for p in ref.rglob("*.xdmf"))
    xb = sorted(p.relative_to(other).as_posix() for p in other.rglob("*.xdmf"))
    if xa != xb:
        meta.append("xdmf lists differ")
    equivalent, nx = {}, 0
    for f in xa:
        if f not in xb:
            continue
        nx += 1
        verdict, detail = compare_xdmf(ref / f, other / f)
        if verdict == "DIFFER":
            meta.append("{}: {}".format(Path(f).name, detail))
        elif verdict == "EQUIVALENT":
            equivalent.setdefault(detail, []).append(Path(f).name)
    metarep = ["{} of {} files equivalent, not identical: {}".format(len(names), nx, detail)
               for detail, names in equivalent.items()]
    for path in sorted(ref.glob("*.dat")):
        if path.name == "time.dat":
            continue
        twin = other / path.name
        if not twin.exists():
            diag.append(path.name + " missing")
            continue
        if path.read_bytes() == twin.read_bytes():
            continue
        ra, rb = dat_rows(path), dat_rows(twin)
        if len(ra) != len(rb) or any(len(a) != len(b) for a, b in zip(ra, rb)):
            diag.append(path.name + ": another number of rows or columns")
            continue
        # per column: the largest |a - b| over the largest |a| of the column (a value near zero, such as
        # a relative mass error of 1e-15, would make a value-by-value ratio meaningless)
        diff, scale = {}, {}
        for a, b in zip(ra, rb):
            if isinstance(a[0], float) and a[0] != b[0]:
                diag.append(path.name + ": another step column")
                break
            for c, (x, y) in enumerate(zip(a, b)):
                if isinstance(x, float) and isinstance(y, float):
                    scale[c] = max(scale.get(c, 0.0), abs(x), abs(y))
                    diff[c] = max(diff.get(c, 0.0), abs(x - y))
                elif x != y:
                    diag.append(path.name + ": text differs")
        worst = max((diff[c] / scale[c] for c in diff if scale[c] > 0), default=0.0)
        report.append("{} {:.1e}".format(path.name, worst))
    return fields, meta, diag, report, metarep, nx


# ---------------------------------------------------------------------------------------- tests
class Report:
    def __init__(self, path):
        self.rows = []
        self.path = path

    def add(self, category, config, grid, status, detail):
        self.rows.append({"category": category, "configuration": config, "grid": grid,
                          "status": status, "detail": detail})
        print("{:<8} {:<13} {:<26} {:<11} {}".format(status, category, config, grid, detail),
              flush=True)

    def write(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("category", "configuration", "grid",
                                                        "status", "detail"))
            writer.writeheader()
            writer.writerows(self.rows)


def transport(args, out, report):
    probe = out / "transport"
    probe.mkdir(parents=True, exist_ok=True)
    code = command([args.mpifc, "-O2", str(TESTS / "mpi_datatype_probe.F90"), "-o", "probe.x"],
                   probe, probe / "build.log")
    if code:
        report.add("TRANSPORT", "mpi_datatype_probe", "2 ranks", FAIL,
                   "probe build failed; see {}".format(probe / "build.log"))
        return
    flag = "-np" if args.launcher == "mpirun" else "-n"
    code = command([args.launcher, flag, "2"] + args.launcher_arg + ["./probe.x"], probe,
                   probe / "run.log", timeout=300)
    text = (probe / "run.log").read_text(errors="replace")
    lines = [line for line in text.splitlines() if line.startswith("PROBE ")]
    checks = [line for line in lines if line.endswith(("IDENTICAL", "DIFFER"))]
    bad = [line for line in checks if line.endswith("DIFFER")]
    ok = code == 0 and "PROBE RESULT: PASS" in text and checks and not bad
    report.add("TRANSPORT", "mpi_datatype_probe", "2 ranks", PASS if ok else FAIL,
               "{} checks bit for bit, {} differ{}".format(len(checks), len(bad),
                                                          ("; " + bad[0][6:150]) if bad else
                                                          ("" if code == 0 else "; status {}".format(code))))
    for line in lines:
        if "report only" in line:
            print("         " + line[6:], flush=True)


def decomposition(args, out, report, cfg, binary, layouts):
    name = cname(cfg)
    base = out / "runs" / name
    text = deck(cfg)
    nsteps = int(re.search(r"(?im)^[ \t]*nsteps[ \t]*=[ \t]*(\d+)", text).group(1))
    code = run_case(args, cfg, binary, base / "1x1x1", (1, 1, 1), text)
    problem = None if code == 0 else "one-rank run exited with status {}".format(code)
    unstable = stability(base / "1x1x1", nsteps) if problem is None else problem
    report.add("STABILITY", name, "1x1x1", PASS if unstable is None else FAIL, unstable or
               "status 0, step {}, every value finite".format(nsteps))
    if problem is not None:
        report.add("DECOMPOSITION", name, "all", FAIL, problem)
        return
    if not evolved(base / "1x1x1"):
        report.add("DECOMPOSITION", name, "all", FAIL,
                   "the one-rank state did not change: the comparison could not see a halo")
        return
    for dims in layouts:
        grid = gname(dims)
        if dims[0] * dims[1] * dims[2] > args.max_ranks:
            report.add("DECOMPOSITION", name, grid, NOT_RUN, "more ranks than --max-ranks")
            continue
        if not tiles_ok(text, dims):
            report.add("DECOMPOSITION", name, grid, NOT_RUN,
                       "the grid {} does not cut into 8x8x8 tiles".format("x".join(map(str, grid_of(text)))))
            continue
        d = base / grid
        code = run_case(args, cfg, binary, d, dims, text)
        if code:
            report.add("DECOMPOSITION", name, grid, FAIL, "run exited with status {}; see {}".format(code, d / "run.log"))
            continue
        unstable = stability(d, nsteps)
        report.add("STABILITY", name, grid, PASS if unstable is None else FAIL, unstable or
                   "status 0, step {}, every value finite".format(nsteps))
        field = compare_restart(base / "1x1x1" / "output" / "restart.raw", d / "output" / "restart.raw")
        frames, meta, diag, rep, metarep, nx = compare_outputs(base / "1x1x1", d)
        problems = ([field] if field else []) + frames
        nframes = len(list((d / "output").glob("out_*.raw")))
        report.add("DECOMPOSITION", name, grid, PASS if not problems else FAIL,
                   "restart arrays, mask and {} frames bit for bit".format(nframes)
                   if not problems else "; ".join(problems)[:600])
        report.add("METADATA", name, grid, PASS if not meta else FAIL,
                   ("{} .xdmf files: same content{}".format(nx, ("; " + "; ".join(metarep)) if metarep else ", identical")
                    if not meta else "; ".join(meta)[:600]))
        report.add("DIAGNOSTICS", name, grid, PASS if not diag else FAIL,
                   ("same rows, columns and steps; values (order of the global sums, not judged): {}".format(
                       ", ".join(rep) or "identical") if not diag else "; ".join(diag)[:600]))


def restart_test(args, out, report, cfg, binary, first, second):
    name = cname(cfg)
    base = out / "runs" / name
    text = deck(cfg)
    nsteps = int(re.search(r"(?im)^[ \t]*nsteps[ \t]*=[ \t]*(\d+)", text).group(1))
    half = nsteps // 2
    if half % 2:
        half -= 1   # the steps run in pairs: an even first half
    grid = "{} -> {}".format(gname(first), gname(second))
    if not (base / "1x1x1" / "output" / "restart.raw").exists():
        report.add("RESTART", name, grid, FAIL, "no one-rank reference")
        return
    for dims in (first, second):
        if dims[0] * dims[1] * dims[2] > args.max_ranks or not tiles_ok(text, dims):
            report.add("RESTART", name, grid, NOT_RUN, "grid not admitted (ranks or tiles)")
            return
    d1 = out / "restart" / name / "leg1"
    d2 = out / "restart" / name / "leg2"
    code = run_case(args, cfg, binary, d1, first, set_input(text, nsteps=str(half)))
    if code == 0:
        code = run_case(args, cfg, binary, d2, second, set_input(text, nsteps=str(nsteps - half),
                                                                 lrestart=".true."), stage=d1)
    if code:
        report.add("RESTART", name, grid, FAIL, "run exited with status {}".format(code))
        return
    field = compare_restart(base / "1x1x1" / "output" / "restart.raw", d2 / "output" / "restart.raw")
    ref = {p.name: p for p in (base / "1x1x1" / "output").glob("out_*.raw")}
    mine = {p.name: p for p in (d2 / "output").glob("out_*.raw")}
    common = sorted(set(ref) & set(mine))
    diff = [f for f in common if ref[f].read_bytes() != mine[f].read_bytes()]
    last = max(ref) if ref else None
    problems = ([field] if field else []) + (["frame " + f for f in diff]) + \
        (["last frame {} missing".format(last)] if last and last not in mine else [])
    report.add("RESTART", name, grid, PASS if not problems else FAIL,
               "{} steps on {} then {} on {}: restart arrays, mask and {} frames equal to the "
               "uninterrupted one-rank run bit for bit".format(half, gname(first), nsteps - half,
                                                               gname(second), len(common))
               if not problems else "; ".join(problems)[:600])


def negative(args, out, report, binary):
    cfg, dims = NEGATIVE
    name = cname(cfg) + "_negative"
    base = out / "runs" / name
    text = deck(cfg)
    ref = out / "runs" / cname(cfg) / "1x1x1"
    if not (ref / "output" / "restart.raw").exists():
        code = run_case(args, cfg, binary["ref"], base / "1x1x1", (1, 1, 1), text)
        ref = base / "1x1x1"
        if code:
            report.add("NEGATIVE", name, gname(dims), FAIL, "reference run failed")
            return False
    d = base / gname(dims)
    code = run_case(args, cfg, binary["neg"], d, dims, text)
    field = compare_restart(ref / "output" / "restart.raw", d / "output" / "restart.raw") \
        if (d / "output" / "restart.raw").exists() else "no restart file"
    detected = field is not None
    report.add("NEGATIVE", name, gname(dims), PASS if detected else FAIL,
               ("halo messages of the moments emptied in a scratch copy: the run {} (status {}), and "
                "the comparison FAILS as it must: {}".format(
                    "ended normally" if code == 0 else "stopped", code, field[:300]))
               if detected else "the emptied halo messages were NOT detected: the comparison is blind")
    return detected


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=("smoke", "extended"), default="smoke")
    parser.add_argument("--config", action="append", default=[],
                        help="run only the configurations whose name contains this text "
                             "(for instance tg_q19 or p8s2), repeatable")
    parser.add_argument("--max-ranks", type=int, default=None,
                        help="largest number of ranks of a grid (default: 2 smoke, 4 extended)")
    parser.add_argument("--gpu-cc", default="80")
    parser.add_argument("--make-target", default="nvfortran-mpi")
    parser.add_argument("--make-arg", action="append", default=[], metavar="NAME=VALUE",
                        help="further make argument, repeatable (for instance LBFAST_BACKEND=cuda_cpp)")
    parser.add_argument("--mpifc", default="mpif90", help="MPI Fortran compiler of the probe")
    parser.add_argument("--launcher", choices=("mpirun", "srun"), default="mpirun")
    parser.add_argument("--launcher-arg", action="append", default=[],
                        help="further launcher argument, repeatable (for instance --bind-to none)")
    parser.add_argument("--build-jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per run")
    parser.add_argument("--no-negative", action="store_true",
                        help="skip the negative control (the report then says so)")
    parser.add_argument("--output", default=str(TESTS / "results" / "decomposition"))
    args = parser.parse_args()
    if "mpi" not in args.make_target.lower():
        raise SystemExit("an MPI Make target is required")
    if args.max_ranks is None:
        args.max_ranks = 2 if args.tier == "smoke" else 4

    out = Path(args.output).resolve()
    if out.exists():
        shutil.rmtree(str(out))
    out.mkdir(parents=True)
    report = Report(out / "decomposition_results.csv")
    start = time.monotonic()
    configs = SMOKE if args.tier == "smoke" else EXTENDED
    if args.config:
        configs = tuple(c for c in configs if any(s in cname(c) for s in args.config))
    restarts = tuple(r for r in RESTARTS[args.tier] if r[0] in configs)
    print("decomposition tests, tier {}: {} configurations, grids {}, up to {} ranks".format(
        args.tier, len(configs), " ".join(gname(d) for d in LAYOUTS[args.tier]), args.max_ranks),
        flush=True)

    transport(args, out, report)
    # builds (one per build key), in parallel, in scratch copies of the sources
    keys = {}
    for cfg in configs:
        keys.setdefault(bkey(cfg), cfg)
    jobs = {key: (key, cfg, None) for key, cfg in keys.items()}
    if not args.no_negative:
        jobs["NEGATIVE"] = ("negative", NEGATIVE[0], NEGATIVE_PATCH)
        if bkey(NEGATIVE[0]) not in jobs:
            jobs[bkey(NEGATIVE[0])] = (bkey(NEGATIVE[0]), NEGATIVE[0], None)
    binaries = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.build_jobs) as pool:
        futures = {pool.submit(build, name, cfg, out, args, patch): key
                   for key, (name, cfg, patch) in jobs.items()}
        for future in concurrent.futures.as_completed(futures):
            key = futures[future]
            exe, detail = future.result()
            binaries[key] = exe
            print("build {:<28} {}".format(key, detail), flush=True)
    for cfg in configs:
        exe = binaries.get(bkey(cfg))
        if exe is None:
            report.add("DECOMPOSITION", cname(cfg), "all", FAIL, "build failed")
            continue
        decomposition(args, out, report, cfg, exe, LAYOUTS[args.tier])
    for cfg, first, second in restarts:
        if binaries.get(bkey(cfg)) is not None:
            restart_test(args, out, report, cfg, binaries[bkey(cfg)], first, second)
    detected = None
    if args.no_negative:
        report.add("NEGATIVE", "-", "-", NOT_RUN, "skipped (--no-negative)")
    elif binaries.get("NEGATIVE") is None:
        report.add("NEGATIVE", cname(NEGATIVE[0]) + "_negative", "-", FAIL, "build failed")
        detected = False
    else:
        detected = negative(args, out, report, {"neg": binaries["NEGATIVE"],
                                                "ref": binaries[bkey(NEGATIVE[0])]})
    report.write()
    failed = [r for r in report.rows if r["status"] == FAIL]
    counts = {s: sum(1 for r in report.rows if r["status"] == s) for s in (PASS, FAIL, NOT_RUN)}
    ok = not failed and detected is not False
    print("{}: {} passed, {} failed, {} not run ({:.0f} s); results in {}".format(
        "PASS" if ok else "FAIL", counts[PASS], counts[FAIL], counts[NOT_RUN],
        time.monotonic() - start, out), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
