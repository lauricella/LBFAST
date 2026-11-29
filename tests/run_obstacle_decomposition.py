#!/usr/bin/env python3
"""Rank-layout check of a two-component run with an internal obstacle on the rank boundaries.

The case (tests/inputs/obstacle_decomposition.inp) is a 64 x 64 x 48 box, periodic in x and y,
with walls on the z faces (openbc = 0), a solid block x, y = 23..42, z = 17..24 written to
isfluid.raw by this script, and a drop of radius 8 centred on the top face of the block
(contact angle 60 degrees, llagrange = .false., the default closure at the solids). The same
binary runs it on one rank and on two ranks with the cuts
  2 1 1  at x = 32|33, through the block;
  1 1 2  at z = 24|25, exactly at the top face of the block (its last solid plane is the last
         owned plane of the lower rank, the first fluid plane above it the first plane of the
         upper rank).
Each run writes output/restart.raw, whose arrays (both buffers of the moments and of phi, solid
nodes included) and solid mask are global and do not depend on the process grid
(docs/RESTART.md, section 3). A cut passes when these bytes are identical to those of the 1-rank
run. The trailer is not compared: its phase-mass target is a global sum, whose rounding depends
on the layout. On a failure the first array that differs is reported with its largest
difference and the first node (gi, gj, gk) where it differs.

The solver is built in the repository with the obstacle configuration (INTERNAL_OBSTACLES,
TWOCOMPONENT, DENSRATIO, CSF, LATTICE 27 high order, PRC 8, STRPRC 8) and an MPI Make target;
defines.h is restored and `make clean` is run at the end. Two GPUs are needed (one rank per GPU).
Exit status 0 when both cuts pass.
"""

import argparse
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

LX, LY, LZ = 64, 64, 48
BLOCK = ((23, 42), (23, 42), (17, 24))   # inclusive global ranges of the solid block
LAYOUTS = (("1x1x1", (1, 1, 1)), ("2x1x1", (2, 1, 1)), ("1x1x2", (1, 1, 2)))
INPUT = "obstacle_decomposition.inp"
MAGIC = 1397899852


def configure(original, set_macro):
    text = original
    for name, value in (("LATTICE", "27"), ("HIGHORDER", None), ("PRC", "8"), ("STRPRC", "8"),
                        ("DOBENCHMARK", None), ("INTERNAL_OBSTACLES", None),
                        ("TWOCOMPONENT", None), ("DENSRATIO", None), ("CSF", None)):
        text = set_macro(text, name, value)
    for name in ("MIXEDPRC", "USEGNUPLOT", "LAPLACE", "CAPILLARYWAVE", "LAMBTEST", "TAYLORGREEN",
                 "POISEUILLE", "POISEUILLESTARTREST", "TWOPOISEUILLE"):
        text = set_macro(text, name, enabled=False)
    return text


def write_isfluid(path):
    """isfluid.raw: float32, x fastest, 1 = fluid, 0 = solid (the z walls are added by LBFAST)."""
    (x0, x1), (y0, y1), (z0, z1) = BLOCK
    values = bytearray()
    one, zero = struct.pack("<f", 1.0), struct.pack("<f", 0.0)
    for k in range(1, LZ + 1):
        for j in range(1, LY + 1):
            for i in range(1, LX + 1):
                solid = x0 <= i <= x1 and y0 <= j <= y1 and z0 <= k <= z1
                values += zero if solid else one
    path.write_bytes(bytes(values))


def command(arguments, directory, log):
    print("+ " + " ".join(arguments), flush=True)
    with log.open("w") as stream:
        return subprocess.run(arguments, cwd=str(directory), stdout=stream,
                              stderr=subprocess.STDOUT, check=False).returncode


def run_layout(binary, case_dir, dims, launcher):
    case_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(Path(__file__).resolve().parent / "inputs" / INPUT), str(case_dir / INPUT))
    write_isfluid(case_dir / "isfluid.raw")
    nprocs = dims[0] * dims[1] * dims[2]
    if launcher == "srun":
        launch = ["srun", "-n", str(nprocs)]
    else:
        launch = ["mpirun", "-np", str(nprocs)]
    arguments = launch + [str(binary)] + [str(d) for d in dims] + [INPUT]
    code = command(arguments, case_dir, case_dir / "run.log")
    if code:
        raise RuntimeError("{}: solver exited with status {}; see {}".format(
            case_dir.name, code, case_dir / "run.log"))
    restart = case_dir / "output" / "restart.raw"
    if not restart.exists():
        raise RuntimeError("{}: no output/restart.raw".format(case_dir.name))
    return restart.read_bytes()


def layout_of(data):
    """(D, RB, NARR, array ids) of a format-2 restart file."""
    size, magic = struct.unpack("<ii", data[-8:])
    if magic != MAGIC:
        raise RuntimeError("not a format-2 restart file (magic {})".format(magic))
    d = len(data) - size
    rb, lx, ly, lz, narr = struct.unpack("<5i", data[d + 20:d + 40])
    if (lx, ly, lz) != (LX, LY, LZ):
        raise RuntimeError("restart grid {} {} {}".format(lx, ly, lz))
    ids = struct.unpack("<{}i".format(narr), data[d + 104:d + 104 + 4 * narr])
    return d, rb, narr, ids


def compare(reference, other):
    """None when the arrays and the solid mask are identical, else a description."""
    d, rb, narr, ids = layout_of(reference)
    if layout_of(other)[:3] != (d, rb, narr) or len(other) != len(reference):
        return "different file layout"
    if reference[:d] == other[:d]:
        return None
    n = LX * LY * LZ
    code = "<{}{}".format(n, "d" if rb == 8 else "f")
    for a in range(narr):
        lo, hi = a * n * rb, (a + 1) * n * rb
        if reference[lo:hi] == other[lo:hi]:
            continue
        va, vb = struct.unpack(code, reference[lo:hi]), struct.unpack(code, other[lo:hi])
        first, worst = None, 0.0
        for node in range(n):
            if reference[lo + node * rb:lo + (node + 1) * rb] == other[lo + node * rb:lo + (node + 1) * rb]:
                continue
            if first is None:
                first = node
            x, y = va[node], vb[node]
            if x == x and y == y:
                worst = max(worst, abs(x - y))
        gi, gj, gk = first % LX + 1, (first // LX) % LY + 1, first // (LX * LY) + 1
        return "array {} differs: max |diff| {:.3e}, first node ({},{},{})".format(
            ids[a], worst, gi, gj, gk)
    return "solid mask differs"


def main():
    tests = Path(__file__).resolve().parent
    root = tests.parent
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu-cc", default="80")
    parser.add_argument("--make-target", default="nvfortran-mpi",
                        help="MPI Make target (default nvfortran-mpi)")
    parser.add_argument("--launcher", choices=("mpirun", "srun"), default="mpirun")
    parser.add_argument("--binary", help="use this solver binary instead of building one "
                        "(it must have the configuration described above)")
    parser.add_argument("--output", default=str(tests / "results" / "obstacle_decomposition"))
    args = parser.parse_args()
    if "mpi" not in args.make_target.lower() and args.binary is None:
        raise SystemExit("an MPI Make target is required")

    output = Path(args.output).resolve()
    if output.exists():
        shutil.rmtree(str(output))
    output.mkdir(parents=True)
    defines = root / "defines.h"
    original = defines.read_text()
    built = False
    failed = 0
    start = time.monotonic()
    try:
        if args.binary:
            binary = Path(args.binary).resolve()
        else:
            sys.path.insert(0, str(tests))
            from run_smoke_tests import set_macro
            defines.write_text(configure(original, set_macro))
            if command(["make", "clean"], root, output / "clean.log"):
                raise RuntimeError("make clean failed")
            built = True
            if command(["make", args.make_target, "GPUCC=" + args.gpu_cc], root,
                       output / "build.log"):
                raise RuntimeError("build failed; see {}".format(output / "build.log"))
            binary = output / "main.x"
            shutil.copy2(str(root / "main.x"), str(binary))
        files = {}
        for name, dims in LAYOUTS:
            files[name] = run_layout(binary, output / name, dims, args.launcher)
        for name, _ in LAYOUTS[1:]:
            problem = compare(files["1x1x1"], files[name])
            status = "PASS" if problem is None else "FAIL"
            failed += problem is not None
            print("{:<5} {} against 1x1x1: {}".format(
                status, name, problem or "restart arrays and solid mask byte-identical"),
                flush=True)
    except Exception as error:
        print("FAIL  {}".format(error), flush=True)
        failed += 1
    finally:
        if built:
            defines.write_text(original)
            command(["make", "clean"], root, output / "clean.log")
            if (root / "main.x").exists():
                (root / "main.x").unlink()
    print("{} ({:.0f} s); results in {}".format("PASS" if failed == 0 else "FAIL",
                                               time.monotonic() - start, output))
    raise SystemExit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
