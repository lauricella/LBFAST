#!/usr/bin/env python3
"""Unit tests of the comparisons of tests/run_decomposition_tests.py (no build, no GPU):

  python3 tests/test_decomposition_tests.py

Synthetic restart files (format 2, written with restart_v2.pack_trailer) and run directories: the
comparison must report identical states as identical, find one flipped bit in any array or in the
solid mask, ignore the trailer scalars (global sums), fail on a different frame or on an .xdmf file that
is not byte-identical (an Endian attribute absent or written after a line break included), check each
.xdmf against its RAW file (dimensions from the file name, 3D and planes, RAW size, Endian of the host),
report .dat differences with the column name without failing on them unless rows, columns or steps differ, and count
non-finite values. Also: the input edits go to the right namelist, the negative-control patch applies
exactly once to mpi_module.f90 of this tree, and the tile rule of the grids.
"""
import os
import shutil
import struct
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import restart_v2 as rv  # noqa: E402
import run_decomposition_tests as rd  # noqa: E402

LX, LY, LZ = 16, 8, 8
N = LX * LY * LZ


def write_restart(path, rb=8, flip=None, mask_flip=False, scalar=1.0, step=40):
    """A restart file with the ten required arrays (value = id + node/N), an empty solid mask and one
    scalar; flip = (array index, node) flips the lowest bit of that value."""
    ids = [101 + c for c in range(10)]
    code = "d" if rb == 8 else "f"
    body = bytearray()
    for a, ident in enumerate(ids):
        values = array(code, (ident + i / N for i in range(N)))
        raw = bytearray(values.tobytes())
        if flip is not None and flip[0] == a:
            raw[flip[1] * rb] ^= 1
        body += raw
    mask = bytearray(rv.mask_bytes(LX, LY, LZ, 1))
    if mask_flip:
        mask[3] ^= 4
    meta = {"rb": rb, "lx": LX, "ly": LY, "lz": LZ, "step": step, "mask_kind": 1, "lattice": 19,
            "strdb": rb, "db": rb}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(bytes(body) + bytes(mask) + rv.pack_trailer(meta, ids, [(1, scalar)]))


XDMF = """<?xml version="1.0" ?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="ScalarField" GridType="Uniform">
      <Topology TopologyType="3DCoRectMesh" Dimensions="{dims}"/>
      <Attribute Name="rho" AttributeType="Scalar" Center="Node">
        <DataItem Format="Binary" NumberType="Float" Precision="4" Dimensions="{dims}"{endian}>
          out_rho.raw
        </DataItem>
      </Attribute>
    </Grid>
  </Domain>
</Xdmf>
"""


def xdmf(dims="8 8 16", endian=' Endian="Little"'):
    return XDMF.format(dims=dims, endian=endian)


def write_run(directory, frame_flip=False, xdmf_text=None, dat_rows=None, nan=False,
              **restart):
    d = Path(directory)
    (d / "output").mkdir(parents=True, exist_ok=True)
    write_restart(d / "output" / "restart.raw", **restart)
    for k in (0, 20, 40):
        values = array("f", (k + i * 1e-3 for i in range(N)))
        if frame_flip and k == 40:
            values[5] = values[5] + 1e-3
        if nan and k == 40:
            values[7] = float("nan")
        (d / "output" / "out_rho_{:06d}.raw".format(k)).write_bytes(values.tobytes())
        (d / "output" / "out_rho_{:06d}.xdmf".format(k)).write_text(xdmf_text or xdmf())
    (d / "output" / "out_rho.raw").write_bytes(bytes(4 * N))   # the RAW file the .xdmf files name
    rows = dat_rows or ["10 1.0000000000E+00 -1.0E-02", "20 9.9000000000E-01 -2.0E-02"]
    (d / "taylorgreen.dat").write_text("\n".join(rows) + "\n")
    (d / "time.dat").write_text("1 2 3\n")


class Compare(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(str(self.tmp))

    def restart(self, name, **kw):
        p = self.tmp / name / "restart.raw"
        write_restart(p, **kw)
        return p

    def test_identical_and_scalars(self):
        a = self.restart("a")
        self.assertIsNone(rd.compare_restart(a, self.restart("b")))
        # a trailer scalar (a global sum) that differs does not make the fields differ
        self.assertIsNone(rd.compare_restart(a, self.restart("c", scalar=1.0000000001)))

    def test_one_bit(self):
        a = self.restart("a")
        for rb in (8, 4):
            ref = self.restart("r{}".format(rb), rb=rb)
            for arr, node in ((0, 0), (4, 77), (9, N - 1)):
                b = self.restart("f{}_{}_{}".format(rb, arr, node), rb=rb, flip=(arr, node))
                text = rd.compare_restart(ref, b)
                self.assertIsNotNone(text)
                self.assertIn("array {}: 1 of {} nodes".format(101 + arr, N), text)
                i = node
                self.assertIn("({},{},{})".format(i % LX + 1, (i // LX) % LY + 1, i // (LX * LY) + 1), text)
        self.assertIn("solid mask", rd.compare_restart(a, self.restart("m", mask_flip=True)))
        self.assertIn("steps differ", rd.compare_restart(a, self.restart("s", step=38)))

    def test_outputs(self):
        write_run(self.tmp / "ref")
        write_run(self.tmp / "same")
        f, m, d, rep, mrep, nx = rd.compare_outputs(self.tmp / "ref", self.tmp / "same")
        self.assertEqual((f, m, d, rep, mrep, nx), ([], [], [], [], [], 3))
        write_run(self.tmp / "frame", frame_flip=True)
        self.assertEqual(rd.compare_outputs(self.tmp / "ref", self.tmp / "frame")[0], ["frame out_rho_000040.raw"])
        # another dimension: a metadata problem
        write_run(self.tmp / "xdmf", xdmf_text=xdmf(dims="8 8 32"))
        meta = rd.compare_outputs(self.tmp / "ref", self.tmp / "xdmf")[1]
        self.assertEqual(len(meta), 3)
        self.assertIn("'8 8 16' on one rank, '8 8 32' on this grid", meta[0])
        # the writers before the XDMF fix of 2026-12: no Endian (MPI-IO), a line break before the value
        # (plane writer of one rank): both differ from one rank now, and both fail the check of the run
        write_run(self.tmp / "endian", xdmf_text=xdmf(endian=""))
        f, m, d, rep, mrep, nx = rd.compare_outputs(self.tmp / "ref", self.tmp / "endian")
        self.assertEqual((f, d, len(m)), ([], [], 3))
        self.assertIn("Endian", m[0])
        write_run(self.tmp / "ws", xdmf_text=xdmf(endian=' Endian="\n Little"'))
        self.assertEqual(len(rd.compare_outputs(self.tmp / "ref", self.tmp / "ws")[1]), 3)
        size = (LX, LY, LZ)
        host = "Little" if sys.byteorder == "little" else "Big"
        self.assertEqual(len(rd.xdmf_selfcheck(self.tmp / "ws", size)), 3)
        self.assertIn("Endian None", rd.xdmf_selfcheck(self.tmp / "endian", size)[0])
        # another byte order is a problem
        write_run(self.tmp / "big", xdmf_text=xdmf(endian=' Endian="Big"'))
        self.assertEqual(len(rd.compare_outputs(self.tmp / "ref", self.tmp / "big")[1]), 3)
        # the check of a run against its RAW files
        write_run(self.tmp / "own", xdmf_text=xdmf(endian=' Endian="{}"'.format(host)))
        self.assertEqual(rd.xdmf_selfcheck(self.tmp / "own", size), [])
        f, m, d, rep, mrep, nx = rd.compare_outputs(self.tmp / "own", self.tmp / "own", size)
        self.assertEqual((m, mrep), ([], ["dimensions, RAW sizes and Endian consistent"]))
        bad = rd.xdmf_selfcheck(self.tmp / "xdmf", size)   # declares 8 8 32 for a RAW of 8 8 16
        self.assertTrue(any("give 8192" in p for p in bad) and any("expected 8 8 16" in p for p in bad))
        # a plane y = 5 (normal 2): dimensions lz 1 lx; the 0 0 0 of the MPI-IO writer before the fix fails
        out = self.tmp / "own" / "output"
        (out / "out_2_5_rho_000000.raw").write_bytes(bytes(4 * LX * LZ))
        plane = xdmf(dims="{} 1 {}".format(LZ, LX), endian=' Endian="{}"'.format(host)).replace(
            "out_rho.raw", "out_2_5_rho_000000.raw")
        (out / "out_2_5_rho_000000.xdmf").write_text(plane)
        self.assertEqual(rd.xdmf_selfcheck(self.tmp / "own", size), [])
        (out / "out_2_5_rho_000000.xdmf").write_text(plane.replace('"{} 1 {}"'.format(LZ, LX), '"0 0 0"'))
        bad = rd.xdmf_selfcheck(self.tmp / "own", size)
        self.assertEqual(len(bad), 3)
        self.assertIn("has {} bytes, its declared dimensions 0 0 0 give 0".format(4 * LX * LZ), bad[0])
        # last digits of a global sum: reported, not a problem
        write_run(self.tmp / "sum", dat_rows=["10 1.0000000001E+00 -1.0E-02", "20 9.9000000000E-01 -2.0E-02"])
        f, m, d, rep, mrep, nx = rd.compare_outputs(self.tmp / "ref", self.tmp / "sum")
        self.assertEqual((f, m, d), ([], [], []))
        self.assertEqual(rep, ["taylorgreen.dat 1.0e-10 (column 2)"])
        # the column named by a header line
        write_run(self.tmp / "hdr", dat_rows=["# step energy rate", "10 1.0E+00 -1.0E-02", "20 9.9E-01 -2.0E-02"])
        write_run(self.tmp / "hdr2", dat_rows=["# step energy rate", "10 1.0E+00 -1.0E-02", "20 9.9E-01 -2.2E-02"])
        self.assertEqual(rd.compare_outputs(self.tmp / "hdr", self.tmp / "hdr2")[3],
                         ["taylorgreen.dat 9.1e-02 (column rate)"])
        # another step or another number of rows: a problem
        write_run(self.tmp / "step", dat_rows=["10 1.0E+00 -1.0E-02", "22 9.9E-01 -2.0E-02"])
        self.assertIn("another step column", rd.compare_outputs(self.tmp / "ref", self.tmp / "step")[2][0])
        write_run(self.tmp / "rows", dat_rows=["10 1.0E+00 -1.0E-02"])
        self.assertIn("rows or columns", rd.compare_outputs(self.tmp / "ref", self.tmp / "rows")[2][0])

    def test_stability_and_evolution(self):
        write_run(self.tmp / "ok")
        self.assertIsNone(rd.stability(self.tmp / "ok", 40))
        self.assertIn("expected 42", rd.stability(self.tmp / "ok", 42))
        write_run(self.tmp / "nan", nan=True)
        self.assertIn("1 non-finite", rd.stability(self.tmp / "nan", 40))
        self.assertTrue(rd.evolved(self.tmp / "ok"))
        frames = sorted((self.tmp / "ok" / "output").glob("out_rho_*.raw"))
        frames[-1].write_bytes(frames[0].read_bytes())
        self.assertFalse(rd.evolved(self.tmp / "ok"))
        self.assertEqual(rd.finite_count(struct.pack("<3f", 1.0, float("inf"), -0.0), 4, 0, 3), 1)
        self.assertEqual(rd.finite_count(struct.pack("<2d", float("nan"), 5e-324), 8, 0, 2), 1)


class Inputs(unittest.TestCase):
    def test_set_input(self):
        text = "&simulation\n nsteps=20\n&end\n&fluid\n visc1=0.1\n&end\n"
        out = rd.set_input(text, nsteps="40", fy="-2.0e-6", lrestart_full=".true.")
        sim, fluid = out.split("&fluid")
        self.assertIn("nsteps=40", sim)
        self.assertIn("lrestart_full=.true.", sim)
        self.assertIn("fy=-2.0e-6", fluid)
        self.assertNotIn("fy", sim)

    def test_decks_and_tiles(self):
        for cfg in rd.EXTENDED:
            text = rd.deck(cfg)
            self.assertIn("lrestart_full=.true.", text)
            self.assertIn("lwriterestart=.true.", text)
        text = rd.deck(("cap", "27", True, "8", "8"))
        self.assertTrue(rd.tiles_ok(text, (2, 1, 1)))
        self.assertFalse(rd.tiles_ok(text, (1, 1, 2)))

    def test_negative_patch(self):
        source = (rd.ROOT / "mpi_module.f90").read_text()
        self.assertEqual(source.count(rd.NEGATIVE_PATCH[0]), 1)

    def test_configure(self):
        original = (rd.ROOT / "defines.h").read_text()
        text = rd.configure(original, ("obs", "27", True, "8", "2"))
        for line in ("#define INTERNAL_OBSTACLES", "#define TWOCOMPONENT", "#define DOBENCHMARK",
                     "#define MIXEDPRC", "#define STRPRC 2", "#define PRC 8", "#define HIGHORDER",
                     "#define noTAYLORGREEN", "#define noLAPLACE"):
            self.assertIn(line + "\n", text)
        text = rd.configure(original, ("tg", "19", False, "4", "4"))
        for line in ("#define noTWOCOMPONENT", "#define TAYLORGREEN", "#define noMIXEDPRC",
                     "#define LATTICE 19", "#define noHIGHORDER", "#define noINTERNAL_OBSTACLES"):
            self.assertIn(line + "\n", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
