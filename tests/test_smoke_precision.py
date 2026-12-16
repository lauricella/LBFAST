#!/usr/bin/env python3
"""Unit tests of the precision-dependent checks of tests/run_smoke_tests.py (no build, no GPU):

  python3 tests/test_smoke_precision.py

- tests/storage_model.py, the oracle of the storage kinds: its binary16 rounding against a second encoder written
  here with integer arithmetic only (round to nearest, ties to even, subnormals, the flush of what is below half
  the smallest subnormal), on every float32 exponent, ties included; known values; the binary32 rounding; the
  binary16 spacing.
- check_open_faces_fp16 on synthetic frames: the stream of binary16 numbers passes; one value one spacing off in
  any frame, or one subnormal in the zero component, fails; the image of the stream of the other precisions fails;
  the criterion of the other precisions is unchanged.
"""
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_smoke_tests as rst  # noqa: E402
import storage_model as sm  # noqa: E402


def rne16_int(x):
    """binary16 rounding of the float x, with integer arithmetic on its exact value m * 2^e."""
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    m, e = math.frexp(abs(x))              # abs(x) = m 2^e, 0.5 <= m < 1
    mant = int(m * 2 ** 53)                # exact integer, abs(x) = mant 2^(e-53)
    exp2 = e - 53
    # binary16: normal numbers k 2^(q-10), 1024 <= k < 2048, q >= -14; subnormals k 2^-24
    q = max(e - 1, -14)
    step_exp = q - 10                      # the spacing is 2^step_exp
    shift = step_exp - exp2                # abs(x) / spacing = mant / 2^shift
    if shift <= 0:
        k = mant << (-shift)
    else:
        k, rem = divmod(mant, 1 << shift)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and k % 2 == 1):
            k += 1
    if k * 2.0 ** step_exp >= 65520.0:
        raise OverflowError
    return sign * k * 2.0 ** step_exp


class Oracle(unittest.TestCase):
    def test_binary16_against_integer_encoder(self):
        rng = random.Random(16)
        values = []
        for e in range(-30, 15):
            for _ in range(200):
                values.append(rng.uniform(1.0, 2.0) * 2.0 ** e)
            # exact ties: odd multiples of half a spacing
            sp = 2.0 ** (max(e, -14) - 10)
            values += [(2 * j + 1) * sp / 2 + 2.0 ** e for j in range(3)]
        values += [2.0 ** -25, 3 * 2.0 ** -26, 2.0 ** -26, 2.0 ** -24, 65504.0]
        values = [struct.unpack("<f", struct.pack("<f", v))[0] for v in values]   # float32 inputs
        n = 0
        for v in values + [-v for v in values]:
            self.assertEqual(sm.stored(v, 2), rne16_int(v), msg=repr(v))
            n += 1
        self.assertGreater(n, 18000)

    def test_known_values(self):
        self.assertEqual(sm.stored(1 + 2.0 ** -11, 2), 1.0)                # tie to the even neighbour
        self.assertEqual(sm.stored(1 + 3 * 2.0 ** -11, 2), 1 + 2.0 ** -9)
        self.assertEqual(sm.stored(2.0 ** -25, 2), 0.0)                    # half the smallest subnormal
        self.assertEqual(sm.stored(3 * 2.0 ** -26, 2), 2.0 ** -24)
        self.assertEqual(sm.stored(0.1, 2), 0.0999755859375)
        self.assertEqual(sm.stored(0.01, 2), 0.01000213623046875)
        self.assertEqual(sm.stored(0.1, 4), struct.unpack("<f", struct.pack("<f", 0.1))[0])
        self.assertEqual(sm.stored(0.1, 8), 0.1)

    def test_spacing(self):
        self.assertEqual(sm.spacing16(1.0), 2.0 ** -10)
        self.assertEqual(sm.spacing16(0.01), 2.0 ** -17)
        self.assertEqual(sm.spacing16(0.005), 2.0 ** -18)
        self.assertEqual(sm.spacing16(2.0 ** -15), 2.0 ** -24)
        self.assertEqual(sm.spacing16(2.0 ** -14), 2.0 ** -24)


def write_case(d, stream, frames=None):
    """a 24 x 24 x 8 open-face case: faces x and y open (pbc 0), z periodic, solid face planes; frames: a list of
    velocity arrays (default: five frames of the uniform stream)."""
    lx, ly, lz = 24, 24, 8
    d.mkdir(parents=True)
    (d / "open_faces_smoke.inp").write_text(
        "&simulation\n lx=24\n ly=24\n lz=8\n pbc_x=0\n pbc_y=0\n pbc_z=1\n&end\n&fluid\n&end\n")
    out = d / "output"
    out.mkdir()
    fluid = array("f", [0.0 if i % lx in (0, lx - 1) or (i // lx) % ly in (0, ly - 1) else 1.0
                        for i in range(lx * ly * lz)])
    (out / "out_isfluid_000000.raw").write_bytes(fluid.tobytes())
    base = array("f", list(stream) * (lx * ly * lz))
    for k, arr in enumerate(frames or [base] * 5):
        (out / "out_vel_{:06d}.raw".format(k)).write_bytes(arr.tobytes())
    return lx, ly, lz, base


class OpenFacesFP16(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rst.CONFIG = {"strprc": "2"}

    def tearDown(self):
        shutil.rmtree(str(self.tmp))
        rst.CONFIG = None

    def test_stream_is_binary16(self):
        for c in rst.OPEN_STREAM_FP16 + tuple(a * b for a in rst.OPEN_STREAM_FP16 for b in rst.OPEN_STREAM_FP16):
            self.assertEqual(sm.stored(c, 2), c)
        self.assertNotEqual(sm.stored(0.005, 2), 0.005)     # the stream of the other precisions is not
        self.assertEqual(rst.open_stream(), rst.OPEN_STREAM_FP16)
        self.assertIn("openbc_v_y", rst.OPEN_INPUT_FP16)

    def test_exact_stream_passes(self):
        write_case(self.tmp / "ok", rst.OPEN_STREAM_FP16)
        detail, metric = rst.check_open_faces(self.tmp / "ok")
        self.assertIn("bit for bit at the 3872 fluid nodes of the 5 frames", detail)
        self.assertEqual(metric, 0.0)

    def test_one_spacing_fails(self):
        lx, ly, lz, base = write_case(self.tmp / "probe", rst.OPEN_STREAM_FP16)
        for frame, (node, comp, value) in ((0, (5 + lx * 5, 0, 0.01)), (4, (7 + lx * 7, 1, 2.0 ** -8 - 2.0 ** -19)),
                                            (2, (1 + lx * 1, 2, 2.0 ** -24))):
            arr = [array("f", base) for _ in range(5)]
            arr[frame][3 * node + comp] = value
            write_case(self.tmp / "f{}".format(frame), rst.OPEN_STREAM_FP16, arr)
            with self.assertRaisesRegex(RuntimeError, "1 values of out_vel_{:06d}.raw differ".format(frame)):
                rst.check_open_faces(self.tmp / "f{}".format(frame))
        # the binary16 image of the stream of the other precisions is not accepted either
        write_case(self.tmp / "img", [sm.stored(c, 2) for c in rst.OPEN_STREAM])
        with self.assertRaises(RuntimeError):
            rst.check_open_faces(self.tmp / "img")

    def test_other_precisions_unchanged(self):
        rst.CONFIG = {"strprc": "8"}
        self.assertEqual(rst.open_stream(), rst.OPEN_STREAM)
        write_case(self.tmp / "p8", [sm.stored(c, 2) for c in rst.OPEN_STREAM])
        # the binary16 image is 2.1e-6 off the stream: beyond 1e-6 of the speed, the criterion of 4 and 8 bytes
        with self.assertRaisesRegex(RuntimeError, "deviates by"):
            rst.check_open_faces(self.tmp / "p8")
        write_case(self.tmp / "p8ok", rst.OPEN_STREAM)
        rst.check_open_faces(self.tmp / "p8ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
