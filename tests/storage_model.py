"""Model of the storage kinds of LBFAST for the checks of the test suites (standard library only).

The fields are stored in the kind strdb: 8 (binary64), 4 (binary32) or 2 (binary16, MIXEDPRC with STRPRC 2). A
value computed in the arithmetic kind and stored is rounded once, to nearest with ties to even, to the storage
kind. The functions below give that rounding independently of the solver, from the IEEE conversions of Python's
struct module ('f' binary32, 'e' binary16: CPython rounds to nearest even, subnormals included, and refuses an
overflow), so that a check compares what the solver wrote with an oracle and not with its own output.

  stored(x, strdb)   the value of x once stored in the kind strdb (a Python float, exact)
  spacing16(x)       the spacing of the binary16 numbers at |x| (the distance to the next larger magnitude)
"""
import math
import struct


def stored(x, strdb):
    """x (a float) rounded to the storage kind strdb (8, 4 or 2) and widened back exactly."""
    strdb = int(strdb)
    if strdb == 8:
        return float(x)
    if strdb == 4:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    if strdb == 2:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    raise ValueError("storage kind {} is not 2, 4 or 8".format(strdb))


def spacing16(x):
    """spacing of binary16 at |x|: 2^(e - 10) for a normal |x| in [2^e, 2^(e+1)), 2^-24 below 2^-14."""
    a = abs(float(x))
    if a < 2.0 ** -14:
        return 2.0 ** -24
    e = math.floor(math.log2(a))
    if 2.0 ** (e + 1) <= a:   # guard against a rounding of log2 at a power of two
        e += 1
    elif 2.0 ** e > a:
        e -= 1
    return 2.0 ** (e - 10)
