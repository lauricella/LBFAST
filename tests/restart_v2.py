#!/usr/bin/env python3
"""Reference reader and writer of the LBFAST restart file output/restart.raw, format version 2,
and of the three v1.1.2 layouts (docs/RESTART.md). An inspection and test tool: it never modifies
a file in place except copies named *.negative or *.control (the refusal tests).

  restart_v2.py info FILE [--nf 10|11] [--grid LX LY LZ]
                                              layout, trailer, directory, scalars
  restart_v2.py compare A B [--nf 10|11]       byte comparison of every array, of the mask
                                              and of the trailer; exit 0 iff identical and
                                              every value finite
  restart_v2.py mutate FILE FIELD VALUE        set one fixed-part field (name from FIXED),
                                              'tail_T', 'magic', 'dir:K' (directory word K),
                                              'scal:K' (id of scalar record K),
                                              'scalval:ID' (real64 value of the scalar with
                                              id ID; VALUE may be nan or inf) or
                                              'build_bits_flip' (VALUE = bit number),
                                              'backend_code' (VALUE 0-15, bits 16-19) or
                                              'hip_platform' (VALUE 0 AMD, 1 NVIDIA, bit 20);
                                              FILE must end in .negative
  restart_v2.py drop FILE ID [ID ...]          remove arrays and rewrite the trailer;
                                              FILE must end in .negative or .control
  restart_v2.py dropscal FILE ID [ID ...]      remove scalar records (same guard)
  restart_v2.py geometry ISFLUID_RAW LX LY LZ PBCX PBCY PBCZ [INTERNAL_OBSTACLES 0|1]
                                              expected scalar id 5 (solid count) of a run and
                                              the md5 of its packed mask (mask_kind 1)
  restart_v2.py oldhash ISFLUID_RAW LX LY LZ PBCX PBCY PBCZ [INTERNAL_OBSTACLES 0|1]
                                              the retired order-independent hash (count, H)
  restart_v2.py truncate_summary IN OUT        byte model of the laplace.dat rewrite
  restart_v2.py sizes                          file sizes of some configurations
  restart_v2.py selftest                       synthetic files, refusals, comparator

numpy is needed for compare/geometry/selftest (Python 3.6+).
"""
import hashlib
import math
import struct
import sys
from pathlib import Path

MAGIC = 0x5352424C            # bytes 'L','B','R','S' read as a little-endian int32
MAGIC_SWAPPED = 0x4C425253
VERSION = 2
FIXED_BYTES = 104
TAIL_BYTES = 8
MAX_NARR = 22
MAX_NSCAL = 64

# fixed part of the trailer: (name, byte offset from D); every field is int32
FIXED = [("iframe", 0), ("iframe2D", 4), ("step", 8), ("version", 12),
         ("trailer_bytes", 16), ("rb", 20), ("lx", 24), ("ly", 28), ("lz", 32),
         ("narr", 36), ("nscal", 40), ("build_bits", 44), ("lattice", 48),
         ("strdb", 52), ("db", 56), ("pbc_bits", 60), ("openbc", 64),
         ("obc_type_x1", 68), ("obc_type_x2", 72), ("obc_type_y1", 76),
         ("obc_type_y2", 80), ("obc_type_z1", 84), ("obc_type_z2", 88),
         ("llagrange", 92), ("lagrange_every", 96), ("mask_kind", 100)]
FIELD = dict(FIXED)

# array ids: 100*role + component; role 1 newest hfields, 2 other hfields,
# 3 newest phifields, 4 other phifields; hfields component c as in LBFAST
# (1 p*, 2 u, 3 v, 4 w, 5 pxx, 6 pyy, 7 pzz, 8 pxy, 9 pxz, 10 pyz)
H_ORDER = [1, 2, 3, 4, 5, 8, 9, 6, 10, 7]   # v1.1.2 order: p* u v w pxx pxy pxz pyy pyz pzz
KNOWN_IDS = set([100 + c for c in range(1, 11)] + [200 + c for c in range(1, 11)] + [301, 401])
# scalar ids: 1 global_phi_sum_ini, 2 global_phi_change, 3 wettab_r, 4 smago_c2 (reserved),
# 5 number of solid interior nodes, 11-34 open-boundary values, 41-60 physical parameters
# (56-60 the inputs of the ABC forcing of MULTIHIT), 61 the fingerprint of the ABC field (MULTIHIT,
# forcing revision 2: an integer in [0, 2**52); known to MULTIHIT builds only, the others refuse it
# with F11); 6 (geometry hash) is retired and therefore unknown
SCALAR_IDS = set([1, 2, 3, 4, 5] + list(range(11, 35)) + list(range(41, 62)))
ABC_FP_ID = 61
PHYS_NAMES = {41: "visc1", 42: "fx", 43: "fy", 44: "fz", 45: "visc2", 46: "tau_diff",
              47: "sigma", 48: "width", 49: "rho_r", 50: "rho_b", 51: "A_rep",
              52: "cosOppT", 53: "q_th", 54: "mu_max", 55: "Ks"}
HASH_P = 2 ** 31 - 1
BUILD_BITS = ["TWOCOMPONENT", "DENSRATIO", "CSF", "INTERNAL_OBSTACLES", "FUSED_MOMENTS",
              "BOUNCE_BACK", "SMAGORINSKI", "REPULSIVE_FLUX", "MONOD", "MULTIHIT",
              "BCPHIFLUX", "HIGHORDER", "BUOYANCY_FORCING", "IMPOSED_PRESSURE_GRADIENT",
              "WETTABILITY", "LINK_CLOSURE_PATH",  # bit 15: phase_link_closure path in use
              "CUDA_CPP_BACKEND"]  # bit 16: LBFAST_BACKEND=cuda_cpp (docs/CUDA_CPP_BACKEND.md)
# bits 16-19 of the build word: the code of the GPU backend of the fused kernel (decision H1,
# 2026-12-09; codes 0 and 1 are the bit 16 of every earlier file); bit 20, with code 2 only, the
# platform of HIP (0 AMD, 1 NVIDIA); bits 21-23 reserved; bit 24, the numerical revision of the
# high-order kernel of the C++ backends (1 = the revision of 2026-12-18; 0 in every other file and in
# the C++ high-order files written up to cpp-highorder 7b577f0) (docs/RESTART.md)
HO_CPP_REVISION_BIT = 24
BACKEND_CODES = {0: "cuda_fortran", 1: "cuda_cpp", 2: "hip_cpp", 3: "OpenCL (no such backend yet)",
                 4: "SYCL (no such backend yet)", 5: "CPU C++ (no such backend yet)"}


def backend_of(bits):
    """(code, name) of the GPU backend recorded in the build word."""
    code = (bits >> 16) & 15
    name = BACKEND_CODES.get(code, "unknown backend code {}".format(code))
    if code == 2:
        name += " on " + ("NVIDIA" if bits & (1 << 20) else "AMD")
    return code, name


class FormatError(Exception):
    pass


def trailer_bytes(narr, nscal):
    return FIXED_BYTES + 4 * (narr + narr % 2) + 16 * nscal + TAIL_BYTES


def mask_bytes(lx, ly, lz, kind):
    """Bytes of the solid mask: kind 1 = one bit per node, lines padded to ceil(lx/8) bytes; kind 2 = one
    byte per node."""
    if kind == 1:
        return ly * lz * ((lx + 7) // 8)
    if kind == 2:
        return lx * ly * lz
    return None


def pack_mask(solid, kind=1):
    """solid: boolean (lx,ly,lz). Bit mod(gi-1,8) (least significant first) of byte (gi-1)/8 of
    line (gj,gk); lines in global order (gj fastest); kind 2 one byte (0/1) per node."""
    import numpy as np
    lx, ly, lz = solid.shape
    if kind == 2:
        return np.asarray(solid, dtype=np.uint8).tobytes(order="F")
    nb = (lx + 7) // 8
    pad = np.zeros((nb * 8, ly, lz), dtype=bool)
    pad[:lx] = solid
    bits = pad.reshape((8, nb, ly, lz), order="F")          # bit index fastest
    weights = (1 << np.arange(8)).reshape((8, 1, 1, 1))
    lines = (bits * weights).sum(axis=0).astype(np.uint8)   # (nb, ly, lz)
    return lines.tobytes(order="F")


def unpack_mask(data, lx, ly, lz, kind):
    import numpy as np
    raw = np.frombuffer(data, dtype=np.uint8)
    if kind == 2:
        return raw.reshape((lx, ly, lz), order="F") != 0
    nb = (lx + 7) // 8
    lines = raw.reshape((nb, ly, lz), order="F")
    bits = (lines[None, :, :, :] >> np.arange(8, dtype=np.uint8).reshape((8, 1, 1, 1))) & 1
    return bits.reshape((nb * 8, ly, lz), order="F")[:lx] != 0


def scalar_value_valid(ident, value, n):
    """F17: every value finite; ids 1 and 4 not negative; id 5 an integer in [0, N]; id 61 (the
    fingerprint of the ABC field) an integer in [0, 2**52)."""
    if not math.isfinite(value):
        return False
    if ident in (1, 4) and value < 0:
        return False
    if ident == 5 and not (value == int(value) and 0 <= value <= n):
        return False
    if ident == ABC_FP_ID and not (value == int(value) and 0 <= value < 2 ** 52):
        return False
    return True


def geometry_id(solid, blocks=(1, 1, 1)):
    """The RETIRED geometry hash (scalar id 6 of the design, never written; kept to document why the
    mask replaced it):
    count and H = (sum over solid nodes of h(g)) mod p, p = 2^31-1,
    h = (gm*gm + 1000003*gm + 12345) mod p, partial sums per block."""
    import numpy as np
    lx, ly, lz = solid.shape
    bx, by, bz = blocks
    nx, ny, nz = lx // bx, ly // by, lz // bz
    total = 0
    count = 0
    for cx in range(bx):
        for cy in range(by):
            for cz in range(bz):
                part = 0
                sub = solid[cx * nx:(cx + 1) * nx, cy * ny:(cy + 1) * ny, cz * nz:(cz + 1) * nz]
                for (i, j, k) in zip(*np.nonzero(sub)):
                    gi, gj, gk = cx * nx + i + 1, cy * ny + j + 1, cz * nz + k + 1
                    g = (gk - 1) * ly * lx + (gj - 1) * lx + (gi - 1)
                    gm = g % HASH_P
                    part = (part + (gm * gm + 1000003 * gm + 12345) % HASH_P) % HASH_P
                    count += 1
                total += part
    return count, total % HASH_P


def solid_mask(lx, ly, lz, pbc, isfluid=None, internal_obstacles=True):
    """Solid set of LBFAST.f90: isfluid.raw (0 = solid) and, with INTERNAL_OBSTACLES, the first
    and last plane of every non-periodic axis."""
    import numpy as np
    solid = np.zeros((lx, ly, lz), dtype=bool) if isfluid is None else (isfluid == 0)
    if internal_obstacles:
        if not pbc[0]:
            solid[0, :, :] = True
            solid[-1, :, :] = True
        if not pbc[1]:
            solid[:, 0, :] = True
            solid[:, -1, :] = True
        if not pbc[2]:
            solid[:, :, 0] = True
            solid[:, :, -1] = True
    return solid


def truncate_summary(data):
    """Byte model of the laplace.dat rewrite of docs/RESTART.md (section 1): keep bytes [0, p) where p is
    the offset of the first byte '#' that starts a line (offset 0 or preceded by LF);
    no such line -> unchanged."""
    p = 0
    while p < len(data):
        if data[p:p + 1] == b"#" and (p == 0 or data[p - 1:p] == b"\n"):
            return data[:p]
        p += 1
    return data


def legacy_sizes(lx, ly, lz, nf):
    n = lx * ly * lz
    return {"L1": 4 * nf * n + 8, "L2": 8 * nf * n + 8, "L3": 4 * nf * n}


def wrap32(value):
    value %= 2 ** 32
    return value - 2 ** 32 if value >= 2 ** 31 else value


def pack_trailer(meta, ids, scalars):
    """meta: dict of the FIXED fields (trailer_bytes, narr, nscal, version are set here);
    ids: list of array ids in file order; scalars: list of (id, float)."""
    narr, nscal = len(ids), len(scalars)
    t = trailer_bytes(narr, nscal)
    meta = dict(meta, version=meta.get("version", VERSION), trailer_bytes=t, narr=narr,
                nscal=nscal)
    meta.setdefault("mask_kind", 1)
    out = bytearray(t)
    for name, off in FIXED:
        struct.pack_into("<i", out, off, int(meta.get(name, 0)))
    for a, ident in enumerate(ids):
        struct.pack_into("<i", out, FIXED_BYTES + 4 * a, ident)
    base = FIXED_BYTES + 4 * (narr + narr % 2)
    for s, (ident, value) in enumerate(scalars):
        struct.pack_into("<iid", out, base + 16 * s, ident, 0, value)
    struct.pack_into("<ii", out, t - 8, t, MAGIC)
    return bytes(out)


def write_v2(path, meta, ids, arrays, scalars, mask):
    """arrays: dict id -> numpy array (lx,ly,lz) (written in the kind rb); mask: the packed
    mask bytes (pack_mask, kind meta['mask_kind'])."""
    import numpy as np
    dtype = {4: "<f4", 8: "<f8"}[meta["rb"]]
    with open(str(path), "wb") as stream:
        for ident in ids:
            stream.write(np.asarray(arrays[ident], dtype=dtype).tobytes(order="F"))
        stream.write(mask)
        stream.write(pack_trailer(meta, ids, scalars))


def parse(path, nf=None, grid=None, data=None):
    """Return a description of the file; raise FormatError with the message of the
    Fortran reader for every format refusal. grid = (lx,ly,lz) of the run, needed
    for the legacy layouts and checked for v2 files."""
    if data is None:
        data = Path(path).read_bytes()
    size = len(data)
    if size >= 8:
        tail_t, tail_m = struct.unpack_from("<ii", data, size - 8)
        if tail_m == MAGIC_SWAPPED:
            raise FormatError("written with the other byte order")
        if tail_m == MAGIC:
            return parse_v2(data, tail_t, grid)
    if grid is None or nf is None:
        raise FormatError("unrecognised layout, size {} bytes".format(size))
    lx, ly, lz = grid
    n = lx * ly * lz
    sizes = legacy_sizes(lx, ly, lz, nf)
    for layout in ("L1", "L2", "L3"):
        if size == sizes[layout]:
            desc = {"layout": layout, "rb": 4, "narr": nf, "size": size,
                    "ids": [100 + c for c in H_ORDER] + ([301] if nf == 11 else []),
                    "offsets": [4 * n * a for a in range(nf)], "step": 0, "scalars": {},
                    "lx": lx, "ly": ly, "lz": lz}
            if layout == "L1":
                desc["iframe"], desc["iframe2D"] = struct.unpack_from("<ii", data, 4 * nf * n)
            elif layout == "L2":
                desc["iframe"], desc["iframe2D"] = struct.unpack_from("<ii", data, 8 * nf * n)
            else:
                desc["iframe"], desc["iframe2D"] = 0, 0
                desc["damaged"] = [w for w in (wrap32(n * nf * 4), wrap32(n * nf * 8))
                                   if 0 <= w <= 4 * nf * n - 8]
            return desc
    raise FormatError("unrecognised layout, size {} bytes (a v2 file ends with LBRS; v1.1.2 "
                      "sizes for this build: {} {} {})".format(size, sizes["L1"], sizes["L2"],
                                                              sizes["L3"]))


def parse_v2(data, tail_t, grid):
    size = len(data)
    if tail_t < FIXED_BYTES + TAIL_BYTES or tail_t % 8 or tail_t > size:
        raise FormatError("trailer length {} is invalid".format(tail_t))
    d = size - tail_t
    tr = data[d:]
    meta = {name: struct.unpack_from("<i", tr, off)[0] for name, off in FIXED}
    if meta["trailer_bytes"] != tail_t:
        raise FormatError("trailer length {} is invalid".format(tail_t))
    if meta["version"] != VERSION:
        raise FormatError("format version {} is not supported (this build reads version 2 "
                          "and v1.1.2 files)".format(meta["version"]))
    if meta["rb"] not in (4, 8):
        raise FormatError("bytes per real {} is not 4 or 8".format(meta["rb"]))
    file_grid = (meta["lx"], meta["ly"], meta["lz"])
    if grid is not None and tuple(grid) != file_grid:
        raise FormatError("grid {} {} {} differs from the input grid {} {} {}".format(
            *(file_grid + tuple(grid))))
    narr, nscal = meta["narr"], meta["nscal"]
    n = meta["lx"] * meta["ly"] * meta["lz"]
    mb = mask_bytes(meta["lx"], meta["ly"], meta["lz"], meta["mask_kind"])
    if (not 1 <= narr <= MAX_NARR or not 0 <= nscal <= MAX_NSCAL
            or tail_t != trailer_bytes(narr, nscal) or mb is None
            or d != n * meta["rb"] * narr + mb):
        raise FormatError("{} arrays and {} scalars do not match the trailer length {} and "
                          "the file size {}".format(narr, nscal, tail_t, size))
    if min(meta["step"], meta["iframe"], meta["iframe2D"]) < 0:
        raise FormatError("negative step or frame counter ({} {} {})".format(
            meta["step"], meta["iframe"], meta["iframe2D"]))
    ids = [struct.unpack_from("<i", tr, FIXED_BYTES + 4 * a)[0] for a in range(narr)]
    seen = set()
    for ident in ids:
        if ident not in KNOWN_IDS or ident in seen:
            raise FormatError("array id {} is unknown or repeated".format(ident))
        seen.add(ident)
    for c in range(1, 11):
        if 100 + c not in seen:
            raise FormatError("required array id {} is missing".format(100 + c))
    base = FIXED_BYTES + 4 * (narr + narr % 2)
    scalars = {}
    for s in range(nscal):
        ident, _pad, value = struct.unpack_from("<iid", tr, base + 16 * s)
        if ident not in SCALAR_IDS or ident in scalars:
            raise FormatError("scalar id {} is unknown or repeated".format(ident))
        scalars[ident] = value
    for ident in sorted(scalars):
        if not scalar_value_valid(ident, scalars[ident], n):
            raise FormatError("scalar id {} has an invalid value {!r}".format(ident, scalars[ident]))
    d0 = n * meta["rb"] * narr
    return dict(meta, layout="v2", size=size, ids=ids, scalars=scalars,
                offsets=[n * meta["rb"] * a for a in range(narr)], d=d, mask_offset=d0,
                mask_len=mb)


def arrays(path, desc, grid=None, data=None):
    import numpy as np
    if grid is None:
        grid = (desc["lx"], desc["ly"], desc["lz"])
    lx, ly, lz = grid
    n = lx * ly * lz
    dtype = {4: "<f4", 8: "<f8"}[desc["rb"]]
    out = {}
    raw = Path(path).read_bytes() if data is None else data
    for ident, off in zip(desc["ids"], desc["offsets"]):
        out[ident] = np.frombuffer(raw, dtype=dtype, count=n, offset=off).reshape(
            (lx, ly, lz), order="F")
    return out


def mask_of(path, desc, data=None):
    raw = Path(path).read_bytes() if data is None else data
    return raw[desc["mask_offset"]:desc["mask_offset"] + desc["mask_len"]]


def same_bits(a, b):
    """(identical, number of differing values, number of non-finite values). Bit patterns are
    compared, so -0 != +0 and one ULP is a difference; any NaN or Inf is a failure even when
    both sides hold the same pattern."""
    import numpy as np
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False, -1, -1
    uint = {4: np.uint32, 8: np.uint64, 2: np.uint16}[a.dtype.itemsize]
    ndiff = int(np.count_nonzero(a.view(uint) != b.view(uint)))
    nonfinite = int(np.count_nonzero(~np.isfinite(a)) + np.count_nonzero(~np.isfinite(b)))
    return ndiff == 0 and nonfinite == 0, ndiff, nonfinite


def bit_equal(a, b):
    """(identical, number of values whose bit patterns differ, number of non-finite values).
    Identity is decided on the bit patterns alone: two files that hold the same NaN payload at
    the same node are identical (the non-finite count is reported, not judged)."""
    import numpy as np
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False, -1, -1
    uint = {4: np.uint32, 8: np.uint64, 2: np.uint16}[a.dtype.itemsize]
    ndiff = int(np.count_nonzero(a.view(uint) != b.view(uint)))
    nonfinite = int(np.count_nonzero(~np.isfinite(a)))
    return ndiff == 0, ndiff, nonfinite


def guard(path, suffixes):
    if not any(str(path).endswith(s) for s in suffixes):
        raise SystemExit("refusing to modify {}: only copies named *{} are allowed".format(
            path, " or *".join(suffixes)))


def mutate(path, field, value):
    guard(path, (".negative",))
    data = bytearray(Path(path).read_bytes())
    t = struct.unpack_from("<i", data, len(data) - 8)[0]
    d = len(data) - t
    if field.startswith("scalval:"):          # real64 value of the scalar with id ID
        ident = int(field[8:])
        narr = struct.unpack_from("<i", data, d + FIELD["narr"])[0]
        nscal = struct.unpack_from("<i", data, d + FIELD["nscal"])[0]
        base = FIXED_BYTES + 4 * (narr + narr % 2)
        for s in range(nscal):
            if struct.unpack_from("<i", data, d + base + 16 * s)[0] == ident:
                struct.pack_into("<d", data, d + base + 16 * s + 8, float(value))
                Path(path).write_bytes(bytes(data))
                return
        raise SystemExit("no scalar with id {} in {}".format(ident, path))
    value = int(value, 0) if isinstance(value, str) else int(value)
    if field == "tail_T":
        struct.pack_into("<i", data, len(data) - 8, value)
    elif field == "magic":
        struct.pack_into("<i", data, len(data) - 4, value)
    elif field.startswith("dir:"):            # directory word K (1-based)
        k = int(field[4:])
        struct.pack_into("<i", data, d + FIXED_BYTES + 4 * (k - 1), value)
    elif field.startswith("scal:"):           # id of scalar record K (1-based)
        k = int(field[5:])
        narr = struct.unpack_from("<i", data, d + FIELD["narr"])[0]
        base = FIXED_BYTES + 4 * (narr + narr % 2)
        struct.pack_into("<i", data, d + base + 16 * (k - 1), value)
    elif field == "build_bits_flip":          # flip one build bit (value = bit number)
        old = struct.unpack_from("<i", data, d + FIELD["build_bits"])[0]
        struct.pack_into("<i", data, d + FIELD["build_bits"], old ^ (1 << value))
    elif field == "backend_code":             # bits 16-19 = value (0-15)
        if not 0 <= value <= 15:
            raise SystemExit("backend_code must be 0-15")
        old = struct.unpack_from("<i", data, d + FIELD["build_bits"])[0]
        struct.pack_into("<i", data, d + FIELD["build_bits"], (old & ~(15 << 16)) | (value << 16))
    elif field == "hip_platform":             # bit 20 = value (0 AMD, 1 NVIDIA)
        old = struct.unpack_from("<i", data, d + FIELD["build_bits"])[0]
        struct.pack_into("<i", data, d + FIELD["build_bits"], (old & ~(1 << 20)) | ((value & 1) << 20))
    else:
        struct.pack_into("<i", data, d + FIELD[field], value)
    Path(path).write_bytes(bytes(data))


def _rewrite(path, desc, ids, scalars):
    raw = Path(path).read_bytes()
    arr = arrays(path, desc, data=raw)
    meta = {name: desc[name] for name, _ in FIXED}
    write_v2(path, meta, ids, arr, scalars, mask_of(path, desc, raw))


def drop(path, drop_ids):
    guard(path, (".negative", ".control"))
    desc = parse(path)
    _rewrite(path, desc, [i for i in desc["ids"] if i not in drop_ids],
             sorted(desc["scalars"].items()))


def dropscal(path, drop_ids):
    guard(path, (".negative", ".control"))
    desc = parse(path)
    _rewrite(path, desc, desc["ids"],
             sorted((k, v) for k, v in desc["scalars"].items() if k not in drop_ids))


def layout_of(two=False, densratio=False, obstacles=False, fused=False, full=False,
              repulsive=False, monod=False, openbc=False):
    """(narr, nscal) a build writes (docs/RESTART.md, section 3)."""
    narr = 10
    if two:
        narr += 1
    if (not fused and densratio) or full:
        narr += 3
    if full:
        narr += 7
    if two and (obstacles or full):
        narr += 1
    nscal = 1 + 4                                 # id 5; ids 41-44
    if two:
        nscal += 4                                # 45-48
    if densratio:
        nscal += 2                                # 49-50
    if two and repulsive:
        nscal += 3
    if two and monod:
        nscal += 2
    if two and obstacles:
        nscal += 3                                # 1, 2, 3
    if obstacles and openbc:
        nscal += 24
    return narr, nscal


def file_size(grid, rb, narr, nscal, kind=1):
    lx, ly, lz = grid
    return narr * lx * ly * lz * rb + mask_bytes(lx, ly, lz, kind) + trailer_bytes(narr, nscal)


def size_table():
    """(case, narr, nscal, T, size) of some configurations."""
    rows = []

    def add(case, flags, grid=None, rb=None):
        narr, nscal = layout_of(**flags)
        t = trailer_bytes(narr, nscal)
        rows.append((case, narr, nscal, t, None if grid is None else file_size(grid, rb, narr, nscal)))
    g64 = (64, 64, 64)
    add("tg_p4 / tg_s4 / tg_h2 64^3 (RB 4)", dict(fused=True), g64, 4)
    add("tg_d8 64^3 (RB 8)", dict(fused=True), g64, 8)
    add("lamb_s4 64^3 (RB 4)", dict(two=True, densratio=True), g64, 4)
    add("lamb_d8 64^3 (RB 8)", dict(two=True, densratio=True), g64, 8)
    add("full lamb_d8 64^3", dict(two=True, densratio=True, full=True), g64, 8)
    add("pois_d8 16x8x16", dict(obstacles=True), (16, 8, 16), 8)
    add("obst_d8 64x8x8", dict(two=True, densratio=True, obstacles=True), (64, 8, 8), 8)
    add("obst_p4 64x8x8 (RB 4)", dict(two=True, densratio=True, obstacles=True), (64, 8, 8), 4)
    add("full obst_d8 64x8x8", dict(two=True, densratio=True, obstacles=True, full=True), (64, 8, 8), 8)
    add("TG 384^3 RB 4", dict(fused=True), (384, 384, 384), 4)
    add("TG 384^3 RB 8", dict(fused=True), (384, 384, 384), 8)
    add("512^3 two components DENSRATIO walls RB 8",
        dict(two=True, densratio=True, obstacles=True), (512, 512, 512), 8)
    return rows


def compare(path_a, path_b, nf=None, grid=None):
    ra, rb_ = Path(path_a).read_bytes(), Path(path_b).read_bytes()
    da, db_ = parse(path_a, nf, grid, ra), parse(path_b, nf, grid, rb_)
    ok = True
    if da["layout"] != db_["layout"] or da["ids"] != db_["ids"]:
        print("layout or directory differ:", da["layout"], da["ids"], db_["layout"], db_["ids"])
        return False
    aa, ab = arrays(path_a, da, grid, ra), arrays(path_b, db_, grid, rb_)
    for ident in da["ids"]:
        same, ndiff, nonfinite = bit_equal(aa[ident], ab[ident])
        print("array {:4d}: {} ({} values differ in their bits; {} non-finite values in A)".format(
            ident, "identical" if same else "DIFFERENT", ndiff, nonfinite))
        ok = ok and same
    if da["layout"] == "v2":
        ma, mb = mask_of(path_a, da, ra), mask_of(path_b, db_, rb_)
        print("mask: {}".format("identical" if ma == mb else "DIFFERENT"))
        ta, tb = ra[da["d"]:], rb_[db_["d"]:]
        print("trailer: {}".format("identical" if ta == tb else "DIFFERENT"))
        ok = ok and ta == tb and ma == mb
    return ok


def selftest():
    import numpy as np
    import shutil
    tmp = Path(__file__).resolve().parent / "selftest_tmp"
    if tmp.exists():
        shutil.rmtree(str(tmp))
    tmp.mkdir()
    lx, ly, lz = 8, 16, 8
    rng = np.random.RandomState(7)
    checks = []

    def check(name, condition):
        checks.append((name, bool(condition)))

    import contextlib
    import io

    # a two-component file with walls: narr 15, ids 1, 2, 3, 5 and the physical parameters
    ids = [100 + c for c in H_ORDER] + [301, 202, 203, 204, 401]
    arr = {i: rng.standard_normal((lx, ly, lz)) for i in ids}
    solid = solid_mask(lx, ly, lz, (0, 1, 1))
    scalars = [(1, 1234.5678901234567), (2, -0.0), (3, 60.0), (5, float(solid.sum()))] + \
        [(k, 0.1 * k) for k in range(41, 51)]
    meta = dict(iframe=2, iframe2D=3, step=104, rb=8, lx=lx, ly=ly, lz=lz,
                build_bits=0b1111, lattice=27, strdb=8, db=8, pbc_bits=6, openbc=0,
                llagrange=1, lagrange_every=10, mask_kind=1)
    f = tmp / "a.raw"
    write_v2(f, meta, ids, arr, scalars, pack_mask(solid, 1))
    nscal = len(scalars)
    t = trailer_bytes(15, nscal)
    n = lx * ly * lz
    check("T(15,14) = 104+64+224+8", t == 104 + 64 + 16 * 14 + 8)
    check("size = 15*N*8 + Mb + T", f.stat().st_size == 15 * n * 8 + ly * lz * 1 + t)
    raw = f.read_bytes()
    desc = parse(f, grid=(lx, ly, lz))
    check("counters and step", (desc["iframe"], desc["iframe2D"], desc["step"]) == (2, 3, 104))
    check("directory order kept", desc["ids"] == ids)
    check("scalar -0.0 keeps its sign", struct.pack("<d", desc["scalars"][2]) == struct.pack("<d", -0.0))
    check("x walls 8x16x8: 256 solid nodes", desc["scalars"][5] == 256.0)
    check("mask round trip (kind 1)", (unpack_mask(mask_of(f, desc), lx, ly, lz, 1) == solid).all())
    back = arrays(f, desc, (lx, ly, lz))
    check("array 401 round trip", same_bits(back[401], arr[401])[0])
    node = (3, 5, 2)
    a_index = ids.index(204)
    off = a_index * n * 8 + 8 * (node[0] + lx * (node[1] + ly * node[2]))
    check("node offset rule", struct.unpack_from("<d", raw, off)[0] == arr[204][node])
    check("first 12 bytes of the trailer = iframe iframe2D step",
          struct.unpack_from("<iii", raw, desc["d"]) == (2, 3, 104))
    check("tail = (T, magic)", struct.unpack_from("<ii", raw, len(raw) - 8) == (t, MAGIC))
    check("magic spells LBRS", raw[-4:] == b"LBRS")
    check("mask bit 0 = gi 1, bit 7 = gi 8", raw[desc["mask_offset"]] == 0b10000001)
    one = np.zeros((16, 2, 2), dtype=bool)
    one[10, 1, 0] = True                         # gi 11, gj 2, gk 1: line 2, byte 1, bit 2
    check("mask bit rule: gi 11 gj 2 gk 1", pack_mask(one, 1) == bytes([0, 0, 0, 4, 0, 0, 0, 0]))
    f2 = tmp / "k2.raw"
    write_v2(f2, dict(meta, mask_kind=2), ids, arr, scalars, pack_mask(solid, 2))
    d2 = parse(f2, grid=(lx, ly, lz))
    check("mask kind 2: size", f2.stat().st_size == 15 * n * 8 + n + t)
    check("mask kind 2: round trip", (unpack_mask(mask_of(f2, d2), lx, ly, lz, 2) == solid).all())
    s12 = rng.random_sample((12, 4, 4)) < 0.3
    check("mask kind 1, lx 12: 2 bytes per line", len(pack_mask(s12, 1)) == 2 * 16)
    check("mask kind 1, lx 12: round trip", (unpack_mask(pack_mask(s12, 1), 12, 4, 4, 1) == s12).all())

    def refused(name, path, phrase, grid=(lx, ly, lz), nf=11):
        try:
            parse(path, nf, grid)
            check("refusal " + name, False)
        except FormatError as error:
            check("refusal " + name + ": " + str(error), phrase in str(error))

    cases = [("version", "version", 3, "format version 3"),
             ("rb", "rb", 2, "bytes per real 2"),
             ("narr", "narr", 14, "do not match the trailer length"),
             ("mask_kind 0", "mask_kind", 0, "do not match the trailer length"),
             ("mask_kind 2 on a kind-1 file", "mask_kind", 2, "do not match the trailer length"),
             ("step", "step", -1, "negative step"),
             ("lx", "lx", lx + 8, "do not match"),
             ("tail_T", "tail_T", t + 8, "trailer length {} is invalid".format(t + 8))]
    for name, field, value, phrase in cases:
        g = tmp / (name.replace(" ", "_") + ".negative")
        g.write_bytes(raw)
        mutate(g, field, value)
        refused(name, g, phrase, grid=None if name == "lx" else (lx, ly, lz))
    g = tmp / "grid.negative"
    g.write_bytes(raw)
    refused("grid", g, "grid 8 16 8 differs from the input grid 16 16 8", grid=(16, 16, 8))
    g = tmp / "swapped.negative"
    g.write_bytes(raw[:-4] + struct.pack(">i", MAGIC))
    refused("byte order", g, "other byte order")
    g = tmp / "truncated.negative"
    g.write_bytes(raw[:-100])
    refused("truncated", g, "unrecognised layout")
    for name, field, value, phrase in (("duplicate id", "dir:2", 101, "array id 101 is unknown or repeated"),
                                       ("unknown id", "dir:5", 999, "array id 999 is unknown or repeated"),
                                       ("unknown scalar", "scal:2", 99, "scalar id 99 is unknown or repeated"),
                                       ("retired scalar 6", "scal:2", 6, "scalar id 6 is unknown or repeated"),
                                       ("byte order via mutate", "magic", MAGIC_SWAPPED, "other byte order")):
        g = tmp / (name.replace(" ", "_") + ".negative")
        g.write_bytes(raw)
        mutate(g, field, str(value))
        refused(name, g, phrase)
    try:
        mutate(tmp / "a.raw", "step", "1")
        check("mutate refuses a file not named *.negative", False)
    except SystemExit:
        check("mutate refuses a file not named *.negative", True)
    g = tmp / "bits.negative"
    g.write_bytes(raw)
    mutate(g, "build_bits_flip", "2")
    check("build_bits_flip 2 flips CSF", parse(g)["build_bits"] == 0b1011)
    mutate(g, "backend_code", "2")
    mutate(g, "hip_platform", "1")
    check("backend_code 2 and hip_platform 1 set bits 17 and 20 only",
          parse(g)["build_bits"] == 0b1011 | (2 << 16) | (1 << 20)
          and backend_of(parse(g)["build_bits"]) == (2, "hip_cpp on NVIDIA"))
    mutate(g, "backend_code", "1")
    mutate(g, "hip_platform", "0")
    check("backend_code 1 is bit 16 (cuda_cpp)", backend_of(parse(g)["build_bits"]) == (1, "cuda_cpp")
          and parse(g)["build_bits"] == 0b1011 | (1 << 16))

    c = tmp / "dropped.control"
    c.write_bytes(raw)
    drop(c, {202, 203, 204})
    dc = parse(c, grid=(lx, ly, lz))
    check("drop: ids", dc["ids"] == [100 + k for k in H_ORDER] + [301, 401])
    check("drop: size", c.stat().st_size == 12 * n * 8 + ly * lz + trailer_bytes(12, nscal))
    check("drop: array 401 and mask unchanged", same_bits(arrays(c, dc)[401], arr[401])[0] and
          mask_of(c, dc) == mask_of(f, desc))
    c = tmp / "notarget.negative"
    c.write_bytes(raw)
    dropscal(c, {1, 2})
    dc = parse(c, grid=(lx, ly, lz))
    check("dropscal: scalars 1 and 2 removed", sorted(dc["scalars"]) == [3, 5] + list(range(41, 51)))

    for name, ident, value, phrase in (("target nan", 1, "nan", "scalar id 1 has an invalid value"),
                                       ("target negative", 1, "-1", "scalar id 1 has an invalid value"),
                                       ("count not integer", 5, "2.5", "scalar id 5 has an invalid value"),
                                       ("count above N", 5, str(n + 1), "scalar id 5 has an invalid value"),
                                       ("wettab inf", 3, "inf", "scalar id 3 has an invalid value"),
                                       ("visc1 nan", 41, "nan", "scalar id 41 has an invalid value")):
        g = tmp / (name.replace(" ", "_") + ".negative")
        g.write_bytes(raw)
        mutate(g, "scalval:{}".format(ident), value)
        refused(name, g, phrase)
    g = tmp / "change_negative_ok.negative"
    g.write_bytes(raw)
    mutate(g, "scalval:2", "-3.5")
    check("a negative global_phi_change is valid", parse(g, grid=(lx, ly, lz))["scalars"][2] == -3.5)

    # the retired hash collides for {0,4,5} and {1,2,6}; the mask tells them apart
    iso = np.ones((64, 8, 8), dtype=np.float32)
    iso[29:35, 2:6, 2:6] = 0.0
    s1 = solid_mask(64, 8, 8, (0, 1, 1), iso)
    check("obst: 224 solid nodes, old hash 232695510", geometry_id(s1) == (224, 232695510))
    g0 = 10 + 64 * (1 + 8 * 1)                  # gi 11, gj 2, gk 2 (fluid, away from the block)
    a1, a2 = s1.copy(), s1.copy()
    for g in (0, 4, 5):
        a1[np.unravel_index(g0 + g, (64, 8, 8), order="F")] = True
    for g in (1, 2, 6):
        a2[np.unravel_index(g0 + g, (64, 8, 8), order="F")] = True
    check("collision: old hash equal", geometry_id(a1) == geometry_id(a2))
    check("collision: counts equal", a1.sum() == a2.sum() == 227)
    check("collision: masks differ in 6 nodes", int((a1 != a2).sum()) == 6 and
          pack_mask(a1) != pack_mask(a2))

    rows = b"       0  0.12345678E-02  0.12345678E-03   8.0000000    \n" \
           b"       5  0.12345679E-02  0.12345679E-03   8.0000001       0.0000000       0.0000000    \n"
    block = b"#Internal position               =         32        32        32\n#Number of points read           =          3\n"
    check("laplace rewrite: summary block removed, bytes kept", truncate_summary(rows + block) == rows)
    check("laplace rewrite: no block, unchanged", truncate_summary(rows) == rows)
    check("laplace rewrite: '#' inside a line is not a cut", truncate_summary(b"  1 #x\n" + rows) == b"  1 #x\n" + rows)

    table = {row[0]: row for row in size_table()}
    check("size tg 64^3 RB 4 = 10,518,760", table["tg_p4 / tg_s4 / tg_h2 64^3 (RB 4)"][4] == 10518760)
    check("size TG 384^3 RB 8 > 2^32", table["TG 384^3 RB 8"][4] > 2 ** 32)

    data4 = np.concatenate([rng.standard_normal(n).astype("<f4") for _ in range(11)]).tobytes()
    for layout, blob in (("L1", data4 + struct.pack("<ii", 5, 7)),
                         ("L2", data4 + bytes(len(data4)) + struct.pack("<ii", 5, 7)),
                         ("L3", data4)):
        p = tmp / (layout + ".raw")
        p.write_bytes(blob)
        d = parse(p, 11, (lx, ly, lz))
        check("legacy " + layout, d["layout"] == layout and
              (d["iframe"], d["iframe2D"]) == ((0, 0) if layout == "L3" else (5, 7)))
    check("wrap 384^3 db8", wrap32(384 ** 3 * 10 * 8) == 234881024)
    check("wrap 304^3 db8", wrap32(304 ** 3 * 10 * 8) == -2047410176)
    check("wrap 384^3 db4", wrap32(384 ** 3 * 10 * 4) == -2030043136)
    check("wrap 1024^3", wrap32(1024 ** 3 * 10 * 8) == 0)

    # compare decides on bit patterns: equal NaN payloads are identical, different ones are not
    nanarr = {i: arr[i].copy() for i in ids}
    nanarr[101][0, 0, 0] = np.nan
    fa, fb = tmp / "nan_a.raw", tmp / "nan_b.raw"
    write_v2(fa, meta, ids, nanarr, scalars, pack_mask(solid, 1))
    write_v2(fb, meta, ids, nanarr, scalars, pack_mask(solid, 1))
    with contextlib.redirect_stdout(io.StringIO()):
        same_nan = compare(fa, fb)
    check("compare: equal NaN payloads are identical", same_nan)
    other = bytearray(fb.read_bytes())
    struct.pack_into("<Q", other, 0, struct.unpack_from("<Q", other, 0)[0] ^ 1)   # other NaN payload
    fb.write_bytes(bytes(other))
    with contextlib.redirect_stdout(io.StringIO()):
        other_nan = compare(fa, fb)
    check("compare: a different NaN payload is a difference", not other_nan)
    for kind in (np.float32, np.float64):
        z = np.zeros(4, dtype=kind)
        check("equal values " + kind.__name__, same_bits(z, z.copy())[0])
        m = z.copy(); m[1] = -0.0
        check("signed zero detected " + kind.__name__, not same_bits(z, m)[0])
        o = np.ones(4, dtype=kind); p_ = o.copy(); p_[2] = np.nextafter(kind(1), kind(2))
        check("one ULP detected " + kind.__name__, not same_bits(o, p_)[0])
        q = z.copy(); q[3] = np.nan
        check("NaN refused even if equal " + kind.__name__, not same_bits(q, q.copy())[0])

    width = max(len(name) for name, _ in checks)
    for name, ok in checks:
        print("{:<{w}}  {}".format(name, "PASS" if ok else "FAIL", w=width))
    failed = sum(1 for _, ok in checks if not ok)
    print("{} checks, {} failed".format(len(checks), failed))
    shutil.rmtree(str(tmp))
    return failed == 0


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    command = argv[1]
    nf = None
    grid = None
    if "--nf" in argv:
        nf = int(argv[argv.index("--nf") + 1])
    if "--grid" in argv:
        k = argv.index("--grid")
        grid = tuple(int(x) for x in argv[k + 1:k + 4])
    if command == "selftest":
        return 0 if selftest() else 1
    if command == "info":
        desc = parse(argv[2], nf, grid)
        for key in sorted(desc):
            print("{:16s} {}".format(key, desc[key]))
        if "build_bits" in desc:
            print("{:16s} code {} ({})".format("gpu_backend", *backend_of(desc["build_bits"])))
            print("{:16s} {} (build bit {}: the high-order kernel of the C++ backends)".format(
                "ho_cpp_revision", (desc["build_bits"] >> HO_CPP_REVISION_BIT) & 1, HO_CPP_REVISION_BIT))
        return 0
    if command == "compare":
        return 0 if compare(argv[2], argv[3], nf, grid) else 1
    if command == "mutate":
        mutate(argv[2], argv[3], argv[4])
        return 0
    if command == "drop":
        drop(argv[2], set(int(x) for x in argv[3:]))
        return 0
    if command == "dropscal":
        dropscal(argv[2], set(int(x) for x in argv[3:]))
        return 0
    if command in ("geometry", "oldhash"):
        import numpy as np
        lx, ly, lz, px, py, pz = (int(x) for x in argv[3:9])
        io = bool(int(argv[9])) if len(argv) > 9 else True
        iso = None
        if argv[2] != "-":
            iso = np.fromfile(argv[2], dtype="<f4").reshape((lx, ly, lz), order="F")
        solid = solid_mask(lx, ly, lz, (px, py, pz), iso, io)
        if command == "oldhash":
            print("{} {}".format(*geometry_id(solid)))
        else:
            print("{} {}".format(int(solid.sum()), hashlib.md5(pack_mask(solid, 1)).hexdigest()))
        return 0
    if command == "truncate_summary":
        Path(argv[3]).write_bytes(truncate_summary(Path(argv[2]).read_bytes()))
        return 0
    if command == "sizes":
        for case, narr, nscal, t, size in size_table():
            print("{:46s} narr {:2d} nscal {:2d} T {:4d} size {}".format(
                case, narr, nscal, t, "-" if size is None else "{:,}".format(size)))
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
