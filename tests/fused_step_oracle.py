#!/usr/bin/env python3
"""Independent reference of one time step of the second-order fused kernel, checked on a restart file.

  fused_step_oracle.py FILE [--controls] [--json OUT]

Scope: one component with FUSED_MOMENTS, D3Q15, D3Q19 or D3Q27 without HIGHORDER, a fully periodic
box without solid nodes: the configurations of the C++ backends and of the matching CUDA Fortran
builds, in single precision (PRC 4, STRPRC 4) and (EXPERIMENTAL, 2026-12) in double precision (PRC 8)
and with 8-byte arithmetic and 4-byte storage (PRC 8, MIXEDPRC, STRPRC 4). Also (2026-12, the moment
kernel) one component with MULTIHIT, without FUSED_MOMENTS (build bit 9 set, bit 4 clear): see below.

FILE is an output/restart.raw (format 2, tests/restart_v2.py) written with lrestart_full = .true.:
it holds the moments after the last step N (arrays 101-110) and after step N-1 (arrays 201-210).
From the second the script computes one step in double precision and compares the result with the
first, field by field and node by node, against an a priori bound of the rounding error of a
kernel of the precision of the file. Exit status 0 if every value of every field is within its
bound.

Independence from the code under test: the lattice (velocities and weights) is built here from its
definition (D3Q15: rest, 6 axis and 8 body-diagonal directions; D3Q19: rest, 6 axis and 12
face-diagonal directions; D3Q27: the 27 vectors of {-1,0,1}^3; the weights from |c|^2), not read
from vars_module.f90 or from the generated stages; the step is written as collision to explicit
populations, streaming by periodic shifts and moments of the streamed populations, not as the
gather stages of gen_fused2_stages.py. Only the trailer of the file (word 'lattice', the grid, the
step, the kinds) and the scalars visc1, fx, fy, fz (ids 41-44) are taken from the run; omega =
1/(3 visc1 + 1/2) is evaluated in the arithmetic precision as LBFAST.f90 does, and treated as known
within 2 units of roundoff (the host compiler may contract the multiply-add).

The model (docs/FUSED_KERNELS.md; fused_LB_kernel of lb_cuda_fused_module.f90 with FUSED_MOMENTS):
with the stored moments p (zeroth), u (first), a2 (second-order Hermite moments,
a2_aa = sum_l (c_la^2 - cs^2) f_l, a2_ab = sum_l c_la c_lb f_l) and the body force F,
  u' = u + F/2,  a2'_ab = a2_ab + (F_a u'_b + F_b u'_a)/2   (the moment update of FUSED_MOMENTS)
  Pi = a2' - u' u'
  A2 = u' u' + (1 - omega) Pi + (u' F + F u')/2,  A1 = u' + F/2,  A0 = p - tr(A2)/(2 cs^2)
  f_l(x) = w_l [A0 + c_l.A1/cs^2 + c_l c_l : A2/(2 cs^4)] at x - c_l   (collision, then streaming)
  p = sum_l f_l,  u = sum_l c_l f_l,  a2_aa = sum_l (c_la^2 - cs^2) f_l,  a2_ab = sum_l c_la c_lb f_l.

Bound, for every output moment and node: |computed - exact| <= gamma_m S + E. S is the sum of the
absolute values of the terms the kernel accumulates into that moment: w_0 |A0(x)| for p, and
w_l |B_k(c_l)| |A_k(x - c_l)| over the coefficients A_k and the directions l with B_k(c_l) != 0 and
T(c_l) != 0, where B_k is the basis function of A_k (1, c_a/cs^2, c_a^2/(2 cs^4), c_a c_b/cs^4) and T
that of the output (1, c_a, c_a^2, c_a c_b). gamma_m = m u/(1 - m u), u = 2^-24, with m the number of
those terms plus 6 (the rounded weight and its up to three constant factors, the sum of the pair,
the product), u the unit roundoff of the arithmetic (2^-24 for PRC 4, 2^-53 for PRC 8). This holds
for any order of the summation and with or without fused multiply-adds (N. J. Higham, Accuracy and
Stability of Numerical Algorithms, 2nd ed., SIAM 2002, sections 3.1 and 4.2). E is the same sum with |A_k| replaced by a bound of the rounding error of the coefficient,
from a running error analysis of the formulas above in the order of the kernel (each operation
rounds once, |fl(a op b) - a op b| <= u |a op b|). The stored diagonal moments add the rounding of
q_aa - cs^2 p and of the constant cs^2. The inputs are not an error: the reference starts from the
stored values.

Mixed precision (8-byte arithmetic, 4-byte storage; fused_LB_kernel of CUDA Fortran): the moment update
uses the force in the arithmetic kind, the collision the force rounded to the storage kind
(real(real(fx,strdb),db)); the updated moments are rounded to the storage kind before the collision
and the ten outputs once at the end. Each of these roundings adds u_s (|value| + its error) to the
running error, u_s = 2^-24, and the final one u_s (|reference| + bound) to the bound. In single and in
double precision those roundings are the identity (u_s = 0) and the force is the same in both places.

Moment kernel (MULTIHIT, no FUSED_MOMENTS; moments_LB_kernel then fused_LB_kernel): the other buffer
(201-210) holds the moments of step N-1 already updated by the moment kernel (u' and a2', rounded to the
storage kind), so the update above is not applied again; the collision uses the force the moment kernel
stored, RN_st(F) with F = fx + ABC(x) per node in the arithmetic kind. The ABC acceleration is recomputed
here from the scalars 56-60 (abc_ampl, abc_a, abc_b, abc_c, abc_mode) and the global indices with the
formula of setup_abc_forcing (init_conditions_module.f90), in float64 and rounded once to the arithmetic
kind; numpy's sin and cos may differ from those of the host library, so ABC is treated as known within one
unit of the arithmetic kind (as omega within two), an error carried by the running error analysis.

--controls repeats the comparison against four deliberately wrong references (a direction pair
dropped, the off-diagonal second-order factor 1/(2 cs^4) instead of 1/cs^4, omega and the axis
weight changed by 1e-4 in relative terms) and prints how far outside the bound the computed step then
is: a reference error of that kind and size is detected when the ratio exceeds 1.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import restart_v2 as rv  # noqa: E402

# unit roundoff of the arithmetic (U) and of the rounding to the storage kind when it differs from the
# arithmetic (US; 0 otherwise); set by main() from the kinds of the file
U = 2.0 ** -24
US = 0.0
CS2 = 1.0 / 3.0
NAMES = ["p*", "u", "v", "w", "pxx", "pyy", "pzz", "pxy", "pxz", "pyz"]
# output moments: name, axis indices of T(c); diagonal second-order moments are stored as
# q_aa - cs^2 p
OUT_T = [("p*", ()), ("u", (0,)), ("v", (1,)), ("w", (2,)), ("qxx", (0, 0)), ("qyy", (1, 1)),
         ("qzz", (2, 2)), ("pxy", (0, 1)), ("pxz", (0, 2)), ("pyz", (1, 2))]
# coefficients A_k: axis indices of B_k(c) and the constant factor of B_k
COEF = [((), 1.0), ((0,), 1.0 / CS2), ((1,), 1.0 / CS2), ((2,), 1.0 / CS2),
        ((0, 0), 0.5 / CS2 ** 2), ((1, 1), 0.5 / CS2 ** 2), ((2, 2), 0.5 / CS2 ** 2),
        ((0, 1), 1.0 / CS2 ** 2), ((0, 2), 1.0 / CS2 ** 2), ((1, 2), 1.0 / CS2 ** 2)]


def lattice(q):
    """Velocities and weights of D3Qq from the definition of the lattice."""
    cube = [c for c in itertools.product((-1, 0, 1), repeat=3)]
    keep = {15: (0, 1, 3), 19: (0, 1, 2), 27: (0, 1, 2, 3)}[q]
    wt = {15: {0: 2 / 9, 1: 1 / 9, 3: 1 / 72}, 19: {0: 1 / 3, 1: 1 / 18, 2: 1 / 36},
          27: {0: 8 / 27, 1: 2 / 27, 2: 1 / 54, 3: 1 / 216}}[q]
    c = [x for x in cube if sum(a * a for a in x) in keep]
    w = [wt[sum(a * a for a in x)] for x in c]
    assert len(c) == q and abs(sum(w) - 1) < 1e-15
    for a in range(3):
        for b in range(3):
            m2 = sum(wl * cl[a] * cl[b] for wl, cl in zip(w, c))
            assert abs(m2 - (CS2 if a == b else 0.0)) < 1e-15
    return c, w


def prod(c, idx):
    r = 1
    for a in idx:
        r *= c[a]
    return r


class EB:
    """A value (float64 array, the exact result of the operations on the inputs) and a bound of the
    error of the same operations in the arithmetic precision (running error analysis)."""

    def __init__(self, v, e=0.0):
        self.v = np.asarray(v, dtype=np.float64)
        self.e = np.zeros_like(self.v) + e

    def __add__(self, o):
        o = o if isinstance(o, EB) else EB(o)
        v = self.v + o.v
        e = self.e + o.e
        return EB(v, e + U * (np.abs(v) + e))

    def __sub__(self, o):
        o = o if isinstance(o, EB) else EB(o)
        v = self.v - o.v
        e = self.e + o.e
        return EB(v, e + U * (np.abs(v) + e))

    def __mul__(self, o):
        o = o if isinstance(o, EB) else EB(o)
        v = self.v * o.v
        e = np.abs(self.v) * o.e + np.abs(o.v) * self.e + self.e * o.e
        return EB(v, e + U * (np.abs(v) + e))

    def to_storage(self):
        """Rounding to the storage kind (identity when it is the arithmetic kind)."""
        return EB(self.v, self.e + US * (np.abs(self.v) + self.e))


def coefficients(m, omega, F, Fs=None, update=True):
    """Post-collision coefficients A_k (EB) of every node from the stored moments m[0..9] (float64
    arrays of the stored values), in the order of the operations of the kernel. F: the force in the
    arithmetic kind (the moment update); Fs: the force rounded to the storage kind (the collision;
    F when omitted). Each force is a float or an array, or an EB with its error. update: False for the
    moment kernel (the stored moments are already updated)."""
    p, u, v, w, pxx, pyy, pzz, pxy, pxz, pyz = [EB(x) for x in m]
    fx, fy, fz = [x if isinstance(x, EB) else EB(x) for x in F]
    half = EB(0.5)
    if update:
        # moment update of FUSED_MOMENTS (the division by ONE is exact), in the arithmetic kind, its
        # results rounded to the storage kind
        um, vm, wm = u + half * fx, v + half * fy, w + half * fz
        pxx, pyy, pzz = pxx + fx * um, pyy + fy * vm, pzz + fz * wm
        pxy = pxy + half * (fy * um + fx * vm)
        pxz = pxz + half * (fz * um + fx * wm)
        pyz = pyz + half * (fz * vm + fy * wm)
        u, v, w = um.to_storage(), vm.to_storage(), wm.to_storage()
        pxx, pyy, pzz = pxx.to_storage(), pyy.to_storage(), pzz.to_storage()
        pxy, pxz, pyz = pxy.to_storage(), pxz.to_storage(), pyz.to_storage()
    fx, fy, fz = [x if isinstance(x, EB) else EB(x) for x in (F if Fs is None else Fs)]
    # non-equilibrium part
    pxx, pyy, pzz = pxx - u * u, pyy - v * v, pzz - w * w
    pxy, pxz, pyz = pxy - u * v, pxz - u * w, pyz - v * w
    om = EB(1.0) - omega
    a_xx = u * u + om * pxx + u * fx
    a_yy = v * v + om * pyy + v * fy
    a_zz = w * w + om * pzz + w * fz
    a_xy = u * v + om * pxy + half * (u * fy + v * fx)
    a_xz = u * w + om * pxz + half * (u * fz + w * fx)
    a_yz = v * w + om * pyz + half * (v * fz + w * fy)
    a0 = p - EB(1.5) * (a_xx + a_yy + a_zz)
    return [a0, u + half * fx, v + half * fy, w + half * fz, a_xx, a_yy, a_zz, a_xy, a_xz, a_yz]


def abc_field(desc, sc, db):
    """The ABC acceleration of setup_abc_forcing on the global grid (float64 arrays of the values rounded to the
    arithmetic kind): a_x = a0 (A sin(k z) + C cos(k y)), a_y = a0 (B sin(k x) + A cos(k z)), a_z = a0 (C sin(k y) +
    B cos(k x)), k = 2 pi m, x = (gi-1)/lx."""
    lx, ly, lz = desc["lx"], desc["ly"], desc["lz"]
    a0, ca, cb, cc = (float(sc[i]) for i in (56, 57, 58, 59))
    k = 2.0 * np.pi * float(int(round(sc[60])))
    hx = (np.arange(lx, dtype=np.float64)) / lx
    hy = (np.arange(ly, dtype=np.float64)) / ly
    hz = (np.arange(lz, dtype=np.float64)) / lz
    X, Y, Z = np.meshgrid(hx, hy, hz, indexing="ij")
    ax = a0 * (ca * np.sin(k * Z) + cc * np.cos(k * Y))
    ay = a0 * (cb * np.sin(k * X) + ca * np.cos(k * Z))
    az = a0 * (cc * np.sin(k * Y) + cb * np.cos(k * X))
    rd = np.float32 if db == 4 else np.float64
    return [x.astype(rd).astype(np.float64) for x in (ax, ay, az)]


def step(A, c, w, factors, drop=()):
    """One step with explicit populations from the coefficients A (float64 arrays): returns the ten
    output moments (p, u, v, w, qxx, qyy, qzz, pxy, pxz, pyz with q_aa = sum c_a^2 f)."""
    out = [np.zeros_like(A[0]) for _ in OUT_T]
    for l, (cl, wl) in enumerate(zip(c, w)):
        if l in drop:
            continue
        f = np.zeros_like(A[0])
        for k, (idx, _) in enumerate(COEF):
            b = prod(cl, idx)
            if b:
                f += wl * factors[k] * b * A[k]
        f = np.roll(f, shift=cl, axis=(0, 1, 2))       # pull: f(x) <- f(x - c_l)
        for j, (_, idx) in enumerate(OUT_T):
            t = prod(cl, idx)
            if t:
                out[j] += t * f
    return out


def bounds(A, Aerr, c, w):
    """gamma_m S + E of every output moment and node (before the diagonal correction)."""
    S = [np.zeros_like(A[0]) for _ in OUT_T]
    E = [np.zeros_like(A[0]) for _ in OUT_T]
    nterms = [0] * len(OUT_T)
    for cl, wl in zip(c, w):
        shifted = None
        for j, (_, idx) in enumerate(OUT_T):
            if prod(cl, idx) == 0:
                continue
            if shifted is None:
                shifted = [(np.roll(np.abs(A[k]), shift=cl, axis=(0, 1, 2)),
                            np.roll(Aerr[k], shift=cl, axis=(0, 1, 2)))
                           for k in range(len(COEF))]
            for k, (bidx, fac) in enumerate(COEF):
                if prod(cl, bidx) == 0:
                    continue
                mag = wl * fac
                S[j] += mag * shifted[k][0]
                E[j] += mag * shifted[k][1]
                nterms[j] += 1
    out = []
    for j in range(len(OUT_T)):
        m = nterms[j] + 6
        out.append(m * U / (1 - m * U) * S[j] + E[j])
    return out, nterms


def compare(F32, ref, bnd, mant=23):
    """Per field: largest |computed - reference|, largest ratio to the bound, the field scale (ulp: of
    the stored kind, mant bits of mantissa)."""
    res = []
    for j, name in enumerate(NAMES):
        d = np.abs(F32[j] - ref[j])
        scale = float(np.max(np.abs(ref[j])))
        ratio = float(np.max(d / bnd[j])) if np.all(bnd[j] > 0) else float("inf")
        ulp = 2.0 ** (np.floor(np.log2(scale)) - mant) if scale > 0 else float("nan")
        res.append({"field": name, "max_abs_diff": float(np.max(d)), "scale": scale,
                    "diff_over_scale": float(np.max(d)) / scale if scale > 0 else float("nan"),
                    "diff_in_ulp_of_scale": float(np.max(d)) / ulp if scale > 0 else float("nan"),
                    "max_ratio_to_bound": ratio,
                    "nodes_different": int(np.count_nonzero(d)),
                    "max_bound_over_scale": float(np.max(bnd[j])) / scale if scale > 0 else float("nan")})
    return res


def stored(o):
    """The stored moments from the outputs: q_aa - cs^2 p for the diagonal ones."""
    s = list(o)
    for j in (4, 5, 6):
        s[j] = o[j] - CS2 * o[0]
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    desc = rv.parse(a.file)
    kinds = (desc.get("rb"), desc.get("db"), desc.get("strdb"))
    if desc.get("layout") != "v2" or kinds not in ((4, 4, 4), (8, 8, 8), (4, 8, 4)):
        sys.exit("ORACLE ERROR: a format-2 file of a build with PRC 4, PRC 8 or PRC 8 MIXEDPRC STRPRC 4 is needed")
    global U, US
    db, strdb = desc["db"], desc["strdb"]
    U = 2.0 ** -24 if db == 4 else 2.0 ** -53
    US = 2.0 ** -24 if (db == 8 and strdb == 4) else 0.0
    mant = 23 if strdb == 4 else 52
    if any(200 + c not in desc["ids"] for c in range(1, 11)):
        sys.exit("ORACLE ERROR: the file holds one buffer only: write it with lrestart_full = .true.")
    q = desc["lattice"]
    if q not in (15, 19, 27):
        sys.exit("ORACLE ERROR: lattice {} unknown".format(q))
    bits = desc["build_bits"]
    for b, name in ((0, "TWOCOMPONENT"), (3, "INTERNAL_OBSTACLES"), (11, "HIGHORDER")):
        if (bits >> b) & 1:
            sys.exit("ORACLE ERROR: {} is outside the scope of this reference".format(name))
    moment_kernel = not (bits >> 4) & 1
    if moment_kernel and not (bits >> 9) & 1:
        sys.exit("ORACLE ERROR: without FUSED_MOMENTS only MULTIHIT (one component, the moment kernel) is in the scope")
    if moment_kernel and any(i not in desc["scalars"] for i in (56, 57, 58, 59, 60)):
        sys.exit("ORACLE ERROR: a MULTIHIT file without the scalars 56-60 of the ABC forcing")
    if desc["pbc_bits"] != 7 or desc["openbc"] != 0:
        sys.exit("ORACLE ERROR: the box must be fully periodic without open faces")
    arr = rv.arrays(a.file, desc)
    new = [arr[100 + c].astype(np.float64) for c in range(1, 11)]
    old = [arr[200 + c].astype(np.float64) for c in range(1, 11)]
    sc = desc["scalars"]
    if db == 4:
        visc1 = np.float32(sc[41])
        F = [float(np.float32(sc[i])) for i in (42, 43, 44)]
        omega32 = np.float32(1.0) / (visc1 * np.float32(3.0) + np.float32(0.5))
    else:
        visc1 = np.float64(sc[41])
        F = [float(np.float64(sc[i])) for i in (42, 43, 44)]
        omega32 = np.float64(1.0) / (visc1 * np.float64(3.0) + np.float64(0.5))
    # the force of the collision: rounded to the storage kind (fluid nodes)
    Fs = [float(np.float32(x)) for x in F] if strdb == 4 else list(F)
    omega = EB(float(omega32), 2 * U * float(omega32))
    c, w = lattice(q)
    factors = [fac for _, fac in COEF]
    Fsum = [float(n_ * f) for n_, f in zip([desc["lx"] * desc["ly"] * desc["lz"]] * 3, F)]
    if moment_kernel:
        # the force stored by the moment kernel: RN_st(RN_db(fx + ABC)), ABC within one unit of the arithmetic kind
        abc = abc_field(desc, sc, db)
        rd = np.float32 if db == 4 else np.float64
        Fn = [(rd(F[a]) + abc[a].astype(rd)).astype(rd).astype(np.float64) for a in range(3)]
        Fsn = [x.astype(np.float32).astype(np.float64) for x in Fn] if strdb == 4 else Fn
        Fs = [EB(Fsn[a], U * np.abs(abc[a]) + U * np.abs(Fn[a]) + US * np.abs(Fn[a])) for a in range(3)]
        Fsum = [float(np.sum(x)) for x in Fsn]
        coef = coefficients(old, omega, Fs, Fs, update=False)
    else:
        coef = coefficients(old, omega, F, Fs)
    A = [x.v for x in coef]
    Aerr = [x.e for x in coef]
    o = step(A, c, w, factors)
    raw_bnd, nterms = bounds(A, Aerr, c, w)
    # stored diagonal moments: q_aa - fl(1/3) p, one more rounding and the error of the constant
    bnd = list(raw_bnd)
    cs2_err = abs(CS2 - float(np.float32(CS2) if db == 4 else np.float64(CS2)))
    for j in (4, 5, 6):
        bnd[j] = (raw_bnd[j] + CS2 * raw_bnd[0] + cs2_err * (np.abs(o[0]) + raw_bnd[0]) +
                  2 * U * (np.abs(o[j]) + raw_bnd[j] + CS2 * (np.abs(o[0]) + raw_bnd[0])))
    ref = stored(o)
    # the final rounding to the storage kind (mixed precision)
    if US > 0:
        bnd = [b + US * (np.abs(r) + b) for b, r in zip(bnd, ref)]
    res = compare(new, ref, bnd, mant)
    n = desc["lx"] * desc["ly"] * desc["lz"]
    # conservation in the reference and in the file: sums over the box
    cons = {"sum_p_before": float(np.sum(old[0])), "sum_p_after_file": float(np.sum(new[0])),
            "sum_p_after_reference": float(np.sum(ref[0]))}
    for j, ax in ((1, 0), (2, 1), (3, 2)):
        cons["sum_{}_increase_file".format(NAMES[j])] = float(np.sum(new[j]) - np.sum(old[j]))
        cons["sum_{}_increase_reference".format(NAMES[j])] = float(np.sum(ref[j]) - np.sum(old[j]))
        cons["sum_{}_increase_expected".format(NAMES[j])] = Fsum[ax]
    ok = all(r["max_ratio_to_bound"] <= 1.0 for r in res)
    print("ORACLE {}: D3Q{}, grid {}x{}x{}, step {} from {}, visc1 {:.9g}, omega {:.9g}, force {}{}".format(
        a.file, q, desc["lx"], desc["ly"], desc["lz"], desc["step"], desc["step"] - 1, float(visc1),
        float(omega32), F, "; moment kernel (MULTIHIT, abc_ampl {:g}, mode {:d})".format(
            desc["scalars"][56], int(round(desc["scalars"][60]))) if moment_kernel else ""))
    if (db, strdb) != (4, 4):
        print("  kinds: arithmetic {} bytes (u = 2^{}), storage {} bytes{}".format(
            db, -24 if db == 4 else -53, strdb, " (rounding u_s = 2^-24)" if US > 0 else ""))
    print("  terms accumulated per output moment: " + " ".join(
        "{}:{}".format(nm, t) for (nm, _), t in zip(OUT_T, nterms)))
    print("  {:5s} {:>12s} {:>11s} {:>10s} {:>9s} {:>10s} {:>11s}".format(
        "field", "max|diff|", "scale", "diff/scale", "ulp", "diff/bound", "bound/scale"))
    for r in res:
        print("  {:5s} {:12.4e} {:11.4e} {:10.3e} {:9.2f} {:10.4f} {:11.3e}".format(
            r["field"], r["max_abs_diff"], r["scale"], r["diff_over_scale"],
            r["diff_in_ulp_of_scale"], r["max_ratio_to_bound"], r["max_bound_over_scale"]))
    print("  conservation: sum p* before {:.9e}, after (file) {:.9e}, after (reference) {:.9e}".format(
        cons["sum_p_before"], cons["sum_p_after_file"], cons["sum_p_after_reference"]))
    print("  momentum increase per component (file / reference / sum of the force): " + "; ".join(
        "{:.6e} / {:.6e} / {:.6e}".format(cons["sum_{}_increase_file".format(nm)],
                                          cons["sum_{}_increase_reference".format(nm)],
                                          cons["sum_{}_increase_expected".format(nm)])
        for nm in ("u", "v", "w")))
    out = {"file": a.file, "lattice": q, "step": desc["step"], "fields": res, "conservation": cons,
           "pass": ok}
    if a.controls:
        ctrl = {}
        bad = {"drop_pair_1_2": dict(drop=(1, 2)),
               "offdiag_factor_halved": dict(factors=[f if k < 7 else f / 2 for k, f in enumerate(factors)])}
        for name, kw in bad.items():
            oc = step(A, c, w, kw.get("factors", factors), kw.get("drop", ()))
            rc = compare(new, stored(oc), bnd, mant)
            ctrl[name] = max(r["max_ratio_to_bound"] for r in rc)
        A_om = [x.v for x in (coefficients(old, EB(float(omega32) * (1 + 1e-4)), Fs, Fs, update=False)
                              if moment_kernel else coefficients(old, EB(float(omega32) * (1 + 1e-4)), F, Fs))]
        ctrl["omega_rel_1e-4"] = max(r["max_ratio_to_bound"] for r in compare(new, stored(step(A_om, c, w, factors)), bnd, mant))
        w_ax = [wl * (1 + 1e-4) if sum(x * x for x in cl) == 1 else wl for cl, wl in zip(c, w)]
        ctrl["axis_weight_rel_1e-4"] = max(r["max_ratio_to_bound"] for r in compare(new, stored(step(A, c, w_ax, factors)), bnd, mant))
        out["controls"] = ctrl
        print("  controls (largest |computed - wrong reference| / bound; > 1 = detected): " + "; ".join(
            "{} {:.3g}".format(k, v) for k, v in ctrl.items()))
    print("ORACLE {}: {}".format("PASS" if ok else "FAIL", a.file))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
