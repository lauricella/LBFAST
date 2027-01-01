#!/usr/bin/env python3
"""Independent reference of one time step of the high-order D3Q27 fused kernel, checked on a restart file.

  highorder_step_oracle.py FILE [--controls] [--json OUT] [--abc-field FIELD]

Scope: D3Q27 with HIGHORDER, one component with FUSED_MOMENTS, a fully periodic box without solid nodes: the
configurations of fused_LB_kernel_h of CUDA Fortran and of the high-order kernel of the C++ backends
(EXPERIMENTAL, branch cpp-highorder), in single precision (PRC 4), double precision (PRC 8) and with 8-byte
arithmetic and 4-byte storage (PRC 8, MIXEDPRC, STRPRC 4). Also HIGHORDER with MULTIHIT: one component with MULTIHIT,
without FUSED_MOMENTS (build bit 9 set, bit 4 clear; branch cpp-highorder-multihit, 2027-01): see below.

FILE is an output/restart.raw (format 2, tests/restart_v2.py) written with lrestart_full = .true.: it holds the
moments after the last step N (arrays 101-110) and after step N-1 (arrays 201-210). From the second the script
computes one step in double precision and compares the result with the first, field by field and node by node,
against an a priori bound of the rounding error of a kernel of the precision of the file. Exit status 0 if every
value of every field is within its bound.

Independence from the code under test: the lattice is the 27 vectors of {-1,0,1}^3 with the weights of their
|c|^2; the populations are written with the 27 tensor-product Hermite polynomials evaluated at the lattice
velocities, H_k(c) = h_ex(c_x) h_ey(c_y) h_ez(c_z), h_0 = 1, h_1 = c, h_2 = c^2 - cs^2, with the norms
N_k = prod n_e, n_0 = 1, n_1 = cs^2, n_2 = 2 cs^4 (the Gram matrix of this basis is checked to be diagonal with
these norms); the coefficients of orders three to six are computed from their definition (below), not from the
generated formulas; the step is collision to explicit populations, streaming by periodic shifts and moments of
the streamed populations, not the gather stages of gen_fused2_stages.py (which pair the directions, subtract the
value of the node and use the elements of Minv_mrt). Only the trailer of the file and the scalars visc1, fx, fy,
fz (ids 41-44) are taken from the run.

Moment kernel (MULTIHIT, no FUSED_MOMENTS; moments_LB_kernel then fused_LB_kernel_h): as in tests/fused_step_oracle.py,
the other buffer (201-210) holds the moments of step N-1 already updated by the moment kernel (u' and a2', rounded to
the storage kind), so the update is not applied again, and the collision uses the force the moment kernel stored at
every node of the tile and of its halo, RN_st(RN_db(fx + ABC(x))). The ABC acceleration is either recomputed here from
the scalars 56-60 and the global indices in float64 (numpy's sin and cos, rounded once to the arithmetic kind), known
within one unit of the arithmetic kind of each value plus four units of its scale a0 (|A| + |B| + |C|) (the field of
revision 2 is within 2 units of that scale of the exact one, as measured), an error carried by the running error
analysis; or, with --abc-field FIELD, read from FIELD, the raw ABCx, ABCy, ABCz of the whole box in Fortran order in
the arithmetic kind, as tests/abc_field_check field writes it (the field of revision 2 is the same on every qualified
host toolchain, and the fingerprint the run prints tells whether it is the field of the file), and then exact. The
high-order coefficients do not depend on the force; they use the stored, already updated, u' and a2'.

The model (fused_LB_kernel_h of lb_cuda_fused_module.f90; docs/FUSED_KERNELS.md): the second-order part is that
of tests/fused_step_oracle.py (moment update of FUSED_MOMENTS, Pi = a2' - u' u', the post-collision coefficients
A0, A1, A2 with the Guo forcing terms, the trace of A2 moved into A0). The coefficients of orders three to six,
one per multi-index k = (ex, ey, ez) with every exponent at most 2 and ex + ey + ez >= 3 (17 of them), are
  h_k = E_k + N_k,  E_k = prod_i u_(alpha_i),  N_k = sum over the pairs i < j of the indices alpha_1..alpha_n of k
        of B_(alpha_i alpha_j) prod_(l != i, j) u_(alpha_l),   B = (1 - omega) Pi
(the equilibrium Hermite coefficient of a unit density and its regularized non-equilibrium part, Malaspinas,
Phys. Rev. E 2015; the forcing term is of second order only), and the post-collision population is
  f_l = w_l [A0 + c_l.A1/cs^2 + c_l c_l : A2/(2 cs^4) + sum_k H_k(c_l) h_k / N_k].

Bound, for every output moment and node: |computed - exact| <= gamma_m (S2 + SH) + E2 + EH. S2 and E2 are those of
fused_step_oracle.py for the second-order terms. SH is the sum, over the coefficients k and the directions l with
C = w_l H_k(c_l)/N_k != 0 and T(c_l) != 0, of |C| (|h_k(x - c_l)| + |h_k(x + c_l)| + 2 |h_k(x)|): the kernels
gather each direction pair (l, l') = (c, -c) once as C (h(x-c) + h(x+c) - 2 h(x)) or C (h(x-c) - h(x+c)) (the
value of the node subtracted, exact by orthogonality), so the magnitudes of the three operands enter; the bound
counts each pair twice, once per direction, which only enlarges it. EH is the same sum with |h| replaced by the
error bound of h_k: for a product of d factors and a sum of t terms, gamma_(d + t + 1) times the sum of the
absolute values of the terms, plus the first-order propagation of the error bounds of u, v, w and B (from the
running error analysis of the second-order part). m is the number of terms accumulated into the moment plus 10
(the rounded constant C, the subtractions of the pair, the product, the separate accumulator and its final
addition). gamma_m = m u/(1 - m u). This holds for any order of the summations and with or without fused
multiply-adds (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., sections 3.1 and 4.2). The
rounding to the storage kind (mixed precision) is treated as in fused_step_oracle.py.

--controls repeats the comparison against wrong references and prints how far outside the bound the computed step
then is (detected when the ratio exceeds 1): the second-order model without the terms of orders three to six; the
coefficients without their non-equilibrium part; without the factor (1 - omega); without the coefficient xxyyzz;
the sign of the coefficient xxy changed; omega changed by 1e-4 in relative terms; in the mode of MULTIHIT also the
force without the ABC field, the ABC field of the neighbouring node in x, and the moment update applied a second time
(the model of FUSED_MOMENTS on the moments the moment kernel already updated).
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import restart_v2 as rv  # noqa: E402

U = 2.0 ** -24
US = 0.0
CS2 = 1.0 / 3.0
NAMES = ["p*", "u", "v", "w", "pxx", "pyy", "pzz", "pxy", "pxz", "pyz"]
OUT_T = [("p*", ()), ("u", (0,)), ("v", (1,)), ("w", (2,)), ("qxx", (0, 0)), ("qyy", (1, 1)),
         ("qzz", (2, 2)), ("pxy", (0, 1)), ("pxz", (0, 2)), ("pyz", (1, 2))]
# second-order coefficients A_k: axis indices of B_k(c) and its constant factor (the trace of A2 in A0)
COEF2 = [((), 1.0), ((0,), 1.0 / CS2), ((1,), 1.0 / CS2), ((2,), 1.0 / CS2),
         ((0, 0), 0.5 / CS2 ** 2), ((1, 1), 0.5 / CS2 ** 2), ((2, 2), 0.5 / CS2 ** 2),
         ((0, 1), 1.0 / CS2 ** 2), ((0, 2), 1.0 / CS2 ** 2), ((1, 2), 1.0 / CS2 ** 2)]
# the 17 multi-indices of orders three to six of the D3Q27 tensor-product basis
HIGH = [e for e in itertools.product(range(3), repeat=3) if sum(e) >= 3]
HIGH.sort(key=lambda e: (sum(e), e))


def lattice():
    c = [x for x in itertools.product((-1, 0, 1), repeat=3)]
    wt = {0: 8 / 27, 1: 2 / 27, 2: 1 / 54, 3: 1 / 216}
    w = [wt[sum(a * a for a in x)] for x in c]
    assert len(c) == 27 and abs(sum(w) - 1) < 1e-15
    return c, w


def h1(e, x):
    return (1.0, float(x), float(x * x) - CS2)[e]


def n1(e):
    return (1.0, CS2, 2 * CS2 * CS2)[e]


def H(e, cl):
    return h1(e[0], cl[0]) * h1(e[1], cl[1]) * h1(e[2], cl[2])


def N(e):
    return n1(e[0]) * n1(e[1]) * n1(e[2])


def check_basis(c, w):
    """The 27 tensor-product polynomials are orthogonal with the D3Q27 weights, with the norms N."""
    basis = list(itertools.product(range(3), repeat=3))
    for e1 in basis:
        for e2 in basis:
            g = sum(wl * H(e1, cl) * H(e2, cl) for wl, cl in zip(w, c))
            assert abs(g - (N(e1) if e1 == e2 else 0.0)) < 1e-14, (e1, e2, g)


def prod(c, idx):
    r = 1
    for a in idx:
        r *= c[a]
    return r


class EB:
    """A value (float64 array) and a bound of the error of the same operations in the arithmetic precision."""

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
        return EB(self.v, self.e + US * (np.abs(self.v) + self.e))


def coefficients(m, omega, F, Fs, update=True):
    """Second-order post-collision coefficients A (EB) and the nine values u, v, w, B = (1 - omega) Pi (EB) of every
    node, from the stored moments m[0..9], in the order of the operations of the model. F: the force of the moment
    update, Fs: the force of the collision (floats, arrays or EB). update: False for the moment kernel (MULTIHIT: the
    stored moments are already updated)."""
    p, u, v, w, pxx, pyy, pzz, pxy, pxz, pyz = [EB(x) for x in m]
    half = EB(0.5)
    if update:
        fx, fy, fz = [x if isinstance(x, EB) else EB(x) for x in F]
        um, vm, wm = u + half * fx, v + half * fy, w + half * fz
        pxx, pyy, pzz = pxx + fx * um, pyy + fy * vm, pzz + fz * wm
        pxy = pxy + half * (fy * um + fx * vm)
        pxz = pxz + half * (fz * um + fx * wm)
        pyz = pyz + half * (fz * vm + fy * wm)
        u, v, w = um.to_storage(), vm.to_storage(), wm.to_storage()
        pxx, pyy, pzz = pxx.to_storage(), pyy.to_storage(), pzz.to_storage()
        pxy, pxz, pyz = pxy.to_storage(), pxz.to_storage(), pyz.to_storage()
    fx, fy, fz = [x if isinstance(x, EB) else EB(x) for x in Fs]
    pxx, pyy, pzz = pxx - u * u, pyy - v * v, pzz - w * w
    pxy, pxz, pyz = pxy - u * v, pxz - u * w, pyz - v * w
    om = EB(1.0) - omega
    B = [om * pxx, om * pyy, om * pzz, om * pxy, om * pxz, om * pyz]
    a_xx = u * u + om * pxx + u * fx
    a_yy = v * v + om * pyy + v * fy
    a_zz = w * w + om * pzz + w * fz
    a_xy = u * v + om * pxy + half * (u * fy + v * fx)
    a_xz = u * w + om * pxz + half * (u * fz + w * fx)
    a_yz = v * w + om * pyz + half * (v * fz + w * fy)
    a0 = p - EB(1.5) * (a_xx + a_yy + a_zz)
    A = [a0, u + half * fx, v + half * fy, w + half * fz, a_xx, a_yy, a_zz, a_xy, a_xz, a_yz]
    return A, [u, v, w], B


BIDX = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (0, 2): 4, (1, 2): 5}


def high_coefficients(vel, B, drop_neq=False, unrelaxed=None):
    """The 17 coefficients h_k (value, error bound) from their definition: E_k the product of the velocity
    components of the indices of k, N_k the sum over the pairs of indices of one component of B times the velocity
    components of the other indices. vel: [u, v, w] (EB), B: the six components of (1 - omega) Pi (EB)."""
    out = []
    for e in HIGH:
        idx = [a for a in range(3) for _ in range(e[a])]
        n = len(idx)
        # E_k: product of n factors
        ev = np.ones_like(vel[0].v)
        for a in idx:
            ev = ev * vel[a].v
        terms_abs = np.abs(ev)
        nterm = 1
        prop = np.zeros_like(ev)
        for i, a in enumerate(idx):
            others = np.ones_like(ev)
            for j, b in enumerate(idx):
                if j != i:
                    others = others * np.abs(vel[b].v)
            prop += vel[a].e * others
        val = ev.copy()
        if not drop_neq:
            Bsrc = B if unrelaxed is None else unrelaxed
            for i in range(n):
                for j in range(i + 1, n):
                    bk = Bsrc[BIDX[(min(idx[i], idx[j]), max(idx[i], idx[j]))]]
                    rest = [idx[l] for l in range(n) if l != i and l != j]
                    t = bk.v.copy()
                    for a in rest:
                        t = t * vel[a].v
                    val += t
                    terms_abs = terms_abs + np.abs(t)
                    nterm += 1
                    # propagation of the input errors through this term
                    others = np.ones_like(t)
                    for a in rest:
                        others = others * np.abs(vel[a].v)
                    prop += bk.e * others
                    for q, a in enumerate(rest):
                        o2 = np.abs(bk.v)
                        for q2, b in enumerate(rest):
                            if q2 != q:
                                o2 = o2 * np.abs(vel[b].v)
                        prop += vel[a].e * o2
        g = (n + nterm + 1) * U
        out.append(EB(val, g / (1 - g) * terms_abs + prop * (1 + 4 * n * U)))
    return out


def step(A, Hc, c, w, drop=(), sign=None):
    """One step with explicit populations: the ten output moments (q_aa = sum c_a^2 f)."""
    out = [np.zeros_like(A[0]) for _ in OUT_T]
    for l, (cl, wl) in enumerate(zip(c, w)):
        f = np.zeros_like(A[0])
        for k, (idx, fac) in enumerate(COEF2):
            b = prod(cl, idx)
            if b:
                f += wl * fac * b * A[k]
        for k, e in enumerate(HIGH):
            if k in drop:
                continue
            hk = H(e, cl)
            if hk:
                f += wl * hk / N(e) * (sign[k] if sign else 1.0) * Hc[k]
        f = np.roll(f, shift=cl, axis=(0, 1, 2))
        for j, (_, idx) in enumerate(OUT_T):
            t = prod(cl, idx)
            if t:
                out[j] += t * f
    return out


def bounds(A, Aerr, Hc, Herr, c, w):
    """gamma_m (S2 + SH) + E2 + EH of every output moment and node (before the diagonal correction). The terms of a
    direction do not depend on the output moment, only whether T(c_l) vanishes, so they are summed once per direction."""
    S = [np.zeros_like(A[0]) for _ in OUT_T]
    E = [np.zeros_like(A[0]) for _ in OUT_T]
    nterms = [0] * len(OUT_T)
    absA = [np.abs(x) for x in A]
    absH = [np.abs(x) for x in Hc]
    for cl, wl in zip(c, w):
        js = [j for j, (_, idx) in enumerate(OUT_T) if prod(cl, idx) != 0]
        if not js:
            continue
        ncl = tuple(-x for x in cl)
        sl = np.zeros_like(A[0])
        el = np.zeros_like(A[0])
        nt = 0
        for k, (bidx, fac) in enumerate(COEF2):
            if prod(cl, bidx) == 0:
                continue
            mag = wl * fac
            sl += mag * np.roll(absA[k], shift=cl, axis=(0, 1, 2))
            el += mag * np.roll(Aerr[k], shift=cl, axis=(0, 1, 2))
            nt += 1
        for k, e in enumerate(HIGH):
            hk = H(e, cl)
            if hk == 0:
                continue
            mag = abs(wl * hk / N(e))
            sl += mag * (np.roll(absH[k], shift=cl, axis=(0, 1, 2)) + np.roll(absH[k], shift=ncl, axis=(0, 1, 2)) + 2 * absH[k])
            el += mag * (np.roll(Herr[k], shift=cl, axis=(0, 1, 2)) + np.roll(Herr[k], shift=ncl, axis=(0, 1, 2)) + 2 * Herr[k])
            nt += 1
        for j in js:
            S[j] += sl
            E[j] += el
            nterms[j] += nt
    out = []
    for j in range(len(OUT_T)):
        m = nterms[j] + 10
        out.append(m * U / (1 - m * U) * S[j] + E[j] * (1 + m * U))
    return out, nterms


def stored(o):
    s = list(o)
    for j in (4, 5, 6):
        s[j] = o[j] - CS2 * o[0]
    return s


def compare(new, ref, bnd, mant=23):
    res = []
    for j, name in enumerate(NAMES):
        d = np.abs(new[j] - ref[j])
        scale = float(np.max(np.abs(ref[j])))
        ratio = float(np.max(d / bnd[j])) if np.all(bnd[j] > 0) else float("inf")
        ulp = 2.0 ** (np.floor(np.log2(scale)) - mant) if scale > 0 else float("nan")
        res.append({"field": name, "max_abs_diff": float(np.max(d)), "scale": scale,
                    "diff_over_scale": float(np.max(d)) / scale if scale > 0 else float("nan"),
                    "diff_in_ulp_of_scale": float(np.max(d)) / ulp if scale > 0 else float("nan"),
                    "max_ratio_to_bound": ratio, "nodes_different": int(np.count_nonzero(d)),
                    "max_bound_over_scale": float(np.max(bnd[j])) / scale if scale > 0 else float("nan")})
    return res


def abc_numpy(desc, sc, db):
    """The ABC acceleration of setup_abc_forcing on the global grid from its formula in float64 (numpy's sin and cos),
    rounded once to the arithmetic kind (float64 arrays): a_x = a0 (A sin(k z) + C cos(k y)), a_y = a0 (B sin(k x) +
    A cos(k z)), a_z = a0 (C sin(k y) + B cos(k x)), k = 2 pi m, x = (gi-1)/lx."""
    lx, ly, lz = desc["lx"], desc["ly"], desc["lz"]
    a0, ca, cb, cc = (float(sc[i]) for i in (56, 57, 58, 59))
    k = 2.0 * np.pi * float(int(round(sc[60])))
    X, Y, Z = np.meshgrid(np.arange(lx) / lx, np.arange(ly) / ly, np.arange(lz) / lz, indexing="ij")
    ax = a0 * (ca * np.sin(k * Z) + cc * np.cos(k * Y))
    ay = a0 * (cb * np.sin(k * X) + ca * np.cos(k * Z))
    az = a0 * (cc * np.sin(k * Y) + cb * np.cos(k * X))
    rd = np.float32 if db == 4 else np.float64
    return [x.astype(rd).astype(np.float64) for x in (ax, ay, az)], abs(a0) * (abs(ca) + abs(cb) + abs(cc))


def abc_file(path, desc, db):
    """ABCx, ABCy, ABCz of the whole box from the raw file of tests/abc_field_check field (Fortran order, kind db)."""
    lx, ly, lz = desc["lx"], desc["ly"], desc["lz"]
    x = np.fromfile(path, dtype=np.float32 if db == 4 else np.float64)
    if x.size != 3 * lx * ly * lz:
        sys.exit("ORACLE ERROR: {} holds {} values, not 3 x {} x {} x {}".format(path, x.size, lx, ly, lz))
    n = lx * ly * lz
    return [x[i * n:(i + 1) * n].reshape((lx, ly, lz), order="F").astype(np.float64) for i in range(3)]


def mh_force(F, abc, db, abc_err):
    """The force the moment kernel stores, RN_st(RN_db(fx + ABC)) (EB arrays, the error of ABC carried), and the
    values (float64 arrays)."""
    rd = np.float32 if db == 4 else np.float64
    Fn = [(rd(F[a]) + abc[a].astype(rd)).astype(rd).astype(np.float64) for a in range(3)]
    Fsn = [x.astype(np.float32).astype(np.float64) for x in Fn] if US > 0 else Fn
    err = [abc_err[a] + (U * np.abs(Fn[a]) if np.any(abc_err[a] > 0) else 0.0) + US * np.abs(Fn[a]) for a in range(3)]
    return [EB(Fsn[a], err[a]) for a in range(3)], Fsn


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--abc-field", help="MULTIHIT: the raw ABC field of tests/abc_field_check field (exact)")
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
    if any(200 + q not in desc["ids"] for q in range(1, 11)):
        sys.exit("ORACLE ERROR: the file holds one buffer only: write it with lrestart_full = .true.")
    if desc["lattice"] != 27:
        sys.exit("ORACLE ERROR: lattice {}: the high-order kernel is D3Q27".format(desc["lattice"]))
    bits = desc["build_bits"]
    if not (bits >> 11) & 1:
        sys.exit("ORACLE ERROR: the build has no HIGHORDER (use tests/fused_step_oracle.py)")
    for b, name in ((0, "TWOCOMPONENT"), (3, "INTERNAL_OBSTACLES")):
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
    new = [arr[100 + q].astype(np.float64) for q in range(1, 11)]
    old = [arr[200 + q].astype(np.float64) for q in range(1, 11)]
    sc = desc["scalars"]
    if db == 4:
        visc1 = np.float32(sc[41])
        F = [float(np.float32(sc[i])) for i in (42, 43, 44)]
        omega_a = np.float32(1.0) / (visc1 * np.float32(3.0) + np.float32(0.5))
    else:
        visc1 = np.float64(sc[41])
        F = [float(np.float64(sc[i])) for i in (42, 43, 44)]
        omega_a = np.float64(1.0) / (visc1 * np.float64(3.0) + np.float64(0.5))
    Fs = [float(np.float32(x)) for x in F] if strdb == 4 else list(F)
    omega = EB(float(omega_a), 2 * U * float(omega_a))
    c, w = lattice()
    check_basis(c, w)
    Fsum = [n_ * f for n_, f in zip([desc["lx"] * desc["ly"] * desc["lz"]] * 3, F)]
    abc_mode_txt = ""
    if moment_kernel:
        if a.abc_field:
            abc = abc_file(a.abc_field, desc, db)
            abc_err = [np.zeros_like(x) for x in abc]
            abc_mode_txt = "ABC field read from {} (exact)".format(os.path.basename(a.abc_field))
        else:
            abc, scale = abc_numpy(desc, sc, db)
            abc_err = [U * np.abs(x) + 4.0 * U * scale for x in abc]
            abc_mode_txt = "ABC field from its formula (numpy), within one unit of each value plus four of its scale"
        Fs, Fsn = mh_force(F, abc, db, abc_err)
        Fsum = [float(np.sum(x)) for x in Fsn]
    A, vel, B = coefficients(old, omega, F, Fs, update=not moment_kernel)
    Hc = high_coefficients(vel, B)
    Av, Ae = [x.v for x in A], [x.e for x in A]
    Hv, He = [x.v for x in Hc], [x.e for x in Hc]
    o = step(Av, Hv, c, w)
    raw_bnd, nterms = bounds(Av, Ae, Hv, He, c, w)
    bnd = list(raw_bnd)
    cs2_err = abs(CS2 - float(np.float32(CS2) if db == 4 else np.float64(CS2)))
    for j in (4, 5, 6):
        bnd[j] = (raw_bnd[j] + CS2 * raw_bnd[0] + cs2_err * (np.abs(o[0]) + raw_bnd[0]) +
                  2 * U * (np.abs(o[j]) + raw_bnd[j] + CS2 * (np.abs(o[0]) + raw_bnd[0])))
    ref = stored(o)
    if US > 0:
        bnd = [b + US * (np.abs(r) + b) for b, r in zip(bnd, ref)]
    res = compare(new, ref, bnd, mant)
    n = desc["lx"] * desc["ly"] * desc["lz"]
    # the size of the high-order part in this state: the reference without it, against the reference
    o2 = step(Av, Hv, c, w, drop=tuple(range(len(HIGH))))
    hsize = max(float(np.max(np.abs(x - y))) for x, y in zip(stored(o2), ref))
    cons = {"sum_p_before": float(np.sum(old[0])), "sum_p_after_file": float(np.sum(new[0])),
            "sum_p_after_reference": float(np.sum(ref[0]))}
    for j, ax in ((1, 0), (2, 1), (3, 2)):
        cons["sum_{}_increase_file".format(NAMES[j])] = float(np.sum(new[j]) - np.sum(old[j]))
        cons["sum_{}_increase_reference".format(NAMES[j])] = float(np.sum(ref[j]) - np.sum(old[j]))
        cons["sum_{}_increase_expected".format(NAMES[j])] = Fsum[ax]
    ok = all(r["max_ratio_to_bound"] <= 1.0 for r in res)
    print("HO-ORACLE {}: D3Q27 high order, grid {}x{}x{}, step {} from {}, visc1 {:.9g}, omega {:.9g}, force {}{}".format(
        a.file, desc["lx"], desc["ly"], desc["lz"], desc["step"], desc["step"] - 1, float(visc1), float(omega_a), F,
        "; moment kernel (MULTIHIT, abc_ampl {:g}, mode {:d}; {})".format(
            sc[56], int(round(sc[60])), abc_mode_txt) if moment_kernel else ""))
    print("  kinds: arithmetic {} bytes (u = 2^{}), storage {} bytes{}".format(
        db, -24 if db == 4 else -53, strdb, " (rounding u_s = 2^-24)" if US > 0 else ""))
    print("  largest contribution of the terms of orders three to six to an output moment: {:.4e}".format(hsize))
    print("  terms accumulated per output moment: " + " ".join("{}:{}".format(nm, t) for (nm, _), t in zip(OUT_T, nterms)))
    print("  {:5s} {:>12s} {:>11s} {:>10s} {:>9s} {:>10s} {:>11s}".format(
        "field", "max|diff|", "scale", "diff/scale", "ulp", "diff/bound", "bound/scale"))
    for r in res:
        print("  {:5s} {:12.4e} {:11.4e} {:10.3e} {:9.2f} {:10.4f} {:11.3e}".format(
            r["field"], r["max_abs_diff"], r["scale"], r["diff_over_scale"], r["diff_in_ulp_of_scale"],
            r["max_ratio_to_bound"], r["max_bound_over_scale"]))
    print("  conservation: sum p* before {:.9e}, after (file) {:.9e}, after (reference) {:.9e}".format(
        cons["sum_p_before"], cons["sum_p_after_file"], cons["sum_p_after_reference"]))
    print("  momentum increase per component (file / reference / {}): ".format(
        "sum of the force" if moment_kernel else "n F") + "; ".join(
        "{:.6e} / {:.6e} / {:.6e}".format(cons["sum_{}_increase_file".format(nm)], cons["sum_{}_increase_reference".format(nm)],
                                          cons["sum_{}_increase_expected".format(nm)]) for nm in ("u", "v", "w")))
    out = {"file": a.file, "step": desc["step"], "fields": res, "conservation": cons, "ho_part": hsize, "pass": ok}
    if a.controls:
        ctrl = {}
        kxxy = HIGH.index((2, 1, 0))
        kxxyyzz = HIGH.index((2, 2, 2))
        wrong = {
            "second_order_only": step(Av, Hv, c, w, drop=tuple(range(len(HIGH)))),
            "no_nonequilibrium": step(Av, [x.v for x in high_coefficients(vel, B, drop_neq=True)], c, w),
            "no_1_minus_omega": step(Av, [x.v for x in high_coefficients(vel, B, unrelaxed=[EB(x.v / (1.0 - float(omega_a))) for x in B])], c, w),
            "drop_xxyyzz": step(Av, Hv, c, w, drop=(kxxyyzz,)),
            "sign_xxy": step(Av, Hv, c, w, sign=[(-1.0 if k == kxxy else 1.0) for k in range(len(HIGH))]),
        }
        A_om, vel_om, B_om = coefficients(old, EB(float(omega_a) * (1 + 1e-4)), F, Fs, update=not moment_kernel)
        wrong["omega_rel_1e-4"] = step([x.v for x in A_om], [x.v for x in high_coefficients(vel_om, B_om)], c, w)
        if moment_kernel:
            # the force without the ABC field; the ABC field of the neighbouring node in x; the update applied again
            Fx0 = mh_force(F, [np.zeros_like(x) for x in abc], db, [np.zeros_like(x) for x in abc])[0]
            Fxr = mh_force(F, [np.roll(x, 1, axis=0) for x in abc], db, abc_err)[0]
            for name, kw in (("no_abc_field", dict(F=F, Fs=Fx0, update=False)),
                             ("abc_field_shifted_x", dict(F=F, Fs=Fxr, update=False)),
                             ("update_applied_again", dict(F=Fs, Fs=Fs, update=True))):
                A_w, vel_w, B_w = coefficients(old, omega, kw["F"], kw["Fs"], update=kw["update"])
                wrong[name] = step([x.v for x in A_w], [x.v for x in high_coefficients(vel_w, B_w)], c, w)
        for name, oc in wrong.items():
            ctrl[name] = max(r["max_ratio_to_bound"] for r in compare(new, stored(oc), bnd, mant))
        out["controls"] = ctrl
        print("  controls (largest |computed - wrong reference| / bound; > 1 = detected): " + "; ".join(
            "{} {:.3g}".format(k, v) for k, v in ctrl.items()))
    print("HO-ORACLE {}: {}".format("PASS" if ok else "FAIL", a.file))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
