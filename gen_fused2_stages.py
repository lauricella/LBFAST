#!/usr/bin/env python3
"""Generate the gather stages of the fused collide-and-stream kernels.

fused2_stages.h holds the ten stages of the second-order coefficients, used by fused_LB_kernel and
fused_LB_kernel_bb and, for D3Q27, also by the high-order kernels fused_LB_kernel_h and
fused_LB_kernel_bb_h. fusedh_stages.h holds the seventeen stages of the high-order coefficients
(orders three to six) of D3Q27, used by the high-order kernels. backends/common/fused2_stages_c.h
holds the ten second-order stages in C, for the kernel of the C++ backend
(backends/cuda/lbfast_fused_cuda.cu); it is written from the same list of operations as
fused2_stages.h (stage_ops), so the algebra is described once. backends/common/lattice_weights_c.h
holds the weights p0, p1, ... that the C stages name, with the values of vars_module.f90.

The post-collision populations of the second-order model are

    f_l = p_l [A0 + c_l.A1/cs^2 + sum_ab c_la c_lb A2_ab/(2 cs^4)],

where A0 already contains the trace term of the second-order coefficient. The kernels store
all ten coefficients of the tile and its halo in shared memory, and every interior node pulls
each coefficient from all lattice directions. This script writes the gather of each stage explicitly, with the lattice
components and weights as literals, so that the compiler spends no operation on zero
components. The D3Q15, D3Q19 and D3Q27 lattice vectors, their order and the weight names are read
from vars_module.f90.

Usage: python3 gen_fused2_stages.py   (run from the repository root)
"""
import re
from fractions import Fraction

# How the stages are formed. The kernels of lb_cuda_fused_module.f90 store the post-collision
# coefficients A_k of every node of the tile and its halo in the shared array abuf(i,j,k,slot), and
# li, lj, lk is the node of the thread. In pull form the population f_l of node x comes from x - c_l.
# For a pair of moving directions (l, l+1), with c_(l+1) = -c_l, a stage reads fa = A_k(x - c_l) and
# fb = A_k(x + c_l). With B_k the basis function multiplying A_k and T(c) the weight of an output
# moment (1, c_a or c_a c_b), the pair contributes
#     p_l [T(c_l) B_k(c_l) fa + T(-c_l) B_k(-c_l) fb],
# that is p_l T(c_l) B_k(c_l) (fa + fb) when T and B_k have the same parity, and
# p_l T(c_l) B_k(c_l) (fa - fb) otherwise. ge is the term for the even output moments (o0, qxx, qyy,
# qzz, oxy, oxz, oyz) and go the term for the odd ones (ox, oy, oz); each is added or subtracted
# according to the sign of T(c_l) B_k(c_l). Pairs with B_k(c_l) = 0 and moments with T(c_l) = 0 are
# skipped, and the weights are literal products of the Fortran parameter names (p1, p2, ...,
# invcssq, HALF), so that no operation is spent on zero components.

# name of the Fortran parameter 1/cs^2 used in the weights
CSSQ_NAME = "invcssq"

def lattice(q):
    """Return the velocities c_l = (ex, ey, ez) and the weight names of the D3Qq lattice.

    The text of vars_module.f90 after the LATTICE == q selector is searched for the first
    constructors of ex, ey, ez and p; the weights are returned as the Fortran names listed in the
    constructor of p (p0, p1, ...). Checks that direction 0 is the rest direction and that the
    directions l and l+1 are opposite for every odd l.
    """
    src = open("vars_module.f90").read()
    key = {27: "#if LATTICE == 27", 19: "#elif LATTICE == 19", 15: "#elif LATTICE == 15"}[q]
    block = src.split(key)[1]
    def arr(name):
        m = re.search(name + r"\s*=\s*\(/([^/]*)/\)", block)
        return [int(x) for x in m.group(1).replace("&", "").split(",")]
    ex, ey, ez = arr("ex"), arr("ey"), arr("ez")
    pw = re.search(r"\bp\s*=\s*\(/([^/]*)/\)", block).group(1).replace("&", "").split(",")
    pw = [x.strip() for x in pw]
    c = list(zip(ex, ey, ez))
    assert len(c) == q and c[0] == (0, 0, 0)
    for l in range(1, q, 2):
        assert c[l + 1] == tuple(-x for x in c[l]), "directions l and l+1 must be opposite"
    return c, pw

# stage: (variable, description, kind, axis indices)
# kind is the order of the coefficient; variable is its name in the kernels (not used below)
STAGES = [
    ("press", "zeroth-order coefficient", "0", ()),
    ("u", "first-order coefficient along x", "1", (0,)),
    ("v", "first-order coefficient along y", "1", (1,)),
    ("w", "first-order coefficient along z", "1", (2,)),
    ("pxx", "second-order coefficient xx", "2", (0, 0)),
    ("pyy", "second-order coefficient yy", "2", (1, 1)),
    ("pzz", "second-order coefficient zz", "2", (2, 2)),
    ("pxy", "second-order coefficient xy", "2", (0, 1)),
    ("pxz", "second-order coefficient xz", "2", (0, 2)),
    ("pyz", "second-order coefficient yz", "2", (1, 2)),
]
# output moments: name and axis indices of T(c), the product of the selected components of c
EVEN = [("o0", ()), ("qxx", (0, 0)), ("qyy", (1, 1)), ("qzz", (2, 2)),
        ("oxy", (0, 1)), ("oxz", (0, 2)), ("oyz", (1, 2))]
ODD = [("ox", (0,)), ("oy", (1,)), ("oz", (2,))]

def prod(c, idx):
    """Product of the components of c selected by the axis indices idx (1 if idx is empty)."""
    r = 1
    for a in idx:
        r *= c[a]
    return r

def off(i, s):
    """Index expression of the shared buffer along axis i shifted by s: li, li+1 or li-1."""
    return f"l{i}" if s == 0 else (f"l{i}+{s}" if s > 0 else f"l{i}{s}")

def stage_ops(q):
    """Return the ten second-order gather stages of the D3Qq lattice as a list of operations.

    This list is the single description of the algebra of the stages: stages() writes it as
    Fortran for fused2_stages.h and stages_c() as C for backends/common/fused2_stages_c.h, so the
    two kernels perform the same operations in the same order. Each operation is a tuple:
      ("stage", n, desc)                    start of stage n (1..10), coefficient desc
      ("init", weight, slot)                o0 = weight*A(x), the rest direction (stage 1 only)
      ("pair", l, cl, slot, mag, odd, upd)  pull of the pair (l, l+1): fa = A(x-c_l), fb = A(x+c_l),
                                            ge = (mag)*(fa+fb) and go = (mag)*(fa-fb) (signs swapped
                                            for the odd, first-order coefficients), then upd, the
                                            ordered list of (output moment, sign, "ge" or "go")
      ("end",)                              end of a stage
    mag is the list of the factors of the weight, multiplied from left to right.

    Stage n+1 gathers slot n+1 of abuf: A0' (zeroth order, including the trace term of A2), the
    first-order coefficients A1 (u, v, w) and the second-order coefficients A2 (pxx, ..., pyz).
    The weight of a pair is p_l times the factor of the basis function: 1, 1/cs^2, and
    1/(2 cs^4) or 1/cs^4 for the diagonal or off-diagonal second-order coefficients.
    """
    c, pw = lattice(q)
    ops = []
    for n, (var, desc, kind, ax) in enumerate(STAGES):
        ib = n + 1
        ops.append(("stage", ib, desc))
        # the rest direction contributes only to stage 1, and only to o0, which it initializes
        if n == 0:
            ops.append(("init", pw[0], ib))
        for l in range(1, q, 2):
            cl = c[l]
            b = prod(cl, ax)          # sign of the basis function, 0 if the direction does not contribute
            if b == 0:
                continue
            if kind == "0":
                mag = [pw[l]]
            elif kind == "1":
                mag = [pw[l], CSSQ_NAME]
            elif ax[0] == ax[1]:
                mag = [pw[l], "HALF", CSSQ_NAME, CSSQ_NAME]
            else:
                mag = [pw[l], CSSQ_NAME, CSSQ_NAME]
            odd = kind == "1"
            upd = []
            for name, idx in EVEN:
                t = prod(cl, idx)
                if t:
                    upd.append((name, "+" if t*b > 0 else "-", "ge"))
            for name, idx in ODD:
                t = prod(cl, idx)
                if t:
                    upd.append((name, "+" if t*b > 0 else "-", "go"))
            ops.append(("pair", l, cl, ib, mag, odd, upd))
        ops.append(("end",))
    return ops

def stages(q):
    """Return the Fortran lines of the ten second-order gather stages of the D3Qq lattice: the
    operations of stage_ops on the shared array abuf(i,j,k,slot)."""
    I = " " * 18
    out = []
    for op in stage_ops(q):
        if op[0] == "stage":
            out.append(f"{I}! stage {op[1]} of 10: {op[2]}")
        elif op[0] == "init":
            out.append(f"{I}o0={op[1]}*abuf(li,lj,lk,{op[2]})")
        elif op[0] == "pair":
            _, l, cl, ib, mag, odd, upd = op
            src = f"abuf(li,lj,lk,{ib})"
            sa, sb = ("-" if odd else "+"), ("+" if odd else "-")
            out.append(f"{I}! directions l={l} ({cl[0]},{cl[1]},{cl[2]}) and l={l+1}")
            out.append(f"{I}fa=abuf({off('i',-cl[0])},{off('j',-cl[1])},{off('k',-cl[2])},{ib})")
            out.append(f"{I}fb=abuf({off('i',cl[0])},{off('j',cl[1])},{off('k',cl[2])},{ib})")
            # bounce-back: a value pulled from a solid node (bit l or l+1 of isolid) is replaced by the
            # value of this node, with a minus sign for the first-order (odd) coefficients
            own = ("-" if odd else "") + src
            out += ["#ifdef BOUNCE_BACK",
                    f"{I}if(btest(isolid,{l}))fa={own}",
                    f"{I}if(btest(isolid,{l+1}))fb={own}",
                    "#endif"]
            out.append(f"{I}ge=({'*'.join(mag)})*(fa{sa}fb)")
            out.append(f"{I}go=({'*'.join(mag)})*(fa{sb}fb)")
            for name, sign, term in upd:
                out.append(f"{I}{name}={name}{sign}{term}")
        else:
            out.append("")
    return out

def stages_c(q):
    """Return the C lines of the ten second-order gather stages of the D3Qq lattice: the
    operations of stage_ops, in the order and with the parentheses of stages(), on the shared
    buffer addressed by the macro ABUF(i,j,k,slot) of the including kernel. The weight names
    (p0, p1, ..., HALF, invcssq) are constants of the kernel in its arithmetic precision.
    BOUNCE_BACK is not written: the C kernels do not support it yet.

    Each stage n is enclosed in #if LBFAST_GATHER_STAGE(n) ... #endif, so that a kernel can
    include the file more than once and gather a group of consecutive stages each time (the
    grouped shared-memory buffer of the branch cpp-fused-grouped-lds); without a definition of
    LBFAST_GATHER_STAGE every stage is compiled, which is the ten-slot kernel. The operations
    and their order are those of stage_ops either way."""
    I = " " * 2
    out = []
    for op in stage_ops(q):
        if op[0] == "stage":
            out.append(f"#if LBFAST_GATHER_STAGE({op[1]})")
            out.append(f"{I}/* stage {op[1]} of 10: {op[2]} */")
        elif op[0] == "init":
            out.append(f"{I}o0={op[1]}*ABUF(li,lj,lk,{op[2]});")
        elif op[0] == "pair":
            _, l, cl, ib, mag, odd, upd = op
            sa, sb = ("-" if odd else "+"), ("+" if odd else "-")
            out.append(f"{I}/* directions l={l} ({cl[0]},{cl[1]},{cl[2]}) and l={l+1} */")
            out.append(f"{I}fa=ABUF({off('i',-cl[0])},{off('j',-cl[1])},{off('k',-cl[2])},{ib});")
            out.append(f"{I}fb=ABUF({off('i',cl[0])},{off('j',cl[1])},{off('k',cl[2])},{ib});")
            out.append(f"{I}ge=({'*'.join(mag)})*(fa{sa}fb);")
            out.append(f"{I}go=({'*'.join(mag)})*(fa{sb}fb);")
            for name, sign, term in upd:
                out.append(f"{I}{name}={name}{sign}{term};")
        else:
            out.append("#endif")
            out.append("")
    return out

HEADER = [
    "!     fused2_stages.h: generated by gen_fused2_stages.py, do not edit by hand.",
    "!     Ten gather stages of the second-order fused_LB_kernel and fused_LB_kernel_bb. All ten post-collision",
    "!     Hermite coefficients of the tile and its halo are already in shared memory; stage k adds",
    "!     the contribution of coefficient k from every direction pair (l, l+1) to the output",
    "!     moments: ge to those even in the lattice velocity, go to the odd ones. With BOUNCE_BACK,",
    "!     a coefficient pulled from a solid node is replaced by the value of this node, with the",
    "!     sign of the reflected direction.",
]

HEADER_C = [
    "/* backends/common/fused2_stages_c.h: generated by gen_fused2_stages.py, do not edit by hand.",
    "   Ten gather stages of the second-order fused collide-and-stream kernel of the C backends",
    "   (backends/cuda/lbfast_fused_cuda.cu), written from the same list of operations as",
    "   fused2_stages.h and in the same order. All ten post-collision Hermite coefficients of the",
    "   tile and its halo are in the shared buffer ABUF(i,j,k,slot); stage k adds the contribution",
    "   of coefficient k from every direction pair (l, l+1) to the output moments: ge to those even",
    "   in the lattice velocity, go to the odd ones. BOUNCE_BACK is not supported. Each stage n is",
    "   compiled when LBFAST_GATHER_STAGE(n) is true: every stage unless the including kernel",
    "   defines the macro to gather one group of stages at a time. */",
    "#ifndef LBFAST_GATHER_STAGE",
    "#define LBFAST_GATHER_STAGE(n) 1",
    "#endif",
]

def lattice_weights(q):
    """Return the weights of the D3Qq lattice as an ordered list of (name, a, b), one entry per
    distinct name of the constructor of p, where a and b are the integers of the definition
    real(a.d0/b.d0,kind=db) of that name in the LATTICE == q block of vars_module.f90.

    Checks with exact fractions that the weights are those of a lattice of second order:
    sum_l p_l = 1, sum_l p_l c_la = 0, sum_l p_l c_la c_lb = cs^2 delta_ab, and the fourth-order
    isotropy sum_l p_l c_la^2 c_lb^2 = cs^4 (a != b), sum_l p_l c_la^4 = 3 cs^4, which D3Q15,
    D3Q19 and D3Q27 all satisfy."""
    c, pw = lattice(q)
    key = {27: "#if LATTICE == 27", 19: "#elif LATTICE == 19", 15: "#elif LATTICE == 15"}[q]
    # the block of this lattice ends at the next alternative of the LATTICE selector
    block = re.split(r"\n#el(?:if|se)\b", open("vars_module.f90").read().split(key)[1])[0]
    names = []
    for x in pw:
        if x not in names:
            names.append(x)
    out = []
    for name in names:
        m = re.search(r"\b" + name + r"\s*=\s*real\(\s*([0-9]+)\.d0\s*/\s*([0-9]+)\.d0\s*,\s*kind\s*=\s*db\s*\)",
                      block)
        assert m, "weight {} of D3Q{} not found as real(a.d0/b.d0,kind=db)".format(name, q)
        out.append((name, int(m.group(1)), int(m.group(2))))
    w = {name: Fraction(a, b) for name, a, b in out}
    p = [w[x] for x in pw]
    def moment(*idx):
        return sum(pl * prod(cl, idx) for pl, cl in zip(p, c))
    assert moment() == 1
    for a in range(3):
        assert moment(a) == 0
        assert moment(a, a, a, a) == 3 * CS2 * CS2
        for b in range(3):
            assert moment(a, b) == (CS2 if a == b else 0)
            if a != b:
                assert moment(a, a, b, b) == CS2 * CS2
    return out

def weights_c(q):
    """Return the C lines of the weights of the D3Qq lattice: one constant of the kernel's
    arithmetic type real_t per name of vars_module.f90, the double-precision quotient rounded to
    real_t as real(a.d0/b.d0,kind=db) does, with a comment listing the directions of each."""
    c, pw = lattice(q)
    out = []
    for name, a, b in lattice_weights(q):
        dirs = [l for l, x in enumerate(pw) if x == name]
        c2 = sorted(set(sum(x * x for x in c[l]) for l in dirs))
        where = "rest direction 0" if dirs == [0] else "directions {}-{}, |c|^2 = {}".format(
            dirs[0], dirs[-1], ", ".join(str(x) for x in c2))
        assert dirs == list(range(dirs[0], dirs[-1] + 1)), "the directions of a weight are contiguous"
        out.append(f"/* {where} */")
        out.append(f"constexpr real_t {name} = static_cast<real_t>({a}.0 / {b}.0);")
    return out

HEADER_W = [
    "/* backends/common/lattice_weights_c.h: generated by gen_fused2_stages.py, do not edit by hand.",
    "   Weights of the D3Q15, D3Q19 and D3Q27 lattices, selected by LATTICE, for the fused kernel of",
    "   the C backends (backends/cuda/lbfast_fused_cuda.cu), which includes this file after the",
    "   definition of its arithmetic type real_t. Names and values are those of the parameters p0,",
    "   p1, ... of vars_module.f90: each constant is the double-precision quotient rounded to real_t,",
    "   as real(a.d0/b.d0,kind=db) does; the gather stages of fused2_stages_c.h use these names. */",
]

def main():
    """Write fused2_stages.h with the stages of the three lattices, selected by LATTICE,
    backends/common/fused2_stages_c.h with the same stages in C, and
    backends/common/lattice_weights_c.h with the weights the C stages use."""
    for name, header, render in (("fused2_stages.h", HEADER, stages),
                                 ("backends/common/fused2_stages_c.h", HEADER_C, stages_c),
                                 ("backends/common/lattice_weights_c.h", HEADER_W, weights_c)):
        lines = header + ["#if LATTICE == 19"]
        lines += render(19)
        lines.append("#elif LATTICE == 27")
        lines += render(27)
        lines.append("#elif LATTICE == 15")
        lines += render(15)
        lines.append("#endif")
        open(name, "w").write("\n".join(lines) + "\n")

# high-order D3Q27 basis: index k of Minv_mrt, name, exponents of (c_x, c_y, c_z)
# HIGH also gives the slots 1..17 of abuf filled by the high-order kernels (slot s holds k = s + 9)
HIGH = [(10, "xxy", (2, 1, 0)), (11, "xxz", (2, 0, 1)), (12, "xyy", (1, 2, 0)), (13, "xzz", (1, 0, 2)),
        (14, "yzz", (0, 1, 2)), (15, "yyz", (0, 2, 1)), (16, "xyz", (1, 1, 1)), (17, "xxyy", (2, 2, 0)),
        (18, "xxzz", (2, 0, 2)), (19, "yyzz", (0, 2, 2)), (20, "xyzz", (1, 1, 2)), (21, "xyyz", (1, 2, 1)),
        (22, "xxyz", (2, 1, 1)), (23, "xxyzz", (2, 1, 2)), (24, "xxyyz", (2, 2, 1)), (25, "xyyzz", (1, 2, 2)),
        (26, "xxyyzz", (2, 2, 2))]
CS2 = Fraction(1, 3)

def exact_weights():
    """Exact D3Q27 weights p0..p3 from their definitions in vars_module.f90."""
    block = open("vars_module.f90").read().split("#if LATTICE == 27")[1]
    w = {}
    # each weight is defined as real(a.d0/b.d0,kind=db) and is converted to the fraction a/b
    for name in ("p0", "p1", "p2", "p3"):
        m = re.search(name + r"\s*=\s*real\(\s*([0-9.]+)d0\s*/\s*([0-9.]+)d0", block)
        w[name] = Fraction(int(float(m.group(1))), int(float(m.group(2))))
    return w

def minv(expo, c, wl):
    """Element of Minv_mrt: p_l H_k(c_l) / N_k for the tensor-product Hermite basis."""
    # each factor H1(c) = c is divided by its norm cs^2 and each factor H2(c) = c^2 - cs^2 by its
    # norm 2 cs^4: these are the norms with the D1Q3 weights, whose tensor product gives the D3Q27
    # weights, so N_k is the product of the norms of the factors
    val = wl
    for e, ci in zip(expo, c):
        if e == 1:
            val *= Fraction(ci) / CS2
        elif e == 2:
            val *= (Fraction(ci * ci) - CS2) / (2 * CS2 * CS2)
    return val

def lit(f):
    """Fortran literal of the fraction f in kind db, e.g. real(-1.d0/54.d0,kind=db)."""
    return f"real({f.numerator}.d0/{f.denominator}.d0,kind=db)"

def stages_high():
    """Return the Fortran lines of the seventeen high-order gather stages of D3Q27.

    Stage s gathers slot s of abuf, the coefficient of basis function k = s + 9 (see HIGH). The
    weight of the pair (l, l+1) is the exact element C = Minv_mrt(k,l) = p_l H_k(c_l)/N_k, and pairs
    with C = 0 are skipped. The value fc of this node is subtracted from the pulled values, so the
    even output moments receive C (fa + fb - 2 fc) and the odd ones C (fa - fb) for an even basis
    function (the two are swapped for an odd one); they are added to the accumulators h<name> with
    the sign of T(c_l).
    """
    c, pw = lattice(27)
    wx = exact_weights()
    I = " " * 18
    names = [nm for nm, _ in EVEN] + [nm for nm, _ in ODD]
    # the many small high-order contributions are summed in separate accumulators, which are
    # added to the output moments once at the end: this limits the round-off in single precision
    out = [f"{I}h{nm}=ZERO" for nm in names] + [""]
    for n, (k, name, expo) in enumerate(HIGH):
        s = n + 1
        src = f"abuf(li,lj,lk,{s})"
        odd = sum(1 for e in expo if e == 1) % 2 == 1
        out.append(f"{I}! high-order stage {s} of 17: coefficient {name} (k={k} in Minv_mrt)")
        # by orthogonality, sum_l T_j(c_l) Minv(k,l) vanishes for every output moment j, so the value of
        # this node can be subtracted from the pulled values: this removes the rest direction and
        # avoids the cancellation of large terms in single precision
        out.append(f"{I}fc={src}")
        for l in range(1, 27, 2):
            cl = c[l]
            C = minv(expo, cl, wx[pw[l]])
            if C == 0:
                continue
            sa, sb = ("-" if odd else "+"), ("+" if odd else "-")
            out.append(f"{I}! directions l={l} ({cl[0]},{cl[1]},{cl[2]}) and l={l+1}")
            out.append(f"{I}fa=abuf({off('i',-cl[0])},{off('j',-cl[1])},{off('k',-cl[2])},{s})")
            out.append(f"{I}fb=abuf({off('i',cl[0])},{off('j',cl[1])},{off('k',cl[2])},{s})")
            own = ("-" if odd else "") + "fc"
            out += ["#ifdef BOUNCE_BACK",
                    f"{I}if(btest(isolid,{l}))fa={own}",
                    f"{I}if(btest(isolid,{l+1}))fb={own}",
                    "#endif"]
            # subtracting fc changes only the sums: fa + fb becomes fa + fb - 2 fc
            if odd:
                out.append(f"{I}ge={lit(C)}*(fa-fb)")
                out.append(f"{I}go={lit(C)}*(fa+fb-TWO*fc)")
            else:
                out.append(f"{I}ge={lit(C)}*(fa+fb-TWO*fc)")
                out.append(f"{I}go={lit(C)}*(fa-fb)")
            for nm, idx in EVEN:
                t = prod(cl, idx)
                if t:
                    out.append(f"{I}h{nm}=h{nm}{'+' if t > 0 else '-'}ge")
            for nm, idx in ODD:
                t = prod(cl, idx)
                if t:
                    out.append(f"{I}h{nm}=h{nm}{'+' if t > 0 else '-'}go")
        out.append("")
    return out

HEADER_H = [
    "!     fusedh_stages.h: generated by gen_fused2_stages.py, do not edit by hand.",
    "!     Seventeen gather stages of fused_LB_kernel_h and fused_LB_kernel_bb_h. The post-collision",
    "!     Hermite coefficients of orders three to six of the tile and its halo are in shared memory;",
    "!     stage s adds the contribution of coefficient s from every direction pair (l, l+1) to the",
    "!     output moments, with the elements of Minv_mrt as exact fractions. The value of this node",
    "!     is subtracted from the pulled values, which leaves the exact result unchanged by orthogonality",
    "!     and reduces round-off. The contributions are summed in separate accumulators (prefix h) and",
    "!     added to the output moments at the end. With BOUNCE_BACK, a coefficient pulled from a solid node",
    "!     is replaced by the value of this node, with the sign of the reflected direction.",
]

def main_high():
    """Write fusedh_stages.h: reset of the accumulators, the seventeen stages, and the final
    addition of the accumulators to the output moments."""
    I = " " * 18
    tail = [f"{I}{nm}={nm}+h{nm}" for nm, _ in EVEN + ODD]
    lines = HEADER_H + ["#if LATTICE == 27"] + stages_high() + tail + ["#endif"]
    open("fusedh_stages.h", "w").write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
    main_high()
