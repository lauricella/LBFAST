"""Configuration options shared by the test suites: backend, velocity set, precisions and number of
components (run_smoke_tests.py, run_full_validation.py, run_taylorgreen_validation.py).

Every option defaults to None, which keeps the configuration each suite has always used (for
instance LATTICE 27 with HIGHORDER, PRC 8 and STRPRC 8, and the Makefile's backend): a run without
these options builds and runs exactly what it did before.

A configuration that a backend does not support is not a numerical failure. For such a case the
suite expects the refusal (expected_refusal below): the build must stop with the #error of
backends/lbfast_backend_check.h or of vars_module.f90, or the run must stop at start-up with the
backend's message, and the case is then reported as REFUSED (the refusal was checked). A build or
run that goes through where a refusal is expected, or that stops for another reason, is a FAIL: the
expected message must be the text of an #error directive, and no other compiler error may appear in
the log (check_build_refusal). A case that is not executed (outside the scope of a check, a grid the
decomposition cannot cut into tiles, a driver without the options) is NOT RUN, with the reason.
"""

import os
import re

PASS, FAIL, REFUSED, NOT_RUN = "PASS", "FAIL", "REFUSED", "NOT RUN"

BACKENDS = ("cuda_fortran", "cuda_cpp", "hip_cpp")
CPP_BACKENDS = ("cuda_cpp", "hip_cpp")


def add_config_arguments(parser):
    """Add --backend, --make-var, --lattice, --highorder, --prc, --strprc and --components."""
    group = parser.add_argument_group(
        "configuration (default: the suite's own, unchanged)")
    group.add_argument("--backend", choices=BACKENDS, default=None,
                       help="LBFAST_BACKEND passed to make (default: none, the Makefile's: "
                            "cuda_fortran)")
    group.add_argument("--make-var", action="append", default=[], metavar="NAME=VALUE",
                       help="further make variable, repeatable (for instance HIPCC=hipcc "
                            "HIP_OFFLOAD_ARCH=gfx90a for hip_cpp)")
    group.add_argument("--lattice", choices=("15", "19", "27"), default=None,
                       help="LATTICE (default: the suite's, 27)")
    group.add_argument("--highorder", choices=("on", "off"), default=None,
                       help="HIGHORDER, the high-order D3Q27 kernel (default: the suite's, on)")
    group.add_argument("--prc", choices=("4", "8"), default=None,
                       help="PRC, the arithmetic precision (default: the suite's, 8)")
    group.add_argument("--strprc", choices=("2", "4", "8"), default=None,
                       help="STRPRC, the storage precision; MIXEDPRC is defined when it differs "
                            "from PRC (default: PRC)")
    group.add_argument("--components", choices=("1", "2"), default=None,
                       help="select only the cases with this number of components")


def resolve(args, defaults):
    """The configuration of a run: defaults (the suite's) overridden by the options given.

    defaults: dict with LATTICE, HIGHORDER (bool), PRC, STRPRC. Returns a dict with backend (None
    for the Makefile's), make_vars (list), lattice, highorder, prc, strprc, mixedprc, changed (True
    if any option departs from the suite's defaults)."""
    lattice = args.lattice or defaults["LATTICE"]
    if args.highorder is None:
        highorder = defaults["HIGHORDER"] and lattice == "27"
    else:
        highorder = args.highorder == "on"
    prc = args.prc or defaults["PRC"]
    strprc = args.strprc or (defaults["STRPRC"] if args.prc is None else prc)
    for item in args.make_var:
        if "=" not in item:
            raise SystemExit("--make-var expects NAME=VALUE, got {!r}".format(item))
    config = {"backend": args.backend, "make_vars": list(args.make_var), "lattice": lattice,
              "highorder": highorder, "prc": prc, "strprc": strprc, "mixedprc": strprc != prc}
    config["changed"] = (args.backend is not None or bool(args.make_var) or
                         lattice != defaults["LATTICE"] or highorder != defaults["HIGHORDER"] or
                         prc != defaults["PRC"] or strprc != defaults["STRPRC"])
    return config


def describe(config):
    """One line for the logs."""
    return "backend={} lattice={} highorder={} prc={} strprc={}{}{}".format(
        config["backend"] or "default", config["lattice"], "on" if config["highorder"] else "off",
        config["prc"], config["strprc"], " (MIXEDPRC)" if config["mixedprc"] else "",
        " make-vars=" + ",".join(config["make_vars"]) if config["make_vars"] else "")


def set_macro(text, name, value=None, enabled=True):
    """Rewrite the first '#define [no]NAME ...' line of defines.h (appended if absent)."""
    replacement = "#define {}{}".format("" if enabled else "no", name)
    if enabled and value is not None:
        replacement += " " + value
    pattern = re.compile(r"(?m)^[ \t]*#define[ \t]+(?:no)?{}(?:[ \t]+[^\n]*)?[ \t]*$".format(
        re.escape(name)))
    updated, count = pattern.subn(replacement, text, count=1)
    return updated if count else text.rstrip() + "\n" + replacement + "\n"


def apply_macros(text, config):
    """LATTICE, HIGHORDER, PRC, STRPRC and MIXEDPRC of config in a defines.h text."""
    text = set_macro(text, "LATTICE", config["lattice"])
    text = set_macro(text, "HIGHORDER", enabled=config["highorder"])
    text = set_macro(text, "PRC", config["prc"])
    text = set_macro(text, "STRPRC", config["strprc"])
    return set_macro(text, "MIXEDPRC", enabled=config["mixedprc"])


def make_arguments(config):
    """The make variables of the configuration (none for the suite's default build)."""
    out = []
    if config["backend"] is not None:
        out.append("LBFAST_BACKEND=" + config["backend"])
    return out + config["make_vars"]


def cpp_lattices(root):
    """The lattices the C++ backends of the source tree at root admit, read from the #error text of
    backends/lbfast_backend_check.h ("supports only LATTICE 19 (D3Q19)" or "supports only LATTICE
    15, 19 or 27"); None when the header is absent (no C++ backend)."""
    path = os.path.join(str(root), "backends", "lbfast_backend_check.h")
    if not os.path.exists(path):
        return None
    with open(path) as stream:
        m = re.search(r"supports only LATTICE ([0-9 ,or]+)", stream.read())
    return set(re.findall(r"[0-9]+", m.group(1))) if m else None


# The texts the refusals must print (prefixes or fragments of the #error lines and messages)
CPP_LATTICE = "supports only LATTICE"
HIGHORDER_LATTICE = "HIGHORDER: if the macro HIGHORDER is defined you MUST USE -DLATTICE=27"
CPP_HIGHORDER_LATTICE = "supports HIGHORDER only with LATTICE 27"
CPP_PRECISION = "supports only single precision (PRC 4, noMIXEDPRC)"
CPP_COMPONENTS = "supports only one-component flows without internal obstacles"
CPP_SOLID = "supports no solid node (isfluid = 0)"

# The scope the C++ backends admit (backends/lbfast_backend_check.h), stated here on its own so that a
# change of the guard shows as a disagreement (tests/test_suite_config.py preprocesses the guard for
# every configuration of these options and compares):
# - the precisions, (PRC, STRPRC): single precision (qualified) and, EXPERIMENTAL since 2026-12-17
#   (49b351b), double precision and mixed precision with 8-byte arithmetic and 4-byte storage; not
#   PRC 4 with MIXEDPRC, not STRPRC 2;
CPP_PRECISIONS = (("4", "4"), ("8", "8"), ("8", "4"))
# - HIGHORDER (the high-order D3Q27 kernel): EXPERIMENTAL since 2026-12-19 (20676e9), D3Q27 only, and
#   with MULTIHIT (the moment kernel) EXPERIMENTAL on the branch cpp-highorder-multihit (2027-01);
# - one component without internal obstacles (FUSED_MOMENTS, and MULTIHIT with either order); no
#   solid node in a build without obstacles (a start-up refusal).
# Until 2027-01 this module still expected the C++ backends to refuse HIGHORDER and every precision but
# PRC 4 (the scope before 20676e9 and 49b351b), so the suites run with --backend cuda_cpp or hip_cpp
# reported FAIL for supported configurations.


def expected_refusal(config, components, obstacles=False, solid_nodes=False, lattices=None):
    """The refusal a case must meet in this configuration, or None when it is supported.

    components: 1 or 2; obstacles: the case builds with INTERNAL_OBSTACLES; solid_nodes: the case
    has solid nodes (walls) in a build without obstacles; lattices: the lattices the C++ backends of
    this revision admit (cpp_lattices). A case with MULTIHIT (none in the suites so far) has the
    refusals of its traits, as the guard admits MULTIHIT with one component, either order. Returns
    (stage, fragments): stage "build" (no executable, one of the fragments in an #error line of the
    build log, and every #error line of the log one of them) or "run" (nonzero status, one of the
    fragments in the run log). With a C++ backend every refusal of the guard that applies is listed,
    since the preprocessor reports every #error of a file."""
    backend = config["backend"]
    build = []
    if config["highorder"] and config["lattice"] != "27":
        build.append(HIGHORDER_LATTICE)
        if backend in CPP_BACKENDS:
            build.append(CPP_HIGHORDER_LATTICE)
    if backend in CPP_BACKENDS:
        if lattices is not None and config["lattice"] not in lattices:
            build.append(CPP_LATTICE)
        strprc = config.get("strprc", None if config.get("mixedprc") else config["prc"])
        if (config["prc"], strprc) not in CPP_PRECISIONS:
            build.append(CPP_PRECISION)
        if components == 2 or obstacles:
            build.append(CPP_COMPONENTS)
    if build:
        return ("build", build)
    if backend in CPP_BACKENDS and solid_nodes:
        return ("run", [CPP_SOLID])
    return None


# Summary lines that compilers and make print after an #error (not diagnostics of their own)
_SUMMARY = re.compile(r"errors? detected in the compilation|errors? generated|compilation aborted|"
                      r"^make(\[[0-9]+\])?: \*\*\*", re.I)


def _diagnostic_errors(log_text):
    """The error diagnostics of a build log: compiler lines with 'error' as a diagnostic (nvcc and
    hipcc 'file(line): error:', gcc and clang 'file:line:col: error:', gfortran 'Error:', nvfortran
    'NVFORTRAN-S-'/'NVFORTRAN-F-'), not the summary lines of make and of the compilers."""
    out = []
    for line in log_text.splitlines():
        if _SUMMARY.search(line):
            continue
        if (re.search(r"(^|[\s:)])error[\s:]", line) or "Error:" in line or
                re.match(r"\s*NVFORTRAN-[SF]-", line)):
            out.append(line.strip())
    return out


def check_build_refusal(code, binary_exists, log_text, fragments):
    """The build of a refused configuration: nonzero status, no executable, one of the fragments in
    the text of an #error diagnostic, and no other error diagnostic in the log (a build that stops
    for another reason, or whose message is only echoed, is not a refusal). Returns the detail for
    the report; raises RuntimeError if the refusal is not the expected one."""
    errors = _diagnostic_errors(log_text)
    # source lines of #error directives that compilers echo (clang and hipcc print the diagnostic as
    # 'error: "message"' and the directive on the next line)
    echoed = [line for line in log_text.splitlines() if "#error" in line]
    guard, other = [], []
    for e in errors:
        m = re.search(r'error: "([^"]+)', e)
        if "#error" in e or (m and any(m.group(1)[:60] in h for h in echoed)):
            guard.append(e)
        else:
            other.append(e)
    unexpected = [g for g in guard if not any(f in g for f in fragments)]
    found = [f for f in fragments if any(f in g for g in guard)]
    if code == 0 or binary_exists or not found or other or unexpected:
        bad = (other + unexpected)[:1]
        raise RuntimeError("expected a build refusal ({}): status {}, executable {}, #error with the "
                           "message {}, other errors {}, #error with another message {}{}".format(
                               "; ".join(fragments), code, "built" if binary_exists else "absent",
                               "found" if found else "not found", len(other), len(unexpected),
                               (": " + bad[0][:160]) if bad else ""))
    return "build refused as expected: " + found[0]


def check_run_refusal(code, log_text, fragments):
    """The run of a refused configuration: nonzero status and one of the fragments in the log."""
    found = [f for f in fragments if f in log_text]
    if code == 0 or not found:
        raise RuntimeError("expected a start-up refusal ({}): status {}, message {}".format(
            "; ".join(fragments), code, "found" if found else "not found"))
    return "run refused at start-up as expected: " + found[0]
