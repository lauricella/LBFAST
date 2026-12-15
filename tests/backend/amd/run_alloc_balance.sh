#!/bin/bash
# tests/backend/amd/run_alloc_balance.sh: builds and runs the supplementary test alloc_balance.cu (HIP on
# AMD only): the balance of the device allocations and streams of the C++ backend, counted through the
# linker (--wrap of hipMalloc, hipFree, hipStreamCreateWithFlags, hipStreamDestroy), on the GPU visible to
# the process. It complements the memory checks of tests/backend/test_*.cu, which run after a warm-up
# (see the header of alloc_balance.cu); on CUDA, run_unit_tests.sh --sanitizer has this role.
#
#   tests/backend/amd/run_alloc_balance.sh [--offload-arch A] [--build-only] [--out DIR]
#
#   --offload-arch A   AMD target (default gfx90a)
#   --build-only       compile and link without running (a node without the GPU)
#   --out DIR          directory of the executable and logs (default: a new temporary directory)
#
# defines.h of the repository root must be in the scope of hip_cpp, as for run_unit_tests.sh; hipcc in
# the PATH (HIPCC overrides it). Exit status 0 if every check passes, 1 otherwise.
set -u
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
OFFLOAD_ARCH=gfx90a
BUILD_ONLY=0
OUT=""
while [ $# -gt 0 ]; do
  case $1 in
    --offload-arch) OFFLOAD_ARCH=$2; shift 2 ;;
    --build-only) BUILD_ONLY=1; shift ;;
    --out) OUT=$2; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done
[ -n "$OUT" ] || OUT=$(mktemp -d "${TMPDIR:-/tmp}/lbfast_alloc_balance.XXXXXX")
mkdir -p "$OUT"
exe="$OUT/alloc_balance.x"
if ! ${HIPCC:-hipcc} -x hip --offload-arch="$OFFLOAD_ARCH" -std=c++17 -O2 -DLBFAST_HIP_CPP -I"$ROOT" \
     "$ROOT/tests/backend/amd/alloc_balance.cu" "$ROOT"/backends/cuda/*.cu \
     -Wl,--wrap=hipMalloc,--wrap=hipFree,--wrap=hipStreamCreateWithFlags,--wrap=hipStreamDestroy \
     -o "$exe" > "$OUT/alloc_balance.build.log" 2>&1; then
  echo "BUILD FAILED alloc_balance (log: $OUT/alloc_balance.build.log)"
  tail -20 "$OUT/alloc_balance.build.log"
  exit 1
fi
if [ $BUILD_ONLY -eq 1 ]; then echo "BUILT alloc_balance (hip-amd): $exe, not run (--build-only)"; exit 0; fi
"$exe" > "$OUT/alloc_balance.log" 2>&1
rc=$?
echo "RUN alloc_balance rc=$rc: $(grep '^SUMMARY' "$OUT/alloc_balance.log")"
grep '^FAIL' "$OUT/alloc_balance.log"
echo "allocation balance: $([ $rc -eq 0 ] && echo PASS || echo FAIL) (log: $OUT/alloc_balance.log)"
exit $([ $rc -eq 0 ] && echo 0 || echo 1)
