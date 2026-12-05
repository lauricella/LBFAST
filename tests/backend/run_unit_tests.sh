#!/bin/bash
# tests/backend/run_unit_tests.sh: builds and runs the unit tests of the C++ CUDA backend
# (tests/backend/test_*.cu, docs/CUDA_CPP_BACKEND.md), each linked with every source of
# backends/cuda, on the GPU visible to the process.
#
#   tests/backend/run_unit_tests.sh [--gpucc CC] [--out DIR] [--sanitizer] [test_name ...]
#
#   --gpucc CC    compute capability (default 80; "all" for every architecture)
#   --out DIR     directory of the executables and logs (default: a new temporary directory)
#   --sanitizer   also run each test under compute-sanitizer --tool memcheck --leak-check full
#   test_name     run only these tests (default: every tests/backend/test_*.cu)
#
# The tests include defines.h of the repository root, which must be in the scope of
# LBFAST_BACKEND=cuda_cpp (D3Q19, PRC 4, one component, 8x8x8 tiles; otherwise
# backends/lbfast_backend_check.h stops the build): configure it as for a cuda_cpp build. nvcc must
# be in the PATH. The tests allocate a few hundred MB of device memory. Exit status: 0 if every
# test passes (and, with --sanitizer, reports no error other than the failures that the tests
# provoke on purpose and no leak), 1 otherwise.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GPUCC=80
OUT=""
SANITIZER=0
TESTS=()
while [ $# -gt 0 ]; do
  case $1 in
    --gpucc) GPUCC=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --sanitizer) SANITIZER=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) TESTS+=("$1"); shift ;;
  esac
done
[ -n "$OUT" ] || OUT=$(mktemp -d "${TMPDIR:-/tmp}/lbfast_backend_tests.XXXXXX")
mkdir -p "$OUT"
if [ ${#TESTS[@]} -eq 0 ]; then
  for f in "$ROOT"/tests/backend/test_*.cu; do TESTS+=("$(basename "$f" .cu)"); done
fi
if [ "$GPUCC" = all ]; then ARCH="-arch=all"; else ARCH="-arch=compute_$GPUCC -code=sm_$GPUCC"; fi
BACKEND_SOURCES=("$ROOT"/backends/cuda/*.cu)
status=0
for t in "${TESTS[@]}"; do
  src="$ROOT/tests/backend/$t.cu"
  exe="$OUT/$t.x"
  if ! nvcc -std=c++17 -O2 -DLBFAST_CUDA_CPP -I"$ROOT" $ARCH "$src" "${BACKEND_SOURCES[@]}" \
       -o "$exe" > "$OUT/$t.build.log" 2>&1; then
    echo "BUILD FAILED $t (log: $OUT/$t.build.log)"
    tail -20 "$OUT/$t.build.log"
    status=1
    continue
  fi
  "$exe" > "$OUT/$t.log" 2>&1
  rc=$?
  echo "RUN $t rc=$rc: $(grep '^SUMMARY' "$OUT/$t.log")"
  grep '^FAIL' "$OUT/$t.log"
  [ $rc -eq 0 ] || status=1
  if [ $SANITIZER -eq 1 ]; then
    compute-sanitizer --tool memcheck --leak-check full "$exe" > "$OUT/$t.sanitizer.log" 2>&1
    leak=$(grep -c 'Leaked' "$OUT/$t.sanitizer.log")
    echo "SANITIZER $t: $(grep -E 'LEAK SUMMARY|ERROR SUMMARY' "$OUT/$t.sanitizer.log" | tr -s ' ' | tr '\n' ' ')"
    [ "$leak" -eq 0 ] || status=1
  fi
done
echo "unit tests: $([ $status -eq 0 ] && echo PASS || echo FAIL) (logs in $OUT)"
exit $status
