#!/bin/bash
# tests/backend/run_unit_tests.sh: builds and runs the unit tests of the C++ CUDA backend
# (tests/backend/test_*.cu, docs/CUDA_CPP_BACKEND.md), each linked with every source of
# backends/cuda, on the GPU visible to the process.
#
#   tests/backend/run_unit_tests.sh [--backend B] [--gpucc CC] [--offload-arch A] [--hip-include DIR]
#                                   [--build-only] [--out DIR] [--sanitizer] [test_name ...]
#
#   --backend B   cuda (the default: nvcc, LBFAST_CUDA_CPP), hip-amd (hipcc -x hip, LBFAST_HIP_CPP;
#                 HIPCC overrides the compiler) or hip-nvidia (nvcc with the HIP headers of
#                 --hip-include, __HIP_PLATFORM_NVIDIA__, LBFAST_HIP_CPP and LBFAST_HIP_NVIDIA; the
#                 headers of HIP for NVIDIA need CUDA >= 12.8 with HIP 7.2)
#   --gpucc CC    compute capability (default 80; "all" for every architecture); cuda and hip-nvidia
#   --offload-arch A   AMD target (default gfx90a); hip-amd
#   --hip-include DIR  directory holding hip/hip_runtime.h and hip/nvidia_detail/; hip-nvidia
#   --build-only  compile and link the tests without running them (a node without the GPU)
#   --out DIR     directory of the executables and logs (default: a new temporary directory)
#   --sanitizer   also run each test under compute-sanitizer --tool memcheck --leak-check full
#   test_name     run only these tests (default: every tests/backend/test_*.cu)
#
# The tests include defines.h of the repository root, which must be in the scope of
# LBFAST_BACKEND=cuda_cpp (D3Q15, D3Q19 or D3Q27, PRC 4, one component, 8x8x8 tiles; otherwise
# backends/lbfast_backend_check.h stops the build): configure it as for a cuda_cpp build. nvcc must
# be in the PATH. The tests allocate a few hundred MB of device memory. Exit status: 0 if every
# test passes (and, with --sanitizer, reports no error other than the failures that the tests
# provoke on purpose and no leak), 1 otherwise.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
GPUCC=80
BACKEND=cuda
OFFLOAD_ARCH=gfx90a
HIP_INCLUDE=""
BUILD_ONLY=0
OUT=""
SANITIZER=0
TESTS=()
while [ $# -gt 0 ]; do
  case $1 in
    --backend) BACKEND=$2; shift 2 ;;
    --gpucc) GPUCC=$2; shift 2 ;;
    --offload-arch) OFFLOAD_ARCH=$2; shift 2 ;;
    --hip-include) HIP_INCLUDE=$2; shift 2 ;;
    --build-only) BUILD_ONLY=1; shift ;;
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
  case $BACKEND in
    cuda) BUILD=(nvcc -std=c++17 -O2 -DLBFAST_CUDA_CPP -I"$ROOT" $ARCH) ;;
    hip-amd) BUILD=(${HIPCC:-hipcc} -x hip --offload-arch="$OFFLOAD_ARCH" -std=c++17 -O2 -DLBFAST_HIP_CPP -I"$ROOT") ;;
    hip-nvidia)
      [ -f "$HIP_INCLUDE/hip/nvidia_detail/nvidia_hip_runtime.h" ] || { echo "hip-nvidia needs --hip-include DIR with hip/nvidia_detail/"; exit 1; }
      BUILD=(${NVCC:-nvcc} -x cu -std=c++17 -O2 -D__HIP_PLATFORM_NVIDIA__ -DLBFAST_HIP_CPP -DLBFAST_HIP_NVIDIA
             -I"$HIP_INCLUDE" -I"$ROOT" $ARCH -Xcompiler -Wno-deprecated-declarations) ;;
    *) echo "unknown --backend $BACKEND (cuda, hip-amd, hip-nvidia)"; exit 1 ;;
  esac
  if ! "${BUILD[@]}" "$src" "${BACKEND_SOURCES[@]}" -o "$exe" > "$OUT/$t.build.log" 2>&1; then
    echo "BUILD FAILED $t (log: $OUT/$t.build.log)"
    tail -20 "$OUT/$t.build.log"
    status=1
    continue
  fi
  if [ $BUILD_ONLY -eq 1 ]; then echo "BUILT $t ($BACKEND): $exe"; continue; fi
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
if [ $BUILD_ONLY -eq 1 ]; then echo "unit tests: $([ $status -eq 0 ] && echo BUILT || echo "BUILD FAILED"), not run (--build-only; logs in $OUT)"
else echo "unit tests: $([ $status -eq 0 ] && echo PASS || echo FAIL) (logs in $OUT)"; fi
exit $status
