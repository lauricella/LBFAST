#!/bin/bash
# tests/abc_field_check.sh: the ABC field of MULTIHIT (forcing revision 2, abc_field_module.f90) with any Fortran and C
# compiler and any options. Builds tests/abc_field_check.f90 with abc_field_module.f90 and abc_fingerprint.c (MULTIHIT
# defined in a private defines.h), computes the field of the cases below in kind 8 and kind 4, and prints one line per
# case: the sha256 of the bytes of the three arrays, the 52-bit fingerprint (restart scalar id 61), the counts of
# non-finite and zero values, and the decompositions whose blocks reproduce the one-rank field and fingerprint; then
# the NODE lines (sin and cos at extreme phases: lengths up to 2**31-1, the int64 phase). With a reference file
# (tests/abc_field_check.ref, written on Medooza by gfortran and nvfortran at -O3, which agree), every CASE and NODE
# line is compared with it.
#
#   FC=gfortran CC=gcc FFLAGS="-O3" CFLAGS="-O3" tests/abc_field_check.sh OUTDIR [REF]
#
# FPP is the preprocessing option of the Fortran compiler (default -cpp; -eZ for the Cray compiler crayftn).
#
# Exit status 0 when every compared line matches (and every decomposition reproduces the field), 1 otherwise.
# The cases marked ftz (amplitudes near the underflow threshold) give subnormal values whose bits depend on the
# flush-to-zero setting of the build (nvfortran flushes by default, gfortran with -Ofast); they are printed and not
# compared. Non-finite values and zeros are counted on the bits, so the counts hold also under -ffinite-math-only.
set -u
OUT=${1:?OUTDIR}
REF=${2:-}
FC=${FC:-gfortran}
CC=${CC:-gcc}
FFLAGS=${FFLAGS:--O3}
CFLAGS=${CFLAGS:--O3}
FPP=${FPP:--cpp}
T=$(cd "$(dirname "$0")" && pwd)
S=$(cd "$T/.." && pwd)
mkdir -p "$OUT/build" || exit 1
B=$OUT/build
cp "$S/abc_field_module.f90" "$S/abc_fingerprint.c" "$T/abc_field_check.f90" "$B/" || exit 1
echo '#define MULTIHIT' > "$B/defines.h"
( cd "$B" && $CC $CFLAGS -c abc_fingerprint.c -o abc_fingerprint.o && \
  $FC $FFLAGS $FPP -I. -c abc_field_module.f90 -o abc_field_module.o && \
  $FC $FFLAGS $FPP -I. -c abc_field_check.f90 -o abc_field_check.o && \
  $FC $FFLAGS abc_field_check.o abc_field_module.o abc_fingerprint.o -o abc_field_check ) > "$OUT/build.log" 2>&1 || {
  echo "BUILD FAILED ($FC $FFLAGS $FPP, $CC $CFLAGS)"; tail -20 "$OUT/build.log"; exit 1; }
X=$B/abc_field_check

# name, kinds, lx ly lz, abc_mode, abc_ampl, abc_a abc_b abc_c, decompositions. c1 the deck of the restart tests,
# c2 unequal coefficients, c3 every phase of a long axis, hm a high mode on a non-cubic box with signed coefficients,
# ny the largest mode (half the smallest side), pr prime sides, cz zero and negative coefficients, z0 no forcing,
# ov products that overflow (Inf, as in revision 1: the inputs are finite, their product is not checked), ftz
# subnormal values (not compared).
CASES="c1 84 64 64 64 1 1.0e-5 1.0 1.0 1.0 2x2x2,4x1x1,8x8x8,64x1x1,1x1x64
c2 84 96 48 72 3 2.5e-4 1.0 0.7 0.3 2x2x2,3x3x3,32x1x1,96x1x1,12x4x8
c3 84 1000 16 16 3 1.0e-5 1.0 1.0 1.0 8x2x2,40x4x4,125x1x1,1000x1x1
hm 84 128 96 40 20 3.0e-3 -1.3 0.25 2.0 2x3x5,128x1x1,4x4x4
ny 84 32 48 64 16 1.0e-4 1.0 1.0 1.0 2x2x2,32x1x1
pr 84 97 89 83 7 1.0e-2 0.9 -1.1 0.33 97x1x1,1x89x1,1x1x83
cz 84 48 48 48 2 5.0e-6 0.0 -1.0 2.5 3x2x4,48x1x1
z0 84 16 16 16 1 0.0 1.0 1.0 1.0 2x2x2
ov 8 16 16 16 1 1.0e300 1.0e10 1.0 1.0 2x2x2
ov 4 16 16 16 1 3.0e38 2.0 1.0 1.0 2x2x2
ftz 8 16 16 16 1 1.0e-300 1.0e-10 1.0 1.0 2x2x2
ftz 4 16 16 16 1 1.0e-40 1.0 1.0 1.0 2x2x2"
NODES="2147483647 1073741823 2147483647
2147483646 1073741823 1073741824
2147483647 1 2
1000003 500001 999999
4096 2048 4096
4096 1 1025
12 1 3
8 1 2
8 1 4"

fail=0
res=$OUT/lines.txt
: > "$res"
while read -r name kinds lx ly lz mo am a b c decs; do
  for k in $(echo $kinds | sed 's/./& /g'); do
    f=$OUT/${name}_k$k.bin
    o=$($X field $lx $ly $lz $mo $am $a $b $c $k $decs $f 2>&1) || { echo "RUN FAILED $name k$k: $o"; fail=1; continue; }
    fp=$(echo "$o" | awk '/^FIELD/{print $2}'); nf=$(echo "$o" | awk '/^FIELD/{print $6}'); nz=$(echo "$o" | awk '/^FIELD/{print $8}')
    nd=$(echo "$o" | grep -c '^DECOMP'); ok=$(echo "$o" | grep '^DECOMP' | grep -c ' differ 0 fp equal')
    [ "$ok" = "$nd" ] || { fail=1; echo "$o" | grep '^DECOMP' | grep -v ' differ 0 fp equal' | sed "s/^/DECOMPOSITION FAIL $name k$k: /"; }
    # a verdict other than the two words is a fault of the output (Cray Fortran 19 printed 'fp e' before the driver
    # wrote the verdict as a literal), not of the field: still a failure, named as such
    echo "$o" | grep '^DECOMP' | grep -v -E ' fp (equal|DIFFER)$' | sed "s/^/DECOMPOSITION LINE UNREADABLE $name k$k: /"
    echo "CASE $name k$k sha256=$(sha256sum < $f | cut -c1-16) fp=$fp nonfinite=$nf zeros=$nz decompositions=$ok/$nd" >> "$res"
  done
done <<< "$CASES"
while read -r l m g; do $X node $l $m $g >> "$res" 2>&1 || fail=1; done <<< "$NODES"
cat "$res"
if [ -n "$REF" ]; then
  n=0; bad=0
  while read -r line; do
    case "$line" in CASE\ ftz*) continue ;; CASE*|NODE*) ;; *) continue ;; esac
    n=$((n+1)); grep -qxF "$line" "$res" || { bad=$((bad+1)); echo "MISMATCH reference: $line"; }
  done < "$REF"
  echo "REFERENCE $([ $bad = 0 ] && echo PASS || echo FAIL): $((n-bad)) of $n lines equal to $(basename "$REF") ($FC $FFLAGS, $CC $CFLAGS)"
  [ $bad = 0 ] || fail=1
fi
exit $fail
