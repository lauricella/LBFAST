/* tests/backend/test_moments.cu: unit test of the moment kernel of the C++ backends (backends/cuda/lbfast_moments_cuda.cu,
   backends/lbfast_backend.h, lbfast_moments_lb_step; EXPERIMENTAL, one component without FUSED_MOMENTS: MULTIHIT).
   Built and run by tests/backend/run_unit_tests.sh.
   Checks:
   - the tile ranges (V8 of MOMENTS_KERNEL_PLAN.md): for every shape of 1 to 4 interior tiles per axis (64 shapes), the
     launches of LBFAST_MOMENTS_ALL and those of LBFAST_MOMENTS_INT and LBFAST_MOMENTS_EXT together update every
     interior tile exactly once and no halo tile (lbfast_moments_range_test, the launcher of the step);
   in a build without FUSED_MOMENTS:
   - one step on a context of 16 x 24 x 8 nodes (2, 3, 1 tiles: one tile along z, two face kernels would update it
     twice without the guards) with random moments and a random isfluid: about a quarter of the nodes not fluid, with
     several codes (0, 2, -2, 3, 4, 127, -128), the fluid ones 1 or -1 (the runs refuse solid nodes at start-up, the
     kernel skips them as the Fortran body does); forces filled with a sentinel. At every fluid node: p* unchanged;
     u, v, w = RN_st(RN_db(u + 0.5 F)) with F = fx + ABC (MULTIHIT) computed on the host; forces = RN_st(F); each
     second-order moment equal to one of the evaluations the source admits (without the contraction of the
     multiply-add, or with one of its contractions: the host evaluates them all), and the same evaluation of a
     component at every fluid node (the kernel is one instruction sequence for every node: an evaluation that depends
     on the position of the node, as the contraction of the unrolled copies of the high-order kernel on gfx90a, fails).
     The ABC acceleration is large enough (|F| up to 0.5) that the evaluations differ at many nodes when the storage
     kind is the arithmetic kind (s, d: at least 100 such nodes per component are required); in mixed precision the
     rounding to 4 bytes hides the contraction at nearly every node (the count is reported). At every node that is not
     fluid and in the halo tiles: the moments and forces untouched (the sentinel kept). The other buffer untouched;
   - ALL against INT followed by EXT, on two contexts with the same data: byte for byte (the update in place is not
     idempotent, so a tile updated twice would differ);
   - the ABC fields: elements of the arithmetic kind, the layout codes checked on the GPU;
   - refusals: the same buffer as old and in, an unknown range, a null context;
   in a FUSED_MOMENTS build (the fused kernel updates the moments, the moment kernel is not compiled):
   - lbfast_moments_lb_step refused with gpuErrorNotPermitted (800) and a detail that names FUSED_MOMENTS, the moments
     of both buffers and forces untouched.
   One PASS/FAIL line each and a SUMMARY line; exit status 1 if any check fails. */
#include "backends/common/lbfast_gpu_runtime.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "defines.h"
#include "backends/lbfast_backend.h"
#include "backends/common/lbfast_precision.h"

typedef lbfast_real_t real_t;
typedef lbfast_store_t store_t;

static int nfail = 0, npass = 0;

static void check(bool ok, const char *what, const char *detail = "")
{
  printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail[0] ? ": " : "", detail);
  if (ok) ++npass; else ++nfail;
}

static const int T = GPUTILEX;

static lbfast_ctx_desc make_desc(int dev, int nx, int ny, int nz)
{
  lbfast_ctx_desc d;
  memset(&d, 0, sizeof(d));
  d.struct_bytes = static_cast<int>(sizeof(d));
  d.device = dev;
  d.nx = nx;
  d.ny = ny;
  d.nz = nz;
  d.nbuff = 1;
  d.nxblock = nx / T + 2;
  d.nyblock = ny / T + 2;
  d.nzblock = nz / T + 2;
  d.nhfields = 10;
  d.nforces = 3;
  d.elem_bytes = static_cast<int>(sizeof(store_t));
  d.isf_bytes = 1;
  d.print_bytes = 4;
  d.stepskip = 1;
  d.stream_mode = 1;
  d.abi_version = LBFAST_ABI_VERSION;
  d.real_bytes = static_cast<int>(sizeof(real_t));
  d.host_elem_bytes = static_cast<int>(sizeof(store_t));
  return d;
}

/* a pseudo-random number in [-1, 1) */
static double rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<double>((*s >> 11) & ((1ULL << 52) - 1)) / static_cast<double>(1ULL << 51) - 1.0;
}

#if !defined(FUSED_MOMENTS)
/* Fortran index of field(ii,jj,kk,c,b), from 1 */
static int64_t tiled(int ii, int jj, int kk, int c, int ncomp, int b)
{
  return static_cast<int64_t>(b - 1) * T * T * T * ncomp + (ii - 1) + T * ((jj - 1) + T * ((kk - 1) + T * (c - 1)));
}

/* index of isfluid(i,j,k) in isfluid(0:nx+1,0:ny+1,0:nz+1) (nbuff = 1) */
static int64_t isf_index(int i, int j, int k, int nx, int ny)
{
  return i + static_cast<int64_t>(nx + 2) * (j + static_cast<int64_t>(ny + 2) * k);
}
#endif

static bool same_bits(store_t a, store_t b) { return memcmp(&a, &b, sizeof(a)) == 0; }

/* the sentinel of forces: a value the kernel cannot write in this test (|F| < 1), as the bit pattern of
   lbfast_field_alloc (fill 2) */
static store_t sentinel() { return static_cast<store_t>(-123.456); }
static int64_t sentinel_bits()
{
  const store_t s = sentinel();
  if (sizeof(store_t) == 4) {
    uint32_t w;
    memcpy(&w, &s, 4);
    return static_cast<int64_t>(w);
  }
  int64_t w;
  memcpy(&w, &s, 8);
  return w;
}

#if !defined(FUSED_MOMENTS)
/* the products and sums the host evaluates in the arithmetic kind: volatile so that the host compiler neither
   contracts nor reorders them; the contracted variant through fma() of the arithmetic type */
static real_t mul(real_t a, real_t b) { volatile real_t r = a * b; return r; }
static real_t add(real_t a, real_t b) { volatile real_t r = a + b; return r; }
static real_t fmar(real_t a, real_t b, real_t c)
{
  return sizeof(real_t) == 4 ? static_cast<real_t>(fmaf(static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)))
                             : static_cast<real_t>(fma(static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)));
}
#endif

struct Fields {
  intptr_t ctx;
  int nx, ny, nz, nblocks;
};

static int setup(Fields &F, int dev, int nx, int ny, int nz, const store_t *h, const store_t *h_other,
                 const real_t *abc[3], const int8_t *isf)
{
  F.nx = nx;
  F.ny = ny;
  F.nz = nz;
  lbfast_ctx_desc d = make_desc(dev, nx, ny, nz);
  F.nblocks = d.nxblock * d.nyblock * d.nzblock;
  int e = lbfast_ctx_create(&d, &F.ctx);
  const int64_t nh = static_cast<int64_t>(T) * T * T * 10 * F.nblocks;
  const int64_t ni = static_cast<int64_t>(nx + 2) * (ny + 2) * (nz + 2), na = static_cast<int64_t>(nx) * ny * nz;
  if (!e) e = lbfast_field_alloc(F.ctx, LBFAST_FIELD_HFIELDS_FLIP, 0, 0);
  if (!e) e = lbfast_field_alloc(F.ctx, LBFAST_FIELD_HFIELDS_FLOP, 0, 0);
  if (!e) e = lbfast_field_alloc(F.ctx, LBFAST_FIELD_ISFLUID, 0, 0);
  if (!e) e = lbfast_field_alloc(F.ctx, LBFAST_FIELD_FORCES, 2, sentinel_bits());
  for (int a = 0; a < 3 && !e; ++a) e = lbfast_field_alloc(F.ctx, LBFAST_FIELD_ABCX + a, 0, 0);
  if (!e) e = lbfast_field_upload(F.ctx, LBFAST_FIELD_HFIELDS_FLIP, h, nh * sizeof(store_t), sizeof(store_t), 1);
  if (!e) e = lbfast_field_upload(F.ctx, LBFAST_FIELD_HFIELDS_FLOP, h_other, nh * sizeof(store_t), sizeof(store_t), 1);
  if (!e) e = lbfast_field_upload(F.ctx, LBFAST_FIELD_ISFLUID, isf, ni, 1, 1);
  for (int a = 0; a < 3 && !e; ++a)
    e = lbfast_field_upload(F.ctx, LBFAST_FIELD_ABCX + a, abc[a], na * sizeof(real_t), sizeof(real_t), 1);
  return e;
}

int main()
{
  int ndev = 0;
  if (gpuGetDeviceCount(&ndev) != gpuSuccess || ndev < 1) {
    printf("FAIL no GPU\nSUMMARY PASS 0 FAIL 1\n");
    return 1;
  }
  const int dev = 0;
  if (lbfast_device_select(dev) != 0) {
    printf("FAIL device selection\nSUMMARY PASS 0 FAIL 1\n");
    return 1;
  }

  /* 1. tile ranges */
  {
    int bad_shapes = 0;
    char det[200] = "";
    for (int nxb = 1; nxb <= 4; ++nxb)
      for (int nyb = 1; nyb <= 4; ++nyb)
        for (int nzb = 1; nzb <= 4; ++nzb) {
          const int nxbl = nxb + 2, nybl = nyb + 2, nzbl = nzb + 2;
          const int nbl = nxbl * nybl * nzbl;
          unsigned int *cnt = static_cast<unsigned int *>(calloc(2 * nbl, sizeof(unsigned int)));
          const int e = lbfast_moments_range_test(nxb, nyb, nzb, cnt);
          int bad = e ? 1 : 0;
          for (int z = 0; z < nzbl && !e; ++z)
            for (int y = 0; y < nybl; ++y)
              for (int x = 0; x < nxbl; ++x) {
                const bool interior = x >= 1 && x <= nxb && y >= 1 && y <= nyb && z >= 1 && z <= nzb;
                const int t = x + y * nxbl + z * nxbl * nybl;
                const unsigned int want = interior ? 1u : 0u;
                if (cnt[t] != want || cnt[nbl + t] != want) ++bad;
              }
          if (bad) {
            if (!bad_shapes) snprintf(det, sizeof(det), "first wrong shape %d x %d x %d tiles", nxb, nyb, nzb);
            ++bad_shapes;
          }
          free(cnt);
        }
    char msg[260];
    snprintf(msg, sizeof(msg), "64 shapes of 1 to 4 tiles per axis, %d wrong%s%s", bad_shapes, det[0] ? ", " : "", det);
    check(bad_shapes == 0, "tile ranges: ALL and INT+EXT update every interior tile once and no halo tile", msg);
  }

  /* the data: moments, the other buffer, the ABC acceleration, isfluid */
  const int nx = 16, ny = 24, nz = 8;
  lbfast_ctx_desc d0 = make_desc(dev, nx, ny, nz);
  const int nblocks = d0.nxblock * d0.nyblock * d0.nzblock;
  const int64_t nh = static_cast<int64_t>(T) * T * T * 10 * nblocks, nf = static_cast<int64_t>(T) * T * T * 3 * nblocks;
  const int64_t na = static_cast<int64_t>(nx) * ny * nz, ni = static_cast<int64_t>(nx + 2) * (ny + 2) * (nz + 2);
  store_t *h = static_cast<store_t *>(malloc(nh * sizeof(store_t)));
  store_t *h2 = static_cast<store_t *>(malloc(nh * sizeof(store_t)));
  store_t *o = static_cast<store_t *>(malloc(nh * sizeof(store_t)));
  store_t *g = static_cast<store_t *>(malloc(nh * sizeof(store_t)));
  store_t *fo = static_cast<store_t *>(malloc(nf * sizeof(store_t)));
  int8_t *isf = static_cast<int8_t *>(malloc(ni));
  real_t *abc[3];
  uint64_t seed = 12345;
  for (int64_t q = 0; q < nh; ++q) {
    h[q] = static_cast<store_t>(0.05 * rnd(&seed));
    o[q] = static_cast<store_t>(0.05 * rnd(&seed));
  }
  for (int a = 0; a < 3; ++a) {
    abc[a] = static_cast<real_t *>(malloc(na * sizeof(real_t)));
    for (int64_t q = 0; q < na; ++q) abc[a][q] = static_cast<real_t>(0.5 * rnd(&seed));
  }
  /* isfluid: 1 or -1 (fluid, about three quarters), else one of the codes of the nodes that are not fluid */
  {
    const int8_t solid[7] = {0, 2, -2, 3, 4, 127, -128};
    for (int64_t q = 0; q < ni; ++q) {
      const double r = 0.5 * (rnd(&seed) + 1.0);
      if (r < 0.6) isf[q] = 1;
      else if (r < 0.75) isf[q] = -1;
      else isf[q] = solid[static_cast<int>(7.0 * 0.5 * (rnd(&seed) + 1.0)) % 7];
    }
  }
  const double fxd = 1.0e-6, fyd = -0.7e-6, fzd = 0.4e-6;
  const store_t sv = sentinel();

#if defined(FUSED_MOMENTS)
  /* 2. FUSED_MOMENTS: the entry point refuses, nothing changes */
  {
    Fields A;
    int e = setup(A, dev, nx, ny, nz, h, o, const_cast<const real_t **>(abc), isf);
    check(e == 0, "a context with the moments, isfluid, forces and the ABC fields");
    if (!e) {
      const int s = lbfast_moments_lb_step(A.ctx, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_HFIELDS_FLIP,
                                           LBFAST_MOMENTS_ALL, fxd, fyd, fzd);
      char text[513];
      lbfast_backend_status_text(s, text, 512);
      text[512] = '\0';
      int64_t bad_f = 0;
      int ed = lbfast_field_download(A.ctx, LBFAST_FIELD_HFIELDS_FLIP, g, nh * sizeof(store_t), sizeof(store_t), 1);
      if (!ed) ed = lbfast_field_download(A.ctx, LBFAST_FIELD_HFIELDS_FLOP, h2, nh * sizeof(store_t), sizeof(store_t), 1);
      if (!ed) ed = lbfast_field_download(A.ctx, LBFAST_FIELD_FORCES, fo, nf * sizeof(store_t), sizeof(store_t), 1);
      for (int64_t q = 0; q < nf && !ed; ++q)
        if (!same_bits(fo[q], sv)) ++bad_f;
      const bool same = !ed && memcmp(g, h, nh * sizeof(store_t)) == 0 && memcmp(h2, o, nh * sizeof(store_t)) == 0 &&
                        bad_f == 0;
      char det[700];
      snprintf(det, sizeof(det), "status %d (expected %d), detail names FUSED_MOMENTS: %s, moments and forces %s",
               s, static_cast<int>(gpuErrorNotPermitted), strstr(text, "FUSED_MOMENTS") ? "yes" : "no",
               same ? "untouched" : "CHANGED");
      check(s == static_cast<int>(gpuErrorNotPermitted) && strstr(text, "FUSED_MOMENTS") != nullptr && same,
            "FUSED_MOMENTS build: lbfast_moments_lb_step refused, nothing launched", det);
      lbfast_ctx_destroy(A.ctx);
    }
  }
#else
  /* 2-3. one step against the host, and ALL against INT + EXT */
  Fields A, B;
  int e = setup(A, dev, nx, ny, nz, h, o, const_cast<const real_t **>(abc), isf);
  if (!e) e = setup(B, dev, nx, ny, nz, h, o, const_cast<const real_t **>(abc), isf);
  check(e == 0, "two contexts with the moments, isfluid (fluid and solid nodes), forces (a sentinel) and the ABC fields");
  if (!e) {
    int s1 = lbfast_moments_lb_step(A.ctx, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_HFIELDS_FLIP, LBFAST_MOMENTS_ALL, fxd, fyd,
                                    fzd);
    int s2 = lbfast_moments_lb_step(B.ctx, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_HFIELDS_FLIP, LBFAST_MOMENTS_INT, fxd, fyd,
                                    fzd);
    if (!s2)
      s2 = lbfast_moments_lb_step(B.ctx, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_HFIELDS_FLIP, LBFAST_MOMENTS_EXT, fxd, fyd,
                                  fzd);
    char det[160];
    snprintf(det, sizeof(det), "status ALL %d, INT then EXT %d", s1, s2);
    check(s1 == 0 && s2 == 0, "steps of the moment kernel", det);
    /* the step against the host */
    int eA = lbfast_field_download(A.ctx, LBFAST_FIELD_HFIELDS_FLIP, g, nh * sizeof(store_t), sizeof(store_t), 1);
    if (!eA) eA = lbfast_field_download(A.ctx, LBFAST_FIELD_FORCES, fo, nf * sizeof(store_t), sizeof(store_t), 1);
    int64_t bad_p = 0, bad_u = 0, bad_a2 = 0, bad_f = 0, bad_halo = 0, bad_solid = 0, n_fluid = 0, n_solid = 0;
    /* the evaluations of each second-order moment consistent with every fluid node so far (bit 0: without contraction;
       diagonal bit 1: contracted; off-diagonal bit 1: fma(Fb, ua, Fa ub), bit 2: fma(Fa, ub, Fb ua)), and the number
       of fluid nodes at which the evaluations do not all give the same stored value */
    unsigned int evals[6] = {3u, 3u, 3u, 7u, 7u, 7u};
    int64_t discr[6] = {0, 0, 0, 0, 0, 0};
    const real_t fx = static_cast<real_t>(fxd), fy = static_cast<real_t>(fyd), fz = static_cast<real_t>(fzd);
    for (int b = 1; b <= nblocks && !eA; ++b) {
      const int bx = (b - 1) % d0.nxblock, by = ((b - 1) / d0.nxblock) % d0.nyblock, bz = (b - 1) / (d0.nxblock * d0.nyblock);
      const bool interior = bx >= 1 && bx <= nx / T && by >= 1 && by <= ny / T && bz >= 1 && bz <= nz / T;
      for (int kk = 1; kk <= T; ++kk)
        for (int jj = 1; jj <= T; ++jj)
          for (int ii = 1; ii <= T; ++ii) {
            if (!interior) {
              for (int c = 1; c <= 10; ++c)
                if (!same_bits(g[tiled(ii, jj, kk, c, 10, b)], h[tiled(ii, jj, kk, c, 10, b)])) ++bad_halo;
              for (int c = 1; c <= 3; ++c)
                if (!same_bits(fo[tiled(ii, jj, kk, c, 3, b)], sv)) ++bad_halo;
              continue;
            }
            const int i = (bx - 1) * T + ii, j = (by - 1) * T + jj, k = (bz - 1) * T + kk;
            const int fl = isf[isf_index(i, j, k, nx, ny)];
            if (fl != 1 && fl != -1) {
              ++n_solid;
              for (int c = 1; c <= 10; ++c)
                if (!same_bits(g[tiled(ii, jj, kk, c, 10, b)], h[tiled(ii, jj, kk, c, 10, b)])) ++bad_solid;
              for (int c = 1; c <= 3; ++c)
                if (!same_bits(fo[tiled(ii, jj, kk, c, 3, b)], sv)) ++bad_solid;
              continue;
            }
            ++n_fluid;
            const int64_t oa = (i - 1) + static_cast<int64_t>(nx) * ((j - 1) + static_cast<int64_t>(ny) * (k - 1));
            real_t F[3] = {fx, fy, fz};
#if defined(MULTIHIT)
            for (int a = 0; a < 3; ++a) F[a] = add(F[a], mul(static_cast<real_t>(1.0), abc[a][oa]));
#else
            (void)oa;
#endif
            if (!same_bits(g[tiled(ii, jj, kk, 1, 10, b)], h[tiled(ii, jj, kk, 1, 10, b)])) ++bad_p;
            real_t um[3];
            for (int a = 0; a < 3; ++a) {
              um[a] = add(static_cast<real_t>(h[tiled(ii, jj, kk, 2 + a, 10, b)]), mul(static_cast<real_t>(0.5), F[a]));
              if (!same_bits(g[tiled(ii, jj, kk, 2 + a, 10, b)], static_cast<store_t>(um[a]))) ++bad_u;
              if (!same_bits(fo[tiled(ii, jj, kk, 1 + a, 3, b)], static_cast<store_t>(F[a]))) ++bad_f;
            }
            /* diagonal: pxx + F u */
            for (int a = 0; a < 3; ++a) {
              const real_t p = static_cast<real_t>(h[tiled(ii, jj, kk, 5 + a, 10, b)]);
              const store_t v0 = static_cast<store_t>(add(p, mul(F[a], um[a])));
              const store_t v1 = static_cast<store_t>(fmar(F[a], um[a], p));
              const store_t got = g[tiled(ii, jj, kk, 5 + a, 10, b)];
              const unsigned int m = (same_bits(got, v0) ? 1u : 0u) | (same_bits(got, v1) ? 2u : 0u);
              if (!m) ++bad_a2; else evals[a] &= m;
              if (!same_bits(v0, v1)) ++discr[a];
            }
            /* off-diagonal: pab + HALF (Fb ua + Fa ub); pairs (comp, b, a): pxy (8: y,x), pxz (9: z,x), pyz (10: z,y) */
            const int pr[3][3] = {{8, 1, 0}, {9, 2, 0}, {10, 2, 1}};
            for (int q = 0; q < 3; ++q) {
              const int c = pr[q][0], bb = pr[q][1], aa = pr[q][2];
              const real_t p = static_cast<real_t>(h[tiled(ii, jj, kk, c, 10, b)]);
              const real_t S0 = add(mul(F[bb], um[aa]), mul(F[aa], um[bb]));
              const real_t S1 = fmar(F[bb], um[aa], mul(F[aa], um[bb]));
              const real_t S2 = fmar(F[aa], um[bb], mul(F[bb], um[aa]));
              const store_t got = g[tiled(ii, jj, kk, c, 10, b)];
              const store_t v0 = static_cast<store_t>(add(p, mul(static_cast<real_t>(0.5), S0)));
              const store_t v1 = static_cast<store_t>(add(p, mul(static_cast<real_t>(0.5), S1)));
              const store_t v2 = static_cast<store_t>(add(p, mul(static_cast<real_t>(0.5), S2)));
              const unsigned int m = (same_bits(got, v0) ? 1u : 0u) | (same_bits(got, v1) ? 2u : 0u) |
                                     (same_bits(got, v2) ? 4u : 0u);
              if (!m) ++bad_a2; else evals[3 + q] &= m;
              if (!(same_bits(v0, v1) && same_bits(v0, v2))) ++discr[3 + q];
            }
          }
    }
    char m2[400];
    snprintf(m2, sizeof(m2), "%lld fluid nodes, %lld not fluid; p* changed %lld, u/v/w wrong %lld, forces wrong %lld, "
             "second-order moments matching no evaluation %lld, nodes not fluid changed %lld, halo tiles changed %lld",
             (long long)n_fluid, (long long)n_solid, (long long)bad_p, (long long)bad_u, (long long)bad_f,
             (long long)bad_a2, (long long)bad_solid, (long long)bad_halo);
    check(eA == 0 && n_fluid > 0 && n_solid > 0 && bad_p == 0 && bad_u == 0 && bad_f == 0 && bad_a2 == 0 &&
          bad_solid == 0 && bad_halo == 0, "one step against the host (16 x 24 x 8 nodes, one tile along z)", m2);
    /* one evaluation per component at every fluid node */
    {
      static const char *names[6] = {"pxx", "pyy", "pzz", "pxy", "pxz", "pyz"};
      const bool need = sizeof(store_t) == sizeof(real_t);
      bool uniform = bad_a2 == 0, enough = true;
      char m3[600] = "";
      size_t len = 0;
      for (int c = 0; c < 6; ++c) {
        const unsigned int m = evals[c];
        if (!m) uniform = false;
        if (need && discr[c] < 100) enough = false;
        /* n: without contraction; c: contracted (diagonal); b: fma(Fb, ua, Fa ub); a: fma(Fa, ub, Fb ua) */
        char ev[8] = "";
        int ne = 0;
        if (m & 1u) ev[ne++] = 'n';
        if (m & 2u) ev[ne++] = c < 3 ? 'c' : 'b';
        if (m & 4u) ev[ne++] = 'a';
        ev[ne] = '\0';
        len += snprintf(m3 + len, sizeof(m3) - len, "%s%s %s (%lld discriminating nodes)", c ? ", " : "", names[c],
                        ne ? ev : "none", (long long)discr[c]);
      }
      snprintf(m3 + len, sizeof(m3) - len, "; at least 100 discriminating nodes per component %s",
               need ? "required" : "not required (mixed precision: the 4-byte rounding hides the contraction)");
      check(eA == 0 && uniform && enough,
            "one evaluation of each second-order moment, the same at every fluid node (n none, c contracted, b/a the "
            "contracted product of pab)", m3);
    }
    /* the other buffer untouched */
    int eo = lbfast_field_download(A.ctx, LBFAST_FIELD_HFIELDS_FLOP, h2, nh * sizeof(store_t), sizeof(store_t), 1);
    check(eo == 0 && memcmp(h2, o, nh * sizeof(store_t)) == 0, "the other buffer (old) untouched");
    /* ALL against INT + EXT */
    store_t *gB = static_cast<store_t *>(malloc(nh * sizeof(store_t)));
    store_t *foB = static_cast<store_t *>(malloc(nf * sizeof(store_t)));
    int eB = lbfast_field_download(B.ctx, LBFAST_FIELD_HFIELDS_FLIP, gB, nh * sizeof(store_t), sizeof(store_t), 1);
    if (!eB) eB = lbfast_field_download(B.ctx, LBFAST_FIELD_FORCES, foB, nf * sizeof(store_t), sizeof(store_t), 1);
    check(eB == 0 && memcmp(g, gB, nh * sizeof(store_t)) == 0 && memcmp(fo, foB, nf * sizeof(store_t)) == 0,
          "ALL = INT followed by EXT, moments and forces byte for byte");
    free(gB);
    free(foB);
    /* 4. the ABC fields */
    int64_t by = 0;
    int el = 0, mt = 0, dv = -1;
    const int ei = lbfast_field_info(A.ctx, LBFAST_FIELD_ABCY, &by, &el, &mt, &dv);
    char m4[160];
    snprintf(m4, sizeof(m4), "%lld bytes of %d-byte elements, memory type %d", (long long)by, el, mt);
    check(ei == 0 && el == static_cast<int>(sizeof(real_t)) && by == na * static_cast<int64_t>(sizeof(real_t)),
          "ABC field of the arithmetic kind (nx ny nz elements)", m4);
    /* layout codes: element (i,j,k) of field f: (64+f)*2^23 + (i + 37 j + 1369 k) mod 2^23, both halves with 8 bytes */
    for (int a = 0; a < 3; ++a) {
      const int f = LBFAST_FIELD_ABCX + a;
      for (int k = 1; k <= nz; ++k)
        for (int j = 1; j <= ny; ++j)
          for (int i = 1; i <= nx; ++i) {
            const uint64_t c = static_cast<uint64_t>((64 + f) * 8388608LL + ((i + 37LL * j + 1369LL * k) % 8388608LL));
            const int64_t q = (i - 1) + static_cast<int64_t>(nx) * ((j - 1) + static_cast<int64_t>(ny) * (k - 1));
            if (sizeof(real_t) == 4) {
              const uint32_t w = static_cast<uint32_t>(c);
              memcpy(&abc[a][q], &w, 4);
            } else {
              const uint64_t w = (c << 32) | c;
              memcpy(&abc[a][q], &w, 8);
            }
          }
    }
    int64_t total = 0;
    for (int a = 0; a < 3; ++a) {
      int64_t mm = -1;
      int ec = lbfast_field_upload(A.ctx, LBFAST_FIELD_ABCX + a, abc[a], na * sizeof(real_t), sizeof(real_t), 1);
      if (!ec) ec = lbfast_field_check_codes(A.ctx, LBFAST_FIELD_ABCX + a, &mm);
      total += ec ? 1 : mm;
    }
    char m5[100];
    snprintf(m5, sizeof(m5), "%lld mismatching elements", (long long)total);
    check(total == 0, "layout codes of ABCx, ABCy, ABCz checked on the GPU", m5);
    /* 5. refusals */
    const int r1 = lbfast_moments_lb_step(A.ctx, LBFAST_FIELD_HFIELDS_FLIP, LBFAST_FIELD_HFIELDS_FLIP, LBFAST_MOMENTS_ALL,
                                          fxd, fyd, fzd);
    const int r2 = lbfast_moments_lb_step(A.ctx, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_HFIELDS_FLIP, 7, fxd, fyd, fzd);
    const int r3 = lbfast_moments_lb_step(0, LBFAST_FIELD_HFIELDS_FLOP, LBFAST_FIELD_HFIELDS_FLIP, LBFAST_MOMENTS_ALL, fxd,
                                          fyd, fzd);
    char m6[120];
    snprintf(m6, sizeof(m6), "statuses %d %d %d", r1, r2, r3);
    check(r1 != 0 && r2 != 0 && r3 != 0, "refusals: the same buffer as old and in, an unknown range, a null context", m6);
    lbfast_ctx_destroy(A.ctx);
    lbfast_ctx_destroy(B.ctx);
  }
#endif
  free(h);
  free(h2);
  free(o);
  free(g);
  free(fo);
  free(isf);
  for (int a = 0; a < 3; ++a) free(abc[a]);
  printf("SUMMARY PASS %d FAIL %d\n", npass, nfail);
  return nfail ? 1 : 0;
}
