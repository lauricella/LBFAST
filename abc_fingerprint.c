/* Fingerprint of the ABC field of MULTIHIT (revision 2 of the forcing, 2026-12-31; docs/RESTART.md, scalar id 61).

   lbfast_abc_fp_block adds to two 64-bit lanes the hash of every node of one component of a local block: for the
   node with 0-based global indices (gi, gj, gk) of an lx x ly x lz box, key = 4 ((gk ly + gj) lx + gi) + comp
   (comp 1-3), and the value's bits v (the 8 or 4 bytes of the real, as an unsigned integer):
       lane 0 ^= mix(mix(key + 0x9e3779b97f4a7c15) ^ v)
       lane 1 ^= mix(mix(key ^ 0xd1b54a32d192ed03) + v * 0xff51afd7ed558ccd)
   with mix the finalizer of splitmix64. XOR is exact, associative and commutative, so the lanes of the domain are the
   XOR of the lanes of the blocks of any decomposition (MPI_BXOR over the ranks), independent of the order of the
   nodes. Unsigned 64-bit arithmetic only, whose wrap-around C defines (signed integer overflow is not defined in C
   or in Fortran), so every compiler gives the same lanes. abc_field_module.f90 folds the two lanes to 52 bits.

   A fingerprint is not free of collisions: two different fields have the same 52-bit value with a probability of
   about 2**-52 for differences that are not chosen to collide. The function is built in every configuration (like
   get_mem.c); only MULTIHIT builds call it. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline uint64_t lbfast_abc_mix(uint64_t z) {
  z ^= z >> 30;
  z *= 0xbf58476d1ce4e5b9ULL;
  z ^= z >> 27;
  z *= 0x94d049bb133111ebULL;
  z ^= z >> 31;
  return z;
}

/* a: the block in Fortran order (x fastest), nx x ny x nz values of elem bytes (8 or 4); (ox, oy, oz) the 0-based
   global indices of its first node; acc: the two lanes, updated */
void lbfast_abc_fp_block(const void *a, int elem, int comp, int nx, int ny, int nz, int ox, int oy, int oz, int lx,
                         int ly, uint64_t acc[2]) {
  const unsigned char *b = (const unsigned char *)a;
  uint64_t l0 = acc[0], l1 = acc[1];
  for (int k = 0; k < nz; k++)
    for (int j = 0; j < ny; j++)
      for (int i = 0; i < nx; i++) {
        size_t loc = ((size_t)k * (size_t)ny + (size_t)j) * (size_t)nx + (size_t)i;
        uint64_t key = ((((uint64_t)(oz + k) * (uint64_t)ly + (uint64_t)(oy + j)) * (uint64_t)lx + (uint64_t)(ox + i))
                        << 2) + (uint64_t)comp;
        uint64_t v;
        if (elem == 8) {
          memcpy(&v, b + 8 * loc, 8);
        } else {
          uint32_t w;
          memcpy(&w, b + 4 * loc, 4);
          v = w;
        }
        l0 ^= lbfast_abc_mix(lbfast_abc_mix(key + 0x9e3779b97f4a7c15ULL) ^ v);
        l1 ^= lbfast_abc_mix(lbfast_abc_mix(key ^ 0xd1b54a32d192ed03ULL) + v * 0xff51afd7ed558ccdULL);
      }
  acc[0] = l0;
  acc[1] = l1;
}
