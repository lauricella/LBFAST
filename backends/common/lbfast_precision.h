/* backends/common/lbfast_precision.h: the kinds of the C++ backends in one place (vars_module.f90: db and strdb).

   lbfast_real_t is the arithmetic type (PRC: 4 float, 8 double), lbfast_store_t the storage type of the device
   fields of the moments and forces and of their halo buffers (strdb: STRPRC with MIXEDPRC, otherwise PRC).
   LBFAST_REAL_BYTES and LBFAST_STORE_BYTES are their sizes; LBFAST_ABI_VERSION (backends/lbfast_backend.h) the
   version of the C interface. The scope of the backends is still single precision (lbfast_backend_check.h
   refuses PRC 8 and MIXEDPRC): this header only gives every source the same definitions, so that the kinds the
   host and the backend use can be compared at run time (lbfast_backend_precision). Binary16 storage (STRPRC 2)
   has no C++ type here yet. */
#ifndef LBFAST_PRECISION_H
#define LBFAST_PRECISION_H

#if !defined(PRC) || (PRC != 4 && PRC != 8)
#error "PRC must be 4 (single precision) or 8 (double precision)"
#endif
#if PRC == 4
typedef float lbfast_real_t;
#define LBFAST_REAL_BYTES 4
#else
typedef double lbfast_real_t;
#define LBFAST_REAL_BYTES 8
#endif

#ifdef MIXEDPRC
#if !defined(STRPRC) || (STRPRC != 2 && STRPRC != 4 && STRPRC != 8)
#error "STRPRC must be 2, 4 or 8 when MIXEDPRC is defined"
#endif
#if STRPRC == 2
#error "binary16 storage (MIXEDPRC with STRPRC 2) has no C++ type in the backends yet"
#elif STRPRC == 4
typedef float lbfast_store_t;
#define LBFAST_STORE_BYTES 4
#else
typedef double lbfast_store_t;
#define LBFAST_STORE_BYTES 8
#endif
#else
typedef lbfast_real_t lbfast_store_t;
#define LBFAST_STORE_BYTES LBFAST_REAL_BYTES
#endif

/* The unsigned integer of the width of a stored real: the word through which the diagnostic functions
   (fill, count, poisoning, layout codes) read and write the bit pattern of an element of a field, through an
   explicit cast of the field address, never by converting a value. */
#if LBFAST_STORE_BYTES == 4
typedef unsigned int lbfast_store_bits_t;
#else
typedef unsigned long long lbfast_store_bits_t;
#endif

#endif
