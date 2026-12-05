/* backends/cuda/lbfast_ctx_cuda.h: functions shared by the sources of the CUDA backend, not part of
   the C interface of backends/lbfast_backend.h (the Fortran code does not call them).

   - lbfast_backend_set_detail: records the detail of the last failure, which
     lbfast_backend_status_text appends to the text of a status (lbfast_halo_cuda.cu holds it).
   - lbfast_ctx_attach: a halo exchange created from a context registers itself (delta +1) and
     deregisters at its destruction (-1); lbfast_ctx_destroy refuses while any is registered, so
     the context always outlives the exchanges that use its stream and fields. */
#ifndef LBFAST_CTX_CUDA_H
#define LBFAST_CTX_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void lbfast_backend_set_detail(const char *text);
int lbfast_ctx_attach(intptr_t ctx, int delta);

#ifdef __cplusplus
}
#endif

#endif
