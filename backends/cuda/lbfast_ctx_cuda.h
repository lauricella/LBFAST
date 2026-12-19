/* backends/cuda/lbfast_ctx_cuda.h: functions shared by the sources of the CUDA backend, not part of
   the C interface of backends/lbfast_backend.h (the Fortran code does not call them).

   - lbfast_backend_set_detail: records the detail of the last failure, which
     lbfast_backend_status_text appends to the text of a status (lbfast_halo_cuda.cu holds it).
   - lbfast_ctx_attach: a halo exchange created from a context registers itself (delta +1) and
     deregisters at its destruction (-1); lbfast_ctx_destroy refuses while any is registered, so
     the context always outlives the exchanges that use its stream and fields.
   - lbfast_device_selected: the device selected through lbfast_device_select, or -1 before any
     selection (lbfast_device_cuda.cu holds it); lbfast_ctx_create refuses another device.
   - lbfast_fused_lb_selected_shape: the compute extent along z (8: S, 4: Tp) and the dynamic shared
     memory of the fused kernel chosen by lbfast_fused_lb_setup, the size of its buffer of
     post-collision coefficients in the arithmetic kind (lbfast_fused_cuda.cu holds it; status
     nonzero and zeros before the setup): the step of the context launches with them, so that the
     size is computed in one place, with the type of the buffer, and not again with the storage
     type.
   - lbfast_ctx_field_ncomp: the components per node of a tiled field of the context (the moments: nhfields; forces:
     nforces), so that a halo exchange created from the context checks that a field it is given has the components of
     its descriptor (lbfast_fields_cuda.cu holds it). */
#ifndef LBFAST_CTX_CUDA_H
#define LBFAST_CTX_CUDA_H

#include <stdint.h>
#include "backends/lbfast_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

void lbfast_backend_set_detail(const char *text);
int lbfast_ctx_attach(intptr_t ctx, int delta);
int lbfast_device_selected(void);
int lbfast_fused_lb_selected_shape(int *compute_tz, int *nbytes);
int lbfast_ctx_field_ncomp(intptr_t ctx, int field, int *ncomp);
/* a copy of the descriptor of a context (its geometry), for the launches of the moment kernel */
int lbfast_ctx_geometry(intptr_t ctx, lbfast_ctx_desc *desc);

#ifdef __cplusplus
}
#endif

#endif
