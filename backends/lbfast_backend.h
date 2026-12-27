/* backends/lbfast_backend.h: C interface between the Fortran host code of LBFAST and its C++ GPU
   backends (docs/CUDA_CPP_BACKEND.md).

   The Fortran host keeps the time loop, the decomposition, the MPI communication, the host arrays
   of the fields and the input and output; a backend provides the GPU work behind the functions
   below, which Fortran calls through ISO_C_BINDING interfaces with bind(C)
   (backend_interface_module.f90): a context that owns the device fields
   (backends/cuda/lbfast_fields_cuda.cu), the fused kernel (backends/cuda/lbfast_fused_cuda.cu), the
   output arrays and the buffers and kernels of the halo exchange of the moments
   (backends/cuda/lbfast_halo_cuda.cu). Only the CUDA backend exists so far; nothing in this header
   is specific to CUDA.

   Conventions:
   - every function returns 0 on success, or a nonzero status of the GPU runtime (for CUDA a
     cudaError_t), which the caller reports;
   - the fields keep the Fortran layout and storage precision of their host arrays:
     hfields(TILE_DIMx,TILE_DIMy,TILE_DIMz,10,nblocks),
     forces(TILE_DIMx,TILE_DIMy,TILE_DIMz,3,nblocks) and
     isfluid(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) (int8). Since phase 3 the Fortran
     code names them by identifier in a context ("Context and device fields" below); the functions
     that take device addresses (the launcher, the probes, the halo functions without _field)
     serve the context, the probes and the unit tests;
   - the tile of the subdomain node (i,j,k), 0 <= i <= nx+1, is the array block
     myblock = (xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxblock*nyblock+1 with
     xblock = (i+2*TILE_DIMx-1)/TILE_DIMx, at the local index ii = i-xblock*TILE_DIMx+2*TILE_DIMx,
     and likewise along y and z (vars_module.f90);
   - stream is the stream on which the kernels are launched (as an integer: for CUDA a
     cudaStream_t), the stream of the context for the functions of a context; the launch functions
     do not synchronize, the functions of a context return when their work is complete.

   The real kind of the arithmetic and of the storage is single precision: the backend refuses
   other builds (backends/lbfast_backend_check.h). */
#ifndef LBFAST_BACKEND_H
#define LBFAST_BACKEND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Version of the GPU runtime the backend was compiled against and of the runtime linked into the
   executable (for CUDA: CUDART_VERSION and cudaRuntimeGetVersion). */
int lbfast_backend_versions(int *compiled_version, int *runtime_version);

/* Text of a status returned by a function of this interface: the message of the GPU runtime,
   followed by the detail recorded by the backend for its last failure, if any (for instance the
   check of a halo descriptor that failed). Written into text[0..length-1], blank-padded, without
   a terminating zero (a Fortran character variable). */
int lbfast_backend_status_text(int status, char *text, int length);

/* ------------------------------------------------------------------------------------------------
   Devices (docs/CUDA_CPP_BACKEND.md, "Devices"), independent of any context.

   The Fortran code keeps the policy that assigns a GPU to each MPI rank (mpi_module.f90,
   start_mpi: device mod(node_rank, ndev)) and asks the backend to count, select and describe the
   devices. Devices are numbered 0..count-1 among those visible to the process (for CUDA after
   CUDA_VISIBLE_DEVICES); uuid and the PCI address identify the physical GPU.

   GPU contexts. lbfast_device_count, lbfast_device_query and lbfast_device_driver_mapped create no
   GPU context; lbfast_device_select makes a device current and creates its context (for CUDA the
   primary context: cudaSetDevice initializes it since CUDA 12.0). lbfast_device_current and
   lbfast_device_memory need that selection and refuse before it, so that no query can create a
   context on another device (the current device of a runtime is 0 until a device is selected).
   Once a device is selected, lbfast_ctx_create refuses any other device. lbfast_device_contexts
   reports which devices have an active context in the process, without creating one.

   Errors: as the other functions; a device outside 0..count-1, a null pointer or a structure of
   another size are refused with a message, and no pending error of the GPU runtime is left. */

#define LBFAST_DEVICE_NAME_LEN 256
#define LBFAST_DEVICE_UUID_LEN 48
#define LBFAST_DEVICE_VENDOR_LEN 32

typedef struct {
  int struct_bytes;                   /* sizeof(lbfast_device_info) as the caller sees it */
  int device;                         /* ordinal among the visible devices */
  int pci_domain, pci_bus, pci_device;
  int cc_major, cc_minor;             /* compute capability */
  int multiprocessors, warp_size, max_threads_per_block, regs_per_block;
  int max_threads_dim[3], max_grid_size[3];
  int clock_khz, l2_cache_bytes, max_threads_per_multiprocessor;
  int ecc, unified_addressing, integrated, can_map_host, concurrent_copy; /* 0 or 1 */
  int driver_version, runtime_version; /* for CUDA: cudaDriverGetVersion, cudaRuntimeGetVersion */
  int reserved;                       /* 0; keeps the 64-bit members aligned */
  int64_t total_memory, shared_per_block, shared_per_block_optin, const_memory, texture_alignment;
  char name[LBFAST_DEVICE_NAME_LEN];     /* zero-terminated */
  char uuid[LBFAST_DEVICE_UUID_LEN];     /* zero-terminated, the text form of nvidia-smi: GPU-xxxxxxxx-... */
  char vendor[LBFAST_DEVICE_VENDOR_LEN]; /* zero-terminated */
} lbfast_device_info;

/* Number of visible devices; no device is a success with *count = 0. Creates no context. */
int lbfast_device_count(int *count);

/* Makes device current (and creates its context) and records it as the selected device. */
int lbfast_device_select(int device);

/* The current device, which must be the selected one; refused before lbfast_device_select. */
int lbfast_device_current(int *device);

/* Description of a device (info->struct_bytes set by the caller). Creates no context. */
int lbfast_device_query(int device, lbfast_device_info *info);

/* Free and total memory of the selected device; refused before lbfast_device_select. */
int lbfast_device_memory(int64_t *free_bytes, int64_t *total_bytes);

/* Diagnostics of the binding. active[d] = 1 if device d (d < n) has an active context in the process
   (for CUDA its primary context), 0 otherwise; creates no context. */
int lbfast_device_contexts(int n, int *active);

/* *mapped = 1 if the GPU driver library (for CUDA libcuda.so) is already mapped in the process, 0
   otherwise; calls nothing of the GPU runtime, so it can tell whether another library (MPI) loaded
   the driver before the backend did. */
int lbfast_device_driver_mapped(int *mapped);

/* Compute geometries of the fused kernel (EXPERIMENTAL): the variant codes of lbfast_fused_lb_setup. Both
   keep the 8 x 8 x 8 storage tiles and the layout of every field; they differ in the nodes a block computes.
   LBFAST_FUSED_S: one block per storage tile (the kernel of CUDA Fortran), 512 threads, the ten coefficients
   of 10 x 10 x 10 nodes in shared memory. LBFAST_FUSED_TP: the compute tile 8 x 8 x 4, half a storage tile,
   the two halves consecutive in the block order (blockIdx.x), 256 threads, 10 x 10 x 6 nodes. */
#define LBFAST_FUSED_S 0
#define LBFAST_FUSED_TP 1
/* High order (HIGHORDER, D3Q27; EXPERIMENTAL, branch cpp-highorder): LBFAST_FUSED_S and LBFAST_FUSED_TP keep every
   slot of the high-order kernel resident (19 coefficients per node, the layout of CUDA Fortran);
   LBFAST_FUSED_S_GROUPED and LBFAST_FUSED_TP_GROUPED use a buffer of ten slots, the nine values of the high-order
   coefficients of a node in registers and the seventeen coefficients of orders three to six gathered in two groups.
   The grouped codes are invalid in a build of the second-order kernel. */
#define LBFAST_FUSED_S_GROUPED 2
#define LBFAST_FUSED_TP_GROUPED 3

/* The default variant of this build: LBFAST_FUSED_S in single precision; with 8-byte arithmetic
   LBFAST_FUSED_S on NVIDIA and LBFAST_FUSED_TP on AMD. High order: LBFAST_FUSED_S on NVIDIA and
   LBFAST_FUSED_TP_GROUPED on AMD, in every precision. The host may choose another one. */
int lbfast_fused_lb_default_variant(int *variant);

/* Compute extent along z (8 or 4), threads per block and dynamic shared memory in bytes of a variant: the
   ten post-collision coefficients of the compute tile and its halo in the arithmetic type,
   10 x 10 x 10 x (compute_tz + 2) x real_bytes (high order: 19 slots instead of 10 with every slot resident, 10
   with the grouped buffer). The host checks its own value against it. Invalid value for an unknown code. */
int lbfast_fused_lb_geometry(int variant, int *compute_tz, int *threads, int *nbytes_shared);

/* The largest dynamic shared memory per block of the current device (CUDA: the opt-in limit; HIP on AMD:
   the LDS of a workgroup), so that the host can refuse a variant that does not fit with a message of its own. */
int lbfast_fused_lb_device_shared_limit(int *nbytes);

/* Once, before the first launch: selects the variant of the following launches, allows its nbytes_shared
   bytes (the value of lbfast_fused_lb_geometry) of dynamic shared memory per block and prefers the largest
   shared-memory carveout (as fused_LB_cuda does for the CUDA Fortran kernel). Fails when the GPU cannot
   provide the memory. */
int lbfast_fused_lb_setup(int variant, int nbytes_shared);

/* Version of this C interface: the host checks it with lbfast_backend_precision and passes it in the
   descriptors (lbfast_ctx_desc.abi_version). Version 2 (2026-12): scalars of the step and of the outputs as
   double, fields and probe values as untyped pointers with their element size, the kinds of the backend
   queried at run time, the shared memory of the fused kernel given by the backend for the compute geometry
   chosen by the host (variants S and Tp, lbfast_fused_lb_geometry; in a HIGHORDER build, EXPERIMENTAL, also the
   grouped codes LBFAST_FUSED_S_GROUPED and LBFAST_FUSED_TP_GROUPED, the version unchanged). */
#define LBFAST_ABI_VERSION 2

/* The kinds of the build (backends/common/lbfast_precision.h): bytes of a real of the arithmetic and of a
   stored real, and LBFAST_ABI_VERSION. The host compares them with its own kinds (db, strdb) at start-up. */
int lbfast_backend_precision(int *real_bytes, int *store_bytes, int *abi_version);

/* Launches the fused collide-and-stream kernel (fused_LB_kernel of lb_cuda_fused_module.f90, D3Q15, D3Q19
   or D3Q27 as LATTICE selects, FUSED_MOMENTS; in a HIGHORDER build, EXPERIMENTAL, fused_LB_kernel_h) on the grid
   (gridx,gridy,gridz) of blocks (blockx,blocky,blockz), with the variant chosen by lbfast_fused_lb_setup,
   which must be one block of TILE_DIMx x TILE_DIMy x compute_tz threads per compute tile, the
   TILE_DIMz / compute_tz compute tiles of an interior storage tile consecutive in x (gridx =
   (TILE_DIMz / compute_tz) nx / TILE_DIMx): reads hfields_in (halo included), isfluid and, at the nodes that are not fluid,
   forces, and writes the interior of hfields_out. Returns the launch status (cudaGetLastError). */
/* The fields are device addresses of elements of elem_bytes bytes, which must be the size of the storage
   type of the build; omega, fx, fy, fz are converted to the arithmetic type (exactly when it is double, and
   restoring the original value when the caller widened a float). */
int lbfast_fused_lb_launch(const int8_t *isfluid, const void *hfields_in, void *hfields_out,
                           const void *forces, int elem_bytes, double omega, double fx, double fy, double fz,
                           int nx, int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                           int gridx, int gridy, int gridz, int blockx, int blocky, int blockz,
                           int nbytes_shared, intptr_t stream);

/* Addresses received by the last lbfast_fused_lb_launch, in the order isfluid, hfields_in,
   hfields_out, forces (0 before the first launch). */
int lbfast_fused_lb_last_pointers(intptr_t addresses[4]);

/* omega, fx, fy, fz received by the last lbfast_fused_lb_launch, as the kernel received them (in the
   arithmetic type), widened exactly to double (0 before the first launch): the interface probe prints
   their bits. */
int lbfast_fused_lb_last_scalars(double scalars[4]);

/* Interoperability checks (the probe of lb_cuda_driver_module.f90). */

/* Address value, memory type (CUDA: cudaMemoryType, 2 = device) and device ordinal of a pointer
   received from Fortran. */
int lbfast_backend_pointer_info(const void *pointer, intptr_t *address, int *memory_type,
                                int *device);

/* For npos positions pos[4*n..4*n+3] = (i,j,k,f), node (i,j,k) of the subdomain (halo included)
   and component f of a tiled field of nfields components: reads, on the GPU and with the index
   functions of the fused kernel, field(ii,jj,kk,f,myblock) into values[n] and isfluid(i,j,k) into
   isfluid_values[n]. pos, values and isfluid_values are host arrays. */
int lbfast_backend_probe_read(const void *field, int elem_bytes, int nfields, const int8_t *isfluid,
                              int nx, int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                              int npos, const int *pos, void *values, int8_t *isfluid_values,
                              intptr_t stream);

/* Writes, on the GPU at the positions pos (as in lbfast_backend_probe_read), values[n] into
   field(ii,jj,kk,f,myblock) when what is 1, or isfluid_values[n] into isfluid(i,j,k) when what is
   2, and waits for the writes to complete. values and isfluid_values are host arrays. */
int lbfast_backend_probe_write(int what, void *field, int elem_bytes, int nfields, int8_t *isfluid,
                               int nx, int ny, int nz, int nbuff, int nxblock, int nyblock, int nzblock,
                               int npos, const int *pos, const void *values,
                               const int8_t *isfluid_values, intptr_t stream);

/* ------------------------------------------------------------------------------------------------
   Halo exchange of a tiled field set (docs/CUDA_CPP_BACKEND.md, "Halo exchange of the moments").

   Division of the work. Fortran (mpi_module.f90, backend_halo_module.f90) keeps the decomposition,
   the neighbour ranks, the direction tables, the MPI datatypes, tags and requests and every MPI
   call. The backend owns the send and receive buffers and does all the GPU work: packing the send
   regions into the send buffer, unpacking the receive buffer into the halo, and the periodic copies
   of the directions whose partner is the rank itself.

   Directions l = 1..26 are those of mpi_module.f90 (exmpi, eympi, ezmpi: 6 faces, 12 edges, 8
   corners). Along l a rank sends the interior layer on its +e_l side and receives into the first
   halo layer on its -e_l side; boxes are imin,imax,jmin,jmax,kmin,kmax in local node indices
   (interior 1..n, halo 0 and n+1). The segment of direction l in a buffer holds the nodes of its
   box with i fastest, then j, then k, then the component: element
   offset + (i-imin) + (j-jmin)*m1 + (k-kmin)*m1*m2 + c*m1*m2*m3, c = 0..ncomp-1, which is the
   layout of the OpenACC buffers of mpi_module.f90 (b_send_buffmpi, b_recv_buffmpi), so the MPI
   datatypes do not change.

   Lifetime and validity. lbfast_halo_create allocates the buffers once; they are never moved or
   resized, so the addresses given by lbfast_halo_segment stay valid until lbfast_halo_destroy,
   which may be called only when no MPI request on them is pending. A failed lbfast_halo_create
   leaves no allocation behind (the handle stays 0); every other function refuses a null handle,
   and lbfast_halo_destroy of a null handle does nothing. A buffer of location 1 is device memory
   of the GPU desc->device and needs a GPU-aware MPI library; location 2 would be host memory
   staged by the backend (not used by the CUDA backend).

   Stream and completion. All the GPU work of a handle runs on the stream given at creation, in
   the order of the calls. lbfast_halo_pack, lbfast_halo_periodic and lbfast_halo_unpack enqueue
   work and return; lbfast_halo_send_ready and lbfast_halo_synchronize block the caller until it is
   complete. The backend orders its work only within that stream: it does not wait for any other
   stream or OpenACC queue, nothing else waits for it, and nothing relies on the implicit
   synchronization of a legacy default stream (a non-blocking stream works the same). The caller
   therefore guarantees, by waiting on the host:
   - before lbfast_halo_pack, lbfast_halo_periodic or lbfast_halo_unpack, that all the work that
     writes the field (any CUDA stream, OpenACC queue or other runtime) is complete;
   - from such a call until lbfast_halo_synchronize (lbfast_halo_send_ready after a packing) has
     returned, that no other work reads or writes the field or the buffers: the halo written by
     the periodic copies and by the unpacking is read only after lbfast_halo_synchronize.
   MPI does not see streams: the send buffer may be passed to MPI_Isend only after
   lbfast_halo_send_ready; the receive buffer may be unpacked only after MPI_Waitall has completed
   its requests; it may be posted again to MPI_Irecv, and the send buffer packed again, only after
   the previous unpack (respectively MPI_Waitall on the sends) has completed.

   Checks. lbfast_halo_create refuses a descriptor whose size differs from this structure, whose
   boxes are not the interior layer (send) and the first halo layer (receive, periodic copy) of
   their direction, whose segments overlap or exceed their buffer, or that leaves a direction
   neither exchanged nor copied (fully periodic domain); the failure text is given by
   lbfast_backend_status_text. The field address is checked at its first use to be device memory
   of desc->device; a handle accepts at most two field addresses (the two buffers of the double
   buffering). */

#define LBFAST_HALO_NDIR 26

typedef struct {
  int64_t send_offset[LBFAST_HALO_NDIR];  /* first element of segment l-1, -1 without send */
  int64_t recv_offset[LBFAST_HALO_NDIR];  /* first element of segment l-1, -1 without recv */
  int64_t send_count, recv_count;         /* elements of the two buffers */
  int struct_bytes;                       /* sizeof(lbfast_halo_desc) as the caller sees it */
  int nx, ny, nz;                         /* interior nodes of the subdomain */
  int nxblock, nyblock, nzblock;          /* tiles along x, y, z, the two halo tiles included */
  int ncomp;                              /* components per node */
  int elem_bytes;                         /* bytes per component (storage precision) */
  int device;                             /* GPU ordinal used by the rank */
  int send[LBFAST_HALO_NDIR];             /* 1: MPI message sent along l */
  int recv[LBFAST_HALO_NDIR];             /* 1: MPI message received along l */
  int periodic[LBFAST_HALO_NDIR];         /* 1: periodic copy on this rank along l */
  int wrap[LBFAST_HALO_NDIR][3];          /* periodic copy: 1 for the axes to wrap */
  int send_box[LBFAST_HALO_NDIR][6];      /* imin,imax,jmin,jmax,kmin,kmax of the send region */
  int recv_box[LBFAST_HALO_NDIR][6];      /* same, receive or periodic-copy region */
} lbfast_halo_desc;

/* Creates the exchange of desc (checked, see above) and allocates its buffers, zeroed; the
   descriptor is copied, so the caller may discard it. stream: as for the launch functions.
   *handle identifies the exchange; on failure it is 0 and nothing stays allocated. */
int lbfast_halo_create(const lbfast_halo_desc *desc, intptr_t stream, intptr_t *handle);

/* Memory MPI reads and writes: 1 = device memory, 2 = host memory staged by the backend. */
int lbfast_halo_buffer_location(intptr_t handle, int *location);

/* Address and number of elements of segment l (1..26) of the send (which = 0) or receive (1)
   buffer; a null address and count 0 for a direction without message. */
int lbfast_halo_segment(intptr_t handle, int which, int l, void **address, int64_t *count);

/* Enqueues the packing of every send direction, reading the interior of field. */
int lbfast_halo_pack(intptr_t handle, const void *field);

/* Returns when the send buffer is complete; to be called before the first MPI_Isend. */
int lbfast_halo_send_ready(intptr_t handle);

/* Enqueues the periodic copies (interior -> first halo layer of the same field). */
int lbfast_halo_periodic(intptr_t handle, void *field);

/* Enqueues the unpacking of every receive direction into the first halo layer of field; to be
   called after MPI_Waitall. */
int lbfast_halo_unpack(intptr_t handle, void *field);

/* Returns when all the work enqueued on the handle is complete. */
int lbfast_halo_synchronize(intptr_t handle);

/* Waits for the work of the handle and frees it; no MPI request may be pending on its buffers.
   A null handle does nothing. */
int lbfast_halo_destroy(intptr_t handle);

/* Tests only (the halo probe and the poisoning of backend_halo_module.f90). Regions: 1 the first
   halo layer of field (all 26 directions), 2 the 8 corner nodes of that layer, 3 the halo-tile
   nodes beyond that layer, 4 the receive buffer, 5 the send buffer. lbfast_halo_poison writes the
   bit pattern bits into every component of the region; lbfast_halo_count counts the components
   of the region that hold it. Both wait for completion. Patterns (interface version 2): the bits of
   one element of the storage type, 4 bytes a 32-bit pattern given as a signed or unsigned 32-bit
   value, 8 bytes the 64 bits; any other value is refused (invalid value). */
int lbfast_halo_poison(intptr_t handle, void *field, int region, int64_t bits);
int lbfast_halo_count(intptr_t handle, const void *field, int region, int64_t bits, int64_t *count);

/* ------------------------------------------------------------------------------------------------
   Context and device fields (docs/CUDA_CPP_BACKEND.md, "Device fields").

   A context is the state of the backend on one rank: its GPU, its stream, the geometry of the
   subdomain and the device allocations of the fields, of which it is the only owner. Fortran keeps
   the host arrays (initialization, input and output, restart) and moves data only through the
   transfer functions below, by field identifier; no device address of a field is needed by the
   Fortran code (lbfast_field_device_address exists for the unit tests and the interface probe
   only, and only for backends whose device memory has addresses).

   Field identifiers (the same values as the parameters lbfast_field_* of
   backend_interface_module.f90; lbfast_field_id_table lets the caller compare them). Each device
   field has exactly the bytes and the Fortran element order of its host array:
     1, 2  hfields_flip, hfields_flop: (TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks) storage reals
     3     isfluid: (1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) int8
     4     forces: (TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks) storage reals
     5     rhoprint: (nxskip,nyskip,nzskip) 4-byte reals (only with an output grid)
     6     velprint: (3,nxskip,nyskip,nzskip) 4-byte reals (only with an output grid)
     7, 8, 9  ABCx, ABCy, ABCz: (nx,ny,nz) reals of the arithmetic kind (real_bytes, Fortran db), not tiled, the
           acceleration of the ABC forcing of MULTIHIT (EXPERIMENTAL; allocated only by a MULTIHIT build, uploaded
           once at the setup; added in interface version 2 without a change of version: a host that does not
           allocate them is unaffected)
   The two moment buffers have a fixed identity: their roles of input and output alternate with
   the time step, the buffers are never swapped.

   Transfers copy a whole field between the device and a host array of the same size; each is
   counted per field, per direction and per kind (0 productive: setup, restart, output; 1
   diagnostic: probes and tests). Every function returns when its work is complete; the ordering
   with other streams or OpenACC queues is the caller's (as for the halo exchange). Errors: as the
   functions above; a null context, an unknown field, a field not allocated, or a size or type that
   differs from the field are refused with a message; a failed creation or allocation leaves
   nothing allocated (the handle is 0) and no pending error of the GPU runtime. */

#define LBFAST_FIELD_HFIELDS_FLIP 1
#define LBFAST_FIELD_HFIELDS_FLOP 2
#define LBFAST_FIELD_ISFLUID 3
#define LBFAST_FIELD_FORCES 4
#define LBFAST_FIELD_RHOPRINT 5
#define LBFAST_FIELD_VELPRINT 6
#define LBFAST_FIELD_ABCX 7
#define LBFAST_FIELD_ABCY 8
#define LBFAST_FIELD_ABCZ 9
#define LBFAST_NFIELDS 9

#define LBFAST_TRANSFER_PRODUCTIVE 0
#define LBFAST_TRANSFER_DIAGNOSTIC 1

typedef struct {
  int struct_bytes;                 /* sizeof(lbfast_ctx_desc) as the caller sees it */
  int device;                       /* GPU ordinal of the rank, made current by the creation */
  int nx, ny, nz;                   /* interior nodes of the subdomain */
  int nbuff;                        /* halo layers of isfluid */
  int nxblock, nyblock, nzblock;    /* tiles along x, y, z, the two halo tiles included */
  int nhfields, nforces;            /* components of the moments (10) and of the forces (3) */
  int elem_bytes;                   /* bytes of a stored real (4) */
  int isf_bytes;                    /* bytes of an isfluid flag (1) */
  int print_bytes;                  /* bytes of an output real (4) */
  int nxskip, nyskip, nzskip;       /* output grid (0 without output) */
  int stepskip;                     /* output sampling step (node i*stepskip) */
  int stream_mode;                  /* 0: the stream given below; 1: a stream the context creates */
  int abi_version;                  /* LBFAST_ABI_VERSION as the caller was built (version 2 and later) */
  int real_bytes;                   /* bytes of a real of the arithmetic of the caller (db) */
  int host_elem_bytes;              /* bytes of a stored real in the host arrays (equal to elem_bytes so far) */
  intptr_t stream;                  /* stream_mode 0: the caller's stream (as for the launches) */
} lbfast_ctx_desc;

/* Creates a context (desc checked against the build and against itself, the GPU desc->device made
   current; refused if lbfast_device_select selected another GPU); *ctx is 0 on failure. */
int lbfast_ctx_create(const lbfast_ctx_desc *desc, intptr_t *ctx);

/* Waits for the work of the context and frees every field, the context and its own stream;
   refused while a halo exchange created from the context exists. A null context does nothing. */
int lbfast_ctx_destroy(intptr_t ctx);

/* Waits for the stream of the context, or for the whole device when device_wide is nonzero. */
int lbfast_ctx_synchronize(intptr_t ctx, int device_wide);

/* The stream of the context (an integer, as the stream arguments above). */
int lbfast_ctx_stream(intptr_t ctx, intptr_t *stream);

/* Device memory: bytes of the fields of the context, free and total memory of the GPU. */
int lbfast_ctx_memory(intptr_t ctx, int64_t *field_bytes, int64_t *free_bytes, int64_t *total_bytes);

/* The identifiers of the fields in the order of the list above (n entries, n <= LBFAST_NFIELDS). */
int lbfast_field_id_table(int n, int *ids);

/* Allocates a field. fill: 0 no initialization (an upload follows), 1 zero, 2 every element set
   to the bit pattern bits of its width (its low byte for isfluid; 4-byte elements: a 32-bit pattern
   given as a signed or unsigned 32-bit value; 8-byte elements: the 64 bits; other values refused). */
int lbfast_field_alloc(intptr_t ctx, int field, int fill, int64_t bits);

/* Frees a field (waits for the work of the context first). */
int lbfast_field_free(intptr_t ctx, int field);

/* Bytes and element size of a field, and the memory type (CUDA: cudaMemoryType, 2 = device) and
   device of its allocation. */
int lbfast_field_info(intptr_t ctx, int field, int64_t *bytes, int *elem_bytes, int *memory_type,
                      int *device);

/* Whole-field transfers; bytes and elem_bytes must be those of the field; kind is
   LBFAST_TRANSFER_PRODUCTIVE or LBFAST_TRANSFER_DIAGNOSTIC. */
int lbfast_field_upload(intptr_t ctx, int field, const void *host, int64_t bytes, int elem_bytes,
                        int kind);
int lbfast_field_download(intptr_t ctx, int field, void *host, int64_t bytes, int elem_bytes,
                          int kind);

/* Transfers of a field of the given kind so far: counts[0] uploads, counts[1] bytes uploaded,
   counts[2] downloads, counts[3] bytes downloaded. */
int lbfast_field_transfers(intptr_t ctx, int field, int kind, int64_t counts[4]);

/* Device address of a field: the unit tests and the interface probe of lb_cuda_driver_module.f90
   only (the probe checks that the fused kernel receives the fields of the context). */
int lbfast_field_device_address(intptr_t ctx, int field, void **address);

/* One step of the fused kernel (lbfast_fused_lb_launch, unchanged) on the fields of the context:
   reads field_in (LBFAST_FIELD_HFIELDS_FLIP or _FLOP, halo included), isfluid and, at the nodes
   that are not fluid, forces; writes the interior of field_out, the other buffer; one block per
   interior tile, on the stream of the context. Waits for the whole device before and after the
   launch, as fused_LB_cuda does around the CUDA Fortran kernel, and returns the status of the
   launch or of a synchronization. The shared-memory setup (lbfast_fused_lb_setup) comes first. */
int lbfast_fused_lb_step(intptr_t ctx, int field_in, int field_out, double omega, double fx, double fy,
                         double fz);

/* The moment kernel (moments_LB_kernel of lb_cuda_moments_module.f90; EXPERIMENTAL: one component without
   FUSED_MOMENTS, that is MULTIHIT, backends/cuda/lbfast_moments_cuda.cu) on the fields of the context: at every fluid
   node of the tiles of range, the half-force update of the velocity and of the second-order moments of field_in
   (LBFAST_FIELD_HFIELDS_FLIP or _FLOP) in place, components 2-10, and the force stored in forces (the body force fx,
   fy, fz plus, with MULTIHIT, the ABC acceleration of the fields ABCx, ABCy, ABCz); field_old is the other buffer
   (read by the two-component branches only, not ported). Ranges: LBFAST_MOMENTS_ALL every interior tile
   (moments_LB_cuda); LBFAST_MOMENTS_INT the tiles that do not touch the subdomain boundary (moments_LB_cuda_int);
   LBFAST_MOMENTS_EXT the six faces (moments_LB_cuda_ext), with the guards of setup_cuda, so that INT and EXT
   partition the interior tiles exactly, every tile once. Waits for the whole device before the launches and after
   them, as the wrappers of CUDA Fortran, on the stream of the context; fx, fy, fz are converted to the arithmetic type
   (exactly when it is double, restoring the original value when the caller widened a float). The nodes that are not
   fluid keep their moments and forces. In a FUSED_MOMENTS build (the fused kernel updates the moments) the moment
   kernel is not compiled and the function returns gpuErrorNotPermitted (800 in both runtimes) without launching
   anything or touching a field. */
#define LBFAST_MOMENTS_ALL 0
#define LBFAST_MOMENTS_INT 1
#define LBFAST_MOMENTS_EXT 2
int lbfast_moments_lb_step(intptr_t ctx, int field_old, int field_in, int range, double fx, double fy, double fz);

/* Tests only: the launches of the ranges for nxb x nyb x nzb interior tiles (with the two halo tiles of each axis,
   (nxb+2)(nyb+2)(nzb+2) storage tiles) count, per storage tile, the blocks that update it: counts[t] for
   LBFAST_MOMENTS_ALL, counts[nblocks + t] for LBFAST_MOMENTS_INT and LBFAST_MOMENTS_EXT together, t = x + y*nxblock
   + z*nxblock*nyblock with x, y, z from 0 (0 and n+1 the halo tiles). counts: a host array of 2*nblocks values. */
int lbfast_moments_range_test(int nxb, int nyb, int nzb, unsigned int *counts);

/* The output arrays from a buffer of the moments (copy_print of print_module.f90 for the
   one-component flows of FUSED_MOMENTS): on the GPU, rhoprint(i,j,k) and velprint(1:3,i,j,k) of the
   output grid from field (LBFAST_FIELD_HFIELDS_FLIP or _FLOP) and isfluid, with the velocity
   after the moment update at the fluid nodes when moment_update is nonzero (u + 0.5*fx, each
   operation rounded), into the output fields of the context; then both are downloaded into the
   host arrays rhoprint and velprint (rho_bytes and vel_bytes: their sizes, those of the fields),
   as productive transfers. */
int lbfast_print_moments(intptr_t ctx, int field, int moment_update, double fx, double fy, double fz,
                         void *rhoprint, int64_t rho_bytes, void *velprint, int64_t vel_bytes);

/* A halo exchange created from a context: its stream and GPU are those of the context, with which it registers
   (the context cannot be destroyed before it). The functions with the suffix _field take the identifier of a tiled
   field of the context instead of a device address: a buffer of the moments (LBFAST_FIELD_HFIELDS_FLIP or _FLOP), or
   LBFAST_FIELD_FORCES (the exchange of the forces written by the moment kernel, MULTIHIT, EXPERIMENTAL); the field
   must have the components of the descriptor (ncomp: 10 for the moments, 3 for forces), so one exchange serves one
   field set, and the two exchanges of a context may be pending at the same time (their buffers and requests are
   their own). For the buffer regions (4, 5) of the test functions the field is ignored. The other functions of the
   exchange are unchanged. */
int lbfast_halo_create_in(intptr_t ctx, const lbfast_halo_desc *desc, intptr_t *handle);
int lbfast_halo_pack_field(intptr_t handle, int field);
int lbfast_halo_periodic_field(intptr_t handle, int field);
int lbfast_halo_unpack_field(intptr_t handle, int field);
int lbfast_halo_poison_field(intptr_t handle, int field, int region, int64_t bits);
int lbfast_halo_count_field(intptr_t handle, int field, int region, int64_t bits, int64_t *count);

/* Tests only. lbfast_field_fill sets every element of a field to the pattern bits;
   lbfast_field_count counts the elements that hold it. lbfast_field_check_codes recomputes on the
   GPU, from the Fortran indices of every element, the code that the layout probe of
   backend_fields_module.f90 writes through those indices, and counts the elements that differ.
   Codes (64-bit integer arithmetic, m(x) = x modulo 2**23; a 32-bit pattern, a finite float):
     fields 1, 2, 4, element (ii,jj,kk,c,b): (64+field)*2**23 + m(ii + 37*jj + 1369*kk + 50653*c
       + 1874161*b), and with 8-byte storage that 32-bit code C in both halves of the element,
       C*2**32 + C (a normal binary64 number);
     field 3, element (i,j,k): mod(i+nbuff + 3*(j+nbuff) + 7*(k+nbuff), 200) - 100 (int8);
     field 5, element (i,j,k): 69*2**23 + m(i + 37*j + 1369*k);
     field 6, element (c,i,j,k): 70*2**23 + m(c + 37*i + 1369*j + 50653*k);
     fields 7, 8, 9, element (i,j,k): (64+field)*2**23 + m(i + 37*j + 1369*k), and with 8-byte reals that 32-bit
       code C in both halves, C*2**32 + C. */
int lbfast_field_fill(intptr_t ctx, int field, int64_t bits);
/* lbfast_backend_probe_read and lbfast_backend_probe_write on the fields of the context: field is
   a buffer of the moments or forces; isfluid is that of the context (what = 2 writes it); values are
   elements of value_bytes bytes, the storage size of the context (elem_bytes). */
int lbfast_field_probe_read(intptr_t ctx, int field, int npos, const int *pos, void *values,
                            int value_bytes, int8_t *isfluid_values);
int lbfast_field_probe_write(intptr_t ctx, int what, int field, int npos, const int *pos,
                             const void *values, int value_bytes, const int8_t *isfluid_values);
int lbfast_field_count(intptr_t ctx, int field, int64_t bits, int64_t *count);
int lbfast_field_check_codes(intptr_t ctx, int field, int64_t *mismatches);

#ifdef __cplusplus
}
#endif

#endif
