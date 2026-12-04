/* backends/common/lbfast_halo_desc_check.h: host-side check of a halo descriptor
   (lbfast_halo_desc of backends/lbfast_backend.h), shared by the backends. Plain C++ without any
   GPU runtime call; it includes no header: the including file provides <stdint.h>, <stdio.h>
   (snprintf) and backends/lbfast_backend.h. */

/* Unit displacements of the 26 directions (mpi_module.f90: exmpi, eympi, ezmpi; entry 0 unused):
   an independent copy, so that a change of the numbering on either side is detected. */
static const int lbfast_halo_dir[LBFAST_HALO_NDIR + 1][3] = {
    {0, 0, 0},   {1, 0, 0},   {-1, 0, 0},  {0, 1, 0},   {0, -1, 0},  {0, 0, 1},   {0, 0, -1},
    {1, 1, 0},   {-1, -1, 0}, {1, -1, 0},  {-1, 1, 0},  {0, 1, 1},   {0, -1, -1}, {0, 1, -1},
    {0, -1, 1},  {1, 0, 1},   {-1, 0, -1}, {-1, 0, 1},  {1, 0, -1},  {1, 1, 1},   {-1, -1, -1},
    {1, -1, 1},  {-1, 1, -1}, {-1, -1, 1}, {1, 1, -1},  {1, -1, -1}, {-1, 1, 1}};

/* Expected box of direction l (1..26): send = interior layer on the +e side, receive = first halo
   layer on the -e side; along the axes where e = 0 both span 1..n. */
static inline void lbfast_halo_expected_box(int l, int send, const int n[3], int box[6])
{
  for (int a = 0; a < 3; ++a) {
    const int e = lbfast_halo_dir[l][a];
    int lo = 1, hi = n[a];
    if (e == 1) lo = hi = send ? n[a] : 0;
    if (e == -1) lo = hi = send ? 1 : n[a] + 1;
    box[2 * a] = lo;
    box[2 * a + 1] = hi;
  }
}

static inline int64_t lbfast_halo_box_nodes(const int b[6])
{
  return static_cast<int64_t>(b[1] - b[0] + 1) * (b[3] - b[2] + 1) * (b[5] - b[4] + 1);
}

/* Returns true when desc is consistent; otherwise false with the reason in msg. tile[3] are the
   tile sizes and elem_bytes the storage size the backend is built for. */
static bool lbfast_halo_check_desc(const lbfast_halo_desc *d, const int tile[3], int elem_bytes,
                                   char *msg, size_t len)
{
  if (d->struct_bytes != static_cast<int>(sizeof(lbfast_halo_desc))) {
    snprintf(msg, len, "the caller's descriptor has %d bytes, the backend's %d", d->struct_bytes,
             static_cast<int>(sizeof(lbfast_halo_desc)));
    return false;
  }
  if (d->ncomp < 1 || d->elem_bytes != elem_bytes) {
    snprintf(msg, len, "%d components of %d bytes; the backend needs at least one component of %d bytes",
             d->ncomp, d->elem_bytes, elem_bytes);
    return false;
  }
  const int n[3] = {d->nx, d->ny, d->nz};
  const int nb[3] = {d->nxblock, d->nyblock, d->nzblock};
  for (int a = 0; a < 3; ++a) {
    if (n[a] < tile[a] || n[a] % tile[a] != 0 || nb[a] != n[a] / tile[a] + 2) {
      snprintf(msg, len, "axis %d: %d nodes and %d tiles do not match tiles of %d nodes plus two halo tiles",
               a + 1, n[a], nb[a], tile[a]);
      return false;
    }
  }
  if (d->send_count < 0 || d->recv_count < 0) {
    snprintf(msg, len, "negative buffer size");
    return false;
  }
  int64_t send_end = 0, recv_end = 0;
  for (int l = 1; l <= LBFAST_HALO_NDIR; ++l) {
    const int m = l - 1;
    const int s = d->send[m], r = d->recv[m], p = d->periodic[m];
    if ((s != 0 && s != 1) || (r != 0 && r != 1) || (p != 0 && p != 1) || (p && (s || r))) {
      snprintf(msg, len, "direction %d: inconsistent flags send %d, receive %d, periodic copy %d", l, s, r, p);
      return false;
    }
    if (!r && !p) {
      snprintf(msg, len, "direction %d is neither received nor copied periodically: the backend supports "
               "fully periodic domains only", l);
      return false;
    }
    int box[6];
    if (s) {
      lbfast_halo_expected_box(l, 1, n, box);
      for (int q = 0; q < 6; ++q)
        if (d->send_box[m][q] != box[q]) {
          snprintf(msg, len, "direction %d: send box %d..%d,%d..%d,%d..%d is not the interior layer "
                   "%d..%d,%d..%d,%d..%d", l, d->send_box[m][0], d->send_box[m][1], d->send_box[m][2],
                   d->send_box[m][3], d->send_box[m][4], d->send_box[m][5], box[0], box[1], box[2], box[3],
                   box[4], box[5]);
          return false;
        }
      const int64_t cnt = lbfast_halo_box_nodes(box) * d->ncomp;
      if (d->send_offset[m] < send_end || d->send_offset[m] + cnt > d->send_count) {
        snprintf(msg, len, "direction %d: send segment at %lld of %lld elements overlaps another one or "
                 "exceeds the buffer of %lld", l, static_cast<long long>(d->send_offset[m]),
                 static_cast<long long>(cnt), static_cast<long long>(d->send_count));
        return false;
      }
      send_end = d->send_offset[m] + cnt;
    } else if (d->send_offset[m] != -1) {
      snprintf(msg, len, "direction %d: send offset without a send", l);
      return false;
    }
    lbfast_halo_expected_box(l, 0, n, box);
    for (int q = 0; q < 6; ++q)
      if (d->recv_box[m][q] != box[q]) {
        snprintf(msg, len, "direction %d: receive box %d..%d,%d..%d,%d..%d is not the first halo layer "
                 "%d..%d,%d..%d,%d..%d", l, d->recv_box[m][0], d->recv_box[m][1], d->recv_box[m][2],
                 d->recv_box[m][3], d->recv_box[m][4], d->recv_box[m][5], box[0], box[1], box[2], box[3],
                 box[4], box[5]);
        return false;
      }
    if (r) {
      const int64_t cnt = lbfast_halo_box_nodes(box) * d->ncomp;
      if (d->recv_offset[m] < recv_end || d->recv_offset[m] + cnt > d->recv_count) {
        snprintf(msg, len, "direction %d: receive segment at %lld of %lld elements overlaps another one or "
                 "exceeds the buffer of %lld", l, static_cast<long long>(d->recv_offset[m]),
                 static_cast<long long>(cnt), static_cast<long long>(d->recv_count));
        return false;
      }
      recv_end = d->recv_offset[m] + cnt;
    } else if (d->recv_offset[m] != -1) {
      snprintf(msg, len, "direction %d: receive offset without a receive", l);
      return false;
    }
    if (p) {
      for (int a = 0; a < 3; ++a)
        if (d->wrap[m][a] != (lbfast_halo_dir[l][a] != 0 ? 1 : 0)) {
          snprintf(msg, len, "direction %d: periodic copy wraps axis %d: %d, expected %d", l, a + 1,
                   d->wrap[m][a], lbfast_halo_dir[l][a] != 0 ? 1 : 0);
          return false;
        }
    }
  }
  return true;
}
