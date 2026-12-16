! mpi_datatype_probe.F90: the MPI datatypes of the halo exchanges of LBFAST (mpi_module.f90) and the bits they move,
! on the host, between the ranks of a ring (rank r sends to r+1 and receives from r-1). Part of
! tests/run_decomposition_tests.py (category TRANSPORT); built with the MPI Fortran compiler of the solver and run on
! two or more ranks:
!
!   mpif90 -O2 tests/mpi_datatype_probe.F90 -o mpi_datatype_probe.x && mpirun -np 2 ./mpi_datatype_probe.x
!
! Datatypes (as setup_mpi builds them): the storage kinds MPI_Type_contiguous(2, MPI_BYTE) (strdb = 2), MPI_REAL (4)
! and MPI_DOUBLE_PRECISION (8); the isfluid kind MPI_INTEGER1. For each: MPI_Type_size and MPI_Type_get_extent must
! give one element (lower bound 0), as the start-up check of LBFAST requires; then a buffer of bit patterns is sent
! with count n of the type and, as the halo exchanges do, with count 1 of a contiguous type of n elements, and the
! bits received (MPI_Get_count in bytes as well) are compared with the bits sent. Patterns: all 65536 binary16
! patterns; for binary32 and binary64 every exponent (zeros, subnormals, normals, infinities, quiet and signalling
! NaNs) with several mantissas and both signs; all 256 int8 values. The buffers are integer containers: the test is
! on the bits, no value passes through a floating-point register. One line per check:
!   PROBE <type> <layout>: size S extent E lb L; bytes received B of B0; patterns differing D of N: IDENTICAL|DIFFER
! and a last line PROBE RESULT: PASS|FAIL (rank 0, after a reduction over the ranks). MPI_REAL2, an optional datatype
! that LBFAST no longer uses (it had size 0 in Open MPI builds without Fortran REAL*2), is only reported.
program mpi_datatype_probe
   use mpi
   use iso_fortran_env, only: int8, int16, int32, int64
   implicit none
   integer, parameter :: n16 = 65536, n8 = 256
   integer :: ierr, rank, nprocs, dst, src, nbad, nbadall, t2, i, j, k, n32, n64, sz
   integer(kind=MPI_ADDRESS_KIND) :: lb, ext
   integer(int16) :: s16(n16), r16(n16)
   integer(int32), allocatable :: s32(:), r32(:)
   integer(int64), allocatable :: s64(:), r64(:)
   integer(int8) :: s8(n8), r8(n8)
   integer(int32) :: m32(6)
   integer(int64) :: m64(6)

   call MPI_Init(ierr)
   call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
   call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)
   call MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN, ierr)
   dst = mod(rank + 1, nprocs)
   src = mod(rank - 1 + nprocs, nprocs)
   nbad = 0

   ! binary16: every pattern
   do i = 1, n16
      s16(i) = int(i - 1 - merge(65536, 0, i - 1 >= 32768), int16)
   end do
   ! binary32: 256 exponents x 6 mantissas x 2 signs (exponent 0: zeros and subnormals; 255: infinity and NaNs,
   ! quiet and signalling)
   m32 = [0, 1, 2**22, 2**22 + 1, 1, 2**23 - 1]
   m32(5) = 1234567
   n32 = 256*6*2
   allocate (s32(n32), r32(n32))
   k = 0
   do i = 0, 255
      do j = 1, 6
         k = k + 1
         s32(k) = ior(ishft(int(i, int32), 23), m32(j))
         k = k + 1
         s32(k) = ior(s32(k - 1), ishft(1_int32, 31))
      end do
   end do
   ! binary64: 2048 exponents x 6 mantissas x 2 signs
   m64 = [0_int64, 1_int64, ishft(1_int64, 51), ishft(1_int64, 51) + 1_int64, 1234567890123_int64, &
          ishft(1_int64, 52) - 1_int64]
   n64 = 2048*6*2
   allocate (s64(n64), r64(n64))
   k = 0
   do i = 0, 2047
      do j = 1, 6
         k = k + 1
         s64(k) = ior(ishft(int(i, int64), 52), m64(j))
         k = k + 1
         s64(k) = ior(s64(k - 1), ishft(1_int64, 63))
      end do
   end do
   do i = 1, n8
      s8(i) = int(i - 1 - merge(256, 0, i - 1 >= 128), int8)
   end do

   ! the storage type of strdb = 2, as setup_mpi builds it
   call MPI_Type_contiguous(2, MPI_BYTE, t2, ierr)
   if (ierr == MPI_SUCCESS) call MPI_Type_commit(t2, ierr)
   if (ierr /= MPI_SUCCESS) then
      nbad = nbad + 1
      if (rank == 0) write (6, '(a,i0)') 'PROBE 2-byte storage type: MPI_Type_contiguous/MPI_Type_commit error ', ierr
   end if
   call check16(t2, '2-byte storage type (strdb 2)')
   call check32(MPI_REAL, 'MPI_REAL (strdb 4, db 4)')
   call check64(MPI_DOUBLE_PRECISION, 'MPI_DOUBLE_PRECISION (strdb 8, db 8)')
   call check8(MPI_INTEGER1, 'MPI_INTEGER1 (isfluid)')
   call MPI_Type_free(t2, ierr)

   ! report only: MPI_REAL2 (not used by LBFAST)
   sz = -1
   lb = -1
   ext = -1
   call MPI_Type_size(MPI_REAL2, sz, ierr)
   call MPI_Type_get_extent(MPI_REAL2, lb, ext, ierr)
   if (rank == 0) write (6, '(a,i0,a,i0,a,i0,a)') 'PROBE (report only) MPI_REAL2: size ', sz, ' extent ', ext, &
      ' lb ', lb, ' (an optional datatype; LBFAST builds its 2-byte type from MPI_BYTE)'

   call MPI_Allreduce(nbad, nbadall, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
   if (rank == 0) write (6, '(a,a,a,i0,a)') 'PROBE RESULT: ', trim(merge('PASS', 'FAIL', nbadall == 0)), ' (', &
      nbadall, ' failed checks over all ranks)'
   call MPI_Finalize(ierr)

contains

   ! name of the layout of an exchange
   function lname(lay)
      integer, intent(in) :: lay
      character(len=18) :: lname
      if (lay == 1) then
         lname = 'count n'
      else
         lname = 'contiguous type x1'
      end if
   end function lname

   ! size, extent and lower bound of one element of type t against nbytes
   logical function typeok(t, nbytes, what)
      integer, intent(in) :: t, nbytes
      character(len=*), intent(in) :: what
      integer :: s, e1, e2
      integer(kind=MPI_ADDRESS_KIND) :: l, x
      s = -1
      l = -1
      x = -1
      call MPI_Type_size(t, s, e1)
      call MPI_Type_get_extent(t, l, x, e2)
      typeok = e1 == MPI_SUCCESS .and. e2 == MPI_SUCCESS .and. s == nbytes .and. l == 0 .and. x == nbytes
      if (rank == 0) write (6, '(a,a,a,i0,a,i0,a,i0,a,a)') 'PROBE ', what, ': size ', s, ' extent ', x, ' lb ', l, &
         '; one element ', trim(merge('IDENTICAL', 'DIFFER   ', typeok))
      if (.not. typeok) nbad = nbad + 1
   end function typeok

   ! one exchange around the ring; layout 1: count n of t; layout 2: count 1 of a contiguous type of n elements
   subroutine report(what, layout, nbytes, n, ndiff, nrecv, ierrs)
      character(len=*), intent(in) :: what, layout
      integer, intent(in) :: nbytes, n, ndiff, nrecv, ierrs
      logical :: ok
      ok = ierrs == 0 .and. ndiff == 0 .and. nrecv == n*nbytes
      if (.not. ok) nbad = nbad + 1
      if (rank == 0) write (6, '(a,a,1x,a,a,i0,a,i0,a,i0,a,i0,a,i0,a,a)') 'PROBE ', what, trim(layout), &
         ': MPI errors ', ierrs, '; bytes received ', nrecv, ' of ', n*nbytes, '; patterns differing ', ndiff, &
         ' of ', n, ': ', trim(merge('IDENTICAL', 'DIFFER   ', ok))
   end subroutine report

   subroutine check16(t, what)
      integer, intent(in) :: t
      character(len=*), intent(in) :: what
      integer :: tc, reqs(2), sts(MPI_STATUS_SIZE, 2), e(4), nr, lay
      if (.not. typeok(t, 2, what)) return
      do lay = 1, 2
         r16 = 0
         e = MPI_SUCCESS
         tc = t
         if (lay == 2) then
            call MPI_Type_contiguous(n16, t, tc, e(1))
            call MPI_Type_commit(tc, e(2))
            call MPI_Irecv(r16, 1, tc, src, 16, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s16, 1, tc, dst, 16, MPI_COMM_WORLD, reqs(2), e(4))
         else
            call MPI_Irecv(r16, n16, t, src, 16, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s16, n16, t, dst, 16, MPI_COMM_WORLD, reqs(2), e(4))
         end if
         call MPI_Waitall(2, reqs, sts, e(1))
         call MPI_Get_count(sts(:, 1), MPI_BYTE, nr, e(2))
         if (lay == 2) call MPI_Type_free(tc, ierr)
         call report(what, lname(lay), 2, n16, &
            count(r16 /= s16), nr, count(e /= MPI_SUCCESS))
      end do
   end subroutine check16

   subroutine check32(t, what)
      integer, intent(in) :: t
      character(len=*), intent(in) :: what
      integer :: tc, reqs(2), sts(MPI_STATUS_SIZE, 2), e(4), nr, lay
      if (.not. typeok(t, 4, what)) return
      do lay = 1, 2
         r32 = 0
         e = MPI_SUCCESS
         tc = t
         if (lay == 2) then
            call MPI_Type_contiguous(n32, t, tc, e(1))
            call MPI_Type_commit(tc, e(2))
            call MPI_Irecv(r32, 1, tc, src, 32, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s32, 1, tc, dst, 32, MPI_COMM_WORLD, reqs(2), e(4))
         else
            call MPI_Irecv(r32, n32, t, src, 32, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s32, n32, t, dst, 32, MPI_COMM_WORLD, reqs(2), e(4))
         end if
         call MPI_Waitall(2, reqs, sts, e(1))
         call MPI_Get_count(sts(:, 1), MPI_BYTE, nr, e(2))
         if (lay == 2) call MPI_Type_free(tc, ierr)
         call report(what, lname(lay), 4, n32, &
            count(r32 /= s32), nr, count(e /= MPI_SUCCESS))
      end do
   end subroutine check32

   subroutine check64(t, what)
      integer, intent(in) :: t
      character(len=*), intent(in) :: what
      integer :: tc, reqs(2), sts(MPI_STATUS_SIZE, 2), e(4), nr, lay
      if (.not. typeok(t, 8, what)) return
      do lay = 1, 2
         r64 = 0
         e = MPI_SUCCESS
         tc = t
         if (lay == 2) then
            call MPI_Type_contiguous(n64, t, tc, e(1))
            call MPI_Type_commit(tc, e(2))
            call MPI_Irecv(r64, 1, tc, src, 64, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s64, 1, tc, dst, 64, MPI_COMM_WORLD, reqs(2), e(4))
         else
            call MPI_Irecv(r64, n64, t, src, 64, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s64, n64, t, dst, 64, MPI_COMM_WORLD, reqs(2), e(4))
         end if
         call MPI_Waitall(2, reqs, sts, e(1))
         call MPI_Get_count(sts(:, 1), MPI_BYTE, nr, e(2))
         if (lay == 2) call MPI_Type_free(tc, ierr)
         call report(what, lname(lay), 8, n64, &
            count(r64 /= s64), nr, count(e /= MPI_SUCCESS))
      end do
   end subroutine check64

   subroutine check8(t, what)
      integer, intent(in) :: t
      character(len=*), intent(in) :: what
      integer :: tc, reqs(2), sts(MPI_STATUS_SIZE, 2), e(4), nr, lay
      if (.not. typeok(t, 1, what)) return
      do lay = 1, 2
         r8 = 0
         e = MPI_SUCCESS
         tc = t
         if (lay == 2) then
            call MPI_Type_contiguous(n8, t, tc, e(1))
            call MPI_Type_commit(tc, e(2))
            call MPI_Irecv(r8, 1, tc, src, 8, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s8, 1, tc, dst, 8, MPI_COMM_WORLD, reqs(2), e(4))
         else
            call MPI_Irecv(r8, n8, t, src, 8, MPI_COMM_WORLD, reqs(1), e(3))
            call MPI_Isend(s8, n8, t, dst, 8, MPI_COMM_WORLD, reqs(2), e(4))
         end if
         call MPI_Waitall(2, reqs, sts, e(1))
         call MPI_Get_count(sts(:, 1), MPI_BYTE, nr, e(2))
         if (lay == 2) call MPI_Type_free(tc, ierr)
         call report(what, lname(lay), 1, n8, &
            count(r8 /= s8), nr, count(e /= MPI_SUCCESS))
      end do
   end subroutine check8

end program mpi_datatype_probe
