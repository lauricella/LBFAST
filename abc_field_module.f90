#include "defines.h"
! abc_field: the ABC acceleration of MULTIHIT, revision 2 of the forcing (2026-12-31, docs/RESTART.md), computed
! without the math library of the host compiler. Revision 1 (O9 up to 955c3c8) called the host sin and cos: nvfortran
! and gfortran, and one compiler with other options, gave different fields (up to 9 distinct real64 fields in 11
! builds, study of 2026-12-31 in the notes repository, abc_restart_2026-12). An empty module without MULTIHIT.
! The same bits on every run time and decomposition tried, with the QUALIFIED host toolchains only: gfortran 12.2.1 and
! nvfortran 24.3 (Medooza; 11 builds, -O0 to -Ofast, with and without FMA) and GNU Fortran 14.3.0 of PrgEnv-gnu (LUMI).
! The field of setup_abc_forcing (init_conditions_module.f90), on a triperiodic box,
!    a_x = a0 [ca sin(k z) + cc cos(k y)],  a_y = a0 [cb sin(k x) + ca cos(k z)],  a_z = a0 [cc sin(k y) + cb cos(k x)],
! k = 2 pi abc_mode, x = (gi-1)/lx (global index), is evaluated as follows; every step uses integer operations or
! the IEEE 754 binary64 addition and multiplication with rounding to nearest, nothing else:
!  1. the phase of a node along an axis of length l is the integer j = mod(abc_mode (g-1), l), so the angle 2 pi j/l
!     is exact (int64: abc_mode and g are below 2**31, the product below 2**62);
!  2. octant reduction in integers: o = floor(8j/l), r = 8j - o l; even octants take sin and cos of (pi/4) x with
!     x = r/l, odd octants those of x = (l-r)/l swapped, and the quadrant o/2 gives the signs. The map is exactly
!     symmetric: zeros and +-1 are exact, and sin(pi - t), sin(t) have the same bits; at x = 1 both values are
!     sqrt(2)/2 rounded to nearest (given by its bits);
!  3. x = fl(r/l), rounded to nearest with ties to even, by integer long division (no floating-point division);
!  4. sin((pi/4) x) and cos((pi/4) x), 0 <= x <= 1, by their Taylor polynomials in x (10 and 11 terms; the first
!     omitted terms are below 1.3e-22), coefficients (pi/4)**n/n! rounded to nearest and given by their bits (no
!     decimal conversion by the compiler), evaluated by Horner in x**2 with every product and every sum stored in a
!     volatile variable: the qualified compilers neither contract them into fused multiply-adds nor reorder them;
!  5. the combination a0*(c1*t1 + c2*t2) in the order of revision 1, also through volatile variables;
!  6. -0 is replaced by +0 on the integer bits (-Ofast drops a floating-point test v == 0; flang-classic of PrgEnv-amd,
!     not qualified, drops this integer test too from -O1 on and leaves -0: equal values, another fingerprint, X17);
!  7. the real64 value is rounded once to the kind of the arrays.
! The accuracy is what the tests measured, not a bound proved for every input (job fx of abc_rev2_2026-12 in the
! notes repository, against mpmath): sin and cos of every length 2-1024 and of 4096 and 65536 within 0.78 ulp of 1;
! the fields of the tested cases within 2 ulp of a0 max|c| (revision 1 reached 28.5 ulp of a0). Subnormal results,
! possible only with amplitudes or coefficients near the underflow threshold, depend on the flush-to-zero setting of
! the host build; the fingerprint of the field (abc_field_fingerprint, scalar id 61 of the restart file) tells
! such builds apart.
!
! Cost: per rank, nx + ny + nz phases, ny nz + nx nz + nx ny combinations in three temporary 2-D tables (freed before
! the return), and the copies into the three arrays. No array of the size of the domain is added.
module abc_field
#ifdef MULTIHIT
   use, intrinsic :: iso_fortran_env, only: r8 => real64, r4 => real32, i8 => int64
   use, intrinsic :: iso_c_binding, only: c_ptr, c_int, c_int64_t, c_loc
   implicit none
   private
   public :: abc_field_set, abc_sincos, abc_field_fingerprint, abc_fp_fold

   ! ABCx, ABCy, ABCz of a block of the domain, in the kind of the arrays (real64 or real32)
   interface abc_field_set
      module procedure abc_field_set_r8, abc_field_set_r4
   end interface abc_field_set

   ! the two 64-bit lanes of the fingerprint of the three arrays of a block (abc_fingerprint.c)
   interface abc_field_fingerprint
      module procedure abc_field_fingerprint_r8, abc_field_fingerprint_r4
   end interface abc_field_fingerprint

   interface
      subroutine lbfast_abc_fp_block(a,elem,comp,nx,ny,nz,ox,oy,oz,lx,ly,acc) bind(C,name='lbfast_abc_fp_block')
         import :: c_ptr, c_int, c_int64_t
         type(c_ptr), value :: a
         integer(c_int), value :: elem,comp,nx,ny,nz,ox,oy,oz,lx,ly
         integer(c_int64_t), intent(inout) :: acc(2)
      end subroutine lbfast_abc_fp_block
   end interface

   ! bits of (-1)**k (pi/4)**n/n!, n = 2k+1 (SINB) and n = 2k (COSB), rounded to nearest (mpmath, 60 digits)
   integer(i8), parameter :: SINB(0:9) = [ &
      4605249457297304856_i8, -4632889288853963181_i8, 4567888881436175074_i8, -4682849517070795386_i8, &
      4509518862319806338_i8, -4747303678167709921_i8, 4440143801851415907_i8, -4821390529879779516_i8, &
      4362491342324577113_i8, -4901987856750242489_i8]
   integer(i8), parameter :: COSB(0:10) = [ &
      4607182418800017408_i8, -4624144323598989858_i8, 4580226925013457604_i8, -4668722924302319622_i8, &
      4525589105766152891_i8, -4730348477981111668_i8, 4458455022706244803_i8, -4802123472664063345_i8, &
      4382579005701937141_i8, -4881162275702996204_i8, 4300646149151707588_i8]
   ! bits of sqrt(2)/2 rounded to nearest
   integer(i8), parameter :: SQRTH_BITS = 4604544271217802189_i8

contains

   ! fl(p/l), 0 <= p <= l, l >= 1, rounded to nearest with ties to even, by integer long division
   function ratio_rn(p,l) result(x)
      integer(i8), intent(in) :: p,l
      real(r8) :: x
      integer(i8) :: q,r
      integer :: e
      if(p==0)then
         x=0.0_r8
         return
      endif
      if(p==l)then
         x=1.0_r8
         return
      endif
      q=0
      r=p
      e=0
      do while(q<4503599627370496_i8)      ! 2**52: stop with 53 significant bits
         r=2*r
         q=2*q
         e=e+1
         if(r>=l)then
            q=q+1
            r=r-l
         endif
      enddo
      if(2*r>l .or. (2*r==l .and. iand(q,1_i8)==1))q=q+1
      x=scale(real(q,r8),-e)
   end function ratio_rn

   ! +0 for +0 and -0, decided and set on the bits
   function plus0(v) result(w)
      real(r8), intent(in) :: v
      real(r8) :: w
      integer(i8) :: b
      b=transfer(v,0_i8)
      if(ishft(b,1)==0_i8)b=0_i8
      w=transfer(b,1.0_r8)
   end function plus0

   ! sin and cos of (pi/4) x, x = p/l, 0 <= p <= l
   subroutine sc_oct(p,l,s,c)
      integer(i8), intent(in) :: p,l
      real(r8), intent(out) :: s,c
      real(r8), volatile :: x,x2,t
      integer :: k
      if(p==l)then
         s=transfer(SQRTH_BITS,1.0_r8)
         c=s
         return
      endif
      x=ratio_rn(p,l)
      x2=x*x
      t=transfer(SINB(9),1.0_r8)
      do k=8,0,-1
         t=x2*t
         t=transfer(SINB(k),1.0_r8)+t
      enddo
      t=x*t
      s=t
      t=transfer(COSB(10),1.0_r8)
      do k=9,0,-1
         t=x2*t
         t=transfer(COSB(k),1.0_r8)+t
      enddo
      c=t
   end subroutine sc_oct

   ! sin and cos of 2 pi j/l, 0 <= j < l, 1 <= l < 2**31
   subroutine abc_sincos(j,l,s,c)
      integer(i8), intent(in) :: j,l
      real(r8), intent(out) :: s,c
      integer(i8) :: o,r
      real(r8) :: sp,cp
      o=(8*j)/l
      r=8*j-o*l
      if(mod(o,2_i8)==0)then
         call sc_oct(r,l,sp,cp)          ! phi = (pi/4) r/l
      else
         call sc_oct(l-r,l,cp,sp)        ! phi = pi/2 - (pi/4)(l-r)/l
      endif
      select case(int(o/2))
      case(0)
         s=sp
         c=cp
      case(1)
         s=cp
         c=-sp
      case(2)
         s=-sp
         c=-cp
      case default
         s=-cp
         c=sp
      end select
      s=plus0(s)
      c=plus0(c)
   end subroutine abc_sincos

   ! a0*(c1*t1 + c2*t2) in the order of revision 1, every operation rounded to real64
   function comb(a0,c1,t1,c2,t2) result(v)
      real(r8), intent(in) :: a0,c1,t1,c2,t2
      real(r8) :: v
      real(r8), volatile :: p1,p2,s
      p1=c1*t1
      p2=c2*t2
      s=p1+p2
      s=a0*s
      v=plus0(s)
   end function comb

   ! sin and cos of the n nodes of an axis of length l from the 0-based global index o
   subroutine axis_tables(n,o,l,mode,st,ct)
      integer, intent(in) :: n,o,l,mode
      real(r8), intent(out) :: st(n),ct(n)
      integer :: i
      do i=1,n
         call abc_sincos(modulo(int(mode,i8)*int(o+i-1,i8),int(l,i8)),int(l,i8),st(i),ct(i))
      enddo
   end subroutine axis_tables

   ! the three 2-D tables of the block: tx(j,k) = a_x, ty(i,k) = a_y, tz(i,j) = a_z (real64)
   subroutine abc_tables(nx,ny,nz,ox,oy,oz,lx,ly,lz,a0,ca,cb,cc,mode,tx,ty,tz)
      integer, intent(in) :: nx,ny,nz,ox,oy,oz,lx,ly,lz,mode
      real(r8), intent(in) :: a0,ca,cb,cc
      real(r8), allocatable, intent(out) :: tx(:,:),ty(:,:),tz(:,:)
      real(r8), allocatable :: sx(:),cx(:),sy(:),cy(:),sz(:),cz(:)
      integer :: ii,jj,kk
      allocate(sx(nx),cx(nx),sy(ny),cy(ny),sz(nz),cz(nz),tx(ny,nz),ty(nx,nz),tz(nx,ny))
      call axis_tables(nx,ox,lx,mode,sx,cx)
      call axis_tables(ny,oy,ly,mode,sy,cy)
      call axis_tables(nz,oz,lz,mode,sz,cz)
      do kk=1,nz
         do jj=1,ny
            tx(jj,kk)=comb(a0,ca,sz(kk),cc,cy(jj))
         enddo
         do ii=1,nx
            ty(ii,kk)=comb(a0,cb,sx(ii),ca,cz(kk))
         enddo
      enddo
      do jj=1,ny
         do ii=1,nx
            tz(ii,jj)=comb(a0,cc,sy(jj),cb,cx(ii))
         enddo
      enddo
      deallocate(sx,cx,sy,cy,sz,cz)
   end subroutine abc_tables

   ! ABCx, ABCy, ABCz (kind 8) of the block whose first node is the global node (ox+1, oy+1, oz+1) of an lx x ly x lz
   ! box; a0, ca, cb, cc the inputs widened to real64
   subroutine abc_field_set_r8(ax,ay,az,ox,oy,oz,lx,ly,lz,a0,ca,cb,cc,mode)
      real(r8), intent(out) :: ax(:,:,:),ay(:,:,:),az(:,:,:)
      integer, intent(in) :: ox,oy,oz,lx,ly,lz,mode
      real(r8), intent(in) :: a0,ca,cb,cc
      real(r8), allocatable :: tx(:,:),ty(:,:),tz(:,:)
      integer :: ii,jj,kk,nx,ny,nz
      nx=size(ax,1)
      ny=size(ax,2)
      nz=size(ax,3)
      call abc_tables(nx,ny,nz,ox,oy,oz,lx,ly,lz,a0,ca,cb,cc,mode,tx,ty,tz)
      do kk=1,nz
         do jj=1,ny
            do ii=1,nx
               ax(ii,jj,kk)=tx(jj,kk)
               ay(ii,jj,kk)=ty(ii,kk)
               az(ii,jj,kk)=tz(ii,jj)
            enddo
         enddo
      enddo
      deallocate(tx,ty,tz)
   end subroutine abc_field_set_r8

   ! the same for arrays of kind 4: the real64 values rounded once
   subroutine abc_field_set_r4(ax,ay,az,ox,oy,oz,lx,ly,lz,a0,ca,cb,cc,mode)
      real(r4), intent(out) :: ax(:,:,:),ay(:,:,:),az(:,:,:)
      integer, intent(in) :: ox,oy,oz,lx,ly,lz,mode
      real(r8), intent(in) :: a0,ca,cb,cc
      real(r8), allocatable :: tx(:,:),ty(:,:),tz(:,:)
      integer :: ii,jj,kk,nx,ny,nz
      nx=size(ax,1)
      ny=size(ax,2)
      nz=size(ax,3)
      call abc_tables(nx,ny,nz,ox,oy,oz,lx,ly,lz,a0,ca,cb,cc,mode,tx,ty,tz)
      do kk=1,nz
         do jj=1,ny
            do ii=1,nx
               ax(ii,jj,kk)=real(tx(jj,kk),r4)
               ay(ii,jj,kk)=real(ty(ii,kk),r4)
               az(ii,jj,kk)=real(tz(ii,jj),r4)
            enddo
         enddo
      enddo
      deallocate(tx,ty,tz)
   end subroutine abc_field_set_r4

   ! The fingerprint of the field (scalar id 61 of the restart file, docs/RESTART.md). lanes: the two 64-bit lanes of
   ! the block whose first node is the global node (ox+1, oy+1, oz+1) of an lx x ly box (abc_fingerprint.c: the XOR of
   ! a hash of every node, component and value bits); the lanes of the domain are the XOR of the lanes of the ranks
   ! (xor_world_i8arr), so they do not depend on the decomposition. Not free of collisions (about 2**-52 for the
   ! folded value and differences not chosen to collide).
   subroutine abc_field_fingerprint_r8(ax,ay,az,ox,oy,oz,lx,ly,lanes)
      real(r8), intent(in), target, contiguous :: ax(:,:,:),ay(:,:,:),az(:,:,:)
      integer, intent(in) :: ox,oy,oz,lx,ly
      integer(i8), intent(out) :: lanes(2)
      lanes=0_i8
      call lbfast_abc_fp_block(c_loc(ax),8,1,size(ax,1),size(ax,2),size(ax,3),ox,oy,oz,lx,ly,lanes)
      call lbfast_abc_fp_block(c_loc(ay),8,2,size(ay,1),size(ay,2),size(ay,3),ox,oy,oz,lx,ly,lanes)
      call lbfast_abc_fp_block(c_loc(az),8,3,size(az,1),size(az,2),size(az,3),ox,oy,oz,lx,ly,lanes)
   end subroutine abc_field_fingerprint_r8

   subroutine abc_field_fingerprint_r4(ax,ay,az,ox,oy,oz,lx,ly,lanes)
      real(r4), intent(in), target, contiguous :: ax(:,:,:),ay(:,:,:),az(:,:,:)
      integer, intent(in) :: ox,oy,oz,lx,ly
      integer(i8), intent(out) :: lanes(2)
      lanes=0_i8
      call lbfast_abc_fp_block(c_loc(ax),4,1,size(ax,1),size(ax,2),size(ax,3),ox,oy,oz,lx,ly,lanes)
      call lbfast_abc_fp_block(c_loc(ay),4,2,size(ay,1),size(ay,2),size(ay,3),ox,oy,oz,lx,ly,lanes)
      call lbfast_abc_fp_block(c_loc(az),4,3,size(az,1),size(az,2),size(az,3),ox,oy,oz,lx,ly,lanes)
   end subroutine abc_field_fingerprint_r4

   ! the 52-bit fingerprint of the domain from its two lanes: an integer in [0, 2**52), stored exactly as a real64
   function abc_fp_fold(lanes) result(f)
      integer(i8), intent(in) :: lanes(2)
      integer(i8) :: f
      f=ishft(ieor(lanes(1),ishftc(lanes(2),32)),-12)
   end function abc_fp_fold
#endif
end module abc_field
