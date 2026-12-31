! abc_field_check: a standalone driver of abc_field_module.f90 (the ABC field of MULTIHIT, forcing revision 2), built
! and run by tests/abc_field_check.sh with any Fortran and C compiler and any options. Not part of LBFAST.
!
!   abc_field_check field LX LY LZ MODE AMPL A B C KIND DECOMPS OUT
!       the field of an LX x LY x LZ box with the inputs of the fluid namelist (abc_mode, abc_ampl, abc_a, abc_b,
!       abc_c), in kind KIND (8: FP64 and mixed 8/4; 4: FP32, the inputs rounded to real32 first, as a build with
!       db = 4 stores them). Writes OUT (ABCx, ABCy, ABCz of the whole box, Fortran order, raw) and prints
!         FIELD <fold> <lane0> <lane1> nonfinite <n> zeros <n>
!       then, for every decomposition PXxPYxPZ of the comma-separated list DECOMPS, the blocks computed with their
!       global offsets as the ranks compute them:
!         DECOMP PXxPYxPZ block NX NY NZ differ <values different from the one-rank field> fp <equal|DIFFER>
!       where fp compares the XOR of the block fingerprints with the one-rank fingerprint.
!   abc_field_check tables L MODE OUT
!       sin and cos of 2 pi mod(MODE (g-1), L)/L for g = 1..L (abc_sincos), real64 pairs, to OUT
!   abc_field_check node LX MODE G
!       sin and cos of the x phase of the global node G of an axis of length LX, through the whole path of the field
!       (a block of one node of an LX x 2 x 2 box, inputs 1, 0, 1, 0: ABCy = sin, ABCz = cos exactly); prints their
!       bits. Used with extreme LX, MODE and G (the int64 phase mod(MODE (G-1), LX)).
program abc_field_check
   use abc_field
   use, intrinsic :: iso_fortran_env, only: r8 => real64, r4 => real32, i8 => int64
   implicit none
   character(len=512) :: w,what
   call get_command_argument(1,what)
   select case(trim(what))
   case('field')
      call do_field()
   case('tables')
      call do_tables()
   case('node')
      call do_node()
   case default
      write(6,'(a)')'usage: abc_field_check field|tables|node ...'
      stop 2
   end select
contains

   ! counts on the bits (an option without non-finite values, such as -Ofast, folds ieee_is_finite to true): values
   ! whose exponent field is all ones, and +0 or -0
   integer function nonfin8(a)
      real(r8), intent(in) :: a(:,:,:)
      nonfin8=count(iand(ishft(transfer(a,1_i8,size(a)),-52),2047_i8)==2047_i8)
   end function nonfin8
   integer function nonfin4(a)
      real(r4), intent(in) :: a(:,:,:)
      nonfin4=count(iand(ishft(transfer(a,1,size(a)),-23),255)==255)
   end function nonfin4
   integer function zer8(a)
      real(r8), intent(in) :: a(:,:,:)
      zer8=count(ishft(transfer(a,1_i8,size(a)),1)==0_i8)
   end function zer8
   integer function zer4(a)
      real(r4), intent(in) :: a(:,:,:)
      zer4=count(ishft(transfer(a,1,size(a)),1)==0)
   end function zer4

   integer function iarg(k)
      integer, intent(in) :: k
      call get_command_argument(k,w)
      read(w,*)iarg
   end function iarg

   real(r8) function rarg(k)
      integer, intent(in) :: k
      call get_command_argument(k,w)
      read(w,*)rarg
   end function rarg

   subroutine do_field()
      integer :: lx,ly,lz,mode,kind,u,pos,e,px,py,pz,nx,ny,nz,i,j,k
      real(r8) :: a0,ca,cb,cc
      character(len=512) :: decs,out,t
      real(r8), allocatable :: x8(:,:,:),y8(:,:,:),z8(:,:,:),bx8(:,:,:),by8(:,:,:),bz8(:,:,:)
      real(r4), allocatable :: x4(:,:,:),y4(:,:,:),z4(:,:,:),bx4(:,:,:),by4(:,:,:),bz4(:,:,:)
      integer(i8) :: l1(2),lb(2),acc(2),nd
      lx=iarg(2)
      ly=iarg(3)
      lz=iarg(4)
      mode=iarg(5)
      a0=rarg(6)
      ca=rarg(7)
      cb=rarg(8)
      cc=rarg(9)
      kind=iarg(10)
      call get_command_argument(11,decs)
      call get_command_argument(12,out)
      if(kind==4)then
         a0=real(real(a0,r4),r8)
         ca=real(real(ca,r4),r8)
         cb=real(real(cb,r4),r8)
         cc=real(real(cc,r4),r8)
         allocate(x4(lx,ly,lz),y4(lx,ly,lz),z4(lx,ly,lz))
         call abc_field_set(x4,y4,z4,0,0,0,lx,ly,lz,a0,ca,cb,cc,mode)
         call abc_field_fingerprint(x4,y4,z4,0,0,0,lx,ly,l1)
         write(6,'(a,z13.13,1x,z16.16,1x,z16.16,a,i0,a,i0)')'FIELD ',abc_fp_fold(l1),l1,' nonfinite ', &
          nonfin4(x4)+nonfin4(y4)+nonfin4(z4),' zeros ',zer4(x4)+zer4(y4)+zer4(z4)
         open(newunit=u,file=trim(out),access='stream',form='unformatted',status='replace')
         write(u)x4,y4,z4
         close(u)
      else
         allocate(x8(lx,ly,lz),y8(lx,ly,lz),z8(lx,ly,lz))
         call abc_field_set(x8,y8,z8,0,0,0,lx,ly,lz,a0,ca,cb,cc,mode)
         call abc_field_fingerprint(x8,y8,z8,0,0,0,lx,ly,l1)
         write(6,'(a,z13.13,1x,z16.16,1x,z16.16,a,i0,a,i0)')'FIELD ',abc_fp_fold(l1),l1,' nonfinite ', &
          nonfin8(x8)+nonfin8(y8)+nonfin8(z8),' zeros ',zer8(x8)+zer8(y8)+zer8(z8)
         open(newunit=u,file=trim(out),access='stream',form='unformatted',status='replace')
         write(u)x8,y8,z8
         close(u)
      endif
      pos=1
      do while(pos<=len_trim(decs))
         e=index(decs(pos:),',')
         if(e==0)then
            t=decs(pos:len_trim(decs))
            pos=len_trim(decs)+1
         else
            t=decs(pos:pos+e-2)
            pos=pos+e
         endif
         do i=1,len_trim(t)
            if(t(i:i)=='x')t(i:i)=' '
         enddo
         read(t,*)px,py,pz
         nx=lx/px
         ny=ly/py
         nz=lz/pz
         nd=0
         acc=0
         do k=0,pz-1
            do j=0,py-1
               do i=0,px-1
                  if(kind==4)then
                     allocate(bx4(nx,ny,nz),by4(nx,ny,nz),bz4(nx,ny,nz))
                     call abc_field_set(bx4,by4,bz4,i*nx,j*ny,k*nz,lx,ly,lz,a0,ca,cb,cc,mode)
                     call abc_field_fingerprint(bx4,by4,bz4,i*nx,j*ny,k*nz,lx,ly,lb)
                     nd=nd+count(transfer(bx4,1,size(bx4))/=transfer(x4(i*nx+1:(i+1)*nx,j*ny+1:(j+1)*ny, &
                      k*nz+1:(k+1)*nz),1,size(bx4)))
                     nd=nd+count(transfer(by4,1,size(by4))/=transfer(y4(i*nx+1:(i+1)*nx,j*ny+1:(j+1)*ny, &
                      k*nz+1:(k+1)*nz),1,size(by4)))
                     nd=nd+count(transfer(bz4,1,size(bz4))/=transfer(z4(i*nx+1:(i+1)*nx,j*ny+1:(j+1)*ny, &
                      k*nz+1:(k+1)*nz),1,size(bz4)))
                     deallocate(bx4,by4,bz4)
                  else
                     allocate(bx8(nx,ny,nz),by8(nx,ny,nz),bz8(nx,ny,nz))
                     call abc_field_set(bx8,by8,bz8,i*nx,j*ny,k*nz,lx,ly,lz,a0,ca,cb,cc,mode)
                     call abc_field_fingerprint(bx8,by8,bz8,i*nx,j*ny,k*nz,lx,ly,lb)
                     nd=nd+count(transfer(bx8,1_i8,size(bx8))/=transfer(x8(i*nx+1:(i+1)*nx,j*ny+1:(j+1)*ny, &
                      k*nz+1:(k+1)*nz),1_i8,size(bx8)))
                     nd=nd+count(transfer(by8,1_i8,size(by8))/=transfer(y8(i*nx+1:(i+1)*nx,j*ny+1:(j+1)*ny, &
                      k*nz+1:(k+1)*nz),1_i8,size(by8)))
                     nd=nd+count(transfer(bz8,1_i8,size(bz8))/=transfer(z8(i*nx+1:(i+1)*nx,j*ny+1:(j+1)*ny, &
                      k*nz+1:(k+1)*nz),1_i8,size(bz8)))
                     deallocate(bx8,by8,bz8)
                  endif
                  acc=ieor(acc,lb)
               enddo
            enddo
         enddo
         ! the verdict as a literal constant: Cray Fortran 19 printed trim(merge('equal ','DIFFER',...)) as 'e'
         ! (LUMI, lumi_abc, 2026-12-31), which the script read as a failed decomposition
         if(all(acc==l1))then
            write(6,'(a,i0,a,i0,a,i0,a,3(1x,i0),a,i0,a)')'DECOMP ',px,'x',py,'x',pz,' block',nx,ny,nz,' differ ',nd,' fp equal'
         else
            write(6,'(a,i0,a,i0,a,i0,a,3(1x,i0),a,i0,a)')'DECOMP ',px,'x',py,'x',pz,' block',nx,ny,nz,' differ ',nd,' fp DIFFER'
         endif
      enddo
   end subroutine do_field

   subroutine do_tables()
      integer :: l,mode,u
      integer(i8) :: g
      real(r8), allocatable :: sc(:,:)
      l=iarg(2)
      mode=iarg(3)
      call get_command_argument(4,w)
      allocate(sc(2,l))
      do g=1,l
         call abc_sincos(modulo(int(mode,i8)*(g-1),int(l,i8)),int(l,i8),sc(1,g),sc(2,g))
      enddo
      open(newunit=u,file=trim(w),access='stream',form='unformatted',status='replace')
      write(u)sc
      close(u)
   end subroutine do_tables

   subroutine do_node()
      integer :: lx,mode,g
      real(r8) :: ax(1,1,1),ay(1,1,1),az(1,1,1)
      lx=iarg(2)
      mode=iarg(3)
      g=iarg(4)
      call abc_field_set(ax,ay,az,g-1,0,0,lx,2,2,1.0_r8,0.0_r8,1.0_r8,0.0_r8,mode)
      write(6,'(a,i0,1x,i0,1x,i0,a,z16.16,1x,z16.16)')'NODE ',lx,mode,g,' sin cos ',transfer(ay(1,1,1),0_i8), &
       transfer(az(1,1,1),0_i8)
   end subroutine do_node
end program abc_field_check
