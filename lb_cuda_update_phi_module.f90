#include "defines.h"
#ifndef LBFAST_CUDA_FORTRAN
#error "The lb_cuda_*.f90 modules are the CUDA Fortran part of the GPU build (LBFAST_CUDA_FORTRAN, defines.h): build them with nvfortran -cuda, with -acc for the default backend (make or CMake set the flags)."
#endif

! Phase-field update after the collision: one explicit time step of the conservative Allen-Cahn
! equation for phi, Eq. (22) of Lauricella et al., Phys. Fluids 37, 072111 (2025).
! update_phifields_kernel covers all the tiles of the subdomain. With ASYNCMPI, update_phifields_ext
! first launches the six face kernels (tiles that touch the subdomain boundary), then the halo
! exchange of phi is started and update_phifields_kernel_int updates the interior tiles before it
! is completed. The variants have the same body and cover the same tiles as the corresponding
! kernels of lb_cuda_moments_module.f90, where the tiled storage is described.
module lb_cuda_update_phi

   use vars
   use iso_c_binding
   use cudafor
   use mpi_template, only: coords,dostop,doerror,mydev,myrank,nprocs,nbuff,nbuffbvec
   use lb_cuda_vars

   implicit none
#if defined(TWOCOMPONENT) && defined(PHASE_BUDGET)
   ! number of summed and of maximized terms of phase_budget_kernel (development diagnostic PHASE_BUDGET, off by default)
   integer, parameter :: npb_sum=21, npb_max=3
#endif


contains
   ! the phase field exists only in two-component flows
#ifdef TWOCOMPONENT   
   ! update_phifields_kernel: new phase field for all the fluid nodes of the subdomain (dimGrid: one
   ! block per tile, one thread per node).
   ! Reads phifields_in(1) = phi^n, hfields_s(2:4) (velocity stored by moments_LB_kernel in this time
   ! step, including the half-force shift), auxfields_s(1:4) and locauxfields_s(1:2), computed from
   ! phi^n earlier in the time step. Writes phifields_out(1) = phi^(n+1).
   ! tau_diff is the interface diffusivity and sharp_c = 4 tau_diff/width the coefficient of the
   ! sharpening flux. visc2, rho_r, rho_b, invrho_r, invrho_b, beta, kapp, sigma and forces_s are
   ! not used.
   attributes(global) subroutine update_phifields_kernel(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ! one block per tile (tile number = blockIdx) and one thread per node of the tile
      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      ! storage tile: block coordinates equal the tile numbers, since coordinate 0 is the halo tile
      myblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
	   
#ifdef TWOCOMPONENT		  
	  !reuse gradrhox,gradrhoy,gradrhoz as local velocity (reusing variables is saving register memory)
	  !reuse gradfix,gradfiy,gradfiz
          ! sharpening term -sharp_c div(theta), theta = phi(1-phi) n (locauxfields 2)
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      ! grad(phi) = n |grad(phi)| (auxfields 1-3 and 4)
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      ! velocity stored by moments_LB_kernel in this time step, including the half-force shift
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)
                
      ! phi^(n+1) = phi^n - u.grad(phi) + tau_diff lap(phi) - sharp_c div(theta), with time step 1
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

      ! MONOD: source term S_mono, a growth term with the Monod parameters mu_max and Ks
#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      return
      
   endsubroutine update_phifields_kernel
   
      ! update_phifields_kernel_int: as update_phifields_kernel, for the interior tiles (tiles
      ! 2..n/TILE_DIM-1 in each direction, dimGridInt); block b handles tile t = b+1, which has block
      ! coordinate t (coordinate 0 is the halo tile).
      attributes(global) subroutine update_phifields_kernel_int(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = (blockIdx%x) * TILE_DIMx + ii
      j = (blockIdx%y) * TILE_DIMy + jj
      k = (blockIdx%z) * TILE_DIMz + kk
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=(blockIdx%x+1)+(blockIdx%y+1)*nxblock_d+(blockIdx%z+1)*nxyblock_d+1
      
      
	   
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      
      return
      
   endsubroutine update_phifields_kernel_int
   
   ! update_phifields_kernel_xplus: as update_phifields_kernel, for the last tile layer along x
   ! (bx = nxblock_d-2), y and z tiles 2..n/TILE_DIM-1 (dimGridx); not launched when there is a
   ! single tile along x.
   attributes(global) subroutine update_phifields_kernel_xplus(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = ((nxblock_d-2)-1) * TILE_DIMx + ii
      j = (blockIdx%y) * TILE_DIMy + jj 
      k = (blockIdx%z) * TILE_DIMz + kk 
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=(nxblock_d-2)+(blockIdx%y+1)*nxblock_d+(blockIdx%z+1)*nxyblock_d+1
      
      
	   
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      
      return
      
   endsubroutine update_phifields_kernel_xplus
   
   ! update_phifields_kernel_xminus: as update_phifields_kernel, for the first tile layer along x
   ! (bx = 1), y and z tiles 2..n/TILE_DIM-1 (dimGridx).
   attributes(global) subroutine update_phifields_kernel_xminus(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = ii
      j = (blockIdx%y) * TILE_DIMy + jj 
      k = (blockIdx%z) * TILE_DIMz + kk 
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=1+(blockIdx%y+1)*nxblock_d+(blockIdx%z+1)*nxyblock_d+1
      
	   
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      
      return
      
   endsubroutine update_phifields_kernel_xminus
   
   ! update_phifields_kernel_yplus: as update_phifields_kernel, for the last tile layer along y
   ! (by = nyblock_d-2), all x tiles, z tiles 2..nz/TILE_DIMz-1 (dimGridy); not launched when
   ! there is a single tile along y.
   attributes(global) subroutine update_phifields_kernel_yplus(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = (blockIdx%x-1) * TILE_DIMx + ii
      j = ((nyblock_d-2)-1) * TILE_DIMy + jj
      k = (blockIdx%z) * TILE_DIMz + kk
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=blockIdx%x+(nyblock_d-2)*nxblock_d+(blockIdx%z+1)*nxyblock_d+1
      
       
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      
      return
      
   endsubroutine update_phifields_kernel_yplus
   
   ! update_phifields_kernel_yminus: as update_phifields_kernel, for the first tile layer along y
   ! (by = 1), all x tiles, z tiles 2..nz/TILE_DIMz-1 (dimGridy).
   attributes(global) subroutine update_phifields_kernel_yminus(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = (blockIdx%x-1) * TILE_DIMx + ii 
      j = jj
      k = (blockIdx%z) * TILE_DIMz + kk
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=blockIdx%x+1*nxblock_d+(blockIdx%z+1)*nxyblock_d+1
      
	   
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      
      return
      
   endsubroutine update_phifields_kernel_yminus
   
   ! update_phifields_kernel_zplus: as update_phifields_kernel, for the last tile layer along z
   ! (bz = nzblock_d-2), all x and y tiles (dimGridz); not launched when there is a single tile
   ! along z.
   attributes(global) subroutine update_phifields_kernel_zplus(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = (blockIdx%x-1) * TILE_DIMx + ii
      j = (blockIdx%y-1) * TILE_DIMy + jj
      k = ((nzblock_d-2)-1) * TILE_DIMz + kk
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=blockIdx%x+blockIdx%y*nxblock_d+(nzblock_d-2)*nxyblock_d+1
      
       
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)
      
      return
      
   endsubroutine update_phifields_kernel_zplus
   
   ! update_phifields_kernel_zminus: as update_phifields_kernel, for the first tile layer along z
   ! (bz = 1), all x and y tiles (dimGridz).
   attributes(global) subroutine update_phifields_kernel_zminus(step,iprobe,jprobe,kprobe,flop,nx,ny,nz,coords,isfluid &
#ifdef TWOCOMPONENT    
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
#endif 
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,forces_s)

      implicit none
      integer :: step,iprobe,jprobe,kprobe,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
 
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta, &
       kapp,tau_diff,sigma,modgrad 
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif 
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k
      !integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      real(kind=db) :: gradfix,gradfiy,gradfiz,phi_loc,phi_out,mytemp
      real(kind=db) :: loc_u,loc_v,loc_w,lap_phi_loc
#ifdef MONOD
	  real(kind=db) :: S_mono
#endif
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
      
      i = (blockIdx%x-1) * TILE_DIMx + ii
      j = (blockIdx%y-1) * TILE_DIMy + jj
      k = kk
      
      if(abs(isfluid(i,j,k)) .ne. 1)return
      
      !gi=nx*coords(1)+i
      !gj=ny*coords(2)+j
      !gk=nz*coords(3)+k
      
      myblock=blockIdx%x+blockIdx%y*nxblock_d+1*nxyblock_d+1
      
	   
#ifdef TWOCOMPONENT
				  
	  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
	  
      modgrad=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
	  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*modgrad !normx*modgrad
	  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*modgrad !normy*modgrad
	  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*modgrad !normz*modgrad
                  
      phi_loc=real(phifields_in(ii,jj,kk,1,myblock),kind=db)
      lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
                  
      loc_u=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
      loc_v=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
      loc_w=real(hfields_s(ii,jj,kk,4,myblock),kind=db)

                  
      phi_out = phi_loc &
        - loc_u*gradfix - loc_v*gradfiy &
        - loc_w*gradfiz + tau_diff*lap_phi_loc + mytemp
#endif	

#ifdef MONOD
      S_mono = mu_max * phi_loc/(Ks + phi_loc) * phi_loc * (1.0_db - phi_loc)
      phi_out=phi_out + S_mono
	  !phi_out = min(1.0_db, max(0.0_db, phi_out))		 
#endif
      phifields_out(ii,jj,kk,1,myblock)=real(phi_out,kind=strdb)

      return

   endsubroutine update_phifields_kernel_zminus

#ifdef PHASE_BUDGET
   ! Development diagnostic (PHASE_BUDGET, off by default: no defines.h line, make and CMake never set it).
   ! real64 budget of the phase update of one half step, launched by phase_budget_cuda after the
   ! update kernels and the phi halo exchange. It reads, never writes, the fields of the step:
   ! phi^n (phifields_in, halo included), phi^(n+1) (phifields_out), the velocity of the update
   ! (hfields_s 2:4, halo included), auxfields 1:4 (n, |grad phi|) and 5:7 (theta, halo included)
   ! and locauxfields 1:2 (lap phi, div theta), all converted to real64. For every fluid node
   ! (|isfluid| = 1) it forms
   !   the kernel terms from the stored inputs, as update_phifields_kernel combines them:
   !     A_k = -u.(n |grad phi|), D_k = tau_diff lap_s, H_k = -sharp_c divtheta_s, dk = sum;
   !   the exact-operator terms from phi^n, u and theta of the 26 neighbours, in real64:
   !     lap64 = (2/cs^2) sum_i w_i (phi(x+c_i)-phi(x)), g64 = (1/cs^2) sum_i w_i c_i phi(x+c_i),
   !     divu = (1/cs^2) sum_i w_i c_i.u(x+c_i), dth64 = (1/cs^2) sum_i w_i c_i.theta(x+c_i);
   !   the rounding of the result: st = phi^n + dk rounded once to the storage kind strdb,
   !     E_store = st - (phi^n + dk) (the unavoidable rounding of the stored value) and
   !     E_round = phi^(n+1) - st (what the arithmetic of the kernel adds to it).
   ! The block sums (shared-memory tree, then one atomic add per block) of the npb_sum terms and the
   ! block maxima of the npb_max terms are accumulated in acc and amax (indices in
   ! phase_budget_cuda). Non-fluid nodes contribute zero.
   attributes(device) subroutine pb_tile(i,j,k,ii,jj,kk,mb)
      implicit none
      integer, value :: i,j,k
      integer, intent(out) :: ii,jj,kk,mb
      integer :: xb,yb,zb
      xb=(i+2*TILE_DIMx-1)/TILE_DIMx
      yb=(j+2*TILE_DIMy-1)/TILE_DIMy
      zb=(k+2*TILE_DIMz-1)/TILE_DIMz
      mb=(xb-1)+(yb-1)*nxblock_d+(zb-1)*nxyblock_d+1
      ii=i-xb*TILE_DIMx+2*TILE_DIMx
      jj=j-yb*TILE_DIMy+2*TILE_DIMy
      kk=k-zb*TILE_DIMz+2*TILE_DIMz
   end subroutine pb_tile

   attributes(global) subroutine phase_budget_kernel(tau_diff,sharp_c,nx,ny,nz,isfluid, &
    hfields_s,phifields_in,phifields_out,auxfields_s,locauxfields_s,acc,amax)
      implicit none
      real(kind=8), value :: tau_diff,sharp_c
      integer, value :: nx,ny,nz
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_in,phifields_out
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=8), dimension(npb_sum) :: acc
      real(kind=8), dimension(npb_max) :: amax
      integer, parameter :: nthr=TILE_DIMx*TILE_DIMy*TILE_DIMz
      real(kind=8), shared :: red(nthr)
      real(kind=8) :: val(npb_sum),vmx(npb_max)
      integer :: i,j,k,ii,jj,kk,mb,ni,nj,nk,nmb,dx,dy,dz,m,tid,s,q,istat
      real(kind=8) :: phi_i,phi_o,u,v,w,mg,lap_s,dth_s,adv_k,dif_k,shp_k,dk,ex_up,st_up
      real(kind=8) :: wq,pn,lap64,gx,gy,gz,divu,dth64,adv64,rx,ry,rz,rv

      val=0.0d0
      vmx=0.0d0
      i=(blockIdx%x-1)*TILE_DIMx+threadIdx%x
      j=(blockIdx%y-1)*TILE_DIMy+threadIdx%y
      k=(blockIdx%z-1)*TILE_DIMz+threadIdx%z
      tid=(threadIdx%x-1)+TILE_DIMx*(threadIdx%y-1)+TILE_DIMx*TILE_DIMy*(threadIdx%z-1)+1
      if(abs(isfluid(i,j,k))==1)then
        mb=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1
        ii=threadIdx%x
        jj=threadIdx%y
        kk=threadIdx%z
        phi_i=real(phifields_in(ii,jj,kk,1,mb),kind=8)
        phi_o=real(phifields_out(ii,jj,kk,1,mb),kind=8)
        u=real(hfields_s(ii,jj,kk,2,mb),kind=8)
        v=real(hfields_s(ii,jj,kk,3,mb),kind=8)
        w=real(hfields_s(ii,jj,kk,4,mb),kind=8)
        mg=real(auxfields_s(ii,jj,kk,4,mb),kind=8)
        lap_s=real(locauxfields_s(ii,jj,kk,1,mb),kind=8)
        dth_s=real(locauxfields_s(ii,jj,kk,2,mb),kind=8)
        adv_k=-(u*(real(auxfields_s(ii,jj,kk,1,mb),kind=8)*mg)+ &
                v*(real(auxfields_s(ii,jj,kk,2,mb),kind=8)*mg)+ &
                w*(real(auxfields_s(ii,jj,kk,3,mb),kind=8)*mg))
        dif_k=tau_diff*lap_s
        shp_k=-sharp_c*dth_s
        dk=adv_k+dif_k+shp_k
        ex_up=phi_i+dk
        st_up=real(real(ex_up,kind=strdb),kind=8)
        lap64=0.0d0
        gx=0.0d0
        gy=0.0d0
        gz=0.0d0
        divu=0.0d0
        dth64=0.0d0
        do dz=-1,1
          do dy=-1,1
            do dx=-1,1
              m=abs(dx)+abs(dy)+abs(dz)
              if(m==0)cycle
              if(m==1)then
                wq=2.0d0/27.0d0
              elseif(m==2)then
                wq=1.0d0/54.0d0
              else
                wq=1.0d0/216.0d0
              endif
              rx=real(dx,kind=8)
              ry=real(dy,kind=8)
              rz=real(dz,kind=8)
              call pb_tile(i+dx,j+dy,k+dz,ni,nj,nk,nmb)
              pn=real(phifields_in(ni,nj,nk,1,nmb),kind=8)
              lap64=lap64+wq*(pn-phi_i)
              gx=gx+wq*rx*pn
              gy=gy+wq*ry*pn
              gz=gz+wq*rz*pn
              divu=divu+wq*(rx*real(hfields_s(ni,nj,nk,2,nmb),kind=8)+ &
                            ry*real(hfields_s(ni,nj,nk,3,nmb),kind=8)+ &
                            rz*real(hfields_s(ni,nj,nk,4,nmb),kind=8))
              dth64=dth64+wq*(rx*real(auxfields_s(ni,nj,nk,5,nmb),kind=8)+ &
                              ry*real(auxfields_s(ni,nj,nk,6,nmb),kind=8)+ &
                              rz*real(auxfields_s(ni,nj,nk,7,nmb),kind=8))
            enddo
          enddo
        enddo
        lap64=6.0d0*lap64
        gx=3.0d0*gx
        gy=3.0d0*gy
        gz=3.0d0*gz
        divu=3.0d0*divu
        dth64=3.0d0*dth64
        adv64=-(u*gx+v*gy+w*gz)
        val(1)=phi_i
        val(2)=phi_o
        val(3)=adv_k
        val(4)=dif_k
        val(5)=shp_k
        val(6)=phi_o-st_up
        val(7)=st_up-ex_up
        val(8)=tau_diff*lap64
        val(9)=adv64
        val(10)=phi_i*divu
        val(11)=-sharp_c*dth64
        val(12)=abs(lap_s-lap64)
        val(13)=abs(phi_o-st_up)
        val(14)=divu
        val(15)=1.0d0
        val(16)=abs(phi_o-phi_i)
        val(17)=adv_k-adv64
        val(18)=tau_diff*(lap_s-lap64)
        val(19)=-sharp_c*(dth_s-dth64)
        if(phi_o==phi_i .and. dk/=0.0d0)then
          val(20)=1.0d0
          val(21)=dk
        endif
        vmx(1)=abs(lap_s-lap64)
        vmx(2)=abs(lap_s)
        vmx(3)=abs(phi_o-st_up)
      endif
      ! block sums and maxima (nthr is a power of two: 8x8x8 tiles by default)
      do q=1,npb_sum
        red(tid)=val(q)
        call syncthreads()
        s=nthr/2
        do while(s>0)
          if(tid<=s)red(tid)=red(tid)+red(tid+s)
          call syncthreads()
          s=s/2
        enddo
        if(tid==1 .and. red(1)/=0.0d0)rv=atomicadd(acc(q),red(1))
        call syncthreads()
      enddo
      do q=1,npb_max
        red(tid)=vmx(q)
        call syncthreads()
        s=nthr/2
        do while(s>0)
          if(tid<=s)red(tid)=max(red(tid),red(tid+s))
          call syncthreads()
          s=s/2
        enddo
        if(tid==1 .and. red(1)>0.0d0)rv=atomicmax(amax(q),red(1))
        call syncthreads()
      enddo
   end subroutine phase_budget_kernel
#endif
#endif

endmodule lb_cuda_update_phi
