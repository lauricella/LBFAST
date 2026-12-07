#include "defines.h"
#ifndef LBFAST_CUDA_FORTRAN
#error "The lb_cuda_*.f90 modules are the CUDA Fortran part of the GPU build (LBFAST_CUDA_FORTRAN, defines.h): build them with nvfortran -cuda, with -acc for the default backend (make or CMake set the flags)."
#endif

! CUDA kernels of the internal-obstacle boundary conditions (INTERNAL_OBSTACLES), called by bcs3D
! (boundary_cds_module.f90) through the wrappers in lb_cuda_driver. One thread per node on all the
! tiles (grid nx/TILE_DIMx x ny/TILE_DIMy x nz/TILE_DIMz), no shared memory; tile layout and index
! arithmetic as in lb_cuda_auxfields_module.f90. Node flags (LBFAST.f90): isfluid = 1 bulk fluid,
! -1 fluid node with at least one lattice neighbour with |isfluid| /= 1, 0 solid.
module lb_cuda_boundary

   use vars
   use iso_c_binding
   use cudafor
   use mpi_template, only: coords,dostop,doerror,mydev,myrank,nprocs,nbuff,nbuffbvec
   use lb_cuda_vars

   implicit none
   

contains
   
   ! LB_int_boundary_kernel: thread-safe no-slip wall (Phys. Fluids 37, 072111 (2025), appendix) at
   ! the fluid nodes next to a solid (isfluid = -1). hfields_in = pre-collision moments of the node
   ! (p*, u, v, w, second-order moments: the input of the fused kernel); hfields_out = moments
   ! accumulated at t+1 by the fused collide-and-stream kernel, in which the populations streamed
   ! from solid nodes are zero (the fused kernel zeroes the moments of the isfluid = 0 nodes).
   ! For each link l whose upwind node x-c_l is solid the missing population is reconstructed as
   !   f_l = w_l p* + (1-omega) w_l/(2 cs^4) H_l:Pi^neq,   H_l,ab = c_la c_lb - cs^2 delta_ab,
   ! i.e. the equilibrium at zero wall velocity plus the relaxed non-equilibrium part, both taken
   ! from the node itself, and its contribution is added to the zeroth-, first- and Hermite
   ! second-order moments in hfields_out. omega is the local relaxation frequency, computed as in
   ! the fused kernel. At zero wall velocity the third- to sixth-order Hermite terms used by the
   ! open boundaries in bcs3D vanish.
   attributes(global) subroutine LB_int_boundary_kernel(flip,flop,nx,ny,nz,coords,isfluid &  
#ifdef MULTIHIT
       ,ABCx,ABCy,ABCz &
#endif 
#ifdef WETTABILITY
       ,wettab_r,wettab_b &
#endif  
#ifdef TWOCOMPONENT 
       ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma,phifields_s &
#ifdef MONOD	
       ,mu_max,Ks &
#endif
#endif   
       ,visc1,omega,fx,fy,fz,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_in,hfields_out &
#ifdef TWOCOMPONENT 
       ,auxfields_s,locauxfields_s &
#endif  
       ,forces_s)

      implicit none
      
      integer :: flip,flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
#ifdef MULTIHIT
	  real(kind=db), dimension(1:nx,1:ny,1:nz) :: ABCx,ABCy,ABCz
#endif
#ifdef WETTABILITY  
      real(kind=db) :: wettab_r,wettab_b  
#endif  
#ifdef TWOCOMPONENT 
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma  
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_s
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
#endif           
      real(kind=db) :: visc1,omega,fx,fy,fz
      
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_in,hfields_out
#ifdef TWOCOMPONENT 
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
#endif 
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      

      real(kind=db) :: press,u,v,w,pxx,pyy,pzz,pxy,pxz,pyz
      real(kind=db) :: opress,ou,ov,ow,opxx,opyy,opzz,opxy,opxz,opyz
      real(kind=db) :: mytemp,rhophi_loc,press_loc
      !real(kind=db) :: forcex,forcey,forcez,F_discr
  
      real(kind=db) :: fneq1,feq,fpost,uu,udotc
#ifdef TWOCOMPONENT
      real(kind=db) :: wet_loc
#endif
      real(kind=db) :: omega_loc,phi_loc,visc_loc
#ifdef SMAGORINSKI
	  real(kind=db) :: QQ,gdot_loc
#endif

      integer :: i,j,k,l,lopp
      integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      integer :: iii,jjj,kkk
      
      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      
      if(isfluid(i,j,k) .ne. -1)return
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      
      myblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
       
#ifdef TWOCOMPONENT	       
      phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	
#ifdef DENSRATIO
	  rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
	  rhophi_loc = 1.0_db !press_loc
#endif	

!	  forcex=force_s(ii,jj,kk,1,myblock)
!	  forcey=force_s(ii,jj,kk,2,myblock)
!	  forcez=force_s(ii,jj,kk,3,myblock)


      press=real(hfields_in(ii,jj,kk,1,myblock),kind=db)
      u=real(hfields_in(ii,jj,kk,2,myblock),kind=db)
      v=real(hfields_in(ii,jj,kk,3,myblock),kind=db)
      w=real(hfields_in(ii,jj,kk,4,myblock),kind=db)
      pxx=real(hfields_in(ii,jj,kk,5,myblock),kind=db)
      pyy=real(hfields_in(ii,jj,kk,6,myblock),kind=db)
      pzz=real(hfields_in(ii,jj,kk,7,myblock),kind=db)
      pxy=real(hfields_in(ii,jj,kk,8,myblock),kind=db)
      pxz=real(hfields_in(ii,jj,kk,9,myblock),kind=db)
      pyz=real(hfields_in(ii,jj,kk,10,myblock),kind=db)
      
      opress=real(hfields_out(ii,jj,kk,1,myblock),kind=db)
      ou=real(hfields_out(ii,jj,kk,2,myblock),kind=db)
      ov=real(hfields_out(ii,jj,kk,3,myblock),kind=db)
      ow=real(hfields_out(ii,jj,kk,4,myblock),kind=db)
      opxx=real(hfields_out(ii,jj,kk,5,myblock),kind=db)
      opyy=real(hfields_out(ii,jj,kk,6,myblock),kind=db)
      opzz=real(hfields_out(ii,jj,kk,7,myblock),kind=db)
      opxy=real(hfields_out(ii,jj,kk,8,myblock),kind=db)
      opxz=real(hfields_out(ii,jj,kk,9,myblock),kind=db)
      opyz=real(hfields_out(ii,jj,kk,10,myblock),kind=db)
	  
	  ! non-equilibrium second-order moments Pi^neq: hfields 5-10 minus u_a u_b
	  pxx=pxx - u*u 
	  pyy=pyy - v*v 
	  pzz=pzz - w*w 
	  pxy=pxy - u*v
	  pxz=pxz - u*w
	  pyz=pyz - v*w

#ifdef TWOCOMPONENT
	  !visc_loc it is used to store the local viscosity
	  visc_loc=(rho_r*visc1*phi_loc+(ONE-phi_loc)*visc2*rho_b)/rhophi_loc
#else
#ifdef SMAGORINSKI
	  visc_loc=visc1
#endif
#endif

#ifdef SMAGORINSKI
	  ! Smagorinsky closure nu_eff = visc_loc + smago_c2*|S|, |S| = sqrt(2 S:S), closed as the
	  ! generalized-Newtonian closure of ASTER-LB (commit b100bd63,
	  ! docs/numerics/ASTER_LB_R0_PI_NEQ_STRAIN_DERIVATION.md, sections 4-6). pxx..pyz hold
	  ! Pi_neq = a2 - u u of the force-shifted moments, so Pi_neq = -2 cs^2 tau S with tau, not tau - 1/2,
	  ! and no density factor, and QQ = Q = sqrt(Pi_neq:Pi_neq/2) = cs^2 tau |S|. The positive
	  ! root of |S| (cs^2/2 + visc_loc + smago_c2 |S|) = Q is taken in rationalised form (no
	  ! cancellation; defined for cs^2/2 + visc_loc > 0), then tau = nu_eff/cs^2 + 1/2.
	  ! Q = 0 or smago_c2 = 0 give tau0 = visc_loc/cs^2 + 1/2 exactly.
	  QQ=sqrt(HALF*(pxx*pxx + pyy*pyy + pzz*pzz + &
	   TWO*(pxy*pxy + pxz*pxz + pyz*pyz)))
	  omega_loc=HALF*cssq + visc_loc !it is cs^2/2 + visc_loc
	  gdot_loc=TWO*QQ/(omega_loc + sqrt(omega_loc*omega_loc + FOUR*smago_c2*QQ)) !it is |S|
	  omega_loc=(visc_loc + smago_c2*gdot_loc)*invcssq + HALF !it is tau
	  omega_loc=ONE/omega_loc !it is omega

#else
#ifdef TWOCOMPONENT
	  omega_loc=(visc_loc*invcssq + 0.5_db) !it is tau   !visc_loc it is used to store the local viscosity
	  omega_loc=1.0_db/omega_loc !it is omega
#else
	  omega_loc=omega
#endif
#endif

      

      ! links l arriving from a solid node: the upwind node x-c_l = x+c_opp(l) has isfluid = 0
      do l=1,nlinks
		  lopp=opp(l)
		  iii=i+ex(lopp)
		  jjj=j+ey(lopp)
		  kkk=k+ez(lopp)
		  if(isfluid(iii,jjj,kkk).ne.0) cycle 
		  feq=p(l)*(press)
		  fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		   + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	       + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		   + TWO*(dey(l)*dez(l))*pyz)
          ! F_discr = p(l)*(dex(l)*forcex &
           ! + dey(l)*forcey &
           ! + dez(l)*forcez)*invcssq
		  fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		  opress=opress + fpost
		  ou=ou + fpost*dex(l)
		  ov=ov + fpost*dey(l)
		  ow=ow + fpost*dez(l)
		  opxx=opxx + fpost*(dex(l)*dex(l)-cssq)
          opyy=opyy + fpost*(dey(l)*dey(l)-cssq)
          opzz=opzz + fpost*(dez(l)*dez(l)-cssq)
          opxy=opxy + fpost*dex(l)*dey(l)
          opxz=opxz + fpost*dex(l)*dez(l)
          opyz=opyz + fpost*dey(l)*dez(l)		  
      enddo
      

		 
	  hfields_out(ii,jj,kk,1,myblock)=real(opress,kind=strdb)
      hfields_out(ii,jj,kk,2,myblock)=real(ou,kind=strdb)
      hfields_out(ii,jj,kk,3,myblock)=real(ov,kind=strdb)
      hfields_out(ii,jj,kk,4,myblock)=real(ow,kind=strdb)
      hfields_out(ii,jj,kk,5,myblock)=real(opxx,kind=strdb)
      hfields_out(ii,jj,kk,6,myblock)=real(opyy,kind=strdb)
      hfields_out(ii,jj,kk,7,myblock)=real(opzz,kind=strdb)
      hfields_out(ii,jj,kk,8,myblock)=real(opxy,kind=strdb)
      hfields_out(ii,jj,kk,9,myblock)=real(opxz,kind=strdb)
      hfields_out(ii,jj,kk,10,myblock)=real(opyz,kind=strdb)
	              
     return

   endsubroutine LB_int_boundary_kernel   
#ifdef TWOCOMPONENT	    
   ! PHI_int_boundary_kernel: ghost value of phi on the solid nodes (isfluid = 0) with non-solid
   ! neighbours, imposing the contact angle wettab_r (degrees, from the fluid namelist; 90 = neutral
   ! wetting, the default). It reads phi (phifields 1), n and |grad phi| (auxfields 1-4) at a donor
   ! fluid node and overwrites phifields 1 on the solid node, following steps 1)-6) below.
   ! The face-wall nodes of the wall faces in bits (wetclosure_bits: nodes on exactly one wall face
   ! with a fluid inward neighbour) are skipped: face_wall_phi_ghost_kernel writes them. Edges,
   ! corners and obstacles keep this law.
   attributes(global) subroutine PHI_int_boundary_kernel(flop,nx,ny,nz,coords,isfluid &
    ,visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma &
    ,wettab_r,wettab_b &
#ifdef MONOD	
    ,mu_max,Ks &
#endif
    ,ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces &
       ,hfields_s,phifields_s,auxfields_s,locauxfields_s,forces_s,bits,lxg,lyg,lzg)

      implicit none
      integer, value :: bits,lxg,lyg,lzg
      integer :: flop,nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
     
      real(kind=db) :: wettab_r,wettab_b  
      real(kind=db) :: visc2,rho_r,rho_b,invrho_r,invrho_b,sharp_c,beta,kapp,tau_diff,sigma  
#ifdef MONOD
      real(kind=db) :: mu_max,Ks
#endif
      integer :: ntothfields,ntotphifields,ntotauxfields,ntotlocauxfields,ntotforces
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nhfields,nblocks_d) :: hfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nlocauxfields,nblocks_d) :: locauxfields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nforces,nblocks_d) :: forces_s
      
      integer :: i,j,k,l
      integer :: gi,gj,gk
      integer :: myblock,ii,jj,kk
      integer :: iii,jjj,kkk
      real(kind=db) :: grad_x,grad_y,grad_z,grad_parallel,modgrad,phi_fluid,phi_ghost
      real(kind=db) :: theta_rad,cot_theta
      integer :: oii,ojj,okk
      integer :: oxblock,oyblock,ozblock,omyblock
      real(kind=db) :: wettab_r_sub
      integer :: link_id
      
      real(db), parameter :: eps_norm   = 1.0e-14_db
	  real(db), parameter :: huge_cot   = 1.0e14_db
	  real(db), parameter :: inv_sqrt2  = 0.70710678118654752440_db
	  real(db), parameter :: inv_sqrt3  = 0.57735026918962576450_db
	  real(db), parameter :: half_val   = 0.5_db
	  real(db), parameter :: third_val  = 1.0_db/3.0_db
	  real(kind=db) :: link_shift_x,link_shift_y,link_shift_z,link_scale
	  real(kind=db) :: wall_nx,wall_ny,wall_nz,wall_norm,best_score
	  real(kind=db) :: best_shift_x,best_shift_y,best_shift_z
	  real(kind=db) :: link_score,grad_dot_wall
	  real(kind=db) :: grad_tan_x,grad_tan_y,grad_tan_z
	  real(kind=db) :: grad_bc_x,grad_bc_y,grad_bc_z
	  real(kind=db) :: grad_tan_mag,sin_theta,cos_theta,dphi_dn
      integer :: link_dist2,nei_x,nei_y,nei_z,donor_x,donor_y,donor_z
      logical :: found_donor
      integer :: fw,aw,sw
      integer, dimension(3) :: dw
    
      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      
      if(isfluid(i,j,k) .ne. 0)return
      
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k

      ! face-wall node of the closure (on one wall face, inward neighbour fluid): skip
      fw=face_plane_dir(gi,gj,gk,lxg,lyg,lzg,bits)
      if(fw/=0)then
        aw=(fw+1)/2
        sw=1
        if(mod(fw,2)==1)sw=-1
        dw(1)=i
        dw(2)=j
        dw(3)=k
        dw(aw)=dw(aw)-sw
        if(abs(isfluid(dw(1),dw(2),dw(3)))==1)return
      endif
      
      myblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z
	   
      wettab_r_sub=wettab_r
      
      phi_ghost=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	  ! ----------------------------------------------------
	  ! 1) Reconstruct local wall normal
	  ! ----------------------------------------------------
	  ! n_w = -sum_l s_l c_l over the non-solid neighbours x+c_l, with s_l = 1, 1/2, 1/3 for face,
	  ! edge and corner links; normalized, it points from the fluid into the solid
	  wall_nx = 0.0_db
	  wall_ny = 0.0_db
	  wall_nz = 0.0_db
	 
	  do link_id = 1, nlinks

		link_dist2 = ex(link_id)*ex(link_id) + ey(link_id)*ey(link_id) + ez(link_id)*ez(link_id)
		if (link_dist2 == 0) cycle

		nei_x = i + ex(link_id)
		nei_y = j + ey(link_id)
		nei_z = k + ez(link_id)

!		if (nei_x < 1 .or. nei_x > nx) cycle
!		if (nei_y < 1 .or. nei_y > ny) cycle
!		if (nei_z < 1 .or. nei_z > nz) cycle

		if (isfluid(nei_x,nei_y,nei_z) == 0) cycle

		if (link_dist2 == 1) then
		   link_scale = 1.0_db
		elseif (link_dist2 == 2) then
		   link_scale = half_val
		else
		   link_scale = third_val
		end if

		link_shift_x = -real(ex(link_id), db)
		link_shift_y = -real(ey(link_id), db)
		link_shift_z = -real(ez(link_id), db)

		wall_nx = wall_nx + link_scale*link_shift_x
		wall_ny = wall_ny + link_scale*link_shift_y
		wall_nz = wall_nz + link_scale*link_shift_z

	  end do

	  wall_norm = sqrt(wall_nx*wall_nx + wall_ny*wall_ny + wall_nz*wall_nz)
	  if (wall_norm < eps_norm) return

	  wall_nx = wall_nx / wall_norm
	  wall_ny = wall_ny / wall_norm
	  wall_nz = wall_nz / wall_norm

	  ! ----------------------------------------------------
	  ! 2) Choose donor: first prefer isfluid = -1
	  ! ----------------------------------------------------
	  ! donor: the fluid neighbour x+c_l (|isfluid| = 1) maximizing (-c_l.n_w)/|c_l|, i.e. the one
	  ! whose displacement to the solid node, best_shift = -c_l, is best aligned with n_w
	  best_score   = -1.0e30_db
	  donor_x      = 0
	  donor_y      = 0
	  donor_z      = 0
	  best_shift_x = 0.0_db
	  best_shift_y = 0.0_db
	  best_shift_z = 0.0_db
	  found_donor  = .false.
	 
	  do link_id = 1, nlinks

		link_dist2 = ex(link_id)*ex(link_id) + ey(link_id)*ey(link_id) + ez(link_id)*ez(link_id)
		if (link_dist2 == 0) cycle

		nei_x = i + ex(link_id)
		nei_y = j + ey(link_id)
		nei_z = k + ez(link_id)

		!if (nei_x < 1 .or. nei_x > nx) cycle
		!if (nei_y < 1 .or. nei_y > ny) cycle
		!if (nei_z < 1 .or. nei_z > nz) cycle

		if (abs(isfluid(nei_x,nei_y,nei_z)) /= 1) cycle

		if (link_dist2 == 1) then
		   link_scale = 1.0_db
		elseif (link_dist2 == 2) then
		   link_scale = inv_sqrt2
		else
		   link_scale = inv_sqrt3
		end if

		link_shift_x = -real(ex(link_id), db)
		link_shift_y = -real(ey(link_id), db)
		link_shift_z = -real(ez(link_id), db)

		link_score = (link_shift_x*wall_nx + link_shift_y*wall_ny + link_shift_z*wall_nz) * link_scale

		if (link_score > best_score) then
		   found_donor  = .true.
		   best_score   = link_score
		   donor_x      = nei_x
		   donor_y      = nei_y
		   donor_z      = nei_z
		   best_shift_x = link_shift_x
		   best_shift_y = link_shift_y
		   best_shift_z = link_shift_z
		end if

	  end do

	  ! fallback: skip when no neighbour is fluid. A donor in the halo (local index 0 or n+1) is
	  ! valid: it holds the exchanged data of the neighbour rank or of the periodic image; the halo
	  ! beyond a non-periodic global face is solid (LBFAST.f90) and is never a donor
	  if (.not. found_donor) return


	  ! ----------------------------------------------------
	  ! 3) phi and grad(phi) at donor fluid node
	  ! ----------------------------------------------------
	  oxblock=(donor_x+2*TILE_DIMx-1)/TILE_DIMx   
	  oyblock=(donor_y+2*TILE_DIMy-1)/TILE_DIMy     
	  ozblock=(donor_z+2*TILE_DIMz-1)/TILE_DIMz 
	  omyblock=(oxblock-1)+(oyblock-1)*nxblock_d+(ozblock-1)*nxyblock_d+1
	  oii=donor_x-oxblock*TILE_DIMx+2*TILE_DIMx
	  ojj=donor_y-oyblock*TILE_DIMy+2*TILE_DIMy
	  okk=donor_z-ozblock*TILE_DIMz+2*TILE_DIMz
	  phi_fluid = real(phifields_s(oii,ojj,okk,1,omyblock),kind=db)
	 
	  ! Estimate gradient parallel to wall
	  modgrad=real(auxfields_s(oii,ojj,okk,4,omyblock),kind=db) !modgrad
	  grad_x=real(auxfields_s(oii,ojj,okk,1,omyblock),kind=db)*modgrad !normx*modgrad
	  grad_y=real(auxfields_s(oii,ojj,okk,2,omyblock),kind=db)*modgrad !normy*modgrad
	  grad_z=real(auxfields_s(oii,ojj,okk,3,omyblock),kind=db)*modgrad !normz*modgrad    

	  ! ----------------------------------------------------
	  ! 4) Tangential component wrt wall normal
	  ! ----------------------------------------------------
	  grad_dot_wall = grad_x*wall_nx + grad_y*wall_ny + grad_z*wall_nz

	  grad_tan_x = grad_x - grad_dot_wall*wall_nx
	  grad_tan_y = grad_y - grad_dot_wall*wall_ny
	  grad_tan_z = grad_z - grad_dot_wall*wall_nz

	  grad_tan_mag = sqrt(grad_tan_x*grad_tan_x + grad_tan_y*grad_tan_y + grad_tan_z*grad_tan_z)

	  ! ----------------------------------------------------
	  ! 5) Impose contact angle
	  ! ----------------------------------------------------
	  ! ------------------------------------------------------------
	  ! Contact-angle coefficient: compute once
	  ! ------------------------------------------------------------
	  ! theta = 180 deg - wettab_r; the derivative along n_w is set to dphi/dn = -|grad_t phi| cot(theta)
	  ! and grad_bc = grad_t phi + (dphi/dn) n_w; cot(theta) = +-1e14 when |sin(theta)| < 1e-14
	  theta_rad = (180.0_db - wettab_r_sub) * pi_greek / 180.0_db
	  sin_theta = sin(theta_rad)
	  cos_theta = cos(theta_rad)

	  if (abs(sin_theta) < eps_norm) then
		   cot_theta = sign(huge_cot, cos_theta)
	  else
		   cot_theta = cos_theta / sin_theta
	  end if
	  dphi_dn = - grad_tan_mag * cot_theta

	  grad_bc_x = grad_tan_x + dphi_dn*wall_nx
	  grad_bc_y = grad_tan_y + dphi_dn*wall_ny
	  grad_bc_z = grad_tan_z + dphi_dn*wall_nz

	  ! ----------------------------------------------------
	  ! 6) Extrapolate from donor to solid node
	  ! ----------------------------------------------------
	  ! phi_ghost = phi_donor + grad_bc.(x_solid-x_donor) * 4 phi_old(1-phi_old), with phi_old the
	  ! current ghost value: the gradient term acts only where phi_old is interfacial (weight 1 at
	  ! phi_old = 0.5); for phi_old = 0 or 1 the donor value is copied. The result is clamped to [0,1].
	  phi_ghost = phi_fluid + (grad_bc_x*best_shift_x + grad_bc_y*best_shift_y + grad_bc_z*best_shift_z)*(4.0*phi_ghost*(1.0-phi_ghost))
	 
	  phi_ghost = max(0.0_db, min(1.0_db, phi_ghost))
	  phifields_s(ii,jj,kk,1,myblock)=real(phi_ghost,kind=strdb)

      
      return
      
   endsubroutine PHI_int_boundary_kernel
   
   ! face_plane_dir: face (1 x-rear gi=1, 2 x-front gi=lxg, 3 y-rear, 4 y-front, 5 z-rear gk=1,
   ! 6 z-front gk=lzg) among the wall faces set in bits that holds the global node (gi,gj,gk);
   ! 0 on none of them or on two or three (edges, corners). Keep identical to face_plane_dir_host
   ! (boundary_cds_module.f90). For face f: axis a = (f+1)/2, side s = -1 (f odd) or +1, wall
   ! normal n_w = s e_a (fluid -> solid), inward neighbour (donor) d = w - s e_a.
   attributes(device) integer function face_plane_dir(gi,gj,gk,lxg,lyg,lzg,bits)
      implicit none
      integer, value :: gi,gj,gk,lxg,lyg,lzg,bits
      integer :: f,nf
      f=0; nf=0
      if(iand(bits,1)/=0 .and. gi==1)  then; f=1; nf=nf+1; endif
      if(iand(bits,2)/=0 .and. gi==lxg)then; f=2; nf=nf+1; endif
      if(iand(bits,4)/=0 .and. gj==1)  then; f=3; nf=nf+1; endif
      if(iand(bits,8)/=0 .and. gj==lyg)then; f=4; nf=nf+1; endif
      if(iand(bits,16)/=0 .and. gk==1) then; f=5; nf=nf+1; endif
      if(iand(bits,32)/=0 .and. gk==lzg)then; f=6; nf=nf+1; endif
      face_plane_dir=0
      if(nf==1)face_plane_dir=f
   end function face_plane_dir

   ! node_tile: tile storage of the local node (i,j,k), halo nodes included: local indices
   ! (ii,jj,kk) and linear tile index mb (tiled layout of lb_cuda_auxfields_module.f90)
   attributes(device) subroutine node_tile(i,j,k,ii,jj,kk,mb)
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
   end subroutine node_tile

   ! face_wall_phi_ghost_kernel: phi ghost of the face-wall nodes w (solid, on one wall face of
   ! bits, inward neighbour d fluid), the characteristic law of ASTER-LB's wetting writer
   ! (phase_wetting_m: stage WR/embedded, with h = 1). For a planar interface phi = f(s - z cot
   ! theta), s along the tangential gradient direction t and z the height above the wall,
   ! phi(s, z-1) = phi(s + cot theta, z): the ghost is the donor-plane value at d + cot(theta) t,
   ! interpolated bilinearly on the donor plane (theta = wettab_r, the angle through phi = 1).
   !  - at 90 degrees (ineutral = 1) the exact donor copy (ASTER-LB planar shortcut);
   !  - t from the neutral predictor: the D3Q27 gradient at d with every non-fluid sample replaced
   !    by phi(d), tangential components only; |grad_t| <= 100 tiny gives the donor copy;
   !  - a non-fluid interpolation corner is dropped and the fluid weights renormalised; an empty
   !    support (sum of weights <= 100 eps) or a corner beyond the one-node halo (excluded by the
   !    |cot| < 1 guard) increments ninvalid and gives the donor copy (fail-closed counter);
   !  - no weight and no clamp on the ghost.
   ! It reads fluid nodes only (within one node of d, halo included) and writes face-wall nodes
   ! only, so there is no race. Arithmetic in db.
   attributes(global) subroutine face_wall_phi_ghost_kernel(nx,ny,nz,coords,isfluid,phifields_s, &
       bits,lxg,lyg,lzg,ineutral,cotv,ninvalid)
      implicit none
      integer :: nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_s
      integer, value :: bits,lxg,lyg,lzg,ineutral
      real(kind=db), value :: cotv
      integer :: ninvalid
      integer :: i,j,k,gi,gj,gk,f,a,s,b,c,m,dx,dy,dz,ib,ic,mb,mc,istat_d
      integer :: ii,jj,kk,mbk
      integer, dimension(3) :: w,d,x,cv
      real(kind=db) :: phid,smp,wq,gb,gc,gpar,obf,ocf,ab,ac,wb,wc,wsum,psum,ghost,p
      real(kind=db) :: p00,p10,p01,p11
      logical :: allfluid

      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      if(isfluid(i,j,k) /= 0)return
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      f=face_plane_dir(gi,gj,gk,lxg,lyg,lzg,bits)
      if(f==0)return
      a=(f+1)/2
      s=1
      if(mod(f,2)==1)s=-1
      b=1
      if(a==1)b=2
      c=3
      if(a==3)c=2
      w(1)=i
      w(2)=j
      w(3)=k
      d=w
      d(a)=d(a)-s
      if(abs(isfluid(d(1),d(2),d(3))) /= 1)return
      call node_tile(d(1),d(2),d(3),ii,jj,kk,mbk)
      phid=real(phifields_s(ii,jj,kk,1,mbk),kind=db)
      if(ineutral==1)then
        ghost=phid
      else
        ! neutral predictor at d: tangential components of the D3Q27 gradient
        gb=0.0_db
        gc=0.0_db
        do dz=-1,1
          do dy=-1,1
            do dx=-1,1
              m=abs(dx)+abs(dy)+abs(dz)
              if(m==0)cycle
              if(m==1)then
                wq=p1d3q27
              elseif(m==2)then
                wq=p2d3q27
              else
                wq=p3d3q27
              endif
              x(1)=d(1)+dx
              x(2)=d(2)+dy
              x(3)=d(3)+dz
              if(abs(isfluid(x(1),x(2),x(3)))==1)then
                call node_tile(x(1),x(2),x(3),ii,jj,kk,mbk)
                smp=real(phifields_s(ii,jj,kk,1,mbk),kind=db)
              else
                smp=phid
              endif
              cv(1)=dx
              cv(2)=dy
              cv(3)=dz
              gb=gb+wq*real(cv(b),kind=db)*smp
              gc=gc+wq*real(cv(c),kind=db)*smp
            enddo
          enddo
        enddo
        gb=3.0_db*gb
        gc=3.0_db*gc
        gpar=sqrt(gb*gb+gc*gc)
        if(gpar <= 100.0_db*tiny(1.0_db))then
          ghost=phid
        else
          obf=cotv*gb/gpar
          ocf=cotv*gc/gpar
          mb=floor(obf)
          mc=floor(ocf)
          ab=obf-real(mb,kind=db)
          ac=ocf-real(mc,kind=db)
          if(mb < -1 .or. mb > 0 .or. mc < -1 .or. mc > 0)then
            istat_d=atomicadd(ninvalid,1)
            ghost=phid
          else
            allfluid=.true.
            wsum=0.0_db
            psum=0.0_db
            p00=0.0_db
            p10=0.0_db
            p01=0.0_db
            p11=0.0_db
            do ic=0,1
              do ib=0,1
                x=d
                x(b)=d(b)+mb+ib
                x(c)=d(c)+mc+ic
                if(ib==1)then
                  wb=ab
                else
                  wb=1.0_db-ab
                endif
                if(ic==1)then
                  wc=ac
                else
                  wc=1.0_db-ac
                endif
                if(abs(isfluid(x(1),x(2),x(3)))==1)then
                  call node_tile(x(1),x(2),x(3),ii,jj,kk,mbk)
                  p=real(phifields_s(ii,jj,kk,1,mbk),kind=db)
                  wsum=wsum+wb*wc
                  psum=psum+wb*wc*p
                  if(ib==0 .and. ic==0)p00=p
                  if(ib==1 .and. ic==0)p10=p
                  if(ib==0 .and. ic==1)p01=p
                  if(ib==1 .and. ic==1)p11=p
                else
                  allfluid=.false.
                endif
              enddo
            enddo
            if(allfluid)then
              ghost=(1.0_db-ac)*((1.0_db-ab)*p00+ab*p10)+ac*((1.0_db-ab)*p01+ab*p11)
            elseif(wsum > 100.0_db*epsilon(1.0_db))then
              ghost=psum/wsum
            else
              istat_d=atomicadd(ninvalid,1)
              ghost=phid
            endif
          endif
        endif
      endif
      call node_tile(w(1),w(2),w(3),ii,jj,kk,mbk)
      phifields_s(ii,jj,kk,1,mbk)=real(ghost,kind=strdb)
   end subroutine face_wall_phi_ghost_kernel

   ! face_wall_aux_ghost_kernel: n and theta ghosts of the face-wall nodes w (same selection as
   ! face_wall_phi_ghost_kernel), written after compute_norm and before the auxfields halo
   ! exchange, so that div theta and the CSF curvature read them at the fluid nodes:
   !  - theta: tangential components copied from the donor d, normal component
   !    theta_a(w) = -theta_a(d) + s cflux (phi(w) - phi(d)), cflux = 2 tau_diff/sharp_c. Per
   !    node, the wall-phi terms of tau_diff lap(phi) cancel against those of -sharp_c div theta,
   !    so the wall-link terms of the diffusive and sharpening flux do not depend on the wall phi
   !    (the counterpart of ASTER-LB WR3; the planar half-way sharpening ghost of ASTER-LB moved
   !    by one plane). The wall phi still enters through n and theta at the fluid nodes and the
   !    advection gradient. The sum over the wall plane of the
   !    remaining lateral exchange vanishes with periodic tangential axes. At 90 degrees phi(w) =
   !    phi(d) and theta_a(w) = -theta_a(d).
   !  - n (CSF interface normal): n(w) = 2 n_face - n(d), n_face = sin(theta) t + cos(theta) n_w
   !    with t the tangential direction of n(d); n(d) copied when its tangential part is
   !    <= 100 eps (ASTER-LB capillary_m / phase_wetting_m, planar tolerance).
   ! |grad phi| (auxfields 4) is not written on the wall nodes (0 from the allocation).
   ! Launched on the previous-closure path only; on the link-closure path face_wall_n_ghost_kernel
   ! writes the n ghost alone (the host selects one of the two, one launch per call).
   attributes(global) subroutine face_wall_aux_ghost_kernel(nx,ny,nz,coords,isfluid,phifields_s, &
       auxfields_s,bits,lxg,lyg,lzg,sinv,cosv,cfluxv)
      implicit none
      integer :: nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_s
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      integer, value :: bits,lxg,lyg,lzg
      real(kind=db), value :: sinv,cosv,cfluxv
      integer :: i,j,k,gi,gj,gk,f,a,s,b,c,l
      integer :: di,dj,dk,dmb,wi,wj,wk,wmb
      integer, dimension(3) :: d
      real(kind=db), dimension(3) :: nd,thd,thg,nf,ng
      real(kind=db) :: phiw,phid,tmag

      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      if(isfluid(i,j,k) /= 0)return
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      f=face_plane_dir(gi,gj,gk,lxg,lyg,lzg,bits)
      if(f==0)return
      a=(f+1)/2
      s=1
      if(mod(f,2)==1)s=-1
      b=1
      if(a==1)b=2
      c=3
      if(a==3)c=2
      d(1)=i
      d(2)=j
      d(3)=k
      d(a)=d(a)-s
      if(abs(isfluid(d(1),d(2),d(3))) /= 1)return
      call node_tile(d(1),d(2),d(3),di,dj,dk,dmb)
      call node_tile(i,j,k,wi,wj,wk,wmb)
      do l=1,3
        nd(l)=real(auxfields_s(di,dj,dk,l,dmb),kind=db)
        thd(l)=real(auxfields_s(di,dj,dk,4+l,dmb),kind=db)
      enddo
      phiw=real(phifields_s(wi,wj,wk,1,wmb),kind=db)
      phid=real(phifields_s(di,dj,dk,1,dmb),kind=db)
      thg=thd
      thg(a)=-thd(a)+real(s,kind=db)*cfluxv*(phiw-phid)
      tmag=sqrt(nd(b)*nd(b)+nd(c)*nd(c))
      if(tmag > 100.0_db*epsilon(1.0_db))then
        nf(b)=sinv*nd(b)/tmag
        nf(c)=sinv*nd(c)/tmag
        nf(a)=real(s,kind=db)*cosv
        ng=2.0_db*nf-nd
      else
        ng=nd
      endif
      do l=1,3
        auxfields_s(wi,wj,wk,l,wmb)=real(ng(l),kind=strdb)
        auxfields_s(wi,wj,wk,4+l,wmb)=real(thg(l),kind=strdb)
      enddo
   end subroutine face_wall_aux_ghost_kernel

   ! face_wall_n_ghost_kernel: the n ghost of face_wall_aux_ghost_kernel alone (same selection
   ! and formula), for the link-closure path: the theta ghost is not written and theta and phi
   ! are not read, because phase_link_closure_kernel replaces lap phi and div theta of the fluid
   ! nodes next to a solid by link sums without the fluid-solid links, so no result of the step
   ! depends on theta on a solid node. The body is the n part of face_wall_aux_ghost_kernel.
   attributes(global) subroutine face_wall_n_ghost_kernel(nx,ny,nz,coords,isfluid,auxfields_s, &
       bits,lxg,lyg,lzg,sinv,cosv)
      implicit none
      integer :: nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nauxfields,nblocks_d) :: auxfields_s
      integer, value :: bits,lxg,lyg,lzg
      real(kind=db), value :: sinv,cosv
      integer :: i,j,k,gi,gj,gk,f,a,s,b,c,l
      integer :: di,dj,dk,dmb,wi,wj,wk,wmb
      integer, dimension(3) :: d
      real(kind=db), dimension(3) :: nd,nf,ng
      real(kind=db) :: tmag

      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      if(isfluid(i,j,k) /= 0)return
      gi=nx*coords(1)+i
      gj=ny*coords(2)+j
      gk=nz*coords(3)+k
      f=face_plane_dir(gi,gj,gk,lxg,lyg,lzg,bits)
      if(f==0)return
      a=(f+1)/2
      s=1
      if(mod(f,2)==1)s=-1
      b=1
      if(a==1)b=2
      c=3
      if(a==3)c=2
      d(1)=i
      d(2)=j
      d(3)=k
      d(a)=d(a)-s
      if(abs(isfluid(d(1),d(2),d(3))) /= 1)return
      call node_tile(d(1),d(2),d(3),di,dj,dk,dmb)
      call node_tile(i,j,k,wi,wj,wk,wmb)
      do l=1,3
        nd(l)=real(auxfields_s(di,dj,dk,l,dmb),kind=db)
      enddo
      tmag=sqrt(nd(b)*nd(b)+nd(c)*nd(c))
      if(tmag > 100.0_db*epsilon(1.0_db))then
        nf(b)=sinv*nd(b)/tmag
        nf(c)=sinv*nd(c)/tmag
        nf(a)=real(s,kind=db)*cosv
        ng=2.0_db*nf-nd
      else
        ng=nd
      endif
      do l=1,3
        auxfields_s(wi,wj,wk,l,wmb)=real(ng(l),kind=strdb)
      enddo
   end subroutine face_wall_n_ghost_kernel
   
   ! apply_lagrangian_phi_kernel: phase-mass correction of phi (llagrange; bcs3D
   ! phase_mass_correction), the site algebra of ASTER-LB's D3Q19 phase-mass projection
   ! (phase_mass_projection_site.inc): on every fluid node phi <- phi + lambda w with the weight
   ! w = max(0, phi(1-phi)), evaluated in real64 and rounded once to the storage kind. lambda is
   ! computed on the host from the global sums (bcs3D phase_sums); solid nodes are not touched.
   ! For a tanh profile dphi/dd = (4/W) phi(1-phi), so to first order in lambda the correction
   ! translates the interface by lambda W/4 along its normal.
   attributes(global) subroutine apply_lagrangian_phi_kernel(nx,ny,nz,coords,isfluid, &
       phifields_s,loc_lambda)

      implicit none
      integer :: nx,ny,nz
      integer, dimension(3) :: coords
      integer(kind=isf), dimension(1-nbuff:nx+nbuff,1-nbuff:ny+nbuff,1-nbuff:nz+nbuff) :: isfluid
      real(kind=strdb), dimension(TILE_DIMx,TILE_DIMy,TILE_DIMz,nphifields,nblocks_d) :: phifields_s
      real(kind=c_double), value :: loc_lambda
      
      integer :: i,j,k
      integer :: myblock,ii,jj,kk
      real(kind=c_double) :: p,w
    
      i = (blockIdx%x-1) * TILE_DIMx + threadIdx%x
      j = (blockIdx%y-1) * TILE_DIMy + threadIdx%y
      k = (blockIdx%z-1) * TILE_DIMz + threadIdx%z
      
      if(abs(isfluid(i,j,k)) /= 1)return
      
      myblock=blockIdx%x+blockIdx%y*nxblock_d+blockIdx%z*nxyblock_d+1
      
      ii=threadIdx%x
      jj=threadIdx%y
      kk=threadIdx%z

      p=real(phifields_s(ii,jj,kk,1,myblock),kind=c_double)
      w=max(0.0_c_double,p*(1.0_c_double-p))
      phifields_s(ii,jj,kk,1,myblock)=real(p+loc_lambda*w,kind=strdb)
    
      return
    
  end subroutine apply_lagrangian_phi_kernel
#endif
endmodule lb_cuda_boundary
