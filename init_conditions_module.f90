#include "defines.h"
module initial_condts

   use vars
   use mpi_template, only: coords,myoffset,sum_world_float,dostop,myrank, &
    pbc_x,pbc_y,pbc_z
   use stat_module, only: Ekin0,Ekin, &
#if defined(LAMBTEST) && defined(TWOCOMPONENT)   
    lamb_A,lamb_visc, &
#endif
    probe_loc
   implicit none

   ! What this build uses the input `radius` (and `width`) for, from the same macros as the chain
   ! of initial conditions of initial_conditions_all (check_input applies it, O13, 2026-12):
   ! - radius_ic: the analytic initial condition is made from radius: without DOBENCHMARK the two
   !   droplets of the generic condition; with DOBENCHMARK the benchmark sphere (the default and
   !   LAPLACE; with VELUNIFORMV only with two components, whose phi it sets), the Lamb spheroid,
   !   the capillary slab. It is needed only when that condition is the initial state of the run:
   !   a restart replaces it with the file, lreadinit with the RAW files.
   ! - radius_run: a diagnostic of every run uses radius, whatever the initial state: LAMBTEST (the
   !   theoretical period of compare_benchmark) and CAPILLARYWAVE (the frequency omega_depth of
   !   every row of capillary_wave.dat).
   ! - width_ic: the one-component benchmark sphere divides by width (fcut_tanh), which only
   !   two-component builds require; needed when that sphere is the initial state.
   ! radius_use names the role in the messages of check_input.
#if !defined(DOBENCHMARK)
   logical, parameter :: radius_ic=.true., radius_run=.false., width_ic=.false.
   character(len=*), parameter :: radius_use='the size of the two droplets of the generic '// &
    'initial condition'
#elif (defined(TAYLORGREEN) && !defined(TWOCOMPONENT)) || \
      (defined(TWOCOMPONENT) && defined(TWOPOISEUILLE)) || defined(POISEUILLE)
   logical, parameter :: radius_ic=.false., radius_run=.false., width_ic=.false.
   character(len=*), parameter :: radius_use='not used by this benchmark'
#elif defined(CAPILLARYWAVE) && defined(TWOCOMPONENT)
   logical, parameter :: radius_ic=.true., radius_run=.true., width_ic=.false.
   character(len=*), parameter :: radius_use='the half-thickness of the slab of CAPILLARYWAVE, '// &
    'also in the frequency of capillary_wave.dat'
#elif defined(LAMBTEST) && defined(TWOCOMPONENT)
   logical, parameter :: radius_ic=.true., radius_run=.true., width_ic=.false.
   character(len=*), parameter :: radius_use='the equivalent radius of the droplet of LAMBTEST, '// &
    'also in the theoretical period of the final comparison'
#elif defined(TWOCOMPONENT)
   logical, parameter :: radius_ic=.true., radius_run=.false., width_ic=.false.
   character(len=*), parameter :: radius_use='the radius of the benchmark droplet'
#elif defined(VELUNIFORMV)
   logical, parameter :: radius_ic=.false., radius_run=.false., width_ic=.false.
   character(len=*), parameter :: radius_use='not used by this benchmark'
#else
   logical, parameter :: radius_ic=.true., radius_run=.false., width_ic=.true.
   character(len=*), parameter :: radius_use='the radius of the benchmark sphere'
#endif

contains

   !---------------------------------------------------------------------------------------------
   ! initial_conditions_all: sets the initial moments in hfields_flip (1 = p*, 2-4 = u, v, w,
   ! 5-10 = second-order moments) and, with TWOCOMPONENT, phi in phifields_flip, on the nodes of
   ! the local subdomain; at the end both are copied to the flop buffers. The halos are filled
   ! later by the halo exchange in integrator. The tiled indices (ii,jj,kk,myblock) of the node
   ! (i,j,k) are computed as described in allocate_module.f90.
   !
   ! The fields are first set to zero and then to the two-droplet configuration below. With
   ! DOBENCHMARK (defined in the default defines.h) this is overwritten by the initial condition
   ! of the selected benchmark, or by the default sphere when no benchmark is selected.
   !---------------------------------------------------------------------------------------------
   subroutine initial_conditions_all
#ifdef MPI  
	  use mpi
#endif
      implicit none
      integer:: subchords(3)
      real(kind=db) :: dist1,dist2,sel1,sel2,dist
      real(kind=db),dimension(3) :: dist3d,dist3dout,invdim
      real(kind=db) :: fneq1,feq, rhophi_loc,visc_loc,lamb_visc_temp  
#if defined(POISEUILLE) || defined(TWOPOISEUILLE)        
      real(kind=db) :: H_pois,xc_pois,distabs, &
       coefL_pois,coefB_pois,coefR_pois,wleft,wright
#endif    
#ifdef LAMBTEST
      real(kind=db) :: myp2,xx,yy,zz,rr,costh,rloc,eta0  
      real(kind=db) :: myfreq,mu1,mu2,chi,myfreq_corr,myperiod
      real(kind=db), parameter :: lamb_ref_req= &
       (11.0_db*11.0_db*15.0_db)**(1.0_db/3.0_db)
      real(kind=db) :: lamb_rmin,lamb_rmax,lamb_req
#endif 
#ifdef CAPILLARYWAVE
      real(kind=db) :: wave_x,wave_y,wave_eta,wave_dy,wave_signed,wave_k
#endif
#ifdef INTERNAL_OBSTACLES
	integer :: line_number
	integer :: val, n, count
	integer :: fid
	character(len=256) :: line
	integer, allocatable :: buffer(:),ierr
#endif
    
    integer :: xblock,yblock,zblock,myblock,ii,jj,kk
    real(kind=db) :: tempphi,tempphi2,loc_u,loc_v,loc_w,loc_press,stdev
    ! lsphere: the benchmark sphere can be built (a positive finite radius and, with one
    ! component, width); check_input guarantees it when the sphere is the initial state
    logical :: lsphere
#if defined(TAYLORGREEN) && !defined(TWOCOMPONENT)
    real(kind=db) :: c2x,c2y,c2z,x,y,z
#endif      

    
    invdim(1) = ONE/real(lx,kind=db)
    invdim(2) = ONE/real(ly,kind=db)
    invdim(3) = ONE/real(lz,kind=db)
    ! the minimum image is taken along the periodic directions only: with a wall, the part of a
    ! sphere that lies beyond it must not reappear at the opposite wall (pbc_images leaves an
    ! axis with invdim = 0 unshifted)
    if(pbc_x==0)invdim(1) = ZERO
    if(pbc_y==0)invdim(2) = ZERO
    if(pbc_z==0)invdim(3) = ZERO
       
      !*************************************initial conditions ************************
      
      do k = 1, nz
		   gk = nz*coords(3) + k
		   zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
		   do j = 1, ny
			  gj = ny*coords(2) + j
			  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
			  do i = 1, nx
				 gi = nx*coords(1) + i
                 xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
      
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz               

                 hfields_flip(ii,jj,kk,1,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,2,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,3,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,4,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,5,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,6,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,7,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,8,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,9,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,10,myblock)=ZEROSTR
                 

#ifdef TWOCOMPONENT
				 
				 phifields_flip(ii,jj,kk,1,myblock)=ZEROSTR
				 
				 auxfields(ii,jj,kk,1,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,2,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,3,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,4,myblock)=ZEROSTR
#endif
              enddo
            enddo
        enddo

      ! Two droplets of radius `radius` centred at (lx/2-radius-7, ly/2, lz/2+radius-4) and
      ! (lx/2+radius+6, ly/2, lz/2-radius+3), with x velocity 0.02*(sel1-sel2), so that they move
      ! towards each other along x. Two components: phi is their indicator and p* = phi * 2 sigma/
      ! (radius rho cs^2), the Laplace pressure inside them. One component: there is no interface
      ! and no surface tension, so the two spheres only carry the velocity and p* = 0; radius is
      ! their size.
      ! Only with a positive finite radius. Otherwise this condition is not the initial state
      ! (check_input: a restart replaces it, lreadinit reads the fields, or a benchmark build sets
      ! its own condition below), the fields keep the zero state set above, and nothing is
      ! computed from radius: with radius = 0 the Laplace pressure divided by 0 (Inf and 0/0 =
      ! NaN, discarded later but computed, and trapped by a floating-point exception mask), with
      ! a non-finite radius every term was NaN.
      if(positive_finite(radius))then
		do k = 1, nz
		   gk = nz*coords(3) + k
		   zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
		   do j = 1, ny
			  gj = ny*coords(2) + j
			  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
			  do i = 1, nx
				 gi = nx*coords(1) + i
				 xblock=(i+2*TILE_DIMx-1)/TILE_DIMx

                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz   
                 
                 loc_press=ZERO
                 loc_u=ZERO
                 loc_v=ZERO
                 loc_w=ZERO  
                 
				 ! distances to the two centers
				 dist1 = sqrt( (real(gi,kind=db) - ((float(lx) / TWO) - radius-7))**2 + &
							   (real(gj,kind=db) - float(ly)/two )**2 + &
							   (real(gk,kind=db) - float(lz)/two - radius + 4 )**2 )

				 dist2 = sqrt( (real(gi,kind=db) - ((float(lx) / TWO) + radius+6))**2 + &
							   (real(gj,kind=db) - float(ly)/two )**2 + &
							   (real(gk,kind=db) - float(lz)/two + radius - 3)**2 )

				 ! individual smooth indicator fields (~1 inside, ~0 outside)
				 sel1 = 0.5_db + 0.5_db * tanh( (radius - dist1) / 2.0_db )
				 sel2 = 0.5_db + 0.5_db * tanh( (radius - dist2) / 2.0_db )

				 ! union of droplets: inside either -> take the larger (closer to 1)
				 
				 tempphi=max(sel1, sel2)
				 
#ifdef TWOCOMPONENT		
				 phifields_flip(ii,jj,kk,1,myblock)=real(tempphi,kind=strdb)               
#ifdef DENSRATIO
                 rhophi_loc=rho_r*tempphi+(ONE-tempphi)*rho_b
#else
                 rhophi_loc = 1.0_db
#endif	
#else
                 ! one component: the density is 1 (rhophi_loc was undefined here)
                 rhophi_loc = 1.0_db
#endif                
#ifdef TWOCOMPONENT
                ! Laplace pressure inside the droplets (radius > 0: the test above)
                tempphi2 = tempphi*(sigma*2.0_db)/radius/(rhophi_loc/3.0_db)
				loc_press = loc_press + tempphi2
#endif
				 
			    ! crisp velocity: uniform inside each core (phi~1 region)
				!if (sel1 > 0.1_db) then 
				loc_u = 0.02*sel1-0.02*sel2

                hfields_flip(ii,jj,kk,1,myblock)= real(loc_press,kind=strdb)
                hfields_flip(ii,jj,kk,2,myblock)=real(loc_u,kind=strdb)
                hfields_flip(ii,jj,kk,3,myblock)=real(loc_v,kind=strdb) 
                hfields_flip(ii,jj,kk,4,myblock)=real(loc_w,kind=strdb) 
                ! Second-order moments at equilibrium. The stored moments 5-10 are the Hermite
                ! coefficients a2_ab = sum_l (c_la c_lb - cs^2 delta_ab) f_l (lb_cuda_moments_module.f90),
                ! whose equilibrium is u_a u_b, with no p* term: u u + cs^2 p* delta_ab is the raw
                ! moment sum_l c_la c_lb f_l of the equilibrium, which the kernels never store. Until
                ! 2026-12 (O10-A) 5-7 held u u + cs^2 p*, an isotropic non-equilibrium stress cs^2 p*
                ! that decayed as (1 - omega)^n from the first step. u, v, w are taken as stored
                ! (rounded to the storage kind), so the state is the equilibrium of the stored
                ! velocity; the stored velocity is the first moment sum_l c_l f_l, to which the kernels
                ! add the half force inside every step (README.md, "Initial state and stored moments").
                loc_u=real(hfields_flip(ii,jj,kk,2,myblock),kind=db)
                loc_v=real(hfields_flip(ii,jj,kk,3,myblock),kind=db)
                loc_w=real(hfields_flip(ii,jj,kk,4,myblock),kind=db)
                hfields_flip(ii,jj,kk,5,myblock)=real(loc_u*loc_u,kind=strdb)
                hfields_flip(ii,jj,kk,6,myblock)=real(loc_v*loc_v,kind=strdb)
                hfields_flip(ii,jj,kk,7,myblock)=real(loc_w*loc_w,kind=strdb)
                hfields_flip(ii,jj,kk,8,myblock)=real(loc_u*loc_v,kind=strdb)
                hfields_flip(ii,jj,kk,9,myblock)=real(loc_u*loc_w,kind=strdb)
                hfields_flip(ii,jj,kk,10,myblock)=real(loc_v*loc_w,kind=strdb)                
                        
				!else if (sel2 > 0.1_db) then
				 ! u(i,j,k) = -0.01*sel2
				!else
				!  u(i,j,k) = 0.0_db
			    !endif
			  end do
		   end do
		end do
      endif
		


    

      ! Benchmark initial conditions: the fields are reset to zero and then set on the fluid nodes
      ! (|isfluid| = 1) according to the selected benchmark macro; solid nodes keep zero moments.
#if defined(DOBENCHMARK)


      do k = 1, nz
		   gk = nz*coords(3) + k
		   zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
		   do j = 1, ny
			  gj = ny*coords(2) + j
			  yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
			  do i = 1, nx
				 gi = nx*coords(1) + i
                 xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
      
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz         
                    

                 hfields_flip(ii,jj,kk,1,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,2,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,3,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,4,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,5,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,6,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,7,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,8,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,9,myblock)=ZEROSTR
                 hfields_flip(ii,jj,kk,10,myblock)=ZEROSTR
                 
                 
#ifdef TWOCOMPONENT
				 
				 phifields_flip(ii,jj,kk,1,myblock)=ZEROSTR
				 
				 auxfields(ii,jj,kk,1,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,2,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,3,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,4,myblock)=ZEROSTR
#endif
              enddo
            enddo
        enddo

       ! TG amplitude: free choice, but keep the Mach number low
       ! e.g. uwall = u0tg = 0.02_db or 0.05_db
       ! stdev: standard deviation of the Gaussian noise added to the Poiseuille velocity profiles.
       stdev=1.0e-3
       ! the benchmark sphere (the last branch of the chain below) divides by radius (the Laplace
       ! pressure) and, through fcut_tanh, by width
#ifdef TWOCOMPONENT
       lsphere=positive_finite(radius)
#else
       lsphere=positive_finite(radius) .and. positive_finite(width)
#endif

#if defined(LAMBTEST) && defined(TWOCOMPONENT)
       ! Preserve the Saito 11:11:15 aspect ratio while taking the
       ! equivalent radius, and therefore the resolution, from the input.
       lamb_req=radius
       lamb_rmin=radius*11.0_db/lamb_ref_req
       lamb_rmax=radius*15.0_db/lamb_ref_req
       lamb_A=uwall/lamb_req
       lamb_visc=ZERO
       lamb_visc_temp=ZERO
       ! Frequency of the n = 2 Lamb mode (density rho_r inside, rho_b outside), its viscous
       ! correction (chi), and the corresponding period, printed for reference.
       myfreq = sqrt(TWENTYFOUR*sigma / &
        (lamb_req**THREE * (TWO*rho_b + THREE*rho_r)))
       mu1  = rho_r*visc1
       mu2  = rho_b*visc2

       chi = 25.0_db*sqrt(mu1*mu2*rho_r*rho_b) / &
        (sqrt(TWO)*lamb_req*(TWO*rho_b + THREE*rho_r) * &
        (sqrt(mu1*rho_r) + sqrt(mu2*rho_b)))
       myfreq_corr = myfreq - HALF*chi*sqrt(myfreq) + &
        (ONE/FOUR)*chi**TWO

       myperiod = TWO*pi_greek/myfreq_corr
       
       if(myrank==0)then
          write(6,'(a,f20.10)')'LAMB: equivalent radius',lamb_req
          write(6,'(a,f20.10)')'LAMB: myfreq_corr',myfreq_corr
          write(6,'(a,f20.10)')'LAMB: myperiod',myperiod
       endif
#endif       
       
       ! Poiseuille benchmarks: flow along z with a profile across x, half-width H_pois and centre
       ! xc_pois. coefL_pois, coefR_pois and coefB_pois are the coefficients of the analytic two-layer
       ! profile, with fluid 1 (phi = 1) for x < xc_pois and fluid 2 for x > xc_pois.
#if defined(POISEUILLE) || defined(TWOPOISEUILLE)
#ifdef BOUNCE_BACK
       H_pois  = 0.5_db * real(lx-2,db)
#else
       H_pois  = 0.5_db * real(lx-1,db)
#endif
       xc_pois = 0.5_db * real(lx+1,db)
#endif

#if defined(TWOCOMPONENT) && defined(TWOPOISEUILLE)
#ifdef DENSRATIO
       coefB_pois = fz * H_pois * H_pois * (rho_r + rho_b) / &
                   (2.0_db * (rho_r*visc1 + rho_b*visc2))

       coefL_pois = fz * H_pois * rho_b * (visc1 - visc2) / &
                   (2.0_db * visc1 * (rho_r*visc1 + rho_b*visc2))

       coefR_pois = fz * H_pois * rho_r * (visc1 - visc2) / &
                   (2.0_db * visc2 * (rho_r*visc1 + rho_b*visc2))
#else
       coefB_pois = fz * H_pois * H_pois / (visc1 + visc2)

       coefL_pois = fz * H_pois * (visc1 - visc2) / &
                   (2.0_db * visc1 * (visc1 + visc2))

       coefR_pois = fz * H_pois * (visc1 - visc2) / &
                   (2.0_db * visc2 * (visc1 + visc2))
#endif
#endif
       do k=1,nz
          gk = nz*coords(3) + k
		  zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
          do j=1,ny
             gj=ny*coords(2)+j
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
             do i=1,nx
                gi=nx*coords(1)+i
                xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
                
                myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                kk=k-zblock*TILE_DIMz+2*TILE_DIMz  
                 
                 loc_press=ZERO
                 loc_u=ZERO
                 loc_v=ZERO
                 loc_w=ZERO  
                
                
                if(abs(isfluid(i,j,k)).eq.1)then
#if defined(TAYLORGREEN) && !defined(TWOCOMPONENT)
                  ! Taylor-Green vortex with amplitude uwall and wavelengths lx, ly, lz.
                  rhophi_loc = 1.0_db
                  ! global periodic coordinates
                  x = TWO*pi_greek * real(gi-1, db) / real(lx, db)
                  y = TWO*pi_greek * real(gj-1, db) / real(ly, db)
                  z = TWO*pi_greek * real(gk-1, db) / real(lz, db)

                  loc_u =  uwall * sin(x) * cos(y) * cos(z)
                  loc_v = -uwall * cos(x) * sin(y) * cos(z)
                  loc_w =  ZERO
                  
                  c2x = cos(TWO*x)
                  c2y = cos(TWO*y)
                  c2z = cos(TWO*z)

                  ! fluctuating hydrodynamic pressure with zero mean
                  loc_press = ((uwall*uwall/SIXTEEN) * (c2x + c2y) * (TWO + c2z))/(rhophi_loc*cssq)

#elif defined(TWOCOMPONENT) && defined(TWOPOISEUILLE)
               ! Two-layer Poiseuille flow: tanh interface of width `width` at x = xc_pois; inside the
               ! channel the analytic profiles of the two fluids, blended with phi, plus Gaussian noise.
               dist   = real(gi,db) - xc_pois
               distabs = abs(dist)
               tempphi=fcut_tanh(dist,ZERO,width)
               !tempphi = ONE - (0.5 + 0.5*TANH(2.0_db*(dist)/width))	
!               if (dist <= ZERO) then
!                  tempphi = ONE
!               else
!                  tempphi = ZERO
!               endif

#ifdef DENSRATIO
               rhophi_loc=rho_r*tempphi+(ONE-tempphi)*rho_b       
#endif

               if (distabs <= H_pois) then
                  !if (dist <= ZERO) then
                     wleft = -(fz/(2.0_db*visc1)) * dist*dist + &
                                 coefL_pois * dist + coefB_pois
                  !else
                     wright = -(fz/(2.0_db*visc2)) * dist*dist + &
                                 coefR_pois * dist + coefB_pois
                  !endif
                  loc_w=wleft*tempphi + (ONE-tempphi)*wright+ stdev*randgauss_CPU()   
               else
                  loc_w = ZERO
               endif


#elif defined(POISEUILLE)
                  rhophi_loc = ONE     
#ifdef POISEUILLESTARTREST
                  ! Force-validation case: start from a quiescent fluid and
                  ! let the body force develop the Poiseuille profile.
                  loc_w=ZERO
#else
                  ! Analytic parabolic profile plus Gaussian noise inside the channel, zero outside.
                  dist = real(gi,db) - xc_pois
                  distabs = abs(dist)
                  if (distabs <= H_pois) then
                    loc_w=(fz)/(TWO*visc1) * (H_pois*H_pois - dist*dist)+ stdev*randgauss_CPU()
                  else
                    loc_w=ZERO
                  endif
#endif
                  loc_press=ZERO
#elif defined(CAPILLARYWAVE) && defined(TWOCOMPONENT)

                  ! Canonical sinuous capillary wave. For this benchmark uwall
                  ! is the interface amplitude and radius is the slab
                  ! half-thickness.
                  ! phi = 1 inside the slab |y - center(2) - eta(x)| < radius (periodic in y), with
                  ! eta = uwall cos(2 pi x/lx); the fluid is at rest and p* = 0.
                  wave_x=real(gi,db)-HALF
                  wave_y=real(gj,db)-HALF
                  wave_k=TWO*pi_greek/real(lx,db)
                  wave_eta=uwall*cos(wave_k*wave_x)
                  wave_dy=modulo(wave_y-(center(2)+wave_eta)+HALF*real(ly,db), &
                   real(ly,db))-HALF*real(ly,db)
                  wave_signed=radius-abs(wave_dy)
                  tempphi=HALF*(ONE+tanh(TWO*wave_signed/width))

                  loc_u=ZERO
                  loc_v=ZERO
                  loc_w=ZERO
#ifdef DENSRATIO
                  rhophi_loc=rho_r*tempphi+(ONE-tempphi)*rho_b
#else
                  rhophi_loc=ONE
#endif
                  loc_press=ZERO

#elif defined(LAMBTEST) && defined(TWOCOMPONENT)


                  dist3d(1)=real(gi,kind=db)-center(1)
                  dist3d(2)=real(gj,kind=db)-center(2)
                  dist3d(3)=real(gk,kind=db)-center(3)
                  call pbc_images(invdim,dist3d,dist3dout)

                  ! Saito et al.: prolate spheroid with semi-axes
                  ! 11, 11 and 15. The same tanh profile used for the
                  ! static interface is applied to the ellipsoidal radius.
                  dist=lamb_rmin*sqrt( &
                   (dist3dout(1)/lamb_rmin)**TWO + &
                   (dist3dout(2)/lamb_rmin)**TWO + &
                   (dist3dout(3)/lamb_rmax)**TWO)
                  tempphi=fcut_tanh(dist,lamb_rmin,width)
                   
				  loc_u = ZERO
				  loc_v = ZERO
				  loc_w = ZERO
#ifdef DENSRATIO
                  rhophi_loc=rho_r*tempphi+(ONE-tempphi)*rho_b
#else
                  rhophi_loc = 1.0_db
#endif	

                  ! No spherical Laplace-pressure jump is imposed on
                  ! the initially prolate droplet.
                  loc_press=ZERO
                  
                  ! Mean kinematic viscosity weighted by phi (1-phi), that is over the interface; the sums are
                  ! reduced over all ranks after the loop.
                  visc_loc=(rho_r*visc1*tempphi+(1.0_db-tempphi)*visc2*rho_b)/rhophi_loc
                  
                  lamb_visc=lamb_visc+visc_loc*tempphi*(ONE-tempphi) 
                  lamb_visc_temp=lamb_visc_temp+tempphi*(ONE-tempphi)

#else
                   ! Default: sphere of radius `radius` centred at `center` (minimum-image
                   ! distance), with phi = 1 inside. TWOCOMPONENT: droplet with the Laplace pressure
                   ! p* = phi * 2 sigma/(radius rho cs^2), also used by LAPLACE. Single component:
                   ! fluid at rest with the pressure perturbation p* = 0.01 phi.
                   ! Only when the sphere can be built (lsphere, above); otherwise it is not the
                   ! initial state (check_input) and the node keeps the zero state.
                   !dist=sqrt((float(gi)-lx/TWO)**TWO + (float(gj)-ly/TWO)**TWO+(float(gk)-(lz/TWO)+1.5*radius)**TWO)
                   if(lsphere)then
                   dist3d(1)=real(gi,kind=db)-center(1)
                   dist3d(2)=real(gj,kind=db)-center(2)
                   dist3d(3)=real(gk,kind=db)-center(3)
                   call pbc_images(invdim,dist3d,dist3dout)
                   
                   dist=sqrt(dist3dout(1)**TWO + dist3dout(2)**TWO + dist3dout(3)**TWO)
                   
                   tempphi=ONE*fcut_tanh(dist,radius,width)
                   
#ifdef TWOCOMPONENT
                   phifields_flip(ii,jj,kk,1,myblock)=real(tempphi,kind=strdb)
#ifdef DENSRATIO
                   rhophi_loc=rho_r*tempphi+(ONE-tempphi)*rho_b
#else
                   rhophi_loc = 1.0_db
#endif				  

                  tempphi2 = tempphi*(sigma*TWO)/radius/(rhophi_loc*cssq)
				  loc_press = loc_press + tempphi2
				  loc_w=ZERO!fcut(dist,radius-width*0.5,radius+width*0.5)*uwall !   - fcut(dist2,radius-width*0.5,radius+width*0.5)*HALF*uwall
 !                if(gi==lx/2 .and. gj==ly/2 .and. gk==lz/2)phi(i,j,k)=ONE		 
#else				  
 
                  !if(gi==lx/2 .and. gj==ly/2 .and. gk==lz/2)then
                  !if(gi.le.lx/4+2 .and. gi.ge.lx/4-2 .and. gj.le.ly/4+2 .and. gj.ge.ly/4-2 .and. gk.le.lz/3+2 .and. gk.ge.lz/3-2)then
                   loc_press = loc_press + 0.01_db*tempphi
                  !endif
                  loc_w=ZERO!fcut(dist,radius-width*0.5,radius+width*0.5)*uwall !   - fcut(dist2,radius-width*0.5,radius+width*0.5)*HALF*uwall

#endif
                   else
                   tempphi=ZERO
                   endif
#endif

                ! VELUNIFORMV: w = uwall and p* = 0, overriding the values above (u and v are kept).
#ifdef VELUNIFORMV
                loc_press=ZERO
                loc_w=uwall        
#endif

                ! Second-order moments at equilibrium: u_a u_b.
                hfields_flip(ii,jj,kk,1,myblock)= real(loc_press,kind=strdb)
                hfields_flip(ii,jj,kk,2,myblock)=real(loc_u,kind=strdb)
                hfields_flip(ii,jj,kk,3,myblock)=real(loc_v,kind=strdb) 
                hfields_flip(ii,jj,kk,4,myblock)=real(loc_w,kind=strdb) 
                hfields_flip(ii,jj,kk,5,myblock)=real(loc_u*loc_u,kind=strdb)
                hfields_flip(ii,jj,kk,6,myblock)=real(loc_v*loc_v,kind=strdb)
                hfields_flip(ii,jj,kk,7,myblock)=real(loc_w*loc_w,kind=strdb)
                hfields_flip(ii,jj,kk,8,myblock)=real(loc_u*loc_v,kind=strdb)
                hfields_flip(ii,jj,kk,9,myblock)=real(loc_u*loc_w,kind=strdb)
                hfields_flip(ii,jj,kk,10,myblock)=real(loc_v*loc_w,kind=strdb)  

#ifdef TWOCOMPONENT
				 
				 phifields_flip(ii,jj,kk,1,myblock)=real(tempphi,kind=strdb)
				 
				 auxfields(ii,jj,kk,1,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,2,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,3,myblock)=ZEROSTR
				 auxfields(ii,jj,kk,4,myblock)=ZEROSTR
#endif
           
                endif
                !if(j==jprobe .and. k==kprobe)write(6,*)'initial velocity', i,loc_w
             enddo
          enddo
       enddo
#if defined(LAMBTEST) && defined(TWOCOMPONENT)
       call sum_world_float(lamb_visc)
       call sum_world_float(lamb_visc_temp)
       lamb_visc=lamb_visc/lamb_visc_temp
#endif


#endif

      ! INTERNAL_OBSTACLES with TWOCOMPONENT: phi on the solid nodes is set later, by
      ! fill_solid_phi (below), called by the integrator after the first halo exchange of phi,
      ! so that the fill reads the fluid neighbours on the other ranks too.

      ! MULTIHIT: the ABC forcing is set by setup_abc_forcing (below), called by the main program
      ! after this routine at every start. (A commented block here, written for the arrays of the
      ! code before the tiled layout, set a different, non-Beltrami field in single precision and
      ! was never active: O9, 2026-12.)


     ! Both buffers start from the same state (hfields_flop is read at the first step for the
     ! velocity of the previous step, see moments_LB_cuda).
     hfields_flop=hfields_flip
#ifdef TWOCOMPONENT
     phifields_flop=phifields_flip
#endif     
     
   endsubroutine
   
   !---------------------------------------------------------------------------------------------
   ! fill_solid_phi (INTERNAL_OBSTACLES with TWOCOMPONENT): initial phi on the solid nodes. Called
   ! by the integrator before the time loop, unless the initial field is read from files
   ! (lreadinit, which sets every node), after a halo exchange of phi and the update of the host
   ! copy of phifields_flip. Every owned solid node gets the mean of phi on its fluid neighbours
   ! over the links of the lattice, with weights 1, 1/sqrt(2) and 1/sqrt(3) for links of length 1,
   ! sqrt(2) and sqrt(3). The neighbours are those inside the global box (1..lx, 1..ly, 1..lz, no
   ! periodic image), owned or in the one-node halo, so the value does not depend on the rank
   ! layout; on one rank they are the neighbours inside the sub-domain, as before. (Up to 7e6193f
   ! the fill ran in initial_conditions_all, before any halo exchange, over the neighbours inside
   ! the local sub-domain only, so a solid node next to a rank boundary started with another value
   ! than on one rank.) A solid node with no fluid or wall neighbour (inside an obstacle thicker
   ! than two nodes) gets phi = 0. No fluid stencil reads it, but the kernels compute its
   ! relaxation rate from it; with the former 0/0 the NaN reached the moments of the whole obstacle
   ! block in frames, dumps and restart files. Both buffers get the value (they hold the same
   ! initial field). At a restart restart_load later overwrites both buffers with the stored ones.
   ! The target of the phase-mass correction is taken afterwards from the fluid nodes (bcs3D
   ! phase_mass_seed).
   !---------------------------------------------------------------------------------------------
   subroutine fill_solid_phi
      implicit none
#if defined(INTERNAL_OBSTACLES) && defined(TWOCOMPONENT)
      integer :: i,j,k,gi,gj,gk,xblock,yblock,zblock,myblock,ii,jj,kk,link_dist2
      integer :: oii,ojj,okk,link_id,nei_x,nei_y,nei_z
      integer :: oxblock,oyblock,ozblock,omyblock
      real(kind=db) :: tempphi,tempphi2,link_scale
      real(db), parameter :: inv_sqrt2  = 0.70710678118654752440_db
      real(db), parameter :: inv_sqrt3  = 0.57735026918962576450_db

      do k=1,nz
         gk = nz*coords(3) + k
         zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
         do j=1,ny
            gj = ny*coords(2) + j
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            do i=1,nx
               gi = nx*coords(1) + i
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz
               if(isfluid(i,j,k).eq.0)then
                 tempphi=ZERO
                 tempphi2=ZERO
                 do link_id = 1, nlinks
                   link_dist2 = ex(link_id)*ex(link_id) + ey(link_id)*ey(link_id) + ez(link_id)*ez(link_id)
                   if (link_dist2 == 0) cycle
                   ! neighbour inside the global box; nei_x = 0 or nx+1 is a halo node
                   if (gi+ex(link_id) < 1 .or. gi+ex(link_id) > lx) cycle
                   if (gj+ey(link_id) < 1 .or. gj+ey(link_id) > ly) cycle
                   if (gk+ez(link_id) < 1 .or. gk+ez(link_id) > lz) cycle
                   nei_x = i + ex(link_id)
                   nei_y = j + ey(link_id)
                   nei_z = k + ez(link_id)
                   if (isfluid(nei_x,nei_y,nei_z) == 0) cycle
                   if (link_dist2 == 1) then
                     link_scale = 1.0_db
                   elseif (link_dist2 == 2) then
                     link_scale = inv_sqrt2
                   else
                     link_scale = inv_sqrt3
                   end if
                   oxblock=(nei_x+2*TILE_DIMx-1)/TILE_DIMx
                   oyblock=(nei_y+2*TILE_DIMy-1)/TILE_DIMy
                   ozblock=(nei_z+2*TILE_DIMz-1)/TILE_DIMz
                   omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
                   oii=nei_x-oxblock*TILE_DIMx+2*TILE_DIMx
                   ojj=nei_y-oyblock*TILE_DIMy+2*TILE_DIMy
                   okk=nei_z-ozblock*TILE_DIMz+2*TILE_DIMz
                   tempphi = tempphi + link_scale*real(phifields_flip(oii,ojj,okk,1,omyblock),kind=db)
                   tempphi2 = tempphi2 + link_scale
                 enddo
                 ! no non-solid neighbour (inside a thick obstacle): phi = 0 instead of 0/0
                 if(tempphi2>ZERO)then
                   tempphi=tempphi/tempphi2
                 else
                   tempphi=ZERO
                 endif
                 phifields_flip(ii,jj,kk,1,myblock)=real(tempphi,kind=strdb)
                 phifields_flop(ii,jj,kk,1,myblock)=real(tempphi,kind=strdb)
               endif
            enddo
         enddo
      enddo
#endif
   end subroutine fill_solid_phi

#ifdef MULTIHIT
   !---------------------------------------------------------------------------------------------
   ! setup_abc_forcing (MULTIHIT): the Arnold-Beltrami-Childress acceleration (per unit mass) of
   ! the turbulence forcing, ABCx, ABCy, ABCz on the owned nodes (1:nx,1:ny,1:nz), set once at
   ! start-up (fresh start, lreadinit and restart alike: it is static), before the data region of
   ! the integrator copies the arrays to the device. Formula and parameterization of accLB
   ! (docs/HIT_ABC.md there, the hit_abc case of ASTER-LB), O9 (2026-12):
   !    a_x = abc_ampl [abc_a sin(k z) + abc_c cos(k y)]
   !    a_y = abc_ampl [abc_b sin(k x) + abc_a cos(k z)]
   !    a_z = abc_ampl [abc_c sin(k y) + abc_b cos(k x)]
   ! with k = 2 pi abc_mode and x = (gi-1)/lx, y = (gj-1)/ly, z = (gk-1)/lz from the global
   ! indices, so that the field does not depend on the decomposition. Revision 2 of the forcing
   ! (2026-12-31, docs/RESTART.md): abc_field_module.f90 evaluates it from integer phases with
   ! IEEE additions and multiplications in a fixed order, without the host sin and cos, so that
   ! every host compiler, option and decomposition gives the same bits; real64, in the order of
   ! accLB, rounded once to the kind of the arrays. Revision 1 (O9, up to 955c3c8) called the
   ! host sin and cos, whose last bits depend on the compiler, its options and its run time.
   ! Divergence free; on a cubic box (one wavenumber 2 pi abc_mode/l on the three axes) a
   ! Beltrami field, curl a = (2 pi abc_mode/l) a, which injects helicity. The moment kernels add
   ! rho a to the force of every fluid node (lb_cuda_moments_module.f90): an acceleration, the
   ! same for both components of a two-component flow (accLB weights it by phi^2 rho instead, a
   ! different configuration). Every node gets the value, solid or fluid (the kernels read the
   ! fluid ones).
   subroutine setup_abc_forcing
      use, intrinsic :: iso_fortran_env, only: r8 => real64
      use abc_field, only: abc_field_set
      implicit none
      ! the 0-based global index of the first owned node is nx*coords(1) along x (and so on); the
      ! inputs (kind db) are widened to real64 exactly, as in revision 1
      call abc_field_set(ABCx,ABCy,ABCz,nx*coords(1),ny*coords(2),nz*coords(3),lx,ly,lz, &
       real(abc_ampl,r8),real(abc_a,r8),real(abc_b,r8),real(abc_c,r8),abc_mode)
      ! (the phase of a node along an axis of length l is the integer mod(abc_mode*(g-1), l),
      ! so the angle 2 pi j/l is exact; the field is a function of the global node, the five
      ! inputs and the box, never of the decomposition or of the order of the loops)
      ! abc_field_set builds three temporary 2-D tables of the block (the combinations of the y-z,
      ! x-z and x-y phases, real64), copies them into the three arrays and frees them before it
      ! returns: no array of the size of the domain is added, and the work is nx + ny + nz phases
      ! and ny nz + nx nz + nx ny combinations per rank, below the cost of revision 1.
      ! The same bits on every host compiler and option (tests/abc_field_check.sh, 2026-12-31),
      ! so a restart on another host continues the field of the writer. The accuracy is the one
      ! measured by those tests (abc_field_module.f90), not a bound proved for every input.
      ! Subnormal values, possible only with inputs near the underflow threshold, depend on the
      ! flush-to-zero setting of the host build. The restart file records the five inputs
      ! (scalar ids 56-60), not the field.
   end subroutine setup_abc_forcing
#endif

    ! Minimum-image displacement in the periodic box; aaa holds 1/lx, 1/ly, 1/lz, or 0 along a
    ! non-periodic direction (no image there).
    subroutine pbc_images(aaa,xxs,xout)
      real(kind=db), dimension(3), intent(in) :: aaa,xxs
      real(kind=db), dimension(3), intent(out) :: xout
      
      xout(1) = xxs(1) - real(lx,kind=db)*nint(aaa(1)*xxs(1)) 
      xout(2) = xxs(2) - real(ly,kind=db)*nint(aaa(2)*xxs(2)) 
      xout(3) = xxs(3) - real(lz,kind=db)*nint(aaa(3)*xxs(3)) 
      
    end subroutine
   

endmodule
