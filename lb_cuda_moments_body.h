! lb_cuda_moments_body.h: the body of the eight moment kernels of lb_cuda_moments_module.f90 (moments_LB_kernel,
! moments_LB_kernel_int and the six face kernels), included by each of them after the lines that compute the node
! (i,j,k) and its storage tile myblock and position (ii,jj,kk), and the return of the nodes that are not fluid. The
! eight kernels had the same body written eight times; the text below is the one of moments_LB_kernel.

                  ! p* = p/(rho cs^2)
		  press_loc=real(hfields_s(ii,jj,kk,1,myblock),kind=db)
			 
#ifdef TWOCOMPONENT
		  phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
		  lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
          ! interface mask 2 sqrt(phi(1-phi)), zero outside 0 < phi < 1: it is 1 at phi = 1/2 and vanishes
          ! in the bulk phases; it weights the pressure and viscous forces below
!          mymask=ONE-HALF*(ONE-tanh((phi_loc-0.015_db)/(HALF*0.005_db)))
!          mymask=    HALF*(ONE-tanh((phi_loc-0.995_db)/(HALF*0.005_db)))*mymask
          mymask=sqrt(max(ZERO,FOUR*phi_loc*(ONE-phi_loc)))
#endif
                  ! body force rho*(fx,fy,fz); with BUOYANCY_FORCING (rho - (rho_r+rho_b)/2)*(fx,fy,fz), i.e.
                  ! relative to the mean density of the two components; rho = 1 without DENSRATIO
#ifdef DENSRATIO
		  rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#ifdef BUOYANCY_FORCING   
		  forcex=(rhophi_loc-(rho_r+rho_b)*HALF)*fx !0.0_db
		  forcey=(rhophi_loc-(rho_r+rho_b)*HALF)*fy !0.0_db
		  forcez=(rhophi_loc-(rho_r+rho_b)*HALF)*fz !0.0_db	
#else
		  forcex=rhophi_loc*fx !(rhophi_loc-(rho_r+rho_b)*HALF)*fx !0.0_db
		  forcey=rhophi_loc*fy !(rhophi_loc-(rho_r+rho_b)*HALF)*fy !0.0_db
		  forcez=rhophi_loc*fz !(rhophi_loc-(rho_r+rho_b)*HALF)*fz !0.0_db
#endif
#else
		  rhophi_loc = 1.0_db !press_loc
		  forcex=fx !0.0_db
		  forcey=fy !0.0_db
		  forcez=fz !0.0_db
#endif	
			 
#ifdef TWOCOMPONENT		
		   
		  ! Selectable capillary force: geometric CSF or Jacqmin chemical potential.
                  ! grad(phi) = n |grad(phi)| (auxfields 1-3 and 4), also used for grad(rho) below
		  mytemp=real(auxfields_s(ii,jj,kk,4,myblock),kind=db) !modgrad
		  gradfix=real(auxfields_s(ii,jj,kk,1,myblock),kind=db)*mytemp !normx*modgrad
		  gradfiy=real(auxfields_s(ii,jj,kk,2,myblock),kind=db)*mytemp !normy*modgrad
		  gradfiz=real(auxfields_s(ii,jj,kk,3,myblock),kind=db)*mytemp !normz*modgrad

                  ! CSF: forces_s holds sigma*curvature*grad(phi), curvature = -div(n), written by
                  ! compute_csf_force_kernel. Otherwise mu*grad(phi), with the chemical potential
                  ! mu = 4 beta phi (phi-1)(phi-1/2) - kapp lap(phi), beta = 12 sigma/width,
                  ! kapp = 3 sigma width/2 (Lauricella et al. 2025, Eq. (3))
#ifdef CSF
		  forcex=forcex+real(forces_s(ii,jj,kk,1,myblock),kind=db)
		  forcey=forcey+real(forces_s(ii,jj,kk,2,myblock),kind=db)
		  forcez=forcez+real(forces_s(ii,jj,kk,3,myblock),kind=db)
#else
                  ! mu: on the link-closure path (plcmu = 1) with the Laplacian closed by the wall
                  ! ghosts (lapmu_s), since slot 1 holds the link-closed Laplacian next to the solids
                  ! and is read again below; on the previous-closure path slot 1, read above
                  if(plcmu==1)lap_phi_loc=real(lapmu_s(ii,jj,kk,myblock),kind=db)
		  forcex = forcex + &
                   (4.0_db*beta*phi_loc*(phi_loc-1.0_db)*(phi_loc-0.5_db) - kapp*lap_phi_loc)*gradfix
		  forcey = forcey + &
                   (4.0_db*beta*phi_loc*(phi_loc-1.0_db)*(phi_loc-0.5_db) - kapp*lap_phi_loc)*gradfiy
		  forcez = forcez + &
                   (4.0_db*beta*phi_loc*(phi_loc-1.0_db)*(phi_loc-0.5_db) - kapp*lap_phi_loc)*gradfiz
                  if(plcmu==1)lap_phi_loc=real(locauxfields_s(ii,jj,kk,1,myblock),kind=db)
#endif
				
				   				   

                  ! REPULSIVE_FLUX: force rho*(rho J), each component of rho J limited to magnitude 1e-3,
                  ! where J (locauxfields 6-8) is the repulsive flux between facing interfaces of a thin
                  ! film, computed by repulsive_flux_normal_kernel
#ifdef REPULSIVE_FLUX
                  mytemp=real(locauxfields_s(ii,jj,kk,6,myblock),kind=db)*rhophi_loc 
                  if(abs(mytemp)>1.0d-3) mytemp=1.0d-3*sign(1.0,mytemp)!mytemp*0.1_db
                  forcex=forcex + mytemp*rhophi_loc
		  
                  mytemp=real(locauxfields_s(ii,jj,kk,7,myblock),kind=db)*rhophi_loc 
                  if(abs(mytemp)>1.0d-3) mytemp=1.0d-3*sign(1.0,mytemp)!mytemp*0.1_db
                  forcey=forcey + mytemp*rhophi_loc
		  
                  mytemp=real(locauxfields_s(ii,jj,kk,8,myblock),kind=db)*rhophi_loc 
                  if(abs(mytemp)>1.0d-3) mytemp=1.0d-3*sign(1.0,mytemp)!mytemp*0.1_db
                  forcez=forcez + mytemp*rhophi_loc
#endif
#endif


                  ! MULTIHIT: forcing field (ABCx, ABCy, ABCz) per unit mass, multiplied by rho
#if defined(MULTIHIT)   
                  forcex=forcex + rhophi_loc*ABCx(i,j,k) !+ AAA*sin(k_zero*gk) + AAA*sin(k_zero*gj)  
                  forcey=forcey + rhophi_loc*ABCy(i,j,k) !+ AAA*sin(k_zero*gi) + AAA*sin(k_zero*gk)
                  forcez=forcez + rhophi_loc*ABCz(i,j,k) !+ AAA*sin(k_zero*gj) + AAA*sin(k_zero*gi) 	
#endif
                  
#ifdef DENSRATIO				  
		  ! pressure and viscous forces
				  
                  ! grad(rho) = (rho_r-rho_b) grad(phi). Pressure force -p* cs^2 grad(rho), Eq. (18) of the
                  ! article: grad(p) = rho cs^2 grad(p*) + p* cs^2 grad(rho), and the equilibrium written in
                  ! terms of p* accounts only for the first term
                  gradrhox=(rho_r-rho_b)*gradfix
                  gradrhoy=(rho_r-rho_b)*gradfiy
                  gradrhoz=(rho_r-rho_b)*gradfiz
				  
                  forcex=forcex - mymask* &
                   press_loc*cssq*gradrhox   !+ (rhophi_loc-(rho_r+rho_b)*HALF)*fx
                  forcey=forcey - mymask* &
                   press_loc*cssq*gradrhoy   !+ (rhophi_loc-(rho_r+rho_b)*HALF)*fy
                  forcez=forcez - mymask* &
                   press_loc*cssq*gradrhoz   !+ (rhophi_loc-(rho_r+rho_b)*HALF)*fz
		  !! from this point I compute the force terms that depend on the velocity
		  !! these terms should be not included in force arrays since they must be computed with the updated velocity
		  !! at the end of this subroutine
#endif
		  
                  ! tforce: velocity-independent part of the force; the velocity-dependent terms are added
                  ! to it below, evaluated with the updated velocity
                  tforcex=forcex
                  tforcey=forcey
                  tforcez=forcez

                  ! predictor: velocity-dependent terms evaluated with the velocity of the previous time step
                  u_loc=real(hfields_old(ii,jj,kk,2,myblock),kind=db) !velocity
                  v_loc=real(hfields_old(ii,jj,kk,3,myblock),kind=db)
                  w_loc=real(hfields_old(ii,jj,kk,4,myblock),kind=db)       
                 
				  
                  ! viscous force -mymask*(nu/(tau cs^2)) Pi_neq.grad(rho), with Pi_neq = a2 - u u the
                  ! non-equilibrium second-order moment (Eq. (19) of the article, Eq. (16) of Kumar et al.,
                  ! Phys. Fluids 31, 072103 (2019)). To leading order Pi_neq = -tau cs^2 (grad u + grad u^T),
                  ! so the force is nu (grad u + grad u^T).grad(rho). Local kinematic viscosity
                  ! nu = (rho_r visc1 phi + rho_b visc2 (1-phi))/rho and tau = nu/cs^2 + 1/2. Here a2 is the
                  ! moment after streaming and u the velocity of the previous step.
#ifdef DENSRATIO 
                  pxx=real(hfields_s(ii,jj,kk,5,myblock),kind=db)
                  pyy=real(hfields_s(ii,jj,kk,6,myblock),kind=db)
                  pzz=real(hfields_s(ii,jj,kk,7,myblock),kind=db)
                  pxy=real(hfields_s(ii,jj,kk,8,myblock),kind=db)
                  pxz=real(hfields_s(ii,jj,kk,9,myblock),kind=db)
                  pyz=real(hfields_s(ii,jj,kk,10,myblock),kind=db)   
                               
                  !1-2
                  !*1
                  ! 2nd order
                  pxx=pxx - u_loc*u_loc
                  pyy=pyy - v_loc*v_loc
                  pzz=pzz - w_loc*w_loc
                  pxy=pxy - u_loc*v_loc
                  pxz=pxz - u_loc*w_loc
                  pyz=pyz - v_loc*w_loc

		  visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc
				  
                  tau_loc=(visc_loc*invcssq + HALF) !this is a tau
				  
		  forcex=forcex - mymask* &
		   (visc_loc/(tau_loc*cssq))*(pxx*gradrhox + pxy*gradrhoy + pxz*gradrhoz)
		  forcey=forcey - mymask* &
		   (visc_loc/(tau_loc*cssq))*(pyy*gradrhoy + pxy*gradrhox + pyz*gradrhoz)
		  forcez=forcez - mymask* &
		   (visc_loc/(tau_loc*cssq))*(pzz*gradrhoz + pxz*gradrhox + pyz*gradrhoy)
#endif	
                  !I compute the new velocities
                  ! first moment after streaming plus half the predictor force per unit mass, u + F/(2 rho)
                  ! (Eq. (14) of the article)
                  u_loc=real(hfields_s(ii,jj,kk,2,myblock),kind=db) !velocity
                  v_loc=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
                  w_loc=real(hfields_s(ii,jj,kk,4,myblock),kind=db)  
					 
                  ! INTERFACE_INCOMP (defined with DENSRATIO): interfacial force F_a = -q u of Kumar et al.,
                  ! Phys. Fluids 31, 072103 (2019), Eqs. (17)-(18), with q = (rho_r-rho_b)*(tau_diff lap(phi)
                  ! - sharp_c div(theta)) = drho/dt + div(rho u), the density change due to the diffusive and
                  ! sharpening terms of the phase-field equation. As in Eq. (18) there, the velocity is
                  ! (u + F/(2 rho))/(1 - q/(2 rho)); F_a is then evaluated with this velocity and added to the
                  ! predictor force and to tforce.
#if defined(INTERFACE_INCOMP) && defined(DENSRATIO)
                  mytemp= -sharp_c*real(locauxfields_s(ii,jj,kk,2,myblock),kind=db)
                  u_loc = u_loc + 0.5_db*forcex/(rhophi_loc)
                  v_loc = v_loc + 0.5_db*forcey/(rhophi_loc)
                  w_loc = w_loc + 0.5_db*forcez/(rhophi_loc)
				  
                  u_loc = u_loc/ &
                   (1.0_db - 0.5_db*(rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)/rhophi_loc )
				  
                  v_loc = v_loc/ &
                   (1.0_db - 0.5_db*(rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)/rhophi_loc ) 
				  
                  w_loc = w_loc/ &
                   (1.0_db - 0.5_db*(rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)/rhophi_loc ) 

                  tforcex= tforcex - &
                   (rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)*u_loc
                  tforcey= tforcey - &
                   (rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)*v_loc
                  tforcez= tforcez - &
                   (rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)*w_loc
					 
                  forcex=forcex - &
                   (rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)*u_loc
					 
                  forcey=forcey - &
                   (rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)*v_loc
					 
                  forcez=forcez - &
                   (rho_r-rho_b)*(tau_diff*lap_phi_loc + mytemp)*w_loc
                  
#else
                  u_loc = u_loc + 0.5_db*forcex/rhophi_loc
                  v_loc = v_loc + 0.5_db*forcey/rhophi_loc
                  w_loc = w_loc + 0.5_db*forcez/rhophi_loc
#endif
                  
                  hfields_s(ii,jj,kk,2,myblock)=real(u_loc,kind=strdb) !put the new velocity in hfields_s
                  hfields_s(ii,jj,kk,3,myblock)=real(v_loc,kind=strdb)
                  hfields_s(ii,jj,kk,4,myblock)=real(w_loc,kind=strdb)           
                                    

!regularized 
                  pxx=real(hfields_s(ii,jj,kk,5,myblock),kind=db)
                  pyy=real(hfields_s(ii,jj,kk,6,myblock),kind=db)
                  pzz=real(hfields_s(ii,jj,kk,7,myblock),kind=db)
                  pxy=real(hfields_s(ii,jj,kk,8,myblock),kind=db)
                  pxz=real(hfields_s(ii,jj,kk,9,myblock),kind=db)
                  pyz=real(hfields_s(ii,jj,kk,10,myblock),kind=db)
                  
                  ! forcing term of the second-order moments, a2 = a2 + (u F + F u)/(2 rho), with the updated
                  ! velocity and the predictor force
                  pxx=pxx + forcex*u_loc/rhophi_loc
                  pyy=pyy + forcey*v_loc/rhophi_loc
                  pzz=pzz + forcez*w_loc/rhophi_loc
                  pxy=pxy + HALF*(forcey*u_loc+forcex*v_loc)/rhophi_loc
                  pxz=pxz + HALF*(forcez*u_loc+forcex*w_loc)/rhophi_loc
                  pyz=pyz + HALF*(forcez*v_loc+forcey*w_loc)/rhophi_loc

                  hfields_s(ii,jj,kk,5,myblock)=real(pxx,kind=strdb)
                  hfields_s(ii,jj,kk,6,myblock)=real(pyy,kind=strdb)
                  hfields_s(ii,jj,kk,7,myblock)=real(pzz,kind=strdb)
                  hfields_s(ii,jj,kk,8,myblock)=real(pxy,kind=strdb)
                  hfields_s(ii,jj,kk,9,myblock)=real(pxz,kind=strdb)
                  hfields_s(ii,jj,kk,10,myblock)=real(pyz,kind=strdb)              
                  
                  
                  ! corrector: viscous force evaluated with the updated velocity and second-order moments,
                  ! added to tforce
#if defined(DENSRATIO)	
		  
                  pxx=pxx - u_loc*u_loc 
                  pyy=pyy - v_loc*v_loc
                  pzz=pzz - w_loc*w_loc 
                  pxy=pxy - u_loc*v_loc
                  pxz=pxz - u_loc*w_loc
                  pyz=pyz - v_loc*w_loc
                  
                  tforcex = tforcex - mymask* &
                   (visc_loc/(tau_loc*cssq))*(pxx*gradrhox + pxy*gradrhoy + pxz*gradrhoz)
                  tforcey = tforcey - mymask* &
                   (visc_loc/(tau_loc*cssq))*(pyy*gradrhoy + pxy*gradrhox + pyz*gradrhoz)
                  tforcez = tforcez - mymask* &
                   (visc_loc/(tau_loc*cssq))*(pzz*gradrhoz + pxz*gradrhox + pyz*gradrhoy)
#endif  
        
                  ! corrected total force for the fused collide-and-stream kernel, which divides it by rho;
                  ! with CSF it replaces the capillary force read above
                  forces_s(ii,jj,kk,1,myblock)=real(tforcex,kind=strdb)
		          forces_s(ii,jj,kk,2,myblock)=real(tforcey,kind=strdb)
		          forces_s(ii,jj,kk,3,myblock)=real(tforcez,kind=strdb)
