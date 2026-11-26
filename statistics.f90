#include "defines.h"
!     Module stat_module: diagnostics of the benchmark cases selected in defines.h. The open_ and
!     print_ routines write time series of benchmark observables (kinetic energy, interface
!     positions, Laplace pressure jump, capillary-wave amplitude), mostly computed from the output
!     arrays rhoprint, pressprint and velprint and reduced over the MPI ranks; compare_benchmark
!     compares the results with analytical solutions at the end of the run; probe_loc prints the
!     moments of the probe node.
module stat_module

   use vars
   use mpi_template, only : sum_world_farr,coords,myoffset,sum_world_float, &
    dostop,myrank,doerror,nprocs,skip_myoffset
   
   implicit none
   
   ! kinetic energy per node, mean of |u|^2/2, at the current and at the initial step (Taylor-Green)
   real(kind=db) :: Ekin,Ekin0
#ifdef CAPILLARYWAVE
   ! total phase mass at the first sample, and amplitude and step of the previous sample
   real(kind=db) :: capwave_mass0=-ONE
   real(kind=db) :: capwave_eta_previous=ZERO
   integer :: capwave_step_previous=0
#endif
#if defined(LAMBTEST) && defined(TWOCOMPONENT)   
   ! interface positions along x and z on the two sides of the droplet, as phi (1-phi) weighted
   ! coordinates (and the sums of the weights), droplet diameters, midpoints and deformation
   real(kind=db) :: pos_x_int_left=ZERO
   real(kind=db) :: pos_x_int_node_left=ZERO
   real(kind=db) :: pos_x_int_right=ZERO
   real(kind=db) :: pos_x_int_node_right=ZERO
   real(kind=db) :: pos_z_int_left=ZERO
   real(kind=db) :: pos_z_int_node_left=ZERO
   real(kind=db) :: pos_z_int_right=ZERO
   real(kind=db) :: pos_z_int_node_right=ZERO
   real(kind=db) :: lamb_z,lamb_cm_z,lamb_x,lamb_cm_x
   real(kind=db) :: lamb_dosc,lamb_A,lamb_visc
#endif
#ifdef LAPLACE
   ! interface positions along x, droplet radius, and density, p* and pressure inside and outside
   real(kind=db) :: pos_x_int_left=ZERO
   real(kind=db) :: pos_x_int_node_left=ZERO
   real(kind=db) :: pos_x_int_right=ZERO
   real(kind=db) :: pos_x_int_node_right=ZERO   
   real(kind=db) :: lamb_x,lamb_cm_x,laplace_rad
   real(kind=db) :: rhophi_in,pstar_in,p_in
   real(kind=db) :: rhophi_out,pstar_out,p_out
   real(kind=db) :: delta_p,laplace_rad
   real(kind=db) :: sigma_eff  
#endif
contains
#ifdef CAPILLARYWAVE
   ! Projection of the y component of the CSF force on cos(k x), k = 2 pi/lx, compared with the
   ! theoretical value -2 sigma k^2 A for the two interfaces of the slab, where uwall holds the
   ! initial amplitude A. Written to capillary_force_projection.dat.
   subroutine print_capillary_force_projection
      implicit none
      real(kind=db) :: force_y_cos,force_y_mode,force_y_theory,wave_x,wave_k
      integer :: xblock,yblock,zblock,myblock,ii,jj,kk

      ! This diagnostic is called immediately after the CSF kernel.  Copying the
      ! force array is deliberately restricted to the first capillary-wave step.
      !$acc update self(forces)
      force_y_cos=ZERO
      wave_k=TWO*pi_greek/real(lx,db)
      do k=1,nz
         do j=1,ny
            do i=1,nx
               gi=nx*coords(1)+i
               wave_x=real(gi,db)-HALF
               xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz
               force_y_cos=force_y_cos+real(forces(ii,jj,kk,2,myblock),db)*cos(wave_k*wave_x)
            enddo
         enddo
      enddo
      call sum_world_float(force_y_cos)

      ! Fourier coefficient after integrating through y and averaging over x,z.
      force_y_mode=TWO*force_y_cos/real(lx*lz,db)
      ! The periodic slab has two interfaces with the same displacement mode.
      force_y_theory=-TWO*sigma*wave_k**TWO*uwall
      if(myrank==0)then
         open(unit=143,file='capillary_force_projection.dat',action='write',status='replace')
         write(143,'(a)')'# step Fy_cos_mode Fy_theory ratio'
         write(143,'(i10,3es24.15)')step,force_y_mode,force_y_theory, &
          force_y_mode/force_y_theory
         close(143)
      endif
   end subroutine print_capillary_force_projection

   ! Capillary-wave diagnostics: one line of capillary_wave.dat per call; lopen = .true. at the first
   ! call opens the file and stores the reference values. rhoprint holds phi (PRINTPHI), radius the
   ! slab half-thickness h and center(2) the y coordinate of the slab center. lappend (with lopen,
   ! at a restart): only the reference mass is stored, no file is opened and no line written; the
   ! first rate after the restart is written as 0.
   subroutine print_capillary_wave(myio,lopen,lappend)
      implicit none
      integer, intent(in) :: myio
      logical, intent(in) :: lopen,lappend
      real(kind=db) :: mass,mcos,msin,eta_cos,eta_sin,mass_error
      real(kind=db) :: interface_weight,velocity_cos,weight_sum,velocity_mode,eta_rate
      real(kind=db) :: wave_x,wave_y,wave_dy,wave_k,omega_depth

      mass=ZERO
      mcos=ZERO
      msin=ZERO
      velocity_cos=ZERO
      weight_sum=ZERO
      wave_k=TWO*pi_greek/real(lx,db)
      do k=1,nzskip
         do j=1,nyskip
            gj=(j+skip_myoffset(2))*stepskip
            wave_y=real(gj,db)-HALF
            wave_dy=modulo(wave_y-center(2)+HALF*real(ly,db),real(ly,db))-HALF*real(ly,db)
            do i=1,nxskip
               gi=(i+skip_myoffset(1))*stepskip
               wave_x=real(gi,db)-HALF
               mass=mass+real(rhoprint(i,j,k),db)
               mcos=mcos+wave_dy*real(rhoprint(i,j,k),db)*cos(wave_k*wave_x)
               msin=msin+wave_dy*real(rhoprint(i,j,k),db)*sin(wave_k*wave_x)
               interface_weight=FOUR*real(rhoprint(i,j,k),db)* &
                (ONE-real(rhoprint(i,j,k),db))/width
               velocity_cos=velocity_cos+interface_weight* &
                real(velprint(2,i,j,k),db)*cos(wave_k*wave_x)
               weight_sum=weight_sum+interface_weight
            enddo
         enddo
      enddo
      call sum_world_float(mass)
      call sum_world_float(mcos)
      call sum_world_float(msin)
      call sum_world_float(velocity_cos)
      call sum_world_float(weight_sum)
      ! For a slab of thickness 2h whose center line is displaced by eta cos(k x), sum dy phi cos(k x)
      ! divided by sum phi is eta/2, with dy the periodic distance from center(2): eta_cos (eta_sin) is
      ! the amplitude of the cos(k x) (sin(k x)) displacement. velocity_mode is the cos(k x) amplitude
      ! of v_y weighted by the interface indicator 4 phi (1-phi)/width.
      eta_cos=TWO*mcos/max(mass,tiny(ONE))
      eta_sin=TWO*msin/max(mass,tiny(ONE))
      velocity_mode=TWO*velocity_cos/max(weight_sum,tiny(ONE))
      if(lopen)then
         capwave_mass0=mass
         capwave_eta_previous=eta_cos
         capwave_step_previous=step
         eta_rate=ZERO
         if(lappend)then
            ! restart: no previous sample of this run
            capwave_step_previous=-1
            return
         endif
      else
         if(capwave_step_previous<0)then
            eta_rate=ZERO
         else
            eta_rate=(eta_cos-capwave_eta_previous)/real(step-capwave_step_previous,db)
         endif
         capwave_eta_previous=eta_cos
         capwave_step_previous=step
      endif
      mass_error=(mass-capwave_mass0)/max(abs(capwave_mass0),tiny(ONE))
      ! inviscid frequency of the capillary wave for the finite depth h:
      ! sqrt(sigma k^3 tanh(k h)/(rho_r + rho_b))
      omega_depth=sqrt(sigma*wave_k**THREE/(rho_r+rho_b)*tanh(wave_k*radius))

      if(myrank==0)then
         if(lopen)open(unit=myio,file='capillary_wave.dat',action='write',status='replace')
         write(myio,'(i10,8es24.15)')step,eta_cos,eta_sin,mass,mass_error,wave_k,omega_depth, &
          eta_rate,velocity_mode
         call flush(myio)
      endif
   end subroutine print_capillary_wave
#endif
   
   ! Taylor-Green vortex: initial kinetic energy per node Ekin0 from velprint (mean over the sampled
   ! nodes of each rank, then over the ranks); rank 0 opens taylorgreen.dat. With lappend (at a
   ! restart) only the reference is computed: the file is opened after the restart file has been
   ! loaded (open_benchmark_append).
   subroutine open_taylorgreen(myio,lappend)
   
      implicit none
      
      integer, intent(in) :: myio
      logical, intent(in) :: lappend
      
         Ekin0=ZERO
         do k=1,nzskip
            do j=1,nyskip
               do i=1,nxskip  
                 Ekin0=Ekin0+real((velprint(1,i,j,k)**TWO + velprint(2,i,j,k)**TWO + &
                  velprint(3,i,j,k)**TWO),kind=db)   
               enddo
            enddo
         enddo   
         Ekin0=HALF*Ekin0/real(nxskip*nyskip*nzskip,kind=db)
         call sum_world_float(Ekin0)  
         Ekin0=Ekin0/real(nprocs,kind=db)
         if(myrank==0 .and. (.not. lappend))then
           open(unit=myio,file='taylorgreen.dat',action='write',status='replace')
           !write(myio,'(i12,2es20.10)') 0, ONE, ZERO
         endif
      
      
      
   end subroutine open_taylorgreen
   
   ! Writes step, E/E0 and log(E/E0) to taylorgreen.dat, with E computed as Ekin0.
   subroutine print_taylorgreen(myio)
   
      implicit none
      
      integer, intent(in) :: myio
         
               Ekin=ZERO
               do k=1,nzskip
                 do j=1,nyskip
                   do i=1,nxskip  
                     Ekin=Ekin+real((velprint(1,i,j,k)**TWO + velprint(2,i,j,k)**TWO + &
                      velprint(3,i,j,k)**TWO),kind=db)   
                   enddo
                 enddo
               enddo   
               Ekin=HALF*Ekin/real(nxskip*nyskip*nzskip,kind=db)
               call sum_world_float(Ekin)
               Ekin=Ekin/real(nprocs,kind=db)
               if(myrank==0)then
                 write(myio,'(i12,2es20.10)') step, Ekin/Ekin0, log(Ekin/Ekin0)
                 call flush(myio)
               endif
               
   end subroutine print_taylorgreen
#ifdef LAPLACE   
   ! Laplace test (static droplet). rhoprint holds phi and pressprint the variable p*. The interface
   ! positions along the line y = ly/2, z = lz/2 are the averages of x weighted by phi (1-phi), which
   ! peaks at the interface, over the left and the right half of the domain; the radius is the
   ! distance of the right interface from their midpoint. The pressure p = rho(phi) cs^2 p* is taken
   ! at the droplet center (inside) and at the probe node (outside), and sigma_eff = (p_in - p_out) R/2
   ! from the Laplace law Delta p = 2 sigma/R. open_laplace also opens laplace.dat (not with
   ! lappend, at a restart: open_benchmark_append), and print_laplace also writes p_in and p_out.
   subroutine open_laplace(myio,lappend)
   
      implicit none
      
      integer, intent(in) :: myio
      logical, intent(in) :: lappend
      integer :: subchords(3)
      
         gj=ly/2
         gk=lz/2
         pos_x_int_left=ZERO
         pos_x_int_node_left=ZERO
         ! only the rank that owns the global node (gi,gj,gk) adds its value; i, j, k index the output
         ! arrays, sampled every stepskip nodes; the sums are then reduced over the ranks
         do gi=1,lx/2
           subchords(1)=(gi-1)/nx
           subchords(2)=(gj-1)/ny
           subchords(3)=(gk-1)/nz
           if(all(subchords==coords))then
             i=gi/stepskip-skip_myoffset(1)
             j=gj/stepskip-skip_myoffset(2)
             k=gk/stepskip-skip_myoffset(3)
             pos_x_int_left=pos_x_int_left+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
             pos_x_int_node_left=pos_x_int_node_left+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))
           endif
         enddo
         pos_x_int_right=ZERO
         pos_x_int_node_right=ZERO
         do gi=lx/2+1,lx
           subchords(1)=(gi-1)/nx
           subchords(2)=(gj-1)/ny
           subchords(3)=(gk-1)/nz
           if(all(subchords==coords))then
             i=gi/stepskip-skip_myoffset(1)
             j=gj/stepskip-skip_myoffset(2)
             k=gk/stepskip-skip_myoffset(3)   
             pos_x_int_right=pos_x_int_right+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
             pos_x_int_node_right=pos_x_int_node_right+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))        
           endif
         enddo
        call sum_world_float(pos_x_int_left)
        call sum_world_float(pos_x_int_node_left)
        call sum_world_float(pos_x_int_right)
        call sum_world_float(pos_x_int_node_right)
        pos_x_int_left=pos_x_int_left/pos_x_int_node_left
        pos_x_int_right=pos_x_int_right/pos_x_int_node_right  
        
        lamb_x=pos_x_int_right-pos_x_int_left
        lamb_cm_x=HALF*(pos_x_int_right+pos_x_int_left)
        
        laplace_rad = pos_x_int_right-lamb_cm_x
        
        gi=nint(center(1));gj=nint(center(2));gk=nint(center(3))
        subchords(1)=(gi-1)/nx
        subchords(2)=(gj-1)/ny
        subchords(3)=(gk-1)/nz
        pstar_in=ZERO 
        rhophi_in=ZERO       
        if(all(subchords==coords))then
          i=gi/stepskip-skip_myoffset(1)
          j=gj/stepskip-skip_myoffset(2)
          k=gk/stepskip-skip_myoffset(3)
          pstar_in=pressprint(i,j,k)
          rhophi_in=rhoprint(i,j,k)
          rhophi_in=rho_r*rhophi_in+(ONE-rhophi_in)*rho_b
        endif
        call sum_world_float(pstar_in)
        call sum_world_float(rhophi_in)
        gi=iprobe;gj=jprobe;gk=kprobe
        subchords(1)=(gi-1)/nx
        subchords(2)=(gj-1)/ny
        subchords(3)=(gk-1)/nz
        pstar_out=ZERO    
        rhophi_out=ZERO   
        if(all(subchords==coords))then
          i=gi/stepskip-skip_myoffset(1)
          j=gj/stepskip-skip_myoffset(2)
          k=gk/stepskip-skip_myoffset(3)
          pstar_out=pressprint(i,j,k)
          rhophi_out=rhoprint(i,j,k)
          rhophi_out=rho_r*rhophi_out+(ONE-rhophi_out)*rho_b
        endif
        call sum_world_float(pstar_out)
        call sum_world_float(rhophi_out)
        p_in  = rhophi_in  * cssq * pstar_in
        p_out = rhophi_out  * cssq * pstar_out
        delta_p   = p_in - p_out
        sigma_eff = delta_p * laplace_rad * HALF
        
        if(myrank==0 .and. (.not. lappend))then
           open(unit=myio,file='laplace.dat',action='write',status='replace')
           write(myio,'(i8,3g16.8)')step,sigma_eff,delta_p,laplace_rad
           call flush(myio)
        endif  
      
      
      
   end subroutine open_laplace
   
   subroutine print_laplace(myio)
   
      implicit none
      
      integer, intent(in) :: myio
      integer :: subchords(3)
         
      		     gj=ly/2
		         gk=lz/2
		         pos_x_int_left=ZERO
		         pos_x_int_node_left=ZERO
		         do gi=1,lx/2
		           subchords(1)=(gi-1)/nx
		           subchords(2)=(gj-1)/ny
		           subchords(3)=(gk-1)/nz
		           if(all(subchords==coords))then
		             i=gi/stepskip-skip_myoffset(1)
		             j=gj/stepskip-skip_myoffset(2)
		             k=gk/stepskip-skip_myoffset(3)
		             pos_x_int_left=pos_x_int_left+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
		             pos_x_int_node_left=pos_x_int_node_left+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))
		           endif
		         enddo
		         pos_x_int_right=ZERO
		         pos_x_int_node_right=ZERO
		         do gi=lx/2+1,lx
		           subchords(1)=(gi-1)/nx
		           subchords(2)=(gj-1)/ny
		           subchords(3)=(gk-1)/nz
		           if(all(subchords==coords))then
		             i=gi/stepskip-skip_myoffset(1)
		             j=gj/stepskip-skip_myoffset(2)
		             k=gk/stepskip-skip_myoffset(3)   
		             pos_x_int_right=pos_x_int_right+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
		             pos_x_int_node_right=pos_x_int_node_right+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))        
		           endif
		         enddo
		        call sum_world_float(pos_x_int_left)
		        call sum_world_float(pos_x_int_node_left)
		        call sum_world_float(pos_x_int_right)
		        call sum_world_float(pos_x_int_node_right)
		        pos_x_int_left=pos_x_int_left/pos_x_int_node_left
		        pos_x_int_right=pos_x_int_right/pos_x_int_node_right  
		        
		        lamb_x=pos_x_int_right-pos_x_int_left
		        lamb_cm_x=HALF*(pos_x_int_right+pos_x_int_left)
		        
		        laplace_rad = pos_x_int_right-lamb_cm_x
		        
		        gi=nint(center(1));gj=nint(center(2));gk=nint(center(3))
		        subchords(1)=(gi-1)/nx
		        subchords(2)=(gj-1)/ny
		        subchords(3)=(gk-1)/nz
		        pstar_in=ZERO  
		        rhophi_in=ZERO      
		        if(all(subchords==coords))then
		          i=gi/stepskip-skip_myoffset(1)
		          j=gj/stepskip-skip_myoffset(2)
		          k=gk/stepskip-skip_myoffset(3)
		          pstar_in=pressprint(i,j,k)
		          rhophi_in=rhoprint(i,j,k)
		          rhophi_in=rho_r*rhophi_in+(ONE-rhophi_in)*rho_b
		        endif
		        call sum_world_float(pstar_in)
		        call sum_world_float(rhophi_in)
		        gi=iprobe;gj=jprobe;gk=kprobe
		        subchords(1)=(gi-1)/nx
		        subchords(2)=(gj-1)/ny
		        subchords(3)=(gk-1)/nz
		        pstar_out=ZERO 
		        rhophi_out=ZERO       
		        if(all(subchords==coords))then
		          i=gi/stepskip-skip_myoffset(1)
		          j=gj/stepskip-skip_myoffset(2)
		          k=gk/stepskip-skip_myoffset(3)
		          pstar_out=pressprint(i,j,k)
		          rhophi_out=rhoprint(i,j,k)
		          rhophi_out=rho_r*rhophi_out+(ONE-rhophi_out)*rho_b
		        endif
		        call sum_world_float(pstar_out)
                call sum_world_float(rhophi_out)
		        p_in  = rhophi_in  * cssq * pstar_in
		        p_out = rhophi_out  * cssq * pstar_out
		        delta_p   = p_in - p_out
		        sigma_eff = delta_p * laplace_rad * HALF
		        
		        if(myrank==0)then
		           write(142,'(i8,5g16.8)')step,sigma_eff,delta_p,laplace_rad,p_in,p_out
		           call flush(142)
		        endif  
               
   end subroutine print_laplace  
#endif   
#if defined(LAMBTEST) && defined(TWOCOMPONENT)     
   ! Lamb test (oscillating droplet). As in the Laplace test, the interface positions along the
   ! z axis (x = lx/2, y = ly/2) and along the x axis (y = ly/2, z = lz/2) are the phi (1-phi)
   ! weighted averages of the coordinate over the two halves of the domain. lamb_x and lamb_z are
   ! the droplet diameters, lamb_cm_x and lamb_cm_z their midpoints, and
   ! lamb_dosc = (lamb_z - lamb_x)/(lamb_z + lamb_x) the deformation. Each line of lamb.dat ends with
   ! the semi-axis along z, used by compare_benchmark. open_lamb also opens lamb.dat (not with
   ! lappend, at a restart: open_benchmark_append).
   subroutine open_lamb(myio,lappend)
   
      implicit none
      
      integer, intent(in) :: myio
      logical, intent(in) :: lappend
      integer :: subchords(3)
      
         gi=lx/2
         gj=ly/2
         pos_z_int_left=ZERO
         pos_z_int_node_left=ZERO
         do gk=1,lz/2
           subchords(1)=(gi-1)/nx
           subchords(2)=(gj-1)/ny
           subchords(3)=(gk-1)/nz
           if(all(subchords==coords))then
             i=gi/stepskip-skip_myoffset(1)
             j=gj/stepskip-skip_myoffset(2)
             k=gk/stepskip-skip_myoffset(3)
             pos_z_int_left=pos_z_int_left+real(gk,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
             pos_z_int_node_left=pos_z_int_node_left+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))
           endif
         enddo
         pos_z_int_right=ZERO
         pos_z_int_node_right=ZERO
         do gk=lz/2+1,lz
           subchords(1)=(gi-1)/nx
           subchords(2)=(gj-1)/ny
           subchords(3)=(gk-1)/nz
           if(all(subchords==coords))then
             i=gi/stepskip-skip_myoffset(1)
             j=gj/stepskip-skip_myoffset(2)
             k=gk/stepskip-skip_myoffset(3)   
             pos_z_int_right=pos_z_int_right+real(gk,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
             pos_z_int_node_right=pos_z_int_node_right+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))        
           endif
         enddo
        call sum_world_float(pos_z_int_left)
        call sum_world_float(pos_z_int_node_left)
        call sum_world_float(pos_z_int_right)
        call sum_world_float(pos_z_int_node_right)
        pos_z_int_left=pos_z_int_left/pos_z_int_node_left
        pos_z_int_right=pos_z_int_right/pos_z_int_node_right
        
         gj=ly/2
         gk=lz/2
         pos_x_int_left=ZERO
         pos_x_int_node_left=ZERO
         do gi=1,lx/2
           subchords(1)=(gi-1)/nx
           subchords(2)=(gj-1)/ny
           subchords(3)=(gk-1)/nz
           if(all(subchords==coords))then
             i=gi/stepskip-skip_myoffset(1)
             j=gj/stepskip-skip_myoffset(2)
             k=gk/stepskip-skip_myoffset(3)
             pos_x_int_left=pos_x_int_left+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
             pos_x_int_node_left=pos_x_int_node_left+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))
           endif
         enddo
         pos_x_int_right=ZERO
         pos_x_int_node_right=ZERO
         do gi=lx/2+1,lx
           subchords(1)=(gi-1)/nx
           subchords(2)=(gj-1)/ny
           subchords(3)=(gk-1)/nz
           if(all(subchords==coords))then
             i=gi/stepskip-skip_myoffset(1)
             j=gj/stepskip-skip_myoffset(2)
             k=gk/stepskip-skip_myoffset(3)   
             pos_x_int_right=pos_x_int_right+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
             pos_x_int_node_right=pos_x_int_node_right+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))        
           endif
         enddo
        call sum_world_float(pos_x_int_left)
        call sum_world_float(pos_x_int_node_left)
        call sum_world_float(pos_x_int_right)
        call sum_world_float(pos_x_int_node_right)
        pos_x_int_left=pos_x_int_left/pos_x_int_node_left
        pos_x_int_right=pos_x_int_right/pos_x_int_node_right  
        
        lamb_z=pos_z_int_right-pos_z_int_left
        lamb_cm_z=HALF*(pos_z_int_right+pos_z_int_left)
        
        lamb_x=pos_x_int_right-pos_x_int_left
        lamb_cm_x=HALF*(pos_x_int_right+pos_x_int_left)
        
        lamb_dosc = (lamb_z - lamb_x) / (lamb_z + lamb_x)
        
        if(myrank==0 .and. (.not. lappend))then
           open(unit=142,file='lamb.dat',action='write',status='replace')
           write(142,'(i8,7g16.8)')step,lamb_dosc,lamb_x,lamb_z,lamb_cm_x,lamb_cm_z,pos_z_int_right-lamb_cm_z
           call flush(142)
        endif   
      
      
      
   end subroutine open_lamb
   
   subroutine print_lamb(myio)
   
      implicit none
      
      integer, intent(in) :: myio
      integer :: subchords(3)
         
		         gi=lx/2
		         gj=ly/2
		         pos_z_int_left=ZERO
		         pos_z_int_node_left=ZERO
		         do gk=1,lz/2
		           subchords(1)=(gi-1)/nx
		           subchords(2)=(gj-1)/ny
		           subchords(3)=(gk-1)/nz
		           if(all(subchords==coords))then
		             i=gi/stepskip-skip_myoffset(1)
		             j=gj/stepskip-skip_myoffset(2)
		             k=gk/stepskip-skip_myoffset(3)
		             pos_z_int_left=pos_z_int_left+real(gk,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
		             pos_z_int_node_left=pos_z_int_node_left+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))
		           endif
		         enddo
		         pos_z_int_right=ZERO
		         pos_z_int_node_right=ZERO
		         do gk=lz/2+1,lz
		           subchords(1)=(gi-1)/nx
		           subchords(2)=(gj-1)/ny
		           subchords(3)=(gk-1)/nz
		           if(all(subchords==coords))then
		             i=gi/stepskip-skip_myoffset(1)
		             j=gj/stepskip-skip_myoffset(2)
		             k=gk/stepskip-skip_myoffset(3)   
		             pos_z_int_right=pos_z_int_right+real(gk,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
		             pos_z_int_node_right=pos_z_int_node_right+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))        
		           endif
		         enddo
		        call sum_world_float(pos_z_int_left)
		        call sum_world_float(pos_z_int_node_left)
		        call sum_world_float(pos_z_int_right)
		        call sum_world_float(pos_z_int_node_right)
		        pos_z_int_left=pos_z_int_left/pos_z_int_node_left
		        pos_z_int_right=pos_z_int_right/pos_z_int_node_right
		        
		         gj=ly/2
		         gk=lz/2
		         pos_x_int_left=ZERO
		         pos_x_int_node_left=ZERO
		         do gi=1,lx/2
		           subchords(1)=(gi-1)/nx
		           subchords(2)=(gj-1)/ny
		           subchords(3)=(gk-1)/nz
		           if(all(subchords==coords))then
		             i=gi/stepskip-skip_myoffset(1)
		             j=gj/stepskip-skip_myoffset(2)
		             k=gk/stepskip-skip_myoffset(3)
		             pos_x_int_left=pos_x_int_left+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
		             pos_x_int_node_left=pos_x_int_node_left+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))
		           endif
		         enddo
		         pos_x_int_right=ZERO
		         pos_x_int_node_right=ZERO
		         do gi=lx/2+1,lx
		           subchords(1)=(gi-1)/nx
		           subchords(2)=(gj-1)/ny
		           subchords(3)=(gk-1)/nz
		           if(all(subchords==coords))then
		             i=gi/stepskip-skip_myoffset(1)
		             j=gj/stepskip-skip_myoffset(2)
		             k=gk/stepskip-skip_myoffset(3)   
		             pos_x_int_right=pos_x_int_right+real(gi,db)*rhoprint(i,j,k)*(ONE-rhoprint(i,j,k)) 
		             pos_x_int_node_right=pos_x_int_node_right+rhoprint(i,j,k)*(ONE-rhoprint(i,j,k))        
		           endif
		         enddo
		        call sum_world_float(pos_x_int_left)
		        call sum_world_float(pos_x_int_node_left)
		        call sum_world_float(pos_x_int_right)
		        call sum_world_float(pos_x_int_node_right)
		        pos_x_int_left=pos_x_int_left/pos_x_int_node_left
		        pos_x_int_right=pos_x_int_right/pos_x_int_node_right  
		        
		        lamb_z=pos_z_int_right-pos_z_int_left
		        lamb_cm_z=HALF*(pos_z_int_right+pos_z_int_left)
		        
		        lamb_x=pos_x_int_right-pos_x_int_left
		        lamb_cm_x=HALF*(pos_x_int_right+pos_x_int_left)
		        
		        lamb_dosc = (lamb_z - lamb_x) / (lamb_z + lamb_x)
		        
		        if(myrank==0)then
		           write(142,'(i8,7g16.8)')step,lamb_dosc,lamb_x,lamb_z,lamb_cm_x,lamb_cm_z,pos_z_int_right-lamb_cm_z
		           call flush(142)
		        endif       
               
   end subroutine print_lamb
#endif   
   ! At a restart, after the restart file has been loaded (and only then, so that a failed
   ! load leaves every file as it was): rank 0 opens the benchmark file of the build for
   ! appending. No row is written here: the rows continue at the next stamp_term step of the
   ! global step, as in the uninterrupted run. For LAPLACE the summary block that
   ! compare_benchmark appended at the end of the previous leg is cut first (laplace_cut_summary).
   subroutine open_benchmark_append(myio)

      implicit none

      integer, intent(in) :: myio

      if(myrank/=0)return
#if defined(TAYLORGREEN) && !defined(TWOCOMPONENT)
      open(unit=myio,file='taylorgreen.dat',status='unknown',position='append',action='write')
#endif
#if defined(LAMBTEST) && defined(TWOCOMPONENT)
      open(unit=myio,file='lamb.dat',status='unknown',position='append',action='write')
#endif
#ifdef LAPLACE
      call laplace_cut_summary
      open(unit=myio,file='laplace.dat',status='unknown',position='append',action='write')
#endif
#ifdef CAPILLARYWAVE
      open(unit=myio,file='capillary_wave.dat',status='unknown',position='append',action='write')
#endif

   end subroutine open_benchmark_append

#ifdef LAPLACE
   ! Rank 0: cut laplace.dat before the first line that starts with '#' (the summary block of
   ! compare_benchmark, always at the end of the file). The file is read and rewritten as a byte
   ! stream, so the rows written with G editing keep their trailing blanks. A failure is a
   ! warning (a diagnostic file, not a reason to stop) and leaves the file as it is.
   subroutine laplace_cut_summary

      implicit none

      character(len=:), allocatable :: buf
      integer(int64) :: sz,p,cut
      integer :: u,ios
      logical :: lex
      character(len=256) :: msg

      inquire(file='laplace.dat',exist=lex,size=sz)
      if(.not. lex .or. sz<=0_int64)return
      allocate(character(len=sz) :: buf)
      open(newunit=u,file='laplace.dat',access='stream',form='unformatted',action='read', &
       status='old',iostat=ios,iomsg=msg)
      if(ios/=0)then
        write(6,'(a)')'WARNING: laplace.dat: open failed: '//trim(msg)
        return
      endif
      read(u,iostat=ios,iomsg=msg)buf
      close(u)
      if(ios/=0)then
        write(6,'(a)')'WARNING: laplace.dat: read failed: '//trim(msg)
        return
      endif
      cut=0_int64
      do p=1_int64,sz
        if(buf(p:p)=='#')then
          if(p==1_int64)then
            cut=p
            exit
          elseif(buf(p-1:p-1)==achar(10))then
            cut=p
            exit
          endif
        endif
      enddo
      if(cut==0_int64)return
      open(newunit=u,file='laplace.dat',access='stream',form='unformatted',action='write', &
       status='replace',iostat=ios,iomsg=msg)
      if(ios/=0)then
        write(6,'(a)')'WARNING: laplace.dat: open failed: '//trim(msg)
        return
      endif
      if(cut>1_int64)write(u,iostat=ios,iomsg=msg)buf(1:cut-1)
      if(ios/=0)write(6,'(a)')'WARNING: laplace.dat: write failed: '//trim(msg)
      close(u)

   end subroutine laplace_cut_summary
#endif

   subroutine close_benchmark(myio)
   
      implicit none
      
      integer, intent(in) :: myio
         
      if(myrank==0)close(myio) 
               
   end subroutine close_benchmark
   
   
   ! Copies the moments to the host and prints the ten moments of the probe node (iprobe, jprobe,
   ! kprobe), preceded by the optional labels mystring, mystring2 and inumber.
   subroutine probe_loc(hfields_s &
#ifdef TWOCOMPONENT	       
     ,phifields_s &
#endif     
     ,mystring,mystring2,inumber)
      

      implicit none
      
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s
#ifdef TWOCOMPONENT	       
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif    
      character(len=*), optional :: mystring
      character(len=*), optional :: mystring2
      integer, optional :: inumber
      integer :: subchords(3),xblock,yblock,zblock,myblock,ii,jj,kk,ierr
      
      !$acc update host(hfields_s)
#ifdef TWOCOMPONENT	        
      !$acc update host(phifields_s)
#endif    
      !$acc wait

      gi=iprobe;gj=jprobe;gk=kprobe
      subchords(1)=(gi-1)/nx
      subchords(2)=(gj-1)/ny
      subchords(3)=(gk-1)/nz 
      if(all(subchords==coords))then      
        i=gi-myoffset(1)
        j=gj-myoffset(2)
        k=gk-myoffset(3)
        zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
	    yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
	    xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
        myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
        ii=i-xblock*TILE_DIMx+2*TILE_DIMx
        jj=j-yblock*TILE_DIMy+2*TILE_DIMy
        kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
        write(6,*)'at step :',step
        if(present(mystring))then
          if(present(inumber))then
            write(6,'(4a,i0)')trim(mystring),' - ',trim(mystring2),':',inumber
            call flush(6)
          else
            if(present(mystring2))then
              write(6,'(3a)')trim(mystring),' - ',trim(mystring2)
              call flush(6)
            else
              write(6,'(a)')mystring
              call flush(6)
            endif
          endif
        endif
        write(6,*)hfields_s(ii,jj,kk,1,myblock)     
		write(6,*)hfields_s(ii,jj,kk,2,myblock)    
		write(6,*)hfields_s(ii,jj,kk,3,myblock)  
		write(6,*)hfields_s(ii,jj,kk,4,myblock)  
		write(6,*)hfields_s(ii,jj,kk,5,myblock)  
		write(6,*)hfields_s(ii,jj,kk,6,myblock)  
		write(6,*)hfields_s(ii,jj,kk,7,myblock)  
		write(6,*)hfields_s(ii,jj,kk,8,myblock)
		write(6,*)hfields_s(ii,jj,kk,9,myblock)  
		write(6,*)hfields_s(ii,jj,kk,10,myblock)
#ifdef TWOCOMPONENT	        
        write(6,*)phifields_s(ii,jj,kk,10,myblock)
#endif              
      endif
      
      return
      
    end subroutine probe_loc

#if defined(FALLING_DROP_noslip) || defined(MULTI_DROPS)
    ! Mean z velocity w weighted by (1-phi) over the nodes with phi < 0.5, and total phase mass
    ! sum phi over the fluid nodes, reduced over the ranks and written to unit 193.
	subroutine rising_vel
		
		implicit none
		
		real(kind=db),dimension(3) :: vel_com
		real(kind=db) :: phi_loc,w_loc
		integer :: ierr,i,j,k,gi,gj,gk,xblock,yblock,zblock,myblock
		integer :: ii,kk,jj
		

		  vel_com=0.0_db
		  !$acc update host(phifields_flip,hfields_flip)
		  !$acc wait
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

                phi_loc=real(phifields_flip(ii,jj,kk,1,myblock),kind=db)
                if(abs(isfluid(i,j,k))==1)vel_com(3)=vel_com(3)+phi_loc !store the mass
			    if(phi_loc<0.5_db)then 
                  w_loc=real(hfields_flip(ii,jj,kk,4,myblock),kind=db)
				  vel_com(1)=vel_com(1) + w_loc*(1.0_db-phi_loc)
				  vel_com(2)=vel_com(2) + 1.0_db*(1.0_db-phi_loc) 
				endif
			  enddo
			enddo
		  enddo  
		 
		  call sum_world_farr(3,vel_com) 
           
		  write(193,*) (vel_com(1)/vel_com(2)),vel_com(3)
		  flush(193)
		 
		 
	endsubroutine
#endif

    ! Least-squares fit y = a x + b of n points: a = (n Sxy - Sx Sy)/(n Sxx - Sx^2),
    ! b = (Sy - a Sx)/n; a = b = 0 if all x are equal (vanishing denominator).
    subroutine linear_regression(x, y, n, a, b)
	  implicit none
	  integer, intent(in) :: n
	  real(kind=db), intent(in)  :: x(n), y(n)
	  real(kind=db), intent(out) :: a, b
	
	  integer :: i
	  real(kind=db) :: sx, sy, sxx, sxy, denom
	
	  sx  = 0.0_db
	  sy  = 0.0_db
	  sxx = 0.0_db
	  sxy = 0.0_db
	
	  do i = 1, n
	     sx  = sx  + x(i)
	     sy  = sy  + y(i)
	     sxx = sxx + x(i)*x(i)
	     sxy = sxy + x(i)*y(i)
	  end do
	
	  denom = real(n,kind=db)*sxx - sx*sx
	
	  if (abs(denom) < 1.0e-30_db) then
	     a = 0.0_db
	     b = 0.0_db
	  else
	     a = (real(n,kind=db)*sxy - sx*sy) / denom
	     b = (sy - a*sx) / real(n,kind=db)
	  end if
	end subroutine linear_regression
	
	
    ! Reads step and log(E/E0) (columns 1 and 3) from the Taylor-Green file, fits
    ! log(E/E0) = slope t + intercept over the steps t <= step_max_fit and returns the viscosity
    ! nu_num = -slope/(6 k^2), k = 2 pi/Lbox, from E/E0 = exp(-6 nu k^2 t). nu_num = -1 if the file
    ! cannot be opened or holds fewer than two points.
	subroutine fit_taylorgreen_nu(filename, Lbox, step_max_fit, nu_num, slope, intercept)
	  implicit none
	  character(len=*), intent(in) :: filename
	  real(kind=db),    intent(in) :: Lbox
	  integer,          intent(in) :: step_max_fit
	  real(kind=db),    intent(out):: nu_num, slope, intercept
	
	  integer, parameter :: nmax = 100000
	  integer :: ios, n, step_i
	  real(kind=db) :: dum, loge
	  real(kind=db) :: x(nmax), y(nmax)
	  real(kind=db) :: k2
	
	  n = 0
	
	  open(unit=77,file=filename,status='old',action='read',iostat=ios)
	  if (ios /= 0) then
	     nu_num    = -1.0_db
	     slope     = 0.0_db
	     intercept = 0.0_db
	     return
	  end if
	
	  do
	     read(77,*,iostat=ios) step_i, dum, loge
	     if (ios /= 0) exit
	
	     if (step_i <= step_max_fit) then
	        n = n + 1
	        if (n > nmax) exit
	        x(n) = real(step_i,kind=db)
	        y(n) = loge
	     end if
	  end do
	  close(77)
	
	  if (n < 2) then
	     nu_num    = -1.0_db
	     slope     = 0.0_db
	     intercept = 0.0_db
	     return
	  end if
	
	  call linear_regression(x(1:n), y(1:n), n, slope, intercept)
	
	  k2 = (TWO*pi_greek/Lbox)**2
	  nu_num = -slope / (6.0_db*k2)
	
	end subroutine fit_taylorgreen_nu

    ! Compares the results of the benchmark selected in defines.h with the analytical solution at the
    ! end of the run; rank 0 writes the results and, with USEGNUPLOT, a gnuplot script and its plot.
    ! TWOPOISEUILLE, POISEUILLE: velocity profile w(x), averaged over y and z;
    ! TAYLORGREEN: theoretical energy decay and fitted viscosity;
    ! LAMBTEST: oscillation period from the maxima of the z semi-axis in lamb.dat;
    ! LAPLACE: mean and standard deviation of sigma_eff, Delta p and R in laplace.dat.
    subroutine compare_benchmark
    
      implicit none
      
      character(1), parameter :: bs = char(92)   ! backslash '\'
	  
#if defined(TWOCOMPONENT) && defined(TWOPOISEUILLE)

      real(kind=db) :: H_pois,xc_pois,dist1,rhophi_loc,mytemp,distabs
      real(kind=db) :: coefB_pois,coefL_pois,coefR_pois,phi_loc,wleft,wright
      real(kind=db), allocatable, dimension(:) :: w_pois,w_num,i_num
      integer :: xblock,yblock,zblock,myblock,ii,jj,kk

      allocate(w_pois(lx),w_num(lx),i_num(lx))
      w_num=ZERO;w_pois=ZERO;i_num=ZERO
      
      ! Two-layer channel flow along z between walls at x = xc_pois - H_pois and x = xc_pois + H_pois,
      ! driven by the body acceleration fz: fluid 1 (visc1, rho_r) for x < xc_pois and fluid 2 (visc2,
      ! rho_b) for x > xc_pois. In each layer w = -fz d^2/(2 nu) + a d + B, with d = x - xc_pois;
      ! B (coefB_pois) and the slopes a (coefL_pois, coefR_pois) follow from no slip at the walls and
      ! from the continuity of w and of the shear stress rho nu dw/dx at d = 0. With BOUNCE_BACK the
      ! walls are at x = 1.5 and lx - 0.5, otherwise at x = 1 and lx.
#ifdef BOUNCE_BACK
      H_pois  = 0.5_db * real(lx-2,db)
#else
      H_pois  = 0.5_db * real(lx-1,db)
#endif
      xc_pois = 0.5_db * real(lx+1,db)      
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
      do gi = 1, lx
	    dist1   = real(gi,db) - xc_pois
	    distabs = abs(dist1)
	    ! the two parabolas are blended with phi = fcut_tanh(d,0,width), which is 1 in fluid 1
	    ! and 0 in fluid 2
	    phi_loc=fcut_tanh(dist1,ZERO,width)
!               if (dist1 <= ZERO) then
!                  selphi(i,j,k,flip) = ONE
!               else
!                  selphi(i,j,k,flip) = ZERO
!               endif

#ifdef DENSRATIO
	    rhophi_loc = rho_r*phi_loc + (ONE-phi_loc)*rho_b        
#endif

	    if (distabs <= H_pois) then
		  !if (dist1 <= ZERO) then
			 wleft = -(fz/(2.0_db*visc1)) * dist1*dist1 + &
						 coefL_pois * dist1 + coefB_pois
		  !else
			 wright = -(fz/(2.0_db*visc2)) * dist1*dist1 + &
						 coefR_pois * dist1 + coefB_pois
		  !endif
		  w_pois(gi)=wleft*phi_loc + (ONE-phi_loc)*wright   
	    else
		  w_pois(gi) = ZERO
	    endif
      enddo      

      ! numerical profile: w averaged over the nodes with the same global x (zero at solid nodes)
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
                
              mytemp=real(hfields_flip(ii,jj,kk,4,myblock),kind=db)
              if(isfluid(i,j,k)==0)mytemp=ZERO
              gi = nx*coords(1) + i  
              w_num(gi)=w_num(gi) + mytemp
              i_num(gi)=i_num(gi)+ONE
            enddo
          enddo
       enddo
       call sum_world_farr(lx,w_num)
       call sum_world_farr(lx,i_num)
       
       do gi = 1, lx
         w_num(gi)=w_num(gi)/i_num(gi)
       enddo
       if(myrank==0)then
         open(unit=42,file='plot_twopoiseuille.dat',status='replace',action='write')
         ! with BOUNCE_BACK the boundary nodes 1 and lx are written at the wall positions x = 1.5, lx - 0.5
#ifdef BOUNCE_BACK
         gi=1
         write(42,'(3g16.8)')1.5_db,w_num(gi),w_pois(gi)
         do gi = 2, lx-1
           write(42,'(3g16.8)')real(gi,db),w_num(gi),w_pois(gi)
         enddo
         gi=lx
         write(42,'(3g16.8)')real(lx,db)-0.5_db,w_num(gi),w_pois(gi)
#else         
         do gi = 1, lx
           write(42,'(3g16.8)')real(gi,db),w_num(gi),w_pois(gi)
         enddo
#endif
         close(42)
#ifdef USEGNUPLOT         
         open(unit=42,file='plot_twopoiseuille.gp',status='replace',action='write')
         write(42,'(a)')'# plot_twopoiseuille.gp'
         write(42,'(a)')'set terminal pngcairo size 1400,900 enhanced font "Helvetica,20"'
         write(42,'(a)')'set output "plot_twopoiseuille.png"'
         write(42,'(4a,es12.4,a,es12.4,a,es12.4,3a,es12.4,a,es12.4,a)') &
          'set title "Poiseuille: numerical vs analytical',bs,'n', &
          'Fz=',fz,'  nu1=',visc1,'  nu2=',visc2,bs,'n', &
          'rho1=',rho_r,'  rho2=',rho_b,'"'
         write(42,'(a)')'set xlabel "i"'
         write(42,'(a)')'set ylabel "u"'
         write(42,'(a)')'set grid'
         write(42,'(a)')'set key left top'
         write(42,'(a)')'set autoscale'
         write(42,'(a)') 'plot ' // char(92)
         write(42,'(a)') '"plot_twopoiseuille.dat" using 1:2 with lines lw 3 title "numerical", ' // char(92)
         write(42,'(a)')'"plot_twopoiseuille.dat" using 1:3 with lines lw 3 dt 2 title "analytical"'
         write(42,'(a)')'unset output'
         close(42)
         call execute_command_line('gnuplot plot_twopoiseuille.gp', wait=.true.)
#endif         
       endif
       deallocate(w_num,w_pois,i_num) 
	  
#elif defined(POISEUILLE)
 
      real(kind=db) :: H_pois,xc_pois,dist1,rhophi_loc,mytemp
      real(kind=db), allocatable, dimension(:) :: w_pois,w_num,i_num
      integer :: xblock,yblock,zblock,myblock,ii,jj,kk


      allocate(w_pois(lx),w_num(lx),i_num(lx))
      w_num=ZERO;w_pois=ZERO;i_num=ZERO
      ! single-component channel flow: w = fz (H^2 - d^2)/(2 nu), walls placed as in TWOPOISEUILLE
#ifdef BOUNCE_BACK
      H_pois  = 0.5_db * real(lx-2,db)
#else
      H_pois  = 0.5_db * real(lx-1,db)
#endif
      xc_pois = 0.5_db * real(lx+1,db)         
      do gi = 1, lx
         rhophi_loc = 1.0_db
         dist1 = real(gi,db) - xc_pois
         dist1 = abs(dist1)
         if (dist1 <= H_pois) then
           w_pois(gi)=(fz)/(2.0_db*visc1) * (H_pois*H_pois - dist1*dist1)
         else
           w_pois(gi)=ZERO
         endif
      enddo
      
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
                
               mytemp=real(hfields_flip(ii,jj,kk,4,myblock),kind=db)
               if(isfluid(i,j,k)==0)mytemp=ZERO
               gi = nx*coords(1) + i  
               w_num(gi)=w_num(gi) + mytemp
               i_num(gi)=i_num(gi)+ONE
            enddo
          enddo
       enddo
       call sum_world_farr(lx,w_num)
       call sum_world_farr(lx,i_num)
       
       do gi = 1, lx
         w_num(gi)=w_num(gi)/i_num(gi)
       enddo
       if(myrank==0)then
         open(unit=42,file='plot_poiseuille.dat',status='replace',action='write')
         ! with BOUNCE_BACK the boundary nodes 1 and lx are written at the wall positions x = 1.5, lx - 0.5
#ifdef BOUNCE_BACK
         gi=1
         write(42,'(3g16.8)')1.5_db,w_num(gi),w_pois(gi)
         do gi = 2, lx-1
           write(42,'(3g16.8)')real(gi,db),w_num(gi),w_pois(gi)
         enddo
         gi=lx
         write(42,'(3g16.8)')real(lx,db)-0.5_db,w_num(gi),w_pois(gi)
#else         
         do gi = 1, lx
           write(42,'(3g16.8)')real(gi,db),w_num(gi),w_pois(gi)
         enddo
#endif
         close(42)
#ifdef USEGNUPLOT         
         open(unit=42,file='plot_poiseuille.gp',status='replace',action='write')
         write(42,'(a)')'# plot_poiseuille.gp'
         write(42,'(a)')'set terminal pngcairo size 1400,900 enhanced font "Helvetica,20"'
         write(42,'(a)')'set output "plot_poiseuille.png"'
         write(42,'(4a,es12.4,a,es12.4,a,es12.4,a)')'set title "Poiseuille: numerical vs analytical',bs,'n',&
         'Fz=',fz,'  nu=',visc1,'"'
         write(42,'(a)')'set xlabel "i"'
         write(42,'(a)')'set ylabel "u"'
         write(42,'(a)')'set grid'
         write(42,'(a)')'set key left top'
         write(42,'(a)')'set autoscale'
         write(42,'(a)') 'plot ' // char(92)
         write(42,'(a)') '"plot_poiseuille.dat" using 1:2 with lines lw 3 title "numerical", ' // char(92)
         write(42,'(a)')'"plot_poiseuille.dat" using 1:3 with lines lw 3 dt 2 title "analytical"'
         write(42,'(a)')'unset output'
         close(42)
         call execute_command_line('gnuplot plot_poiseuille.gp', wait=.true.)
#endif         
       endif
       deallocate(w_num,w_pois,i_num)

#elif defined(TAYLORGREEN) && !defined(TWOCOMPONENT) 

       real(kind=db) :: mytime, eth, log_eth ,k2,nu_num,fit_slope,fit_intercept
       integer :: stepfit
 
       ! theoretical decay E/E0 = exp(-6 nu k^2 t), k = 2 pi/lx, written every stamp_term steps up to
       ! the global step step0+nsteps (after a restart the whole history of taylorgreen.dat); the
       ! viscosity is fitted over the steps with theoretical log(E/E0) >= -0.25 (stepfit is the last one)
       if(myrank==0)then   
         open(unit=42,file='taylorgreen_theory.dat',status='replace',action='write')
         do i = 0, (step0+nsteps)/stamp_term
           mytime   = real(i*stamp_term,kind=db)
           k2 = (TWO*pi_greek/real(lx,db))**2
           eth     = exp(-6.0_db*visc1*k2*mytime)
           log_eth = -6.0_db*visc1*k2*mytime
           write(42,'(i12,2es20.10)') i*stamp_term, eth, log_eth
           if(log_eth>=-0.25)stepfit=i*stamp_term
         enddo
         close(42)
         call fit_taylorgreen_nu('taylorgreen.dat', real(lx,kind=db), stepfit, nu_num, fit_slope, fit_intercept)
#ifdef USEGNUPLOT
         open(unit=42,file='plot_taylorgreen.gp',status='replace',action='write')
         write(42,'(a)') '# plot_taylorgreen.gp'
         write(42,'(a)') 'set terminal pngcairo size 1400,900 enhanced font "Helvetica,20"'
         write(42,'(a)') 'set output "plot_taylorgreen.png"'
         write(42,'(a,es12.4,a,es12.4,a,es12.4,a)') &
              'set title "Taylor-Green: numerical vs theoretical log(E/E_{0})'//bs//'n'// &
              'u0=', uwall, '   nu_{th}=', visc1, '   nu_{fit}=', nu_num, '"'
         write(42,'(a)') 'set title offset 0,-0.5'
         write(42,'(a)') 'set xlabel "time step"'
         write(42,'(a)') 'set ylabel "log(E/E_{0})"'
         write(42,'(a)') 'set grid'
         write(42,'(a)') 'set key right top'
         write(42,'(a)') 'set autoscale'
         write(42,'(a)') 'plot ' // char(92)
         write(42,'(a)') '"taylorgreen.dat" using 1:3 with lines lw 3 title "numerical", ' // char(92)
         write(42,'(a)') '"taylorgreen_theory.dat" using 1:3 with lines lw 3 dt 2 title "theoretical"'
         write(42,'(a)') 'unset output'
         close(42)
         call execute_command_line('gnuplot plot_taylorgreen.gp', wait=.true.)
#endif
       endif


#elif defined(LAMBTEST) && defined(TWOCOMPONENT)

       real(kind=db) :: mytime, dosc_th,myfreq,fit_slope,fit_intercept,amp0, &
        period_sum,tmean,omega_num,nrat,mu1,mu2,chi,myfreq_corr,zint0_minus_zcm
       integer :: stepfit,maxn,npeaks,myn,ios,nfit
       real(kind=db) :: dt, xfit, yfit
       real(kind=db) :: sx, sy, sxx, sxy
       real(kind=db) :: lamb_x_tmp, lamb_z_tmp, lamb_cm_x_tmp, lamb_cm_z_tmp,my_tmp
       real(kind=db) :: Aenv, t1,myperiod,period_th,freq_th,radius_eq,t0
       integer, allocatable :: mystep(:), pstep(:)
       real(db), allocatable :: dosc(:), adosc(:), pval(:)
       integer, parameter :: min_peak_dist = 2000
 
		
	   if (myrank == 0) then
		
		  dt = ONE
		
		  radius_eq = radius !* TWO**(ONE/THREE)  
		
		  mu1 = rho_r*visc1
		  mu2 = rho_b*visc2
		
		  ! n = 2 oscillation of a droplet of density rho_r in a fluid of density rho_b:
		  ! omega_0^2 = 24 sigma/(R^3 (2 rho_b + 3 rho_r)), with the viscous correction of Miller and
		  ! Scriven, omega = omega_0 - chi sqrt(omega_0)/2 + chi^2/4, where for n = 2
		  ! chi = (2n+1)^2 sqrt(mu1 mu2 rho_r rho_b)
		  !       / (sqrt(2) R (n rho_b + (n+1) rho_r) (sqrt(mu1 rho_r) + sqrt(mu2 rho_b)))
		  myfreq = sqrt(TWENTYFOUR*sigma / &
		       (radius_eq**THREE * (TWO*rho_b + THREE*rho_r)))
		
		  chi = (((TWO*TWO + ONE)**TWO) * sqrt(mu1*mu2*rho_r*rho_b)) / &
		       (sqrt(TWO)*radius_eq * (TWO*rho_b + THREE*rho_r) * &
		       (sqrt(mu1*rho_r) + sqrt(mu2*rho_b)))
		
		  myfreq_corr = myfreq - HALF*chi*sqrt(myfreq) + (ONE/FOUR)*chi**TWO
		
		  period_th = TWO*pi_greek / myfreq_corr
		  freq_th   = ONE / period_th
		
		  ! rows of lamb.dat up to the global step step0+nsteps (after a restart, the whole history)
		  maxn = (step0+nsteps)/stamp_term + 1
		
		  allocate(mystep(maxn), dosc(maxn))
		  allocate(pstep(maxn), pval(maxn))
		
		  mystep(:) = 0
		  pstep(:)  = 0
		  dosc(:)   = ZERO
		  pval(:)   = ZERO
		
		  open(unit=142,file='lamb.dat',status='old',action='read',iostat=ios)
		  if (ios /= 0) then
		    write(6,*) 'Error in opening lamb.dat'
		    return
		  endif
		
		  myn = 0
		  do
		    if (myn >= maxn) exit
		    myn = myn + 1
		
		    read(142,'(i8,7g16.8)',iostat=ios) mystep(myn), my_tmp, &
		         lamb_x_tmp, lamb_z_tmp, lamb_cm_x_tmp, lamb_cm_z_tmp, dosc(myn)
		
		    if (ios /= 0) then
		      myn = myn - 1
		      exit
		    endif
		  enddo
		  close(142)
		
		  if (myn < 3) then
		    write(6,*) 'Too few points in lamb.dat'
		    return
		  endif
		
		  ! dosc: semi-axis along z (last column of lamb.dat); amp0: its initial deviation from R
		  zint0_minus_zcm = dosc(1)
		  amp0 = zint0_minus_zcm - radius_eq
		  t0 = real(mystep(1),db)*dt
		
		  ! maxima of the semi-axis above R, at least min_peak_dist steps apart; the numerical period
		  ! is the mean distance between consecutive maxima
		  npeaks = 0
		  do i = 2, myn-1
		    if (dosc(i) > dosc(i-1) .and. dosc(i) >= dosc(i+1) .and. &
		        dosc(i) > radius_eq) then
		
		      if (npeaks == 0) then
		        npeaks = 1
		        pstep(npeaks) = mystep(i)
		        pval(npeaks)  = dosc(i)
		
		      else if (mystep(i)-pstep(npeaks) >= min_peak_dist) then
		        npeaks = npeaks + 1
		        pstep(npeaks) = mystep(i)
		        pval(npeaks)  = dosc(i)
		      endif
		
		    endif
		  enddo
		
		  if (npeaks < 2) then
		    write(6,*) 'Not enough peaks found to estimate omega.'
		    return
		  endif
		
		  period_sum = ZERO
		  do i = 1, npeaks-1
		    period_sum = period_sum + real(pstep(i+1)-pstep(i),db)*dt
		  enddo
		
		  tmean = period_sum / real(npeaks-1,db)
		  omega_num = TWO*pi_greek / tmean
		
		  write(6,'(a,i10)')    'Expected number of points       = ', maxn
		  write(6,'(a,i10)')    'Number of points read           = ', myn
		  write(6,'(a,i10)')    'Number of peaks found           = ', npeaks
		  write(6,'(a,f20.10)') 'Equivalent radius               = ', radius_eq
		  write(6,'(a,f20.10)') 'Theoretical period              = ', period_th
		  write(6,'(a,f20.10)') 'Theoretical omega               = ', myfreq_corr
		  write(6,'(a,f20.10)') 'Mean numerical period T_num     = ', tmean
		  write(6,'(a,f20.10)') 'Angular frequency omega_num     = ', omega_num
		  write(6,'(a,f20.10)') 'zint0-zcm                       = ', zint0_minus_zcm
		  write(6,'(a,f20.10)') 'amp0                            = ', amp0
		
		  do i = 1, npeaks
		    write(6,'(a,i6,a,i10,a,g16.8)') 'peak ',i,' step=',pstep(i), &
		         ' zint-zcm=',pval(i)
		  enddo
		
		  ! theoretical semi-axis R + amp0 cos(omega (t - t0))
		  open(unit=42,file='lamb_theory.dat',status='replace',action='write')
		  do i = 1, myn
		    mytime  = real(mystep(i),db)*dt
		    dosc_th = radius_eq + amp0*cos(myfreq_corr*(mytime-t0))
		    write(42,'(i8,g16.8)') mystep(i), dosc_th
		  enddo
		  close(42)
		
#ifdef USEGNUPLOT
		  open(unit=42,file='plot_lamb.gp',status='replace',action='write')
		  write(42,'(a)') '# plot_lamb.gp'
		  write(42,'(a,es22.14)') 'Req = ', radius_eq
		  write(42,'(a)') 'set terminal pngcairo size 1400,900 enhanced font "Helvetica,20"'
		  write(42,'(a)') 'set output "plot_lamb.png"'
		  write(42,'(a,es12.4,a,es12.4,a)') &
		       'set title "Lamb: numerical vs theoretical interface location; omega_th=', &
		       myfreq_corr, ' omega_num=', omega_num, '"'
		  write(42,'(a)') 'set xlabel "time step"'
		  write(42,'(a)') 'set ylabel "(z_int - z_c)/R_e"'
		  write(42,'(a)') 'set grid'
		  write(42,'(a)') 'set key right top'
		  write(42,'(a)') 'plot ' // char(92)
		  write(42,'(a)') '"lamb.dat" using 1:($7/Req) with lines lw 3 title "numerical", ' // char(92)
		  write(42,'(a)') '"lamb_theory.dat" using 1:($2/Req) with lines lw 3 dt 2 title "theoretical"'
		  write(42,'(a)') 'unset output'
		  close(42)
		
		  call execute_command_line('gnuplot plot_lamb.gp', wait=.true.)
#endif
		
		  deallocate(mystep, dosc, pstep, pval)
		
	   endif
       
#elif defined(LAPLACE) && defined(TWOCOMPONENT)

       real(kind=db) :: mytime
       integer :: stepfit,maxn,npeaks,myn,ios,nfit,mystep
       real(kind=db) :: dt,mysum,mysqsum,avg,std,avgP,stdP,avgR,stdR
       real(kind=db) :: mysumP,mysqsumP,mysumR,mysqsumR
       real(kind=db) :: sigma_eff,delta_p,laplace_rad,p_in,p_out
       
 
		if(myrank==0)then
		
		  dt = ONE

		
		  open(unit=142,file='laplace.dat',status='old',action='read',iostat=ios)
		  if(ios /= 0) then
		    write(6,*) 'Error in opening laplace.dat'
		    return
		  endif
		
		  myn = 0
		  mysum=ZERO
		  mysqsum=ZERO
		  mysumP=ZERO;mysqsumP=ZERO;mysumR=ZERO;mysqsumR=ZERO
		  do
		    read(142,'(i8,5g16.8)',iostat=ios) mystep, sigma_eff,delta_p,laplace_rad,p_in,p_out
		    if(ios /= 0) then
		      exit
		    endif
		    myn = myn + 1
		    mysum=mysum+sigma_eff
		    mysqsum=mysqsum+sigma_eff*sigma_eff
		    mysumP=mysumP+delta_p
		    mysqsumP=mysqsumP+delta_p*delta_p
		    mysumR=mysumR+laplace_rad
		    mysqsumR=mysqsumR+laplace_rad*laplace_rad
		  enddo
		  close(142)
		
		  if(myn < 3) then
		    write(6,*) 'too few points in laplace.dat'
		    return
		  endif
		  
		  ! mean and standard deviation (normalized by n) over all the rows of laplace.dat
		  avg = mysum / real(myn, db)
          std = sqrt( real(myn,db)*mysqsum - mysum*mysum ) / real(myn,db)
          avgP = mysumP / real(myn, db)
          stdP = sqrt( real(myn,db)*mysqsumP - mysumP*mysumP ) / real(myn,db)
          avgR = mysumR / real(myn, db)
          stdR = sqrt( real(myn,db)*mysqsumR - mysumR*mysumR ) / real(myn,db)
		  
		  write(6,'(a,3i10)')   'Internal position               = ', nint(center(1:3))
		  write(6,'(a,3i10)')   'External position               = ', iprobe,jprobe,kprobe
		  write(6,'(a,i10)')    'Number of points read           = ', myn
		  write(6,'(a,f20.10)') 'Theoretical sigma               = ', sigma
		  write(6,'(a,f20.10,a,f20.10)') 'Numerical sigma                 = ', avg,' +- ',std
		  write(6,'(a,f20.10,a,f20.10)') 'Numerical pressure              = ', avgP,' +- ',stdP
		  write(6,'(a,f20.10,a,f20.10)') 'Numerical radius                = ', avgR,' +- ',stdR

		  open(unit=142, file='laplace.dat', status='old', action='write', position='append', iostat=ios)
		  if(ios /= 0) then
		    write(6,*) 'Error in opening laplace.dat'
		    return
		  endif
		  write(142,'(a,3i10)')   '#Internal position               = ', nint(center(1:3))
		  write(142,'(a,3i10)')   '#External position               = ', iprobe,jprobe,kprobe
		  write(142,'(a,i10)')    '#Number of points read           = ', myn
		  write(142,'(a,f20.10)') '#Theoretical sigma               = ', sigma
		  write(142,'(a,f20.10,a,f20.10)') '#Numerical sigma                 = ', avg,' +- ',std
		  write(142,'(a,f20.10,a,f20.10)') '#Numerical pressure              = ', avgP,' +- ',stdP
		  write(142,'(a,f20.10,a,f20.10)') '#Numerical radius                = ', avgR,' +- ',stdR
		  close(142)
       endif
#endif  


    
    endsubroutine

endmodule
