#include "defines.h"
! bcs3D: boundary conditions on internal obstacles and on the non-periodic faces of the global domain
! lx x ly x lz, active only with INTERNAL_OBSTACLES. With pbc_x = 0 the planes gi = 1 and gi = lx are
! solid (isfluid = 0, set in LBFAST.f90), so the fluid nodes of the planes gi = 2 and gi = lx-1 have
! isfluid = -1; the same holds in y and z.
!   bcs_mesoscopic_hfields   completes the hydrodynamic moments after the fused collide-and-stream
!                            kernel: walls, then open boundaries (openbc = 1);
!   bcs_mesoscopic_phifields sets phi on the solid nodes (contact angle, open faces) and, with
!                            BCPHIFLUX, accumulates the inflow of phi through the non-periodic faces;
!   phase_mass_seed,         target, diagnostics (phase_mass.dat) and, with llagrange, correction
!   phase_mass_correction    of the total amount of phi (ASTER-LB phase-mass projection);
!   face_wall_phi_ghost,     face-wall closure of the phase field (walls with openbc = 0): phi, n and
!   face_wall_aux_ghost      theta ghosts of the single-face wall nodes (ASTER-LB wetting law),
!                            rewritten from the current field before the stencils of every half step.
! The face loops are OpenACC loops (kernels or parallel loop) executed only by the rank whose
! sub-domain contains the face plane: the plane gi lies on the rank with coords(1) = (gi-1)/nx.
! Tile layout and index arithmetic (xblock, ii, myblock) as in lb_cuda_auxfields_module.f90.
module bcs3D

   use vars
   use mpi_template , only: coords,pbc_x,pbc_y,pbc_z,myoffset,myrank, &
    sum_world_float,sum_world_int,doerror,sum_world_real64,minmax_world_real64, &
    exchange_phifields_sendrecv,exchange_phifields_intpbc,exchange_phifields_wait
#ifdef _OPENACC
   ! CUDA Fortran wrappers of the boundary kernels, which pass the OpenACC device copies of the
   ! fields (host_data); called only in configurations of the default backend
   use lb_cuda_driver, only: PHI_int_boundary_cuda,LB_int_boundary_cuda, &
    apply_lagrangian_phi_cuda,face_wall_phi_ghost_cuda,face_wall_aux_ghost_cuda
#endif
!   !$if _OPENACC
!   use openacc
!   !$endif
   implicit none

contains

   !***************************************************
   subroutine setup_face_conditions
      ! Checks the face inputs of the simulation namelist (openbc, openbc_type_*, openbc_press_*,
      ! openbc_u/v/w_*) and, with openbc = 1, echoes on rank 0 the condition of every face, in the
      ! order 1 x-rear, 2 x-front, 3 y-rear, 4 y-front, 5 z-rear, 6 z-front (index 1 or 2 of the
      ! openbc_* arrays). Called once by the main program after the namelist has been read, on
      ! every rank. openbc = 1 replaces the regularized wall populations of the face planes
      ! (bcs_mesoscopic_hfields), which BOUNCE_BACK does not create, so the two are not compatible.
      implicit none
      integer :: iface
      integer, dimension(6) :: pbc_face,obc_type
      real(kind=db), dimension(6) :: obc_press
      real(kind=db), dimension(3,6) :: obc_vel
      character(len=7), dimension(6), parameter :: obc_name= &
       (/'x-rear ','x-front','y-rear ','y-front','z-rear ','z-front'/)

      obc_type(1:2)=openbc_type_x
      obc_type(3:4)=openbc_type_y
      obc_type(5:6)=openbc_type_z
      obc_press(1:2)=openbc_press_x
      obc_press(3:4)=openbc_press_y
      obc_press(5:6)=openbc_press_z
      obc_vel(1,1:2)=openbc_u_x
      obc_vel(2,1:2)=openbc_v_x
      obc_vel(3,1:2)=openbc_w_x
      obc_vel(1,3:4)=openbc_u_y
      obc_vel(2,3:4)=openbc_v_y
      obc_vel(3,3:4)=openbc_w_y
      obc_vel(1,5:6)=openbc_u_z
      obc_vel(2,5:6)=openbc_v_z
      obc_vel(3,5:6)=openbc_w_z
      pbc_face(1:2)=pbc_x
      pbc_face(3:4)=pbc_y
      pbc_face(5:6)=pbc_z
      if(openbc/=0 .and. openbc/=1)call doerror(6,'ERROR: openbc must be 0 or 1')
#ifdef BOUNCE_BACK
      if(openbc==1)call doerror(6,'ERROR: openbc=1 rebuilds the face populations with the '// &
       'regularized wall and does not work with BOUNCE_BACK')
#endif
      if(openbc==1 .and. myrank==0)then
#ifndef INTERNAL_OBSTACLES
         write(6,'(a)') 'openbc=1 has no effect without INTERNAL_OBSTACLES'
#else
         write(6,'(a)') 'face conditions on the populations (openbc=1):'
         do iface=1,6
            if(pbc_face(iface)==1)then
               if(obc_type(iface)/=0 .or. any(obc_vel(:,iface)/=ZERO) .or. obc_press(iface)/=ZERO) &
                  write(6,'(3a)') '  ',obc_name(iface),': periodic direction, the face inputs are ignored'
               cycle
            endif
            select case(obc_type(iface))
            case(2)
               write(6,'(3a)') '  ',obc_name(iface),': zero gradient (node state)'
            case(1)
               write(6,'(3a,g16.8)') '  ',obc_name(iface),': imposed p* = ',obc_press(iface)
            case default
               write(6,'(3a,3g16.8)') '  ',obc_name(iface),': imposed velocity ',obc_vel(1:3,iface)
            end select
         enddo
#endif
      endif
   end subroutine setup_face_conditions

   !***************************************************
   subroutine set_face_wetting
      ! Wetting faces of the phase field: facewall_bits gets bit f-1 for every face f (order of
      ! setup_face_conditions) that is a non-periodic wall, i.e. every non-periodic face with
      ! openbc = 0; with openbc = 1 the non-periodic faces are open and keep the zero-gradient copy
      ! of phi (bcs_mesoscopic_phifields). Called once by the main program after
      ! setup_face_conditions, on every rank, with TWOCOMPONENT and INTERNAL_OBSTACLES.
      ! The face-wall closure (face_wall_phi_ghost, face_wall_aux_ghost) acts on the wall nodes
      ! that belong to exactly one wall face (wetclosure_bits = facewall_bits); the nodes shared by
      ! two or three wall faces (edges, corners) keep the gradient ghost of PHI_int_boundary_kernel.
      ! The closure is qualified for the planar channel only: exactly one non-periodic axis, walls
      ! on both faces, the tangential axes periodic (docs/PHASE_WALLS.md); with two or three
      ! non-periodic axes a warning says that the geometry is not qualified. Wherever the closure
      ! acts, the contact angle must satisfy 0 < wettab_r < 180 and |cot(wettab_r)| < 1 (the
      ! characteristic donor must stay within the one-node halo, ASTER-LB wall_wetting_m), and the
      ! constants of the closure are set here. It also refuses the phase-mass correction with
      ! half-precision storage (MIXEDPRC, STRPRC 2): near phi = 1 the ulp is about 1e-3 and most
      ! increments lambda max(0, phi(1-phi)) would be lost.
      implicit none
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      integer :: nwax
      real(kind=db) :: th
#if defined(MIXEDPRC) && STRPRC==2
      if(llagrange)call doerror(6,'ERROR: llagrange=.true. is not admitted with STRPRC 2: '// &
       'half-precision storage of phi loses the phase-mass corrections')
#endif
      facewall_bits=0
      if(openbc==0)then
        if(pbc_x==0)facewall_bits=ior(facewall_bits,3)      ! faces 1 x-rear, 2 x-front
        if(pbc_y==0)facewall_bits=ior(facewall_bits,12)     ! faces 3 y-rear, 4 y-front
        if(pbc_z==0)facewall_bits=ior(facewall_bits,48)     ! faces 5 z-rear, 6 z-front
      endif
      if(myrank==0 .and. facewall_bits/=0)write(6,'(a,b6.6)') &
       'face walls (bits z+ z- y+ y- x+ x-): ',facewall_bits
      nwax=0
      if(pbc_x==0)nwax=nwax+1
      if(pbc_y==0)nwax=nwax+1
      if(pbc_z==0)nwax=nwax+1
      wetclosure_bits=facewall_bits
      if(facewall_bits/=0 .and. nwax>1 .and. myrank==0)write(6,'(a)') &
       'WARNING: face-wall wetting closure applied on the wall nodes of a single face; edges and '// &
       'corners keep the v1.1.2 gradient ghost; a box with more than one non-periodic axis is not '// &
       'qualified (docs/PHASE_WALLS.md)'
      if(wetclosure_bits/=0)then
        if(wettab_r<=ZERO .or. wettab_r>=180.0_db)call doerror(6, &
         'ERROR: wetting face walls need 0 < wettab_r < 180 degrees')
        th=wettab_r*pi_greek/180.0_db
        wet_sin=sin(th)
        wet_cos=cos(th)
        wet_cot=wet_cos/wet_sin
        ! LBFAST's neutral tolerance (the old gate of the correction); at 90 degrees the ghost is
        ! the exact donor copy, as on ASTER-LB's planar path
        iwet_neutral=0
        if(abs(wettab_r-90.0_db)<=1.0e-6_db)iwet_neutral=1
        if(iwet_neutral==0 .and. .not.(abs(wet_cot)*(ONE+64.0_db*epsilon(ONE)) < ONE)) &
         call doerror(6,'ERROR: wetting face walls need |cot(wettab_r)| < 1 (45 < wettab_r < 135):'// &
         ' the characteristic donor must stay in the one-node halo')
        wet_cflux=ZERO
        if(sharp_c>ZERO)wet_cflux=TWO*tau_diff/sharp_c
        if(myrank==0)write(6,'(a,f10.4,a,i0)')'face-wall wetting: wettab_r = ',wettab_r, &
         '  neutral copy = ',iwet_neutral
      endif
#endif
   end subroutine set_face_wetting

   !***************************************************
   integer function face_plane_dir_host(gi,gj,gk,lxg,lyg,lzg,bits)
      ! Face (1 x-rear gi=1, 2 x-front gi=lx, 3 y-rear, 4 y-front, 5 z-rear, 6 z-front) among the
      ! faces set in bits that holds the global node; 0 on none of them or on two or three
      ! (edges, corners). Keep identical to face_plane_dir (lb_cuda_boundary_module.f90).
      implicit none
      integer, intent(in) :: gi,gj,gk,lxg,lyg,lzg,bits
      integer :: f,nf
      f=0; nf=0
      if(iand(bits,1)/=0 .and. gi==1)  then; f=1; nf=nf+1; endif
      if(iand(bits,2)/=0 .and. gi==lxg)then; f=2; nf=nf+1; endif
      if(iand(bits,4)/=0 .and. gj==1)  then; f=3; nf=nf+1; endif
      if(iand(bits,8)/=0 .and. gj==lyg)then; f=4; nf=nf+1; endif
      if(iand(bits,16)/=0 .and. gk==1) then; f=5; nf=nf+1; endif
      if(iand(bits,32)/=0 .and. gk==lzg)then; f=6; nf=nf+1; endif
      face_plane_dir_host=0
      if(nf==1)face_plane_dir_host=f
   end function face_plane_dir_host

   !***************************************************
   subroutine check_wall_geometry
      ! Fail-closed check of the wall geometry (ASTER-LB solid_geometry_m: degenerate normal and
      ! missing donor stop), run once on the host after the isfluid halo is complete. For every
      ! owned solid node (isfluid = 0) with at least one non-solid neighbour over the links of the
      ! lattice, as PHI_int_boundary_kernel sees it:
      !   normal  n_w = -sum s_l c_l over the neighbours with isfluid /= 0 (s_l = 1, 1/2, 1/3 for
      !           squared link lengths 1, 2, 3), degenerate if |n_w| < 1e-14, the eps_norm below
      !           which the kernel returns without writing the ghost;
      !   donor   a neighbour with |isfluid| = 1.
      ! A face-wall node lies on exactly one wall face of facewall_bits and its inward neighbour
      ! (the donor of the face closure) is fluid. With openbc = 1 the nodes on the open face
      ! planes (edges included) are counted apart as open-face nodes: their halo is solid as at a
      ! wall face, their ghost comes from an interior donor and the zero-gradient copy of phi
      ! replaces it on the rows the copy covers (bcs_mesoscopic_phifields). Every
      ! other boundary solid node is counted as an edge or corner (on two or three non-periodic
      ! face planes), another face-plane node (inward neighbour not fluid) or an obstacle node (on
      ! no face plane). A degenerate normal or a missing donor stops the run on a face-wall node
      ! (the halo beyond the face is not solid) and is only reported on the other nodes (thin
      ! obstacles from isfluid.raw may have them). A missing donor cannot occur while isfluid
      ! takes only the values 0 and +-1; the count guards against other values read from
      ! isfluid.raw (converted with int()).
      implicit none
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      integer :: nface,dface,eface,noth,doth,eoth,nedge,nfpl,nobst,nopen
      integer :: f,a,s,l,ii,jj,kk,ldist,nplanes,geobits
      integer, dimension(3) :: dvec
      real(kind=db) :: sc,wnx,wny,wnz
      logical :: lnb,ldonor,ldeg
      nface=0; dface=0; eface=0; noth=0; doth=0; eoth=0; nedge=0; nfpl=0; nobst=0; nopen=0
      geobits=0
      if(pbc_x==0)geobits=ior(geobits,3)
      if(pbc_y==0)geobits=ior(geobits,12)
      if(pbc_z==0)geobits=ior(geobits,48)
      do k=1,nz
        gk=nz*coords(3)+k
        do j=1,ny
          gj=ny*coords(2)+j
          do i=1,nx
            gi=nx*coords(1)+i
            if(isfluid(i,j,k)/=0)cycle
            lnb=.false.; ldonor=.false.
            wnx=ZERO; wny=ZERO; wnz=ZERO
            do l=1,nlinks
              ldist=ex(l)*ex(l)+ey(l)*ey(l)+ez(l)*ez(l)
              if(ldist==0)cycle
              ii=i+ex(l); jj=j+ey(l); kk=k+ez(l)
              if(isfluid(ii,jj,kk)==0)cycle
              lnb=.true.
              if(abs(isfluid(ii,jj,kk))==1)ldonor=.true.
              if(ldist==1)then
                sc=ONE
              elseif(ldist==2)then
                sc=0.5_db
              else
                sc=ONE/3.0_db
              endif
              wnx=wnx-sc*real(ex(l),kind=db)
              wny=wny-sc*real(ey(l),kind=db)
              wnz=wnz-sc*real(ez(l),kind=db)
            enddo
            if(.not. lnb)cycle
            ldeg=sqrt(wnx*wnx+wny*wny+wnz*wnz) < 1.0e-14_db
            ! face-wall node: on one wall face, inward neighbour fluid
            f=face_plane_dir_host(gi,gj,gk,lx,ly,lz,facewall_bits)
            if(f/=0)then
              a=(f+1)/2
              s=1
              if(mod(f,2)==1)s=-1
              dvec=(/i,j,k/)
              dvec(a)=dvec(a)-s
              if(abs(isfluid(dvec(1),dvec(2),dvec(3)))/=1)f=0
            endif
            if(f/=0)then
              nface=nface+1
              if(ldeg)dface=dface+1
              if(.not. ldonor)eface=eface+1
            else
              nplanes=0
              if(iand(geobits,1)/=0 .and. gi==1)nplanes=nplanes+1
              if(iand(geobits,2)/=0 .and. gi==lx)nplanes=nplanes+1
              if(iand(geobits,4)/=0 .and. gj==1)nplanes=nplanes+1
              if(iand(geobits,8)/=0 .and. gj==ly)nplanes=nplanes+1
              if(iand(geobits,16)/=0 .and. gk==1)nplanes=nplanes+1
              if(iand(geobits,32)/=0 .and. gk==lz)nplanes=nplanes+1
              if(openbc==1 .and. nplanes>=1)then
                nopen=nopen+1
              else
                noth=noth+1
                if(ldeg)doth=doth+1
                if(.not. ldonor)eoth=eoth+1
                if(nplanes>=2)then
                  nedge=nedge+1
                elseif(nplanes==1)then
                  nfpl=nfpl+1
                else
                  nobst=nobst+1
                endif
              endif
            endif
          enddo
        enddo
      enddo
      call sum_world_int(nface)
      call sum_world_int(dface)
      call sum_world_int(eface)
      call sum_world_int(noth)
      call sum_world_int(doth)
      call sum_world_int(eoth)
      call sum_world_int(nedge)
      call sum_world_int(nfpl)
      call sum_world_int(nobst)
      call sum_world_int(nopen)
      if(myrank==0)then
        write(6,'(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a)')'wall geometry: face nodes ',nface, &
         ' (degenerate ',dface,', no donor ',eface,'); other boundary solid nodes ',noth, &
         ' (degenerate ',doth,', no donor ',eoth,')'
        write(6,'(a,i0,a,i0,a,i0,a,i0)')'  other boundary solid nodes: edges and corners ',nedge, &
         ', other face-plane nodes ',nfpl,', obstacle nodes ',nobst,'; open-face nodes ',nopen
        if(doth+eoth>0)write(6,'(a)')'WARNING: boundary solid nodes outside the face walls '// &
         'with a degenerate normal or no fluid donor keep the phi value they have'
        if(nobst>0 .and. lplc)write(6,'(a)')'WARNING: wetting at internal obstacles keeps the '// &
         'v1.1.2 gradient ghost of phi; the diffusive and sharpening flux is closed by the link '// &
         'closure (contact angle not qualified: docs/PHASE_WALLS.md)'
        if(nobst>0 .and. .not. lplc)write(6,'(a)')'WARNING: wetting at internal obstacles keeps '// &
         'the v1.1.2 gradient ghost, without wall-flux closure (not qualified: docs/PHASE_WALLS.md)'
        call flush(6)
      endif
      if(dface+eface>0)call doerror(6,'ERROR: face-wall geometry: degenerate wall normal '// &
       'or missing donor (halo beyond a face not solid?)')
#endif
   end subroutine check_wall_geometry

   !***************************************************
   subroutine setup_phase_link_closure
      ! Closure of the diffusion and sharpening of the phase update at the solids
      ! (docs/PHASE_WALLS.md section 3b). Resolves the path in use, lplc, from phase_link_closure
      ! (fluid namelist): 1 = link closure, 0 = previous closure (the wall ghosts of v1.1.2 and of
      ! the face-wall law), -1 (default) = automatic: the link closure when the domain is closed
      ! (openbc = 0) and at least one fluid node of the whole domain has a non-fluid neighbour
      ! (wall faces, edges, corners or internal obstacles), the previous closure otherwise
      ! (openbc = 1, or no solid next to the fluid). The count is global, so every rank takes the
      ! same decision. The path is recorded in the restart file (build bit 15).
      ! On the link-closure path: list of the owned fluid nodes (|isfluid| = 1) that have a
      ! non-fluid node (|isfluid| /= 1) among their 26 D3Q27 neighbours, with the mask of those
      ! neighbours (plc_node, vars_module.f90), for phase_link_closure_kernel. Open faces
      ! (openbc = 1, reached only with phase_link_closure = 1) keep the previous closure: a link to
      ! a node of the solid face plane of an open face (open_face_plane_node) is not masked
      ! (m = 1, it reads the zero-gradient copy of phi and the theta of that node, as the stencils
      ! of compute_norm_interface_kernel and compute_div_theta_n_kernel do), and a fluid node whose
      ! only non-fluid neighbours are such nodes is not listed, so it keeps those stencils bit for
      ! bit. The 26-neighbourhood is the stencil of the phase gradient, Laplacian and div theta,
      ! whatever LATTICE is, so the list does not use the isfluid = -1 mark of the LB, which
      ! follows the links of the lattice (with LATTICE 19 or 15 it misses the fluid nodes whose
      ! only solid neighbours are corner or edge diagonals). Run once on the host, after the
      ! isfluid halo is complete (MPI neighbours, periodic images, solid halo beyond the
      ! non-periodic faces), so the masks of the nodes next to a rank boundary use the same isfluid values on
      ! both ranks. The list is in tile-major order (the tiles in x, y, z order, the nodes of a
      ! tile x-fastest), the order of the field storage, so that the threads of a block of
      ! phase_link_closure_kernel read neighbouring data (each node is computed independently:
      ! the order does not change any result); it is copied to the device. On the
      ! previous-closure path nplc = 0 and nothing is launched. Without CSF it also allocates
      ! lapmu, over the whole sub-domain only on the link-closure path. nx, ny, nz are multiples of the
      ! tile sizes (setup_cuda). Rank 0 prints the path, why it was chosen, the number of fluid
      ! nodes next to a non-fluid node and how many of them have isfluid = 1 (not marked by the
      ! LB stencil), and with open faces the number of fluid nodes left unlisted next to
      ! open-face planes. Single-component builds: nothing.
      implicit none
#ifdef TWOCOMPONENT
      integer :: pass,n,ntot,nlbmiss,dx,dy,dz,q,msk,nopen
      integer :: xt,yt,zt,it,jt,kt
      logical :: lopen
      character(len=64) :: why
      if(phase_link_closure<-1 .or. phase_link_closure>1)call doerror(6, &
       'ERROR: phase_link_closure must be -1 (automatic), 0 (previous closure) or 1 (link closure)')
      ntot=0
      do pass=1,2
        n=0
        nlbmiss=0
        nopen=0
        do zt=1,nz/TILE_DIMz
        do yt=1,ny/TILE_DIMy
        do xt=1,nx/TILE_DIMx
        do kt=1,TILE_DIMz
          do jt=1,TILE_DIMy
            do it=1,TILE_DIMx
              i=(xt-1)*TILE_DIMx+it
              j=(yt-1)*TILE_DIMy+jt
              k=(zt-1)*TILE_DIMz+kt
              if(abs(isfluid(i,j,k))/=1)cycle
              msk=0
              q=0
              lopen=.false.
              do dz=-1,1
                do dy=-1,1
                  do dx=-1,1
                    if(dx==0 .and. dy==0 .and. dz==0)cycle
                    q=q+1
                    if(abs(isfluid(i+dx,j+dy,k+dz))/=1)then
                      if(open_face_plane_node(i+dx,j+dy,k+dz))then
                        lopen=.true.
                      else
                        msk=ibset(msk,q-1)
                      endif
                    endif
                  enddo
                enddo
              enddo
              if(msk==0)then
                if(lopen)nopen=nopen+1
                cycle
              endif
              n=n+1
              if(isfluid(i,j,k)==1)nlbmiss=nlbmiss+1
              if(pass==2)then
                plc_node(1,n)=i
                plc_node(2,n)=j
                plc_node(3,n)=k
                plc_node(4,n)=msk
              endif
            enddo
          enddo
        enddo
        enddo
        enddo
        enddo
        if(pass==1)then
          ! the path: from the input, or automatic from openbc and the global count
          ntot=n
          call sum_world_int(ntot)
          select case(phase_link_closure)
          case(1)
            lplc=.true.
            why='phase_link_closure = 1'
          case(0)
            lplc=.false.
            why='phase_link_closure = 0'
          case default
            lplc=(openbc==0 .and. ntot>0)
            if(openbc/=0)then
              why='automatic: open faces, openbc = 1'
            elseif(ntot==0)then
              why='automatic: no fluid node next to a solid'
            else
              why='automatic: closed domain, openbc = 0, with solids'
            endif
          end select
          nplc=0
          if(lplc)nplc=n
          if(allocated(plc_node))deallocate(plc_node)
          allocate(plc_node(4,max(nplc,1)))
          plc_node=0
          if(.not. lplc)exit
        endif
      enddo
      !$acc enter data copyin(plc_node)
#ifndef CSF
      ! Laplacian for the Jacqmin chemical potential (lapmu, vars_module.f90): the whole tiled
      ! sub-domain on the link-closure path, one tile on the previous-closure path, where the
      ! moment kernels read locauxfields 1 and lapmu is never read or written
      if(lplc)then
        allocate(lapmu(TILE_DIMx,TILE_DIMy,TILE_DIMz,nblocks))
      else
        allocate(lapmu(TILE_DIMx,TILE_DIMy,TILE_DIMz,1))
      endif
      lapmu=ZEROSTR
      !$acc enter data copyin(lapmu)
#endif
      call sum_world_int(nlbmiss)
      call sum_world_int(nopen)
      if(myrank==0)then
        if(lplc)then
          write(6,'(a)')'phase link closure: diffusion and sharpening closed by zero link '// &
           'fluxes at the solids ('//trim(why)//')'
        else
          write(6,'(a)')'phase link closure: off, previous closure of diffusion and sharpening '// &
           'at the solids ('//trim(why)//')'
        endif
        write(6,'(a,i0,a,i0,a)')'phase link closure: ',ntot, &
         ' fluid nodes next to a non-fluid node over the D3Q27 links, ',nlbmiss, &
         ' of them with isfluid = 1 (not marked by the LB stencil)'
#ifdef INTERNAL_OBSTACLES
        if(lplc .and. openbc==1)write(6,'(a,i0,a)')'phase link closure: open faces keep the '// &
         'previous closure (links to their face planes not masked); ',nopen,' fluid nodes next '// &
         'to open-face planes only are not listed'
#endif
        call flush(6)
      endif
#endif
   end subroutine setup_phase_link_closure

   !***************************************************
   logical function open_face_plane_node(ii,jj,kk)
      ! Link closure with openbc = 1 (INTERNAL_OBSTACLES): .true. when the local node
      ! (ii,jj,kk), halo included, lies on the first or last global plane of a non-periodic axis,
      ! i.e. on the solid face plane of an open face (edge lines included), where
      ! bcs_mesoscopic_phifields copies phi from the adjacent fluid plane (edges with a
      ! non-periodic transverse axis excluded) and
      ! theta and n are never written (0). The links of the fluid nodes to these nodes keep the
      ! previous closure (setup_phase_link_closure).
      implicit none
      integer, intent(in) :: ii,jj,kk
      integer :: g
      open_face_plane_node=.false.
#ifdef INTERNAL_OBSTACLES
      if(openbc/=1)return
      g=nx*coords(1)+ii
      if(pbc_x==0 .and. (g==1 .or. g==lx))open_face_plane_node=.true.
      g=ny*coords(2)+jj
      if(pbc_y==0 .and. (g==1 .or. g==ly))open_face_plane_node=.true.
      g=nz*coords(3)+kk
      if(pbc_z==0 .and. (g==1 .or. g==lz))open_face_plane_node=.true.
#endif
   end function open_face_plane_node

   !***************************************************
   ! bcs_mesoscopic_hfields: called after the fused kernel (with INTERNAL_OBSTACLES) with
   ! hfields_in = hfields_flip (pre-collision moments), hfields_out = hfields_flop (moments
   ! accumulated at t+1) and phifields_s = phifields_flip.
   ! 1) without BOUNCE_BACK, thread-safe no-slip walls at all the fluid nodes next to a solid
   !    (LB_int_boundary_cuda); with BOUNCE_BACK the bounce-back fused kernel treats the walls;
   ! 2) with openbc = 1, open boundaries on the first fluid plane of each non-periodic face.
   subroutine bcs_mesoscopic_hfields(hfields_in,hfields_out &
#ifdef TWOCOMPONENT	    
   ,phifields_s &
#endif
   )

     implicit none
     real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_in,hfields_out
#ifdef TWOCOMPONENT	       
     real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#endif

     integer :: subchords(3)
     integer :: ii,jj,kk,l,lopp,iii,jjj,kkk
 	 real(kind=db) :: feq, fneq1,presstmp,utmp,vtmp,wtmp,rhophi_loc,fpost
#ifdef TWOCOMPONENT	  
 	 real(kind=db) :: phitemp,phi_loc
#endif
#if defined(PHASE_CHANGE) || defined(INTERNAL_OBSTACLES)
 	 real(kind=db) :: visc_loc,omega_loc,tau_loc
#endif
#if defined(INTERNAL_OBSTACLES)
	 real(kind=db) :: F_discr,wet_R,rhotemp,phiavg, wet_thresh_low, wet_thresh_high,grad_thresh,phi_adj,weight,correc
	 real(kind=db) :: phi_fluid,gradfix,gradfiy,grad_parallel,theta_rad,cot_theta,phi_ghost,dphi_dz,gradfiz
	 integer :: conter
	 logical :: found
#endif
     integer :: xblock,yblock,zblock,myblock
     real(kind=db) :: press,u,v,w,pxx,pyy,pzz,pxy,pxz,pyz
     real(kind=db) :: opress,ou,ov,ow,opxx,opyy,opzz,opxy,opxz,opyz
     integer :: ilo,ihi,jlo,jhi,klo,khi



#if defined(INTERNAL_OBSTACLES)
#ifndef BOUNCE_BACK
     call LB_int_boundary_cuda(hfields_in,hfields_out &
#ifdef TWOCOMPONENT	       
     ,phifields_s &
#endif     
     )
#endif
     if(openbc==0)return
!*****************************************

     ! Rows of the first fluid plane of a face treated below: all those along a periodic
     ! transverse axis; along a non-periodic transverse axis the rows on its face planes are solid
     ! and skipped. Until 2026-12 (O8b, B2) the rows gj, gk = 1 and l were excluded also along
     ! periodic axes, so their links from the face plane kept the no-slip wall of
     ! LB_int_boundary_cuda: a no-slip frame around every open face periodic in a transverse axis.
     ilo=2; ihi=lx-1; jlo=2; jhi=ly-1; klo=2; khi=lz-1
     if(pbc_x==1)then
       ilo=1; ihi=lx
     endif
     if(pbc_y==1)then
       jlo=1; jhi=ly
     endif
     if(pbc_z==1)then
       klo=1; khi=lz
     endif

     ! Open boundaries. For each fluid node (isfluid = -1) of the plane gi = 2 (the rows above)
     ! and each link l whose upwind node x-c_l is solid, the loop subtracts from
     ! hfields_out the zero-velocity population w_l p* + (1-omega) f_l^neq (same form as in
     ! LB_int_boundary_kernel) and adds
     !   f_l = feq_l(p_b,u_b) + (1-omega) f_l^neq,
     !   feq_l = w_l (p_b + c_l.u_b/cs^2 + (c_l.u_b)^2/(2 cs^4) - u_b^2/(2 cs^2)),
     ! where, with HIGHORDER and LATTICE = 27, feq_l and f_l^neq also include the third- to
     ! sixth-order Hermite terms (Minv_mrt rows 10-26). openbc_type_x(1) selects (p_b,u_b):
     ! 2 zero gradient (p* and u of the node), 1 imposed pressure openbc_press_x(1) with the node
     ! velocity, other values imposed velocity openbc_u/v/w_x(1) with the node pressure.
     ! f_l^neq = w_l/(2 cs^4) H_l:Pi^neq is built from the node moments, with
     ! Pi^neq_ab = hfields 5-10 - u_a u_b: hfields 5-10 are the Hermite coefficients
     ! a2_ab = sum_l (c_la c_lb - cs^2 delta_ab) f_l, whose equilibrium is u_a u_b, as in
     ! LB_int_boundary_kernel and the fused kernels. The population removed and the one added
     ! change the moments by f_l (1, c_l, c_l c_l - cs^2 I). The higher-order non-equilibrium
     ! terms (HIGHORDER, LATTICE = 27) are the recursive ones of Pi^neq with the boundary velocity
     ! (u_b). Until 2026-12 (O10-C) Pi^neq also subtracted cs^2 p* delta_ab (the raw-moment
     ! convention), the removal changed a2 by f_l c_l c_l instead of f_l (c_l c_l - cs^2 I) (a
     ! spurious - cs^2 f_l on the diagonal of a2 for every replaced link), and the row yyzz of
     ! the higher-order terms used the node velocity in place of u_b. The same scheme is repeated
     ! below for the plane gi = lx-1 (openbc_type_x(2)) and for the y and z faces.
	 if(pbc_x.eq.0)then
	   gi=2
       subchords(1)=(gi-1)/nx
	   if(subchords(1)==coords(1))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(openbc_type_x,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		 
		 !$acc& ) private(i,j,k,l,gi,gj,gk,ii,jj,kk,xblock,yblock,zblock,myblock,uu,udotc)
#else
		 !$acc kernels present(openbc_type_x,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif			 
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk,ii,jj,kk &
		 !$acc& ,xblock,yblock,zblock,myblock,uu,udotc)
#endif	    
	     do k=1,nz
		   do j=1,ny
		 	 gj=ny*coords(2)+j
			 gk=nz*coords(3)+k
			 if(gj>=jlo .and. gj<=jhi .and. gk>=klo .and. gk<=khi)then
	           i=2
	           gi=nx*coords(1)+i
	           
	           if(isfluid(i,j,k) .ne. -1)cycle
	           
	             xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
                 yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
                 zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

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

				 if(openbc_type_x(1)==2)then
				   presstmp=press
				   utmp=u
				   vtmp=v
				   wtmp=w
				 elseif(openbc_type_x(1)==1)then
				   presstmp=openbc_press_x(1)
				   utmp=u
				   vtmp=v
				   wtmp=w
				 else
				   presstmp=press
				   utmp=openbc_u_x(1) 
				   vtmp=openbc_v_x(1) 
				   wtmp=openbc_w_x(1) 
				 endif
	             pxx=pxx - u*u 
	             pyy=pyy - v*v 
	             pzz=pzz - w*w 
	             pxy=pxy - u*v
	             pxz=pxz - u*w
	             pyz=pyz - v*w

#ifdef TWOCOMPONENT	  
                 phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	           
#ifdef DENSRATIO
			     rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
		         rhophi_loc = ONE 
#endif

#ifdef TWOCOMPONENT

			     visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc

						
			     tau_loc=(visc_loc*invcssq + HALF) !this is a tau
						
			     omega_loc=ONE/tau_loc !this is an omega
						
#else
			     omega_loc=omega
#endif		
				 uu=HALF*(utmp*utmp + vtmp*vtmp+ wtmp*wtmp)*invcssq
				 !$acc loop seq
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
                   !F_discr = p(l)*(dex(l)*forcex &
                   ! + dey(l)*forcey &
                   ! + dez(l)*forcez)/(cssq*rhophi_loc)
		           fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		           opress=opress - fpost
		           ou=ou - fpost*dex(l)
		           ov=ov - fpost*dey(l)
		           ow=ow - fpost*dez(l)
		           opxx=opxx - fpost*(dex(l)*dex(l)-cssq)
                   opyy=opyy - fpost*(dey(l)*dey(l)-cssq)
                   opzz=opzz - fpost*(dez(l)*dez(l)-cssq)
                   opxy=opxy - fpost*dex(l)*dey(l)
                   opxz=opxz - fpost*dex(l)*dez(l)
                   opyz=opyz - fpost*dey(l)*dez(l)	
		           udotc=(utmp*dex(l) + vtmp*dey(l)+ wtmp*dez(l))*invcssq
		           feq=p(l)*(presstmp + udotc+ HALF*udotc*udotc - uu)
		           fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		            + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	                + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		            + TWO*(dey(l)*dez(l))*pyz)
#if defined(HIGHORDER) && (LATTICE == 27)
                     feq=feq+Minv_mrt(10,l)*utmp*utmp*vtmp + &
                             Minv_mrt(11,l)*utmp*utmp*wtmp + &
                             Minv_mrt(12,l)*utmp*vtmp*vtmp + &
                             Minv_mrt(13,l)*utmp*wtmp*wtmp + &
                             Minv_mrt(14,l)*vtmp*wtmp*wtmp + &
                             Minv_mrt(15,l)*vtmp*vtmp*wtmp + &
                             Minv_mrt(16,l)*utmp*vtmp*wtmp + &
                             Minv_mrt(17,l)*utmp*utmp*vtmp*vtmp + &
                             Minv_mrt(18,l)*utmp*utmp*wtmp*wtmp + &
                             Minv_mrt(19,l)*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(20,l)*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(21,l)*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(22,l)*utmp*utmp*vtmp*wtmp + &
                             Minv_mrt(23,l)*utmp*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(24,l)*utmp*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(25,l)*utmp*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(26,l)*utmp*utmp*vtmp*vtmp*wtmp*wtmp
                     fneq1=fneq1+Minv_mrt(10,l)*(TWO*pxy*utmp + pxx*vtmp) + &
                             Minv_mrt(11,l)*(TWO*pxz*utmp + pxx*wtmp) + &
                             Minv_mrt(12,l)*(pyy*utmp + TWO*pxy*vtmp) + &
                             Minv_mrt(13,l)*(pzz*utmp + TWO*pxz*wtmp)+ &
                             Minv_mrt(14,l)*(pzz*vtmp + TWO*pyz*wtmp) + &
                             Minv_mrt(15,l)*(TWO*pyz*vtmp + pyy*wtmp) + &
                             Minv_mrt(16,l)*(pyz*utmp + pxz*vtmp + pxy*wtmp) + &
                             Minv_mrt(17,l)*(pxx*vtmp**TWO + FOUR*pxy*utmp*vtmp + pyy*utmp**TWO) + &
                             Minv_mrt(18,l)*(pxx*wtmp**TWO + FOUR*pxz*utmp*wtmp + pzz*utmp**TWO) + &
                             Minv_mrt(19,l)*(pyy*wtmp**TWO + FOUR*pyz*vtmp*wtmp + pzz*vtmp**TWO) + &
                             Minv_mrt(20,l)*(pxy*wtmp**TWO + TWO*pxz*vtmp*wtmp + TWO*pyz*utmp*wtmp + pzz*utmp*vtmp) + &
                             Minv_mrt(21,l)*(TWO*pxy*vtmp*wtmp + pxz*vtmp**TWO + pyy*utmp*wtmp + TWO*pyz*utmp*vtmp) + &
                             Minv_mrt(22,l)*(pxx*vtmp*wtmp + TWO*pxy*utmp*wtmp + TWO*pxz*utmp*vtmp + pyz*utmp**TWO) + &
                             Minv_mrt(23,l)*(pxx*vtmp*wtmp**TWO + TWO*pxy*utmp*wtmp**TWO + FOUR*pxz*utmp*vtmp*wtmp + &
                                              TWO*pyz*utmp**TWO*wtmp + pzz*utmp**TWO*vtmp) + &
                             Minv_mrt(24,l)*(pxx*vtmp**TWO*wtmp + FOUR*pxy*utmp*vtmp*wtmp + TWO*pxz*utmp*vtmp**TWO + &
                                              pyy*utmp**TWO*wtmp + TWO*pyz*utmp**TWO*vtmp) + &
                             Minv_mrt(25,l)*(TWO*pxy*vtmp*wtmp**TWO + TWO*pxz*vtmp**TWO*wtmp + pyy*utmp*wtmp**TWO + &
                                              FOUR*pyz*utmp*vtmp*wtmp + pzz*utmp*vtmp**TWO) + &
                             Minv_mrt(26,l)*(pxx*vtmp**TWO*wtmp**TWO + FOUR*pxy*utmp*vtmp*wtmp**TWO + FOUR*pxz*utmp*vtmp**TWO*wtmp + &
                                              pyy*utmp**TWO*wtmp**TWO + FOUR*pyz*utmp**TWO*vtmp*wtmp + pzz*utmp**TWO*vtmp**TWO)
#endif
                   ! F_discr = p(l)*(((dex(l) - utmp) + udotc * dex(l))*forcex &
                   ! + ((dey(l) - vtmp) + udotc * dey(l))*forcey &
                   ! + ((dez(l) - wtmp) + udotc * dez(l))*forcez)/(cssq*rhophi_loc)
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
                 
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif   
       endif

	   ! plane gi = lx-1 (local i = nx-1 on the last rank along x), openbc_type_x(2)
	   gi=lx-1
       subchords(1)=(gi-1)/nx
	   if(subchords(1)==coords(1))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(openbc_type_x,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif			 
		 !$acc& ) private(i,j,k,l,gi,gj,gk,uu,udotc)
#else
		 !$acc kernels present(openbc_type_x,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif			 
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk,uu,udotc)
#endif	
         do k=1,nz
		   do j=1,ny
		 	 gj=ny*coords(2)+j
			 gk=nz*coords(3)+k
			 if(gj>=jlo .and. gj<=jhi .and. gk>=klo .and. gk<=khi)then
	           i=nx-1
               gi=nx*coords(1)+i
	           if(isfluid(i,j,k) .ne. -1)cycle
	           
	             xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
                 yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
                 zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
				 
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

				 if(openbc_type_x(2)==2)then
				   presstmp=press
				   utmp=u
				   vtmp=v
				   wtmp=w
				 elseif(openbc_type_x(2)==1)then
				   presstmp=openbc_press_x(2)
				   utmp=u
				   vtmp=v
				   wtmp=w
				 else
				   presstmp=press
				   utmp=openbc_u_x(2)
				   vtmp=openbc_v_x(2)
				   wtmp=openbc_w_x(2)
				 endif
	             pxx=pxx - u*u 
	             pyy=pyy - v*v 
	             pzz=pzz - w*w 
	             pxy=pxy - u*v
	             pxz=pxz - u*w
	             pyz=pyz - v*w

#ifdef TWOCOMPONENT	 
                 phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	           
#ifdef DENSRATIO
			     rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
		         rhophi_loc = ONE 
#endif

#ifdef TWOCOMPONENT

			     visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc

						
			     tau_loc=(visc_loc*invcssq + HALF) !this is a tau
						
			     omega_loc=ONE/tau_loc !this is an omega
						
#else
			     omega_loc=omega
#endif		
                 uu=HALF*(utmp*utmp + vtmp*vtmp+ wtmp*wtmp)*invcssq
				 !$acc loop seq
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
                   !F_discr = p(l)*(dex(l)*forcex &
                   ! + dey(l)*forcey &
                   ! + dez(l)*forcez)/(cssq*rhophi_loc)
		           fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		           opress=opress - fpost
		           ou=ou - fpost*dex(l)
		           ov=ov - fpost*dey(l)
		           ow=ow - fpost*dez(l)
		           opxx=opxx - fpost*(dex(l)*dex(l)-cssq)
                   opyy=opyy - fpost*(dey(l)*dey(l)-cssq)
                   opzz=opzz - fpost*(dez(l)*dez(l)-cssq)
                   opxy=opxy - fpost*dex(l)*dey(l)
                   opxz=opxz - fpost*dex(l)*dez(l)
                   opyz=opyz - fpost*dey(l)*dez(l)	
		           udotc=(utmp*dex(l) + vtmp*dey(l)+ wtmp*dez(l))*invcssq
		           feq=p(l)*(presstmp + udotc+ HALF*udotc*udotc - uu)
		           fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		            + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	                + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		            + TWO*(dey(l)*dez(l))*pyz)
#if defined(HIGHORDER) && (LATTICE == 27)
                     feq=feq+Minv_mrt(10,l)*utmp*utmp*vtmp + &
                             Minv_mrt(11,l)*utmp*utmp*wtmp + &
                             Minv_mrt(12,l)*utmp*vtmp*vtmp + &
                             Minv_mrt(13,l)*utmp*wtmp*wtmp + &
                             Minv_mrt(14,l)*vtmp*wtmp*wtmp + &
                             Minv_mrt(15,l)*vtmp*vtmp*wtmp + &
                             Minv_mrt(16,l)*utmp*vtmp*wtmp + &
                             Minv_mrt(17,l)*utmp*utmp*vtmp*vtmp + &
                             Minv_mrt(18,l)*utmp*utmp*wtmp*wtmp + &
                             Minv_mrt(19,l)*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(20,l)*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(21,l)*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(22,l)*utmp*utmp*vtmp*wtmp + &
                             Minv_mrt(23,l)*utmp*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(24,l)*utmp*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(25,l)*utmp*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(26,l)*utmp*utmp*vtmp*vtmp*wtmp*wtmp
                     fneq1=fneq1+Minv_mrt(10,l)*(TWO*pxy*utmp + pxx*vtmp) + &
                             Minv_mrt(11,l)*(TWO*pxz*utmp + pxx*wtmp) + &
                             Minv_mrt(12,l)*(pyy*utmp + TWO*pxy*vtmp) + &
                             Minv_mrt(13,l)*(pzz*utmp + TWO*pxz*wtmp)+ &
                             Minv_mrt(14,l)*(pzz*vtmp + TWO*pyz*wtmp) + &
                             Minv_mrt(15,l)*(TWO*pyz*vtmp + pyy*wtmp) + &
                             Minv_mrt(16,l)*(pyz*utmp + pxz*vtmp + pxy*wtmp) + &
                             Minv_mrt(17,l)*(pxx*vtmp**TWO + FOUR*pxy*utmp*vtmp + pyy*utmp**TWO) + &
                             Minv_mrt(18,l)*(pxx*wtmp**TWO + FOUR*pxz*utmp*wtmp + pzz*utmp**TWO) + &
                             Minv_mrt(19,l)*(pyy*wtmp**TWO + FOUR*pyz*vtmp*wtmp + pzz*vtmp**TWO) + &
                             Minv_mrt(20,l)*(pxy*wtmp**TWO + TWO*pxz*vtmp*wtmp + TWO*pyz*utmp*wtmp + pzz*utmp*vtmp) + &
                             Minv_mrt(21,l)*(TWO*pxy*vtmp*wtmp + pxz*vtmp**TWO + pyy*utmp*wtmp + TWO*pyz*utmp*vtmp) + &
                             Minv_mrt(22,l)*(pxx*vtmp*wtmp + TWO*pxy*utmp*wtmp + TWO*pxz*utmp*vtmp + pyz*utmp**TWO) + &
                             Minv_mrt(23,l)*(pxx*vtmp*wtmp**TWO + TWO*pxy*utmp*wtmp**TWO + FOUR*pxz*utmp*vtmp*wtmp + &
                                              TWO*pyz*utmp**TWO*wtmp + pzz*utmp**TWO*vtmp) + &
                             Minv_mrt(24,l)*(pxx*vtmp**TWO*wtmp + FOUR*pxy*utmp*vtmp*wtmp + TWO*pxz*utmp*vtmp**TWO + &
                                              pyy*utmp**TWO*wtmp + TWO*pyz*utmp**TWO*vtmp) + &
                             Minv_mrt(25,l)*(TWO*pxy*vtmp*wtmp**TWO + TWO*pxz*vtmp**TWO*wtmp + pyy*utmp*wtmp**TWO + &
                                              FOUR*pyz*utmp*vtmp*wtmp + pzz*utmp*vtmp**TWO) + &
                             Minv_mrt(26,l)*(pxx*vtmp**TWO*wtmp**TWO + FOUR*pxy*utmp*vtmp*wtmp**TWO + FOUR*pxz*utmp*vtmp**TWO*wtmp + &
                                              pyy*utmp**TWO*wtmp**TWO + FOUR*pyz*utmp**TWO*vtmp*wtmp + pzz*utmp**TWO*vtmp**TWO)
#endif
                   ! F_discr = p(l)*(((dex(l) - utmp) + udotc * dex(l))*forcex &
                   ! + ((dey(l) - vtmp) + udotc * dey(l))*forcey &
                   ! + ((dez(l) - wtmp) + udotc * dez(l))*forcez)/(cssq*rhophi_loc)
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
                 
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
       endif
	 endif	
	   
	 ! y faces: planes gj = 2 and gj = ly-1 (rows ilo..ihi, klo..khi), openbc_type_y(1:2)
	 if(pbc_y.eq.0)then
	   gj=2
       subchords(2)=(gj-1)/ny
	   if(subchords(2)==coords(2))then
#ifdef ACCNOKERNELS
	     !$acc parallel loop collapse(2) independent present(openbc_type_y,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		
	     !$acc& ) private(i,j,k,l,gi,gj,gk,uu,udotc)     
#else
	     !$acc kernels present(openbc_type_y,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
	     !$acc& )
	     !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk,uu,udotc)
#endif	    
	     do k=1,nz
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gk=nz*coords(3)+k
			 if(gi>=ilo .and. gi<=ihi .and. gk>=klo .and. gk<=khi)then
	           j=2
               gj=ny*coords(2)+j
               if(isfluid(i,j,k) .ne. -1)cycle
	           
	             xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
                 yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
                 zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
				 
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

				 if(openbc_type_y(1)==2)then
				   presstmp=press
				   utmp=u
				   vtmp=v
				   wtmp=w
				 elseif(openbc_type_y(1)==1)then
				   presstmp=openbc_press_y(1)
				   utmp=u
				   vtmp=v
				   wtmp=w
				 else
				   presstmp=press
				   utmp=openbc_u_y(1)
				   vtmp=openbc_v_y(1)
				   wtmp=openbc_w_y(1)
				 endif
	             pxx=pxx - u*u 
	             pyy=pyy - v*v 
	             pzz=pzz - w*w 
	             pxy=pxy - u*v
	             pxz=pxz - u*w
	             pyz=pyz - v*w

#ifdef TWOCOMPONENT	 
                 phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	           
#ifdef DENSRATIO
			     rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
		         rhophi_loc = ONE 
#endif

#ifdef TWOCOMPONENT

			     visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc

						
			     tau_loc=(visc_loc*invcssq + HALF) !this is a tau
						
			     omega_loc=ONE/tau_loc !this is an omega
						
#else
			     omega_loc=omega
#endif		
                 uu=HALF*(utmp*utmp + vtmp*vtmp+ wtmp*wtmp)*invcssq
				 !$acc loop seq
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
                   !F_discr = p(l)*(dex(l)*forcex &
                   ! + dey(l)*forcey &
                   ! + dez(l)*forcez)/(cssq*rhophi_loc)
		           fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		           opress=opress - fpost
		           ou=ou - fpost*dex(l)
		           ov=ov - fpost*dey(l)
		           ow=ow - fpost*dez(l)
		           opxx=opxx - fpost*(dex(l)*dex(l)-cssq)
                   opyy=opyy - fpost*(dey(l)*dey(l)-cssq)
                   opzz=opzz - fpost*(dez(l)*dez(l)-cssq)
                   opxy=opxy - fpost*dex(l)*dey(l)
                   opxz=opxz - fpost*dex(l)*dez(l)
                   opyz=opyz - fpost*dey(l)*dez(l)	
		           udotc=(utmp*dex(l) + vtmp*dey(l)+ wtmp*dez(l))*invcssq
		           feq=p(l)*(presstmp + udotc+ HALF*udotc*udotc - uu)
		           fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		            + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	                + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		            + TWO*(dey(l)*dez(l))*pyz)
#if defined(HIGHORDER) && (LATTICE == 27)
                     feq=feq+Minv_mrt(10,l)*utmp*utmp*vtmp + &
                             Minv_mrt(11,l)*utmp*utmp*wtmp + &
                             Minv_mrt(12,l)*utmp*vtmp*vtmp + &
                             Minv_mrt(13,l)*utmp*wtmp*wtmp + &
                             Minv_mrt(14,l)*vtmp*wtmp*wtmp + &
                             Minv_mrt(15,l)*vtmp*vtmp*wtmp + &
                             Minv_mrt(16,l)*utmp*vtmp*wtmp + &
                             Minv_mrt(17,l)*utmp*utmp*vtmp*vtmp + &
                             Minv_mrt(18,l)*utmp*utmp*wtmp*wtmp + &
                             Minv_mrt(19,l)*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(20,l)*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(21,l)*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(22,l)*utmp*utmp*vtmp*wtmp + &
                             Minv_mrt(23,l)*utmp*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(24,l)*utmp*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(25,l)*utmp*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(26,l)*utmp*utmp*vtmp*vtmp*wtmp*wtmp
                     fneq1=fneq1+Minv_mrt(10,l)*(TWO*pxy*utmp + pxx*vtmp) + &
                             Minv_mrt(11,l)*(TWO*pxz*utmp + pxx*wtmp) + &
                             Minv_mrt(12,l)*(pyy*utmp + TWO*pxy*vtmp) + &
                             Minv_mrt(13,l)*(pzz*utmp + TWO*pxz*wtmp)+ &
                             Minv_mrt(14,l)*(pzz*vtmp + TWO*pyz*wtmp) + &
                             Minv_mrt(15,l)*(TWO*pyz*vtmp + pyy*wtmp) + &
                             Minv_mrt(16,l)*(pyz*utmp + pxz*vtmp + pxy*wtmp) + &
                             Minv_mrt(17,l)*(pxx*vtmp**TWO + FOUR*pxy*utmp*vtmp + pyy*utmp**TWO) + &
                             Minv_mrt(18,l)*(pxx*wtmp**TWO + FOUR*pxz*utmp*wtmp + pzz*utmp**TWO) + &
                             Minv_mrt(19,l)*(pyy*wtmp**TWO + FOUR*pyz*vtmp*wtmp + pzz*vtmp**TWO) + &
                             Minv_mrt(20,l)*(pxy*wtmp**TWO + TWO*pxz*vtmp*wtmp + TWO*pyz*utmp*wtmp + pzz*utmp*vtmp) + &
                             Minv_mrt(21,l)*(TWO*pxy*vtmp*wtmp + pxz*vtmp**TWO + pyy*utmp*wtmp + TWO*pyz*utmp*vtmp) + &
                             Minv_mrt(22,l)*(pxx*vtmp*wtmp + TWO*pxy*utmp*wtmp + TWO*pxz*utmp*vtmp + pyz*utmp**TWO) + &
                             Minv_mrt(23,l)*(pxx*vtmp*wtmp**TWO + TWO*pxy*utmp*wtmp**TWO + FOUR*pxz*utmp*vtmp*wtmp + &
                                              TWO*pyz*utmp**TWO*wtmp + pzz*utmp**TWO*vtmp) + &
                             Minv_mrt(24,l)*(pxx*vtmp**TWO*wtmp + FOUR*pxy*utmp*vtmp*wtmp + TWO*pxz*utmp*vtmp**TWO + &
                                              pyy*utmp**TWO*wtmp + TWO*pyz*utmp**TWO*vtmp) + &
                             Minv_mrt(25,l)*(TWO*pxy*vtmp*wtmp**TWO + TWO*pxz*vtmp**TWO*wtmp + pyy*utmp*wtmp**TWO + &
                                              FOUR*pyz*utmp*vtmp*wtmp + pzz*utmp*vtmp**TWO) + &
                             Minv_mrt(26,l)*(pxx*vtmp**TWO*wtmp**TWO + FOUR*pxy*utmp*vtmp*wtmp**TWO + FOUR*pxz*utmp*vtmp**TWO*wtmp + &
                                              pyy*utmp**TWO*wtmp**TWO + FOUR*pyz*utmp**TWO*vtmp*wtmp + pzz*utmp**TWO*vtmp**TWO)
#endif
                   ! F_discr = p(l)*(((dex(l) - utmp) + udotc * dex(l))*forcex &
                   ! + ((dey(l) - vtmp) + udotc * dey(l))*forcey &
                   ! + ((dez(l) - wtmp) + udotc * dez(l))*forcez)/(cssq*rhophi_loc)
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
                 
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
       endif
       
	   gj=ly-1
       subchords(2)=(gj-1)/ny
	   if(subchords(2)==coords(2))then
#ifdef ACCNOKERNELS
	     !$acc parallel loop collapse(2) independent present(openbc_type_y,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
         !$acc& ) private(i,j,k,l,gi,gj,gk,uu,udotc)
#else
	     !$acc kernels present(openbc_type_y,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
	     !$acc& )
	     !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk,uu,udotc)
#endif	    
	     do k=1,nz
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gk=nz*coords(3)+k
			 if(gi>=ilo .and. gi<=ihi .and. gk>=klo .and. gk<=khi)then  
			   j=ny-1
			   gj=ny*coords(2)+j
               if(isfluid(i,j,k) .ne. -1)cycle
	           
	             xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
                 yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
                 zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
				 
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

				 if(openbc_type_y(2)==2)then
				   presstmp=press
				   utmp=u
				   vtmp=v
				   wtmp=w
				 elseif(openbc_type_y(2)==1)then
				   presstmp=openbc_press_y(2)
				   utmp=u
				   vtmp=v
				   wtmp=w
				 else
				   presstmp=press
				   utmp=openbc_u_y(2)
				   vtmp=openbc_v_y(2)
				   wtmp=openbc_w_y(2)
				 endif
	             pxx=pxx - u*u 
	             pyy=pyy - v*v 
	             pzz=pzz - w*w 
	             pxy=pxy - u*v
	             pxz=pxz - u*w
	             pyz=pyz - v*w
	             
#ifdef TWOCOMPONENT	 
                 phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	           
#ifdef DENSRATIO
			     rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
		         rhophi_loc = ONE 
#endif

#ifdef TWOCOMPONENT

			     visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc

						
			     tau_loc=(visc_loc*invcssq + HALF) !this is a tau
						
			     omega_loc=ONE/tau_loc !this is an omega
						
#else
			     omega_loc=omega
#endif		
                 uu=HALF*(utmp*utmp + vtmp*vtmp+ wtmp*wtmp)*invcssq
				 !$acc loop seq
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
                   !F_discr = p(l)*(dex(l)*forcex &
                   ! + dey(l)*forcey &
                   ! + dez(l)*forcez)/(cssq*rhophi_loc)
		           fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		           opress=opress - fpost
		           ou=ou - fpost*dex(l)
		           ov=ov - fpost*dey(l)
		           ow=ow - fpost*dez(l)
		           opxx=opxx - fpost*(dex(l)*dex(l)-cssq)
                   opyy=opyy - fpost*(dey(l)*dey(l)-cssq)
                   opzz=opzz - fpost*(dez(l)*dez(l)-cssq)
                   opxy=opxy - fpost*dex(l)*dey(l)
                   opxz=opxz - fpost*dex(l)*dez(l)
                   opyz=opyz - fpost*dey(l)*dez(l)	
		           udotc=(utmp*dex(l) + vtmp*dey(l)+ wtmp*dez(l))*invcssq
		           feq=p(l)*(presstmp + udotc+ HALF*udotc*udotc - uu)
		           fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		            + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	                + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		            + TWO*(dey(l)*dez(l))*pyz)
#if defined(HIGHORDER) && (LATTICE == 27)
                     feq=feq+Minv_mrt(10,l)*utmp*utmp*vtmp + &
                             Minv_mrt(11,l)*utmp*utmp*wtmp + &
                             Minv_mrt(12,l)*utmp*vtmp*vtmp + &
                             Minv_mrt(13,l)*utmp*wtmp*wtmp + &
                             Minv_mrt(14,l)*vtmp*wtmp*wtmp + &
                             Minv_mrt(15,l)*vtmp*vtmp*wtmp + &
                             Minv_mrt(16,l)*utmp*vtmp*wtmp + &
                             Minv_mrt(17,l)*utmp*utmp*vtmp*vtmp + &
                             Minv_mrt(18,l)*utmp*utmp*wtmp*wtmp + &
                             Minv_mrt(19,l)*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(20,l)*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(21,l)*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(22,l)*utmp*utmp*vtmp*wtmp + &
                             Minv_mrt(23,l)*utmp*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(24,l)*utmp*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(25,l)*utmp*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(26,l)*utmp*utmp*vtmp*vtmp*wtmp*wtmp
                     fneq1=fneq1+Minv_mrt(10,l)*(TWO*pxy*utmp + pxx*vtmp) + &
                             Minv_mrt(11,l)*(TWO*pxz*utmp + pxx*wtmp) + &
                             Minv_mrt(12,l)*(pyy*utmp + TWO*pxy*vtmp) + &
                             Minv_mrt(13,l)*(pzz*utmp + TWO*pxz*wtmp)+ &
                             Minv_mrt(14,l)*(pzz*vtmp + TWO*pyz*wtmp) + &
                             Minv_mrt(15,l)*(TWO*pyz*vtmp + pyy*wtmp) + &
                             Minv_mrt(16,l)*(pyz*utmp + pxz*vtmp + pxy*wtmp) + &
                             Minv_mrt(17,l)*(pxx*vtmp**TWO + FOUR*pxy*utmp*vtmp + pyy*utmp**TWO) + &
                             Minv_mrt(18,l)*(pxx*wtmp**TWO + FOUR*pxz*utmp*wtmp + pzz*utmp**TWO) + &
                             Minv_mrt(19,l)*(pyy*wtmp**TWO + FOUR*pyz*vtmp*wtmp + pzz*vtmp**TWO) + &
                             Minv_mrt(20,l)*(pxy*wtmp**TWO + TWO*pxz*vtmp*wtmp + TWO*pyz*utmp*wtmp + pzz*utmp*vtmp) + &
                             Minv_mrt(21,l)*(TWO*pxy*vtmp*wtmp + pxz*vtmp**TWO + pyy*utmp*wtmp + TWO*pyz*utmp*vtmp) + &
                             Minv_mrt(22,l)*(pxx*vtmp*wtmp + TWO*pxy*utmp*wtmp + TWO*pxz*utmp*vtmp + pyz*utmp**TWO) + &
                             Minv_mrt(23,l)*(pxx*vtmp*wtmp**TWO + TWO*pxy*utmp*wtmp**TWO + FOUR*pxz*utmp*vtmp*wtmp + &
                                              TWO*pyz*utmp**TWO*wtmp + pzz*utmp**TWO*vtmp) + &
                             Minv_mrt(24,l)*(pxx*vtmp**TWO*wtmp + FOUR*pxy*utmp*vtmp*wtmp + TWO*pxz*utmp*vtmp**TWO + &
                                              pyy*utmp**TWO*wtmp + TWO*pyz*utmp**TWO*vtmp) + &
                             Minv_mrt(25,l)*(TWO*pxy*vtmp*wtmp**TWO + TWO*pxz*vtmp**TWO*wtmp + pyy*utmp*wtmp**TWO + &
                                              FOUR*pyz*utmp*vtmp*wtmp + pzz*utmp*vtmp**TWO) + &
                             Minv_mrt(26,l)*(pxx*vtmp**TWO*wtmp**TWO + FOUR*pxy*utmp*vtmp*wtmp**TWO + FOUR*pxz*utmp*vtmp**TWO*wtmp + &
                                              pyy*utmp**TWO*wtmp**TWO + FOUR*pyz*utmp**TWO*vtmp*wtmp + pzz*utmp**TWO*vtmp**TWO)
#endif
                   ! F_discr = p(l)*(((dex(l) - utmp) + udotc * dex(l))*forcex &
                   ! + ((dey(l) - vtmp) + udotc * dey(l))*forcey &
                   ! + ((dez(l) - wtmp) + udotc * dez(l))*forcez)/(cssq*rhophi_loc)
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
                 
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
	 endif

	 ! z faces: planes gk = 2 and gk = lz-1 (rows ilo..ihi, jlo..jhi), openbc_type_z(1:2)
	 if(pbc_z.eq.0)then
	   gk=2
       subchords(3)=(gk-1)/nz
	   if(subchords(3)==coords(3))then
#ifdef ACCNOKERNELS
	     !$acc parallel loop collapse(2) independent present(openbc_type_z,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
	     !$acc& ) private(i,j,k,l,gi,gj,gk,uu,udotc)
#else
	     !$acc kernels present(openbc_type_z,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
	     !$acc& )
	     !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk,uu,udotc)
#endif	    
	     do j=1,ny
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gj=ny*coords(2)+j
			 if(gi>=ilo .and. gi<=ihi .and. gj>=jlo .and. gj<=jhi)then
	           k=2
               gk=nz*coords(3)+k
               if(isfluid(i,j,k) .ne. -1)cycle
	           
	             xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
                 yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
                 zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
				 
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

				 if(openbc_type_z(1)==2)then
				   presstmp=press
				   utmp=u
				   vtmp=v
				   wtmp=w
				 elseif(openbc_type_z(1)==1)then
				   presstmp=openbc_press_z(1)
				   utmp=u
				   vtmp=v
				   wtmp=w
				 else
				   presstmp=press
				   utmp=openbc_u_z(1)
				   vtmp=openbc_v_z(1)
				   wtmp=openbc_w_z(1)
				 endif
	             pxx=pxx - u*u 
	             pyy=pyy - v*v 
	             pzz=pzz - w*w 
	             pxy=pxy - u*v
	             pxz=pxz - u*w
	             pyz=pyz - v*w

#ifdef TWOCOMPONENT	 
                 phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	           
#ifdef DENSRATIO
			     rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
		         rhophi_loc = ONE 
#endif

#ifdef TWOCOMPONENT

			     visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc

						
			     tau_loc=(visc_loc*invcssq + HALF) !this is a tau
						
			     omega_loc=ONE/tau_loc !this is an omega
						
#else
			     omega_loc=omega
#endif		
                 uu=HALF*(utmp*utmp + vtmp*vtmp+ wtmp*wtmp)*invcssq
				 !$acc loop seq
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
                   !F_discr = p(l)*(dex(l)*forcex &
                   ! + dey(l)*forcey &
                   ! + dez(l)*forcez)/(cssq*rhophi_loc)
		           fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		           opress=opress - fpost
		           ou=ou - fpost*dex(l)
		           ov=ov - fpost*dey(l)
		           ow=ow - fpost*dez(l)
		           opxx=opxx - fpost*(dex(l)*dex(l)-cssq)
                   opyy=opyy - fpost*(dey(l)*dey(l)-cssq)
                   opzz=opzz - fpost*(dez(l)*dez(l)-cssq)
                   opxy=opxy - fpost*dex(l)*dey(l)
                   opxz=opxz - fpost*dex(l)*dez(l)
                   opyz=opyz - fpost*dey(l)*dez(l)	
		           udotc=(utmp*dex(l) + vtmp*dey(l)+ wtmp*dez(l))*invcssq
		           feq=p(l)*(presstmp + udotc+ HALF*udotc*udotc - uu)
		           fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		            + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	                + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		            + TWO*(dey(l)*dez(l))*pyz)
#if defined(HIGHORDER) && (LATTICE == 27)
                     feq=feq+Minv_mrt(10,l)*utmp*utmp*vtmp + &
                             Minv_mrt(11,l)*utmp*utmp*wtmp + &
                             Minv_mrt(12,l)*utmp*vtmp*vtmp + &
                             Minv_mrt(13,l)*utmp*wtmp*wtmp + &
                             Minv_mrt(14,l)*vtmp*wtmp*wtmp + &
                             Minv_mrt(15,l)*vtmp*vtmp*wtmp + &
                             Minv_mrt(16,l)*utmp*vtmp*wtmp + &
                             Minv_mrt(17,l)*utmp*utmp*vtmp*vtmp + &
                             Minv_mrt(18,l)*utmp*utmp*wtmp*wtmp + &
                             Minv_mrt(19,l)*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(20,l)*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(21,l)*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(22,l)*utmp*utmp*vtmp*wtmp + &
                             Minv_mrt(23,l)*utmp*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(24,l)*utmp*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(25,l)*utmp*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(26,l)*utmp*utmp*vtmp*vtmp*wtmp*wtmp
                     fneq1=fneq1+Minv_mrt(10,l)*(TWO*pxy*utmp + pxx*vtmp) + &
                             Minv_mrt(11,l)*(TWO*pxz*utmp + pxx*wtmp) + &
                             Minv_mrt(12,l)*(pyy*utmp + TWO*pxy*vtmp) + &
                             Minv_mrt(13,l)*(pzz*utmp + TWO*pxz*wtmp)+ &
                             Minv_mrt(14,l)*(pzz*vtmp + TWO*pyz*wtmp) + &
                             Minv_mrt(15,l)*(TWO*pyz*vtmp + pyy*wtmp) + &
                             Minv_mrt(16,l)*(pyz*utmp + pxz*vtmp + pxy*wtmp) + &
                             Minv_mrt(17,l)*(pxx*vtmp**TWO + FOUR*pxy*utmp*vtmp + pyy*utmp**TWO) + &
                             Minv_mrt(18,l)*(pxx*wtmp**TWO + FOUR*pxz*utmp*wtmp + pzz*utmp**TWO) + &
                             Minv_mrt(19,l)*(pyy*wtmp**TWO + FOUR*pyz*vtmp*wtmp + pzz*vtmp**TWO) + &
                             Minv_mrt(20,l)*(pxy*wtmp**TWO + TWO*pxz*vtmp*wtmp + TWO*pyz*utmp*wtmp + pzz*utmp*vtmp) + &
                             Minv_mrt(21,l)*(TWO*pxy*vtmp*wtmp + pxz*vtmp**TWO + pyy*utmp*wtmp + TWO*pyz*utmp*vtmp) + &
                             Minv_mrt(22,l)*(pxx*vtmp*wtmp + TWO*pxy*utmp*wtmp + TWO*pxz*utmp*vtmp + pyz*utmp**TWO) + &
                             Minv_mrt(23,l)*(pxx*vtmp*wtmp**TWO + TWO*pxy*utmp*wtmp**TWO + FOUR*pxz*utmp*vtmp*wtmp + &
                                              TWO*pyz*utmp**TWO*wtmp + pzz*utmp**TWO*vtmp) + &
                             Minv_mrt(24,l)*(pxx*vtmp**TWO*wtmp + FOUR*pxy*utmp*vtmp*wtmp + TWO*pxz*utmp*vtmp**TWO + &
                                              pyy*utmp**TWO*wtmp + TWO*pyz*utmp**TWO*vtmp) + &
                             Minv_mrt(25,l)*(TWO*pxy*vtmp*wtmp**TWO + TWO*pxz*vtmp**TWO*wtmp + pyy*utmp*wtmp**TWO + &
                                              FOUR*pyz*utmp*vtmp*wtmp + pzz*utmp*vtmp**TWO) + &
                             Minv_mrt(26,l)*(pxx*vtmp**TWO*wtmp**TWO + FOUR*pxy*utmp*vtmp*wtmp**TWO + FOUR*pxz*utmp*vtmp**TWO*wtmp + &
                                              pyy*utmp**TWO*wtmp**TWO + FOUR*pyz*utmp**TWO*vtmp*wtmp + pzz*utmp**TWO*vtmp**TWO)
#endif
                   ! F_discr = p(l)*(((dex(l) - utmp) + udotc * dex(l))*forcex &
                   ! + ((dey(l) - vtmp) + udotc * dey(l))*forcey &
                   ! + ((dez(l) - wtmp) + udotc * dez(l))*forcez)/(cssq*rhophi_loc)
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
                 
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
	   
	   gk=lz-1
       subchords(3)=(gk-1)/nz
	   if(subchords(3)==coords(3))then			   
#ifdef ACCNOKERNELS
	     !$acc parallel loop collapse(2) independent present(openbc_type_z,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
	     !$acc& ) private(i,j,k,l,gi,gj,gk,uu,udotc)
#else
	     !$acc kernels present(openbc_type_z,hfields_in,hfields_out &
#ifdef TWOCOMPONENT	
         !$acc& ,phifields_s &
#endif		     
	     !$acc& )
	     !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk,uu,udotc)
#endif	    
	     do j=1,ny
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gj=ny*coords(2)+j
			 if(gi>=ilo .and. gi<=ihi .and. gj>=jlo .and. gj<=jhi)then  
			   k=nz-1
               gk=nz*coords(3)+k
               if(isfluid(i,j,k) .ne. -1)cycle
	           
	             xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
                 yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
                 zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
                 myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
                 ii=i-xblock*TILE_DIMx+2*TILE_DIMx
                 jj=j-yblock*TILE_DIMy+2*TILE_DIMy
                 kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
				 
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

				 if(openbc_type_z(2)==2)then
				   presstmp=press
				   utmp=u
				   vtmp=v
				   wtmp=w
				 elseif(openbc_type_z(2)==1)then
				   presstmp=openbc_press_z(2)
				   utmp=u
				   vtmp=v
				   wtmp=w
				 else
				   presstmp=press
				   utmp=openbc_u_z(2)
				   vtmp=openbc_v_z(2)
				   wtmp=openbc_w_z(2)
				 endif
	             pxx=pxx - u*u 
	             pyy=pyy - v*v 
	             pzz=pzz - w*w 
	             pxy=pxy - u*v
	             pxz=pxz - u*w
	             pyz=pyz - v*w

#ifdef TWOCOMPONENT	 
                 phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
#endif	           
#ifdef DENSRATIO
			     rhophi_loc = rho_r*phi_loc+(ONE-phi_loc)*rho_b 
#else
		         rhophi_loc = ONE 
#endif

#ifdef TWOCOMPONENT

			     visc_loc=(rho_r*visc1*phi_loc+(1.0_db-phi_loc)*visc2*rho_b)/rhophi_loc

						
			     tau_loc=(visc_loc*invcssq + HALF) !this is a tau
						
			     omega_loc=ONE/tau_loc !this is an omega
						
#else
			     omega_loc=omega
#endif		

                 uu=HALF*(utmp*utmp + vtmp*vtmp+ wtmp*wtmp)*invcssq
				 !$acc loop seq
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
                   !F_discr = p(l)*(dex(l)*forcex &
                   ! + dey(l)*forcey &
                   ! + dez(l)*forcez)/(cssq*rhophi_loc)
		           fpost=feq + (ONE-omega_loc)*fneq1 !+ HALF*(F_discr)	
		           opress=opress - fpost
		           ou=ou - fpost*dex(l)
		           ov=ov - fpost*dey(l)
		           ow=ow - fpost*dez(l)
		           opxx=opxx - fpost*(dex(l)*dex(l)-cssq)
                   opyy=opyy - fpost*(dey(l)*dey(l)-cssq)
                   opzz=opzz - fpost*(dez(l)*dez(l)-cssq)
                   opxy=opxy - fpost*dex(l)*dey(l)
                   opxz=opxz - fpost*dex(l)*dez(l)
                   opyz=opyz - fpost*dey(l)*dez(l)	
		           udotc=(utmp*dex(l) + vtmp*dey(l)+ wtmp*dez(l))*invcssq
		           feq=p(l)*(presstmp + udotc+ HALF*udotc*udotc - uu)
		           fneq1=p(l)*(HALF/(cssq*cssq))*( (dex(l)*dex(l)-cssq)*pxx &
		            + (dey(l)*dey(l)-cssq)*pyy + (dez(l)*dez(l)-cssq)*pzz &
	                + TWO*(dex(l)*dey(l))*pxy + TWO*(dex(l)*dez(l))*pxz &
		            + TWO*(dey(l)*dez(l))*pyz)
#if defined(HIGHORDER) && (LATTICE == 27)
                     feq=feq+Minv_mrt(10,l)*utmp*utmp*vtmp + &
                             Minv_mrt(11,l)*utmp*utmp*wtmp + &
                             Minv_mrt(12,l)*utmp*vtmp*vtmp + &
                             Minv_mrt(13,l)*utmp*wtmp*wtmp + &
                             Minv_mrt(14,l)*vtmp*wtmp*wtmp + &
                             Minv_mrt(15,l)*vtmp*vtmp*wtmp + &
                             Minv_mrt(16,l)*utmp*vtmp*wtmp + &
                             Minv_mrt(17,l)*utmp*utmp*vtmp*vtmp + &
                             Minv_mrt(18,l)*utmp*utmp*wtmp*wtmp + &
                             Minv_mrt(19,l)*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(20,l)*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(21,l)*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(22,l)*utmp*utmp*vtmp*wtmp + &
                             Minv_mrt(23,l)*utmp*utmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(24,l)*utmp*utmp*vtmp*vtmp*wtmp + &
                             Minv_mrt(25,l)*utmp*vtmp*vtmp*wtmp*wtmp + &
                             Minv_mrt(26,l)*utmp*utmp*vtmp*vtmp*wtmp*wtmp
                     fneq1=fneq1+Minv_mrt(10,l)*(TWO*pxy*utmp + pxx*vtmp) + &
                             Minv_mrt(11,l)*(TWO*pxz*utmp + pxx*wtmp) + &
                             Minv_mrt(12,l)*(pyy*utmp + TWO*pxy*vtmp) + &
                             Minv_mrt(13,l)*(pzz*utmp + TWO*pxz*wtmp)+ &
                             Minv_mrt(14,l)*(pzz*vtmp + TWO*pyz*wtmp) + &
                             Minv_mrt(15,l)*(TWO*pyz*vtmp + pyy*wtmp) + &
                             Minv_mrt(16,l)*(pyz*utmp + pxz*vtmp + pxy*wtmp) + &
                             Minv_mrt(17,l)*(pxx*vtmp**TWO + FOUR*pxy*utmp*vtmp + pyy*utmp**TWO) + &
                             Minv_mrt(18,l)*(pxx*wtmp**TWO + FOUR*pxz*utmp*wtmp + pzz*utmp**TWO) + &
                             Minv_mrt(19,l)*(pyy*wtmp**TWO + FOUR*pyz*vtmp*wtmp + pzz*vtmp**TWO) + &
                             Minv_mrt(20,l)*(pxy*wtmp**TWO + TWO*pxz*vtmp*wtmp + TWO*pyz*utmp*wtmp + pzz*utmp*vtmp) + &
                             Minv_mrt(21,l)*(TWO*pxy*vtmp*wtmp + pxz*vtmp**TWO + pyy*utmp*wtmp + TWO*pyz*utmp*vtmp) + &
                             Minv_mrt(22,l)*(pxx*vtmp*wtmp + TWO*pxy*utmp*wtmp + TWO*pxz*utmp*vtmp + pyz*utmp**TWO) + &
                             Minv_mrt(23,l)*(pxx*vtmp*wtmp**TWO + TWO*pxy*utmp*wtmp**TWO + FOUR*pxz*utmp*vtmp*wtmp + &
                                              TWO*pyz*utmp**TWO*wtmp + pzz*utmp**TWO*vtmp) + &
                             Minv_mrt(24,l)*(pxx*vtmp**TWO*wtmp + FOUR*pxy*utmp*vtmp*wtmp + TWO*pxz*utmp*vtmp**TWO + &
                                              pyy*utmp**TWO*wtmp + TWO*pyz*utmp**TWO*vtmp) + &
                             Minv_mrt(25,l)*(TWO*pxy*vtmp*wtmp**TWO + TWO*pxz*vtmp**TWO*wtmp + pyy*utmp*wtmp**TWO + &
                                              FOUR*pyz*utmp*vtmp*wtmp + pzz*utmp*vtmp**TWO) + &
                             Minv_mrt(26,l)*(pxx*vtmp**TWO*wtmp**TWO + FOUR*pxy*utmp*vtmp*wtmp**TWO + FOUR*pxz*utmp*vtmp**TWO*wtmp + &
                                              pyy*utmp**TWO*wtmp**TWO + FOUR*pyz*utmp**TWO*vtmp*wtmp + pzz*utmp**TWO*vtmp**TWO)
#endif
                   ! F_discr = p(l)*(((dex(l) - utmp) + udotc * dex(l))*forcex &
                   ! + ((dey(l) - vtmp) + udotc * dey(l))*forcey &
                   ! + ((dez(l) - wtmp) + udotc * dez(l))*forcez)/(cssq*rhophi_loc)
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
             
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
	 endif
#endif


   endsubroutine bcs_mesoscopic_hfields

   ! bcs_mesoscopic_phifields: boundary conditions on phi, active with INTERNAL_OBSTACLES and
   ! TWOCOMPONENT. Called once before the time loop, after a halo exchange of phi (a donor can be
   ! a halo node), and, in each half step, after the compute_norm_interface kernels and the
   ! auxfields halo exchange (PHI_int_boundary_kernel reads phi, n and |grad phi| at the donor
   ! nodes). Each rank writes the ghosts of its own solid nodes only; the neighbour ranks see them
   ! after the next halo exchange of phi.
   ! 1) ghost phi with contact angle on the solid nodes next to the fluid (PHI_int_boundary_cuda);
   ! 2) with openbc = 1, phi on the solid planes gi = 1 and gi = lx (y, z alike) is copied from the
   !    adjacent fluid plane (zero normal gradient), replacing there the value of 1), on every row
   !    of the plane except those on the face planes of a non-periodic transverse axis (edges);
   ! 3) with BCPHIFLUX, the inflow of phi through the non-periodic faces is added to
   !    global_phi_change, which enters the target of phase_mass_correction.
   subroutine bcs_mesoscopic_phifields(hfields_s,phifields_s)

     implicit none
     real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: hfields_s,phifields_s

     integer :: subchords(3)
     integer :: ii,jj,kk,l,lopp
	 real(kind=db) :: feq, fneq1,utmp,vtmp,wtmp,rhophi_loc,phi_loc
#ifdef TWOCOMPONENT	  
	 real(kind=db) :: phitemp,phi_inflow
#endif
#if defined(PHASE_CHANGE) || defined(INTERNAL_OBSTACLES)
	 real(kind=db) :: visc_loc,omega_loc,tau_loc
#endif
#if defined(INTERNAL_OBSTACLES)
	 real(kind=db) :: wet_R,rhotemp,phiavg, wet_thresh_low, wet_thresh_high,grad_thresh,phi_adj,weight,correc
	 real(kind=db) :: phi_fluid,gradfix,gradfiy,grad_parallel,theta_rad,cot_theta,phi_ghost,dphi_dz,gradfiz
	 integer :: conter
	 logical :: found
#endif
     integer :: xblock,yblock,zblock,myblock
     integer :: oxblock,oyblock,ozblock,omyblock
     real(kind=db) :: press,u,v,w,pxx,pyy,pzz,pxy,pxz,pyz
     real(kind=db) :: opress,ou,ov,ow,opxx,opyy,opzz,opxy,opxz,opyz
     integer :: oi,oj,ok
     integer :: iii,jjj,kkk
     integer :: oii,ojj,okk
     integer :: ilo,ihi,jlo,jhi,klo,khi


#if defined(INTERNAL_OBSTACLES)


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!  phase field bcs3D
#ifdef TWOCOMPONENT

     call PHI_int_boundary_cuda(hfields_s,phifields_s)
	 
  ! 2) open faces: zero normal gradient of phi on the solid face planes. The rows copied on a
  ! face plane are all those along a periodic transverse axis; along a non-periodic transverse
  ! axis the rows on its own face planes (the edges and corners with another face) are left to 1).
  ! Until 2026-12 (O8b, B2) the rows gi, gj, gk = 1 and l were excluded also along periodic axes,
  ! so those face-plane nodes kept the start-up value or the ghost of 1).
  if(openbc==1)then
     ilo=2; ihi=lx-1; jlo=2; jhi=ly-1; klo=2; khi=lz-1
     if(pbc_x==1)then
       ilo=1; ihi=lx
     endif
     if(pbc_y==1)then
       jlo=1; jhi=ly
     endif
     if(pbc_z==1)then
       klo=1; khi=lz
     endif
	 
	 if(pbc_x.eq.0)then
	   gi=1
       subchords(1)=(gi-1)/nx
	   if(subchords(1)==coords(1))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(phifields_s &
		 !$acc& ) private(i,j,k,l,gi,gj,gk)
#else
		 !$acc kernels present(phifields_s &
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk)
#endif	    
	     do k=1,nz
		   do j=1,ny
			 gj=ny*coords(2)+j
			 gk=nz*coords(3)+k
			 if(gj>=jlo .and. gj<=jhi .and. gk>=klo .and. gk<=khi)then
	           i=1
	           
	           oi=i+1
               oj=j
               ok=k
	           
	           xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
                  
               oxblock=(oi+2*TILE_DIMx-1)/TILE_DIMx   
               oyblock=(oj+2*TILE_DIMy-1)/TILE_DIMy     
               ozblock=(ok+2*TILE_DIMz-1)/TILE_DIMz 
               omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
               oii=oi-oxblock*TILE_DIMx+2*TILE_DIMx
               ojj=oj-oyblock*TILE_DIMy+2*TILE_DIMy
               okk=ok-ozblock*TILE_DIMz+2*TILE_DIMz
	           
	           phifields_s(ii,jj,kk,1,myblock)= &
	            phifields_s(oii,ojj,okk,1,omyblock)
			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
			  
			  
	   gi=lx
       subchords(1)=(gi-1)/nx
	   if(subchords(1)==coords(1))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(phifields_s &
		 !$acc& ) private(i,j,k,l,gi,gj,gk)
#else
		 !$acc kernels present(phifields_s &
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk)
#endif	    
	     do k=1,nz
		   do j=1,ny
			 gj=ny*coords(2)+j
			 gk=nz*coords(3)+k
			 if(gj>=jlo .and. gj<=jhi .and. gk>=klo .and. gk<=khi)then
			   i=nx

	           oi=i-1
               oj=j
               ok=k
	           
	           xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
                  
               oxblock=(oi+2*TILE_DIMx-1)/TILE_DIMx   
               oyblock=(oj+2*TILE_DIMy-1)/TILE_DIMy     
               ozblock=(ok+2*TILE_DIMz-1)/TILE_DIMz 
               omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
               oii=oi-oxblock*TILE_DIMx+2*TILE_DIMx
               ojj=oj-oyblock*TILE_DIMy+2*TILE_DIMy
               okk=ok-ozblock*TILE_DIMz+2*TILE_DIMz
	           
	           phifields_s(ii,jj,kk,1,myblock)= &
	            phifields_s(oii,ojj,okk,1,omyblock)

			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
	 endif	
	    
	 if(pbc_y.eq.0)then
	   gj=1
       subchords(2)=(gj-1)/ny
	   if(subchords(2)==coords(2))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(phifields_s)
#else
		 !$acc kernels present(phifields_s &
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk)
#endif	    
	     do k=1,nz
		   do i=1,nx
		     gi=nx*coords(1)+i
			 gk=nz*coords(3)+k
			 if(gi>=ilo .and. gi<=ihi .and. gk>=klo .and. gk<=khi)then
	           j=1

	           oi=i
               oj=j+1
               ok=k
	           
	           xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
                  
               oxblock=(oi+2*TILE_DIMx-1)/TILE_DIMx   
               oyblock=(oj+2*TILE_DIMy-1)/TILE_DIMy     
               ozblock=(ok+2*TILE_DIMz-1)/TILE_DIMz 
               omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
               oii=oi-oxblock*TILE_DIMx+2*TILE_DIMx
               ojj=oj-oyblock*TILE_DIMy+2*TILE_DIMy
               okk=ok-ozblock*TILE_DIMz+2*TILE_DIMz
	           
	           phifields_s(ii,jj,kk,1,myblock)= &
	            phifields_s(oii,ojj,okk,1,omyblock)

			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif			   
	   endif
	    
	   gj=ly
       subchords(2)=(gj-1)/ny
	   if(subchords(2)==coords(2))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(phifields_s)
#else
		 !$acc kernels present(phifields_s &
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk)
#endif	  
	     do k=1,nz
		   do i=1,nx
		     gi=nx*coords(1)+i
			 gk=nz*coords(3)+k
			 if(gi>=ilo .and. gi<=ihi .and. gk>=klo .and. gk<=khi)then  
			   j=ny

	           oi=i
               oj=j-1
               ok=k
	           
	           xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
                  
               oxblock=(oi+2*TILE_DIMx-1)/TILE_DIMx   
               oyblock=(oj+2*TILE_DIMy-1)/TILE_DIMy     
               ozblock=(ok+2*TILE_DIMz-1)/TILE_DIMz 
               omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
               oii=oi-oxblock*TILE_DIMx+2*TILE_DIMx
               ojj=oj-oyblock*TILE_DIMy+2*TILE_DIMy
               okk=ok-ozblock*TILE_DIMz+2*TILE_DIMz
	           
	           phifields_s(ii,jj,kk,1,myblock)= &
	            phifields_s(oii,ojj,okk,1,omyblock)

			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
	 endif	    

	 if(pbc_z.eq.0)then
	   gk=1
       subchords(3)=(gk-1)/nz
	   if(subchords(3)==coords(3))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(phifields_s &
		 !$acc& ) private(i,j,k,l,gi,gj,gk)
#else
		 !$acc kernels present(phifields_s &
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk)
#endif	    
	     do j=1,ny
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gj=ny*coords(2)+j
			 if(gi>=ilo .and. gi<=ihi .and. gj>=jlo .and. gj<=jhi)then
	           k=1

	           oi=i
               oj=j
               ok=k+1
	           
	           xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
                  
               oxblock=(oi+2*TILE_DIMx-1)/TILE_DIMx   
               oyblock=(oj+2*TILE_DIMy-1)/TILE_DIMy     
               ozblock=(ok+2*TILE_DIMz-1)/TILE_DIMz 
               omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
               oii=oi-oxblock*TILE_DIMx+2*TILE_DIMx
               ojj=oj-oyblock*TILE_DIMy+2*TILE_DIMy
               okk=ok-ozblock*TILE_DIMz+2*TILE_DIMz
	           
	           phifields_s(ii,jj,kk,1,myblock)= &
	            phifields_s(oii,ojj,okk,1,omyblock)

			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
			   
	   gk=lz
       subchords(3)=(gk-1)/nz
	   if(subchords(3)==coords(3))then
#ifdef ACCNOKERNELS
		 !$acc parallel loop collapse(2) independent present(phifields_s &
		 !$acc& ) private(i,j,k,l,gi,gj,gk)
#else
		 !$acc kernels present(phifields_s &
		 !$acc& )
		 !$acc loop collapse(2) independent private(i,j,k,l,gi,gj,gk)
#endif	    
	     do j=1,ny
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gj=ny*coords(2)+j
			 if(gi>=ilo .and. gi<=ihi .and. gj>=jlo .and. gj<=jhi)then
			   k=nz

	           oi=i
               oj=j
               ok=k-1
	           
	           xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
               yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
               zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
               myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
               ii=i-xblock*TILE_DIMx+2*TILE_DIMx
               jj=j-yblock*TILE_DIMy+2*TILE_DIMy
               kk=k-zblock*TILE_DIMz+2*TILE_DIMz 
                  
               oxblock=(oi+2*TILE_DIMx-1)/TILE_DIMx   
               oyblock=(oj+2*TILE_DIMy-1)/TILE_DIMy     
               ozblock=(ok+2*TILE_DIMz-1)/TILE_DIMz 
               omyblock=(oxblock-1)+(oyblock-1)*nxblock+(ozblock-1)*nxyblock+1
               oii=oi-oxblock*TILE_DIMx+2*TILE_DIMx
               ojj=oj-oyblock*TILE_DIMy+2*TILE_DIMy
               okk=ok-ozblock*TILE_DIMz+2*TILE_DIMz
	           
	           phifields_s(ii,jj,kk,1,myblock)= &
	            phifields_s(oii,ojj,okk,1,omyblock)

			 endif
	       enddo
	     enddo
#ifdef ACCNOKERNELS
         !$acc end parallel loop
#else
         !$acc end kernels
#endif
	   endif
	 endif	
  endif      			

!******************inflow of phi for the phase-mass target
  ! 3) With BCPHIFLUX the face loops compute at every call the net inflow of phi through the
  ! non-periodic faces, i.e. the sum of u_n phi over the fluid nodes of the first fluid planes
  ! (+ at gi = 2, - at gi = lx-1; v and w on the y and z faces), summed over the ranks, and add it
  ! to global_phi_change, the inflow since the start; without BCPHIFLUX global_phi_change stays
  ! zero. phase_mass_correction, at the start of the next half step, adds it to the target.
#ifdef BCPHIFLUX
	 phi_inflow=ZERO
	 if(pbc_x.eq.0)then
	   gi=2
       subchords(1)=(gi-1)/nx
	   if(subchords(1)==coords(1))then
		 !$acc parallel loop collapse(2) reduction(+:phi_inflow) present(phifields_s &
		 !$acc& ,hfields_s) private(i,j,k,l,gi,gj,gk &
		 !$acc& ,phitemp,conter,xblock,yblock,zblock,myblock,ii,jj,kk,phi_loc,utmp)  
	     do k=1,nz
		   do j=1,ny
			 gj=ny*coords(2)+j
			 gk=nz*coords(3)+k
	         i=2
	         gi=nx*coords(1)+i
	         if(isfluid(i,j,k) .ne. -1)cycle
	         xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
             zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
             myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
             ii=i-xblock*TILE_DIMx+2*TILE_DIMx
             jj=j-yblock*TILE_DIMy+2*TILE_DIMy
             kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

	         phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	         utmp=real(hfields_s(ii,jj,kk,2,myblock),kind=db)

			 phi_inflow = phi_inflow + utmp*phi_loc
	       enddo
	     enddo
         !$acc end parallel loop
	   endif
	   gi=lx-1
       subchords(1)=(gi-1)/nx
	   if(subchords(1)==coords(1))then
		 !$acc parallel loop collapse(2) reduction(+:phi_inflow) present(phifields_s &
		 !$acc& ,hfields_s) private(i,j,k,l,gi,gj,gk &
		 !$acc& ,phitemp,conter,xblock,yblock,zblock,myblock,ii,jj,kk,phi_loc,utmp)   
	     do k=1,nz
		   do j=1,ny
			 gj=ny*coords(2)+j
			 gk=nz*coords(3)+k
			 i=nx-1
			 gi=nx*coords(1)+i
			 if(isfluid(i,j,k) .ne. -1)cycle
			 xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
             zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
             myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
             ii=i-xblock*TILE_DIMx+2*TILE_DIMx
             jj=j-yblock*TILE_DIMy+2*TILE_DIMy
             kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

	         phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	         utmp=real(hfields_s(ii,jj,kk,2,myblock),kind=db)
			 
			 phi_inflow = phi_inflow - utmp*phi_loc
	       enddo
	     enddo
         !$acc end parallel loop
	   endif
	 endif	
	    
	 if(pbc_y.eq.0)then
	   gj=2
       subchords(2)=(gj-1)/ny
	   if(subchords(2)==coords(2))then
		 !$acc parallel loop collapse(2) reduction(+:phi_inflow) present(phifields_s &
		 !$acc& ,hfields_s) private(i,j,k,l,gi,gj,gk &
		 !$acc& ,phitemp,conter,xblock,yblock,zblock,myblock,ii,jj,kk,phi_loc,vtmp)    
	     do k=1,nz
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gk=nz*coords(3)+k
	         j=2
	         gj=ny*coords(2)+j
	         if(isfluid(i,j,k) .ne. -1)cycle
	         xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
             zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
             myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
             ii=i-xblock*TILE_DIMx+2*TILE_DIMx
             jj=j-yblock*TILE_DIMy+2*TILE_DIMy
             kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

	         phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	         vtmp=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
        
			 phi_inflow = phi_inflow + vtmp*phi_loc
	       enddo
	     enddo
         !$acc end parallel loop
	   endif
			 
	   gj=ly-1
       subchords(2)=(gj-1)/ny
	   if(subchords(2)==coords(2))then
		 !$acc parallel loop collapse(2) reduction(+:phi_inflow) present(phifields_s &
		 !$acc& ,hfields_s) private(i,j,k,l,gi,gj,gk &
		 !$acc& ,phitemp,conter,xblock,yblock,zblock,myblock,ii,jj,kk,phi_loc,vtmp)	    
	     do k=1,nz
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gk=nz*coords(3)+k			 
			 j=ny-1
	         gj=ny*coords(2)+j
	         if(isfluid(i,j,k) .ne. -1)cycle
	         xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
             zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
             myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
             ii=i-xblock*TILE_DIMx+2*TILE_DIMx
             jj=j-yblock*TILE_DIMy+2*TILE_DIMy
             kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

	         phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	         vtmp=real(hfields_s(ii,jj,kk,3,myblock),kind=db)
 		         
			 phi_inflow = phi_inflow - vtmp*phi_loc
	       enddo
	     enddo
      !$acc end parallel loop
	   endif
	 endif

	 if(pbc_z.eq.0)then
	   gk=2
       subchords(3)=(gk-1)/nz
	   if(subchords(3)==coords(3))then
		 !$acc parallel loop collapse(2) reduction(+:phi_inflow) present(phifields_s &
		 !$acc& ,hfields_s) private(i,j,k,l,gi,gj,gk &
		 !$acc& ,phitemp,conter,xblock,yblock,zblock,myblock,ii,jj,kk,phi_loc,w)  
	     do j=1,ny
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gj=ny*coords(2)+j
	         k=2
	         gk=nz*coords(3)+k
	         if(isfluid(i,j,k) .ne. -1)cycle
	         xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
             zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
             myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
             ii=i-xblock*TILE_DIMx+2*TILE_DIMx
             jj=j-yblock*TILE_DIMy+2*TILE_DIMy
             kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

	         phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	         wtmp=real(hfields_s(ii,jj,kk,4,myblock),kind=db)
 	         
			 phi_inflow = phi_inflow + wtmp*phi_loc
	       enddo
	     enddo
      !$acc end parallel loop

	   endif
	   
	   gk=lz-1
       subchords(3)=(gk-1)/nz
	   if(subchords(3)==coords(3))then

		 !$acc parallel loop collapse(2) reduction(+:phi_inflow) present(phifields_s &
		 !$acc& ,hfields_s) private(i,j,k,l,gi,gj,gk &
		 !$acc& ,phitemp,conter,xblock,yblock,zblock,myblock,ii,jj,kk,phi_loc,wtmp)
  
	     do j=1,ny
		   do i=1,nx
			 gi=nx*coords(1)+i
			 gj=ny*coords(2)+j
			 k=nz-1
	         gk=nz*coords(3)+k
	         if(isfluid(i,j,k) .ne. -1)cycle
	         xblock=(i+2*TILE_DIMx-1)/TILE_DIMx   
             yblock=(j+2*TILE_DIMy-1)/TILE_DIMy     
             zblock=(k+2*TILE_DIMz-1)/TILE_DIMz  
             myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
             ii=i-xblock*TILE_DIMx+2*TILE_DIMx
             jj=j-yblock*TILE_DIMy+2*TILE_DIMy
             kk=k-zblock*TILE_DIMz+2*TILE_DIMz 

	         phi_loc=real(phifields_s(ii,jj,kk,1,myblock),kind=db)
	         wtmp=real(hfields_s(ii,jj,kk,4,myblock),kind=db)
      
			 phi_inflow = phi_inflow - wtmp*phi_loc
	       enddo
	     enddo
      !$acc end parallel loop

	    endif	
	 endif
	 
     !$acc wait
	 call sum_world_float(phi_inflow)
	 global_phi_change=global_phi_change+phi_inflow
#endif
        

	

#endif
#endif


   endsubroutine bcs_mesoscopic_phifields
   

   subroutine face_wall_phi_ghost(phifields_s)
      ! Phi ghost of the face-wall nodes (closure, wetclosure_bits) from the current
      ! phifields_s, then the phi halo exchange, so that compute_norm and the other stencils of
      ! the half step, on every rank, read the new wall values (ASTER-LB order: ghost, then halo).
      ! The fail-closed counter of the kernel is rank-local: doerror aborts every rank.
      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      integer :: ninv
      character(len=200) :: msg
      if(wetclosure_bits==0)return
      call face_wall_phi_ghost_cuda(phifields_s,ninv)
      if(ninv>0)then
        write(msg,'(a,i0,a,i0,a)')'ERROR: rank ',myrank,': ',ninv,' face-wall nodes violate '// &
         'the donor/topology contract of the wetting ghost (empty fluid support or donor beyond '// &
         'the one-node halo)'
        call doerror(6,trim(msg))
      endif
      call exchange_phifields_sendrecv(phifields_s)
      call exchange_phifields_intpbc(phifields_s)
      call exchange_phifields_wait(phifields_s)
#endif
   end subroutine face_wall_phi_ghost

   subroutine face_wall_aux_ghost(phifields_s)
      ! n and theta ghosts (n only on the link-closure path) of the face-wall nodes (closure,
      ! wetclosure_bits), written after the compute_norm kernels that cover the face tiles and
      ! before the auxfields halo exchange.
      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      if(wetclosure_bits==0)return
      call face_wall_aux_ghost_cuda(phifields_s)
#endif
   end subroutine face_wall_aux_ghost

   subroutine phase_sums(phifields_s,msum,wsum,nsum,pmin,pmax)
      ! Global real64 sums over the fluid nodes (|isfluid| = 1) of phifields_s: msum = sum phi,
      ! wsum = sum max(0, phi(1-phi)) (the weight of the correction), nsum = number of fluid
      ! nodes, pmin and pmax = min and max phi. One OpenACC reduction over the owned nodes of each
      ! rank, then over the ranks (ASTER-LB phase_kernels_m: real64 sums over the fluid cells only,
      ! so the solid nodes and their ghosts never enter). No halo is read.
      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
      real(kind=c_double), intent(out) :: msum,wsum,nsum,pmin,pmax
      real(kind=c_double) :: p
      integer :: ii,jj,kk,xblock,yblock,zblock,myblock
      msum=0.0_c_double
      wsum=0.0_c_double
      nsum=0.0_c_double
      pmin=huge(1.0_c_double)
      pmax=-huge(1.0_c_double)
#ifdef TWOCOMPONENT
      !$acc wait
      !$acc parallel loop collapse(3) reduction(+:msum,wsum,nsum) reduction(min:pmin) &
      !$acc& reduction(max:pmax) present(isfluid,phifields_s) &
      !$acc& private(p,ii,jj,kk,xblock,yblock,zblock,myblock)
      do k=1,nz
        do j=1,ny
          do i=1,nx
            if(abs(isfluid(i,j,k)) /= 1)cycle
            xblock=(i+2*TILE_DIMx-1)/TILE_DIMx
            yblock=(j+2*TILE_DIMy-1)/TILE_DIMy
            zblock=(k+2*TILE_DIMz-1)/TILE_DIMz
            myblock=(xblock-1)+(yblock-1)*nxblock+(zblock-1)*nxyblock+1
            ii=i-xblock*TILE_DIMx+2*TILE_DIMx
            jj=j-yblock*TILE_DIMy+2*TILE_DIMy
            kk=k-zblock*TILE_DIMz+2*TILE_DIMz
            p=real(phifields_s(ii,jj,kk,1,myblock),kind=c_double)
            msum=msum+p
            wsum=wsum+max(0.0_c_double,p*(1.0_c_double-p))
            nsum=nsum+1.0_c_double
            pmin=min(pmin,p)
            pmax=max(pmax,p)
          enddo
        enddo
      enddo
      call sum_world_real64(msum)
      call sum_world_real64(wsum)
      call sum_world_real64(nsum)
      call minmax_world_real64(pmin,pmax)
#endif
   end subroutine phase_sums

   subroutine phase_mass_seed(phifields_s)
      ! Target of the phase-mass correction (ASTER-LB phase_state_m: the real64 sum of the actual
      ! initialised state, seeded once by the initialisation path and never changed afterwards).
      ! Called by the integrator once before the time loop, when the initial field in phifields_s
      ! is final (analytic, read with lreadinit, or loaded from a restart file). A target already
      ! restored from a restart file (phase_mass_target_ready set by the reader) is kept;
      ! otherwise the target is the mass of the field now in phifields_s: after a restart from a
      ! file without target, the loaded mass (ASTER-LB legacy adoption).
      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      real(kind=c_double) :: m,w,n,pmin,pmax
      if(phase_mass_target_ready)then
        ! restored from the restart file (never recomputed): print how far the loaded field is
        ! from it, the drift the next correction removes
        call phase_sums(phifields_s,m,w,n,pmin,pmax)
        if(myrank==0)write(6,'(a,es24.16,a,es24.16)')'phase mass target restored: ', &
         global_phi_sum_ini,'  loaded-field mass minus target: ', &
         m-(global_phi_sum_ini+real(global_phi_change,kind=c_double))
      else
        call phase_sums(phifields_s,m,w,n,pmin,pmax)
        global_phi_sum_ini=m
        phase_mass_target_ready=.true.
        if(myrank==0)then
          if(lrestart)then
            write(6,'(a,es24.16)') &
             'phase mass target adopted from the loaded field (file without target): ',m
          else
            write(6,'(a,es24.16,a,i0,a,l1)')'phase mass target: ',m,'  lagrange_every=', &
             lagrange_every,'  llagrange=',llagrange
          endif
        endif
      endif
      ! the data region copies the device value back to the host at its end
      !$acc update device(global_phi_sum_ini)
#endif
   end subroutine phase_mass_seed

   subroutine phase_mass_correction(phifields_s)
      ! Phase-mass diagnostics and correction, the recipe of ASTER-LB's D3Q19 phase-mass
      ! projection (phase_kernels_m.F90) applied to LBFAST's finite-difference phi. Called at the
      ! start of every half step with the input phi buffer, before any stencil reads it, and once
      ! before the time loop for the step-0 row. At step 0 and every lagrange_every steps:
      !  - real64 sums M = sum phi, S = sum w, w = max(0, phi(1-phi)), over the fluid nodes;
      !  - lambda = (M_target - M)/S, M_target = global_phi_sum_ini + global_phi_change;
      !  - with llagrange and step > 0: phi <- phi + lambda w on every fluid node, at every contact
      !    angle (no angle gate), then the phi halo is exchanged so that the stencils of this half
      !    step read the corrected field, and M is summed again;
      !  - a row of phase_mass.dat; without the correction lambda is computed but not applied, and
      !    written as the measure of the drift.
      ! Every decision depends on global values only, so the halo exchange and the stops are
      ! collective-safe. Stops (doerror): a correction before the target was seeded, and a zero
      ! interface weight S <= tiny.
      implicit none
      real(kind=strdb), allocatable, dimension(:,:,:,:,:) :: phifields_s
#if defined(TWOCOMPONENT) && defined(INTERNAL_OBSTACLES)
      real(kind=c_double) :: mpre,wpre,npre,pmin,pmax,mpost,wpost,npost,qmin,qmax
      real(kind=c_double) :: target,lambda
      logical :: ldiag,lcorr
      ldiag = lagrange_every>0
      if(ldiag) ldiag = mod(step,lagrange_every)==0
      if(.not.ldiag) return
      if(.not.phase_mass_target_ready) call doerror(6, &
       'ERROR: phase-mass correction before the target was seeded')
      lcorr = step>0 .and. llagrange
      call phase_sums(phifields_s,mpre,wpre,npre,pmin,pmax)
      target = global_phi_sum_ini + real(global_phi_change,kind=c_double)
      lambda = 0.0_c_double
      if(wpre > tiny(1.0_c_double)) lambda = (target-mpre)/wpre
      mpost = mpre
      if(lcorr)then
        if(wpre <= tiny(1.0_c_double)) call doerror(6, &
         'ERROR: phase-mass correction: zero interface weight sum(phi(1-phi))')
        call apply_lagrangian_phi_cuda(phifields_s,lambda)
        call exchange_phifields_sendrecv(phifields_s)
        call exchange_phifields_intpbc(phifields_s)
        call exchange_phifields_wait(phifields_s)
        call phase_sums(phifields_s,mpost,wpost,npost,qmin,qmax)
      endif
      call write_phase_mass(mpre,mpost,npre,lcorr,lambda,pmin,pmax)
#endif
   end subroutine phase_mass_correction

   subroutine write_phase_mass(mpre,mpost,nfl,lcorr,lambda,pmin,pmax)
      ! Rank 0 writes one row of phase_mass.dat (opened at the first call; at a restart appended,
      ! with no marker line: the rows continue on the global step, after the restart file has
      ! been loaded and the file cut after its rows up to the restart step, prints
      ! restart_cut_diagnostics, so that it equals the file of the uninterrupted run byte for
      ! byte):
      !  1 step; 2, 3 the masses M1 = rho_r sum(phi) and M2 = rho_b sum(1-phi) on the fluid nodes
      !  before the correction; 4, 5 their relative deviations from the target before and 6, 7
      !  after the correction; 8 = 1 if the correction was applied at this step, else 0; 9 lambda,
      !  the multiplier applied or, without correction, the one that would be applied (to first
      !  order the interface moves by lambda*width/4); 10, 11 min and max phi over the fluid nodes
      !  before the correction. The target is the initial amount of phi plus, with BCPHIFLUX, the
      !  inflow through the non-periodic faces since the start.
      implicit none
      real(kind=c_double), intent(in) :: mpre,mpost,nfl,lambda,pmin,pmax
      logical, intent(in) :: lcorr
      real(kind=c_double) :: sphi_t,m1_t,m2_t,rr,rb
      integer, save :: iumass
      logical, save :: lopened=.false.
      logical :: lex
      integer :: icorr
      if(myrank/=0)return
      if(.not. lopened)then
        ! at a restart the file continues (the first call comes after the restart file has
        ! been loaded); the header is written only when the file is new
        lex=.false.
        if(lrestart)then
          inquire(file='phase_mass.dat',exist=lex)
          open(newunit=iumass,file='phase_mass.dat',status='unknown',position='append', &
           action='write')
        else
          open(newunit=iumass,file='phase_mass.dat',status='replace')
        endif
        lopened=.true.
        if(.not. lex)write(iumass,'(a)')'# step  M1  M2  dM1/M1  dM2/M2 (before correction)  '// &
         'dM1/M1  dM2/M2 (after)  corrected  lambda  phi_min  phi_max'
      endif
      rr=real(rho_r,kind=c_double)
      rb=real(rho_b,kind=c_double)
      sphi_t=global_phi_sum_ini+real(global_phi_change,kind=c_double)
      m1_t=max(abs(rr*sphi_t),tiny(1.0_c_double))
      m2_t=max(abs(rb*(nfl-sphi_t)),tiny(1.0_c_double))
      icorr=0
      if(lcorr)icorr=1
      write(iumass,'(i10,2es24.15,4es13.4,i3,es13.4,2es24.15)')step,rr*mpre,rb*(nfl-mpre), &
       (rr*mpre-rr*sphi_t)/m1_t,(rb*(nfl-mpre)-rb*(nfl-sphi_t))/m2_t, &
       (rr*mpost-rr*sphi_t)/m1_t,(rb*(nfl-mpost)-rb*(nfl-sphi_t))/m2_t,icorr,lambda,pmin,pmax
      flush(iumass)
   end subroutine write_phase_mass
endmodule
