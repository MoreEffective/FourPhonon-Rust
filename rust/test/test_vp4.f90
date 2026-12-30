! Standalone validation and benchmark for the Rust four-phonon matrix element
! kernels Vp_pp / Vp_pm / Vp_mm (fp4_vp and fp4_vp_batch via module rust_vp).
!
! Reads a real FORCE_CONSTANTS_4TH file, builds deterministic pseudo-random
! eigenvectors and scattering processes on a 16^3 grid, compares against the
! original Fortran contraction formulas, and benchmarks single vs batch calls.
!
! Build (from Src/, after `make` has built libfp3rust.a):
!   gfortran -O2 -c rust_vp.f90 -J /tmp -o /tmp/rust_vp.o
!   gfortran -O2 ../rust/test/test_vp4.f90 /tmp/rust_vp.o \
!       ../rust/fp3rust/target/release/libfp3rust.a -lpthread -ldl -lm -o /tmp/test_vp4
! Run:
!   /tmp/test_vp4 ../../Example-Si/input/FORCE_CONSTANTS_4TH
program test_vp4
  use iso_fortran_env, only: int64
  use rust_vp
  implicit none

  integer, parameter :: natoms = 2, nbands = 6, ngrid = 16, nptk = ngrid**3
  real(kind=8), parameter :: pi = 3.14159265358979323846264338327950288d0
  real(kind=8) :: masses(1), lattvec(3,3), rlattvec(3,3)
  integer :: types(natoms)

  integer :: ntri, ii, jj, kk, ll, u, nref, nbench
  real(kind=8), allocatable :: Phi(:,:,:,:,:), R_s(:,:), R_t(:,:), R_u(:,:)
  integer, allocatable :: Index_i(:), Index_j(:), Index_k(:), Index_l(:)
  complex(kind=8), allocatable :: eigenvect(:,:,:)
  integer :: IJK(3, nptk)

  integer, allocatable :: jkl(:,:), qqq(:,:)
  real(kind=8), allocatable :: rqp(:,:), rqd(:,:), rqt(:,:), bout(:,:), bsingle(:,:)
  real(kind=8) :: maxabs, maxrel, max_bs, tref, tsingle, tbatch, sum_ref, sum_r, sum_f
  complex(kind=8) :: vref, vrust
  integer(kind=int64) :: c0, c1, crate, rng
  character(len=512) :: path
  integer :: i, q0

  lattvec(:,1) = 0.53711490774d0 * (/ -0.5d0, 0.0d0, 0.5d0 /)
  lattvec(:,2) = 0.53711490774d0 * (/  0.0d0, 0.5d0, 0.5d0 /)
  lattvec(:,3) = 0.53711490774d0 * (/ -0.5d0, 0.5d0, 0.0d0 /)
  call build_rlattvec()

  masses(1) = 28.0855099896d0
  types(1) = 1
  types(2) = 1

  do ii = 1, ngrid
     do jj = 1, ngrid
        do kk = 1, ngrid
           ll = ((kk-1)*ngrid + (jj-1))*ngrid + ii
           IJK(1,ll) = ii - 1
           IJK(2,ll) = jj - 1
           IJK(3,ll) = kk - 1
        end do
     end do
  end do

  if (command_argument_count() >= 1) then
     call get_command_argument(1, path)
  else
     path = '../../Example-Si/input/FORCE_CONSTANTS_4TH'
  end if

  call read4fc_local(trim(path), ntri, Phi, R_s, R_t, R_u, Index_i, Index_j, Index_k, Index_l)
  write(*,*) 'Ntri_4fc = ', ntri

  allocate(eigenvect(nptk, nbands, nbands))
  rng = 88172645463325252_int64
  do kk = 1, nbands
     do jj = 1, nbands
        do ii = 1, nptk
           eigenvect(ii,jj,kk) = cmplx(next_rand(rng), next_rand(rng), kind=8)
        end do
     end do
  end do

  call rust_vp4_init(ntri, natoms, nbands, nptk, Phi, R_s, R_t, R_u, &
       Index_i, Index_j, Index_k, Index_l, masses, types)

  nref = 300
  nbench = 20000
  allocate(jkl(3,nbench), qqq(3,nbench), rqp(3,nbench), rqd(3,nbench), rqt(3,nbench))
  allocate(bout(2,nbench), bsingle(2,nbench))
  do u = 1, nbench
     jkl(:,u) = (/ 1 + mod(7*u+3,6), 1 + mod(5*u+1,6), 1 + mod(11*u+2,6) /)
     qqq(:,u) = (/ int(mod(int(u,int64)*7919_int64+13_int64, int(nptk,int64)))+1, &
                      int(mod(int(u,int64)*104729_int64+7_int64, int(nptk,int64)))+1, &
                      int(mod(int(u,int64)*1299709_int64+11_int64, int(nptk,int64)))+1 /)
     rqp(:,u) = matmul(rlattvec, real(IJK(:,qqq(1,u)),8)/real(ngrid,8))
     rqd(:,u) = matmul(rlattvec, real(IJK(:,qqq(2,u)),8)/real(ngrid,8))
     rqt(:,u) = matmul(rlattvec, real(IJK(:,qqq(3,u)),8)/real(ngrid,8))
  end do

  do ll = 0, 2  ! channel: 0 = pp, 1 = pm, 2 = mm
     maxabs = 0.0d0
     maxrel = 0.0d0
     i = 3
     q0 = 100
     do u = 1, nref
        vref = vp_ref(ll, i, jkl(1,u), jkl(2,u), jkl(3,u), q0, qqq(1,u), qqq(2,u), qqq(3,u), &
             rqp(:,u), rqd(:,u), rqt(:,u))
        vrust = rust_vp4(ll, i, jkl(1,u), jkl(2,u), jkl(3,u), q0, qqq(1,u), qqq(2,u), qqq(3,u), &
             rqp(:,u), rqd(:,u), rqt(:,u), eigenvect)
        maxabs = max(maxabs, abs(vref - vrust))
        if (abs(vref) > 0.0d0) maxrel = max(maxrel, abs(vref - vrust)/abs(vref))
     end do
     write(*,*) 'mode=', ll, ' single vs Fortran max abs err =', maxabs, ' max rel err =', maxrel

     ! Single-process timing (fixed i, q0 as in batch interface)
     i = 3
     q0 = 100
     call system_clock(c0, crate)
     sum_ref = 0.0d0
     do u = 1, 3000
        vrust = rust_vp4(ll, i, jkl(1,u), jkl(2,u), jkl(3,u), q0, qqq(1,u), qqq(2,u), qqq(3,u), &
             rqp(:,u), rqd(:,u), rqt(:,u), eigenvect)
        sum_ref = sum_ref + abs(vrust)**2
     end do
     call system_clock(c1)
     tsingle = real(c1 - c0, 8)/real(crate, 8)/3000.0d0

     call system_clock(c0, crate)
     call rust_vp4_batch(nbench, ll, i, q0, jkl, qqq, rqp, rqd, rqt, eigenvect, bout)
     call system_clock(c1)
     tbatch = real(c1 - c0, 8)/real(crate, 8)/real(nbench, 8)

     max_bs = 0.0d0
     sum_r = 0.0d0
     do u = 1, nbench
        vrust = rust_vp4(ll, i, jkl(1,u), jkl(2,u), jkl(3,u), q0, qqq(1,u), qqq(2,u), qqq(3,u), &
             rqp(:,u), rqd(:,u), rqt(:,u), eigenvect)
        max_bs = max(max_bs, abs(vrust - cmplx(bout(1,u), bout(2,u), kind=8)))
        sum_r = sum_r + bout(1,u)**2 + bout(2,u)**2
     end do
     write(*,*) 'mode=', ll, ' single us/process =', tsingle*1.0d6, ' batch us/process =', tbatch*1.0d6, &
          ' batch/single max abs diff =', max_bs

     ! Fortran reference timing on 100 processes
     call system_clock(c0, crate)
     sum_f = 0.0d0
     do u = 1, 100
        vref = vp_ref(ll, i, jkl(1,u), jkl(2,u), jkl(3,u), q0, qqq(1,u), qqq(2,u), qqq(3,u), &
             rqp(:,u), rqd(:,u), rqt(:,u))
        sum_f = sum_f + abs(vref)**2
     end do
     call system_clock(c1)
     tref = real(c1 - c0, 8)/real(crate, 8)/100.0d0
     write(*,*) "  Fortran checksum =", sum_f
     write(*,*) 'mode=', ll, ' Fortran us/process =', tref*1.0d6, ' batch speedup vs Fortran =', tref/max(tbatch,1.0d-12)
  end do

  ! Partial-batch tail check (n = 17 -> one full tile + 1 process)
  call rust_vp4_batch(17, 1, 3, 100, jkl, qqq, rqp, rqd, rqt, eigenvect, bout)
  max_bs = 0.0d0
  do u = 1, 17
     vrust = rust_vp4(1, 3, jkl(1,u), jkl(2,u), jkl(3,u), 100, qqq(1,u), qqq(2,u), qqq(3,u), &
          rqp(:,u), rqd(:,u), rqt(:,u), eigenvect)
     max_bs = max(max_bs, abs(vrust - cmplx(bout(1,u), bout(2,u), kind=8)))
  end do
  write(*,*) 'n=17 partial batch vs single max abs diff: ', max_bs
  write(*,*) 'sample batch |Vp|^2 checksum: ', sum_r

contains

  subroutine build_rlattvec()
    integer :: a, b, c
    real(kind=8) :: V, rV
    do a = 1, 3
       b = mod(a, 3) + 1
       c = mod(b, 3) + 1
       rlattvec(:,a) = (/ lattvec(2,b)*lattvec(3,c) - lattvec(3,b)*lattvec(2,c), &
                          lattvec(3,b)*lattvec(1,c) - lattvec(1,b)*lattvec(3,c), &
                          lattvec(1,b)*lattvec(2,c) - lattvec(2,b)*lattvec(1,c) /)
    end do
    V = abs(dot_product(lattvec(:,1), rlattvec(:,1)))
    rV = 2.0d0 * pi / V
    rlattvec = rV * rlattvec
  end subroutine build_rlattvec

  subroutine inv3(A, Ainv)
    real(kind=8), intent(in) :: A(3,3)
    real(kind=8), intent(out) :: Ainv(3,3)
    real(kind=8) :: det
    det = A(1,1)*(A(2,2)*A(3,3)-A(2,3)*A(3,2)) &
         - A(1,2)*(A(2,1)*A(3,3)-A(2,3)*A(3,1)) &
         + A(1,3)*(A(2,1)*A(3,2)-A(2,2)*A(3,1))
    Ainv(1,1) =  (A(2,2)*A(3,3)-A(2,3)*A(3,2))/det
    Ainv(1,2) = -(A(1,2)*A(3,3)-A(2,3)*A(3,1))/det
    Ainv(1,3) =  (A(1,2)*A(2,3)-A(1,3)*A(2,2))/det
    Ainv(2,1) = -(A(2,1)*A(3,3)-A(2,3)*A(3,1))/det
    Ainv(2,2) =  (A(1,1)*A(3,3)-A(1,3)*A(3,1))/det
    Ainv(2,3) = -(A(1,1)*A(2,3)-A(1,3)*A(2,1))/det
    Ainv(3,1) =  (A(2,1)*A(3,2)-A(2,2)*A(3,1))/det
    Ainv(3,2) = -(A(1,1)*A(3,2)-A(3,1)*A(1,2))/det
    Ainv(3,3) =  (A(1,1)*A(2,2)-A(1,2)*A(2,1))/det
  end subroutine inv3

  subroutine read4fc_local(fname, Ntri, Phi, R_j, R_k, R_l, Index_i, Index_j, Index_k, Index_l)
    character(len=*), intent(in) :: fname
    integer, intent(out) :: Ntri
    real(kind=8), allocatable, intent(out) :: Phi(:,:,:,:,:), R_j(:,:), R_k(:,:), R_l(:,:)
    integer, allocatable, intent(out) :: Index_i(:), Index_j(:), Index_k(:), Index_l(:)
    real(kind=8) :: raw(3), val, invl(3,3)
    integer :: i, l, m, n, p, lt, mt, nt, pt, jj
    call inv3(lattvec, invl)
    open(1, file=fname, status='old')
    read(1,*) Ntri
    allocate(Index_i(Ntri), Index_j(Ntri), Index_k(Ntri), Index_l(Ntri))
    allocate(Phi(3,3,3,3,Ntri), R_j(3,Ntri), R_k(3,Ntri), R_l(3,Ntri))
    do i = 1, Ntri
       read(1,*) jj
       read(1,*) raw
       R_j(:,i) = matmul(lattvec, anint(matmul(invl, raw)/10.0d0))
       read(1,*) raw
       R_k(:,i) = matmul(lattvec, anint(matmul(invl, raw)/10.0d0))
       read(1,*) raw
       R_l(:,i) = matmul(lattvec, anint(matmul(invl, raw)/10.0d0))
       read(1,*) Index_i(i), Index_j(i), Index_k(i), Index_l(i)
       do l = 1, 3
          do m = 1, 3
             do n = 1, 3
                do p = 1, 3
                   read(1,*) lt, mt, nt, pt, val
                   Phi(lt,mt,nt,pt,i) = val
                end do
             end do
          end do
       end do
    end do
    close(1)
  end subroutine read4fc_local

  real(kind=8) function next_rand(s)
    integer(kind=int64), intent(inout) :: s
    s = s * 6364136223846793005_int64 + 1442695040888963407_int64
    next_rand = 2.0d0 * real(ishft(s, -11), 8) / 9007199254740992.0d0 - 1.0d0
  end function next_rand

  function phexp(x) result(v)
    real(kind=8), intent(in) :: x
    complex(kind=8) :: v
    v = cmplx(cos(x), sin(x), kind=8)
  end function phexp

  function vp_ref(mode, i,j,k,l, q,qp,qd,qt, rqp_v, rqd_v, rqt_v) result(Vp)
    integer, intent(in) :: mode, i, j, k, l, q, qp, qd, qt
    real(kind=8), intent(in) :: rqp_v(3), rqd_v(3), rqt_v(3)
    complex(kind=8) :: Vp, prefactor, Vp0
    integer :: r, s, t, uu, ll_
    real(kind=8) :: sj, sk
    sj = 1.0d0; sk = 1.0d0
    if (mode == 1) sk = -1.0d0
    if (mode == 2) then; sj = -1.0d0; sk = -1.0d0; end if
    Vp = 0.0d0
    do ll_ = 1, ntri
       prefactor = 1.0d0/sqrt(masses(types(Index_i(ll_)))*masses(types(Index_j(ll_)))* &
            masses(types(Index_k(ll_)))*masses(types(Index_l(ll_))))* &
            phexp(sj*dot_product(rqp_v,R_s(:,ll_)))* &
            phexp(sk*dot_product(rqd_v,R_t(:,ll_)))* &
            phexp(-dot_product(rqt_v,R_u(:,ll_)))
       Vp0 = 0.0d0
       do r = 1, 3
          do s = 1, 3
             do t = 1, 3
                do uu = 1, 3
                   Vp0 = Vp0 + Phi(uu,t,s,r,ll_)* &
                        eigenvect(q,i,uu+3*(Index_i(ll_)-1))* &
                        bvec(j,qp,Index_j(ll_),t,mode)* &
                        cvec(k,qd,Index_k(ll_),s,mode)* &
                        conjg(eigenvect(qt,l,r+3*(Index_l(ll_)-1)))
                end do
             end do
          end do
       end do
       Vp = Vp + prefactor*Vp0
    end do
  end function vp_ref

  complex(kind=8) function bvec(j_, qp_, aj, t, mode)
    integer, intent(in) :: j_, qp_, aj, t, mode
    bvec = eigenvect(qp_, j_, t + 3*(aj-1))
    if (mode == 2) bvec = conjg(bvec)
  end function bvec

  complex(kind=8) function cvec(k_, qd_, ak, s, mode)
    integer, intent(in) :: k_, qd_, ak, s, mode
    cvec = eigenvect(qd_, k_, s + 3*(ak-1))
    if (mode >= 1) cvec = conjg(cvec)
  end function cvec

end program test_vp4
