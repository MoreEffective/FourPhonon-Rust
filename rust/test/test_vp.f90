! Validation and benchmark harness for the Rust Vp_plus / Vp_minus kernels.
!
! Reads the real third-order IFC file, builds the lattice vectors exactly as
! read3fc() does, generates deterministic pseudo-random eigenvectors and
! scattering processes, then compares the original Fortran kernels with the
! Rust implementation and benchmarks both on the real problem dimensions
! (Ntri = 34094, nptk = 4913, nbands = 6, natoms = 2).
program test_vp
  use iso_fortran_env, only: int64
  use rust_vp
  implicit none

  integer, parameter :: natoms = 2, nbands = 6, ngrid = 17, nptk = ngrid**3
  real(kind=8), parameter :: pi = 3.14159265358979323846264338327950288d0
  real(kind=8) :: masses(1), lattvec(3,3), rlattvec(3,3)
  integer :: types(natoms)

  integer :: ntri, ii, jj, kk, ll, mm, nn, u, ios
  real(kind=8), allocatable :: Phi(:,:,:,:), R_j(:,:), R_k(:,:)
  integer, allocatable :: Index_i(:), Index_j(:), Index_k(:)
  complex(kind=8), allocatable :: eigenvect(:,:,:)
  integer :: IJK(3, nptk)
  integer :: st(3)

  integer, parameter :: ntest = 200, nbench = 3000
  integer :: pi_, pj_, pk_, pq_, pqp_, pqd_
  integer, allocatable :: bi(:), bj(:), bk(:), bq(:), bqp(:), bqd(:)
  integer, allocatable :: ijk3(:,:), qqq3(:,:)
  real(kind=8), allocatable :: bout(:,:), bsingle(:,:)
  real(kind=8) :: tbatch, max_bdiff
  real(kind=8), allocatable :: rqp(:,:), rqd(:,:)
  real(kind=8) :: maxabs_p, maxrel_p, maxabs_m, maxrel_m, e_abs, e_rel
  complex(kind=8) :: vref, vrust
  integer(kind=int64) :: c0, c1, crate
  real(kind=8) :: tref, trust, sum_ref, sum_rust
  character(len=512) :: path
  integer(kind=int64) :: rng

  ! Lattice (from CONTROL: Si, lfactor = 0.1)
  lattvec(:,1) = 0.1d0 * (/ 0.0d0, 2.7338388048757509d0, 2.7338388048757509d0 /)
  lattvec(:,2) = 0.1d0 * (/ 2.7338388048757509d0, 0.0d0, 2.7338388048757509d0 /)
  lattvec(:,3) = 0.1d0 * (/ 2.7338388048757509d0, 2.7338388048757509d0, 0.0d0 /)
  call build_rlattvec()

  masses(1) = 28.0855d0
  types(1) = 1
  types(2) = 1

  ! Grid index map (same ordering as eigenDM)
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
     path = '../../result_1/FORCE_CONSTANTS_3RD'
  end if

  call read3fc_local(trim(path), ntri, Phi, R_j, R_k, Index_i, Index_j, Index_k)
  write(*,'(A,I8)') 'Ntri = ', ntri

  ! Deterministic pseudo-random eigenvectors
  allocate(eigenvect(nptk, nbands, nbands))
  rng = 88172645463325252_int64
  do kk = 1, nbands
     do jj = 1, nbands
        do ii = 1, nptk
           eigenvect(ii,jj,kk) = cmplx(next_rand(rng), next_rand(rng), kind=8)
        end do
     end do
  end do

  call rust_vp_init(ntri, natoms, nbands, nptk, Phi, R_j, R_k, &
       Index_i, Index_j, Index_k, masses, types)
  call rust_vp_stats(st(1), st(2), st(3))
  write(*,'(A,3I8)') 'Rust context: combos, nrj, nrk = ', st

  allocate(rqp(3, nbench), rqd(3, nbench))

  ! ---------------- correctness ----------------
  maxabs_p = 0.0d0
  maxrel_p = 0.0d0
  maxabs_m = 0.0d0
  maxrel_m = 0.0d0
  do u = 1, ntest
     call rand_process()
     vref = Vp_plus_ref(pi_, pj_, pk_, pq_, pqp_, pqd_, &
          rqp(:,1), rqd(:,1), eigenvect, ntri, Phi, R_j, R_k, &
          Index_i, Index_j, Index_k)
     vrust = rust_vp_plus(pi_, pj_, pk_, pq_, pqp_, pqd_, &
          rqp(:,1), rqd(:,1), eigenvect)
     e_abs = abs(vref - vrust)
     e_rel = e_abs / max(abs(vref), 1.0d-300)
     maxabs_p = max(maxabs_p, e_abs)
     maxrel_p = max(maxrel_p, e_rel)

     vref = Vp_minus_ref(pi_, pj_, pk_, pq_, pqp_, pqd_, &
          rqp(:,1), rqd(:,1), eigenvect, ntri, Phi, R_j, R_k, &
          Index_i, Index_j, Index_k)
     vrust = rust_vp_minus(pi_, pj_, pk_, pq_, pqp_, pqd_, &
          rqp(:,1), rqd(:,1), eigenvect)
     e_abs = abs(vref - vrust)
     e_rel = e_abs / max(abs(vref), 1.0d-300)
     maxabs_m = max(maxabs_m, e_abs)
     maxrel_m = max(maxrel_m, e_rel)
  end do
  write(*,'(A,2ES12.4)') 'Vp_plus  max abs/rel err: ', maxabs_p, maxrel_p
  write(*,'(A,2ES12.4)') 'Vp_minus max abs/rel err: ', maxabs_m, maxrel_m

  ! ---------------- benchmark ----------------
  allocate(bi(nbench), bj(nbench), bk(nbench), bq(nbench), bqp(nbench), bqd(nbench))
  do u = 1, nbench
     call rand_process()
     bi(u) = pi_
     bj(u) = pj_
     bk(u) = pk_
     bq(u) = pq_
     bqp(u) = pqp_
     bqd(u) = pqd_
     rqp(:,u) = rqp(:,1)
     rqd(:,u) = rqd(:,1)
  end do

  sum_ref = 0.0d0
  call system_clock(c0, crate)
  do u = 1, nbench
     vref = Vp_plus_ref(bi(u), bj(u), bk(u), bq(u), bqp(u), bqd(u), &
          rqp(:,u), rqd(:,u), eigenvect, ntri, Phi, R_j, R_k, &
          Index_i, Index_j, Index_k)
     sum_ref = sum_ref + real(vref)**2 + aimag(vref)**2
  end do
  call system_clock(c1)
  tref = real(c1 - c0, 8) / real(crate, 8)

  sum_rust = 0.0d0
  call system_clock(c0, crate)
  do u = 1, nbench
     vrust = rust_vp_plus(bi(u), bj(u), bk(u), bq(u), bqp(u), bqd(u), &
          rqp(:,u), rqd(:,u), eigenvect)
     sum_rust = sum_rust + real(vrust)**2 + aimag(vrust)**2
  end do
  call system_clock(c1)
  trust = real(c1 - c0, 8) / real(crate, 8)

  write(*,'(A,I6,A)') 'Benchmark Vp_plus over ', nbench, ' processes'
  write(*,'(A,F12.6,A)') '  Fortran reference: ', tref, ' s'
  write(*,'(A,F12.6,A)') '  Rust kernel:       ', trust, ' s'
  write(*,'(A,F8.2,A)')  '  Speedup:           ', tref / max(trust, 1.0d-12), ' x'
  write(*,'(A,2ES24.14)') '  checksum ref/rust: ', sum_ref, sum_rust
  write(*,'(A,ES10.2)') '  checksum rel diff: ', abs(sum_ref - sum_rust) / max(abs(sum_ref), 1.0d-300)

  allocate(ijk3(3,nbench), qqq3(3,nbench), bout(2,nbench), bsingle(2,nbench))
  do u = 1, nbench
     ijk3(:,u) = (/ bi(u), bj(u), bk(u) /)
     qqq3(:,u) = (/ bq(u), bqp(u), bqd(u) /)
  end do
  call system_clock(c0, crate)
  call rust_vp_batch_plus(nbench, ijk3(:,1:nbench), qqq3(:,1:nbench), rqp(:,1:nbench), rqd(:,1:nbench), eigenvect, bout)
  call system_clock(c1)
  tbatch = real(c1 - c0, 8) / real(crate, 8)
  sum_rust = 0.0d0
  do u = 1, nbench
     sum_rust = sum_rust + bout(1,u)**2 + bout(2,u)**2
  end do
  max_bdiff = 0.0d0
  do u = 1, nbench
     bsingle(:,u) = (/ real(vrust), 0.0d0 /)
     vrust = rust_vp_plus(bi(u), bj(u), bk(u), bq(u), bqp(u), bqd(u), rqp(:,u), rqd(:,u), eigenvect)
     max_bdiff = max(max_bdiff, abs(vrust - cmplx(bout(1,u), bout(2,u), kind=8)))
  end do
  write(*,'(A,I6,A)') 'Benchmark Vp_plus BATCH over ', nbench, ' processes'
  write(*,'(A,F12.6,A)') '  Rust batch:        ', tbatch, ' s'
  write(*,'(A,F8.2,A)')  '  Speedup vs Fortran:', tref / max(tbatch, 1.0d-12), ' x'
  write(*,'(A,ES10.2)') '  batch/single max abs diff: ', max_bdiff
  write(*,'(A,ES10.2)') '  batch checksum rel diff:   ', abs(sum_ref - sum_rust) / max(abs(sum_ref), 1.0d-300)

  ! Vp_minus batch check against single-process kernel
  do u = 1, nbench
     vrust = rust_vp_minus(bi(u), bj(u), bk(u), bq(u), bqp(u), bqd(u), rqp(:,u), rqd(:,u), eigenvect)
     bsingle(1,u) = real(vrust)
     bsingle(2,u) = aimag(vrust)
  end do
  call rust_vp_batch_minus(nbench, ijk3(:,1:nbench), qqq3(:,1:nbench), rqp(:,1:nbench), rqd(:,1:nbench), eigenvect, bout)
  max_bdiff = 0.0d0
  do u = 1, nbench
     max_bdiff = max(max_bdiff, abs(cmplx(bout(1,u), bout(2,u), kind=8) - cmplx(bsingle(1,u), bsingle(2,u), kind=8)))
  end do
  write(*,'(A,ES10.2)') '  Vp_minus batch/single max abs diff: ', max_bdiff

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

  subroutine read3fc_local(fname, Ntri, Phi, R_j, R_k, Index_i, Index_j, Index_k)
    character(len=*), intent(in) :: fname
    integer, intent(out) :: Ntri
    real(kind=8), allocatable, intent(out) :: Phi(:,:,:,:), R_j(:,:), R_k(:,:)
    integer, allocatable, intent(out) :: Index_i(:), Index_j(:), Index_k(:)
    real(kind=8) :: raw(3), val, invl(3,3)
    integer :: i, l, m, n, lt, mt, nt, jj, j
    call inv3(lattvec, invl)
    open(1, file=fname, status='old')
    read(1,*) Ntri
    allocate(Index_i(Ntri), Index_j(Ntri), Index_k(Ntri))
    allocate(Phi(3,3,3,Ntri), R_j(3,Ntri), R_k(3,Ntri))
    do i = 1, Ntri
       read(1,*) jj
       read(1,*) raw
       R_j(:,i) = matmul(lattvec, anint(matmul(invl, raw)/10.0d0))
       read(1,*) raw
       R_k(:,i) = matmul(lattvec, anint(matmul(invl, raw)/10.0d0))
       read(1,*) Index_i(i), Index_j(i), Index_k(i)
       do l = 1, 3
          do m = 1, 3
             do n = 1, 3
                read(1,*) lt, mt, nt, val
                Phi(lt,mt,nt,i) = val
             end do
          end do
       end do
    end do
    close(1)
  end subroutine read3fc_local

  subroutine inv3(A, Ainv)
    real(kind=8), intent(in) :: A(3,3)
    real(kind=8), intent(out) :: Ainv(3,3)
    real(kind=8) :: det
    det = A(1,1)*(A(2,2)*A(3,3)-A(2,3)*A(3,2)) &
         - A(1,2)*(A(2,1)*A(3,3)-A(2,3)*A(3,1)) &
         + A(1,3)*(A(2,1)*A(3,2)-A(2,2)*A(3,1))
    Ainv(1,1) =  (A(2,2)*A(3,3)-A(2,3)*A(3,2))/det
    Ainv(1,2) = -(A(1,2)*A(3,3)-A(1,3)*A(3,2))/det
    Ainv(1,3) =  (A(1,2)*A(2,3)-A(1,3)*A(2,2))/det
    Ainv(2,1) = -(A(2,1)*A(3,3)-A(2,3)*A(3,1))/det
    Ainv(2,2) =  (A(1,1)*A(3,3)-A(1,3)*A(3,1))/det
    Ainv(2,3) = -(A(1,1)*A(2,3)-A(1,3)*A(2,1))/det
    Ainv(3,1) =  (A(2,1)*A(3,2)-A(2,2)*A(3,1))/det
    Ainv(3,2) = -(A(1,1)*A(3,2)-A(1,2)*A(3,1))/det
    Ainv(3,3) =  (A(1,1)*A(2,2)-A(1,2)*A(2,1))/det
  end subroutine inv3

  real(kind=8) function next_rand(s)
    integer(kind=int64), intent(inout) :: s
    s = s * 6364136223846793005_int64 + 1442695040888963407_int64
    next_rand = 2.0d0 * real(ishft(s, -11), 8) / 9007199254740992.0d0 - 1.0d0
  end function next_rand

  subroutine rand_process()
    integer :: qd(3)
    pi_ = 1 + mod(int(abs(next_rand(rng))*1.0d9), nbands)
    pj_ = 1 + mod(int(abs(next_rand(rng))*1.0d9), nbands)
    pk_ = 1 + mod(int(abs(next_rand(rng))*1.0d9), nbands)
    pq_ = 1 + mod(int(abs(next_rand(rng))*1.0d9), nptk)
    pqp_ = 1 + mod(int(abs(next_rand(rng))*1.0d9), nptk)
    qd = modulo(IJK(:,pq_) + IJK(:,pqp_), ngrid)
    pqd_ = 1 + (qd(3)*ngrid + qd(2))*ngrid + qd(1)
    rqp(:,1) = matmul(rlattvec, real(IJK(:,pqp_),8)/real(ngrid,8))
    rqd(:,1) = matmul(rlattvec, real(IJK(:,pqd_),8)/real(ngrid,8))
  end subroutine rand_process

  function phexp(x) result(v)
    real(kind=8), intent(in) :: x
    complex(kind=8) :: v
    v = cmplx(cos(x), sin(x), kind=8)
  end function phexp

  function Vp_plus_ref(i,j,k,q,qprime,qdprime,realqprime,realqdprime,eigenvect, &
       Ntri,Phi,R_j,R_k,Index_i,Index_j,Index_k) result(Vp)
    integer, intent(in) :: i,j,k,q,qprime,qdprime,Ntri
    real(kind=8), intent(in) :: realqprime(3), realqdprime(3)
    complex(kind=8), intent(in) :: eigenvect(nptk,nbands,nbands)
    real(kind=8), intent(in) :: Phi(3,3,3,Ntri), R_j(3,Ntri), R_k(3,Ntri)
    integer, intent(in) :: Index_i(Ntri), Index_j(Ntri), Index_k(Ntri)
    complex(kind=8) :: Vp, prefactor, Vp0
    integer :: l, r, s, t
    Vp = 0.0d0
    do l = 1, Ntri
       prefactor = 1.0d0/sqrt(masses(types(Index_i(l)))* &
            masses(types(Index_j(l)))*masses(types(Index_k(l))))* &
            phexp(dot_product(realqprime,R_j(:,l)))* &
            phexp(-dot_product(realqdprime,R_k(:,l)))
       Vp0 = 0.0d0
       do r = 1, 3
          do s = 1, 3
             do t = 1, 3
                Vp0 = Vp0 + Phi(t,s,r,l)* &
                     eigenvect(q,i,t+3*(Index_i(l)-1))* &
                     eigenvect(qprime,j,s+3*(Index_j(l)-1))* &
                     conjg(eigenvect(qdprime,k,r+3*(Index_k(l)-1)))
             end do
          end do
       end do
       Vp = Vp + prefactor*Vp0
    end do
  end function Vp_plus_ref

  function Vp_minus_ref(i,j,k,q,qprime,qdprime,realqprime,realqdprime,eigenvect, &
       Ntri,Phi,R_j,R_k,Index_i,Index_j,Index_k) result(Vp)
    integer, intent(in) :: i,j,k,q,qprime,qdprime,Ntri
    real(kind=8), intent(in) :: realqprime(3), realqdprime(3)
    complex(kind=8), intent(in) :: eigenvect(nptk,nbands,nbands)
    real(kind=8), intent(in) :: Phi(3,3,3,Ntri), R_j(3,Ntri), R_k(3,Ntri)
    integer, intent(in) :: Index_i(Ntri), Index_j(Ntri), Index_k(Ntri)
    complex(kind=8) :: Vp, prefactor, Vp0
    integer :: l, r, s, t
    Vp = 0.0d0
    do l = 1, Ntri
       prefactor = 1.0d0/sqrt(masses(types(Index_i(l)))* &
            masses(types(Index_j(l)))*masses(types(Index_k(l))))* &
            phexp(-dot_product(realqprime,R_j(:,l)))* &
            phexp(-dot_product(realqdprime,R_k(:,l)))
       Vp0 = 0.0d0
       do r = 1, 3
          do s = 1, 3
             do t = 1, 3
                Vp0 = Vp0 + Phi(t,s,r,l)* &
                     eigenvect(q,i,t+3*(Index_i(l)-1))* &
                     conjg(eigenvect(qprime,j,s+3*(Index_j(l)-1)))* &
                     conjg(eigenvect(qdprime,k,r+3*(Index_k(l)-1)))
             end do
          end do
       end do
       Vp = Vp + prefactor*Vp0
    end do
  end function Vp_minus_ref

end program test_vp
