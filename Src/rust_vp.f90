! Fortran interface to the Rust implementation of the three-phonon matrix
! element kernels Vp_plus / Vp_minus (crate fp3rust).
!
! The Rust context pre-aggregates the third-order IFC triplets by
! (R_j, R_k, atom triple) and precomputes the mass factors, so that each
! call only evaluates the phase factors for the distinct lattice vectors and
! contracts 27-component tensors.
module rust_vp
  use iso_c_binding
  implicit none
  private
  public :: rust_vp_init, rust_vp_finalize, rust_vp_plus, rust_vp_minus, rust_vp_stats, &
       rust_vp_batch_plus, rust_vp_batch_minus

  interface
     function fp3_init(ntri, natoms, nbands, nptk, phi, rj, rk, &
          idx_i, idx_j, idx_k, masses, types) bind(C, name="fp3_init") result(ctx)
       import :: c_int, c_double, c_ptr
       integer(c_int), value :: ntri, natoms, nbands, nptk
       real(c_double), intent(in) :: phi(*), rj(*), rk(*), masses(*)
       integer(c_int), intent(in) :: idx_i(*), idx_j(*), idx_k(*), types(*)
       type(c_ptr) :: ctx
     end function fp3_init

     subroutine fp3_free(ctx) bind(C, name="fp3_free")
       import :: c_ptr
       type(c_ptr), value :: ctx
     end subroutine fp3_free

     subroutine fp3_vp_plus(ctx, i, j, k, q, qp, qd, rqp, rqd, eig, out) &
          bind(C, name="fp3_vp_plus")
       import :: c_int, c_double, c_double_complex, c_ptr
       type(c_ptr), value :: ctx
       integer(c_int), value :: i, j, k, q, qp, qd
       real(c_double), intent(in) :: rqp(*), rqd(*)
       complex(c_double_complex), intent(in) :: eig(*)
       real(c_double), intent(out) :: out(*)
     end subroutine fp3_vp_plus

     subroutine fp3_vp_minus(ctx, i, j, k, q, qp, qd, rqp, rqd, eig, out) &
          bind(C, name="fp3_vp_minus")
       import :: c_int, c_double, c_double_complex, c_ptr
       type(c_ptr), value :: ctx
       integer(c_int), value :: i, j, k, q, qp, qd
       real(c_double), intent(in) :: rqp(*), rqd(*)
       complex(c_double_complex), intent(in) :: eig(*)
       real(c_double), intent(out) :: out(*)
     end subroutine fp3_vp_minus

     subroutine fp3_vp_batch(ctx, n, ijk, qqq, rqp, rqd, eig, is_plus, out) &
          bind(C, name="fp3_vp_batch")
       import :: c_int, c_double, c_double_complex, c_ptr
       type(c_ptr), value :: ctx
       integer(c_int), value :: n, is_plus
       integer(c_int), intent(in) :: ijk(*), qqq(*)
       real(c_double), intent(in) :: rqp(*), rqd(*)
       complex(c_double_complex), intent(in) :: eig(*)
       real(c_double), intent(out) :: out(*)
     end subroutine fp3_vp_batch

     subroutine fp3_stats(ctx, out) bind(C, name="fp3_stats")
       import :: c_int, c_ptr
       type(c_ptr), value :: ctx
       integer(c_int), intent(out) :: out(*)
     end subroutine fp3_stats
  end interface

  type(c_ptr), save :: vp_ctx = c_null_ptr

contains

  subroutine rust_vp_init(ntri, natoms, nbands, nptk, phi, rj, rk, &
       idx_i, idx_j, idx_k, masses, types)
    integer, intent(in) :: ntri, natoms, nbands, nptk
    real(kind=8), intent(in) :: phi(*), rj(*), rk(*), masses(*)
    integer, intent(in) :: idx_i(*), idx_j(*), idx_k(*), types(*)

    if (c_associated(vp_ctx)) call rust_vp_finalize()
    vp_ctx = fp3_init(ntri, natoms, nbands, nptk, phi, rj, rk, &
         idx_i, idx_j, idx_k, masses, types)
  end subroutine rust_vp_init

  subroutine rust_vp_finalize()
    if (c_associated(vp_ctx)) then
       call fp3_free(vp_ctx)
       vp_ctx = c_null_ptr
    end if
  end subroutine rust_vp_finalize

  function rust_vp_plus(i, j, k, q, qp, qd, rqp, rqd, eig) result(v)
    integer(kind=4), intent(in) :: i, j, k, q, qp, qd
    real(kind=8), intent(in) :: rqp(3), rqd(3)
    complex(kind=8), intent(in) :: eig(*)
    complex(kind=8) :: v
    real(c_double) :: out(2)

    call fp3_vp_plus(vp_ctx, i, j, k, q, qp, qd, rqp, rqd, eig, out)
    v = cmplx(out(1), out(2), kind=8)
  end function rust_vp_plus

  function rust_vp_minus(i, j, k, q, qp, qd, rqp, rqd, eig) result(v)
    integer(kind=4), intent(in) :: i, j, k, q, qp, qd
    real(kind=8), intent(in) :: rqp(3), rqd(3)
    complex(kind=8), intent(in) :: eig(*)
    complex(kind=8) :: v
    real(c_double) :: out(2)

    call fp3_vp_minus(vp_ctx, i, j, k, q, qp, qd, rqp, rqd, eig, out)
    v = cmplx(out(1), out(2), kind=8)
  end function rust_vp_minus

  subroutine rust_vp_batch_plus(n, ijk, qqq, rqp, rqd, eig, out)
    integer(kind=4), intent(in) :: n
    integer(kind=4), intent(in) :: ijk(3,*), qqq(3,*)
    real(kind=8), intent(in) :: rqp(3,*), rqd(3,*)
    complex(kind=8), intent(in) :: eig(*)
    real(kind=8), intent(out) :: out(2,*)

    call fp3_vp_batch(vp_ctx, n, ijk, qqq, rqp, rqd, eig, 1_c_int, out)
  end subroutine rust_vp_batch_plus

  subroutine rust_vp_batch_minus(n, ijk, qqq, rqp, rqd, eig, out)
    integer(kind=4), intent(in) :: n
    integer(kind=4), intent(in) :: ijk(3,*), qqq(3,*)
    real(kind=8), intent(in) :: rqp(3,*), rqd(3,*)
    complex(kind=8), intent(in) :: eig(*)
    real(kind=8), intent(out) :: out(2,*)

    call fp3_vp_batch(vp_ctx, n, ijk, qqq, rqp, rqd, eig, 0_c_int, out)
  end subroutine rust_vp_batch_minus

  subroutine rust_vp_stats(ncombos, nrj, nrk)
    integer(kind=4), intent(out) :: ncombos, nrj, nrk
    integer(c_int) :: st(3)

    call fp3_stats(vp_ctx, st)
    ncombos = st(1)
    nrj = st(2)
    nrk = st(3)
  end subroutine rust_vp_stats

end module rust_vp
