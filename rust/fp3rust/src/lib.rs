//! Optimized three-phonon scattering matrix element kernels (Vp_plus / Vp_minus)
//! for FourPhonon / ShengBTE.
//!
//! The original Fortran implementation loops over all `Ntri` third-order IFC
//! triplets for every scattering process, recomputing the phase factors
//! (sin/cos) and the mass factor on every triplet and contracting a 3x3x3
//! tensor in scalar complex arithmetic.
//!
//! Two algebraic observations are exploited here:
//!
//! 1. The phase `exp(i q.R)` only depends on the *distinct* real-space lattice
//!    vectors R_j / R_k, of which there are typically very few (27 for the Si
//!    test case, Ntri = 34094). They are computed once per process.
//! 2. The contraction is trilinear in the eigenvector components and depends on
//!    the triplet only through the atom triple (Index_i, Index_j, Index_k).
//!    Triplets sharing (R_j, R_k, atom triple) can be pre-summed into a single
//!    27-component real tensor `S`.  For the Si case this reduces the number of
//!    contracted tensors from 34094 to 2688 (12.7x fewer FLOPs) while keeping
//!    the algebra exact (only the summation order changes).
//!
//! The per-process contraction is then a real 27-element dot product against
//! the complex outer product `a (x) b (x) c`, written with independent
//! accumulators so that LLVM can emit SIMD instructions.

mod vp4;

use std::cell::RefCell;
use std::os::raw::c_int;

/// Padded length of the 27-component tensor (multiple of 4 for SIMD).
const KPAD: usize = 28;

#[repr(C)]
struct Combo {
    pair: u32,
    g: u32,
    s: [f64; KPAD],
}

pub struct VpContext {
    natoms: usize,
    nbands: usize,
    nptk: usize,
    ng: usize,
    nrj: usize,
    nrk: usize,
    rj: Vec<[f64; 3]>,
    rk: Vec<[f64; 3]>,
    pairs: Vec<(u16, u16)>,
    combos: Vec<Combo>,
}

#[derive(Default)]
struct Scratch {
    a: Vec<(f64, f64)>,
    b: Vec<(f64, f64)>,
    c: Vec<(f64, f64)>,
    tre: Vec<[f64; KPAD]>,
    tim: Vec<[f64; KPAD]>,
    pj: Vec<(f64, f64)>,
    pk: Vec<(f64, f64)>,
    p: Vec<(f64, f64)>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

#[inline(always)]
fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
pub(crate) fn find_or_push(list: &mut Vec<[f64; 3]>, v: [f64; 3]) -> u32 {
    // Lattice vectors coming from `matmul(lattvec, n)` can differ in the last
    // few bits for symmetry-equivalent copies (e.g. when lfactor rescaling is
    // applied).  Group them with a tight relative tolerance so that the
    // aggregation by (R_j, R_k, atom triple) is effective; distinct lattice
    // vectors are separated by an O(1) fraction of the lattice constant.
    for (i, u) in list.iter().enumerate() {
        let d0 = (u[0] - v[0]).abs();
        let d1 = (u[1] - v[1]).abs();
        let d2 = (u[2] - v[2]).abs();
        let tol0 = 1e-8 * u[0].abs().max(1.0);
        let tol1 = 1e-8 * u[1].abs().max(1.0);
        let tol2 = 1e-8 * u[2].abs().max(1.0);
        if d0 <= tol0 && d1 <= tol1 && d2 <= tol2 {
            return i as u32;
        }
    }
    list.push(v);
    (list.len() - 1) as u32
}

/// Build the pre-aggregated kernel context.
///
/// All arrays use Fortran column-major layout:
///   phi    : (3,3,3,Ntri)  -> 27 contiguous values per triplet
///   rj, rk : (3,Ntri)      -> 3 contiguous values per triplet
///   idx_*  : (Ntri)        -> 1-based atom indices
///   masses : (nelements)
///   types  : (natoms)      -> 1-based element indices
///
/// The returned pointer must be released with `fp3_free`.
#[no_mangle]
pub unsafe extern "C" fn fp3_init(
    ntri: c_int,
    natoms: c_int,
    nbands: c_int,
    nptk: c_int,
    phi: *const f64,
    rj: *const f64,
    rk: *const f64,
    idx_i: *const c_int,
    idx_j: *const c_int,
    idx_k: *const c_int,
    masses: *const f64,
    types: *const c_int,
) -> *mut VpContext {
    let ntri = ntri.max(0) as usize;
    let natoms = natoms.max(1) as usize;
    let nbands = nbands.max(0) as usize;
    let nptk = nptk.max(1) as usize;

    let mut mass_atom = vec![1.0f64; natoms];
    for ai in 0..natoms {
        let t = *types.add(ai) - 1;
        mass_atom[ai] = *masses.add(t as usize);
    }

    let mut rj_uniq: Vec<[f64; 3]> = Vec::new();
    let mut rk_uniq: Vec<[f64; 3]> = Vec::new();
    let mut keys: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(ntri);

    for ll in 0..ntri {
        let r = [
            *rj.add(3 * ll),
            *rj.add(3 * ll + 1),
            *rj.add(3 * ll + 2),
        ];
        let rp = [
            *rk.add(3 * ll),
            *rk.add(3 * ll + 1),
            *rk.add(3 * ll + 2),
        ];
        let idj = find_or_push(&mut rj_uniq, r);
        let idk = find_or_push(&mut rk_uniq, rp);
        let ai = (*idx_i.add(ll) - 1) as usize;
        let aj = (*idx_j.add(ll) - 1) as usize;
        let ak = (*idx_k.add(ll) - 1) as usize;
        let g = (ai + natoms * aj + natoms * natoms * ak) as u32;
        keys.push((idj, idk, g, ll as u32));
    }

    keys.sort_unstable_by_key(|k| (k.2, k.0, k.1));

    let mut combos: Vec<Combo> = Vec::new();
    let mut pair_keys: Vec<(u32, u32)> = Vec::new();
    let mut pos = 0usize;
    while pos < keys.len() {
        let (idj, idk, g, _) = keys[pos];
        let mut s = [0.0f64; KPAD];
        while pos < keys.len()
            && keys[pos].0 == idj
            && keys[pos].1 == idk
            && keys[pos].2 == g
        {
            let ll = keys[pos].3 as usize;
            let base = 27 * ll;
            for k in 0..27 {
                s[k] += *phi.add(base + k);
            }
            pos += 1;
        }
        let gu = g as usize;
        let ai = gu % natoms;
        let aj = (gu / natoms) % natoms;
        let ak = gu / (natoms * natoms);
        let mg = 1.0 / (mass_atom[ai] * mass_atom[aj] * mass_atom[ak]).sqrt();
        for k in 0..27 {
            s[k] *= mg;
        }
        combos.push(Combo {
            pair: 0,
            g,
            s,
        });
        pair_keys.push((idj, idk));
    }

    // Deduplicate the (R_j, R_k) pairs actually used by the combos.
    let mut pairs: Vec<(u16, u16)> = Vec::new();
    let mut pair_ids: Vec<u32> = Vec::with_capacity(ntri);
    for &(a, b) in &pair_keys {
        let mut found = None;
        for (i, &(x, y)) in pairs.iter().enumerate() {
            if x == a as u16 && y == b as u16 {
                found = Some(i as u32);
                break;
            }
        }
        let id = match found {
            Some(i) => i,
            None => {
                pairs.push((a as u16, b as u16));
                (pairs.len() - 1) as u32
            }
        };
        pair_ids.push(id);
    }
    for (c, pid) in combos.iter_mut().zip(pair_ids.iter()) {
        c.pair = *pid;
    }

    let ctx = Box::new(VpContext {
        natoms,
        nbands,
        nptk,
        ng: natoms * natoms * natoms,
        nrj: rj_uniq.len(),
        nrk: rk_uniq.len(),
        rj: rj_uniq,
        rk: rk_uniq,
        pairs,
        combos,
    });
    Box::into_raw(ctx)
}

#[no_mangle]
pub unsafe extern "C" fn fp3_free(ctx: *mut VpContext) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[inline(always)]
fn dot27(tr: &[f64], ti: &[f64], s: &[f64]) -> (f64, f64) {
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    let mut r2 = 0.0f64;
    let mut r3 = 0.0f64;
    let mut i0 = 0.0f64;
    let mut i1 = 0.0f64;
    let mut i2 = 0.0f64;
    let mut i3 = 0.0f64;
    let mut j = 0usize;
    while j < KPAD {
        r0 += tr[j] * s[j];
        r1 += tr[j + 1] * s[j + 1];
        r2 += tr[j + 2] * s[j + 2];
        r3 += tr[j + 3] * s[j + 3];
        i0 += ti[j] * s[j];
        i1 += ti[j + 1] * s[j + 1];
        i2 += ti[j + 2] * s[j + 2];
        i3 += ti[j + 3] * s[j + 3];
        j += 4;
    }
    ((r0 + r1) + (r2 + r3), (i0 + i1) + (i2 + i3))
}

#[inline(always)]
unsafe fn vp_impl(
    ctx: &VpContext,
    i: c_int,
    j: c_int,
    k: c_int,
    q: c_int,
    qprime: c_int,
    qdprime: c_int,
    realqprime: *const f64,
    realqdprime: *const f64,
    eigenvect: *const f64,
    is_plus: bool,
    out: *mut f64,
) {
    let nb = ctx.nbands;
    let nptk = ctx.nptk;
    let nat = ctx.natoms;
    let nc = 3 * nat;
    let ng = ctx.ng;
    let nrj = ctx.nrj;
    let nrk = ctx.nrk;

    let iq = (q - 1) as usize;
    let iqp = (qprime - 1) as usize;
    let iqd = (qdprime - 1) as usize;
    let bi = (i - 1) as usize;
    let bj = (j - 1) as usize;
    let bk = (k - 1) as usize;

    let load = |iq: usize, band: usize, comp: usize| -> (f64, f64) {
        let off = 2 * (iq + nptk * band + nptk * nb * comp);
        (*eigenvect.add(off), *eigenvect.add(off + 1))
    };

    let rqp = [
        *realqprime,
        *realqprime.add(1),
        *realqprime.add(2),
    ];
    let rqd = [
        *realqdprime,
        *realqdprime.add(1),
        *realqdprime.add(2),
    ];

    SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.a.len() < nc {
            sc.a.resize(nc, (0.0, 0.0));
            sc.b.resize(nc, (0.0, 0.0));
            sc.c.resize(nc, (0.0, 0.0));
        }
        if sc.tre.len() < ng {
            sc.tre.resize(ng, [0.0; KPAD]);
            sc.tim.resize(ng, [0.0; KPAD]);
        }
        if sc.pj.len() < nrj {
            sc.pj.resize(nrj, (0.0, 0.0));
        }
        if sc.pk.len() < nrk {
            sc.pk.resize(nrk, (0.0, 0.0));
        }
        let npairs = ctx.pairs.len();
        if sc.p.len() < npairs {
            sc.p.resize(npairs, (0.0, 0.0));
        }

        for comp in 0..nc {
            let va = load(iq, bi, comp);
            let vb = load(iqp, bj, comp);
            let vc = load(iqd, bk, comp);
            sc.a[comp] = va;
            if is_plus {
                sc.b[comp] = vb;
                sc.c[comp] = (vc.0, -vc.1);
            } else {
                sc.b[comp] = (vb.0, -vb.1);
                sc.c[comp] = (vc.0, -vc.1);
            }
        }

        // Complex outer products a (x) b (x) c for every atom triple.
        for g in 0..ng {
            let ai = g % nat;
            let aj = (g / nat) % nat;
            let ak = g / (nat * nat);
            let mut tre = [0.0f64; KPAD];
            let mut tim = [0.0f64; KPAD];
            for r in 0..3 {
                let av = sc.a[3 * ai + r];
                for s in 0..3 {
                    let ab = cmul(av, sc.b[3 * aj + s]);
                    for t in 0..3 {
                        let v = cmul(ab, sc.c[3 * ak + t]);
                        let kk = r + 3 * s + 9 * t;
                        tre[kk] = v.0;
                        tim[kk] = v.1;
                    }
                }
            }
            sc.tre[g] = tre;
            sc.tim[g] = tim;
        }

        // Phase factors, evaluated only for the distinct R vectors.
        let sign_j = if is_plus { 1.0f64 } else { -1.0f64 };
        for m in 0..nrj {
            let r = ctx.rj[m];
            let ang = sign_j * (rqp[0] * r[0] + rqp[1] * r[1] + rqp[2] * r[2]);
            let (s, c) = ang.sin_cos();
            sc.pj[m] = (c, s);
        }
        for m in 0..nrk {
            let r = ctx.rk[m];
            let ang = -(rqd[0] * r[0] + rqd[1] * r[1] + rqd[2] * r[2]);
            let (s, c) = ang.sin_cos();
            sc.pk[m] = (c, s);
        }
        for (idx, &(rj, rk)) in ctx.pairs.iter().enumerate() {
            sc.p[idx] = cmul(sc.pj[rj as usize], sc.pk[rk as usize]);
        }

        let mut vpr = 0.0f64;
        let mut vpi = 0.0f64;
        for combo in &ctx.combos {
            let g = combo.g as usize;
            let (ar, ai) = dot27(&sc.tre[g], &sc.tim[g], &combo.s);
            let pp = sc.p[combo.pair as usize];
            vpr += pp.0 * ar - pp.1 * ai;
            vpi += pp.0 * ai + pp.1 * ar;
        }
        *out = vpr;
        *out.add(1) = vpi;
    });
}

/// Vp_plus kernel.  `out` receives [re, im].
#[no_mangle]
pub unsafe extern "C" fn fp3_vp_plus(
    ctx: *const VpContext,
    i: c_int,
    j: c_int,
    k: c_int,
    q: c_int,
    qprime: c_int,
    qdprime: c_int,
    realqprime: *const f64,
    realqdprime: *const f64,
    eigenvect: *const f64,
    out: *mut f64,
) {
    vp_impl(
        &*ctx,
        i,
        j,
        k,
        q,
        qprime,
        qdprime,
        realqprime,
        realqdprime,
        eigenvect,
        true,
        out,
    );
}

/// Vp_minus kernel.  `out` receives [re, im].
#[no_mangle]
pub unsafe extern "C" fn fp3_vp_minus(
    ctx: *const VpContext,
    i: c_int,
    j: c_int,
    k: c_int,
    q: c_int,
    qprime: c_int,
    qdprime: c_int,
    realqprime: *const f64,
    realqdprime: *const f64,
    eigenvect: *const f64,
    out: *mut f64,
) {
    vp_impl(
        &*ctx,
        i,
        j,
        k,
        q,
        qprime,
        qdprime,
        realqprime,
        realqdprime,
        eigenvect,
        false,
        out,
    );
}

/// Number of aggregated tensors and distinct lattice vectors (diagnostics).
#[no_mangle]
pub unsafe extern "C" fn fp3_stats(ctx: *const VpContext, out: *mut c_int) {
    if ctx.is_null() || out.is_null() {
        return;
    }
    let c = &*ctx;
    *out = c.combos.len() as c_int;
    *out.add(1) = c.nrj as c_int;
    *out.add(2) = c.nrk as c_int;
}

const BATCH: usize = 16;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn batch_combine_avx2(
    ctx: &VpContext,
    tre: &[f64],
    tim: &[f64],
    ppr: &[f64],
    ppi: &[f64],
    vpr: &mut [f64],
    vpi: &mut [f64],
) {
    use std::arch::x86_64::*;
    for combo in &ctx.combos {
        let s = &combo.s;
        let g = combo.g as usize;
        let pid = combo.pair as usize;
        let mut ar = [_mm256_setzero_pd(); 4];
        let mut ai = [_mm256_setzero_pd(); 4];
        for kk in 0..KPAD {
            let sk = _mm256_set1_pd(s[kk]);
            let base = (g * KPAD + kk) * BATCH;
            let p = tre.as_ptr().add(base);
            let q = tim.as_ptr().add(base);
            for h in 0..4 {
                let o = h * 4;
                ar[h] = _mm256_fmadd_pd(sk, _mm256_loadu_pd(p.add(o)), ar[h]);
                ai[h] = _mm256_fmadd_pd(sk, _mm256_loadu_pd(q.add(o)), ai[h]);
            }
        }
        let mut arf = [0.0f64; BATCH];
        let mut aif = [0.0f64; BATCH];
        for h in 0..4 {
            _mm256_storeu_pd(arf.as_mut_ptr().add(h * 4), ar[h]);
            _mm256_storeu_pd(aif.as_mut_ptr().add(h * 4), ai[h]);
        }

        let qp = ppr.as_ptr().add(pid * BATCH);
        let qi = ppi.as_ptr().add(pid * BATCH);
        let vr = vpr.as_mut_ptr();
        let vi = vpi.as_mut_ptr();
        for h in 0..4 {
            let o = h * 4;
            let qr = _mm256_loadu_pd(qp.add(o));
            let qim = _mm256_loadu_pd(qi.add(o));
            let arv = _mm256_loadu_pd(arf.as_ptr().add(o));
            let aiv = _mm256_loadu_pd(aif.as_ptr().add(o));
            let vr0 = _mm256_loadu_pd(vr.add(o));
            let vi0 = _mm256_loadu_pd(vi.add(o));
            let nvr = _mm256_fnmadd_pd(qim, aiv, _mm256_fmadd_pd(qr, arv, vr0));
            let nvi = _mm256_fmadd_pd(qim, arv, _mm256_fmadd_pd(qr, aiv, vi0));
            _mm256_storeu_pd(vr.add(o), nvr);
            _mm256_storeu_pd(vi.add(o), nvi);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn batch_combine_avx(
    ctx: &VpContext,
    tre: &[f64],
    tim: &[f64],
    ppr: &[f64],
    ppi: &[f64],
    vpr: &mut [f64],
    vpi: &mut [f64],
) {
    use std::arch::x86_64::*;
    for combo in &ctx.combos {
        let s = &combo.s;
        let g = combo.g as usize;
        let pid = combo.pair as usize;
        let mut ar = [_mm256_setzero_pd(); 4];
        let mut ai = [_mm256_setzero_pd(); 4];
        for kk in 0..KPAD {
            let sk = _mm256_set1_pd(s[kk]);
            let base = (g * KPAD + kk) * BATCH;
            let p = tre.as_ptr().add(base);
            let q = tim.as_ptr().add(base);
            for h in 0..4 {
                let o = h * 4;
                ar[h] = _mm256_add_pd(ar[h], _mm256_mul_pd(sk, _mm256_loadu_pd(p.add(o))));
                ai[h] = _mm256_add_pd(ai[h], _mm256_mul_pd(sk, _mm256_loadu_pd(q.add(o))));
            }
        }
        let mut arf = [0.0f64; BATCH];
        let mut aif = [0.0f64; BATCH];
        for h in 0..4 {
            _mm256_storeu_pd(arf.as_mut_ptr().add(h * 4), ar[h]);
            _mm256_storeu_pd(aif.as_mut_ptr().add(h * 4), ai[h]);
        }

        let qp = ppr.as_ptr().add(pid * BATCH);
        let qi = ppi.as_ptr().add(pid * BATCH);
        let vr = vpr.as_mut_ptr();
        let vi = vpi.as_mut_ptr();
        for h in 0..4 {
            let o = h * 4;
            let qr = _mm256_loadu_pd(qp.add(o));
            let qim = _mm256_loadu_pd(qi.add(o));
            let arv = _mm256_loadu_pd(arf.as_ptr().add(o));
            let aiv = _mm256_loadu_pd(aif.as_ptr().add(o));
            let vr0 = _mm256_loadu_pd(vr.add(o));
            let vi0 = _mm256_loadu_pd(vi.add(o));
            let nvr = _mm256_sub_pd(
                _mm256_add_pd(vr0, _mm256_mul_pd(qr, arv)),
                _mm256_mul_pd(qim, aiv),
            );
            let nvi = _mm256_add_pd(
                _mm256_add_pd(vi0, _mm256_mul_pd(qr, aiv)),
                _mm256_mul_pd(qim, arv),
            );
            _mm256_storeu_pd(vr.add(o), nvr);
            _mm256_storeu_pd(vi.add(o), nvi);
        }
    }
}

fn batch_combine_scalar(
    ctx: &VpContext,
    tre: &[f64],
    tim: &[f64],
    ppr: &[f64],
    ppi: &[f64],
    vpr: &mut [f64],
    vpi: &mut [f64],
) {
    for combo in &ctx.combos {
        let s = &combo.s;
        let g = combo.g as usize;
        let pid = combo.pair as usize;
        let mut ar = [0.0f64; BATCH];
        let mut ai = [0.0f64; BATCH];
        for kk in 0..KPAD {
            let sk = s[kk];
            let base = (g * KPAD + kk) * BATCH;
            for b in 0..BATCH {
                ar[b] += sk * tre[base + b];
                ai[b] += sk * tim[base + b];
            }
        }
        for b in 0..BATCH {
            let qr = ppr[pid * BATCH + b];
            let qim = ppi[pid * BATCH + b];
            vpr[b] += qr * ar[b] - qim * ai[b];
            vpi[b] += qr * ai[b] + qim * ar[b];
        }
    }
}

/// Batch kernel: evaluates `n` processes at once.
///
/// The 27-component tensors `S` (read from memory once per batch) are reused
/// across `BATCH` processes, and the per-process outer products are stored in
/// a `[g][k][b]` layout so that the innermost loop over `b` can be vectorized.
///
/// `ijk` holds 3*n 1-based (i, j, k) band indices, `qqq` holds 3*n 1-based
/// (q, qprime, qdprime) point indices, `rqp`/`rqd` hold 3*n Cartesian vectors.
/// `out` receives 2*n values [re, im] per process.
#[no_mangle]
pub unsafe extern "C" fn fp3_vp_batch(
    ctx: *const VpContext,
    n: c_int,
    ijk: *const c_int,
    qqq: *const c_int,
    rqp: *const f64,
    rqd: *const f64,
    eigenvect: *const f64,
    is_plus: c_int,
    out: *mut f64,
) {
    let n = n.max(0) as usize;
    if n == 0 || ctx.is_null() {
        return;
    }
    let ctx = &*ctx;
    let nat = ctx.natoms;
    let nb = ctx.nbands;
    let nptk = ctx.nptk;
    let nc = 3 * nat;
    let ng = ctx.ng;
    let nrj = ctx.nrj;
    let nrk = ctx.nrk;
    let npairs = ctx.pairs.len();
    let plus = is_plus != 0;
    let sign_j = if plus { 1.0f64 } else { -1.0f64 };

    // [g][k][b] layout: index = (g*KPAD + k)*BATCH + b
    let mut tre = vec![0.0f64; ng * KPAD * BATCH];
    let mut tim = vec![0.0f64; ng * KPAD * BATCH];
    let mut pj = vec![(0.0f64, 0.0f64); BATCH * nrj];
    let mut pk = vec![(0.0f64, 0.0f64); BATCH * nrk];
    // Transposed phase products: [pair][b]
    let mut ppr = vec![0.0f64; npairs * BATCH];
    let mut ppi = vec![0.0f64; npairs * BATCH];
    let mut vpr = vec![0.0f64; BATCH];
    let mut vpi = vec![0.0f64; BATCH];
    let mut av = vec![(0.0f64, 0.0f64); nc];
    let mut bv = vec![(0.0f64, 0.0f64); nc];
    let mut cv = vec![(0.0f64, 0.0f64); nc];

    let mut start = 0usize;
    while start < n {
        let clen = BATCH.min(n - start);

        for b in 0..BATCH {
            if b < clen {
                let idx = start + b;
                let i = (*ijk.add(3 * idx) - 1) as usize;
                let j = (*ijk.add(3 * idx + 1) - 1) as usize;
                let k = (*ijk.add(3 * idx + 2) - 1) as usize;
                let q = (*qqq.add(3 * idx) - 1) as usize;
                let qp = (*qqq.add(3 * idx + 1) - 1) as usize;
                let qd = (*qqq.add(3 * idx + 2) - 1) as usize;

                for comp in 0..nc {
                    let oa = 2 * (q + nptk * i + nptk * nb * comp);
                    let ob = 2 * (qp + nptk * j + nptk * nb * comp);
                    let oc = 2 * (qd + nptk * k + nptk * nb * comp);
                    av[comp] = (*eigenvect.add(oa), *eigenvect.add(oa + 1));
                    let vb = (*eigenvect.add(ob), *eigenvect.add(ob + 1));
                    let vc = (*eigenvect.add(oc), *eigenvect.add(oc + 1));
                    bv[comp] = if plus { vb } else { (vb.0, -vb.1) };
                    cv[comp] = (vc.0, -vc.1);
                }

                for g in 0..ng {
                    let ai = g % nat;
                    let aj = (g / nat) % nat;
                    let ak = g / (nat * nat);
                    for r in 0..3 {
                        let a = av[3 * ai + r];
                        for s in 0..3 {
                            let ab = cmul(a, bv[3 * aj + s]);
                            for t in 0..3 {
                                let v = cmul(ab, cv[3 * ak + t]);
                                let kk = r + 3 * s + 9 * t;
                                tre[(g * KPAD + kk) * BATCH + b] = v.0;
                                tim[(g * KPAD + kk) * BATCH + b] = v.1;
                            }
                        }
                    }
                }

                let rq = [
                    *rqp.add(3 * idx),
                    *rqp.add(3 * idx + 1),
                    *rqp.add(3 * idx + 2),
                ];
                let rd = [
                    *rqd.add(3 * idx),
                    *rqd.add(3 * idx + 1),
                    *rqd.add(3 * idx + 2),
                ];
                for m in 0..nrj {
                    let r = ctx.rj[m];
                    let ang = sign_j * (rq[0] * r[0] + rq[1] * r[1] + rq[2] * r[2]);
                    let (s, c) = ang.sin_cos();
                    pj[b * nrj + m] = (c, s);
                }
                for m in 0..nrk {
                    let r = ctx.rk[m];
                    let ang = -(rd[0] * r[0] + rd[1] * r[1] + rd[2] * r[2]);
                    let (s, c) = ang.sin_cos();
                    pk[b * nrk + m] = (c, s);
                }
            } else {
                for g in 0..ng {
                    for kk in 0..KPAD {
                        tre[(g * KPAD + kk) * BATCH + b] = 0.0;
                        tim[(g * KPAD + kk) * BATCH + b] = 0.0;
                    }
                }
            }
        }

        for pidx in 0..npairs {
            let (rj, rk) = ctx.pairs[pidx];
            let rju = rj as usize;
            let rku = rk as usize;
            for b in 0..BATCH {
                let q = cmul(pj[b * nrj + rju], pk[b * nrk + rku]);
                ppr[pidx * BATCH + b] = q.0;
                ppi[pidx * BATCH + b] = q.1;
            }
        }
        for b in 0..BATCH {
            vpr[b] = 0.0;
            vpi[b] = 0.0;
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                batch_combine_avx2(ctx, &tre, &tim, &ppr, &ppi, &mut vpr, &mut vpi);
            } else if is_x86_feature_detected!("avx") {
                batch_combine_avx(ctx, &tre, &tim, &ppr, &ppi, &mut vpr, &mut vpi);
            } else {
                batch_combine_scalar(ctx, &tre, &tim, &ppr, &ppi, &mut vpr, &mut vpi);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            batch_combine_scalar(ctx, &tre, &tim, &ppr, &ppi, &mut vpr, &mut vpi);
        }

        for b in 0..clen {
            let o = 2 * (start + b);
            *out.add(o) = vpr[b];
            *out.add(o + 1) = vpi[b];
        }
        start += clen;
    }
}
