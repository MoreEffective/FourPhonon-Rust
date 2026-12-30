//! Four-phonon scattering matrix elements Vp_pp / Vp_pm / Vp_mm.
//!
//! The phase factors exp(+-i q.R) only depend on the small set of distinct
//! lattice vectors in the fourth-order IFC file (13 per axis for Example-Si),
//! so only (n_rs + n_rt + n_ru) sin/cos evaluations are needed per process
//! instead of 3*Ntri_4fc.  Triplets are grouped by atom quadruple `g`
//! (natoms^4 groups); blocks sharing (R_s, R_t, R_u, atom quadruple) and the
//! mass prefactor are pre-aggregated into one 81-component real tensor per
//! combo (padded to 84 for SIMD).
//!
//! In the batch kernel a group tensor `g` is contracted with a batch of 16
//! processes at once: `tre`/`tim` hold the 81 outer-product components in
//! `[k][lane]` layout, which stays in L1 cache across all combos of group `g`,
//! and the running Vp accumulators stay in SIMD registers across all groups.

use crate::find_or_push;
use std::cell::RefCell;
use std::os::raw::c_int;

const K4: usize = 81;
const K4PAD: usize = 84;
const B4: usize = 16;

pub struct Combo4 {
    r1: u32,
    r2: u32,
    r3: u32,
    s: [f64; K4PAD],
}

pub struct Vp4Context {
    natoms: usize,
    nbands: usize,
    nptk: usize,
    ng4: usize,
    rs: Vec<[f64; 3]>,
    rt: Vec<[f64; 3]>,
    ru: Vec<[f64; 3]>,
    combos: Vec<Combo4>,
    groups: Vec<(usize, usize)>,
}

struct SingleScratch {
    pj: Vec<(f64, f64)>,
    pk: Vec<(f64, f64)>,
    pl: Vec<(f64, f64)>,
}

thread_local! {
    static SINGLE_SCRATCH: RefCell<SingleScratch> = const { RefCell::new(SingleScratch {
        pj: Vec::new(),
        pk: Vec::new(),
        pl: Vec::new(),
    }) };
}

#[inline(always)]
fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline(always)]
fn cconj(a: (f64, f64)) -> (f64, f64) {
    (a.0, -a.1)
}

/// Return (sign_j, sign_k, sign_l, conj_b, conj_c, conj_d) for the channel:
/// mode 0 = pp, 1 = pm, 2 = mm.  Phonon 1 (a) is never conjugated and R_l
/// phase is negative in all three channels.
#[inline(always)]
fn channel_params(mode: c_int) -> (f64, f64, f64, bool, bool, bool) {
    match mode {
        1 => (1.0, -1.0, -1.0, false, true, true),
        2 => (-1.0, -1.0, -1.0, true, true, true),
        _ => (1.0, 1.0, -1.0, false, false, true),
    }
}

/// Build the 81-component complex outer product a (x) b (x) c (x) d for one
/// atom quadruple, in Fortran linear order k = u + 3*t + 9*s + 27*r.
/// Stored at index k*stride + lane.
#[inline(always)]
fn build_outer(
    a: &[(f64, f64); 3],
    b: &[(f64, f64); 3],
    c: &[(f64, f64); 3],
    d: &[(f64, f64); 3],
    tre: &mut [f64],
    tim: &mut [f64],
    stride: usize,
    lane: usize,
) {
    let mut ab = [(0.0f64, 0.0f64); 9];
    for t in 0..3 {
        for u in 0..3 {
            ab[3 * t + u] = cmul(a[u], b[t]);
        }
    }
    for r in 0..3 {
        for s in 0..3 {
            let cd = cmul(c[s], d[r]);
            let base = (27 * r + 9 * s) * stride + lane;
            for t in 0..3 {
                let o = base + 3 * t * stride;
                let x0 = cmul(ab[3 * t], cd);
                let x1 = cmul(ab[3 * t + 1], cd);
                let x2 = cmul(ab[3 * t + 2], cd);
                tre[o] = x0.0;
                tim[o] = x0.1;
                tre[o + stride] = x1.0;
                tim[o + stride] = x1.1;
                tre[o + 2 * stride] = x2.0;
                tim[o + 2 * stride] = x2.1;
            }
        }
    }
    // Zero padding entries (only read in SIMD path with K4PAD stride).
    if stride == 1 {
        for k in 81..K4PAD {
            tre[k] = 0.0;
            tim[k] = 0.0;
        }
    } else {
        for k in 81..K4PAD {
            tre[k * stride + lane] = 0.0;
            tim[k * stride + lane] = 0.0;
        }
    }
}

#[inline(always)]
unsafe fn load_eig(
    eigenvect: *const f64,
    nptk: usize,
    nb: usize,
    iq: usize,
    band: usize,
    comp: usize,
) -> (f64, f64) {
    let off = 2 * (iq + nptk * band + nptk * nb * comp);
    (*eigenvect.add(off), *eigenvect.add(off + 1))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn load_group_vecs(
    ctx: &Vp4Context,
    eigenvect: *const f64,
    g: usize,
    iq: usize,
    bi: usize,
    qp: usize,
    bj: usize,
    qd: usize,
    bk: usize,
    qt: usize,
    bl: usize,
    conj_b: bool,
    conj_c: bool,
) -> ([(f64, f64); 3], [(f64, f64); 3], [(f64, f64); 3], [(f64, f64); 3]) {
    let nat = ctx.natoms;
    let nb = ctx.nbands;
    let nptk = ctx.nptk;
    let ai = g % nat;
    let aj = (g / nat) % nat;
    let ak = (g / (nat * nat)) % nat;
    let al = g / (nat * nat * nat);

    let mut a = [(0.0f64, 0.0f64); 3];
    let mut b = [(0.0f64, 0.0f64); 3];
    let mut c = [(0.0f64, 0.0f64); 3];
    let mut d = [(0.0f64, 0.0f64); 3];
    for u in 0..3 {
        a[u] = load_eig(eigenvect, nptk, nb, iq, bi, 3 * ai + u);
        b[u] = load_eig(eigenvect, nptk, nb, qp, bj, 3 * aj + u);
        c[u] = load_eig(eigenvect, nptk, nb, qd, bk, 3 * ak + u);
        d[u] = load_eig(eigenvect, nptk, nb, qt, bl, 3 * al + u);
    }
    if conj_b {
        for u in 0..3 {
            b[u] = cconj(b[u]);
        }
    }
    if conj_c {
        for u in 0..3 {
            c[u] = cconj(c[u]);
        }
    }
    for u in 0..3 {
        d[u] = cconj(d[u]);
    }
    (a, b, c, d)
}

#[inline(always)]
fn dot81_compact(tr: &[f64], ti: &[f64], s: &[f64; K4PAD]) -> (f64, f64) {
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    let mut r2 = 0.0f64;
    let mut r3 = 0.0f64;
    let mut i0 = 0.0f64;
    let mut i1 = 0.0f64;
    let mut i2 = 0.0f64;
    let mut i3 = 0.0f64;
    for k in 0..20 {
        let o = 4 * k;
        r0 += tr[o] * s[o];
        r1 += tr[o + 1] * s[o + 1];
        r2 += tr[o + 2] * s[o + 2];
        r3 += tr[o + 3] * s[o + 3];
        i0 += ti[o] * s[o];
        i1 += ti[o + 1] * s[o + 1];
        i2 += ti[o + 2] * s[o + 2];
        i3 += ti[o + 3] * s[o + 3];
    }
    r0 += tr[80] * s[80];
    i0 += ti[80] * s[80];
    ((r0 + r1) + (r2 + r3), (i0 + i1) + (i2 + i3))
}

/// Read-only parameters for combining one tile of 16 processes.
struct TileParams<'a> {
    ctx: &'a Vp4Context,
    mode: c_int,
    iq: usize,
    bi: usize,
    qp: [usize; B4],
    bj: [usize; B4],
    qd: [usize; B4],
    bk: [usize; B4],
    qt: [usize; B4],
    bl: [usize; B4],
    pj: Vec<(f64, f64)>,
    pk: Vec<(f64, f64)>,
    pl: Vec<(f64, f64)>,
    eigenvect: *const f64,
}

impl<'a> TileParams<'a> {
    #[inline(always)]
    fn fill_tile_phases(&mut self, clen: usize, rqp: *const f64, rqd: *const f64, rqt: *const f64, start: usize) {
        let (sign_j, sign_k, _, _, _, _) = channel_params(self.mode);
        for lane in 0..B4 {
            for v in &mut self.pj[lane * self.ctx.rs.len()..(lane + 1) * self.ctx.rs.len()] {
                *v = (0.0, 0.0);
            }
            for v in &mut self.pk[lane * self.ctx.rt.len()..(lane + 1) * self.ctx.rt.len()] {
                *v = (0.0, 0.0);
            }
            for v in &mut self.pl[lane * self.ctx.ru.len()..(lane + 1) * self.ctx.ru.len()] {
                *v = (0.0, 0.0);
            }
            if lane >= clen {
                self.qp[lane] = 0;
                self.bj[lane] = 0;
                self.qd[lane] = 0;
                self.bk[lane] = 0;
                self.qt[lane] = 0;
                self.bl[lane] = 0;
                continue;
            }
            let idx = start + lane;
            let (qx, dx, tx) = unsafe {
                (
                    [*rqp.add(3 * idx), *rqp.add(3 * idx + 1), *rqp.add(3 * idx + 2)],
                    [*rqd.add(3 * idx), *rqd.add(3 * idx + 1), *rqd.add(3 * idx + 2)],
                    [*rqt.add(3 * idx), *rqt.add(3 * idx + 1), *rqt.add(3 * idx + 2)],
                )
            };
            for m in 0..self.ctx.rs.len() {
                let r = self.ctx.rs[m];
                let ang = sign_j * (qx[0] * r[0] + qx[1] * r[1] + qx[2] * r[2]);
                self.pj[lane * self.ctx.rs.len() + m] = (ang.cos(), ang.sin());
            }
            for m in 0..self.ctx.rt.len() {
                let r = self.ctx.rt[m];
                let ang = sign_k * (dx[0] * r[0] + dx[1] * r[1] + dx[2] * r[2]);
                self.pk[lane * self.ctx.rt.len() + m] = (ang.cos(), ang.sin());
            }
            for m in 0..self.ctx.ru.len() {
                let r = self.ctx.ru[m];
                let ang = -(tx[0] * r[0] + tx[1] * r[1] + tx[2] * r[2]);
                self.pl[lane * self.ctx.ru.len() + m] = (ang.cos(), ang.sin());
            }
        }
    }
}

fn run_tile_scalar(p: &TileParams, tre: &mut [f64], tim: &mut [f64]) -> ([f64; B4], [f64; B4]) {
    let (_, _, _, conj_b, conj_c, _) = channel_params(p.mode);
    let nrj = p.ctx.rs.len();
    let nrk = p.ctx.rt.len();
    let nru = p.ctx.ru.len();
    let mut vr = [0.0f64; B4];
    let mut vi = [0.0f64; B4];
    for g in 0..p.ctx.ng4 {
        let (gs, ge) = p.ctx.groups[g];
        if gs == ge {
            continue;
        }
        for lane in 0..B4 {
            let vecs = unsafe {
                load_group_vecs(
                    p.ctx, p.eigenvect, g, p.iq, p.bi, p.qp[lane], p.bj[lane],
                    p.qd[lane], p.bk[lane], p.qt[lane], p.bl[lane], conj_b, conj_c,
                )
            };
            build_outer(&vecs.0, &vecs.1, &vecs.2, &vecs.3, tre, tim, B4, lane);
        }
        for combo in &p.ctx.combos[gs..ge] {
            for lane in 0..B4 {
                let mut ar = 0.0f64;
                let mut ai = 0.0f64;
                for k in 0..K4 {
                    ar += tre[k * B4 + lane] * combo.s[k];
                    ai += tim[k * B4 + lane] * combo.s[k];
                }
                let ph = cmul(
                    cmul(p.pj[lane * nrj + combo.r1 as usize], p.pk[lane * nrk + combo.r2 as usize]),
                    p.pl[lane * nru + combo.r3 as usize],
                );
                vr[lane] += ph.0 * ar - ph.1 * ai;
                vi[lane] += ph.0 * ai + ph.1 * ar;
            }
        }
    }
    (vr, vi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_tile_avx2(p: &TileParams, tre: &mut [f64], tim: &mut [f64]) -> ([f64; B4], [f64; B4]) {
    use std::arch::x86_64::*;
    let mut vr = [_mm256_setzero_pd(); 4];
    let mut vi = [_mm256_setzero_pd(); 4];
    let (_, _, _, conj_b, conj_c, _) = channel_params(p.mode);
    let nrj = p.ctx.rs.len();
    let nrk = p.ctx.rt.len();
    let nru = p.ctx.ru.len();
    let mut arr = [0.0f64; B4];
    let mut aii = [0.0f64; B4];
    let mut ppr = [0.0f64; B4];
    let mut ppi = [0.0f64; B4];

    for g in 0..p.ctx.ng4 {
        let (gs, ge) = p.ctx.groups[g];
        if gs == ge {
            continue;
        }
        for lane in 0..B4 {
            let (a, b, c, e) = load_group_vecs(
                p.ctx, p.eigenvect, g, p.iq, p.bi, p.qp[lane], p.bj[lane],
                p.qd[lane], p.bk[lane], p.qt[lane], p.bl[lane], conj_b, conj_c,
            );
            build_outer(&a, &b, &c, &e, tre, tim, B4, lane);
        }
        for combo in &p.ctx.combos[gs..ge] {
            let s = &combo.s;
            let mut ar = [_mm256_setzero_pd(); 4];
            let mut ai = [_mm256_setzero_pd(); 4];
            for kk in 0..K4PAD {
                let sk = _mm256_set1_pd(s[kk]);
                let pp = tre.as_ptr().add(kk * B4);
                let qq = tim.as_ptr().add(kk * B4);
                for h in 0..4 {
                    let o = h * 4;
                    ar[h] = _mm256_fmadd_pd(sk, _mm256_loadu_pd(pp.add(o)), ar[h]);
                    ai[h] = _mm256_fmadd_pd(sk, _mm256_loadu_pd(qq.add(o)), ai[h]);
                }
            }
            for h in 0..4 {
                _mm256_storeu_pd(arr.as_mut_ptr().add(h * 4), ar[h]);
                _mm256_storeu_pd(aii.as_mut_ptr().add(h * 4), ai[h]);
            }
            for b in 0..B4 {
                let p1 = p.pj[b * nrj + combo.r1 as usize];
                let p2 = p.pk[b * nrk + combo.r2 as usize];
                let p3 = p.pl[b * nru + combo.r3 as usize];
                let ph = cmul(cmul(p1, p2), p3);
                ppr[b] = ph.0;
                ppi[b] = ph.1;
            }
            for h in 0..4 {
                let o = h * 4;
                let pr = _mm256_loadu_pd(ppr.as_ptr().add(o));
                let pi = _mm256_loadu_pd(ppi.as_ptr().add(o));
                let xr = _mm256_loadu_pd(arr.as_ptr().add(o));
                let xi = _mm256_loadu_pd(aii.as_ptr().add(o));
                vr[h] = _mm256_fmadd_pd(pr, xr, _mm256_fnmadd_pd(pi, xi, vr[h]));
                vi[h] = _mm256_fmadd_pd(pr, xi, _mm256_fmadd_pd(pi, xr, vi[h]));
            }
        }
    }
    let mut out_r = [0.0f64; B4];
    let mut out_i = [0.0f64; B4];
    for h in 0..4 {
        _mm256_storeu_pd(out_r.as_mut_ptr().add(h * 4), vr[h]);
        _mm256_storeu_pd(out_i.as_mut_ptr().add(h * 4), vi[h]);
    }
    (out_r, out_i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn run_tile_avx(p: &TileParams, tre: &mut [f64], tim: &mut [f64]) -> ([f64; B4], [f64; B4]) {
    use std::arch::x86_64::*;
    let mut vr = [_mm256_setzero_pd(); 4];
    let mut vi = [_mm256_setzero_pd(); 4];
    let (_, _, _, conj_b, conj_c, _) = channel_params(p.mode);
    let nrj = p.ctx.rs.len();
    let nrk = p.ctx.rt.len();
    let nru = p.ctx.ru.len();
    let mut arr = [0.0f64; B4];
    let mut aii = [0.0f64; B4];
    let mut ppr = [0.0f64; B4];
    let mut ppi = [0.0f64; B4];

    for g in 0..p.ctx.ng4 {
        let (gs, ge) = p.ctx.groups[g];
        if gs == ge {
            continue;
        }
        for lane in 0..B4 {
            let (a, b, c, e) = load_group_vecs(
                p.ctx, p.eigenvect, g, p.iq, p.bi, p.qp[lane], p.bj[lane],
                p.qd[lane], p.bk[lane], p.qt[lane], p.bl[lane], conj_b, conj_c,
            );
            build_outer(&a, &b, &c, &e, tre, tim, B4, lane);
        }
        for combo in &p.ctx.combos[gs..ge] {
            let s = &combo.s;
            let mut ar = [_mm256_setzero_pd(); 4];
            let mut ai = [_mm256_setzero_pd(); 4];
            for kk in 0..K4PAD {
                let sk = _mm256_set1_pd(s[kk]);
                let pp = tre.as_ptr().add(kk * B4);
                let qq = tim.as_ptr().add(kk * B4);
                for h in 0..4 {
                    let o = h * 4;
                    ar[h] = _mm256_add_pd(ar[h], _mm256_mul_pd(sk, _mm256_loadu_pd(pp.add(o))));
                    ai[h] = _mm256_add_pd(ai[h], _mm256_mul_pd(sk, _mm256_loadu_pd(qq.add(o))));
                }
            }
            for h in 0..4 {
                _mm256_storeu_pd(arr.as_mut_ptr().add(h * 4), ar[h]);
                _mm256_storeu_pd(aii.as_mut_ptr().add(h * 4), ai[h]);
            }
            for b in 0..B4 {
                let p1 = p.pj[b * nrj + combo.r1 as usize];
                let p2 = p.pk[b * nrk + combo.r2 as usize];
                let p3 = p.pl[b * nru + combo.r3 as usize];
                let ph = cmul(cmul(p1, p2), p3);
                ppr[b] = ph.0;
                ppi[b] = ph.1;
            }
            for h in 0..4 {
                let o = h * 4;
                let pr = _mm256_loadu_pd(ppr.as_ptr().add(o));
                let pi = _mm256_loadu_pd(ppi.as_ptr().add(o));
                let xr = _mm256_loadu_pd(arr.as_ptr().add(o));
                let xi = _mm256_loadu_pd(aii.as_ptr().add(o));
                vr[h] = _mm256_add_pd(vr[h], _mm256_sub_pd(_mm256_mul_pd(pr, xr), _mm256_mul_pd(pi, xi)));
                vi[h] = _mm256_add_pd(vi[h], _mm256_add_pd(_mm256_mul_pd(pr, xi), _mm256_mul_pd(pi, xr)));
            }
        }
    }
    let mut out_r = [0.0f64; B4];
    let mut out_i = [0.0f64; B4];
    for h in 0..4 {
        _mm256_storeu_pd(out_r.as_mut_ptr().add(h * 4), vr[h]);
        _mm256_storeu_pd(out_i.as_mut_ptr().add(h * 4), vi[h]);
    }
    (out_r, out_i)
}

#[no_mangle]
pub unsafe extern "C" fn fp4_init(
    ntri: c_int,
    natoms: c_int,
    nbands: c_int,
    nptk: c_int,
    phi: *const f64,
    rs: *const f64,
    rt: *const f64,
    ru: *const f64,
    idx_i: *const c_int,
    idx_j: *const c_int,
    idx_k: *const c_int,
    idx_l: *const c_int,
    masses: *const f64,
    types: *const c_int,
) -> *mut Vp4Context {
    let ntri = ntri.max(0) as usize;
    let natoms = natoms.max(1) as usize;
    let nbands = nbands.max(0) as usize;
    let nptk = nptk.max(1) as usize;
    let ng4 = natoms * natoms * natoms * natoms;

    let mut mass_atom = vec![1.0f64; natoms];
    for ai in 0..natoms {
        let t = *types.add(ai) - 1;
        mass_atom[ai] = *masses.add(t as usize);
    }

    let mut rs_u: Vec<[f64; 3]> = Vec::new();
    let mut rt_u: Vec<[f64; 3]> = Vec::new();
    let mut ru_u: Vec<[f64; 3]> = Vec::new();
    let mut keys: Vec<(u32, u32, u32, u32, usize)> = Vec::with_capacity(ntri);

    for ll in 0..ntri {
        let r1 = [*rs.add(3 * ll), *rs.add(3 * ll + 1), *rs.add(3 * ll + 2)];
        let r2 = [*rt.add(3 * ll), *rt.add(3 * ll + 1), *rt.add(3 * ll + 2)];
        let r3 = [*ru.add(3 * ll), *ru.add(3 * ll + 1), *ru.add(3 * ll + 2)];
        let id1 = find_or_push(&mut rs_u, r1);
        let id2 = find_or_push(&mut rt_u, r2);
        let id3 = find_or_push(&mut ru_u, r3);
        let ai = (*idx_i.add(ll) - 1) as usize;
        let aj = (*idx_j.add(ll) - 1) as usize;
        let ak = (*idx_k.add(ll) - 1) as usize;
        let al = (*idx_l.add(ll) - 1) as usize;
        let g = (ai + natoms * (aj + natoms * (ak + natoms * al))) as u32;
        keys.push((g, id1, id2, id3, ll));
    }

    // Stable sort by atom quadruple: preserves original triplet order inside g.
    keys.sort_by_key(|k| k.0);

    let mut combos: Vec<Combo4> = Vec::new();
    let mut groups: Vec<(usize, usize)> = vec![(0, 0); ng4];
    let mut group_counts = vec![0usize; ng4];
    let mut pos = 0usize;
    while pos < keys.len() {
        let (g, id1, id2, id3, _) = keys[pos];
        let mut s = [0.0f64; K4PAD];
        while pos < keys.len()
            && keys[pos].0 == g
            && keys[pos].1 == id1
            && keys[pos].2 == id2
            && keys[pos].3 == id3
        {
            let ll = keys[pos].4;
            let base = 81 * ll;
            for k in 0..K4 {
                s[k] += *phi.add(base + k);
            }
            pos += 1;
        }
        let gu = g as usize;
        let ai = gu % natoms;
        let aj = (gu / natoms) % natoms;
        let ak = (gu / (natoms * natoms)) % natoms;
        let al = gu / (natoms * natoms * natoms);
        let mg = 1.0 / (mass_atom[ai] * mass_atom[aj] * mass_atom[ak] * mass_atom[al]).sqrt();
        for k in 0..K4 {
            s[k] *= mg;
        }
        combos.push(Combo4 { r1: id1, r2: id2, r3: id3, s });
        group_counts[gu] += 1;
    }

    let mut running = 0usize;
    for g in 0..ng4 {
        let start = running;
        running += group_counts[g];
        groups[g] = (start, running);
    }

    Box::into_raw(Box::new(Vp4Context {
        natoms,
        nbands,
        nptk,
        ng4,
        rs: rs_u,
        rt: rt_u,
        ru: ru_u,
        combos,
        groups,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn fp4_free(ctx: *mut Vp4Context) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn fp4_stats(ctx: *const Vp4Context, out: *mut c_int) {
    if ctx.is_null() || out.is_null() {
        return;
    }
    let c = &*ctx;
    *out = c.combos.len() as c_int;
    *out.add(1) = c.rs.len() as c_int;
    *out.add(2) = c.rt.len() as c_int;
    *out.add(3) = c.ru.len() as c_int;
    *out.add(4) = c.groups.iter().map(|g| g.1 - g.0).max().unwrap_or(0) as c_int;
}

/// Single-process Vp for one channel (`mode`: 0=pp, 1=pm, 2=mm).
/// All branch and q indices are 1-based, matching Fortran.
#[no_mangle]
pub unsafe extern "C" fn fp4_vp(
    ctx: *const Vp4Context,
    mode: c_int,
    i: c_int,
    j: c_int,
    k: c_int,
    l: c_int,
    q0: c_int,
    qp: c_int,
    qd: c_int,
    qt: c_int,
    rqp: *const f64,
    rqd: *const f64,
    rqt: *const f64,
    eigenvect: *const f64,
    out: *mut f64,
) {
    if ctx.is_null() {
        return;
    }
    let ctx = &*ctx;
    let (sign_j, sign_k, _, conj_b, conj_c, _) = channel_params(mode);
    let nrj = ctx.rs.len();
    let nrk = ctx.rt.len();
    let nru = ctx.ru.len();

    let iq = (q0 - 1) as usize;
    let bi = (i - 1) as usize;
    let iqp = (qp - 1) as usize;
    let bj = (j - 1) as usize;
    let iqd = (qd - 1) as usize;
    let bk = (k - 1) as usize;
    let iqt = (qt - 1) as usize;
    let bl = (l - 1) as usize;

    let qx = [*rqp, *rqp.add(1), *rqp.add(2)];
    let dx = [*rqd, *rqd.add(1), *rqd.add(2)];
    let tx = [*rqt, *rqt.add(1), *rqt.add(2)];

    SINGLE_SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        sc.pj.resize(nrj, (0.0, 0.0));
        sc.pk.resize(nrk, (0.0, 0.0));
        sc.pl.resize(nru, (0.0, 0.0));
        for m in 0..nrj {
            let r = ctx.rs[m];
            let ang = sign_j * (qx[0] * r[0] + qx[1] * r[1] + qx[2] * r[2]);
            sc.pj[m] = (ang.cos(), ang.sin());
        }
        for m in 0..nrk {
            let r = ctx.rt[m];
            let ang = sign_k * (dx[0] * r[0] + dx[1] * r[1] + dx[2] * r[2]);
            sc.pk[m] = (ang.cos(), ang.sin());
        }
        for m in 0..nru {
            let r = ctx.ru[m];
            let ang = -(tx[0] * r[0] + tx[1] * r[1] + tx[2] * r[2]);
            sc.pl[m] = (ang.cos(), ang.sin());
        }

        let mut tre = [0.0f64; K4PAD];
        let mut tim = [0.0f64; K4PAD];
        let mut vr = 0.0f64;
        let mut vi = 0.0f64;
        for g in 0..ctx.ng4 {
            let (gs, ge) = ctx.groups[g];
            if gs == ge {
                continue;
            }
            let (a, b, c, e) = load_group_vecs(
                ctx, eigenvect, g, iq, bi, iqp, bj, iqd, bk, iqt, bl, conj_b, conj_c,
            );
            build_outer(&a, &b, &c, &e, &mut tre, &mut tim, 1, 0);
            for combo in &ctx.combos[gs..ge] {
                let (ar, ai) = dot81_compact(&tre, &tim, &combo.s);
                let ph = cmul(cmul(sc.pj[combo.r1 as usize], sc.pk[combo.r2 as usize]), sc.pl[combo.r3 as usize]);
                vr += ph.0 * ar - ph.1 * ai;
                vi += ph.0 * ai + ph.1 * ar;
            }
        }
        *out = vr;
        *out.add(1) = vi;
    });
}

/// Batch Vp kernel: evaluates `n` processes of one channel (`mode`: 0/1/2).
/// `i` and `q0` are the 1-based incoming branch and q-point (shared by all
/// processes in the call); `jkl` holds 3*n (j,k,l), `qqq` holds 3*n
/// (qp,qd,qt), `rqp`/`rqd`/`rqt` hold 3*n Cartesian vectors, `out` gets 2*n
/// [re, im] values.
#[no_mangle]
pub unsafe extern "C" fn fp4_vp_batch(
    ctx: *const Vp4Context,
    n: c_int,
    mode: c_int,
    i: c_int,
    q0: c_int,
    jkl: *const c_int,
    qqq: *const c_int,
    rqp: *const f64,
    rqd: *const f64,
    rqt: *const f64,
    eigenvect: *const f64,
    out: *mut f64,
) {
    let n = n.max(0) as usize;
    if n == 0 || ctx.is_null() {
        return;
    }
    let ctx = &*ctx;
    let nrj = ctx.rs.len();
    let nrk = ctx.rt.len();
    let nru = ctx.ru.len();

    let mut p = TileParams {
        ctx,
        mode,
        iq: (q0 - 1) as usize,
        bi: (i - 1) as usize,
        qp: [0; B4],
        bj: [0; B4],
        qd: [0; B4],
        bk: [0; B4],
        qt: [0; B4],
        bl: [0; B4],
        pj: vec![(0.0, 0.0); B4 * nrj],
        pk: vec![(0.0, 0.0); B4 * nrk],
        pl: vec![(0.0, 0.0); B4 * nru],
        eigenvect,
    };
    let mut tre = vec![0.0f64; K4PAD * B4];
    let mut tim = vec![0.0f64; K4PAD * B4];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let use_avx = is_x86_feature_detected!("avx");

    let mut start = 0usize;
    while start < n {
        let clen = B4.min(n - start);
        for lane in 0..clen {
            let idx = start + lane;
            p.bj[lane] = (*jkl.add(3 * idx) - 1) as usize;
            p.bk[lane] = (*jkl.add(3 * idx + 1) - 1) as usize;
            p.bl[lane] = (*jkl.add(3 * idx + 2) - 1) as usize;
            p.qp[lane] = (*qqq.add(3 * idx) - 1) as usize;
            p.qd[lane] = (*qqq.add(3 * idx + 1) - 1) as usize;
            p.qt[lane] = (*qqq.add(3 * idx + 2) - 1) as usize;
        }
        p.fill_tile_phases(clen, rqp, rqd, rqt, start);

        #[cfg(target_arch = "x86_64")]
        let (vr, vi) = if use_avx2 {
            run_tile_avx2(&p, &mut tre, &mut tim)
        } else if use_avx {
            run_tile_avx(&p, &mut tre, &mut tim)
        } else {
            run_tile_scalar(&p, &mut tre, &mut tim)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (vr, vi) = run_tile_scalar(&p, &mut tre, &mut tim);

        for b in 0..clen {
            let o = 2 * (start + b);
            *out.add(o) = vr[b];
            *out.add(o + 1) = vi[b];
        }
        start += clen;
    }
}
