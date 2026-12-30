# `FourPhonon-Rust`: a Rust-accelerated fork of `FourPhonon`

`FourPhonon-Rust` is a modified version of the original
[`FourPhonon`](https://github.com/FourPhonon/FourPhonon) package (upstream
`main`, commit `5b814b3`, v1.3).  It keeps the physics, input/output formats
and workflow of `FourPhonon`, and accelerates the three-phonon matrix-element
kernels (`Vp_plus` / `Vp_minus`) and the four-phonon matrix-element kernels
(`Vp_pp` / `Vp_pm` / `Vp_mm`) with Rust through `iso_c_binding`, together with
exact-loop optimizations of the four-phonon enumeration, RTA and iterative
routines and a fix for an out-of-bounds random-array access in the sampling
routines.  All credit for the original `FourPhonon` and `ShengBTE` codes
belongs to their authors (see below).  This fork is distributed under the same
GPL-3.0 license as the original package.

## What has been improved

### 1. Rust kernels for the three-phonon matrix elements

Profiling the reference calculation (32 MPI ranks, 1082 s total) shows that
the `Ind_driver` stage — enumerating allowed three-phonon processes and
evaluating `Vp_plus` / `Vp_minus` — takes about 898 s, i.e. **83% of the wall
time**.  The original Fortran kernel recomputes, for every allowed process
and every one of the `Ntri` third-order IFC triplets, two `sin`/`cos` phase
factors, the mass factor and a 27-term complex contraction.

The new Rust kernel (`rust/fp3rust`) changes this in three ways:

1. **Pre-aggregation (`fp3_init`)** — the third-order IFC triplets are grouped
   by `(R_j, R_k, atom triple)` and their `Phi` blocks are summed (with the
   mass factor absorbed) into one 27-component real tensor `S` per group.
   Only the distinct lattice vectors are kept, and phase products are
   deduplicated over the `(R_j, R_k)` pairs actually used.  The number of
   `sin`/`cos` evaluations per process drops from `2*Ntri` to `N_Rj + N_Rk`
   (e.g. 68,188 → 282 for the 17³ Si case with `Ntri = 34094`).
2. **Batch kernel (`fp3_vp_batch`)** — evaluates up to 16 processes at once,
   reusing each `S` block across the batch, with a `[group][component][batch]`
   memory layout and AVX2+FMA / AVX runtime dispatch (portable scalar fallback
   for other CPUs).  `Ind_plus` / `Ind_minus` collect the allowed processes of
   a mode and call the batch kernel once per mode.
3. **Single-process kernels (`fp3_vp_plus` / `fp3_vp_minus`)** — used by the
   RTA routines and as a fallback path, keeping the same aggregation and
   phase caching.

### 2. Build-system integration and safe fallback

* New `Src/rust_vp.f90` (`iso_c_binding` wrapper and context handle).
* `Src/processes.f90`: Rust paths for `Vp_plus`, `Vp_minus`, `Ind_plus` and
  `Ind_minus` are guarded by `#ifdef USE_RUST_VP`; the original Fortran
  implementation is preserved verbatim in the `#else` branch.
* `Src/ShengBTE.f90`: builds the Rust context once after `read3fc`.
* `Src/Makefile` / `Src/arch.make`: `cargo build --release` is invoked as part
  of `make`, `libfp3rust.a` is linked into `ShengBTE_cpu`, and `-DUSE_RUST_VP`
  is enabled in `CPU_FFLAGS`.  The Rust crate has no external dependencies and
  needs no network access; it is compiled for the baseline x86-64 target and
  dispatches AVX/AVX2+FMA at runtime, so one binary runs on heterogeneous
  nodes.  The GPU build (`make gpu`) is untouched.
* Removing `-DUSE_RUST_VP` restores the pure-Fortran build at any time.
* A `.gitignore` was added for build artifacts (`Src/*.o`, `Src/*.mod`,
  `ShengBTE_cpu`, `ShengBTE_gpu`, `rust/fp3rust/target/`).

### 3. Verification and performance

Kernel-level validation (`rust/test/test_vp.f90`, real
`FORCE_CONSTANTS_3RD`, original Fortran kernel as reference):

| Check | Result |
|---|---|
| `Vp_plus` max relative error | ~1e-14 |
| `Vp_minus` max relative error | ~1e-14 |
| Batch vs single-process max absolute difference | ~1e-14 |
| Single-process kernel speedup | 5–9× |
| Batch kernel speedup | 18–18.4× |

End-to-end comparison on the 17³ Si case (`ngrid = 17`, `num_sample_process_4ph = 1e5`,
32 MPI ranks, same inputs):

| Quantity | Original | `FourPhonon-Rust` | Difference |
|---|---:|---:|---:|
| 3ph process + matrix-element stage | 895.2 s | **83.8 s** | **10.7× faster** |
| 4ph sampling stage | 11.2 s | 11.1 s | unchanged |
| Iterative solver + output | 26.1 s | 26.0 s | unchanged |
| Total wall time | 1080.0 s | **268.8 s** | **4.0× faster** |
| κ_RTA (300 K) | 111.6554 | 111.7797 | +0.11% |
| κ_CONV (300 K) | 115.4062 | 115.5385 | +0.12% |

All three-phonon output files (`BTE.P3*`, `BTE.w_3ph*`, `BTE.omega`,
`BTE.v`, `BTE.w_isotropic`, `T300K/BTE.kappa_sg`, ...) are **byte-identical**
between the two runs.  The small difference in κ comes exclusively from the
Monte-Carlo sampling of four-phonon processes, whose unseeded `random_seed()`
gives run-to-run fluctuations of ~0.1–0.3% in κ (the same order as between
two independent runs of the original code).  The `Example-Si-sampling` case
(32³ grid) shows the same behavior: `BTE.P3` byte-identical, κ_CONV differs
by 0.031%.  Detailed validation notes are in [`rust/README.md`](rust/README.md).  A
complete output directory of the `Example-Si-sampling` case produced with
this build is included in `Example-Si-sampling/rust-output/` as a reference.

### 4. Four-phonon acceleration (`Vp_pp` / `Vp_pm` / `Vp_mm` and loops)

1. **Rust four-phonon matrix elements (`rust/fp3rust/src/vp4.rs`)**
   * `fp4_init` deduplicates the lattice vectors `R_s`, `R_t`, `R_u` and groups
     the fourth-order IFC blocks by atom quadruple `g` (`natoms^4` groups),
     absorbing `1/sqrt(m_i m_j m_k m_l)` into pre-summed 81-component real
     tensors (padded to 84 for SIMD).  For `Example-Si` (`Ntri_4fc = 1522`,
     `natoms = 2`) there are only **13** distinct lattice vectors along each
     axis, so each process evaluates `3 x 13 = 39` phases (`sin/cos`) instead of
     `3 x 1522 = 4566`.
   * `fp4_vp` evaluates a single process (`~10x` faster than Fortran).
     `fp4_vp_batch` evaluates up to 16 processes at once, building the complex
     outer product `a (x) b (x) c (x) d` once per atom quadruple and reusing it
     in L1 cache across all combos of that group, with AVX2+FMA, AVX and scalar
     fallback dispatched at runtime.
   * Fortran wrapper functions `rust_vp4` / `rust_vp4_batch` live in
     `Src/rust_vp.f90`.  `Vp_pp` / `Vp_pm` / `Vp_mm` call `rust_vp4` under
     `#ifdef USE_RUST_VP` (original Fortran kept under `#else`), which also
     accelerates `RTA_*_sample`.  `ShengBTE.f90` builds the context via
     `rust_vp4_init` right after `read4fc`.
   * Kernel benchmark (`rust/test/test_vp4.f90`, `Example-Si` `FORCE_CONSTANTS_4TH`
     with `Ntri_4fc = 1522`, Xeon E5-2697 v2 **AVX only, no FMA**):

     | Check | Result |
     |---|---|
     | Single `fp4_vp` vs Fortran max abs error (`pp`/`pm`/`mm`) | `3.8e-15` / `2.2e-15` / `2.2e-15` |
     | Single `fp4_vp` time | `~90–96 us` per process (vs `~0.92–0.94 ms` Fortran, `~10x`) |
     | Batch `fp4_vp_batch` time | `~42–45 us` per process (**`~21–22x`** vs Fortran) |
     | Batch vs single max abs difference | `~1.5e-15` (including partial batches) |

2. **Exact-loop optimizations in `Src/processes.f90`** (active in both Fortran
   and Rust builds unless noted):
   * `Ind_plusplus` / `Ind_plusminus` / `Ind_minusminus` previously looped over
     all `ss = 1..nptk` (an `O(nptk^3)` search with three `matmul` per `(ii,jj,ss)`
     before testing momentum conservation).  Momentum conservation fixes `ss`
     uniquely, so it is now computed directly (`O(nptk^2)`), **producing the
     exact same output arrays in the exact same element order**.  This mainly
     affects `four_phonon_iteration = .true.` and 4ph matrix building.
   * `NP_plusplus` / `NP_plusminus` / `NP_minusminus` (exact phase-space
     enumeration): `sigma` depends only on `(k,l)` (never on `j`), so it is now
     computed once per `(ii,jj)` pair instead of inside the `j` loop, with
     branch conditions and energies hoisted.  Loop order and summation order
     are unchanged: tested modes gave **bit-identical `N` and `P`** (`dN = 0`,
     `P` difference `0.0`) with a **`2.6–3.7x` single-core speedup**.
   * `RTA_plusplus` / `RTA_plusminus` / `RTA_minusminus` and `Ind_*`:
     Cartesian q vectors (`rq_all`) and Bose-Einstein occupations (`fbe_all`)
     are precomputed once per call instead of `matmul`/`exp` in the inner
     loops; matrix elements `Vp` are skipped whenever `WP4 == 0` (including the
     `omega <= 1.25` low-frequency cutoff), which contributes exactly `0` to
     `Gamma`.  In `RTA_*` under `USE_RUST_VP`, nonzero-`WP4` processes are
     buffered (`1024` per batch) and evaluated with `rust_vp4_batch`; `Gamma`
     and `WP4` are still summed in discovery order.  In small-grid end-to-end
     comparisons against original Fortran `Ind_*`/`RTA_*`, `Ind` process
     indices and all `WP4` matched exactly and `Gamma` agreed to `~1e-15`.
     On the full `16^3` Si grid (`nptk = 4096`, real spectrum, eigenvectors and
     `FORCE_CONSTANTS_4TH`, tested with a narrow `scalebroad = 0.0004` so the
     original Fortran reference finishes in minutes), all 12 `(mode, channel)`
     pairs had **`WP4` relative difference `0.0`** and **`Gamma` relative
     difference `0` to `7e-15`** (several bit-identical).
   * Bug fix in all six `*_sample` routines (`NP_*_sample`, `RTA_*_sample`):
     the original loop `iter = 0; do while (iter <= num_sample)` ran `N+1`
     times and read `rand_matrix(-4:0)` on the first iteration and
     `rand_matrix(5N+1:5N+5)` past the end on the last.  It now starts at
     `iter = 1` (`1..N`, indices `1..5N`).  Verified with gfortran
     `-fcheck=bounds`: the original aborts with `Index '-4' ... below lower
     bound of 1`; the fixed code runs cleanly.  This removes garbage draws
     from Monte-Carlo averages (small statistical changes only).

### 5. Important note on `Example-Si` (full 4ph enumeration)

`Example-Si/input/CONTROL` uses a `16 x 16 x 16` grid with `four_phonon=.true.`
and default `num_sample_process_4ph* = -1` (**no sampling**).  The exact number
of energy-conserving four-phonon processes per irreducible mode is in the tens
of millions (e.g. `+-` alone is about `6.5e7`–`7.7e7` processes per mode), giving
`Ntotal_plusplus = 6.15e9`, `Ntotal_plusminus = 6.74e10`,
`Ntotal_minusminus = 2.49e9` — about **7.62e10 allowed 4ph processes in total**.
Evaluating `7.62e10` four-phonon matrix elements (~0.93 ms each in the original
Fortran kernel) costs about `7.1e7` core-seconds, i.e. **~820 core-days**
(~26 days wall time on 32 cores before counting scan and `exp` overhead), which
is why an unmodified run appears to
stall at `Start calculating 4ph processes on CPU, RTA solver` even after 3ph
acceleration.  This is intrinsic to full enumeration on `16^3`–`32^3` grids,
not a remaining small hotspot.

* The default `CONTROL` and physics settings are left unchanged in this repo.
* With the Rust 4ph batch kernel (`~21x` faster on the AVX-only test CPU, and
  expected faster on AVX2+FMA CPUs) and the loop optimizations above, exact
  full-enumeration RTA becomes much faster, but still requires a substantial
  multi-core budget on `Example-Si`.
* For routine `Example-Si` / `32^3` calculations, use FourPhonon's built-in
  sampling (as in `Example-Si-sampling`, with `four_phonon_iteration=.false.`):

  ```fortran
  &parameters
      T=300
      scalebroad=1
      num_sample_process_4ph_phase_space = 100000
      num_sample_process_4ph = 100000
  &end
  ```

  Sampling RTA uses `Vp_pp`/`Vp_pm`/`Vp_mm` (now Rust-backed under
  `USE_RUST_VP`) and the precomputed Cartesian vectors, so it also gets faster.

### 6. Scope and limitations

* Accelerated: 3ph `Vp_plus`/`Vp_minus` (single + batch) and 4ph
  `Vp_pp`/`Vp_pm`/`Vp_mm` (single + batch), 4ph enumeration/RTA/Ind loops and
  sampling indexing.  The BTE iterative solver (`iterations.f90`),
  preprocessing (spectrum, velocities, isotopes, Grüneisen) and file formats
  are unchanged.
* Floating-point summation order changes slightly where aggregation or
  parallel batching is used; individual matrix elements agree to ~1e-13
  relative (absolute differences at the `1e-15` level for Si).  The optimized
  exact `NP_*` loops preserve `N` and `P` bit-for-bit on tested modes.
* Four-phonon sampling uses unseeded `random_seed()` as in upstream code:
  results are statistically reproducible only.  Fixing the `iter` off-by-one
  changes random-stream consumption relative to buggy upstream runs.

### 7. Build and tests

A Rust toolchain (`cargo` / `rustc`, edition 2021) must be available when
building `ShengBTE_cpu`.  The crate has no external dependencies.

```bash
cd Src
make clean
make            # builds ../ShengBTE_cpu (including the Rust static library)
```

Standalone four-phonon matrix-element kernel check and benchmark (from `Src/`):

```bash
gfortran -O2 -ffree-line-length-none -c rust_vp.f90 -J /tmp -o /tmp/rust_vp.o
gfortran -O2 -ffree-line-length-none ../rust/test/test_vp4.f90 /tmp/rust_vp.o \
    ../rust/fp3rust/target/release/libfp3rust.a -lpthread -ldl -lm -o /tmp/test_vp4
/tmp/test_vp4 ../../Example-Si/input/FORCE_CONSTANTS_4TH
```

If `cargo` is not available on the build host, either pre-build
`rust/fp3rust/target/release/libfp3rust.a` on a compatible Linux x86-64
machine (then touch it so its timestamp is newer than `src/lib.rs`), or
remove `-DUSE_RUST_VP` from `Src/arch.make` and `rust_vp.o` from
`objects_cpu` in `Src/Makefile` to fall back to the pure-Fortran build.  See
`rust/README.md` for server deployment notes and troubleshooting (e.g.
`archive has no index` errors caused by a macOS-built `.a`).

---

## Original `FourPhonon` README

The following is the original documentation of `FourPhonon`, kept for
reference and attribution.

`FourPhonon` is a Boltzmann transport equation and phonon scattering solver, which incorporates four-phonon scattering formalism developed by [Ruan group](https://engineering.purdue.edu/NANOENERGY/) (Dr. Tianli Feng and Dr. Xiulin Ruan). This program, based on `ShengBTE` platform, can compute four-phonon scattering rates in crystals, give exact solution of linearized phonon BTE and the resulted thermal conductivity. More details can be found in our [paper](https://doi.org/10.1016/j.cpc.2021.108179) and [manual](https://github.com/FourPhonon/FourPhonon/blob/main/Manual.md). This software is distributed under GPL-3.0 license.

## How to download and compile the original `FourPhonon`

`FourPhonon` is built within `ShengBTE` and has its standalone development. The codes are hosted at GitHub, and you can download the latest distribution from this repository: https://github.com/FourPhonon or

```bash
git clone https://github.com/FourPhonon/FourPhonon.git
```

The compilation of `FourPhonon` is the same as the previous `ShengBTE`: after setting proper paths in `arch.make`, one can then run `make cpu` (or simply `make`) in the `Src` subdirectory to build the CPU executable `ShengBTE_cpu`, or `make gpu` to build the GPU executable `ShengBTE_gpu`. Both appear in the root directory of this distribution. See the [manual](https://github.com/FourPhonon/FourPhonon/blob/main/Manual.md) for compiler settings.

## Authors, features and references for `FourPhonon`:


  | Version | Feature | Key Contributors | Reference |
  |---------|---------|------------------|-----------|
  | v1.0 | FourPhonon original software package | Zherui Han, Xiaolong Yang, Wu Li, Tianli Feng, Xiulin Ruan | [Han et al., CPC **270**, 108179 (2022)](https://doi.org/10.1016/j.cpc.2021.108179)<br>[Feng & Ruan, PRB **93**, 045202 (2016)](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.93.045202)<br>[Feng et al., PRB **96**, 161201 (2017)](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.96.161201) |
  | v1.1 | Sampling acceleration methods | Ziqi Guo, Zherui Han, Guang Lin, Xiulin Ruan | [Guo et al., npj Comput. Mater. **10**, 31 (2023)](https://www.nature.com/articles/s41524-023-01020-9)<br>[Guo et al., npj Comput. Mater. **10**, 31 (2024)](https://www.nature.com/articles/s41524-024-01215-8) |
  | v1.2 | Iterative solver, TDEP force constants | Zherui Han, Abdulaziz Alkandari, Wenjiang Zhou, Xiulin Ruan |  |
  | v1.3 | GPU acceleration | Ziqi Guo, Xiulin Ruan, Guang Lin | [Guo et al., Cell Rep. Phys. Sci. **7**, 103491 (2026)](https://www.cell.com/cell-reports-physical-science/fulltext/S2666-3864(26)00397-8) |
  | v1.3 | MPI+OpenMP hybrid scheme | Ziqi Guo, Zherui Han, Xiulin Ruan |  |


  ## All Contributors

  - **Zherui Han** - [zrhan@purdue.edu](mailto:zrhan@purdue.edu)
  - **Ziqi Guo** - [gziqi@purdue.edu](mailto:gziqi@purdue.edu)
  - **Xiaolong Yang** - [xiaolongyang1990@gmail.com](mailto:xiaolongyang1990@gmail.com)
  - **Wu Li** - [wu.li.phys2011@gmail.com](mailto:wu.li.phys2011@gmail.com)
  - **Tianli Feng** - [Tianli.Feng2011@gmail.com](mailto:Tianli.Feng2011@gmail.com)
  - **Wenjiang Zhou** - [wjzhou@stu.pku.edu.cn](mailto:wjzhou@stu.pku.edu.cn)
  - **Abdulaziz Alkandari** - [aalkanda@purdue.edu](mailto:aalkanda@purdue.edu)
  - **Guang Lin** - [guanglin@purdue.edu](mailto:guanglin@purdue.edu)
  - **Xiulin Ruan** - [ruan@purdue.edu](mailto:ruan@purdue.edu)

## The original authors of `ShengBTE` and references:

- Wu Li [wu.li.phys2011@gmail.com](mailto:wu.li.phys2011@gmail.com); Jesús Carrete Montaña [jcarrete@gmail.com](https://bitbucket.org/sousaw/shengbte/src/d1ecffd7d8c43f1746eae47e8ddf2cf537bdcf01/mailto:jcarrete@gmail.com); Nebil A. Katcho [nebil.katcho@gmail.com](https://bitbucket.org/sousaw/shengbte/src/d1ecffd7d8c43f1746eae47e8ddf2cf537bdcf01/mailto:nebil.katcho@gmail.com); Natalio Mingo [natalio.mingo@cea.fr](https://bitbucket.org/sousaw/shengbte/src/d1ecffd7d8c43f1746eae47e8ddf2cf537bdcf01/mailto:natalio.mingo@cea.fr)

**References:** W. Li *et al.*, Comput Phys Commun **185**, 1747 (2014). Please refer to the ShengBTE [website](http://www.shengbte.org/how-to-cite).

## Other acknowledgement

The iterative solver implemented is based/inspired by [M. Omini and A. Sparavigna, Phys B Condens Matter **212**, 101 (1995)] and [G. Fugallo *et al.*, Phys. Rev. B **88**, 045430 (2012)]. The TDEP interface is based on its source code, referring to its original paper [O. Hellman *et al.*, Phys. Rev. B **87**, 104111 (2013)].

We thank the following scholars for their comments and help during the development of this tool:

- Prof. Jesús Carrete; Prof. Te-Huan Liu

Contributions from third-party are welcomed! (Submit new branch request/pull request)

We acknowledge the [NSF CSSI Elements](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2311848&HistoricalAwards=false) program for its support (award # 2311848).
