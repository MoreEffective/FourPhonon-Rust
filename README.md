# `FourPhonon-Rust`: a Rust-accelerated fork of `FourPhonon`

`FourPhonon-Rust` is a modified version of the original
[`FourPhonon`](https://github.com/FourPhonon/FourPhonon) package (upstream
`main`, commit `5b814b3`, v1.3).  It keeps the complete physics, input/output
formats and workflow of `FourPhonon` unchanged, and replaces only the
computationally dominant three-phonon matrix-element kernels (`Vp_plus` /
`Vp_minus`) with an optimized Rust implementation that is called from the
Fortran code through `iso_c_binding`.  All credit for the original
`FourPhonon` and `ShengBTE` codes belongs to their authors (see below).  This
fork is distributed under the same GPL-3.0 license as the original package.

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

### 4. Scope and limitations

* Only the three-phonon matrix elements are accelerated.  Four-phonon
  scattering, the iterative solver, preprocessing (spectrum, velocities,
  isotopes, Grüneisen) and all file formats are unchanged.
* Floating-point summation order differs slightly because of aggregation and
  vectorization; individual matrix elements agree to ~1e-13 relative.
* No fixed random seed was added: four-phonon sampling remains statistically
  reproducible only, exactly as in the original code.

### 5. Requirements and build

A Rust toolchain (`cargo` / `rustc`, edition 2021) must be available when
building `ShengBTE_cpu`.  The crate has no external dependencies.

```bash
cd Src
make clean
make            # builds ../ShengBTE_cpu (including the Rust static library)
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
