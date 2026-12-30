# FourPhonon-Rust

`FourPhonon-Rust` is a faster version of [`FourPhonon`](https://github.com/FourPhonon/FourPhonon) (v1.3, upstream commit `5b814b3`), which builds on `ShengBTE` to compute lattice thermal conductivity including four-phonon scattering.

It uses the **same physics, input files and workflow** as the original code (see [`Manual.md`](Manual.md)), but moves the most time-consuming matrix-element calculations to Rust and streamlines the four-phonon loops in Fortran. The original `FourPhonon` and `ShengBTE` authors deserve full credit for the underlying method and code (see below). Licensed under GPL-3.0, the same as the original package.

## What is faster

- **Three-phonon matrix elements** — computed with an optimized Rust kernel.
- **Four-phonon matrix elements** (`++`, `+-`, `--`) — computed with a Rust kernel, evaluated in batches during RTA calculations, and also used in four-phonon sampling.
- **Four-phonon enumeration and scattering loops** — redundant per-process calculations removed and momentum conservation computed directly instead of searched in a full inner loop.
- **Sampling bug fix** — fixed an array out-of-bounds access in the random sampling routines of upstream FourPhonon (which previously read outside the random-number array at the start and end of each batch).

The input and output formats, preprocessing steps and the Boltzmann transport iterative solver are unchanged. GPU builds (`make gpu`) are untouched.

## Performance summary

Measured speedups (relative to the original Fortran code on the same inputs):

| Benchmark | Original | `FourPhonon-Rust` | Speedup |
|---|---:|---:|---:|
| 17³ Si case: 3ph process + matrix-element stage (32 MPI ranks, 4ph sampling `1e5`) | 895 s | **84 s** | **10.7×** |
| 17³ Si case: total wall time | 1080 s | **269 s** | **4.0×** |
| Three-phonon matrix-element kernel (batch mode) | — | — | **~18×** |
| Four-phonon matrix-element kernel (batch mode, Si) | — | — | **~21×** |
| Four-phonon phase-space enumeration (LiCoO2 single-mode `NP_pm` test) | 20.5 s | 4.3 s | **4.7×** |

Accuracy checks against the original Fortran code:

- Three-phonon output files (`BTE.P3*`, `BTE.w_3ph*`, etc.) were **byte-identical** in end-to-end tests.
- Individual matrix elements agree to machine precision (`~1e-14` relative); four-phonon RTA scattering rates and weights (`WP4`) agree to `~1e-15` or better in tests on Si and LiCoO2.
- In the 17³ Si test, thermal conductivity κ changed by about **0.1%**. This comes from four-phonon random sampling: just like the original code, sampling is not given a fixed random seed, so two runs of the original code also differ by roughly 0.1–0.3% in κ.

## Building (CPU)

You need a Rust toolchain (`cargo` / `rustc`, edition 2021) when building `ShengBTE_cpu`. The Rust crate has no external dependencies and needs no network access during compilation.

First set up compiler and MPI paths in `Src/arch.make` just as for the original FourPhonon, then:

```bash
cd Src
make clean
make            # builds ../ShengBTE_cpu (compiles and links the Rust library automatically)
```

The generated binary uses baseline x86-64 instructions and selects AVX / AVX2+FMA at runtime, so it can run on nodes with different CPU generations. To deploy on a compute node without Rust installed, either pre-build `rust/fp3rust/target/release/libfp3rust.a` on a compatible Linux x86-64 machine or use the pure-Fortran fallback below. Do **not** copy a macOS-built `.a` library to a Linux server.

### Pure-Fortran fallback (no Rust required)

All original Fortran matrix elements are preserved. To build without Rust, remove `-DUSE_RUST_VP` from `CPU_FFLAGS` in `Src/arch.make` and remove `rust_vp.o` from `objects_cpu` in `Src/Makefile`, then run `make clean && make`. (The Fortran loop optimizations remain active.)

## Scope and technical details

- Accelerated: three-phonon matrix elements, four-phonon matrix elements, four-phonon phase-space/RTA/sampling loops. The BTE iterative solver (`iterations.f90`), spectrum/velocity/Grüneisen preprocessing and all file formats are unchanged.
- Because of grouping and vectorized summation, floating-point summation order differs slightly from Fortran, so last-digit round-off differences (`~1e-14` level) are expected. Exact `NP_*` phase-space counts and weights were verified to be bit-for-bit identical on tested modes.
- For kernel design, detailed benchmarks, standalone test programs (`rust/test/test_vp.f90`, `rust/test/test_vp4.f90`) and server build troubleshooting, see [`rust/README.md`](rust/README.md).

---

## Original `FourPhonon` README

The following is the original documentation of `FourPhonon`, kept for reference and attribution.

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

- Wu Li [wu.li.phys2011@gmail.com](mailto:wu.li.phys2011@gmail.com); Jesús Carrete Montaña [jcarrete@gmail.com](https://bitbucket.org/sousaw/shengbte/src/d1ecffd7d8c43f1746eae47e8ddf2cf537bdcf01/mailto:jcarrete@gmail.com); Nebil A. Katcho [nebil.katcho@gmail.com](mailto:nebil.katcho@gmail.com); Natalio Mingo [natalio.mingo@cea.fr](https://bitbucket.org/sousaw/shengbte/src/d1ecffd7d8c43f1746eae47e8ddf2cf537bdcf01/mailto:natalio.mingo@cea.fr)

**References:** W. Li *et al.*, Comput Phys Commun **185**, 1747 (2014). Please refer to the ShengBTE [website](http://www.shengbte.org/how-to-cite).

## Other acknowledgement

The iterative solver implemented is based/inspired by [M. Omini and A. Sparavigna, Phys B Condens Matter **212**, 101 (1995)] and [G. Fugallo *et al.*, Phys. Rev. B **88**, 045430 (2012)]. The TDEP interface is based on its source code, referring to its original paper [O. Hellman *et al.*, Phys. Rev. B **87**, 104111 (2013)].

We thank the following scholars for their comments and help during the development of this tool:

- Prof. Jesús Carrete; Prof. Te-Huan Liu

Contributions from third-party are welcomed! (Submit new branch request/pull request)

We acknowledge the [NSF CSSI Elements](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2311848&HistoricalAwards=false) program for its support (award # 2311848).
