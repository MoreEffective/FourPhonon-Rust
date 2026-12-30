# Rust acceleration of three- and four-phonon matrix elements

This directory contains the Rust implementation of the three-phonon
(`Vp_plus` / `Vp_minus`) and four-phonon (`Vp_pp` / `Vp_pm` / `Vp_mm`) matrix
elements used by `FourPhonon-Rust` (`Src/processes.f90`), together with the
batch interfaces.  Four-phonon kernels live in `fp3rust/src/vp4.rs` and use
their own context `vp4_ctx` in `Src/rust_vp.f90` (initialized via
`rust_vp4_init` after `read4fc` in `Src/ShengBTE.f90`).

## Four-phonon kernels (`fp4_*`)

* `fp4_init`: deduplicates `R_s`, `R_t`, `R_u` (13 distinct vectors each for
  `Example-Si`, vs `Ntri_4fc = 1522` triplets), groups IFC blocks by atom
  quadruple `g` (`natoms^4` groups) and pre-multiplies `Phi` by the mass factor.
  Only `n_rs + n_rt + n_ru` (`39` for Si) phases per process are evaluated
  instead of `3*Ntri_4fc` (`4566`).
* `fp4_vp(ctx, mode, i, j, k, l, q0, qp, qd, qt, rqp, rqd, rqt, eig, out)`:
  single process (`mode` = 0 for `pp`, 1 for `pm`, 2 for `mm`).
* `fp4_vp_batch(ctx, n, mode, i, q0, jkl, qqq, rqp, rqd, rqt, eig, out)`:
  batch kernel for processes sharing incoming branch `i` and q-point `q0`
  (`jkl` = 3n `(j,k,l)`, `qqq` = 3n `(qp,qd,qt)`, `out` = 2n `[re,im]`).
  Internally tiles by 16 processes, builds outer products per atom quadruple
  once per tile and reuses them across all combos of that group with AVX2+FMA,
  AVX or scalar dispatch.

Kernel results on `Example-Si` (`FORCE_CONSTANTS_4TH`, Xeon E5-2697 v2 with AVX
only, no FMA; self-contained `rust/test/test_vp4.f90`):

```
Ntri_4fc = 1522
mode= 0: max abs err 3.78e-15, Fortran 923 us -> Rust single 91 us, batch 42 us (21.9x)
mode= 1: max abs err 2.24e-15, Fortran 926 us -> Rust single 96 us, batch 45 us (20.6x)
mode= 2: max abs err 2.22e-15, Fortran 941 us -> Rust single 92 us, batch 43 us (22.1x)
batch vs single max abs diff ~ 1.5e-15 (including partial batch n=17)
```

To rebuild/run `test_vp4`:

```bash
cd Src
gfortran -O2 -ffree-line-length-none -c rust_vp.f90 -J /tmp -o /tmp/rust_vp.o
gfortran -O2 -ffree-line-length-none ../rust/test/test_vp4.f90 /tmp/rust_vp.o \
    ../rust/fp3rust/target/release/libfp3rust.a -lpthread -ldl -lm -o /tmp/test_vp4
/tmp/test_vp4 ../../Example-Si/input/FORCE_CONSTANTS_4TH
```

Note: `Example-Si` default `CONTROL` uses exact (non-sampled) 4ph enumeration,
which produces ~7.62e10 allowed processes (~24 CPU-days per core-scale node in
the original Fortran `Vp` kernel even after 3ph acceleration; much less with
Rust 4ph batch, but still a heavy multi-core job).  For routine runs on such
grids, use FourPhonon's built-in sampling (`four_phonon_iteration = .false.`,
`num_sample_process_4ph_phase_space = 100000`, `num_sample_process_4ph = 100000`).
Avoid `four_phonon_iteration = .true.` when allowed 4ph process counts reach
~1e9 per channel: storing the `Indof*` and `Gamma` arrays costs ~30 GB per MPI
process per `1e9` processes in each channel.

On `Example-LiCoO2` (`Ntri_4fc = 4636`, 12 bands, 10³ grid, `scalebroad = 0.01`),
the original Fortran `Vp_pm` takes ~2.73 ms per process versus ~0.16 ms for
Rust batch (`~16.8x` on the AVX-only test CPU), and ~0.30 ms for Rust single
`fp4_vp` (`~9x`).  End-to-end on one `+-` RTA mode (`N_plusminus = 276,338`),
original Fortran took `781.5 s` and the optimized Rust-batched `RTA_plusminus`
took `47.8 s` (`16.35x`), with `Gamma` relative difference `2.7e-16` and `WP4`
difference `0`.  `NP_plusminus` on another mode dropped from `20.5 s` to `4.3 s`
(`4.74x`) with bit-identical `N` and `P`.

---

## Three-phonon kernels (`Vp_plus` / `Vp_minus`)

### Why this kernel

In the reference run (`result_1/output`, 32 MPI ranks, 1082.5 s total) the
`Ind_driver` stage (process list + matrix elements) takes ~898 s, i.e. 83% of
the wall time.  The original kernel recomputes, for every allowed process and
every one of the `Ntri = 34094` third-order IFC triplets:

* two `sin`/`cos` phase factors (`phexp`),
* the mass factor `1/sqrt(m_i m_j m_k)`,
* a 27-term complex contraction of `Phi` with three eigenvector components.

For the Si test case this is ~5.8e6 processes x 34094 triplets x 27 complex
multiply-adds.

### What the Rust kernel does

1. **Pre-aggregation (`fp3_init`)** - the triplets are grouped by
   `(R_j, R_k, atom triple)` and their `Phi` blocks are summed (including the
   mass factor) into one 27-component real tensor `S` per group.  Only the
   distinct lattice vectors (`141` for R_j and `141` for R_k in this run)
   are kept, and the phase products are deduplicated over the `(R_j, R_k)`
   pairs actually used.  `sin/cos` are therefore evaluated `2 x 141` times per
   process instead of `2 x 34094` times.
2. **Per-process kernel (`fp3_vp_plus` / `fp3_vp_minus`)** - builds the eight
   27-component complex outer products `a x b x c` (one per atom triple) and
   contracts them with `S`.  This is the fallback path used by the RTA
   routines (`RTA_plus`, `RTA_minus`).
3. **Batch kernel (`fp3_vp_batch`)** - processes up to 16 scattering processes
   at once.  The `S` block is read once per batch and reused for all 16
   processes; the per-process tensors are stored in `[atom-triple][component][batch]`
   layout and the inner loop is vectorized with AVX2+FMA (runtime dispatch)
   or AVX (fallback), with a portable scalar fallback for other CPUs.
   `Ind_plus` / `Ind_minus` now collect the allowed processes of a mode and
   call this batch kernel once per mode.

Floating-point summation order changes slightly (grouping/vectorization);
the kernel agrees with the original Fortran to ~1e-13 relative, which is far
below the 0.1% Monte-Carlo noise of the four-phonon sampling.

## Files

| File | Role |
|---|---|
| `fp3rust/Cargo.toml`, `fp3rust/src/lib.rs` | Rust crate (staticlib + cdylib), 3ph kernels |
| `fp3rust/src/vp4.rs` | Rust 4ph `Vp_pp` / `Vp_pm` / `Vp_mm` single and batch kernels |
| `test/test_vp4.f90` | Standalone 4ph validation and benchmark harness |
| `../Src/rust_vp.f90` | Fortran `iso_c_binding` wrapper and 3ph/4ph context handles |
| `../Src/processes.f90` | `Vp_plus/Vp_minus` and `Ind_plus/Ind_minus` patched under `#ifdef USE_RUST_VP`; original code kept under `#else` |
| `../Src/ShengBTE.f90` | calls `rust_vp_init` after `read3fc` |
| `../Src/arch.make`, `../Src/Makefile` | `-DUSE_RUST_VP`, Rust library build/link rules |
| `test/test_vp.f90` | standalone validation + benchmark harness |

## Building on the server (Intel MPI + MKL)

Requirements: a Rust toolchain (`cargo`/`rustc`, edition 2021) on the compute
node or a compatible build host.

```bash
cd Src
make clean
make            # builds ../ShengBTE_cpu, including the Rust static library
```

The crate has no external dependencies, so `cargo build --release` needs no
network access.  The Makefile builds it with the baseline x86-64 target and
the AVX/AVX2+FMA paths are selected at runtime (`is_x86_feature_detected!`),
so the same binary can run on heterogeneous compute nodes.  Do **not** add
`-C target-cpu=native` unless build and compute nodes are guaranteed to be the
same CPU model.

`arch.make` already contains `-DUSE_RUST_VP` in `CPU_FFLAGS` and
`../rust/fp3rust/target/release/libfp3rust.a` in `LIBS`.  If the linker
complains about missing symbols on an older glibc, add `-ldl` to `LIBS`.

If the linker reports `libfp3rust.a: archive has no index` or `archive, but
has no symbols`, first make sure the archive was rebuilt on Linux (a `.a`
built on macOS cannot be linked by GNU/Intel ld):

```bash
cd rust/fp3rust
rm -rf target
cargo build --release
file target/release/libfp3rust.a      # must be an "ar archive" (ELF), not Mach-O
ranlib target/release/libfp3rust.a    # only needed if the index is missing
cd ../../Src && make clean && make
```

If Intel IPO still refuses the archive, link the shared library instead
(`libfp3rust.so` is already produced by the crate): replace the static archive
in `LIBS` with `-L../rust/fp3rust/target/release -lfp3rust
-Wl,-rpath,'$$ORIGIN/../rust/fp3rust/target/release'`.

To fall back to the pure Fortran kernel, remove `-DUSE_RUST_VP` from
`CPU_FFLAGS` (and remove `rust_vp.o` from `objects_cpu` if cargo is not
available).

## Local validation (gfortran 13, Xeon E5-2697 v2, single thread)

The harness reads the real `FORCE_CONSTANTS_3RD` from `result_1`, rebuilds the
lattice vectors exactly as `read3fc`, generates deterministic pseudo-random
eigenvectors and processes, and compares against the original Fortran code:

```
Ntri = 34094
Rust context: combos, nrj, nrk = 34094 141 141
Vp_plus  max abs/rel err: 2.15E-14 6.56E-14
Vp_minus max abs/rel err: 2.29E-14 1.39E-13
Benchmark Vp_plus over 3000 processes
  Fortran reference: 18.69 s   (6.2 ms/process)
  Rust kernel:        2.05 s   (0.68 ms/process, 9.1x)
  Rust batch:         1.01 s   (0.34 ms/process, 18.4x)
  batch/single max abs diff: 4.4E-14
```

Note: this laptop CPU (Ivy Bridge) has AVX but no AVX2/FMA, so the batch
benchmark exercises the AVX fallback.  On the server with AVX2+FMA the batch
kernel should be at least as fast; the kernel is memory-bound (7.4 MB `Phi`
per process in the single-process path), which is why the batch interface is
important when all MPI ranks share the same `Phi`.

Rebuild/run the harness with:

```bash
cd rust/test
gfortran -O2 -cpp -c ../../Src/rust_vp.f90 -J . -o rust_vp.o
gfortran -O2 -c test_vp.f90 -J . -I. -o test_vp.o
gfortran -O2 test_vp.o rust_vp.o ../fp3rust/target/release/libfp3rust.a \
    -o test_vp -lpthread -ldl -lm
./test_vp ../../Example-Si/input/FORCE_CONSTANTS_3RD
```

## Measured impact (32 MPI ranks, 17^3 Si case)

In the reference run the 3ph process/matrix-element stage dropped from 895.2 s
to 83.8 s (10.7x) and the total wall time from 1080.0 s to 268.8 s (4.0x).
All three-phonon outputs (`BTE.P3*`, `BTE.w_3ph*`, ...) were byte-identical;
kappa_CONV changed by 0.12% due to four-phonon Monte-Carlo noise.  The
four-phonon sampling stage and its statistical noise are unchanged.  On the
server, validate by comparing `BTE.w_3ph`, `BTE.P3` and
`T300K/BTE.kappa_scalar` with a reference run (expect relative differences at
the 1e-10 level or better).
