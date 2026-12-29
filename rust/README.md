# Rust acceleration of the three-phonon matrix elements (Vp_plus / Vp_minus)

This directory contains the Rust implementation of the hottest kernel of
`FourPhonon` (this fork, `FourPhonon-Rust`): the three-phonon scattering
matrix elements `Vp_plus` and `Vp_minus` (originally `Src/processes.f90`),
together with the batch interface used by `Ind_plus` / `Ind_minus`.

## Why this kernel

In the reference run (`result_1/output`, 32 MPI ranks, 1082.5 s total) the
`Ind_driver` stage (process list + matrix elements) takes ~898 s, i.e. 83% of
the wall time.  The original kernel recomputes, for every allowed process and
every one of the `Ntri = 34094` third-order IFC triplets:

* two `sin`/`cos` phase factors (`phexp`),
* the mass factor `1/sqrt(m_i m_j m_k)`,
* a 27-term complex contraction of `Phi` with three eigenvector components.

For the Si test case this is ~5.8e6 processes x 34094 triplets x 27 complex
multiply-adds.

## What the Rust kernel does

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
| `fp3rust/Cargo.toml`, `fp3rust/src/lib.rs` | Rust crate (staticlib + cdylib) |
| `../Src/rust_vp.f90` | Fortran `iso_c_binding` wrapper and context handle |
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
