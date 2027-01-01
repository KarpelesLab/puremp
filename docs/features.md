# Feature flags

The default build includes the calculator and most arithmetic layers.
For a smaller build, disable defaults and select the types you need.
For example, the following dependency enables exact integers and fractions
with `no_std` and an allocator.

```toml
[dependencies]
puremp = { version = "0.3", default-features = false, features = ["rational"] }
```

To check the integer layer alone in a checkout, run
`cargo check --no-default-features --features int`.
Use `--no-default-features` alone for the bare build. Each check mark
indicates a feature enabled by default, including features pulled in
by another layer.

## Cargo features

| Feature | Default | Enables |
|---|:---:|---|
| `std` | ✔ | `std::error::Error` and system I/O (implies `alloc`) |
| `alloc` | ✔ | Heap-backed arbitrary-precision types (required by every layer) |
| `int` | ✔ | `Nat`, `Int`, `ModInt`, `Limits`, `ArithmeticScratch`, `ModContext` and `Thresholds` |
| `rational` | ✔ | `Rational` and `InfRational` (implies `int`) |
| `dyadic` | ✔ | `Dyadic` — exact `n·2⁻ᵏ` binary fractions (implies `int`) |
| `decimal` | ✔ | `Decimal` — exact base-10 floating point (implies `int`) |
| `padic` | ✔ | `Padic` — fixed-precision `p`-adic numbers ℤ_p/ℚ_p (implies `rational`) |
| `complex` | ✔ | `Complex<T>` — generic complex / Gaussian integers |
| `poly` | ✔ | `Poly<T>` — generic univariate polynomials |
| `matrix` | ✔ | `Matrix<T>` — dense matrices with exact linear algebra |
| `sparse` | ✔ | Sparse matrices and univariate polynomials, plus iterative solvers, preconditioners, sparse LU and Cholesky with `float` |
| `multivariate` | ✔ | Sparse multivariate polynomials and Gröbner bases (implies `sparse`) |
| `simplex` | ✔ | Two-phase simplex over the rationals |
| `numerics` | ✔ | Cubic splines, barycentric interpolation, finite differences, tridiagonal solves, fixed and adaptive quadrature, ODEs with dense output and events, BFGS, L-BFGS and constrained optimization. Add `fft` for Chebyshev interpolation, `fft,matrix` for rectangular grid solves or `linalg` for stiff ODEs, Newton systems, trust regions and nonlinear least squares (implies `float`) |
| `integral` | ✔ | Certified quadrature with interval callbacks (implies `interval`) |
| `stats` | ✔ | Descriptive statistics, continuous and discrete distributions, sampling, fitting and confidence intervals (implies `float`) |
| `roots` | ✔ | Numerical polynomial roots and certified real and complex root isolation (implies `poly`, `complex` and `float`) |
| `wire` | ✔ | Portable binary encoding for enabled numeric types (implies `int`) |
| `fft` | ✔ | [Fourier, sine and cosine transforms](fft.md), convolution and correlation. Add `matrix` for 2D transforms or `poly` for polynomial products (implies `complex` and `float`) |
| `linalg` | ✔ | LU, Cholesky, QR, SVD, real Schur form, matrix functions and Fréchet derivatives, verified linear solves, least squares and condition numbers. Add `complex` for general eigenpairs and complex factorizations (implies `matrix` and `float`) |
| `series` | ✔ | [Taylor series, reversion and Padé approximants](series.md) (implies `rational`) |
| `lfunctions` | ✔ | [Euler factors, Dirichlet series, modular forms and L-functions](lfunctions.md) (implies `poly`, `matrix`, `complex` and `float`). Add `interval` for [zero counts and explicit formulas](explicit_formula.md) |
| `symbolic` | ✔ | Exact polynomial expressions (implies `multivariate`) |
| `units` | ✔ | SI dimensions and exact quantities (implies `rational`) |
| `lattice` | ✔ | Exact LLL, certified floating-point LLL, BKZ transforms and statistics, membership, [bounded search](parallel.md#bounded-search), shortest and closest vectors, [reusable closest-vector plans](parallel.md#closest-vector-queries) and sieving (implies `rational`) |
| `interval` | ✔ | `Interval` — outward-rounded arithmetic, adaptive rounding and certified roots (implies `float`) |
| `ball` | ✔ | `Ball` — midpoint–radius (mid-rad) rigorous arithmetic, Arb-style (implies `interval`) |
| `algebraic` | ✔ | `Quadratic` (ℚ(√d)) and general real `Algebraic` numbers |
| `galois` | ✔ | `GaloisField` / `GfElement` — finite field extensions `GF(pᵏ)` (implies `int`) |
| `elliptic` | ✔ | `EllipticCurve` / `Point` over GF(p) and ℚ — group law, Jacobian scalar mult, Schoof point counting (implies `rational`) |
| `numberfield` | ✔ | Algebraic number fields `ℚ(θ)` — embeddings, generated subfields, composita, relative norms and traces, ring of integers, ideals and prime factorization, unit group, regulator and class group (implies `rational`, `poly`, `matrix`, `complex`, `float` and `lattice`) |
| `identify` | ✔ | Inverse symbolic calculator (`identify`, `machin_like`) via PSLQ (implies `lattice` + `float`) |
| `primality` | ✔ | Primality proving with auditable certificates — Pocklington + BLS `n∓1`, and Atkin–Morain **ECPP** for the general case (implies `int` + `poly`) |
| `float` | ✔ | `Float`, `FixedFloat` and [machine learning](machine_learning.md) (implies `rational` and `int`). Add `matrix` for attention and quantized linear layers |
| `dlog` | | Discrete logarithm — BSGS, Pollard rho, Pohlig–Hellman, index calculus in `𝔽_p*` (implies `int`) |
| `gnfs` | | General Number Field Sieve integer factorization (implies `numberfield`) |
| `num-traits` | | Ecosystem numeric traits and primitive conversions for enabled types |
| `rand` | | Lets `rand_core::RngCore` generators drive `Nat` and `Int` random generation |
| `serde` | | Serialization for enabled number types |
| `parallel` | | [Scoped CPU workers](parallel.md) for arithmetic, constants, matrix products, determinants and solves, lattice reduction and vector searches, transforms, derivatives, quadrature, batch statistics and simulation (implies `std` and `int`) |
| `parallel-pool` | | [Reusable worker pools](parallel.md#reusing-workers) for repeated parallel operations (implies `parallel`, adds `rayon-core`) |
| `ffi` | | C and Python bindings for numbers, intervals, matrices, lattice reduction and search, solvers, statistics and signal processing (includes `lattice` and `fft`) |
| `cli` | ✔ | The `puremp` binary (implies `std` and `rational`) |
| `simd` | | **Nightly only.** `core::simd` for the f64 vector kernels used by the lattice code (`cargo +nightly build --features simd`); stable builds use autovectorized scalar kernels. Because of it, `--all-features` needs nightly — on stable, list the features explicitly |

## Exact arithmetic and algebra

Beyond the base types, `Int`/`Rational` provide a number-theory toolkit —
`factorize` (trial division → Pollard rho → Lenstra ECM → quadratic sieve),
`sqrt_mod` (Tonelli–Shanks), `jacobi`/`legendre`, `crt`, `random_prime`,
`factorial`/`binomial`/`fibonacci`, and continued-fraction `approximate` — plus
`ModInt` for modular arithmetic.

- `Poly::factor` factors a rational polynomial into irreducible factors over ℚ
  (Berlekamp–Zassenhaus with **van Hoeij** recombination on the floating-point
  LLL, fed gradually: each round adds whichever columns carry the most
  information per lifted p-adic digit — **power sums** of the modular factors'
  roots, or **CLDs**, coefficients of the logarithmic derivative `f·g'/g`
  bounded from both ends of `f` — provably factor-free lattice directions are
  pruned after each round. Reconstruction raises the Hensel precision by
  candidate degree, verifies factors by exact division and recovers the
  largest factor from the quotient. Highly
  split inputs like `x¹²⁰ − 1` (39 modular factors) stay polynomial-time
  instead of falling back to trial recombination, and products with large
  random coefficients, where power sums would relift far past the Mignotte
  bound, are 7–8× faster (two degree-20 factors with 256-bit coefficients:
  27 ms, from 212 ms).
- `Algebraic` is a real root of a rational polynomial, with exact `+ − × ÷`,
  comparison, and `sqrt` — and `Algebraic::from_float` recovers one *exactly* from
  a floating-point approximation.
- `lattice::lll_reduce` applies exact LLL. Use `lll_reduce_transform` for
  the change of basis. On dependent inputs exact LLL returns the original
  rows and the transform is the identity. The faster `lll_reduce_fp`
  implements Nguyen–Stehlé L², certifies the output and handles dependent
  generators. Use `lll_reduce_fp_transform` to keep the unimodular change
  of basis. For stronger block Korkine–Zolotarev reduction, `bkz_reduce`
  and `bkz_reduce_transform` accept the same generating rows. Use
  `bkz_reduce_with_stats` to count swaps, insertions, nodes and tours.
  [`BkzState`](parallel.md#resuming-bkz) lets you inspect each tour
  and change the block size without starting over.
  `find_integer_relation` recognizes constants such as `a·√2 + b`, and
  `minimal_polynomial` recovers a real algebraic number's defining polynomial.
- `lattice::shortest_vector` finds a shortest nonzero vector.
  `closest_vector` minimizes Euclidean distance to one target and
  `babai_nearest_plane` gives a fast approximation. `lattice_contains` tests
  membership and `lattice_coordinates` recovers integer coefficients.
  [Bounded search](parallel.md#bounded-search) supports cancellation,
  node limits and listing all points within a squared radius.
  [`CvpPlan`](parallel.md#closest-vector-queries) reuses the reduction
  and projection for many targets. The `parallel` feature adds
  [threaded reduction and search](parallel.md#lattice-reduction),
  including ordered batches.
  See [C](../tests/ffi_smoke.c), [Python](../python/README.md#integer-lattices)
  and [WebAssembly](../wasm/README.md#integer-lattices) for binding examples.
- `lattice::sieve_shortest_vector` takes the sieving route instead of
  enumeration (a kernel following *The General Sieve Kernel*, Albrecht et al.
  2019: progressive sieving, BGJ1 bucketing eight centers to a database scan, a
  SimHash pre-filter, dimensions for free, pumps, and pump-and-jump BKZ via
  `sieve_bkz`). It is heuristic — always an exact lattice vector, shortest with
  high probability — and overtakes exact enumeration around rank 45 (2.8× at
  rank 50, 23× at rank 55, >250× at rank 60; rank 80 in 52 s, or 24 s with
  `SieveParams::with_threads(8)`, which buys time only: the answer depends on
  the seed alone). The database is carried through each insertion by an exact
  unimodular rewrite of its coefficients, so a pump keeps the reduction work of
  every dimension it has sieved. `certified_shortest_vector` proves the answer
  by re-enumerating with the sieve's norm as the radius.
- `Poly<T>` and `Matrix<T>` are generic over any `Ring` — including the
  context-carrying `ModInt` (ℤ/nℤ) and `GfElement` (GF(pᵏ)), so polynomials and
  matrices over finite fields and modular integers work, not just over `Int`/`Rational`.
  Over a `Field`, `FieldMatrix` gives `determinant`/`inverse`/`solve`/`rank` by
  Gaussian elimination, `FactorOverField` factors polynomials over a finite
  field (Cantor–Zassenhaus), and `RingMatrix` gives a determinant and
  characteristic polynomial over any commutative ring. Integer and rational
  matrices support exact modular reconstruction. Triangular matrices and
  weighted permutations use their diagonal and cycle factors. Choose
  `charpoly_berkowitz` for the division-free recurrence or
  `characteristic_polynomial` for a `Poly<T>` result with `poly` enabled.
  With `parallel`, `charpoly_parallel` on `Int` and `Rational` matrices
  distributes independent prime images across the thread budget.
  `Matrix::try_new`, `try_get`, and `try_get_mut` provide fallible construction
  and element access. `get` and `set` panic on an out-of-bounds coordinate.

[Documentation index](README.md)
