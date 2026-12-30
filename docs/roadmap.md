# Roadmap

These are ideas for future work. Their order reflects interest, and no
release is scheduled for them. The project uses published algorithms
to maintain its [clean-room design](design.md). Brent and Zimmermann’s
*Modern Computer Arithmetic* is a starting point for many of these topics.
Drafts are freely available.

## Performance

- **Deeper multi-prime argument reduction** — certified `exp` and `ln` can
  use precomputed prime logarithms through 32,768 bits. Measure whether
  more primes and a higher-precision search for a reducing combination
  improve performance beyond this range. Johansson, arXiv:2207.02501.

- **Sieve throughput** — the reduction pass buckets BGJ1-style (eight centers
  per database scan), pre-filters pairs with a SimHash and threads its bucket
  search, which puts the crossover against enumeration at rank ≈ 45. BDGL
  multi-level bucketing and triple sieving are what move it to the ranks the
  paper reaches; after the center batching the scan is compute-bound, and the
  read-only search is the only part BDGL has to replace.
  Becker–Ducas–Gama–Laarhoven, SODA 2016; Herold–Kirshanova–Laarhoven, PKC 2018.
- **Dimensions for free** — `f` is capped at `d/8`, well under Ducas's
  `d·ln(4/3)/ln(d/2πe)`, because lifted vectors start missing `λ1` beyond that;
  better saturation would let the cap rise. The pump's down phase is also still
  off by default: carrying the database through insertions (now exact) did not
  make it pay — a reduced database keeps yielding reductions, so the stall test
  no longer cuts the re-sieves short. Ducas, EUROCRYPT 2018.
- **BKZ 2.0** — `bkz_reduce` enumerates each block exhaustively; extreme
  pruning, in-block preprocessing and Gram–Schmidt-slope early abort would make
  block sizes past ~30 practical. Chen–Nguyen, ASIACRYPT 2011; Gama–Nguyen–Regev,
  EUROCRYPT 2010.

## Additional capabilities

- **GNFS at scale** — the general number-field sieve is implemented end-to-end
  (`Int::factor_gnfs`, correct to ~19 digits) but not yet tuned to surpass SIQS:
  it uses plain base-`m` polynomial selection and line sieving. Kleinjung-style
  selection, lattice sieving, and large-prime relations are the path from a
  correct pipeline to the ~100+ digit range SIQS can't reach.
- **Index calculus at scale** — `dlog::IndexCalculus` finds relations by
  rational reconstruction and trial division, which is practical to ~100-bit
  `p` (about 5 s at 96 bits). Sieving (the linear sieve or the Gaussian-integer
  method of Coppersmith–Odlyzko–Schroeppel), and later NFS-DL reusing the GNFS
  pipeline, would carry it to cryptographic sizes. Subgroups with `q² | p − 1`
  are also not handled yet.
- **SEA at cryptographic sizes** — the Elkies improvement to Schoof is implemented
  (exact point counting to ~64-bit `p` with a modular-polynomial table for
  `ℓ ≤ 31`). The Atkin match-and-sort step and a larger `Φ_ℓ` table would extend
  it to full cryptographic sizes. Atkin; Blake–Seroussi–Smart ch. VII.
- **Wider ECPP** — the Atkin–Morain prover uses 62 discriminants with
  precomputed Hilbert class polynomials of degree up to six. Computing
  more polynomials at runtime or adding APR-CL could reduce the number
  of primes reported as `Unproven`.
- **Number fields beyond quadratics** — the class group / regulator have a
  rigorous analytic certificate for quadratic fields; a general-degree `hR`
  certificate and a faster relation engine (sieving / NUCOMP) would extend
  Buchmann's method, and general `r ≥ 2` fundamental units remain.

[Documentation index](README.md)
