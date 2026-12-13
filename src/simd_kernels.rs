//! Shared `f64` vector kernels for the floating-point lattice code (sieving,
//! floating-point LLL, enumeration).
//!
//! Every kernel has a portable scalar implementation (used on stable Rust); the
//! reductions additionally have a `core::simd` implementation behind the
//! nightly-only `simd` Cargo feature. Callers use the dispatching functions at
//! the top of this module and never name a back end directly.
//!
//! # Benchmark notes (`simd_bench` below)
//!
//! * The scalar reductions use 8 independent accumulators, which LLVM's SLP
//!   vectorizer turns into packed code on its own; that alone is ~2× (SSE2)
//!   to ~3–6× (AVX-512) faster than a naive `sum += a*b` loop, and `f64x8`
//!   `core::simd` [`dot`]/[`norm2`] merely tie with it. They are kept SIMD
//!   under the feature so that they share their summation order with
//!   [`dot2`], whose fused single pass *does* win (~25% on baseline x86-64,
//!   ~10% with `target-cpu=native`); `f64x4`, two `f64x8` accumulators and
//!   masked tail loads were all measured and were equal or slower.
//! * The element-wise kernels are autovectorized from the plain scalar loop
//!   and a `core::simd` version gave no consistent gain, so they are scalar
//!   under every feature set.
//!
//! # Determinism
//!
//! The *reductions* ([`dot`], [`norm2`], [`dot2`]) sum in a blocked,
//! multi-accumulator order, and that order differs between the scalar and the
//! SIMD back end (and from a naive left-to-right loop). Their results may
//! therefore differ in the last few bits depending on whether `simd` is
//! enabled. Within one build, `dot2(a, b, c) == (dot(a, b), dot(a, c))` and
//! `norm2(a) == dot(a, a)` exactly. The element-wise kernels ([`axpy`],
//! [`add_into`], [`sub_into`]) perform exactly one rounding per element (no
//! fused multiply-add) and are bit-identical everywhere, as is the integer
//! [`xor_popcount`].
//!
//! Callers must not depend on bit-exact reductions: the lattice code uses these
//! kernels only as floating-point heuristics and re-verifies every result
//! exactly with [`Int`](crate::int::Int) arithmetic.
//!
//! All kernels require equal-length slices and panic otherwise.

// The consumers (the lattice sieve and floating-point LLL) live behind other
// features; keep the layer compiled unconditionally so it is tested on its own.
#![allow(dead_code)]

/// `Σ aᵢ·bᵢ`.
#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(feature = "simd")]
    {
        vector::dot(a, b)
    }
    #[cfg(not(feature = "simd"))]
    {
        scalar::dot(a, b)
    }
}

/// `Σ aᵢ²` (squared Euclidean norm).
#[inline]
pub(crate) fn norm2(a: &[f64]) -> f64 {
    #[cfg(feature = "simd")]
    {
        vector::norm2(a)
    }
    #[cfg(not(feature = "simd"))]
    {
        scalar::norm2(a)
    }
}

/// `(a·b, a·c)` in a single pass over `a` — e.g. a sieve testing one vector
/// against two candidates, or a GSO step needing two projections.
#[inline]
pub(crate) fn dot2(a: &[f64], b: &[f64], c: &[f64]) -> (f64, f64) {
    #[cfg(feature = "simd")]
    {
        vector::dot2(a, b, c)
    }
    #[cfg(not(feature = "simd"))]
    {
        scalar::dot2(a, b, c)
    }
}

/// `out[c] ← Σᵢ a[i]·mat[i·C + c]` for `C = out.len()`: the dot products of
/// `a` with `C` vectors at once, whose coordinates must be *interleaved* in
/// `mat` (coordinate-major, `C` consecutive entries per coordinate).
///
/// One pass over `a` serves every `c`, so the kernel reads `a` — the long
/// operand, e.g. a whole sieve database streamed vector by vector — `C` times
/// less often than `C` separate [`dot`] calls, and does `C`
/// multiply-adds per element loaded instead of one. That is what makes a
/// bucketing pass compute-bound rather than bandwidth-bound.
#[inline]
pub(crate) fn dot_many(a: &[f64], mat: &[f64], out: &mut [f64]) {
    assert_eq!(
        a.len().checked_mul(out.len()),
        Some(mat.len()),
        "dot_many: shape mismatch"
    );
    scalar::dot_many(a, mat, out)
}

/// Two eight-center [`dot_many`] calls. Each SIMD lane accumulates a
/// separate center in coordinate order, sharing its loads between both
/// vectors. Both outputs match the scalar kernel bit for bit on finite data.
#[inline]
pub(crate) fn dot_many_pair(a: &[f64], b: &[f64], mat: &[f64]) -> [[f64; 8]; 2] {
    assert_eq!(a.len(), b.len(), "dot_many_pair: length mismatch");
    assert_eq!(
        a.len().checked_mul(8),
        Some(mat.len()),
        "dot_many_pair: shape mismatch"
    );
    #[cfg(feature = "simd")]
    {
        vector::dot_many_pair(a, b, mat)
    }
    #[cfg(not(feature = "simd"))]
    {
        let mut dots = [[0.0; 8]; 2];
        scalar::dot_many(a, mat, &mut dots[0]);
        scalar::dot_many(b, mat, &mut dots[1]);
        dots
    }
}

/// Sieve centers passing the spherical cap test, one bit per center.
#[inline]
pub(crate) fn bucket_mask(dots: [f64; 8], bounds: [f64; 8], norm: f64) -> u8 {
    #[cfg(feature = "simd")]
    {
        vector::bucket_mask(dots, bounds, norm)
    }
    #[cfg(not(feature = "simd"))]
    {
        let mut bits = 0;
        for i in 0..8 {
            bits |= u8::from(dots[i] * dots[i] >= bounds[i] * norm) << i;
        }
        bits
    }
}

/// `y ← y + α·x` (use `-μ` for the size-reduction update `y ← y − μ·x`).
#[inline]
pub(crate) fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    scalar::axpy(y, alpha, x)
}

/// `y ← y + x`.
#[inline]
pub(crate) fn add_into(y: &mut [f64], x: &[f64]) {
    scalar::add_into(y, x)
}

/// `y ← y − x`.
#[inline]
pub(crate) fn sub_into(y: &mut [f64], x: &[f64]) {
    scalar::sub_into(y, x)
}

/// Hamming distance `popcount(a ⊕ b)` of two bit strings packed in `u64`
/// words — the sieve's SimHash pre-filter.
#[inline]
pub(crate) fn xor_popcount(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len(), "xor_popcount: length mismatch");
    // Scalar on purpose: LLVM vectorizes this loop on its own when the target
    // has a vector popcount, and it is already a handful of `popcnt`s for the
    // usual 256–512-bit SimHash.
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// Portable implementations. Reductions use [`ACC`] independent accumulators
/// so that the loop is not serialized on floating-point add latency (LLVM will
/// not reassociate a plain `sum += a*b` loop, so it cannot do this itself).
mod scalar {
    pub(super) const ACC: usize = 8;

    /// Pairwise sum of the accumulators (`ACC` is a power of two).
    #[inline(always)]
    fn fold(mut s: [f64; ACC]) -> f64 {
        let mut w = ACC;
        while w > 1 {
            w /= 2;
            for i in 0..w {
                s[i] += s[i + w];
            }
        }
        s[0]
    }

    /// Interleaved multi-dot. The `C = ACC` case is spelled out so that the
    /// inner loop has a constant trip count and LLVM turns it into one
    /// broadcast plus a fused multiply-add per vector accumulator; the general
    /// case is the same loop with a runtime width.
    #[inline]
    pub(super) fn dot_many(a: &[f64], mat: &[f64], out: &mut [f64]) {
        let c = out.len();
        if c == ACC {
            let mut s = [0.0f64; ACC];
            for (i, &v) in a.iter().enumerate() {
                let row = &mat[i * ACC..i * ACC + ACC];
                for j in 0..ACC {
                    s[j] += v * row[j];
                }
            }
            out.copy_from_slice(&s);
            return;
        }
        out.fill(0.0);
        for (i, &v) in a.iter().enumerate() {
            let row = &mat[i * c..(i + 1) * c];
            for (o, &w) in out.iter_mut().zip(row) {
                *o += v * w;
            }
        }
    }

    #[inline]
    pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len(), "dot: length mismatch");
        let (ca, ta) = a.as_chunks::<ACC>();
        let (cb, tb) = b.as_chunks::<ACC>();
        let mut s = [0.0f64; ACC];
        for (x, y) in ca.iter().zip(cb) {
            for i in 0..ACC {
                s[i] += x[i] * y[i];
            }
        }
        let mut t = fold(s);
        for (x, y) in ta.iter().zip(tb) {
            t += x * y;
        }
        t
    }

    #[inline]
    pub(super) fn norm2(a: &[f64]) -> f64 {
        let (ca, ta) = a.as_chunks::<ACC>();
        let mut s = [0.0f64; ACC];
        for x in ca {
            for i in 0..ACC {
                s[i] += x[i] * x[i];
            }
        }
        let mut t = fold(s);
        for x in ta {
            t += x * x;
        }
        t
    }

    #[inline]
    pub(super) fn dot2(a: &[f64], b: &[f64], c: &[f64]) -> (f64, f64) {
        assert!(
            a.len() == b.len() && a.len() == c.len(),
            "dot2: length mismatch"
        );
        // Two separate passes: an interleaved 2×ACC-accumulator loop defeats
        // LLVM's SLP vectorizer and benchmarks slower than this.
        (dot(a, b), dot(a, c))
    }

    #[inline]
    pub(super) fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
        assert_eq!(y.len(), x.len(), "axpy: length mismatch");
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi += alpha * xi;
        }
    }

    #[inline]
    pub(super) fn add_into(y: &mut [f64], x: &[f64]) {
        assert_eq!(y.len(), x.len(), "add_into: length mismatch");
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi += xi;
        }
    }

    #[inline]
    pub(super) fn sub_into(y: &mut [f64], x: &[f64]) {
        assert_eq!(y.len(), x.len(), "sub_into: length mismatch");
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi -= xi;
        }
    }
}

/// `core::simd` implementations (nightly, `simd` feature).
#[cfg(feature = "simd")]
mod vector {
    use core::simd::Simd;
    use core::simd::num::SimdFloat;

    /// Lane count, chosen by benchmark (see `simd_bench` in the tests below).
    pub(super) const LANES: usize = 8;
    type V = Simd<f64, LANES>;

    #[inline]
    fn horizontal(acc: V, tail: f64) -> f64 {
        acc.reduce_sum() + tail
    }

    #[inline]
    pub(super) fn dot_many_pair(a: &[f64], b: &[f64], mat: &[f64]) -> [[f64; LANES]; 2] {
        let (rows, _) = mat.as_chunks::<LANES>();
        let mut u = V::splat(0.0);
        let mut v = V::splat(0.0);
        for ((&x, &y), row) in a.iter().zip(b).zip(rows) {
            let centers = V::from_array(*row);
            u += V::splat(x) * centers;
            v += V::splat(y) * centers;
        }
        [u.to_array(), v.to_array()]
    }

    #[inline]
    pub(super) fn bucket_mask(dots: [f64; LANES], bounds: [f64; LANES], norm: f64) -> u8 {
        use core::simd::cmp::SimdPartialOrd;
        let d = V::from_array(dots);
        (d * d)
            .simd_ge(V::from_array(bounds) * V::splat(norm))
            .to_bitmask() as u8
    }

    #[inline]
    pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len(), "dot: length mismatch");
        let (ca, ta) = a.as_chunks::<LANES>();
        let (cb, tb) = b.as_chunks::<LANES>();
        let mut acc = V::splat(0.0);
        for (x, y) in ca.iter().zip(cb) {
            acc += V::from_array(*x) * V::from_array(*y);
        }
        let mut t = 0.0;
        for (x, y) in ta.iter().zip(tb) {
            t += x * y;
        }
        horizontal(acc, t)
    }

    #[inline]
    pub(super) fn norm2(a: &[f64]) -> f64 {
        let (ca, ta) = a.as_chunks::<LANES>();
        let mut acc = V::splat(0.0);
        for x in ca {
            let v = V::from_array(*x);
            acc += v * v;
        }
        let mut t = 0.0;
        for x in ta {
            t += x * x;
        }
        horizontal(acc, t)
    }

    #[inline]
    pub(super) fn dot2(a: &[f64], b: &[f64], c: &[f64]) -> (f64, f64) {
        assert!(
            a.len() == b.len() && a.len() == c.len(),
            "dot2: length mismatch"
        );
        let (ca, ta) = a.as_chunks::<LANES>();
        let (cb, tb) = b.as_chunks::<LANES>();
        let (cc, tc) = c.as_chunks::<LANES>();
        let mut s = V::splat(0.0);
        let mut u = V::splat(0.0);
        for ((x, y), z) in ca.iter().zip(cb).zip(cc) {
            let x = V::from_array(*x);
            s += x * V::from_array(*y);
            u += x * V::from_array(*z);
        }
        let mut t = 0.0;
        let mut v = 0.0;
        for ((x, y), z) in ta.iter().zip(tb).zip(tc) {
            t += x * y;
            v += x * z;
        }
        (horizontal(s, t), horizontal(u, v))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    /// Tiny deterministic xorshift PRNG (no dev-dependency on `rand`).
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// Uniform in `[-1, 1)`, scaled by a random power of two in `2^[-8, 8]`
        /// so lengths mix magnitudes like real Gram–Schmidt data.
        fn f64(&mut self) -> f64 {
            let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let e = (self.next_u64() % 17) as i32 - 8;
            (2.0 * u - 1.0) * 2f64.powi(e)
        }
        fn vec(&mut self, n: usize) -> Vec<f64> {
            (0..n).map(|_| self.f64()).collect()
        }
    }

    /// Naive left-to-right reference.
    fn naive_dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    /// `|got − want| ≤ tol · Σ|aᵢ·bᵢ|` — the standard forward error bound for
    /// a reordered sum, with `tol` a small multiple of `n·ε`.
    fn close(got: f64, want: f64, abs_sum: f64, n: usize) -> bool {
        let tol = 2.0 * (n as f64 + 1.0) * f64::EPSILON * abs_sum;
        (got - want).abs() <= tol
    }

    #[test]
    fn reductions_agree_with_reference() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for n in 0..130 {
            for _ in 0..8 {
                let a = rng.vec(n);
                let b = rng.vec(n);
                let c = rng.vec(n);
                let ab_abs: f64 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
                let ac_abs: f64 = a.iter().zip(&c).map(|(x, y)| (x * y).abs()).sum();
                let aa: f64 = a.iter().map(|x| x * x).sum();
                let want_ab = naive_dot(&a, &b);
                let want_ac = naive_dot(&a, &c);

                for got in [dot(&a, &b), scalar::dot(&a, &b)] {
                    assert!(close(got, want_ab, ab_abs, n), "dot n={n}");
                }
                for got in [norm2(&a), scalar::norm2(&a)] {
                    assert!(close(got, aa, aa, n), "norm2 n={n}");
                }
                for (x, y) in [dot2(&a, &b, &c), scalar::dot2(&a, &b, &c)] {
                    assert!(close(x, want_ab, ab_abs, n), "dot2.0 n={n}");
                    assert!(close(y, want_ac, ac_abs, n), "dot2.1 n={n}");
                }
                // dot2 must agree bit-for-bit with dot within one back end.
                assert_eq!(dot2(&a, &b, &c), (dot(&a, &b), dot(&a, &c)));
                assert_eq!(norm2(&a), dot(&a, &a));
            }
        }
    }

    #[test]
    fn interleaved_dots_match_each_column() {
        let mut rng = Rng(0x5eed_b001);
        for n in 0..130 {
            for width in [0, 1, 3, 7, 8, 9, 16] {
                let a = rng.vec(n);
                let mat = rng.vec(n * width);
                let mut out = std::vec![f64::NAN; width];
                dot_many(&a, &mat, &mut out);
                for (j, &got) in out.iter().enumerate() {
                    let column: Vec<f64> = (0..n).map(|i| mat[i * width + j]).collect();
                    let abs = a.iter().zip(&column).map(|(x, y)| (x * y).abs()).sum();
                    assert!(close(got, naive_dot(&a, &column), abs, n));
                }
            }
        }
    }

    #[test]
    fn paired_centers_keep_summation_order_and_filter() {
        let mut rng = Rng(0x5eed_b002);
        for n in 0..130 {
            let (a, b, mat) = (rng.vec(n), rng.vec(n), rng.vec(n * 8));
            let mut expected = [[0.0; 8]; 2];
            scalar::dot_many(&a, &mat, &mut expected[0]);
            scalar::dot_many(&b, &mat, &mut expected[1]);
            let both = dot_many_pair(&a, &b, &mat);
            assert_eq!(both, expected);
            for dots in both {
                let mut bounds = core::array::from_fn(|_| rng.f64().abs());
                bounds[7] = f64::INFINITY; // a short final group of centers
                bounds[3] = dots[3] * dots[3]; // equality must pass
                for norm in [1.0, 1e4, 1e9] {
                    let mask = bucket_mask(dots, bounds, norm);
                    for i in 0..8 {
                        assert_eq!(mask & (1 << i) != 0, dots[i] * dots[i] >= bounds[i] * norm);
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "shape mismatch")]
    fn interleaved_dots_check_shape() {
        dot_many(&[1.0, 2.0], &[0.0; 15], &mut [0.0; 8]);
    }

    #[test]
    fn elementwise_kernels_are_exact() {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        for n in 0..130 {
            let x = rng.vec(n);
            let y0 = rng.vec(n);
            let alpha = rng.f64();

            let mut y = y0.clone();
            axpy(&mut y, alpha, &x);
            let mut ys = y0.clone();
            scalar::axpy(&mut ys, alpha, &x);
            for i in 0..n {
                assert_eq!(y[i].to_bits(), (y0[i] + alpha * x[i]).to_bits());
            }
            assert_eq!(y, ys);

            let mut y = y0.clone();
            add_into(&mut y, &x);
            for i in 0..n {
                assert_eq!(y[i].to_bits(), (y0[i] + x[i]).to_bits());
            }
            let mut y = y0.clone();
            sub_into(&mut y, &x);
            for i in 0..n {
                assert_eq!(y[i].to_bits(), (y0[i] - x[i]).to_bits());
            }
        }
    }

    #[test]
    fn xor_popcount_matches_bitwise() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for n in 0..20 {
            let a: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
            let b: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
            let mut want = 0u32;
            for i in 0..n {
                for bit in 0..64 {
                    want += (((a[i] >> bit) ^ (b[i] >> bit)) & 1) as u32;
                }
            }
            assert_eq!(xor_popcount(&a, &b), want);
        }
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn dot_length_mismatch_panics() {
        dot(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn axpy_length_mismatch_panics() {
        axpy(&mut [1.0, 2.0], 1.0, &[1.0]);
    }

    /// Throughput comparison, ignored by default. Run with
    /// `cargo +nightly test --release --lib --no-default-features --features simd
    ///  simd_bench -- --ignored --nocapture` (optionally with
    /// `RUSTFLAGS="-C target-cpu=native"`); without `simd` only the scalar
    /// columns are meaningful.
    #[test]
    #[ignore]
    fn simd_bench() {
        use core::hint::black_box;
        use std::println;
        use std::time::Instant;

        fn time<F: FnMut()>(mut f: F) -> f64 {
            // Best of 5 runs of a fixed op count; ns per call.
            const OPS: usize = 2_000_000;
            let mut best = f64::INFINITY;
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..OPS {
                    f();
                }
                best = best.min(t.elapsed().as_nanos() as f64 / OPS as f64);
            }
            best
        }

        let mut rng = Rng(42);
        println!(
            "simd feature: {}; ns/call, reductions as [naive |] scalar | dispatched",
            cfg!(feature = "simd")
        );
        for n in [16usize, 40, 64, 100, 128] {
            let a = rng.vec(n);
            let b = rng.vec(n);
            let c = rng.vec(n);
            let mut y = rng.vec(n);
            let mat = rng.vec(n * 8);
            let ms = time(|| {
                let mut out = [[0.0; 8]; 2];
                let m = black_box(&mat);
                dot_many(black_box(&a), m, &mut out[0]);
                dot_many(black_box(&b), m, &mut out[1]);
                black_box(out);
            });
            let md = time(|| {
                black_box(dot_many_pair(black_box(&a), black_box(&b), black_box(&mat)));
            });
            println!("n={n:3}  two vectors × eight centers {ms:6.2} | {md:6.2}");

            let dn = time(|| {
                black_box(naive_dot(black_box(&a), black_box(&b)));
            });
            let ds = time(|| {
                black_box(scalar::dot(black_box(&a), black_box(&b)));
            });
            let dd = time(|| {
                black_box(dot(black_box(&a), black_box(&b)));
            });
            let ns = time(|| {
                black_box(scalar::norm2(black_box(&a)));
            });
            let nd = time(|| {
                black_box(norm2(black_box(&a)));
            });
            let d2s = time(|| {
                black_box(scalar::dot2(black_box(&a), black_box(&b), black_box(&c)));
            });
            let d2d = time(|| {
                black_box(dot2(black_box(&a), black_box(&b), black_box(&c)));
            });
            let ax = time(|| {
                axpy(black_box(&mut y), black_box(1e-9), black_box(&a));
            });
            let su = time(|| {
                sub_into(black_box(&mut y), black_box(&a));
            });
            println!(
                "n={n:3}  dot {dn:6.2} | {ds:6.2} | {dd:6.2}   norm2 {ns:6.2} | {nd:6.2}   \
                 dot2 {d2s:6.2} | {d2d:6.2}   axpy {ax:6.2}   sub_into {su:6.2}"
            );
        }
    }
}
