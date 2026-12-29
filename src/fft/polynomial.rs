//! Polynomial multiplication by numerical or modular Fourier transforms.

use super::{C, Error, Float, Int, Nearest, Result, Vec, padded_length, rounded, vec};
use crate::Poly;

impl Poly<Float> {
    /// Multiplies two real polynomials with [`super::convolve_real`] at the
    /// given output precision. Computes the constant and leading terms directly
    /// to preserve the degree even across a large dynamic range.
    ///
    /// Other coefficients can have small absolute roundoff errors even
    /// at exact zeros. Input restrictions and errors are those of
    /// [`super::convolve_real`]. Enable both `fft` and `poly`.
    pub fn mul_fft(&self, rhs: &Self, precision: u64) -> Result<Self> {
        self.fft_product::<false>(rhs, precision)
    }

    /// Parallel [`Self::mul_fft`] with the same endpoint corrections.
    #[cfg(feature = "parallel")]
    pub fn mul_fft_parallel(&self, rhs: &Self, precision: u64) -> Result<Self> {
        self.fft_product::<true>(rhs, precision)
    }

    fn fft_product<const PAR: bool>(&self, rhs: &Self, precision: u64) -> Result<Self> {
        let (a, b) = (self.coeffs(), rhs.coeffs());
        let mut c = super::real_product::<PAR>(a, b, precision)?;
        if !c.is_empty() {
            c[0] = a[0].checked_mul(&b[0], precision, Nearest)?;
            *c.last_mut().unwrap() =
                a.last()
                    .unwrap()
                    .checked_mul(b.last().unwrap(), precision, Nearest)?;
        }
        Ok(Self::new(c))
    }
}

impl Poly<C> {
    /// Multiplies complex polynomials by a zero-padded FFT. The constant
    /// and leading terms are computed directly with guard bits. Interior
    /// coefficients near zero may have large relative errors. Input
    /// restrictions and errors are those of [`super::convolve`]. Enable both
    /// `fft` and `poly`.
    pub fn mul_fft(&self, rhs: &Self, precision: u64) -> Result<Self> {
        self.fft_product::<false>(rhs, precision)
    }

    /// Parallel [`Self::mul_fft`] with the same endpoint corrections.
    #[cfg(feature = "parallel")]
    pub fn mul_fft_parallel(&self, rhs: &Self, precision: u64) -> Result<Self> {
        self.fft_product::<true>(rhs, precision)
    }

    fn fft_product<const PAR: bool>(&self, rhs: &Self, precision: u64) -> Result<Self> {
        let (a, b) = (self.coeffs(), rhs.coeffs());
        let mut c = super::convolution::<PAR>(a, b, precision)?;
        if !c.is_empty() {
            let mul = |x: &C, y: &C| {
                let w = precision + 16;
                rounded(&rounded(x, w).mul(&rounded(y, w)), precision)
            };
            c[0] = mul(&a[0], &b[0]);
            *c.last_mut().unwrap() = mul(a.last().unwrap(), b.last().unwrap());
        }
        Ok(Self::new(c))
    }
}

// Primes below 2^32 allow all modular products to fit a u64.
fn pow(mut base: u64, mut e: u64, p: u64) -> u64 {
    let mut x = 1;
    while e != 0 {
        if e & 1 == 1 {
            x = x * base % p;
        }
        e >>= 1;
        base = base * base % p;
    }
    x
}

// For p = k * 2^s + 1, s >= 16, a^((p-1)/2) = -1 mod p proves
// primality. Every prime divisor q must satisfy 2^s | q-1, hence q > √p.
// This also gives a primitive n-th root for each power of two n | 2^s.
// A short witness list can skip primes but cannot accept a composite.
fn primes(n: usize) -> impl Iterator<Item = (u64, u64)> {
    let s = n.ilog2().max(16);
    (1..=(u64::from(u32::MAX) >> s)).rev().filter_map(move |k| {
        let p = (k << s) + 1;
        for a in [3, 5, 7, 11, 13, 17] {
            let test = pow(a, (p - 1) / 2, p);
            if test == p - 1 {
                return Some((p, pow(a, (p - 1) / n as u64, p)));
            }
            if test != 1 {
                break;
            }
        }
        None
    })
}

// Carry one reciprocal throughout a transform and its CRT pass.
// Odd primes below 2^32 allow exact 64-bit products of residues.
#[derive(Clone, Copy)]
struct Modulus {
    p: u64,
    reciprocal: u64,
    radix: u64,
}

impl Modulus {
    fn new(p: u64) -> Self {
        // p is odd, so floor((2^64 - 1) / p) also equals floor(2^64 / p).
        let reciprocal = u64::MAX / p;
        let radix = 0u64.wrapping_sub(p * reciprocal);
        Self {
            p,
            reciprocal,
            radix,
        }
    }

    #[inline]
    fn reduce(self, x: u64) -> u64 {
        // The reciprocal truncation costs less than one in the
        // quotient, hence at most one subtraction is needed.
        let q = ((u128::from(x) * u128::from(self.reciprocal)) >> 64) as u64;
        let r = x - q * self.p;
        if r >= self.p { r - self.p } else { r }
    }

    fn residue(self, x: &Int) -> u64 {
        let mut limbs = x.limbs().iter().rev();
        let Some(&high) = limbs.next() else { return 0 };
        let mut abs = self.reduce(high);
        for &digit in limbs {
            // (p-1)² + (p-1) fits in u64.
            abs = self.reduce(abs * self.radix + self.reduce(digit));
        }
        if x.is_negative() && abs != 0 {
            self.p - abs
        } else {
            abs
        }
    }
}

fn transform(x: &mut [u64], root: u64, modulus: Modulus) {
    let p = modulus.p;
    let n = x.len();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - n.ilog2());
        if i < j {
            x.swap(i, j);
        }
    }
    for stage in 1..=n.ilog2() {
        let len = 1 << stage;
        let step = pow(root, (n / len) as u64, p);
        for chunk in x.chunks_exact_mut(len) {
            let (lo, hi) = chunk.split_at_mut(len / 2);
            let mut omega = 1;
            for (a, b) in lo.iter_mut().zip(hi) {
                let v = modulus.reduce(*b * omega);
                let (sum, diff) = (*a + v, *a + p - v);
                *a = if sum >= p { sum - p } else { sum };
                *b = if diff >= p { diff - p } else { diff };
                omega = modulus.reduce(omega * step);
            }
        }
    }
}

// Prepare one CRT update in prime order. Individual output coefficients
// can then be reconstructed independently, including across a whole batch.
fn crt_update(
    m: &mut Int,
    (modulus, x): (Modulus, Vec<u64>),
) -> impl Fn(usize, &mut [Int]) + use<> {
    let p = modulus.p;
    let scale = pow(x.len() as u64, p - 2, p);
    let inverse = pow(modulus.residue(m), p - 2, p);
    let previous = core::mem::replace(m, m.mul_u64(p));
    move |start, out| {
        for (c, &r) in out.iter_mut().zip(&x[start..]) {
            // c + m*t = r/n (mod p); c remains canonical mod m*p.
            let diff = modulus.reduce(modulus.reduce(r * scale) + p - modulus.residue(c));
            c.addmul(&previous, &Int::from_u64(modulus.reduce(diff * inverse)));
        }
    }
}

impl Poly<Int> {
    /// Exact multiplication by radix-two number-theoretic transforms and
    /// Chinese remaindering, with no floating-point conversions.
    ///
    /// Uses enough distinct proven primes to recover the signed coefficients
    /// uniquely. For very large coefficients or transform lengths without
    /// enough suitable primes, falls back to [`Self::mul_kronecker`].
    /// Returns [`Error::Overflow`] for unrepresentable transform sizes.
    /// Requires `fft` and `poly`.
    ///
    /// ```
    /// use puremp::{Int, Poly};
    /// let a = Poly::new([2,-3,1].map(Int::from).to_vec());
    /// assert_eq!(a.mul_fft(&a)?, a.mul(&a));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn mul_fft(&self, rhs: &Self) -> Result<Self> {
        self.fft_product::<false>(rhs)
    }

    /// Evaluate modular transforms and reconstruct coefficient blocks
    /// in parallel. Within each block, apply the CRT updates
    /// in prime order, with at most eight outstanding residue vectors.
    #[cfg(feature = "parallel")]
    pub fn mul_fft_parallel(&self, rhs: &Self) -> Result<Self> {
        self.fft_product::<true>(rhs)
    }

    fn fft_product<const PAR: bool>(&self, rhs: &Self) -> Result<Self> {
        let (a, b) = (self.coeffs(), rhs.coeffs());
        if a.is_empty() || b.is_empty() {
            return Ok(Self::zero());
        }
        let len = a.len().checked_add(b.len() - 1).ok_or(Error::Overflow)?;
        let n = padded_length(len)?;
        if n == 1 {
            return Ok(Self::new(vec![a[0].mul(&b[0])]));
        }
        let bits = |v: &[Int]| u64::from(v.iter().map(Int::bit_len).max().unwrap());
        // Every coefficient has |c| < min(m,n) * 2^(bits(a)+bits(b)).
        let bound = bits(a)
            + bits(b)
            + u64::from(usize::BITS - (a.len().min(b.len()) - 1).leading_zeros())
            + 1;
        if bound > 2048 {
            return Ok(self.mul_kronecker(rhs));
        }
        let mut out = vec![Int::ZERO; len];
        let mut m = Int::ONE;
        let compute = |&(p, root): &(u64, u64)| {
            let modulus = Modulus::new(p);
            let forward = |a: &[Int]| {
                let mut values = Vec::with_capacity(n);
                values.extend(a.iter().map(|v| modulus.residue(v)));
                values.resize(n, 0);
                transform(&mut values, root, modulus);
                values
            };
            let mut x = forward(a);
            if core::ptr::eq(a, b) {
                for v in &mut x {
                    *v = modulus.reduce(*v * *v);
                }
            } else {
                for (x, y) in x.iter_mut().zip(forward(b)) {
                    *x = modulus.reduce(*x * y);
                }
            }
            transform(&mut x, pow(root, p - 2, p), modulus);
            (modulus, x)
        };
        let mut moduli = primes(n);
        #[cfg(feature = "parallel")]
        let batch = if PAR && n >= 512 {
            crate::parallel::threads().min(8)
        } else {
            1
        };
        while u64::from(m.bit_len()) <= bound {
            #[cfg(feature = "parallel")]
            if batch > 1 {
                // Bound both scratch and wasted work on the last batch.
                let mut entries = Vec::with_capacity(batch);
                let mut next = m.clone();
                for _ in 0..batch {
                    let Some(prime) = moduli.next() else {
                        return Ok(self.mul_kronecker(rhs));
                    };
                    entries.push(prime);
                    next.mul_assign_u64(prime.0);
                    if u64::from(next.bit_len()) > bound {
                        break;
                    }
                }
                let updates = crate::parallel::map(&entries, compute)
                    .into_iter()
                    .map(|result| crt_update(&mut m, result))
                    .collect::<Vec<_>>();
                let workers = crate::parallel::workers(len, 4096usize.div_ceil(updates.len()));
                let size = len.div_ceil(workers);
                crate::parallel::for_each_chunk_mut(&mut out, size, |i, chunk| {
                    for update in &updates {
                        update(i * size, chunk);
                    }
                });
                continue;
            }
            let Some(prime) = moduli.next() else {
                return Ok(self.mul_kronecker(rhs));
            };
            crt_update(&mut m, compute(&prime))(0, &mut out);
        }
        let half = m.div_2k_trunc(1);
        for c in &mut out {
            if *c > half {
                *c = c.sub(&m);
            }
        }
        Ok(Self::new(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_reduces_full_words_and_signed_coefficients() {
        for (p, _) in primes(4096).take(12) {
            let m = Modulus::new(p);
            for digit in [0, 1, p - 1, p, p + 1, p * p, u64::MAX] {
                assert_eq!(m.reduce(digit), digit % p);
                let x = Int::from_u64(digit).mul_2k(138).add_u64(digit);
                let rem = x
                    .limbs()
                    .iter()
                    .rev()
                    .fold(0u128, |a, &v| ((a << 64) | u128::from(v)) % u128::from(p))
                    as u64;
                assert_eq!(m.residue(&x), rem);
                assert_eq!(m.residue(&x.neg()), (p - rem) % p);
            }
        }
    }

    #[test]
    fn square_and_distinct_inputs_across_crt_batches() {
        let x = Poly::new(
            (0..1401)
                .map(|i| Int::from(i - 755).mul_2k((i % 223) as u64))
                .collect(),
        );
        let reference = x.mul(&x);
        assert_eq!(x.mul_fft(&x).unwrap(), reference);
        assert_eq!(x.mul_fft(&x.clone()).unwrap(), reference);
        #[cfg(feature = "parallel")]
        for n in [2, 4, 8] {
            assert_eq!(
                crate::parallel::with_threads(n, || x.mul_fft_parallel(&x)).unwrap(),
                reference
            );
        }
    }
}
