//! Explicit workspaces and target-specific arithmetic tuning.
//!
//! Run `cargo run --release --example tune -- --calibrate results` on
//! the deployment CPU to generate a candidate profile and paired timings.
//! The example checks both algorithms before measuring speed. A
//! [`Thresholds`] value applies only to the calls made through it, so a
//! benchmark never changes process-wide state.

use alloc::vec::Vec;

use crate::Nat;
use crate::mont::Mont;
use crate::nat::Wide;

/// Reusable workspace for [`Nat`] products, squares, division, GCD and square roots.
///
/// Keep the workspace and output values alive across calls. Schoolbook,
/// Karatsuba and Toom products, Knuth and Burnikel–Ziegler division, Lehmer
/// reduction and square roots through 4096 input limbs reuse their buffers.
/// NTT products, Newton division, Half-GCD and larger roots still manage
/// their own allocations. A workspace contains no references to its operands.
///
/// Use [`Self::rem_into`] when only the remainder is needed. Use
/// [`Self::div_exact_into`] only if divisibility is known in advance.
/// [`Self::isqrt_rem_into`] produces a floor square root and the remaining
/// difference in one pass.
///
/// ```
/// use puremp::{Nat, performance::ArithmeticScratch};
/// let mut scratch = ArithmeticScratch::new();
/// let (mut out, mut q, mut r) = (Nat::zero(), Nat::zero(), Nat::zero());
/// let n = Nat::one().shl(2048).add(&Nat::one());
/// scratch.square_into(&mut out, &n);
/// scratch.div_rem_into(&mut q, &mut r, &out, &n).unwrap();
/// assert_eq!(q, n);
/// assert!(r.is_zero());
/// scratch.gcd_into(&mut r, &out, &n);
/// scratch.isqrt_into(&mut q, &out);
/// assert_eq!(q, r);
/// ```
#[derive(Default)]
pub struct ArithmeticScratch {
    pub(crate) limbs: Vec<u64>,
}

impl ArithmeticScratch {
    /// Start with an empty workspace. Storage grows on demand.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of 64-bit scratch limbs reserved, excluding the output values.
    pub fn capacity(&self) -> usize {
        self.limbs.capacity()
    }

    /// Release all scratch storage.
    pub fn release(&mut self) {
        self.limbs = Vec::new();
    }
}

/// Crossover sizes in 64-bit limbs for the first level of each operation.
/// Recursive calls use the compiled defaults. These knobs have no effect
/// on the NTT or Newton paths for very large operands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Thresholds {
    /// Shorter operand length for Toom-3 multiplication instead of Karatsuba.
    /// Clamped to 64 through 280. Squaring has independent thresholds.
    pub toom3: usize,
    /// Minimum divisor and quotient lengths for Burnikel–Ziegler division.
    /// At least 96 limbs.
    pub burnikel_ziegler: usize,
    /// Minimum length of the smaller operand for Half-GCD. At least 3 limbs.
    pub half_gcd: usize,
}

impl Thresholds {
    /// Conservative cross-platform starting point for local calibration.
    pub const PORTABLE: Self = Self {
        toom3: 96,
        burnikel_ziegler: 256,
        half_gcd: 2400,
    };

    /// Target profile used by [`Nat::mul`], [`Nat::div_rem`] and [`Nat::gcd`].
    // Three runs of the paired tune example on an x86-64 Ryzen Threadripper
    // 9970X selected these crossovers. The in-place BZ kernel ran 1.13× as
    // fast as Knuth at 96 limbs and Half-GCD 1.04× as fast at 1280 limbs.
    pub const DEFAULT: Self = if cfg!(target_arch = "x86_64") {
        Self {
            toom3: 96,
            burnikel_ziegler: 96,
            half_gcd: 1280,
        }
    } else if cfg!(target_arch = "aarch64") {
        // Native ARM64 Linux calibration, nine paired inputs per size.
        // See docs/calibration.md for the raw timing source.
        Self {
            toom3: 192,
            burnikel_ziegler: 96,
            half_gcd: 1792,
        }
    } else {
        Self::PORTABLE
    };

    /// Multiply using this profile.
    pub fn mul(self, a: &Nat, b: &Nat) -> Nat {
        a.mul_tuned(b, self.toom3.clamp(64, 280))
    }

    /// Divide using this profile. Returns `None` for a zero divisor.
    pub fn div_rem(self, a: &Nat, b: &Nat) -> Option<(Nat, Nat)> {
        a.div_rem_tuned(b, self.burnikel_ziegler.max(96))
    }

    /// Find the greatest common divisor using this profile.
    pub fn gcd(self, a: &Nat, b: &Nat) -> Nat {
        a.gcd_tuned(b, self.half_gcd.max(3))
    }
}

impl Default for Thresholds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Cached, variable-time modular arithmetic for a fixed nonzero modulus.
///
/// Word-sized moduli use native wide products. Moderate odd moduli use
/// Montgomery conversion. Even and wide moduli share product and division
/// buffers, with powers of two using a mask. Inputs and results are
/// ordinary integers in all cases.
///
/// Keep this context and output values alive across calls to
/// [`Self::reduce_into`], [`Self::mul_into`], [`Self::square_into`] and
/// [`Self::pow_into`] to reuse storage. Oversized inputs may still need
/// temporary allocations for Newton division or NTT products.
///
/// ```
/// use puremp::{Nat, performance::ModContext};
/// let m = Nat::from_u64(17);
/// let mut ctx = ModContext::new(&m);
/// let a = Nat::from_u64(5);
/// assert_eq!(ctx.pow(&a, &Nat::from_u64(3)), Nat::from_u64(6));
/// assert_eq!(ctx.square(&a), Nat::from_u64(8));
/// let mut out = Nat::zero();
/// ctx.mul_into(&mut out, &a, &Nat::from_u64(7));
/// assert_eq!(out, Nat::one());
/// ctx.pow_into(&mut out, &a, &Nat::from_u64(4));
/// assert_eq!(out, Nat::from_u64(13));
/// ```
pub struct ModContext<'a> {
    modulus: &'a Nat,
    backend: Reduction<'a>,
    // Ordinary residues bypass these buffers. Oversized inputs can
    // be reduced repeatedly without rebuilding division workspaces.
    scratch: ArithmeticScratch,
    inputs: [Nat; 2],
}

enum Reduction<'a> {
    Word(u64),
    Wide { kernel: Wide, work: Vec<u64> },
    Montgomery(MontPower<'a>),
}

impl<'a> ModContext<'a> {
    /// Build a context. Panics if `modulus` is zero.
    pub fn new(modulus: &'a Nat) -> Self {
        Self::checked_new(modulus).expect("ModContext: zero modulus")
    }

    /// Build a context, returning `None` for a zero modulus.
    pub fn checked_new(modulus: &'a Nat) -> Option<Self> {
        let backend = match modulus.to_u64() {
            Some(0) => return None,
            Some(m) => Reduction::Word(m),
            // On x86-64 the product and recursive reduction win by
            // 160 limbs for both sparse and dense exponents.
            None if modulus.is_even() || modulus.as_limbs().len() >= 160 => Reduction::Wide {
                kernel: Wide::new(modulus),
                work: Vec::new(),
            },
            None => Reduction::Montgomery(MontPower::new(modulus)),
        };
        Some(Self {
            modulus,
            backend,
            scratch: ArithmeticScratch::new(),
            inputs: [Nat::zero(), Nat::zero()],
        })
    }

    /// The modulus shared by all operations on this context.
    pub fn modulus(&self) -> &'a Nat {
        self.modulus
    }

    /// Return `x mod m` for an arbitrary input.
    pub fn reduce(&self, x: &Nat) -> Nat {
        if x < self.modulus {
            return x.clone();
        }
        if let Reduction::Word(m) = self.backend {
            return Nat::from_u64(x.rem_small(m));
        }
        x.remainder_large(self.modulus)
    }

    /// Write `x mod m` into `out`, reusing the output and division workspace.
    pub fn reduce_into(&mut self, out: &mut Nat, x: &Nat) {
        self.scratch
            .rem_into(out, x, self.modulus)
            .expect("nonzero modulus");
    }

    /// Return `a · b mod m`.
    pub fn mul(&mut self, a: &Nat, b: &Nat) -> Nat {
        if let Reduction::Word(m) = self.backend {
            return Nat::from_u64(word_mul(a, b, m));
        }
        let mut out = Nat::zero();
        self.mul_into(&mut out, a, b);
        out
    }

    /// Return `a² mod m`.
    pub fn square(&mut self, a: &Nat) -> Nat {
        self.mul(a, a)
    }

    /// Write `a² mod m` into `out`, reusing its storage.
    pub fn square_into(&mut self, out: &mut Nat, a: &Nat) {
        self.mul_into(out, a, a);
    }

    /// Write `a · b mod m` into `out`, reusing its storage.
    /// Inputs may be larger than the modulus.
    pub fn mul_into(&mut self, out: &mut Nat, a: &Nat, b: &Nat) {
        let same = core::ptr::eq(a, b);
        if let Reduction::Word(m) = self.backend {
            out.assign_u128(word_mul(a, b, m) as u128);
            return;
        }
        let n = self.modulus.as_limbs().len();
        // Montgomery conversion costs two products for an isolated
        // multiplication. At 12 limbs ordinary multiplication followed
        // by division is faster on x86-64. Powers still amortize the
        // conversion over all their squares and multiplies.
        const DIRECT_PRODUCT: usize = 12;
        // With R = β^n, the wide kernel needs a·b < m·R. Montgomery
        // first forms a·R mod m, so both inputs can be below R for a
        // general product. Its square kernel still needs a < m.
        let full = match &self.backend {
            Reduction::Montgomery(_) => !same || n >= DIRECT_PRODUCT,
            Reduction::Wide { kernel, .. } => kernel.is_power_of_two(),
            Reduction::Word(_) => unreachable!(),
        };
        let [left, right] = &mut self.inputs;
        let a = prepared(a, self.modulus, full, &mut self.scratch, left);
        let b = (!same).then(|| prepared(b, self.modulus, true, &mut self.scratch, right));
        match &mut self.backend {
            Reduction::Wide { kernel, work } => {
                work.resize(2 * n, 0);
                let (x, y) = work.split_at_mut(n);
                pad(a, x);
                let y = b.map(|b| {
                    pad(b, y);
                    &*y
                });
                out.write_limbs(n, |out| kernel.product(out, x, y));
            }
            Reduction::Montgomery(ws) if n >= DIRECT_PRODUCT => {
                // No power table is live, so reuse its allocation for
                // the ordinary product, including for oversized inputs.
                let mut product = Nat::from_limb_vec(core::mem::take(&mut ws.work));
                self.scratch.mul_into(&mut product, a, b.unwrap_or(a));
                self.scratch
                    .rem_into(out, &product, self.modulus)
                    .expect("nonzero modulus");
                ws.work = product.into_limbs();
            }
            Reduction::Montgomery(ws) => out.write_limbs(n, |out| ws.mul(out, a, b)),
            Reduction::Word(_) => unreachable!(),
        }
    }

    /// Return `base^exp mod m`. A zero exponent gives `1 mod m`.
    pub fn pow(&mut self, base: &Nat, exp: &Nat) -> Nat {
        let mut out = Nat::zero();
        self.pow_into(&mut out, base, exp);
        out
    }

    /// Write `base^exp mod m` into `out`. Reuse this context to retain
    /// the odd-power table allocation across changes of base and exponent.
    /// A zero exponent gives `1 mod m`.
    pub fn pow_into(&mut self, out: &mut Nat, base: &Nat, exp: &Nat) {
        if self.modulus.is_one() {
            out.assign_u128(0);
            return;
        }
        match exp.to_u64() {
            Some(0) => {
                out.assign_u128(1);
                return;
            }
            Some(1) => return self.reduce_into(out, base),
            Some(2) => return self.square_into(out, base),
            _ => {}
        }
        if base.is_zero() || base.is_one() {
            out.assign_u128(u128::from(base.is_one()));
            return;
        }
        let n = self.modulus.as_limbs().len();
        match &mut self.backend {
            Reduction::Word(m) => {
                let m = *m as u128;
                let b = base.rem_small(m as u64) as u128;
                let mut acc = b;
                for i in (0..exp.bit_len() - 1).rev() {
                    acc = acc * acc % m;
                    if exp.bit(i) {
                        acc = acc * b % m;
                    }
                }
                out.assign_u128(acc);
            }
            Reduction::Wide { kernel, work } => {
                if kernel.is_power_of_two()
                    && base.is_even()
                    && exp.to_u64().is_none_or(|e| {
                        base.trailing_zeros().saturating_mul(e) >= self.modulus.bit_len() - 1
                    })
                {
                    out.assign_u128(0);
                    return;
                }
                let base = prepared(
                    base,
                    self.modulus,
                    kernel.is_power_of_two(),
                    &mut self.scratch,
                    &mut self.inputs[0],
                );
                out.write_limbs(n, |out| {
                    windowed(out, base, exp, work, None, |out, a, b| {
                        kernel.product(out, a, b)
                    })
                });
            }
            Reduction::Montgomery(ws) => {
                let base = prepared(
                    base,
                    self.modulus,
                    true,
                    &mut self.scratch,
                    &mut self.inputs[0],
                );
                out.write_limbs(n, |out| {
                    windowed(
                        out,
                        base,
                        exp,
                        &mut ws.work,
                        Some(&ws.r2),
                        |out, a, b| match b {
                            Some(b) => ws.mont.mul(out, a, b),
                            None => ws.mont.sqr(out, a),
                        },
                    )
                });
            }
        }
    }
}

fn word_mul(a: &Nat, b: &Nat, m: u64) -> u64 {
    let x = a.to_u64().unwrap_or_else(|| a.rem_small(m));
    let y = if core::ptr::eq(a, b) {
        x
    } else {
        b.to_u64().unwrap_or_else(|| b.rem_small(m))
    };
    (x as u128 * y as u128 % m as u128) as u64
}

fn prepared<'a>(
    x: &'a Nat,
    m: &Nat,
    full_width: bool,
    scratch: &mut ArithmeticScratch,
    reduced: &'a mut Nat,
) -> &'a Nat {
    if (full_width && x.as_limbs().len() <= m.as_limbs().len()) || x < m {
        x
    } else {
        scratch.rem_into(reduced, x, m).expect("nonzero modulus");
        reduced
    }
}

fn pad(x: &Nat, dest: &mut [u64]) {
    let (lo, hi) = dest.split_at_mut(x.as_limbs().len());
    lo.copy_from_slice(x.as_limbs());
    hi.fill(0);
}

struct MontPower<'a> {
    mont: Mont<'a>,
    r2: Vec<u64>,
    work: Vec<u64>,
}

impl<'a> MontPower<'a> {
    fn new(modulus: &'a Nat) -> Self {
        let n = modulus.as_limbs().len();
        let mut r2 = Nat::one()
            .shl(128 * n as u64)
            .remainder_large(modulus)
            .into_limbs();
        r2.resize(n, 0);
        Self {
            mont: Mont::new(modulus.as_limbs()),
            r2,
            work: Vec::new(),
        }
    }

    fn mul(&mut self, out: &mut [u64], a: &Nat, b: Option<&Nat>) {
        let n = self.r2.len();
        self.work.resize(2 * n, 0);
        let (tmp, ar) = self.work.split_at_mut(n);
        pad(a, tmp);
        if let Some(b) = b {
            self.mont.mul(ar, tmp, &self.r2);
            pad(b, tmp);
            self.mont.mul(out, ar, tmp);
        } else {
            // Compute a²/R first, then multiply by R²/R to obtain a².
            self.mont.sqr(ar, tmp);
            self.mont.mul(out, ar, &self.r2);
        }
    }
}

// Left-to-right sliding-window exponentiation (HAC Algorithm 14.85).
// An absent second input requests a square. Only Montgomery products
// need conversion into and out of a different residue representation.
fn windowed(
    out: &mut [u64],
    base: &Nat,
    exp: &Nat,
    work: &mut Vec<u64>,
    r2: Option<&[u64]>,
    mut product: impl FnMut(&mut [u64], &[u64], Option<&[u64]>),
) {
    let n = out.len();
    let bits = exp.bit_len();
    // Window width minimizing table cost 2^(w−1) plus ≈ bits/(w+1)
    // window multiplies.
    // Very sparse exponents (including 65537) cannot amortize
    // even one precomputed odd power. This is the variable-time path.
    let w = if exp
        .as_limbs()
        .iter()
        .map(|x| u64::from(x.count_ones()))
        .sum::<u64>()
        <= 2
    {
        1
    } else {
        (1..=8u64)
            .min_by_key(|&w| (1u64 << (w - 1)) + bits / (w + 1))
            .expect("non-empty range")
    };
    // table[i] = g^(2i+1) in the kernel’s residue representation.
    let half = 1usize << (w - 1);
    work.resize((half + 2) * n, 0);
    let (table, rest) = work.split_at_mut(half * n);
    let (mut acc, mut tmp) = rest.split_at_mut(n);
    if let Some(r2) = r2 {
        pad(base, acc);
        product(&mut table[..n], acc, Some(r2));
    } else {
        pad(base, &mut table[..n]);
    }
    if half > 1 {
        product(tmp, &table[..n], None);
        for i in 1..half {
            let (done, rest) = table.split_at_mut(i * n);
            product(&mut rest[..n], &done[(i - 1) * n..], Some(tmp));
        }
    }

    let mut first = true;
    let mut i = bits; // bits i.. are consumed
    while i > 0 {
        let hi = i - 1;
        if !exp.bit(hi) {
            product(tmp, acc, None);
            core::mem::swap(&mut acc, &mut tmp);
            i = hi;
            continue;
        }
        // Longest window [lo, hi] of at most w bits ending in a one.
        let mut lo = hi.saturating_sub(w - 1);
        while !exp.bit(lo) {
            lo += 1;
        }
        let mut val = 0usize;
        for k in (lo..=hi).rev() {
            val = (val << 1) | exp.bit(k) as usize;
        }
        let entry = &table[(val >> 1) * n..((val >> 1) + 1) * n];
        if first {
            acc.copy_from_slice(entry);
            first = false;
        } else {
            for _ in lo..=hi {
                product(tmp, acc, None);
                core::mem::swap(&mut acc, &mut tmp);
            }
            if lo == 0 && val == 1 && r2.is_some() {
                // A final multiply by the ordinary base also removes
                // the Montgomery factor from the accumulator.
                pad(base, tmp);
                product(out, acc, Some(tmp));
                return;
            }
            product(tmp, acc, Some(entry));
            core::mem::swap(&mut acc, &mut tmp);
        }
        i = lo;
    }
    if r2.is_none() {
        out.copy_from_slice(acc);
        return;
    }
    // The odd-power table can now hold the unit for conversion out.
    let one = &mut table[..n];
    one.fill(0);
    one[0] = 1;
    product(out, acc, Some(one));
}

#[cfg(feature = "parallel")]
impl crate::Int {
    /// Signed product using [`Nat::mul_parallel`] for large magnitudes.
    /// Requires the `parallel` feature.
    pub fn mul_parallel(&self, rhs: &Self) -> Self {
        use crate::Sign;
        let sign = if self.is_negative() ^ rhs.is_negative() {
            Sign::Negative
        } else {
            Sign::Positive
        };
        Self::from_sign_magnitude(
            sign,
            self.magnitude_ref().mul_parallel(&rhs.magnitude_ref()),
        )
    }

    /// Sorted prime factors of the absolute value using [`Nat::factorize_parallel`].
    /// Requires the `parallel` feature.
    pub fn factorize_parallel(&self) -> Vec<Self> {
        self.magnitude_ref()
            .factorize_parallel()
            .into_iter()
            .map(Self::from)
            .collect()
    }
}
