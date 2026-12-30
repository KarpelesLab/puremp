//! Exact roots of unity, arithmetic on characters and real L-values.
use alloc::{vec, vec::Vec};

use crate::{
    Error, Float, Int, Rational, Result, RoundingMode,
    float::bernoulli_coefficients,
    special::bounds::{Bounds, certify},
};

const MAX_MODULUS: usize = 65_536;

fn check_modulus(q: usize) -> Result<()> {
    match q {
        0 => Err(Error::Domain),
        1..=MAX_MODULUS => Ok(()),
        _ => Err(Error::ResourceLimit),
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Distinct primes of a small positive period.
pub(super) fn primes(mut q: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut p = 2;
    while p * p <= q {
        if q.is_multiple_of(p) {
            out.push(p);
            while q.is_multiple_of(p) {
                q /= p;
            }
        }
        p += 1;
    }
    if q > 1 {
        out.push(q);
    }
    out
}

/// A periodic, completely multiplicative character with exact values.
#[doc = include_str!("../../docs/dirichlet_l.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DirichletCharacter {
    order: usize,
    exponents: Vec<Option<usize>>,
}

impl DirichletCharacter {
    // Normalize equivalent descriptions of roots of unity. In particular,
    // self.order == 1 iff every nonzero value is one.
    fn normalize(mut order: usize, mut exponents: Vec<Option<usize>>) -> Self {
        let d = exponents.iter().flatten().copied().fold(order, gcd);
        if d > 1 {
            order /= d;
            for e in exponents.iter_mut().flatten() {
                *e /= d;
            }
        }
        Self { order, exponents }
    }

    /// Validates a complete period indexed by residues 0 through modulus − 1.
    /// `None` denotes zero and `Some(e)` denotes exp(2πi e/order), 0 ≤ e < order.
    /// The returned character uses the smallest common order for its roots.
    ///
    /// Returns [`Error::Domain`] for malformed or nonmultiplicative data and
    /// [`Error::ResourceLimit`] for a modulus above 65,536.
    pub fn from_exponents(
        modulus: usize,
        order: usize,
        exponents: &[Option<usize>],
    ) -> Result<Self> {
        check_modulus(modulus)?;
        if order == 0 || exponents.len() != modulus || exponents[1 % modulus] != Some(0) {
            return Err(Error::Domain);
        }
        for (a, &e) in exponents.iter().enumerate() {
            if e.is_some() != (gcd(a, modulus) == 1) || e.is_some_and(|x| x >= order) {
                return Err(Error::Domain);
            }
        }

        let chi = Self::normalize(order, exponents.to_vec());
        // The image is a cyclic group of order at most the modulus.
        if chi.order > modulus {
            return Err(Error::Domain);
        }

        // If multiplication by a and by b preserve the phase law for
        // every input, so does multiplication by ab. Each new unit whose
        // row needs checking at least doubles the verified subgroup.
        let mut verified = vec![false; modulus];
        verified[1 % modulus] = true;
        for a in 1..modulus {
            let Some(x) = chi.exponents[a] else {
                continue;
            };
            if verified[a] {
                continue;
            }
            for (b, &value) in chi.exponents.iter().enumerate() {
                // (modulus−1)^2 fits a 32-bit usize.
                if let Some(y) = value
                    && chi.exponents[a * b % modulus] != Some((x + y) % chi.order)
                {
                    return Err(Error::Domain);
                }
            }
            for b in 1..modulus {
                if verified[b] {
                    let mut c = a * b % modulus;
                    while !verified[c] {
                        verified[c] = true;
                        c = a * c % modulus;
                    }
                }
            }
        }
        Ok(chi)
    }

    /// One on units and zero elsewhere. Modulus one gives the constant one.
    /// The modulus must be in 1..=65,536.
    pub fn principal(modulus: usize) -> Result<Self> {
        check_modulus(modulus)?;
        Ok(Self {
            order: 1,
            exponents: (0..modulus)
                .map(|a| (gcd(a, modulus) == 1).then_some(0))
                .collect(),
        })
    }

    /// The Kronecker character χ(n) = (D/n) modulo |D|, including
    /// imprimitive characters for nonfundamental discriminants.
    /// Requires D ≠ 0 and D ≡ 0 or 1 (mod 4), with |D| ≤ 65,536.
    pub fn quadratic(discriminant: i64) -> Result<Self> {
        if discriminant == 0 || discriminant.rem_euclid(4) > 1 {
            return Err(Error::Domain);
        }
        let q = usize::try_from(discriminant.unsigned_abs()).map_err(|_| Error::ResourceLimit)?;
        check_modulus(q)?;
        let d = Int::from_i64(discriminant);
        let values = (0..q)
            .map(|a| match d.kronecker(&Int::from_u64(a as u64)) {
                0 => None,
                1 => Some(0),
                _ => Some(1),
            })
            .collect();
        Ok(Self::normalize(2, values))
    }

    /// The modulus used to define the character.
    pub fn modulus(&self) -> usize {
        self.exponents.len()
    }

    /// Least positive power giving the principal character.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Returns `None` when χ(n) = 0 and otherwise the unique e in
    /// 0..[`Self::order`] with χ(n) = exp(2πi e/order).
    pub fn exponent(&self, n: usize) -> Option<usize> {
        self.exponents[n % self.modulus()]
    }

    /// Returns 0 for an even character and 1 for an odd character.
    pub fn parity(&self) -> usize {
        usize::from(self.exponents[self.modulus() - 1] != Some(0))
    }

    /// Whether all values on units are one.
    pub fn is_principal(&self) -> bool {
        self.order == 1
    }

    /// Whether the character takes values in {−1, 0, 1}.
    pub fn is_real(&self) -> bool {
        self.order <= 2
    }

    /// Evaluates a real character exactly. Returns [`Error::Domain`] for a
    /// nonreal character regardless of the argument.
    pub fn real_value(&self, n: usize) -> Result<i32> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        Ok(match self.exponent(n) {
            None => 0,
            Some(0) => 1,
            _ => -1,
        })
    }

    /// The exact local factor `1 / (1 − χ(p) X)` for a real character.
    /// A prime dividing the modulus gives the constant factor one.
    /// Nonreal characters and indices that fail [`Int::is_prime_bpsw`]
    /// give [`Error::Domain`].
    pub fn euler_factor(&self, p: usize) -> Result<super::EulerFactor> {
        let value = self.real_value(p)?;
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        super::EulerFactor::new(vec![Int::ONE, Int::from(-value)])
    }

    /// Least divisor of the modulus through which the character on units factors.
    pub fn conductor(&self) -> usize {
        if self.is_principal() {
            return 1;
        }
        let mut f = self.modulus();
        for p in primes(f) {
            while f.is_multiple_of(p) {
                let d = f / p;
                // Triviality on the kernel of reduction to (Z/dZ)*.
                if self
                    .exponents
                    .iter()
                    .skip(1)
                    .step_by(d)
                    .flatten()
                    .any(|&e| e != 0)
                {
                    break;
                }
                f = d;
            }
        }
        f
    }

    /// Whether the conductor equals the modulus.
    pub fn is_primitive(&self) -> bool {
        self.conductor() == self.modulus()
    }

    /// Primitive character inducing this character. Reduction of the units
    /// onto the units of any divisor of the modulus is surjective.
    pub fn primitive(&self) -> Self {
        let f = self.conductor();
        if f == self.modulus() {
            return self.clone();
        }
        let mut exponents = vec![None; f];
        for (a, &value) in self.exponents.iter().enumerate() {
            if value.is_some() {
                exponents[a % f] = value;
            }
        }
        Self {
            order: self.order,
            exponents,
        }
    }

    /// Restricts to units of a multiple of the modulus, extending by zero.
    /// The new modulus must be at most 65,536.
    pub fn induce(&self, modulus: usize) -> Result<Self> {
        check_modulus(modulus)?;
        if !modulus.is_multiple_of(self.modulus()) {
            return Err(Error::Domain);
        }
        let exponents = (0..modulus)
            .map(|n| {
                if gcd(n, modulus) == 1 {
                    self.exponent(n)
                } else {
                    None
                }
            })
            .collect();
        Ok(Self {
            order: self.order,
            exponents,
        })
    }

    /// Complex conjugation of all values.
    pub fn conjugate(&self) -> Self {
        self.pow((self.order - 1) as u64)
    }

    /// Pointwise nonnegative integral power. Power zero returns the
    /// principal character of the same modulus.
    pub fn pow(&self, power: u64) -> Self {
        let k = (power % self.order as u64) as usize;
        let exponents = self
            .exponents
            .iter()
            .map(|x| x.map(|e| e * k % self.order))
            .collect();
        Self::normalize(self.order, exponents)
    }

    /// Pointwise product at the least common multiple of the moduli.
    /// Returns [`Error::ResourceLimit`] if that modulus exceeds 65,536.
    pub fn checked_mul(&self, other: &Self) -> Result<Self> {
        let (q, r) = (self.modulus(), other.modulus());
        let modulus = (q / gcd(q, r)).checked_mul(r).ok_or(Error::ResourceLimit)?;
        check_modulus(modulus)?;
        // Both orders divide the order of the unit group of the common
        // modulus, so this lcm is at most the modulus.
        let order = self.order / gcd(self.order, other.order) * other.order;
        let exponents = (0..modulus)
            .map(|a| {
                let x = self.exponent(a)? * (order / self.order);
                let y = other.exponent(a)? * (order / other.order);
                Some((x + y) % order)
            })
            .collect();
        Ok(Self::normalize(order, exponents))
    }
}

impl DirichletCharacter {
    /// Exact L(−n,χ) as rational coefficients in powers of a root of unity.
    /// For r = [`Self::order`], the result has length r and represents
    /// ∑ cⱼ exp(2πi j/r). Coefficients are grouped by character exponent,
    /// without reduction modulo the cyclotomic polynomial.
    ///
    /// Requires n ≤ 512 and modulus × (n + 1)² ≤ 2²⁵.
    pub fn l_at_nonpositive_coefficients(&self, n: u64) -> Result<Vec<Rational>> {
        // L(−n,χ) = −q^n/(n+1) ∑ χ(a) B_{n+1}(a/q).
        let q = self.modulus() as u64;
        if n > 512 || q * (n + 1).pow(2) > 1 << 25 {
            return Err(Error::ResourceLimit);
        }
        let m = n + 1;
        // Descending coefficients of −q^(m−1) B_m(x/q)/m. The shared
        // Bernoulli generator gives B_{2j}/(2j).
        let mut c = vec![Rational::ZERO; m as usize + 1];
        c[0] = Rational::new(-Int::ONE, Int::from_u64(m * q));
        c[1] = Rational::new(Int::ONE, Int::from(2));
        let mut scale = Int::from_u64(q);
        for (k, b) in (2..=m as usize)
            .step_by(2)
            .zip(bernoulli_coefficients(m / 2))
        {
            let f = Int::binomial(n, k as u64 - 1).mul(&scale);
            c[k] = b.mul(&Rational::from(f)).neg();
            scale = scale.mul_u64(q * q);
        }
        // Clear the shared denominator once. Every residue is then evaluated
        // by Horner's rule over integers, with one reduction per root.
        let d = c.iter().fold(Int::ONE, |l, x| l.lcm(x.denominator()));
        let coeffs: Vec<_> = c
            .iter()
            .map(|x| x.numerator().mul(&d.div_exact(x.denominator())))
            .collect();
        let mut sums = vec![Int::ZERO; self.order()];
        for a in 1..=self.modulus() {
            if let Some(e) = self.exponent(a) {
                let v = coeffs
                    .iter()
                    .fold(Int::ZERO, |v, c| v.mul_u64(a as u64).add(c));
                sums[e] = sums[e].add(&v);
            }
        }
        Ok(sums
            .into_iter()
            .map(|s| Rational::new(s, d.clone()))
            .collect())
    }

    /// Exact L(−n,χ) for a real character, including the value at zero.
    /// The generalized Bernoulli computation requires n ≤ 512 and
    /// modulus × (n + 1)² ≤ 2²⁵.
    pub fn l_at_nonpositive(&self, n: u64) -> Result<Rational> {
        if !self.is_real() {
            return Err(Error::Domain);
        }
        let sums = self.l_at_nonpositive_coefficients(n)?;
        Ok(sums[0].sub(sums.get(1).unwrap_or(&Rational::ZERO)))
    }

    /// Correctly rounded Dirichlet L(s,χ) for real s and a real character.
    ///
    /// Returns [`Error::Domain`] for nonreal characters, nonfinite inputs,
    /// zero precision or the principal character's pole at s = 1.
    /// Nonpositive integers use [`Self::l_at_nonpositive`] and round once.
    /// Otherwise Euler–Maclaurin summation supports |s| ≤ 256, up to
    /// 8192 working bits and at most 2¹⁹ progression terms. Excessive
    /// work, extreme exponents and unresolved rounding decisions give
    /// [`Error::ResourceLimit`].
    pub fn checked_l(&self, s: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        if !self.is_real()
            || !s.is_finite()
            || p == 0
            || (self.is_principal() && s == &Float::from_f64(1., 1, mode))
        {
            return Err(Error::Domain);
        }
        let base = p.max(s.precision());
        if base > 8192
            || s.exponent().is_some_and(|e| e.unsigned_abs() > 65536)
            || s.abs() > Float::from_f64(512., 1, mode)
        {
            return Err(Error::ResourceLimit);
        }
        if s.is_zero()
            || (s.is_sign_negative()
                && i128::from(s.exponent().unwrap())
                    + i128::from(s.significand().unwrap().trailing_zeros())
                    >= 0)
        {
            let n = s.abs().trunc().unwrap().to_u64().unwrap();
            return Ok(Float::from_rational(&self.l_at_nonpositive(n)?, p, mode));
        }
        if s.abs() > Float::from_f64(256., 1, mode) {
            return Err(Error::ResourceLimit);
        }
        if self.modulus() == 1 {
            return s.checked_riemann_zeta(p, mode);
        }
        let primitive = self.primitive();
        let mut omitted = primes(self.modulus());
        omitted.retain(|&prime| !primitive.modulus().is_multiple_of(prime));
        certify((base + 32).max(48), p, mode, |w| {
            if w > 8192 {
                return Err(Error::ResourceLimit);
            }
            let mut result = if primitive.is_principal() {
                Bounds::at(|r| s.checked_riemann_zeta(w, r))?
            } else {
                super::complex_l::l_real(&primitive, s, w)?
            };
            // Removing the Euler factors missing from an induced character
            // usually costs much less than summing a redundant full period.
            for &prime in &omitted {
                let x = Bounds::integer(prime as u64, w);
                let t = Bounds::at(|r| x.lo.checked_pow(&s.neg(), w, r))?;
                let one = Bounds::integer(1, w);
                let factor = if primitive.real_value(prime)? > 0 {
                    one.sub(&t)
                } else {
                    one.add(&t)
                };
                result = result.mul(&factor)?;
            }
            Ok(Some(result))
        })
    }
}
