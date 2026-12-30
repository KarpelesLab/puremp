//! Exact real algebraic numbers, represented by a squarefree defining
//! polynomial and an isolating interval. For elements of a single
//! quadratic field, see [`Quadratic`](crate::quadratic::Quadratic).
#![doc = include_str!("../docs/algebraic.md")]

use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;

use crate::int::Int;
use crate::poly::{Poly, SturmSequence, rational_to_primitive_int, sturm};
use crate::rational::Rational;

type Q = Rational;
type P = Poly<Rational>;

/// Sign of `p(x)` as `-1`, `0`, or `1`.
fn eval_sign(p: &P, x: &Q) -> i32 {
    p.eval(x).signum()
}

/// A real algebraic number: a real root of `poly`, isolated in `(lo, hi]`.
#[derive(Clone)]
pub struct Algebraic {
    poly: P, // squarefree, degree ≥ 1
    lo: Q,
    hi: Q,
}

impl SturmSequence {
    /// Selects an exact algebraic root from the cached chain by
    /// zero-based index in increasing order.
    pub fn algebraic_root(&self, index: usize) -> Option<Algebraic> {
        let (lo, hi) = self.isolate_dyadic_index(index)?;
        Some(
            Algebraic {
                poly: self.squarefree_part(),
                lo,
                hi,
            }
            .normalized(self.integer_coefficients()),
        )
    }

    /// Returns every distinct real root as an exact algebraic number.
    pub fn algebraic_roots(&self) -> Vec<Algebraic> {
        let sf = self.squarefree_part();
        self.isolate_dyadic()
            .into_iter()
            .map(|(lo, hi)| {
                Algebraic {
                    poly: sf.clone(),
                    lo,
                    hi,
                }
                .normalized(self.integer_coefficients())
            })
            .collect()
    }
}

// A prime that does not divide the leading coefficient must preserve
// any rational root modulo that prime. One empty residue set therefore
// proves irrationality for every root of the polynomial.
fn excludes_rational_roots(p: &[Int]) -> bool {
    for prime in [2i64, 3, 5, 7, 11, 13, 17, 19] {
        let modulus = Int::from(prime);
        let residues: Vec<i64> = p
            .iter()
            .map(|c| c.rem_trunc(&modulus).to_i64().unwrap())
            .collect();
        if residues.last() != Some(&0)
            && !(0..prime).any(|x| residues.iter().rev().fold(0, |v, c| (v * x + c) % prime) == 0)
        {
            return true;
        }
    }
    false
}

impl Algebraic {
    /// Builds the algebraic number equal to a rational.
    pub fn from_rational(r: Rational) -> Algebraic {
        // Root of x − r.
        let poly = Poly::new(alloc::vec![r.neg(), Rational::ONE]);
        Algebraic {
            poly,
            lo: r.clone(),
            hi: r,
        }
    }

    /// Builds from an integer.
    #[inline]
    pub fn from_int(n: Int) -> Algebraic {
        Algebraic::from_rational(Rational::from_integer(n))
    }

    /// Returns every distinct real root of `poly` as an exact algebraic number,
    /// in increasing order.
    pub fn real_roots_of(poly: &Poly<Rational>) -> Vec<Algebraic> {
        SturmSequence::new(poly).algebraic_roots()
    }

    /// Selects the distinct real root at zero-based `index` in increasing
    /// order, or returns `None` if the index is out of range.
    pub fn real_root_of(poly: &P, index: usize) -> Option<Self> {
        SturmSequence::new(poly).algebraic_root(index)
    }

    /// Recovers the exact real algebraic number that a floating-point value
    /// approximates, searching for a defining polynomial of degree at most
    /// `max_degree`.
    ///
    /// It runs integer-relation detection (LLL) on `1, α, α², …` to recover a
    /// minimal polynomial, isolates that polynomial's real roots, and returns the
    /// one closest to `alpha` — an exact [`Algebraic`], not a float. Returns `None`
    /// if no relation is found within `max_degree` (e.g. `alpha` is transcendental,
    /// its degree exceeds the bound, or it is not accurate enough). `alpha` must be
    /// computed to comfortably more than `max_degree · (bits of the true
    /// coefficients)` of precision for the result to be trustworthy; verify with
    /// [`to_float`](Self::to_float) if in doubt.
    ///
    /// ```
    /// # use puremp::{Algebraic, Float, RoundingMode};
    /// let two = Float::from_int(&2i64.into(), 256, RoundingMode::Nearest);
    /// let root2 = two.sqrt(256, RoundingMode::Nearest);       // √2 as a Float
    /// let a = Algebraic::from_float(&root2, 4).unwrap();       // recover it exactly
    /// assert_eq!(a.defining_polynomial().coeffs().len(), 3);   // x² − 2
    /// assert_eq!(a.mul(&a), Algebraic::from_int(2.into()));    // a² == 2 exactly
    /// ```
    #[cfg(feature = "lattice")]
    pub fn from_float(alpha: &crate::float::Float, max_degree: usize) -> Option<Algebraic> {
        use crate::float::RoundingMode::Nearest;
        let prec = alpha.precision();
        // Detect at ~70% of the input precision, leaving headroom below its noise.
        let coeffs = crate::lattice::minimal_polynomial(alpha, max_degree, prec * 7 / 10)?;
        // A degree-1 minimal polynomial c₀ + c₁·x means the value is the rational
        // −c₀/c₁; return it in canonical rational form.
        if coeffs.len() == 2 {
            return Some(Algebraic::from_rational(Rational::new(
                coeffs[0].neg(),
                coeffs[1].clone(),
            )));
        }
        let poly = Poly::new(
            coeffs
                .iter()
                .map(|c| Rational::from_integer(c.clone()))
                .collect(),
        );

        // Pick the real root nearest the approximation.
        let mut best: Option<(Algebraic, crate::float::Float)> = None;
        for root in Algebraic::real_roots_of(&poly) {
            let dist = root.to_float(prec, Nearest).sub(alpha, prec, Nearest).abs();
            if best.as_ref().is_none_or(|(_, d)| dist < *d) {
                best = Some((root, dist));
            }
        }
        best.map(|(root, _)| root)
    }

    /// Builds the unique real root of `poly` in `(lo, hi]`. The caller
    /// must guarantee there is exactly one. A singleton `[r,r]` is also
    /// accepted if `r` is a root. Panics on an invalid interval.
    pub fn new(poly: P, lo: Q, hi: Q) -> Self {
        Self::checked_new(poly, lo, hi).expect("Algebraic::new: expected one isolated root")
    }

    /// Like [`Self::new`], returning [`crate::Error::Domain`] for a
    /// constant polynomial or an interval that fails to isolate a root.
    /// Multiple occurrences of the same root count once.
    pub fn checked_new(poly: P, lo: Q, hi: Q) -> crate::Result<Self> {
        if lo > hi || poly.degree().unwrap_or(0) == 0 {
            return Err(crate::Error::Domain);
        }
        if lo == hi {
            return if poly.eval(&lo).is_zero() {
                Ok(Self::from_rational(lo))
            } else {
                Err(crate::Error::Domain)
            };
        }
        let s = SturmSequence::new(&poly);
        if s.count_real_roots_in(&lo, &hi) != 1 {
            return Err(crate::Error::Domain);
        }
        Ok(Self {
            poly: s.squarefree_part(),
            lo,
            hi,
        }
        .normalized(s.integer_coefficients()))
    }

    // The polynomial is squarefree and monic, and its unique root in
    // (lo, hi] must be stored as a singleton exactly when rational.
    fn normalized(self, p: &[Int]) -> Self {
        if let [a, b] = p {
            return Self::from_rational(Q::new(a.neg(), b.clone()));
        }
        if let [a, b, c] = p {
            let disc = b.mul(b).sub(&a.mul(c).mul_u64(4));
            if let Some(d) = disc.sqrt_exact() {
                let den = c.mul_u64(2);
                let x = Q::new(d.sub(b), den.clone());
                return Self::from_rational(if self.lo < x && x <= self.hi {
                    x
                } else {
                    Q::new(d.neg().sub(b), den)
                });
            }
            return self;
        }
        if sturm::sign_at(p, &self.hi) == 0 {
            return Self::from_rational(self.hi);
        }
        // By the rational root theorem, any rational root x has L*x
        // integral for the cleared leading coefficient L. There is
        // only one possible candidate once an upper bound y satisfies
        // L*(y-x) < 1. No divisors of L need to be found.
        let lead = p.last().unwrap().abs();
        let scale = Q::from_integer(lead.clone());
        let y = if self.hi.sub(&self.lo).mul(&scale) <= Q::ONE {
            &self.hi
        } else {
            // |L*x| < 2^(h+1) by Cauchy, often much smaller
            // from the isolating endpoints. Use the tighter bound.
            let h = i64::from(p.iter().map(Int::bit_len).max().unwrap());
            let bound = |q: &Q| {
                i64::from(lead.bit_len()) + i64::from(q.numerator().bit_len())
                    - i64::from(q.denominator().bit_len())
                    + 1
            };
            let bits = (h + 1).min(bound(&self.lo).max(bound(&self.hi))).max(0) as u64 + 1;
            if bits > 128 && excludes_rational_roots(p) {
                return self;
            }
            &sturm::round_root(
                p,
                &self.lo,
                &self.hi,
                bits,
                crate::RoundingMode::TowardPositive,
            )
            .to_rational()
            .expect("finite algebraic root")
        };
        let x = Q::new(y.mul(&scale).floor(), lead);
        if self.lo < x && x <= self.hi && sturm::sign_at(p, &x) == 0 {
            return Self::from_rational(x);
        }
        self
    }

    /// Returns the exact rational value, if one exists.
    pub fn as_rational(&self) -> Option<&Rational> {
        self.is_rational().then_some(&self.lo)
    }

    /// Returns the defining (squarefree) polynomial.
    #[inline]
    pub fn defining_polynomial(&self) -> &Poly<Rational> {
        &self.poly
    }

    /// Returns the isolating interval `(lo, hi]` or a rational singleton `[r,r]`.
    #[inline]
    pub fn interval(&self) -> (&Rational, &Rational) {
        (&self.lo, &self.hi)
    }

    /// Returns `true` if the value is rational (its interval has collapsed).
    #[inline]
    pub fn is_rational(&self) -> bool {
        self.lo == self.hi
    }

    /// Halves the isolating interval, keeping the half with the root.
    pub fn refine(&mut self) {
        if self.is_rational() {
            return;
        }
        let mid = self.lo.add(&self.hi).mul(&Q::power_of_two(-1));
        if self.cmp_rational(&mid) == Ordering::Less {
            self.hi = mid;
        } else {
            self.lo = mid;
        }
    }

    // An irrational value lies strictly between a downward rounding
    // and its successor. Intersect with the previous isolating interval
    // to keep this root separate even when several round identically.
    fn narrow(&mut self, bits: u64) {
        let lo = self.to_float(bits, crate::RoundingMode::TowardNegative);
        let hi = lo.next_up().to_rational().unwrap();
        let lo = lo.to_rational().unwrap();
        if lo > self.lo {
            self.lo = lo;
        }
        if hi < self.hi {
            self.hi = hi;
        }
    }

    /// Refines until the interval width is at most `width`.
    /// Panics if `width` is not positive.
    pub fn refine_below(&mut self, width: &Rational) {
        assert!(
            width.is_positive(),
            "Algebraic::refine_below: nonpositive width"
        );
        let mut bits = 16;
        while self.hi.sub(&self.lo) > *width {
            self.narrow(bits);
            bits *= 2;
        }
    }

    /// Compares with a rational exactly, using at most two polynomial signs.
    pub fn cmp_rational(&self, x: &Rational) -> Ordering {
        if self.is_rational() {
            return self.lo.cmp(x);
        }
        if *x <= self.lo {
            return Ordering::Greater;
        }
        if *x >= self.hi {
            return Ordering::Less;
        }
        let p = rational_to_primitive_int(&self.poly);
        match sturm::sign_at(&p, x) {
            0 => Ordering::Equal,
            s if s == sturm::sign_at(&p, &self.hi) => Ordering::Less,
            _ => Ordering::Greater,
        }
    }

    /// Returns the exact sign of `q(self)`, including zero for a shared root.
    pub fn sign_of(&self, q: &P) -> i32 {
        if q.coeffs().len() <= 1 {
            return q.leading().map_or(0, Q::signum);
        }
        if self.is_rational() {
            return eval_sign(q, &self.lo);
        }
        // In particular, comparing two positive radicals with the
        // same index only needs a comparison of their radicands.
        if self.poly.coeffs()[1..] == q.coeffs()[1..] {
            return q.coeffs()[0].cmp(&self.poly.coeffs()[0]) as i32;
        }
        let p = rational_to_primitive_int(&self.poly);
        sturm::tarski_query(&p, q, &self.lo, &self.hi) as i32
    }

    /// Returns `-1`, `0`, or `1` according to the sign of the value.
    pub fn signum(&self) -> i32 {
        self.cmp_rational(&Q::ZERO) as i32
    }

    /// Rounds the value to a [`Float`](crate::float::Float).
    pub fn to_float(
        &self,
        precision: u64,
        mode: crate::float::RoundingMode,
    ) -> crate::float::Float {
        if self.lo == self.hi {
            return crate::Float::from_rational(&self.lo, precision, mode);
        }
        self.poly
            .round_isolated_root(&self.lo, &self.hi, precision, mode)
    }

    /// Approximates this algebraic number as an `f64` (~53 bits, round-to-nearest).
    pub fn to_f64(&self) -> f64 {
        self.to_float(53, crate::float::RoundingMode::Nearest)
            .to_f64()
    }

    /// Returns `-self`.
    pub fn neg(&self) -> Algebraic {
        if self.is_rational() {
            return Self::from_rational(self.lo.neg());
        }
        let a = self.reversible_interval();
        Self {
            poly: compose_neg(&a.poly).monic(),
            lo: a.hi.neg(),
            hi: a.lo.neg(),
        }
    }

    // A reversal turns the excluded lower end into the included
    // upper end. Move it off any spurious root first. Also ensure
    // a fixed nonzero sign so this works for reciprocals.
    fn reversible_interval(&self) -> Self {
        let mut a = self.clone();
        let mut bits = 8;
        while a.lo.is_zero() || a.lo.signum() != a.hi.signum() || eval_sign(&a.poly, &a.lo) == 0 {
            a.narrow(bits);
            bits *= 2;
        }
        a
    }

    /// Evaluates a rational polynomial exactly at this value.
    /// The degree of the result's defining polynomial cannot exceed
    /// that of the input algebraic number.
    ///
    /// ```
    /// use puremp::{Algebraic, Poly, Rational as Q};
    /// let a = Algebraic::from(Q::from(2)).checked_rootn(3)?;
    /// let q = Poly::new([-2, 0, 1].map(Q::from).to_vec());
    /// let b = a.eval_polynomial(&q);
    /// assert_eq!(b.signum(), -1);
    /// assert_eq!(b.add(&Algebraic::from(Q::from(2))).pow(3), Algebraic::from(Q::from(4)));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn eval_polynomial(&self, q: &P) -> Self {
        if let Some(x) = self.as_rational() {
            return Self::from_rational(q.eval(x));
        }
        let q = q.rem(&self.poly);
        match q.coeffs() {
            [] => return Self::from_rational(Q::ZERO),
            [c] => return Self::from_rational(c.clone()),
            [a, b] => return self.scale(b).shift(a),
            _ => {}
        }
        let images = self
            .poly
            .root_images(&q)
            .expect("nonconstant defining polynomial");
        let sequence = SturmSequence::new(&images);
        // Images of real roots can coincide or change order. Nonreal
        // roots can also have real images. Compare q(self) exactly
        // against the included upper endpoints of the new intervals.
        let intervals = sequence.isolate_dyadic();
        let index =
            intervals.partition_point(|(_, hi)| self.sign_of(&q.sub(&P::constant(hi.clone()))) > 0);
        let (lo, hi) = intervals
            .into_iter()
            .nth(index)
            .expect("missing real image");
        Self {
            poly: sequence.squarefree_part(),
            lo,
            hi,
        }
        .normalized(sequence.integer_coefficients())
    }

    /// Exact nonnegative integer power, with `0^0 = 1`. Squaring
    /// modulo the defining polynomial keeps the degree bounded.
    /// Coefficient sizes can still grow with the exponent.
    pub fn pow(&self, n: u32) -> Self {
        if n == 0 {
            return Self::from_rational(Q::ONE);
        }
        if n == 1 {
            return self.clone();
        }
        if let Some(x) = self.as_rational() {
            return Self::from_rational(Q::new(
                x.numerator().pow(u64::from(n)),
                x.denominator().pow(u64::from(n)),
            ));
        }
        let x = P::monomial(Q::ONE, 1);
        let mut power = x.clone();
        for i in (0..n.ilog2()).rev() {
            power = power.mul(&power).rem(&self.poly);
            if n >> i & 1 != 0 {
                power = power.mul(&x).rem(&self.poly);
            }
        }
        self.eval_polynomial(&power)
    }

    /// Returns `self + rhs`.
    pub fn add(&self, rhs: &Algebraic) -> Algebraic {
        if self.is_rational() {
            return rhs.shift(&self.lo);
        }
        if rhs.is_rational() {
            return self.shift(&rhs.lo);
        }
        let r = self
            .poly
            .composed_sum(&rhs.poly)
            .expect("algebraic sum degree");
        self.combine(rhs, &r, |a, b| (a.lo.add(&b.lo), a.hi.add(&b.hi)))
    }

    /// Returns `self - rhs`.
    pub fn sub(&self, rhs: &Algebraic) -> Algebraic {
        self.add(&rhs.neg())
    }

    /// Returns `self · rhs`.
    pub fn mul(&self, rhs: &Algebraic) -> Algebraic {
        if self.is_rational() {
            return rhs.scale(&self.lo);
        }
        if rhs.is_rational() {
            return self.scale(&rhs.lo);
        }
        // A common isolated root needs only the diagonal products.
        if self.lo == rhs.lo && self.hi == rhs.hi && self.poly == rhs.poly {
            return self.pow(2);
        }
        let r = self
            .poly
            .composed_product(&rhs.poly)
            .expect("algebraic product degree");
        self.combine(rhs, &r, |a, b| interval_mul(&a.lo, &a.hi, &b.lo, &b.hi))
    }

    /// Returns `1/self`. Panics if `self` is zero.
    pub fn recip(&self) -> Algebraic {
        if self.is_rational() {
            assert!(!self.lo.is_zero(), "Algebraic::recip: reciprocal of zero");
            return Self::from_rational(self.lo.recip());
        }
        let a = self.reversible_interval();
        Self {
            poly: reverse_poly(&a.poly).monic(),
            lo: a.hi.recip(),
            hi: a.lo.recip(),
        }
    }

    /// Returns `self / rhs`. Panics if `rhs` is zero.
    pub fn div(&self, rhs: &Algebraic) -> Algebraic {
        self.mul(&rhs.recip())
    }

    /// Adds a rational (exact interval shift).
    fn shift(&self, c: &Q) -> Algebraic {
        if c.is_zero() {
            return self.clone();
        }
        if self.is_rational() {
            return Algebraic::from_rational(self.lo.add(c));
        }
        Self {
            poly: compose_shift(&self.poly, c),
            lo: self.lo.add(c),
            hi: self.hi.add(c),
        }
    }

    /// Multiplies by a rational (exact interval scale).
    fn scale(&self, c: &Q) -> Self {
        if c == &Q::ONE {
            return self.clone();
        }
        if c.is_zero() || self.is_rational() {
            return Self::from_rational(self.lo.mul(c));
        }
        let (lo, hi) = if c.is_positive() {
            (self.lo.mul(c), self.hi.mul(c))
        } else {
            let a = self.reversible_interval();
            (a.hi.mul(c), a.lo.mul(c))
        };
        Self {
            poly: compose_scale(&self.poly, c),
            lo,
            hi,
        }
    }

    /// Isolates the unique root of `poly` in the interval given by `interval_fn`
    /// applied to (refined) operand intervals.
    fn combine(
        &self,
        rhs: &Algebraic,
        poly: &P,
        interval_fn: impl Fn(&Algebraic, &Algebraic) -> (Q, Q),
    ) -> Algebraic {
        let sequence = SturmSequence::new(poly);
        let mut a = self.clone();
        let mut b = rhs.clone();
        let mut bits = 8;
        loop {
            // Both operands are irrational, hence strictly inside
            // their intervals. Distinct resultant roots are separated
            // by a positive distance, so refinement must terminate.
            let (lo, hi) = interval_fn(&a, &b);
            if sequence.count_real_roots_in(&lo, &hi) == 1 {
                return Self {
                    poly: sequence.squarefree_part(),
                    lo,
                    hi,
                }
                .normalized(sequence.integer_coefficients());
            }
            a.narrow(bits);
            b.narrow(bits);
            bits *= 2;
        }
    }
}

/// Interval product `[a,b]·[c,d]` = `[min, max]` of the four endpoint products.
fn interval_mul(a: &Q, b: &Q, c: &Q, d: &Q) -> (Q, Q) {
    let ps = [a.mul(c), a.mul(d), b.mul(c), b.mul(d)];
    let mut lo = ps[0].clone();
    let mut hi = ps[0].clone();
    for p in &ps[1..] {
        if *p < lo {
            lo = p.clone();
        }
        if *p > hi {
            hi = p.clone();
        }
    }
    (lo, hi)
}

/// `p(−x)`.
fn compose_neg(p: &P) -> P {
    let mut c = p.coeffs().to_vec();
    for (i, coeff) in c.iter_mut().enumerate() {
        if i % 2 == 1 {
            *coeff = coeff.neg();
        }
    }
    Poly::new(c)
}

/// `p(x − c)` via Horner in the shifted variable.
fn compose_shift(p: &P, c: &Q) -> P {
    // Evaluate p at (x - c): fold from the top, acc = acc*(x-c) + coeff.
    let xmc = Poly::new(alloc::vec![c.neg(), Rational::ONE]); // x - c
    let mut acc = Poly::zero();
    for coeff in p.coeffs().iter().rev() {
        acc = acc.mul(&xmc).add(&Poly::constant(coeff.clone()));
    }
    acc
}

/// `p(x / c)` cleared of denominators (root scales by `c`).
fn compose_scale(p: &P, c: &Q) -> P {
    let mut out = p.coeffs().to_vec();
    let mut factor = Q::ONE;
    for x in out.iter_mut().rev() {
        *x = x.mul(&factor);
        factor = factor.mul(c);
    }
    Poly::new(out)
}

/// Reverses coefficients: `xⁿ·p(1/x)` (root α ↦ 1/α).
fn reverse_poly(p: &P) -> P {
    let mut c = p.coeffs().to_vec();
    c.reverse();
    Poly::new(c)
}

impl PartialEq for Algebraic {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Algebraic {}

impl PartialOrd for Algebraic {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Algebraic {
    fn cmp(&self, other: &Self) -> Ordering {
        if let Some(x) = other.as_rational() {
            return self.cmp_rational(x);
        }
        if let Some(x) = self.as_rational() {
            return other.cmp_rational(x).reverse();
        }
        if self.hi <= other.lo || self.cmp_rational(&other.lo) != Ordering::Greater {
            return Ordering::Less;
        }
        if self.lo >= other.hi || self.cmp_rational(&other.hi) != Ordering::Less {
            return Ordering::Greater;
        }
        // Now both values are in the second isolating interval. Its
        // squarefree polynomial changes sign exactly once there.
        match self.sign_of(&other.poly) {
            0 => Ordering::Equal,
            s if s == eval_sign(&other.poly, &other.hi) => Ordering::Greater,
            _ => Ordering::Less,
        }
    }
}

impl From<Rational> for Algebraic {
    #[inline]
    fn from(r: Rational) -> Algebraic {
        Algebraic::from_rational(r)
    }
}

impl From<Int> for Algebraic {
    #[inline]
    fn from(n: Int) -> Algebraic {
        Algebraic::from_int(n)
    }
}

impl fmt::Display for Algebraic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_rational() {
            return fmt::Display::fmt(&self.lo, f);
        }
        // "root of <poly> in (lo, hi)"
        write!(f, "root of {} in ({}, {})", self.poly, self.lo, self.hi)
    }
}

impl fmt::Debug for Algebraic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Algebraic({self})")
    }
}

macro_rules! alg_binop {
    ($tr:ident, $m:ident, $atr:ident, $am:ident) => {
        impl core::ops::$tr for Algebraic {
            type Output = Algebraic;
            #[inline]
            fn $m(self, rhs: Algebraic) -> Algebraic {
                Algebraic::$m(&self, &rhs)
            }
        }
        impl core::ops::$tr<&Algebraic> for &Algebraic {
            type Output = Algebraic;
            #[inline]
            fn $m(self, rhs: &Algebraic) -> Algebraic {
                Algebraic::$m(self, rhs)
            }
        }
        impl core::ops::$atr for Algebraic {
            #[inline]
            fn $am(&mut self, rhs: Algebraic) {
                *self = Algebraic::$m(self, &rhs);
            }
        }
    };
}

alg_binop!(Add, add, AddAssign, add_assign);
alg_binop!(Sub, sub, SubAssign, sub_assign);
alg_binop!(Mul, mul, MulAssign, mul_assign);
alg_binop!(Div, div, DivAssign, div_assign);

impl core::ops::Neg for Algebraic {
    type Output = Algebraic;
    #[inline]
    fn neg(self) -> Algebraic {
        Algebraic::neg(&self)
    }
}

impl Algebraic {
    /// Returns the nonnegative square root. Panics on negative inputs.
    pub fn sqrt(&self) -> Self {
        self.checked_rootn(2)
            .expect("Algebraic::sqrt: negative radicand")
    }

    /// Exact real nth root. Even indices select the nonnegative root.
    /// A zero index or even root of a negative gives [`crate::Error::Domain`].
    /// For n > 2 the substituted degree is limited to 512 unless the
    /// input is a perfect rational nth power.
    pub fn checked_rootn(&self, n: u32) -> crate::Result<Self> {
        if n == 0 || (n.is_multiple_of(2) && self.signum() < 0) {
            return Err(crate::Error::Domain);
        }
        if n == 1 {
            return Ok(self.clone());
        }
        if let Some(x) = self.as_rational()
            && let (Some(a), Some(b)) = (
                x.numerator().nth_root_exact(n),
                x.denominator().nth_root_exact(n),
            )
        {
            return Ok(Self::from_rational(Q::new(a, b)));
        }
        let k = usize::try_from(n).map_err(|_| crate::Error::ResourceLimit)?;
        let degree = self
            .poly
            .degree()
            .unwrap()
            .checked_mul(k)
            .ok_or(crate::Error::ResourceLimit)?;
        if k > 2 && degree > 512 {
            return Err(crate::Error::ResourceLimit);
        }
        let mut coefficients = alloc::vec![Q::ZERO; degree + 1];
        for (a, c) in coefficients.iter_mut().step_by(k).zip(self.poly.coeffs()) {
            *a = c.clone();
        }
        let p = Poly::new(coefficients);
        if let Some(x) = self.as_rational() {
            // A nonzero rational that isn't a perfect power has one
            // irrational root of its own sign.
            let (lo, hi) = if x.is_positive() {
                (Q::ZERO, x.clone().max(Q::ONE))
            } else {
                (x.clone().min(Q::MINUS_ONE), Q::ZERO)
            };
            return Ok(Self { poly: p, lo, hi });
        }
        // For an odd index, or on the positive half-line for an
        // even index, t ↦ t^n preserves order. Thus the number of
        // distinct roots above this one is unchanged. This also
        // handles spurious zero factors and arbitrarily close roots.
        let above = SturmSequence::new(&self.poly).count_real_roots_greater_than(&self.hi);
        let sequence = SturmSequence::new(&p);
        let index = sequence.real_root_count() - 1 - above;
        let (lo, hi) = sequence.isolate_dyadic_index(index).unwrap();
        // A rational nth root would give a rational input.
        Ok(Self {
            poly: sequence.squarefree_part(),
            lo,
            hi,
        })
    }
}
