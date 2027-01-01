//! Enclose Zχ on a compact interval, including the search for all its zeros.
use super::{B, C, DirichletCharacter, DirichletHardyPlan, Error, Float, Nearest, Request, Result};
use crate::{
    CertifiedZero, Interval,
    complex::certified::{HARDY_BANDS, HardyLine, hardy_band as band},
};
use alloc::vec::Vec;
use core::cell::OnceCell;

struct Line<'a> {
    plan: DirichletHardyPlan<'a>,
    bands: [OnceCell<[u64; 3]>; HARDY_BANDS],
}

impl<'a> Line<'a> {
    fn new(chi: &'a DirichletCharacter, t: &Interval) -> Result<Self> {
        let p = t
            .precision()
            .max(t.lower().precision())
            .max(t.upper().precision());
        Self::with_precision(chi, p)
    }

    fn with_precision(chi: &'a DirichletCharacter, p: u64) -> Result<Self> {
        Ok(Self {
            plan: DirichletHardyPlan::new(chi, p)?,
            bands: core::array::from_fn(|_| OnceCell::new()),
        })
    }
}

impl HardyLine for Line<'_> {
    fn sample(&self, t: &Float, derivative: bool, w: u64) -> Result<B> {
        let s = C::new(Float::from_f64(0.5, 1, Nearest), t.clone());
        if t.is_zero() && self.even() {
            if derivative {
                return Ok(B::integer(0, w));
            }
            return super::super::l_real(self.plan.chi, &s.re, w);
        }
        if derivative {
            Ok(self.plan.bounds(&s, Request::Both, w)?.1)
        } else {
            Ok(self.plan.bounds(&s, Request::Value, w)?.0)
        }
    }

    fn pair(&self, t: &Float, w: u64) -> Result<(B, B)> {
        let s = C::new(Float::from_f64(0.5, 1, Nearest), t.clone());
        if t.is_zero() && self.even() {
            return Ok((
                super::super::l_real(self.plan.chi, &s.re, w)?,
                B::integer(0, w),
            ));
        }
        self.plan.bounds(&s, Request::Both, w)
    }

    fn even(&self) -> bool {
        self.plan.chi.is_real()
    }

    fn bounds(&self, t: &Interval) -> Result<[u64; 3]> {
        let (a, b) = (band(t.lower()), band(t.upper()));
        let first = if t.contains_zero() { 0 } else { a.min(b) };
        let mut out = [0; 3];
        for i in first..=a.max(b) {
            let cell = &self.bands[i];
            let row = match cell.get() {
                Some(row) => *row,
                None => {
                    let row = bounds(self.plan.chi, 1 << i)?;
                    let _ = cell.set(row);
                    row
                }
            };
            for j in 0..3 {
                out[j] = out[j].max(row[j]);
            }
        }
        Ok(out)
    }
}

// Absolute bounds on Z, Z′, Z″ for floor(H/2) ≤ |t| ≤ H. With
// A = θ′(t), D = ∂/∂s, use |Z^(j)| ≤ |(D+A)^j L| for j ≤ 2:
// the extra iθ″Z term is purely imaginary. Apply Euler–Maclaurin
// on each residue class beyond N = kq. The integral terms cancel
// because Σχ(a) = 0. The boundary coefficients for derivative order
// m=0..3 have magnitudes ≤ |B_{m+1}(a/q)| q^m/(m+1)! per class.
// The corresponding Bernoulli bounds are 1/2, 1/6, 1/20, 1/30.
fn bounds(chi: &DirichletCharacter, h: u64) -> Result<[u64; 3]> {
    debug_assert!(!chi.is_principal());
    let p = 64;
    let f = |x| B::integer(x, p).lo;
    let num = |x| Interval::point(f(x));
    let q = chi.modulus() as u64;
    let k = (h + 4).div_ceil(4);
    let n = k * q;
    // The trigamma series on Re z > 0 gives θ″(t) > 0 for t>0,
    // and θ′ is even for all χ. Only the conductor and parity enter.
    let scale = super::arch_log(chi.modulus(), false, p)?;
    let slope = |t| -> Result<B> {
        let s = C::new(Float::from_f64(0.5, 1, Nearest), f(t));
        let x = super::half_shift(&s, chi.parity(), p)?;
        super::digamma_bounds(&x, p)?
            .0
            .add(&scale)
            .div(&B::integer(2, p))
    };
    let a = Interval::new(slope(h / 2)?.lo, slope(h)?.hi, p);
    let mut total = [num(0), num(0), num(0)];
    let mut add = |weight: Interval, d: Interval| {
        let w1 = weight.mul(&d);
        total[0] = total[0].add(&weight);
        total[1] = total[1].add(&w1);
        total[2] = total[2].add(&w1.mul(&d));
    };
    // Sum n^(−1/2) |log n − A|^j in short geometric blocks.
    let mut l = 1;
    while l <= n {
        let r = (l + (l / 4).max(1) - 1).min(n);
        let d = Interval::new(f(l), f(r), p).checked_ln()?.sub(&a).abs();
        add(num(r - l + 1).div(&num(l).sqrt()), d);
        l = r + 1;
    }
    // |s+j| ≤ B = H+4 for j<4. Applying D+A up to twice to
    // (s)_m N^(−s−m) costs at most |log N − A| + m/B per step
    // relative to the majorant B^m N^(−1/2−m), by the product rule.
    let b = num(h + 4);
    let d = num(n).checked_ln()?.sub(&a).abs();
    let ratio = b.div(&num(k));
    let mut weight = num(q).div(&num(n).sqrt());
    for (m, den) in [2, 12, 120, 720].into_iter().enumerate() {
        add(weight.div(&num(den)), d.add(&num(m as u64).div(&b)));
        weight = weight.mul(&ratio);
    }
    // Remainder per class bounded by q³ B⁴/720 times the integral
    // of x^(−9/2) from N. With this weight the normalized second
    // moment of log(x/N) is 8/49 < 1/4, so its L² norm is < 1/2.
    add(
        weight.mul(&num(k)).div(&num(2520)),
        d.add(&num(4).div(&b)).add(&num(1).div(&num(2))),
    );
    let mut out = [0; 3];
    for (x, sum) in out.iter_mut().zip(total) {
        *x = sum
            .upper()
            .ceil()
            .and_then(|n| n.to_u64())
            .filter(|n| *n < 1 << 48)
            .ok_or(Error::ResourceLimit)?;
    }
    Ok(out)
}

impl DirichletCharacter {
    pub(crate) fn verify_hardy_brackets(&self, brackets: &[Interval], p: u64) -> Result<()> {
        if self.modulus() == 1 {
            return Interval::verify_hardy_brackets(brackets, p);
        }
        Line::with_precision(self, p)?.verify(brackets, p)
    }

    /// Enclose the real Hardy function throughout a finite height interval
    /// in [−65536,65536]. Requires a primitive character and at most 8160
    /// bits of input precision. Wide intervals may give coarse bounds.
    pub fn checked_hardy_z_interval(&self, t: &Interval) -> Result<Interval> {
        if self.modulus() == 1 {
            return t.checked_hardy_z();
        }
        Line::new(self, t)?.range(t, false)
    }

    /// Enclose the height derivative throughout the interval. See
    /// [`Self::checked_hardy_z_interval`] for limits.
    pub fn checked_hardy_z_derivative_interval(&self, t: &Interval) -> Result<Interval> {
        if self.modulus() == 1 {
            return t.checked_hardy_z_derivative();
        }
        Line::new(self, t)?.range(t, true)
    }

    /// Certify a zero of L(1/2+it,χ) in a sign-changing bracket. The
    /// returned uniqueness flag concerns only the refined enclosure.
    /// See [`Interval::newton_root`] for the tolerance and evaluation budget.
    pub fn hardy_z_zero(
        &self,
        t: &Interval,
        tolerance: &Float,
        budget: usize,
    ) -> Result<CertifiedZero> {
        if self.modulus() == 1 {
            return t.hardy_z_zero(tolerance, budget);
        }
        Line::new(self, t)?.zero(t, tolerance, budget)
    }

    /// Isolate every zero of L(1/2+it,χ) in the closed height interval.
    /// Success proves each zero is simple and the sorted, disjoint list
    /// covers the critical line in the given window. No assertion is
    /// made about zeros away from the line.
    ///
    /// The input limits are those of [`Self::checked_hardy_z_interval`].
    /// See [`Interval::hardy_z_zeros`] for accuracy, budget and error behavior.
    /// Each search caches derivative bounds in dyadic height bands.
    pub fn hardy_z_zeros(
        &self,
        t: &Interval,
        tolerance: &Float,
        budget: usize,
    ) -> Result<Vec<Interval>> {
        if self.modulus() == 1 {
            return t.hardy_z_zeros(tolerance, budget);
        }
        Line::new(self, t)?.zeros(t, tolerance, budget)
    }
}
