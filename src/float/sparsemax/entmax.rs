//! The 3/2-entmax solution belongs to a single quadratic extension.
use super::*;
use crate::{float::stable::refine_batch, special::bounds::Bounds as B};

struct Radical {
    d: Int,
    integer: Option<Int>,
}

impl Radical {
    fn new(s: &Support) -> Self {
        // Σ(h−gᵢ)² = 4u² on the support gives kh = S + √D.
        let d =
            s.u.square()
                .mul_u64(4)
                .sub(&s.squares)
                .mul_u64(s.k())
                .add(&s.sum.square());
        debug_assert!(d.is_positive());
        Self {
            integer: d.sqrt_exact(),
            d,
        }
    }

    fn evaluate<T>(
        &self,
        p: u64,
        m: RoundingMode,
        mut f: impl FnMut(&Eval<'_>) -> Result<Option<T>>,
    ) -> Result<T> {
        let d = exact(&self.d);
        refine_batch(p, |w| {
            let root = if self.integer.is_none() {
                Some(B::at(|r| d.checked_sqrt(w, r))?)
            } else {
                None
            };
            f(&Eval {
                rad: self,
                root,
                p,
                m,
            })
        })
    }
}

struct Eval<'a> {
    rad: &'a Radical,
    root: Option<B>,
    p: u64,
    m: RoundingMode,
}

impl Eval<'_> {
    // Round (a + b√D)/c, c > 0. A perfect square or b = 0 gives a
    // rational result. Otherwise both dyadic bounds are strict.
    fn round(&self, a: &Int, b: &Int, c: &Int) -> Result<Option<Float>> {
        let denominator = exact(c);
        if b.is_zero() {
            return exact(a).checked_div(&denominator, self.p, self.m).map(Some);
        }
        if let Some(root) = &self.rad.integer {
            return exact(&a.add(&b.mul(root)))
                .checked_div(&denominator, self.p, self.m)
                .map(Some);
        }
        let t = self.root.as_ref().unwrap().mul(&B::point(&exact(b)))?;
        let den = B::point(&denominator);
        let value = if a.is_negative() != b.is_negative()
            && !a.is_zero()
            && (2 * a.bit_len()).abs_diff(2 * b.bit_len() + self.rad.d.bit_len()) <= 6
        {
            // With opposing, comparable terms, multiply by the
            // conjugate and do the cancellation entirely in integers.
            let mut numerator = a.square().sub(&b.square().mul(&self.rad.d));
            let mut factor = t.neg().add(&B::point(&exact(a)));
            if a.is_negative() {
                numerator = numerator.neg();
                factor = factor.neg();
            }
            let divisor = factor.mul(&den)?;
            let n = exact(&numerator);
            let w = divisor.lo.precision();
            B::at(|r| {
                let high = numerator.is_negative() == (r == RoundingMode::TowardPositive);
                n.checked_div(if high { &divisor.hi } else { &divisor.lo }, w, r)
            })?
        } else {
            t.add(&B::point(&exact(a))).div(&den)?
        };
        let lo = value.lo.checked_round(self.p, self.m)?;
        let hi = value.hi.checked_round(self.p, self.m)?;
        if lo == hi {
            return Ok(Some(lo));
        }
        if lo.is_zero()
            || hi.is_zero()
            || lo.is_sign_negative() != hi.is_sign_negative()
            || lo.next_up() != hi
        {
            return Ok(None);
        }
        // Compare the exact irrational result with the single
        // intervening breakpoint. Extremely close inputs need no
        // extra square-root precision and cannot tie a dyadic.
        use RoundingMode::*;
        let mid;
        let breakpoint = match self.m {
            Nearest => {
                mid = lo.checked_midpoint(&hi, self.p + 1, Nearest)?;
                &mid
            }
            TowardPositive => &lo,
            TowardNegative => &hi,
            TowardZero if lo.is_sign_negative() => &lo,
            AwayFromZero if !lo.is_sign_negative() => &lo,
            TowardZero | AwayFromZero => &hi,
        };
        Ok(Some(if self.above(a, b, c, breakpoint) {
            hi
        } else {
            lo
        }))
    }

    fn above(&self, a: &Int, b: &Int, c: &Int, y: &Float) -> bool {
        // Determine sign(a − c y + b√D) by clearing the binary
        // denominator of y and comparing squares only for unlike signs.
        let sig = y.significand().unwrap();
        let tz = sig.trailing_zeros();
        let e = i128::from(y.exponent().unwrap()) + i128::from(tz);
        let shift = (-e).max(0) as u64;
        let z = Int::from_sign_magnitude(y.sign(), sig.shr(tz)).mul_2k(e.max(0) as u64);
        let diff = a.mul_2k(shift).sub(&c.mul(&z));
        if diff.is_zero() || diff.is_negative() == b.is_negative() {
            return b.is_positive();
        }
        let larger = diff.square() > b.square().mul(&self.rad.d).mul_2k(2 * shift);
        larger == diff.is_positive()
    }
}

impl Support {
    fn a(&self, i: usize) -> Int {
        self.sum.sub(&self.gap(i).mul_u64(self.k()))
    }

    fn entmax(
        &self,
        target: Option<usize>,
        output: bool,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Float, Vec<Float>)> {
        let root = Radical::new(self);
        let ku = self.u.mul_u64(self.k());
        let den = ku.square().mul_u64(4);
        root.evaluate(p, m, |eval| {
            let mut out = if output {
                Float::zeros(self.x.len(), p)
            } else {
                Vec::new()
            };
            if output && let Some(j) = target {
                out[j] = Float::from_int(&Int::MINUS_ONE, p, m);
            }
            let mut cubes = Int::ZERO;
            for group in self.groups(target) {
                let i = group[0];
                let a = self.a(i);
                let square = a.square();
                if target.is_some() {
                    if group.len() == 1 {
                        cubes.addmul(&a, &square);
                    } else {
                        cubes.addmul(&a.mul_u64(group.len() as u64), &square);
                    }
                }
                if output {
                    // pᵢ = (aᵢ + √D)²/(2ku)². Subtract the target
                    // before rounding, including near probability one.
                    let mut n = square.add(&root.d);
                    if target == Some(i) {
                        n -= &den;
                    }
                    let Some(value) = eval.round(&n, &a.mul_u64(2), &den)? else {
                        return Ok(None);
                    };
                    out[i] = value;
                    for &j in &group[1..] {
                        out[j] = out[i].clone();
                    }
                }
            }
            let loss = if let Some(j) = target {
                // The loss equals (g_y−h)/u + 4/3 + 2 Σ pᵢ^(3/2)/3.
                // Expand the cubes using Σ aᵢ = 0 and
                // Σ aᵢ² = k(4ku²−D) to collect a single radical.
                let linear = ku.mul_u64(4).sub(&self.a(j).mul_u64(3));
                let a = linear.mul(&den).add(&cubes);
                let b = root.d.mul_u64(self.k()).mul_u64(2).neg();
                let c = den.mul(&ku).mul_u64(3);
                let Some(value) = eval.round(&a, &b, &c)? else {
                    return Ok(None);
                };
                value
            } else {
                Float::zero(p)
            };
            Ok(Some((loss, out)))
        })
    }

    fn entmax_jvp(&self, direction: &[Float], p: u64, m: RoundingMode) -> Result<Vec<Float>> {
        if direction.len() != self.x.len() {
            return Err(Error::Domain);
        }
        let e = scale(direction, None)?;
        let v = align(direction, e)?;
        let root = Radical::new(self);
        let k = self.k();
        let mut total = Int::ZERO;
        let mut moment = Int::ZERO;
        for &i in self.active() {
            total += &v[i];
            moment.addmul(&self.a(i), &v[i]);
        }
        let c = self.u.mul(&root.d).mul_u64(k).mul_u64(k).mul_u64(2);
        root.evaluate(p, m, |eval| {
            let mut out = Float::zeros(self.x.len(), p);
            for &i in self.active() {
                // With sᵢ = √pᵢ the Jacobian is diag(s) − s sᵀ/Σs.
                // Rationalize the denominator using Σs = √D/(2u).
                let a = self.a(i);
                let b = v[i].mul_u64(k).sub(&total);
                let num = root.d.mul(&a.mul(&b).sub(&moment));
                let coeff = root.d.mul(&b).sub(&a.mul(&moment));
                let Some(value) = eval.round(&num, &coeff, &c)? else {
                    return Ok(None);
                };
                out[i] = value.checked_ldexp(e)?;
            }
            Ok(Some(out))
        })
    }
}

impl Float {
    /// 1.5-entmax probabilities max((xᵢ − τ)/2, 0)². The threshold
    /// makes the exact probabilities sum to one. The support is
    /// selected exactly, with the limits of [`Self::checked_sparsemax`].
    pub fn checked_entmax15(xs: &[Self], p: u64, m: RoundingMode) -> Result<Vec<Self>> {
        let p = precision(p)?;
        Support::new(xs, Kind::Entmax15)?
            .entmax(None, true, p, m)
            .map(|(_, row)| row)
    }

    /// 1.5-entmax Jacobian-vector product. For sᵢ = √pᵢ the
    /// Jacobian is diag(s) − s sᵀ/Σs. It is symmetric and remains
    /// defined at support changes.
    pub fn checked_entmax15_jvp(
        xs: &[Self],
        v: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        let p = precision(p)?;
        Support::new(xs, Kind::Entmax15)?.entmax_jvp(v, p, m)
    }

    /// Fenchel–Young loss for 1.5-entmax and a zero-based target
    /// class, using the regularizer 4(Σ pᵢ^(3/2) − 1)/3.
    pub fn checked_entmax15_loss(
        xs: &[Self],
        target: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        let p = precision(p)?;
        for_target(xs, target, Kind::Entmax15)?
            .entmax(Some(target), false, p, m)
            .map(|(loss, _)| loss)
    }

    /// 1.5-entmax loss with logit gradient entmax15(xs) − e_target.
    /// Both outputs are evaluated before their final rounding.
    pub fn checked_entmax15_loss_with_gradient(
        xs: &[Self],
        target: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>)> {
        let p = precision(p)?;
        for_target(xs, target, Kind::Entmax15)?.entmax(Some(target), true, p, m)
    }
}
