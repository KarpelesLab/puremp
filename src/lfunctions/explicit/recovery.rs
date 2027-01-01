//! Isolate a single term in the explicit formula with a compact spline.
use super::{
    B, Complex, DirichletZeroTable, Down, Error, Float, Int, Interval, Result, Up, ZetaZeroTable,
    bounds, finish, phase_bounds,
    weil::{pow, sqrt},
    work,
};

use alloc::borrow::Cow;

mod identify;
use crate::lfunctions::{DirichletCharacter, MangoldtCoefficient, von_mangoldt};

/// Enclosure of a single von Mangoldt coefficient recovered from zeros.
/// The components are scaled so that the target is Λ(m) or χ(m)Λ(m).
/// The trivial-zero contribution includes its own infinite remainder.
#[derive(Clone, Debug)]
pub struct MangoldtRecovery {
    index: u64,
    character_order: usize,
    pole: Interval,
    trivial: Interval,
    zeros: Complex<Interval>,
    tail: Float,
    value: Complex<Interval>,
}

impl MangoldtRecovery {
    /// Contribution from the pole at one. Zero for nonprincipal characters.
    pub fn pole(&self) -> &Interval {
        &self.pole
    }

    /// Sum over the trivial zeros, including the one at zero for a
    /// nonprincipal even character. Subtract this term from the pole.
    pub fn trivial_zeros(&self) -> &Interval {
        &self.trivial
    }

    /// Weighted transform of all stored zeros. For zeta this includes
    /// the negative ordinates by reflection.
    pub fn zeros(&self) -> &Complex<Interval> {
        &self.zeros
    }

    /// Upper bound on the absolute contribution of all other nontrivial
    /// zeros, with multiplicities. This includes any zeros off the line.
    pub fn zero_tail(&self) -> &Float {
        &self.tail
    }

    /// Enclosure after subtracting both zero sums from the pole and
    /// accounting for the tail. Real characters have zero imaginary part.
    pub fn value(&self) -> &Complex<Interval> {
        &self.value
    }
}

/// Reusable spectral data for recovering Λ(m) or χ(m)Λ(m) directly
/// from a finite zero table. Stores the missing reciprocal mass once.
/// The table may have gaps. A certified cutoff improves the error bound.
///
/// Create with [`ZetaZeroTable::mangoldt_plan`] or
/// [`DirichletZeroTable::mangoldt_plan`].
#[doc = include_str!("../../../docs/coefficient_recovery.md")]
#[derive(Clone, Debug)]
pub struct MangoldtPlan<'a> {
    character: Option<Cow<'a, DirichletCharacter>>,
    ordinates: Cow<'a, [Interval]>,
    p: u64,
    // R and d=1 for zeta, R/3 and d=4 for the logarithmic
    // derivative at 2. Independent of pairing the stored ordinates.
    mass: Float,
    d: u64,
    height: Float,
    reflect: bool,
    character_order: usize,
    first_trivial: u64,
}

impl ZetaZeroTable {
    /// Prepare certified coefficient recovery using both signs of each ordinate.
    pub fn mangoldt_plan(&self) -> Result<MangoldtPlan<'_>> {
        let w = work(self.precision())?;
        let mass = self.mass(w)?;
        Ok(MangoldtPlan {
            character: None,
            ordinates: Cow::Borrowed(self.ordinates()),
            p: self.precision(),
            mass: mass.hi,
            d: 1,
            height: lower_height(self.complete_through(), w),
            reflect: true,
            character_order: 1,
            first_trivial: 2,
        })
    }
}

impl DirichletZeroTable<'_> {
    /// Prepare certified recovery for the table's primitive character.
    /// Uses signed heights, including for nonreal characters.
    pub fn mangoldt_plan(&self) -> Result<MangoldtPlan<'_>> {
        let w = work(self.precision())?;
        let chi = self.character();
        let (ordinates, reflect) = super::paired(self.ordinates(), chi.is_real());
        Ok(MangoldtPlan {
            character: Some(Cow::Borrowed(chi)),
            ordinates: Cow::Borrowed(ordinates),
            p: self.precision(),
            mass: self.mass(w)?.div(&B::integer(3, w))?.hi,
            d: 4,
            height: lower_height(self.complete_through(), w),
            reflect,
            character_order: chi.order(),
            first_trivial: if chi.modulus() == 1 {
                2
            } else {
                chi.parity() as u64
            },
        })
    }
}

fn lower_height(t: Option<&Float>, w: u64) -> Float {
    t.map_or_else(|| Float::zero(w), |h| h.round(w, Down))
}

// n independent uniforms on [−u,u], normalized to height one.
// At the center the probability density is E/(2u(n−1)!), where E
// is the central Eulerian number of row n−1. Compute E exactly.
fn normalization(n: u32, u: &B) -> Result<B> {
    let w = u.lo.precision();
    let n = u64::from(n);
    let mut e = Int::ZERO;
    for i in 0..n / 2 {
        let term = Int::binomial(n, i).mul(&Int::from(n / 2 - i).pow(n - 1));
        if i % 2 == 0 {
            e += term;
        } else {
            e -= term;
        }
    }
    let enclose = |x: &Int| B::at(|m| Ok(Float::from_int(x, w, m)));
    u.add(u)
        .mul(&enclose(&Int::factorial(n - 1))?)?
        .div(&enclose(&e)?)
}

struct Window {
    m: B,
    n: u32,
    u: B,
    area: B,
    spread: B,
}

impl Window {
    fn new(m: u64, n: u32, w: u64) -> Result<Self> {
        if m < 2 || n < 2 || !n.is_multiple_of(2) {
            return Err(Error::Domain);
        }
        if n > 256 {
            return Err(Error::ResourceLimit);
        }
        let m = B::integer(m, w);
        let one = B::integer(1, w);
        let step = one.div(&m)?;
        // log1p keeps even the narrowest window away from zero.
        let delta = B {
            lo: step.lo.checked_log1p(w, Down)?,
            hi: step.hi.checked_log1p(w, Up)?,
        };
        let u = delta.div(&B::integer(u64::from(n), w))?;
        Ok(Self {
            m,
            n,
            area: normalization(n, &u)?,
            u,
            spread: one.add(&step),
        })
    }

    // Put y = u |γ|, z = u/2. For |a| ≤ z we have
    // sinh²(a) ≤ z²/(1−z²) = r, by sinh(z) ≤ z cosh(z).
    // Thus |sinhc(a+iy)|² ≤ min(1+r, (sin²(y)+r)/y²).
    // Bound (d+(y/u)²) |sinhc|^n for all omitted ordinates.
    fn envelope(&self, plan: &MangoldtPlan<'_>) -> Result<Float> {
        let w = self.m.lo.precision();
        let num = |v| B::integer(v, w);
        let one = num(1);
        let u2 = self.u.mul(&self.u)?;
        let r = u2.div(&num(4).sub(&u2))?;
        let d = num(plan.d);
        let lower = self.u.mul(&B::point(&plan.height))?.lo;
        let full = one.add(&r);

        // If |sinhc|² ≤ g and y² |sinhc|² ≤ b, the desired
        // majorant is (d g + b/u²) g^(n/2−1), also for n = 2.
        let at = |g: &B, b: &B| -> Result<Float> {
            Ok(d.mul(g)?
                .add(&b.div(&u2)?)
                .mul(&pow(g, self.n / 2 - 1)?)?
                .hi)
        };
        if lower <= one.lo {
            return at(&full, &full);
        }
        let x = B::point(&lower);
        let x2 = x.mul(&x)?;
        let generic = full.div(&x2)?;
        if lower >= num(5).lo {
            return at(&generic, &full);
        }

        // From π onward, |sinc y|² ≤ 1/(1+4.48²). Each extremum
        // solves tan y = y and has square 1/(1+y²). The first is
        // past 4.48 since tan(3π/2−4.48) > 0.23 > 1/4.48.
        let pi = B::at(|m| Float::checked_pi(w, m))?;
        let side = num(625).div(&num(13169))?.add(&r.div(&pi.mul(&pi)?)?);
        let later = at(
            if side.hi < generic.hi {
                &side
            } else {
                &generic
            },
            &full,
        )?;
        if lower >= pi.hi {
            return Ok(later);
        }

        // On [x,π], sinc² y and r/y² decrease. After π/2 we can
        // bound sin² y by sin² x in the second factor as well.
        let s = if lower <= pi.lo {
            lower.checked_sin(w, Up)?
        } else {
            pi.hi.sub(&lower, w, Up)
        };
        let s = B::point(&s);
        let peak = s.mul(&s)?.add(&r);
        let b = if lower >= pi.hi.checked_ldexp(-1)? {
            &peak
        } else {
            &full
        };
        let first = at(&peak.div(&x2)?, b)?;
        Ok(if first > later { first } else { later })
    }

    // Pair ρ=β+iγ with 1−conj(ρ), giving identical absolute
    // sinhc factors and m^β + m^(1−β) ≤ m+1. The two reciprocal
    // masses add to at least 1/(1+γ²) for zeta or 3/(4+γ²)
    // for the character sum. A zero on the line counts half a pair.
    fn tail(&self, plan: &MangoldtPlan<'_>) -> Result<Float> {
        let one = B::integer(1, self.m.lo.precision());
        Ok(self
            .m
            .add(&one)
            .mul(&self.area)?
            .mul(&B::point(&plan.mass))?
            .mul(&B::point(&self.envelope(plan)?))?
            .hi)
    }

    // At −j, after scaling by sqrt(m), the transform is
    // C m^(−j) sinhc((j+1/2)u)^n. Advance sinh and cosh by 2u,
    // using only additions of positive terms. After j, majorize
    // sinhc(x) by exp(x) to get a geometric tail of ratio (exp(nu)/m)^2.
    fn trivial_and_pole(&self, first: u64) -> Result<(B, B)> {
        let w = self.m.lo.precision();
        let num = |x| B::integer(x, w);
        let one = num(1);
        let two = num(2);
        let mut x = self.u.div(&two)?;
        let hyperbolic = |t: &B| -> Result<(B, B)> {
            Ok((
                B {
                    lo: t.lo.checked_sinh(w, Down)?,
                    hi: t.hi.checked_sinh(w, Up)?,
                },
                B {
                    lo: t.lo.checked_cosh(w, Down)?,
                    hi: t.hi.checked_cosh(w, Up)?,
                },
            ))
        };
        let (mut s, mut c) = hyperbolic(&x)?;
        let pole = if first == 2 {
            self.m.mul(&pow(&s.div(&x)?, self.n)?)?
        } else {
            num(0)
        };
        if first != 0 {
            x = x.mul(&num(1 + 2 * first))?;
            (s, c) = hyperbolic(&x)?;
        }
        let dx = self.u.add(&self.u);
        let (ds, dc) = hyperbolic(&dx)?;
        let r = self.spread.div(&self.m)?;
        let ratio = r.mul(&r)?;
        let mut remainder = sqrt(&self.spread, w)?
            .mul(&pow(&r, first as u32)?)?
            .div(&one.sub(&ratio))?;
        let mut weight = one.div(&pow(&self.m, first as u32)?)?;
        let step = one.div(&self.m.mul(&self.m)?)?;
        let mut total = num(0);
        let target = one.lo.checked_ldexp(-(w as i64))?;
        while remainder.hi > target {
            total = total.add(&weight.mul(&pow(&s.div(&x)?, self.n)?)?);
            (s, c) = (s.mul(&dc)?.add(&c.mul(&ds)?), c.mul(&dc)?.add(&s.mul(&ds)?));
            x = x.add(&dx);
            weight = weight.mul(&step)?;
            remainder = remainder.mul(&ratio)?;
        }
        total.hi = total.hi.add(&remainder.hi, w, Up);
        Ok((self.area.mul(&total)?, self.area.mul(&pole)?))
    }

    fn zeros(&self, plan: &MangoldtPlan<'_>) -> Result<(B, B)> {
        let w = self.m.lo.precision();
        let log = B::at(|m| self.m.lo.checked_ln(w, m))?;
        let zero = B::integer(0, w);
        let (mut re, mut im) = (zero.clone(), zero.clone());
        for t in plan.ordinates.iter() {
            let t = bounds(t, w);
            let arg = self.u.mul(&t)?;
            // sinc(x) = integral_0^1 cos(tx) dt, so |sinc'| ≤ 1/2.
            let radius = arg.hi.sub(&arg.lo, w, Up).checked_ldexp(-1)?;
            // The successor of the downward rounding encloses the point
            // value. Only one argument reduction is needed per zero.
            let lo = arg.lo.checked_sinc(w, Down)?;
            let hi = if arg.lo.is_zero() {
                lo.clone()
            } else {
                lo.next_up()
            };
            let sinc = B { lo, hi }.widen(&radius);
            let weight = pow(&sinc, self.n)?;
            let (c, s) = phase_bounds(&t.mul(&log)?, w)?;
            re = re.add(&c.mul(&weight)?);
            if !plan.reflect {
                im = im.add(&s.mul(&weight)?);
            }
        }
        if plan.reflect {
            re = re.add(&re);
        }
        let scale = sqrt(&self.m, w)?.mul(&self.area)?;
        Ok((re.mul(&scale)?, im.mul(&scale)?))
    }
}

impl MangoldtPlan<'_> {
    /// Detach the plan from its source table. Copies borrowed ordinates
    /// once and moves the precomputed remainder bounds.
    pub fn into_owned(self) -> MangoldtPlan<'static> {
        MangoldtPlan {
            character: self.character.map(|chi| Cow::Owned(chi.into_owned())),
            ordinates: Cow::Owned(self.ordinates.into_owned()),
            p: self.p,
            mass: self.mass,
            d: self.d,
            height: self.height,
            reflect: self.reflect,
            character_order: self.character_order,
            first_trivial: self.first_trivial,
        }
    }

    /// Suggest an even order between 2 and 256. With a certified
    /// cutoff T, approximate the minimizer of (n / (T δ))^n at
    /// T δ / e, where δ = log(1 + 1/m). This heuristic affects
    /// sharpness and work only. Without a cutoff it returns 2.
    pub fn suggested_order(&self, m: u64) -> Result<u32> {
        if m < 2 {
            return Err(Error::Domain);
        }
        let one = B::integer(1, 64);
        let step = one.div(&B::integer(m, 64))?.lo;
        let delta = step.checked_log1p(64, Down)?.to_f64();
        let n = self.height.to_f64() * delta / core::f64::consts::E;
        Ok(2 * (((n + 1.) * 0.5) as u32).clamp(1, 128))
    }

    /// Recover an individual coefficient at the suggested order.
    pub fn recover_auto(&self, m: u64) -> Result<MangoldtRecovery> {
        self.recover(m, self.suggested_order(m)?)
    }

    /// Find the exact coefficient, using direct arithmetic when the
    /// spectral enclosure cannot decide. [`MangoldtCoefficient::source`]
    /// records which method established the answer. For a purely
    /// spectral decision use [`MangoldtRecovery::identify`] instead.
    /// Accepts m ≥ 1. The value at one is determined arithmetically.
    pub fn resolve(&self, m: u64) -> Result<MangoldtCoefficient> {
        if m >= 2 {
            match self.recover_auto(m).and_then(|v| v.identify()) {
                Ok(Some(c)) => return Ok(c),
                Ok(None) | Err(Error::ResourceLimit) => {}
                Err(e) => return Err(e),
            }
        }
        self.character
            .as_deref()
            .map_or_else(|| von_mangoldt(m), |c| c.von_mangoldt(m))
    }

    /// Upper bound on the omitted nontrivial zeros for [`Self::recover`].
    /// Does not evaluate the transform on the stored ordinates.
    pub fn zero_tail_bound(&self, m: u64, order: u32) -> Result<Float> {
        Ok(Window::new(m, order, work(self.p)?)?
            .tail(self)?
            .round(self.p, Up))
    }

    /// Recover Λ(m) for zeta or χ(m)Λ(m) for a primitive character.
    /// The compact support isolates m without evaluating a prime sum.
    /// Requires m ≥ 2 and even order in 2..=256. A wide enclosure is
    /// possible, especially without a certified cutoff.
    pub fn recover(&self, m: u64, order: u32) -> Result<MangoldtRecovery> {
        let p = self.p;
        let kernel = Window::new(m, order, work(p)?)?;
        let tail = kernel.tail(self)?;
        let (trivial, pole) = kernel.trivial_and_pole(self.first_trivial)?;
        let (re, im) = kernel.zeros(self)?;
        let value = Complex::new(
            finish(&pole.sub(&trivial).sub(&re).widen(&tail), p),
            if self.character_order <= 2 {
                Interval::point(Float::zero(p))
            } else {
                finish(&im.neg().widen(&tail), p)
            },
        );
        Ok(MangoldtRecovery {
            index: m,
            character_order: self.character_order,
            pole: finish(&pole, p),
            trivial: finish(&trivial, p),
            zeros: Complex::new(finish(&re, p), finish(&im, p)),
            tail: tail.round(p, Up),
            value,
        })
    }
}
