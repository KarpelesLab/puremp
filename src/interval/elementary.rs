//! Tight ranges for monotone functions and half-turn trigonometry on
//! finite intervals. Bounds are rounded directly in the output precision.
use super::{DOWN, Interval, UP, fmax, fmin};
use crate::{Error, Float, Int, Result};

macro_rules! monotone {
    ($name:ident,$checked:ident,$decreasing:expr) => {
        #[doc=concat!("Outward-rounded range of [`Float::",stringify!($name),"`] on a finite interval. Both endpoints must be in its domain.")]
        pub fn $checked(&self)->Result<Self>{
            let p=self.finite_precision()?;
            let (a,b)=if $decreasing {(&self.hi,&self.lo)}else{(&self.lo,&self.hi)};
            Ok(Self::new(a.$checked(p,DOWN)?,b.$checked(p,UP)?,p))
        }
        #[doc=concat!("Encloses [`Float::",stringify!($name),"`]. Panics on failure. See [`Self::",stringify!($checked),"`].")]
        pub fn $name(&self)->Self{self.$checked().expect("interval evaluation failed")}
    };
}

// Fold around zero first so an interior extremum at the origin is
// included even when both endpoints have large absolute value.
macro_rules! even_monotone {
    ($name:ident,$checked:ident,$decreasing:expr) => {
        #[doc = concat!("Outward-rounded range of [`Float::", stringify!($name),
            "`] on a finite interval, including its extremum at zero when present.")]
        pub fn $checked(&self) -> Result<Self> {
            let p = self.finite_precision()?;
            let (a, b) = self.magnitudes();
            let (lo, hi) = if $decreasing { (b, a) } else { (a, b) };
            Ok(Self::new(lo.$checked(p, DOWN)?, hi.$checked(p, UP)?, p))
        }
        #[doc = concat!("Encloses [`Float::", stringify!($name), "`]. Panics on failure. See [`Self::",
            stringify!($checked), "`].")]
        pub fn $name(&self) -> Self {
            self.$checked().expect("interval evaluation failed")
        }
    };
}

impl Interval {
    pub(super) fn finite_precision(&self) -> Result<u64> {
        if !self.lo.is_finite() || !self.hi.is_finite() || self.lo > self.hi {
            return Err(Error::Domain);
        }
        if self.precision >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        Ok(self.precision.max(1))
    }

    monotone!(log1p, checked_log1p, false);
    monotone!(log2p1, checked_log2p1, false);
    monotone!(log10p1, checked_log10p1, false);
    monotone!(log2, checked_log2, false);
    monotone!(log10, checked_log10, false);
    monotone!(log1mexp, checked_log1mexp, true);
    monotone!(sigmoid, checked_sigmoid, false);
    monotone!(softplus, checked_softplus, false);
    monotone!(log_sigmoid, checked_log_sigmoid, false);
    monotone!(logit, checked_logit, false);
    monotone!(expm1, checked_expm1, false);
    // exprel(x) = ∫₀¹ exp(tx) dt is strictly increasing.
    monotone!(exprel, checked_exprel, false);
    monotone!(exp2m1, checked_exp2m1, false);
    monotone!(exp10m1, checked_exp10m1, false);
    monotone!(exp2, checked_exp2, false);
    monotone!(exp10, checked_exp10, false);
    monotone!(cbrt, checked_cbrt, false);
    monotone!(recip_sqrt, checked_recip_sqrt, true);
    monotone!(sinh, checked_sinh, false);
    monotone!(tanh, checked_tanh, false);
    monotone!(asinh, checked_asinh, false);
    monotone!(acosh, checked_acosh, false);
    monotone!(atanh, checked_atanh, false);
    monotone!(asin, checked_asin, false);
    monotone!(acos, checked_acos, true);
    monotone!(atan, checked_atan, false);
    monotone!(asinpi, checked_asinpi, false);
    monotone!(acospi, checked_acospi, true);
    monotone!(atanpi, checked_atanpi, false);
    monotone!(erf, checked_erf, false);
    monotone!(erfc, checked_erfc, true);
    monotone!(erfcx, checked_erfcx, true);

    /// Encloses exp(x) − 1 − x. Its derivative exp(x) − 1 changes
    /// sign at zero, where the minimum is exactly zero.
    pub fn checked_expm1mx(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        let zero = Float::zero(p);
        let (a, b) = if self.hi <= zero {
            (&self.hi, &self.lo)
        } else if self.lo >= zero {
            (&self.lo, &self.hi)
        } else {
            let hi = fmax(
                self.lo.checked_expm1mx(p, UP)?,
                self.hi.checked_expm1mx(p, UP)?,
            );
            return Ok(Self::new(zero, hi, p));
        };
        Ok(Self::new(
            a.checked_expm1mx(p, DOWN)?,
            b.checked_expm1mx(p, UP)?,
            p,
        ))
    }

    /// Exponential remainder. See [`Self::checked_expm1mx`].
    pub fn expm1mx(&self) -> Self {
        self.checked_expm1mx().expect("invalid expm1mx interval")
    }

    /// Encloses ln(1 + x) − x on a finite interval above −1, including
    /// its interior maximum of zero if the interval straddles the origin.
    pub fn checked_log1pmx(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        let zero = Float::zero(p);
        // The derivative −x/(1+x) changes from positive to negative.
        let (a, b) = if self.hi <= zero {
            (&self.lo, &self.hi)
        } else if self.lo >= zero {
            (&self.hi, &self.lo)
        } else {
            let lo = fmin(
                self.lo.checked_log1pmx(p, DOWN)?,
                self.hi.checked_log1pmx(p, DOWN)?,
            );
            return Ok(Self::new(lo, zero, p));
        };
        Ok(Self::new(
            a.checked_log1pmx(p, DOWN)?,
            b.checked_log1pmx(p, UP)?,
            p,
        ))
    }

    /// Remainder ln(1 + x) − x. See [`Self::checked_log1pmx`].
    pub fn log1pmx(&self) -> Self {
        self.checked_log1pmx().expect("invalid log1pmx interval")
    }

    fn magnitudes(&self) -> (Float, Float) {
        let (a, b) = (self.lo.abs(), self.hi.abs());
        let lower = if self.contains_zero() {
            Float::zero(self.precision)
        } else {
            fmin(a.clone(), b.clone())
        };
        (lower, fmax(a, b))
    }

    /// Absolute value range for finite endpoints, including zero if present.
    pub fn checked_abs(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        let (lo, hi) = self.magnitudes();
        Ok(Self::new(
            lo.checked_round(p, DOWN)?,
            hi.checked_round(p, UP)?,
            p,
        ))
    }

    /// Absolute value range. See [`Self::checked_abs`] for fallible evaluation.
    pub fn abs(&self) -> Self {
        self.checked_abs().expect("invalid absolute value interval")
    }

    /// Range of x², retaining the dependence between both factors.
    pub fn checked_square(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        let (lo, hi) = self.magnitudes();
        Ok(Self::new(
            lo.checked_mul(&lo, p, DOWN)?,
            hi.checked_mul(&hi, p, UP)?,
            p,
        ))
    }

    /// Square of an interval. See [`Self::checked_square`].
    pub fn square(&self) -> Self {
        self.checked_square().expect("invalid square interval")
    }

    even_monotone!(cosh, checked_cosh, false);
    even_monotone!(coshm1, checked_coshm1, false);
    // f(a)/a = ∫₀¹ f′(ta) dt. For a ≥ 0, cosh is increasing while
    // 1/cosh² and 1/√(1+a²) are decreasing.
    even_monotone!(sinhc, checked_sinhc, false);
    even_monotone!(tanhc, checked_tanhc, true);
    even_monotone!(asinhc, checked_asinhc, true);

    /// Encloses sin(x)/x in radians, with value one at zero. Point
    /// intervals and intervals inside [−4, 4] use directed endpoint
    /// rounding after folding about zero. Farther out, interior extrema
    /// may give wider bounds. Both endpoints must be finite.
    pub fn checked_sinc(&self) -> Result<Self> {
        self.cardinal_sine(false)
    }

    /// Encloses sin(πx)/(πx), with value one at zero. Point intervals
    /// and intervals inside [−5/4, 5/4] use directed endpoint rounding
    /// after folding about zero. Farther out, interior extrema may give
    /// wider bounds. Both endpoints must be finite.
    pub fn checked_sincpi(&self) -> Result<Self> {
        self.cardinal_sine(true)
    }

    /// Cardinal sine in radians. See [`Self::checked_sinc`].
    pub fn sinc(&self) -> Self {
        self.checked_sinc().expect("invalid sinc interval")
    }

    /// Normalized cardinal sine. See [`Self::checked_sincpi`].
    pub fn sincpi(&self) -> Self {
        self.checked_sincpi().expect("invalid sincpi interval")
    }

    fn cardinal_sine(&self, scaled: bool) -> Result<Self> {
        let p = self.finite_precision()?;
        let (a, b) = self.magnitudes();
        // The sign of sinc'(t) for t>0 is that of g=t cos(t)−sin(t).
        // Since g'=−t sin(t), g decreases from zero to π, then
        // increases to g(4π/3)=−2π/3+√3/2 < 0. Both cutoffs are
        // inside that decreasing part of sinc, beyond its first zero.
        let f = if scaled {
            Float::checked_sincpi
        } else {
            Float::checked_sinc
        };
        let cutoff = if scaled {
            Float::from_int_exp(&Int::from(5), -2, 3, DOWN)
        } else {
            Float::from_int(&Int::from(4), 1, DOWN)
        };
        if a == b || b <= cutoff {
            return Ok(Self::new(f(&b, p, DOWN)?, f(&a, p, UP)?, p));
        }

        // The tail has a strictly positive denominator. For a negative
        // numerator its *larger* endpoint gives the upper quotient.
        let tail = Self::new(fmax(a.clone(), cutoff), b, p);
        let divide = |y: &Float, mode| {
            let upper = y.is_sign_negative() == (mode == UP);
            let d = if upper { &tail.hi } else { &tail.lo };
            let q = y.checked_div(d, p, mode)?;
            if scaled {
                q.checked_div(
                    &Float::checked_pi(p, if upper { UP } else { DOWN })?,
                    p,
                    mode,
                )
            } else {
                Ok(q)
            }
        };
        // For long intervals the full sine range avoids reduction of
        // arbitrarily large arguments. It is also safe if the width
        // itself cannot be represented at this precision.
        let period = Float::from_int(&Int::from(if scaled { 2 } else { 8 }), 1, DOWN);
        let wide = match tail.hi.checked_sub(&tail.lo, 3, DOWN) {
            Ok(width) => width >= period,
            Err(Error::Overflow) => true,
            Err(err) => return Err(err),
        };
        let (lo, mut hi) = if wide {
            let bound = divide(&Float::from_int(&Int::ONE, 1, UP), UP)?;
            (bound.neg(), bound)
        } else {
            let (s, c) = if scaled {
                (tail.checked_sinpi()?, tail.checked_cospi()?)
            } else {
                (tail.checked_sin()?, tail.checked_cos()?)
            };
            let lo = divide(&s.lo, DOWN)?;
            let hi = divide(&s.hi, UP)?;
            // t·sinc'(t) = cos(t)−sinc(t). If these ranges are
            // ordered, monotonicity gives the tight endpoint hull.
            if c.hi <= lo {
                return Ok(Self::new(f(&tail.hi, p, DOWN)?, f(&a, p, UP)?, p));
            } else if c.lo >= hi {
                (f(&tail.lo, p, DOWN)?, f(&tail.hi, p, UP)?)
            } else {
                (lo, hi)
            }
        };
        // The decreasing segment ends at the included left tail
        // endpoint, so only its upper bound can enlarge the hull.
        if a < tail.lo {
            hi = fmax(hi, f(&a, p, UP)?);
        }
        Ok(Self::new(lo, hi, p))
    }

    /// Integer powers on finite intervals. A negative power requires
    /// an interval excluding zero. Power zero returns the singleton one.
    pub fn checked_powi(&self, n: i64) -> Result<Self> {
        self.checked_pow_ratio(n, 1)
    }

    /// Outward-rounded real power with a rational exponent. The
    /// denominator must be nonzero. An even reduced denominator
    /// requires a nonnegative interval. A negative exponent on an
    /// interval containing zero gives [`Error::DivisionByZero`].
    /// See [`Float::checked_pow_ratio`] for the rounding budget.
    pub fn checked_pow_ratio(&self, n: i64, d: u32) -> Result<Self> {
        let p = self.finite_precision()?;
        let (n, d) = Float::reduced_power(n, d)?;
        if d.is_multiple_of(2) && self.lo.is_sign_negative() && !self.lo.is_zero() {
            return Err(Error::Domain);
        }
        if n == 0 {
            return Ok(Self::point(Float::from_int(&Int::ONE, p, DOWN)));
        }
        if n < 0 && self.contains_zero() {
            return Err(Error::DivisionByZero);
        }
        let (mut a, mut b) = if n % 2 == 0 {
            self.magnitudes()
        } else {
            (self.lo.clone(), self.hi.clone())
        };
        if n < 0 {
            core::mem::swap(&mut a, &mut b);
        }
        Ok(Self::new(
            a.checked_pow_ratio(n, d, p, DOWN)?,
            b.checked_pow_ratio(n, d, p, UP)?,
            p,
        ))
    }

    /// Range of an integer power. See [`Self::checked_powi`].
    pub fn powi(&self, n: i64) -> Self {
        self.checked_powi(n).expect("invalid power interval")
    }

    /// Fused multiply-add over three finite intervals. Evaluate all four
    /// product corners with one final rounding, preserving cancellation.
    pub fn checked_fma(&self, b: &Self, c: &Self) -> Result<Self> {
        let p = self
            .finite_precision()?
            .max(b.finite_precision()?)
            .max(c.finite_precision()?);
        let mut lo = Float::infinity(p);
        let mut hi = lo.neg();
        for x in [&self.lo, &self.hi] {
            for y in [&b.lo, &b.hi] {
                lo = fmin(lo, x.checked_fma(y, &c.lo, p, DOWN)?);
                hi = fmax(hi, x.checked_fma(y, &c.hi, p, UP)?);
            }
        }
        Ok(Self::new(lo, hi, p))
    }

    /// Fused product and sum. See [`Self::checked_fma`].
    pub fn fma(&self, b: &Self, c: &Self) -> Self {
        self.checked_fma(b, c).expect("invalid interval fma")
    }

    /// Encloses sin(πx), including interior maxima and minima.
    pub fn checked_sinpi(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        self.trig_range(self.half_steps()?, 1, 0, |x, d| x.checked_sinpi(p, d))
    }
    /// Encloses cos(πx), including interior maxima and minima.
    pub fn checked_cospi(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        self.trig_range(self.half_steps()?, 0, 0, |x, d| x.checked_cospi(p, d))
    }
    /// Encloses cos(πx) − 1 on a finite interval, including interior extrema.
    pub fn checked_cospi_m1(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        self.trig_range(self.half_steps()?, 0, -1, |x, d| x.checked_cospi_m1(p, d))
    }
    /// Encloses tan(πx). Any included half-integer pole gives [`Error::Domain`].
    pub fn checked_tanpi(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        let grid = self.half_steps()?;
        if grid[1] || grid[3] {
            return Err(Error::Domain);
        }
        Ok(Self::new(
            self.lo.checked_tanpi(p, DOWN)?,
            self.hi.checked_tanpi(p, UP)?,
            p,
        ))
    }
    /// Sine in half turns. See [`Self::checked_sinpi`].
    pub fn sinpi(&self) -> Self {
        self.checked_sinpi().expect("invalid sinpi interval")
    }
    /// Cosine in half turns. See [`Self::checked_cospi`].
    pub fn cospi(&self) -> Self {
        self.checked_cospi().expect("invalid cospi interval")
    }
    /// Cosine minus one in half turns. See [`Self::checked_cospi_m1`].
    pub fn cospi_m1(&self) -> Self {
        self.checked_cospi_m1().expect("invalid cospi_m1 interval")
    }
    /// Tangent in half turns. See [`Self::checked_tanpi`].
    pub fn tanpi(&self) -> Self {
        self.checked_tanpi().expect("invalid tanpi interval")
    }

    // Return which k mod 4 occur with k/2 in [lo,hi]. No large
    // integer conversion is needed even near the extreme exponents.
    fn half_steps(&self) -> Result<[bool; 4]> {
        if self.lo == self.hi {
            let (k, exact) = half_floor(&self.lo);
            let mut grid = [false; 4];
            grid[k] = exact;
            return Ok(grid);
        }
        let width = self.hi.checked_sub(&self.lo, 4, DOWN)?;
        let one = Float::from_int(&Int::ONE, 2, DOWN);
        if width >= one.ldexp(1) {
            return Ok([true; 4]);
        }
        let (a, exact) = half_floor(&self.lo);
        let (b, _) = half_floor(&self.hi);
        // A width below 2 can cross four successive grid points, in
        // which case the indices agree and the width exceeds 3/2.
        if a == b && width >= one {
            return Ok([true; 4]);
        }
        let mut grid = [false; 4];
        grid[a] = exact;
        for j in 1..=(4 + b - a) % 4 {
            grid[(a + j) % 4] = true;
        }
        Ok(grid)
    }
}

// floor(2x) modulo four and whether 2x is integral.
fn half_floor(x: &Float) -> (usize, bool) {
    let Some(sig) = x.significand() else {
        return (0, true);
    };
    let shift = i128::from(x.exponent().unwrap()) + 1;
    let (k, exact) = if shift >= 2 {
        (0, true)
    } else if shift >= 0 {
        (((sig.as_limbs()[0] << shift) & 3) as usize, true)
    } else {
        let d = (-shift) as u64;
        if d > sig.bit_len() {
            (0, false)
        } else {
            (
                usize::from(sig.bit(d)) + 2 * usize::from(sig.bit(d + 1)),
                sig.trailing_zeros() >= d,
            )
        }
    };
    if x.is_sign_negative() {
        ((4 - k - usize::from(!exact)) % 4, exact)
    } else {
        (k, exact)
    }
}
