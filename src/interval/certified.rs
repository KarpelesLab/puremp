//! Outward rounding of elementary functions. A quarter-turn index is
//! established independently of the rounded endpoint values.

use super::{DOWN, Interval, UP, fmax, fmin};
use crate::{Error, Float, Int, Result};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Function {
    Exp,
    Ln,
    Sin,
    Cos,
    Cosm1,
    Tan,
}

macro_rules! interval_function {
    ($name:ident, $checked:ident, $limited:ident, $kind:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Panics on a domain error or if the enclosure cannot be certified.
        /// Use the checked variant for fallible evaluation.
        pub fn $name(&self) -> Self {
            self.$checked().expect("interval evaluation failed")
        }

        #[doc = $doc]
        ///
        /// Returns [`Error::Domain`] for invalid intervals or domain errors,
        /// [`Error::Overflow`] for exponent overflow, or [`Error::ResourceLimit`]
        /// if the enclosure needs more than `precision + 4096` working bits.
        pub fn $checked(&self) -> Result<Self> {
            self.$limited(self.precision.max(1).saturating_add(4096))
        }

        #[doc = $doc]
        ///
        /// Every rounding and range-reduction decision must be certified
        /// within `max_work_bits` fractional bits, or the evaluation returns
        /// [`Error::ResourceLimit`]. This does not limit total memory usage.
        pub fn $limited(&self, max_work_bits: u64) -> Result<Self> {
            self.enclose(Function::$kind, max_work_bits)
        }
    };
}

impl Interval {
    interval_function!(
        exp,
        checked_exp,
        checked_exp_with_limit,
        Exp,
        "Encloses the exponential. The limit at negative infinity is zero."
    );
    interval_function!(
        ln,
        checked_ln,
        checked_ln_with_limit,
        Ln,
        "Encloses the natural logarithm. The lower endpoint must be strictly positive."
    );
    interval_function!(
        sin,
        checked_sin,
        checked_sin_with_limit,
        Sin,
        "Encloses the sine in radians, including interior maxima and minima."
    );
    interval_function!(
        cos,
        checked_cos,
        checked_cos_with_limit,
        Cos,
        "Encloses the cosine in radians, including interior maxima and minima."
    );
    interval_function!(
        cosm1,
        checked_cosm1,
        checked_cosm1_with_limit,
        Cosm1,
        "Encloses cos(x) − 1 in radians, including interior maxima and minima."
    );
    interval_function!(
        tan,
        checked_tan,
        checked_tan_with_limit,
        Tan,
        "Encloses the tangent in radians. An interval containing a pole is outside the domain."
    );

    fn enclose(&self, op: Function, limit: u64) -> Result<Self> {
        let (a, b, p) = (&self.lo, &self.hi, self.precision.max(1));
        if a.is_nan() || b.is_nan() || a > b || (a == b && a.is_infinite()) {
            return Err(Error::Domain);
        }
        if p > limit || p >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        if op == Function::Exp || op == Function::Ln {
            if op == Function::Ln && a <= &Float::zero(p) {
                return Err(Error::Domain);
            }
            let endpoint = |x: &Float, mode| {
                if x.is_infinite() {
                    return Ok(if x.is_sign_negative() {
                        Float::zero(p)
                    } else {
                        Float::infinity(p)
                    });
                }
                if op == Function::Exp {
                    x.checked_exp_with_limit(p, mode, limit)
                } else {
                    x.checked_ln_with_limit(p, mode, limit)
                }
            };
            return Ok(Self::new(endpoint(a, DOWN)?, endpoint(b, UP)?, p));
        }

        // Each crossed quadrant boundary k corresponds to k·π/2. Both
        // endpoints are dyadic, so zero is the only possible exact boundary.
        // If the lower endpoint is zero, endpoint evaluation covers it.
        let mut crossed = [false; 4];
        if a.is_infinite() || b.is_infinite() {
            crossed.fill(true);
        } else {
            let start = a.quarter_turn(limit)?;
            let count = b
                .quarter_turn(limit)?
                .sub(&start)
                .to_u64()
                .unwrap_or(4)
                .min(4);
            let base = start.mod_2k(2).to_u64().unwrap();
            for offset in 1..=count {
                crossed[((base + offset) % 4) as usize] = true;
            }
        }
        if op == Function::Tan {
            if crossed[1] || crossed[3] {
                return Err(Error::Domain);
            }
            return Ok(Self::new(
                a.checked_tan_with_limit(p, DOWN, limit)?,
                b.checked_tan_with_limit(p, UP, limit)?,
                p,
            ));
        }
        let peak = usize::from(op == Function::Sin);
        let shift = -i64::from(op == Function::Cosm1);
        self.trig_range(crossed, peak, shift, |x, mode| match op {
            Function::Sin => x.checked_sin_with_limit(p, mode, limit),
            Function::Cos => x.checked_cos_with_limit(p, mode, limit),
            Function::Cosm1 => x.checked_cosm1_with_limit(p, mode, limit),
            _ => unreachable!(),
        })
    }

    // Use the same extrema in radians and half turns. Evaluate the
    // shifted endpoint functions directly to avoid cancellation.
    pub(super) fn trig_range(
        &self,
        crossed: [bool; 4],
        peak: usize,
        shift: i64,
        endpoint: impl Fn(&Float, crate::RoundingMode) -> Result<Float>,
    ) -> Result<Self> {
        let p = self.precision.max(1);
        let lo = if crossed[peak + 2] {
            Float::from_int(&Int::from(shift - 1), p, DOWN)
        } else {
            fmin(endpoint(&self.lo, DOWN)?, endpoint(&self.hi, DOWN)?)
        };
        let hi = if crossed[peak] {
            Float::from_int(&Int::from(shift + 1), p, UP)
        } else {
            fmax(endpoint(&self.lo, UP)?, endpoint(&self.hi, UP)?)
        };
        Ok(Self::new(lo, hi, p))
    }
}
