//! Sampling on finite dyadic grids. Keep the uniform draws at working
//! precision, including the guard bits, until the last rounding.
use super::{Exponential, Float, Int, Nearest, Normal, Result, Uniform, working};
use crate::RandomSource;

impl Float {
    /// A uniform draw from the `2^precision` points `k / 2^precision` in
    /// `[0, 1)`, using exactly `precision` random bits. A uniform byte source
    /// gives every grid point the same probability.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest, SeedRng};
    /// let x = Float::random_unit(128, &mut SeedRng::new(42))?;
    /// assert!(x >= Float::zero(128) && x < Float::from_f64(1., 128, Nearest));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn random_unit(precision: u64, rng: &mut impl RandomSource) -> Result<Self> {
        working(precision, [])?;
        Ok(Self::from_int_exp(
            &Int::random_bits(precision, rng),
            -(precision as i64),
            precision,
            Nearest,
        ))
    }
}

// Midpoints avoid singular endpoints without retries, even for a source
// returning a stream of zeros. No f64 conversion limits the tail resolution.
pub(super) fn open_unit(w: u64, rng: &mut impl RandomSource) -> Float {
    let n = (Int::random_bits(w - 1, rng) << 1u64) + Int::ONE;
    Float::from_int_exp(&n, -(w as i64), w, Nearest)
}

impl Uniform {
    /// Samples uniformly spaced cell midpoints between the endpoints and
    /// rounds to `precision` bits. The final rounding can reach an endpoint
    /// or its nearest representable neighbor.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [&self.lower, &self.upper])?;
        self.lower
            .checked_lerp(&self.upper, &open_unit(w, rng), precision, Nearest)
    }
}

impl Exponential {
    /// Inverse transform sampling using an open uniform grid. The largest
    /// possible draw before rounding is `w ln(2) / rate` for working precision `w`.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [&self.rate])?;
        let x = -open_unit(w, rng).checked_ln(w, Nearest)?;
        x.checked_div(&self.rate, precision, Nearest)
    }
}

impl Normal {
    /// Two normal draws using the Box–Muller transform. The open uniform
    /// grid bounds the standardized radius by `sqrt(2 w ln(2))`, where
    /// `w` is the working precision. Use both outputs for bulk sampling.
    pub fn sample_pair(
        &self,
        precision: u64,
        rng: &mut impl RandomSource,
    ) -> Result<(Float, Float)> {
        let w = working(precision, [&self.mean, &self.std_dev])?;
        let log = open_unit(w, rng).checked_ln(w, Nearest)?;
        let radius = (-(&log + &log)).checked_sqrt(w, Nearest)?;
        let u = open_unit(w, rng);
        let angle = &u + &u;
        let transform =
            |z: Float| (&z * &radius).checked_fma(&self.std_dev, &self.mean, precision, Nearest);
        Ok((
            transform(angle.checked_cospi(w, Nearest)?)?,
            transform(angle.checked_sinpi(w, Nearest)?)?,
        ))
    }

    /// One normal draw. The second output of [`Self::sample_pair`] is discarded.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        Ok(self.sample_pair(precision, rng)?.0)
    }
}

use super::{
    Beta, Binomial, Cauchy, ChiSquared, Error, FisherF, Gamma, LogNormal, Logistic,
    NegativeBinomial, Poisson, StudentT, Weibull, half, num,
};

// Marsaglia and Tsang's gamma sampler. For a < 1, first sample shape a+1,
// then multiply by an independent U^(1/a). The iteration cap also handles
// a defective source that keeps returning the same rejected proposal.
pub(super) fn unit_gamma(a: &Float, w: u64, rng: &mut impl RandomSource) -> Result<Float> {
    let one = num(1, w);
    if a == &one {
        return Ok(-open_unit(w, rng).checked_ln(w, Nearest)?);
    }
    let boost = a < &one;
    let k = if boost { &one + a } else { a.round(w, Nearest) };
    let d = k - &one / num(3, w);
    let c = (num(9, w) * &d).checked_recip_sqrt(w, Nearest)?;
    let normal = Normal::standard(w)?;
    for _ in 0..128 {
        let z = normal.sample(w, rng)?;
        let v = z.checked_fma(&c, &one, w, Nearest)?;
        if v.is_sign_negative() || v.is_zero() {
            continue;
        }
        let v = &v * &v * v;
        let u = open_unit(w, rng);
        let x2 = &z * &z;
        // Squeeze test. Evaluate the two logarithms only when needed.
        if u >= &one - (&x2 * &x2) * num(331, w) / num(10000, w)
            && u.checked_ln(w, Nearest)?
                >= &x2 * half(w) + &d * (&one - &v + v.checked_ln(w, Nearest)?)
        {
            continue;
        }
        let draw = &d * v;
        return if boost {
            let factor = (open_unit(w, rng).checked_ln(w, Nearest)? / a).checked_exp(w, Nearest)?;
            draw.checked_mul(&factor, w, Nearest)
        } else {
            Ok(draw)
        };
    }
    Err(Error::NoConvergence)
}

impl Gamma {
    /// Samples with a Marsaglia–Tsang proposal and a 128-attempt cap.
    /// A very small shape can lead to exponent overflow.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [self.shape(), self.scale()])?;
        unit_gamma(self.shape(), w, rng)?.checked_mul(self.scale(), precision, Nearest)
    }
}

impl Beta {
    /// Samples X/(X+Y) for independent unit-scale gamma variates.
    /// The result may round to one.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [self.alpha(), self.beta()])?;
        let x = unit_gamma(self.alpha(), w, rng)?;
        let y = unit_gamma(self.beta(), w, rng)?;
        x.checked_div(&x.checked_add(&y, w, Nearest)?, precision, Nearest)
    }
}

impl LogNormal {
    /// Exponentiates a normal draw at working precision.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [self.mu(), self.sigma()])?;
        Normal::new(self.mu().clone(), self.sigma().clone())?
            .sample(w, rng)?
            .checked_exp(precision, Nearest)
    }
}

impl ChiSquared {
    /// Samples twice a gamma variate of shape df/2 and unit scale.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [self.df()])?;
        unit_gamma(&(self.df() * half(w)), w, rng)?.checked_mul(&num(2, w), precision, Nearest)
    }
}

impl StudentT {
    /// Samples a standard normal divided by an independent root mean square.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [self.df()])?;
        let k = self.df() * half(w);
        let x = unit_gamma(&k, w, rng)?;
        let scale = x.checked_div(&k, w, Nearest)?.checked_sqrt(w, Nearest)?;
        Normal::standard(w)?
            .sample(w, rng)?
            .checked_div(&scale, precision, Nearest)
    }
}

impl FisherF {
    /// Samples a ratio of independent chi-squares divided by their degrees of freedom.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let (a, b) = self.df();
        let w = working(precision, [a, b])?;
        let (a, b) = (a * half(w), b * half(w));
        let x = unit_gamma(&a, w, rng)?.checked_div(&a, w, Nearest)?;
        let y = unit_gamma(&b, w, rng)?.checked_div(&b, w, Nearest)?;
        x.checked_div(&y, precision, Nearest)
    }
}

macro_rules! inverse_sample {
    ($law:ident, $left:ident, $right:ident) => {
        impl $law {
            /// Samples by evaluating the quantile on an open uniform grid.
            pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
                let w = working(precision, [self.$left(), self.$right()])?;
                self.quantile(&open_unit(w, rng), precision)
            }
        }
    };
}
inverse_sample!(Weibull, shape, scale);
inverse_sample!(Logistic, location, scale);
inverse_sample!(Cauchy, location, scale);

impl Binomial {
    /// Samples up to 64 independent Bernoulli trials directly. Larger
    /// counts use discrete inversion. Precision controls the random grid.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<u64> {
        let w = working(precision, [self.probability()])?;
        if self.trials() <= 64 {
            Ok((0..self.trials())
                .filter(|_| open_unit(w, rng) < *self.probability())
                .count() as u64)
        } else {
            self.quantile(&open_unit(w, rng))
        }
    }
}

impl Poisson {
    /// Samples by discrete inversion of an open uniform grid. A count
    /// beyond the u64 range gives an error.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<u64> {
        let w = working(precision, [self.rate()])?;
        self.quantile(&open_unit(w, rng))
    }
}

impl NegativeBinomial {
    /// Samples by discrete inversion of an open uniform grid. Precision
    /// controls the grid resolution and therefore the largest possible draw.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<u64> {
        let w = working(precision, [self.shape(), self.probability()])?;
        self.quantile(&open_unit(w, rng))
    }
}
