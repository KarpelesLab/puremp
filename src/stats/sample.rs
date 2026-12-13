//! Sampling on finite dyadic grids. Keep the uniform draws at working
//! precision, including the guard bits, until the last rounding.
use super::{Exponential, Float, Int, Nearest, Normal, Result, Uniform, interpolate, working};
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
fn open_unit(w: u64, rng: &mut impl RandomSource) -> Float {
    let n = (Int::random_bits(w - 1, rng) << 1u64) + Int::ONE;
    Float::from_int_exp(&n, -(w as i64), w, Nearest)
}

impl Uniform {
    /// Samples uniformly spaced cell midpoints between the endpoints and
    /// rounds to `precision` bits. The final rounding can reach an endpoint
    /// or its nearest representable neighbor.
    pub fn sample(&self, precision: u64, rng: &mut impl RandomSource) -> Result<Float> {
        let w = working(precision, [&self.lower, &self.upper])?;
        interpolate(&self.lower, &self.upper, open_unit(w, rng), precision)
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
