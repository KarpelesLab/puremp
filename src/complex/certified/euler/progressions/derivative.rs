//! Differentiate the Euler–Maclaurin remainder under the integral.
//! The rising factorial can vanish on the negative integers, so its
//! derivative must be evaluated by the product rule, without division.
use super::{B, Correction, Float, Pair, Result, Up, add, magnitude, mul};
use alloc::vec::Vec;

pub(super) struct Derivative {
    pub(super) coefficients: Vec<Pair>,
    norm: Float,
    imag: Float,
    height: Float,
}

impl Derivative {
    // In the last remainder write D = c_n (s+2n−1), J = Re(s)+2n−1.
    // The derivative contains D′ − D ln(qx). Cache |D′|/J and
    // |Im D′|/J for all residue classes.
    pub(super) fn new(coefficients: Vec<Pair>, last: &Pair, j: &B, b: &B) -> Result<Self> {
        let w = b.lo.precision();
        let derivative = coefficients.last().unwrap();
        let d = add(&mul(derivative, &(j.clone(), b.clone()))?, last);
        Ok(Self {
            norm: magnitude(&d).checked_div(&j.lo, w, Up)?,
            imag: d.1.magnitude().checked_div(&j.lo, w, Up)?,
            coefficients,
            height: b.magnitude(),
        })
    }

    // After pulling out |t^(−s)| (q/t)^(2n−1), use the probability
    // density J z^J x^(−J−1) on [z,∞), z=t/q. The first two moments
    // of ln(qx) are M = ln(t)+1/J and M² + 1/J². J≥1 and t≥1.
    pub(super) fn bounds(&self, base: &Correction, log: &B, w: u64) -> Result<(Float, Float)> {
        let one = B::integer(1, w).hi;
        let mean = log.hi.add(&one, w, Up);
        let all = self.norm.add(&base.bound.checked_mul(&mean, w, Up)?, w, Up);
        let Some((a, b)) = &base.imag else {
            return Ok((all.clone(), all));
        };
        // |sin(Im(s) ln(qx))| ≤ |Im(s)| ln(qx). The resulting
        // quadratic term keeps the imaginary error small near real s.
        let linear = a.add(&self.norm.checked_mul(&self.height, w, Up)?, w, Up);
        let second = mean.checked_mul(&mean, w, Up)?.add(&one, w, Up);
        let imag = self
            .imag
            .add(&linear.checked_mul(&mean, w, Up)?, w, Up)
            .add(&b.checked_mul(&second, w, Up)?, w, Up);
        Ok((all, imag))
    }
}
