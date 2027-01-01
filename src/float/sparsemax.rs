//! Sparse probability transforms with exact support selection.
use super::{
    Float, RoundingMode,
    normalization::{align, exact, precision, scale},
};
use crate::{Error, Int, Result};
use alloc::{vec, vec::Vec};

mod entmax;

#[derive(Clone, Copy)]
enum Kind {
    Sparsemax,
    Entmax15,
}

// The aligned logits and u = 1 in their common units. For active
// classes store S = Σ gᵢ and T = Σ gᵢ², gᵢ = max(x) − xᵢ.
// Sorting indices avoids moving large significands.
struct Support {
    x: Vec<Int>,
    order: Vec<usize>,
    len: usize,
    u: Int,
    sum: Int,
    squares: Int,
}

impl Support {
    fn new(xs: &[Float], kind: Kind) -> Result<Self> {
        let e = scale(xs, Some(0))?;
        if e <= -(1 << 20) {
            return Err(Error::ResourceLimit);
        }
        let u = Int::ONE.mul_2k((-e) as u64);
        let x = align(xs, e)?;
        let mut order: Vec<_> = (0..x.len()).collect();
        order.sort_unstable_by(|&i, &j| x[j].cmp(&x[i]));
        let mut sum = Int::ZERO;
        let mut squares = Int::ZERO;
        let mut len = 0;
        let limit = match kind {
            Kind::Sparsemax => u.clone(),
            Kind::Entmax15 => u.square().mul_u64(4),
        };
        for (i, &j) in order.iter().enumerate() {
            let g = x[order[0]].sub(&x[j]);
            // At the candidate threshold g, compare the mass of
            // previous entries to one. Equality means zero weight.
            let mass = match kind {
                Kind::Sparsemax => g.mul_u64(i as u64).sub(&sum),
                Kind::Entmax15 => g
                    .mul(&g.mul_u64(i as u64).sub(&sum.mul_u64(2)))
                    .add(&squares),
            };
            if mass >= limit {
                break;
            }
            sum += &g;
            squares += &g.square();
            len += 1;
        }
        Ok(Self {
            x,
            order,
            len,
            u,
            sum,
            squares,
        })
    }

    fn active(&self) -> &[usize] {
        &self.order[..self.len]
    }

    fn gap(&self, i: usize) -> Int {
        self.x[self.order[0]].sub(&self.x[i])
    }

    fn k(&self) -> u64 {
        self.len as u64
    }

    fn probabilities(&self, target: Option<usize>, p: u64, m: RoundingMode) -> Result<Vec<Float>> {
        let mut out = vec![Float::zero(p); self.x.len()];
        if let Some(j) = target {
            out[j] = Float::from_int(&Int::MINUS_ONE, p, m);
        }
        let threshold = self.sum.add(&self.u);
        let den = self.u.mul_u64(self.k());
        let d = exact(&den);
        for &i in self.active() {
            let mut n = threshold.sub(&self.gap(i).mul_u64(self.k()));
            if target == Some(i) {
                n -= &den;
            }
            out[i] = exact(&n).checked_div(&d, p, m)?;
        }
        Ok(out)
    }

    fn loss(&self, target: usize, p: u64, m: RoundingMode) -> Result<Float> {
        // Translate the maximum to zero. The exact loss is
        // 1/2 + g_y/u + (T − (S+u)²/k)/(2 u²).
        let t = self.u.add(&self.gap(target).mul_u64(2));
        let n = self
            .u
            .mul(&t)
            .add(&self.squares)
            .mul_u64(self.k())
            .sub(&self.sum.add(&self.u).square());
        let d = self.u.square().mul_u64(self.k()).mul_u64(2);
        exact(&n).checked_div(&exact(&d), p, m)
    }

    fn direction(
        &self,
        v: &[Float],
        directional: bool,
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Float>> {
        if v.len() != self.x.len() {
            return Err(Error::Domain);
        }
        let e = scale(v, None)?;
        let v = align(v, e)?;
        let threshold = self.sum.add(&self.u);
        let mut ties = Vec::new();
        for &i in &self.order[self.len..] {
            if self.gap(i).mul_u64(self.k()) != threshold {
                break;
            }
            if !directional {
                return Err(Error::Domain);
            }
            ties.push(i);
        }
        // At a support change, the right derivative is a projection
        // onto the tangent cone. Include a tied index precisely when
        // its direction exceeds the updated active mean.
        ties.sort_unstable_by(|&i, &j| v[j].cmp(&v[i]));
        let mut sum = Int::ZERO;
        for &i in self.active() {
            sum += &v[i];
        }
        let mut n = self.k();
        for &i in &ties {
            if v[i].mul_u64(n) <= sum {
                break;
            }
            sum += &v[i];
            n += 1;
        }
        let d = exact(&Int::from(n));
        let mut out = vec![Float::zero(p); self.x.len()];
        for &i in self.active().iter().chain(&ties).take(n as usize) {
            let a = v[i].mul_u64(n).sub(&sum);
            out[i] = exact(&a).checked_div(&d, p, m)?.checked_ldexp(e)?;
        }
        Ok(out)
    }
}

fn for_target(xs: &[Float], target: usize, kind: Kind) -> Result<Support> {
    if target >= xs.len() {
        return Err(Error::Domain);
    }
    Support::new(xs, kind)
}

impl Float {
    /// Euclidean projection onto the probability simplex. Sparsemax
    /// returns max(xᵢ − τ, 0) with τ chosen so that the exact sum is 1.
    /// The support is determined before rounding in O(n log n) time.
    /// The input must be finite and nonempty. Alignment includes the
    /// unit 1 and has the limits of [`Self::checked_layer_norm`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 53, Nearest);
    /// let x = [f(1.), f(0.5), f(-2.)];
    /// assert_eq!(Float::checked_sparsemax(&x,53,Nearest)?,[f(0.75),f(0.25),f(0.)]);
    /// # Ok::<(),puremp::Error>(())
    /// ```
    pub fn checked_sparsemax(xs: &[Self], p: u64, m: RoundingMode) -> Result<Vec<Self>> {
        let p = precision(p)?;
        Support::new(xs, Kind::Sparsemax)?.probabilities(None, p, m)
    }

    /// Sparsemax Jacobian-vector product. Subtracts the active mean
    /// of the direction on the support, returning zero elsewhere.
    /// The Jacobian is symmetric. At a support boundary it is undefined
    /// and this function returns [`Error::Domain`]. For the right
    /// derivative use [`Self::checked_sparsemax_directional_derivative`].
    pub fn checked_sparsemax_jvp(
        xs: &[Self],
        v: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        let p = precision(p)?;
        Support::new(xs, Kind::Sparsemax)?.direction(v, false, p, m)
    }

    /// Right derivative at t = 0 of sparsemax(xs + t v), including at
    /// support changes. Unlike a Jacobian this can be nonlinear in v.
    pub fn checked_sparsemax_directional_derivative(
        xs: &[Self],
        v: &[Self],
        p: u64,
        m: RoundingMode,
    ) -> Result<Vec<Self>> {
        let p = precision(p)?;
        Support::new(xs, Kind::Sparsemax)?.direction(v, true, p, m)
    }

    /// Sparsemax Fenchel–Young loss at the zero-based target. The
    /// simplex regularizer is (Σ pᵢ² − 1)/2.
    pub fn checked_sparsemax_loss(
        xs: &[Self],
        target: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        let p = precision(p)?;
        for_target(xs, target, Kind::Sparsemax)?.loss(target, p, m)
    }

    /// Sparsemax loss and its logit gradient sparsemax(xs) − e_target.
    /// The loss is differentiable even at changes of support.
    pub fn checked_sparsemax_loss_with_gradient(
        xs: &[Self],
        target: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Vec<Self>)> {
        let p = precision(p)?;
        let s = for_target(xs, target, Kind::Sparsemax)?;
        Ok((s.loss(target, p, m)?, s.probabilities(Some(target), p, m)?))
    }
}
