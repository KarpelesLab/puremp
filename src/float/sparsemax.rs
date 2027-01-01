//! Sparse probability transforms with exact support selection.
use super::{
    Float, RoundingMode,
    normalization::{align, exact, precision, scale},
};
use crate::{Error, Int, Result};
use alloc::vec::Vec;

mod entmax;

#[derive(Clone, Copy)]
enum Kind {
    Sparsemax,
    SparsemaxLoss,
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
        let mut s = Self {
            x: align(xs, e)?,
            u: Int::ONE.mul_2k((-e) as u64),
            order: Vec::new(),
            sum: Int::ZERO,
            squares: Int::ZERO,
            len: 0,
        };
        let limit = match kind {
            Kind::Entmax15 => s.u.square().mul_u64(4),
            _ => s.u.clone(),
        };
        if s.x.len() < 64 {
            s.order = (0..s.x.len()).collect();
        } else if s.prune(kind, &limit) {
            return Ok(s);
        }
        s.order.sort_unstable_by(|&i, &j| s.x[j].cmp(&s.x[i]));
        s.accumulate(kind, Some(&limit));
        Ok(s)
    }

    // Eliminate provably inactive entries, retaining every possible
    // threshold tie. Return true if we already have the exact support.
    fn prune(&mut self, kind: Kind, limit: &Int) -> bool {
        let peak = (0..self.x.len())
            .max_by_key(|&i| &self.x[i])
            .expect("nonempty");
        let cutoff = match kind {
            Kind::Entmax15 => self.x[peak].sub(&self.u.mul_u64(2)),
            _ => self.x[peak].sub(&self.u),
        };
        self.order = (0..self.x.len()).filter(|&i| self.x[i] >= cutoff).collect();
        let n = self.order.len();
        if n < 128 {
            return false;
        }
        let least = *self
            .order
            .iter()
            .min_by_key(|&&i| &self.x[i])
            .expect("peak retained");
        let span = self.x[peak].sub(&self.x[least]);
        // For a narrow range, try the entire set without a sort.
        // Only the exact strict mass test below can accept this guess.
        let narrow = match kind {
            Kind::Entmax15 => span.square().mul_u64(n as u64) <= limit.mul_u64(3),
            _ => span.mul_u64(n as u64) <= limit.mul_u64(2),
        };
        if narrow {
            let pos = self.order.iter().position(|&i| i == peak).unwrap();
            self.order.swap(0, pos);
            self.accumulate(kind, None);
            if self.mass(kind, &span) < *limit {
                return true;
            }
            self.len = 0;
            self.sum = Int::ZERO;
            self.squares = Int::ZERO;
        }
        // If k logits reach t then τ ≥ t−1/k for sparsemax or
        // τ ≥ t−2/√k for entmax. Pick k near √n or n^(2/3)
        // respectively. Powers of two and four make the floor
        // of the gap on the integer lattice a single shift.
        let log = n.ilog2() as u64;
        let (k, gap) = match kind {
            Kind::Entmax15 => (1usize << (2 * (log / 3)), self.u.div_2k_trunc(log / 3 - 1)),
            _ => (1usize << (log / 2), self.u.div_2k_trunc(log / 2)),
        };
        let (_, pivot, _) = self
            .order
            .select_nth_unstable_by(k - 1, |&i, &j| self.x[j].cmp(&self.x[i]));
        let bound = self.x[*pivot].sub(&gap);
        if bound > cutoff {
            self.order.retain(|&i| self.x[i] >= bound);
        }
        false
    }

    fn mass(&self, kind: Kind, gap: &Int) -> Int {
        match kind {
            Kind::Sparsemax | Kind::SparsemaxLoss => gap.mul_u64(self.k()).sub(&self.sum),
            Kind::Entmax15 => gap
                .mul(&gap.mul_u64(self.k()).sub(&self.sum.mul_u64(2)))
                .add(&self.squares),
        }
    }

    // With a limit, process sorted candidates until reaching a zero
    // weight. Without one, accumulate all moments for the dense test.
    fn accumulate(&mut self, kind: Kind, limit: Option<&Int>) {
        for run in self.order.chunk_by(|&i, &j| self.x[i] == self.x[j]) {
            let g = self.gap(run[0]);
            if let Some(bound) = limit
                && self.mass(kind, &g) >= *bound
            {
                break;
            }
            if run.len() == 1 {
                self.sum += &g;
                if !matches!(kind, Kind::Sparsemax) {
                    self.squares += &g.square();
                }
            } else {
                let total = g.mul_u64(run.len() as u64);
                self.sum += &total;
                if !matches!(kind, Kind::Sparsemax) {
                    self.squares.addmul(&g, &total);
                }
            }
            self.len += run.len();
        }
    }

    fn active(&self) -> &[usize] {
        &self.order[..self.len]
    }

    // The target has its own numerator even for identical logits.
    fn groups(&self, target: Option<usize>) -> impl Iterator<Item = &[usize]> {
        self.active().chunk_by(move |&i, &j| {
            target != Some(i) && target != Some(j) && self.x[i] == self.x[j]
        })
    }

    fn gap(&self, i: usize) -> Int {
        self.x[self.order[0]].sub(&self.x[i])
    }

    fn k(&self) -> u64 {
        self.len as u64
    }

    fn probabilities(&self, target: Option<usize>, p: u64, m: RoundingMode) -> Result<Vec<Float>> {
        let mut out = Float::zeros(self.x.len(), p);
        if let Some(j) = target {
            out[j] = Float::from_int(&Int::MINUS_ONE, p, m);
        }
        let threshold = self.sum.add(&self.u);
        let den = self.u.mul_u64(self.k());
        let d = exact(&den);
        for group in self.groups(target) {
            let i = group[0];
            let mut n = threshold.sub(&self.gap(i).mul_u64(self.k()));
            if target == Some(i) {
                n -= &den;
            }
            out[i] = exact(&n).checked_div(&d, p, m)?;
            for &j in &group[1..] {
                out[j] = out[i].clone();
            }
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
        let mut out = Float::zeros(self.x.len(), p);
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
        for_target(xs, target, Kind::SparsemaxLoss)?.loss(target, p, m)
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
        let s = for_target(xs, target, Kind::SparsemaxLoss)?;
        Ok((s.loss(target, p, m)?, s.probabilities(Some(target), p, m)?))
    }
}
