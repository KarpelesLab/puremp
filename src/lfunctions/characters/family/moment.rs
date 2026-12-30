//! Second moments of finite character twists.

use super::{CharacterFamily, primes};
use crate::{Error, Int, Result, lfunctions::DirichletSeries};
use alloc::vec;

impl CharacterFamily {
    /// Unnormalized second moment ∑χ |∑_{m≤n} a(m) χ(m)|² over the family.
    /// The coefficients a(m) come from the supplied Dirichlet series.
    /// See [`Self::twisted_second_moment_by_parity`] for the work limit.
    pub fn twisted_second_moment(&self, series: &DirichletSeries, n: usize) -> Result<Int> {
        let [even, odd] = self.twisted_second_moment_by_parity(series, n)?;
        Ok(even.add(&odd))
    }

    /// Separate [`Self::twisted_second_moment`] sums over even and odd
    /// characters, in that order. Empty families give two zeros.
    ///
    /// Returns [`Error::Domain`] if n exceeds the coefficient bound.
    /// Accumulations have a budget of 2²⁵ limb operations, charging
    /// the larger operand length for addition and the product of
    /// lengths for multiplication. Exhaustion gives [`Error::ResourceLimit`].
    ///
    /// ```
    /// use puremp::{Int, lfunctions::{CharacterFamily, DirichletSeries}};
    /// let zeta = DirichletSeries::zeta(2)?;
    /// let family = CharacterFamily::primitive(5)?;
    /// // The three sums are 1+i, 0 and 1−i.
    /// assert_eq!(family.twisted_second_moment_by_parity(&zeta, 2)?,
    ///            [Int::ZERO, Int::from(4)]);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn twisted_second_moment_by_parity(
        &self,
        series: &DirichletSeries,
        n: usize,
    ) -> Result<[Int; 2]> {
        let coefficients = series.coefficients().get(..n).ok_or(Error::Domain)?;
        let mut result = [Int::ZERO, Int::ZERO];
        if n == 0 || self.count() == 0 {
            return Ok(result);
        }

        // Induced characters vanish on every nonunit of q, even if
        // that residue is a unit of the smaller conductor f.
        let q = self.modulus;
        let f = self.conductor.unwrap_or(q);
        let mut units = vec![true; q];
        for p in primes(q) {
            for v in units[p - 1..].iter_mut().step_by(p) {
                *v = false;
            }
        }
        let mut work = Work(1 << 25);
        let mut sums = vec![Int::ZERO; f];
        // Each period consists of q/f complete rows modulo f. Store
        // classes in order 1,…,f so the last short row aligns too.
        for period in coefficients.chunks(q) {
            for (row, mask) in period.chunks(f).zip(units.chunks_exact(f)) {
                for ((target, x), &unit) in sums.iter_mut().zip(row).zip(mask) {
                    if unit {
                        work.add(target, x)?;
                    }
                }
            }
        }

        // All the classes modulo d can be recovered from the f sums.
        // Each input contributes to one slot in either table, so each
        // table has at most the series' original total limb count.
        for &(d, w) in &self.weights {
            let mut folded;
            let classes = if d == f {
                &sums
            } else {
                folded = vec![Int::ZERO; d];
                for row in sums.chunks_exact(d) {
                    for (to, from) in folded.iter_mut().zip(row) {
                        work.add(to, from)?;
                    }
                }
                &folded
            };
            // The parity projection uses the classes r and −r. For
            // d=1 or 2 there is a single unit class and it is fixed.
            // For d>2 no unit is fixed, and w=±φ(d) is even.
            let mut partial = [Int::ZERO, Int::ZERO];
            let weight = if d <= 2 {
                let x = &classes[0];
                work.addmul(&mut partial[0], x, x)?;
                w
            } else {
                for r in 1..=(d - 1) / 2 {
                    let (x, y) = (&classes[r - 1], &classes[d - r - 1]);
                    if x.is_zero() && y.is_zero() {
                        continue;
                    }
                    work.pay(2 * x.limbs().len().max(y.limbs().len()))?;
                    let plus = x.add(y);
                    work.addmul(&mut partial[0], &plus, &plus)?;
                    let minus = x.sub(y);
                    work.addmul(&mut partial[1], &minus, &minus)?;
                }
                w / 2
            };
            let weight = Int::from(weight);
            for (sum, x) in result.iter_mut().zip(&partial) {
                work.addmul(sum, x, &weight)?;
            }
        }
        Ok(result)
    }
}

struct Work(usize);

impl Work {
    fn pay(&mut self, cost: usize) -> Result<()> {
        self.0 = self.0.checked_sub(cost).ok_or(Error::ResourceLimit)?;
        Ok(())
    }

    fn add(&mut self, sum: &mut Int, x: &Int) -> Result<()> {
        if !x.is_zero() {
            self.pay(sum.limbs().len().max(x.limbs().len()))?;
            *sum += x;
        }
        Ok(())
    }

    fn addmul(&mut self, sum: &mut Int, x: &Int, y: &Int) -> Result<()> {
        if !x.is_zero() && !y.is_zero() {
            let (a, b) = (x.limbs().len(), y.limbs().len());
            self.pay(a.saturating_mul(b))?;
            self.pay(sum.limbs().len().max(a + b))?;
            sum.addmul(x, y);
        }
        Ok(())
    }
}
