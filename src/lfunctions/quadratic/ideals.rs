//! A shared hyperbola count for integral ideals in a quadratic field.
use super::QuadraticZeta;
use crate::{Error, Int, Result};
use alloc::vec::Vec;

/// Reuse the character sums of a quadratic field when counting ideals.
/// A plan supports endpoints through 2⁵⁶. It stores at most 65,537
/// signed 16-bit sums and needs constant additional space per query.
///
/// ```
/// use puremp::{Int, lfunctions::{QuadraticIdealPlan, QuadraticZeta}};
/// let field = QuadraticZeta::new(-4)?;
/// let plan = QuadraticIdealPlan::new(&field, 10_000_000_007)?;
/// assert_eq!(plan.summatory(10)?, Int::from(9));
/// assert_eq!(plan.summatory(plan.through())?, Int::from(7_853_981_374u64));
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct QuadraticIdealPlan {
    discriminant: i64,
    through: u64,
    sums: Vec<i16>,
    reciprocal: u64,
    shift: u32,
}

impl QuadraticIdealPlan {
    /// Build a plan for the field and inclusive upper bound.
    /// A bound above 2⁵⁶ gives [`Error::ResourceLimit`].
    pub fn new(field: &QuadraticZeta, through: u64) -> Result<Self> {
        if through > 1 << 56 {
            return Err(Error::ResourceLimit);
        }
        let chi = field.character();
        let q = chi.modulus();
        let limit = through.min(q as u64) as usize;
        let sums = chi.quadratic_prefix(limit);
        // 2^shift < q ≤ 2^(shift+1), so the rounded-up reciprocal
        // fits a word. For h ≤ 2^56 this perturbs h/q by less than
        // 2^(-8-shift) < 1/q, too little to reach the next integer.
        let shift = (q - 1).ilog2();
        let reciprocal = (1u128 << (64 + shift)).div_ceil(q as u128) as u64;
        Ok(Self {
            discriminant: field.discriminant(),
            through,
            sums,
            reciprocal,
            shift,
        })
    }

    /// Fundamental discriminant of the field.
    pub fn discriminant(&self) -> i64 {
        self.discriminant
    }

    /// Largest supported endpoint.
    pub fn through(&self) -> u64 {
        self.through
    }

    /// Count nonzero integral ideals of norm at most n in O(√n) time.
    /// Returns zero for n = 0 and [`Error::Domain`] above the plan's bound.
    pub fn summatory(&self, n: u64) -> Result<Int> {
        if n > self.through {
            return Err(Error::Domain);
        }
        let q = self.discriminant.unsigned_abs() as usize;
        let r = n.isqrt() as usize;
        // Sum χ(d) over dm ≤ n, removing the overlap of the two
        // strips d ≤ r and m ≤ r. One block spans a period of χ.
        let mut total = -(r as i64) * i64::from(self.sums[r % q]);
        for base in (0..r).step_by(q) {
            // A shortened prefix only occurs for through < q. It
            // still covers r and every quotient h ≤ n ≤ through.
            let end = (r - base).min(q);
            for (i, pair) in self.sums[..=end].windows(2).enumerate() {
                let h = n / (base + i + 1) as u64;
                let high = ((u128::from(h) * u128::from(self.reciprocal)) >> 64) as u64;
                let residue = (h - (high >> self.shift) * q as u64) as usize;
                let chi = pair[1] - pair[0];
                total += i64::from(self.sums[residue]) + i64::from(chi) * h as i64;
            }
        }
        // Absolute partial sums ≤ n H_r + 2 r q < 2^62 for r ≤ 2^28.
        Ok(Int::from(total))
    }
}
