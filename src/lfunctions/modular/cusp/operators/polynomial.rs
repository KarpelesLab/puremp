//! Characteristic polynomials of cusp operators and local denominators.
use super::{ModularFormBasis, index, word};
use crate::{Error, Int, Matrix, Poly, Result, RingMatrix, lfunctions::EulerFactor};
use alloc::{vec, vec::Vec};

impl ModularFormBasis {
    /// Monic characteristic polynomial det(XI−Tₘ) on the cusp space.
    /// Coefficients are in ascending order. The zero space gives one.
    /// Supports 1 ≤ m ≤ 65,536 regardless of the basis precision.
    pub fn cusp_hecke_polynomial(&self, m: usize) -> Result<Poly<Int>> {
        if m == 1 {
            let d = self.cusp_dimension() as u64;
            let coefficients = (0..=d).map(|i| {
                let a = Int::binomial(d, i);
                if (d - i).is_multiple_of(2) { a } else { -a }
            });
            return Ok(Poly::new(coefficients.collect()));
        }
        let matrix = self.cusp_hecke_matrix(m)?;
        Ok(Poly::new(characteristic(&matrix, self.weight(), m)))
    }

    /// Product of the local factors of all normalized cusp eigenforms,
    /// including every conjugate, at a prime p ≤ 65,536. The denominator
    /// is det(I − TₚX + p^(k−1) X² I), of degree twice the cusp dimension.
    /// For a zero-dimensional space the empty product is one.
    pub fn cusp_euler_factor(&self, p: usize) -> Result<EulerFactor> {
        index(p)?;
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let d = self.cusp_dimension();
        if d == 0 {
            return EulerFactor::new(vec![Int::ONE]);
        }
        let chi = self.cusp_hecke_polynomial(p)?;
        let q = Int::from(p).pow(u64::from(self.weight() - 1));
        EulerFactor::from_real_weil_polynomial(&chi, &q)
    }
}

// The usual matrix method suffices for small spaces. At high
// weights, multiplying growing integer minors dominates its cost.
pub(super) fn characteristic(matrix: &Matrix<Int>, weight: u32, m: usize) -> Vec<Int> {
    let d = matrix.rows();
    if d == 0 {
        return vec![Int::ONE];
    }
    if d < 20 {
        return matrix.charpoly();
    }

    // In the norm sup y^(k/2)|f(z)|, each summand of T_m has norm
    // at most m^(k/2−1). There are σ₁(m) ≤ m² summands. Thus the jth
    // elementary symmetric function is bounded by 2^d m^((k/2+1)j).
    let height = Int::from(m).pow(u64::from(weight / 2 + 1)).bit_len();
    word::characteristic(matrix.as_slice(), d, &[], Int::ONE, |k| {
        d as u32 + height * k as u32
    })
    .unwrap_or_else(|| matrix.charpoly())
}
