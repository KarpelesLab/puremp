//! Express completed critical values in terms of T₂ translates.
use super::{LevelOneCuspForm, ManinRelations, t2_entry, with_phase};
use crate::{Error, Int, Matrix, Rational, Result, RingMatrix, lfunctions::ModularFormBasis};
use alloc::{vec, vec::Vec};

/// Exact expressions for all completed critical values in terms of the
/// first odd and first even periods of a cusp form and its T₂ translates.
///
/// For any rational cusp form f of the given weight and r = 1 for odd
/// s or 2 for even s, row s−1 gives coefficients cⱼ such that
/// Λ(f,s) = ∑ cⱼ Λ(T₂ʲ f,r). See [`ManinRelations`] for the derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeckePeriodRelations {
    weight: u32,
    t2: Matrix<Int>,
    matrix: Matrix<Rational>,
}

impl HeckePeriodRelations {
    /// Build a reusable table for positive even weight k ≤ 128. Verifies
    /// the required ranks over the rationals. A singular system gives
    /// [`Error::Domain`]. If the cusp space is zero, the table has no columns.
    pub fn new(weight: u32) -> Result<Self> {
        let manin = ManinRelations::new(weight)?;
        let basis = ModularFormBasis::new(weight, 2 * (weight / 12) as usize)?;
        let d = basis.dimension().saturating_sub(1);
        let mut t2 = Matrix::<Int>::zeros(d, d);
        let mut matrix = Matrix::<Rational>::zeros(weight as usize - 1, d);
        if d > 0 {
            let full = basis.hecke_matrix(2)?;
            for j in 0..d {
                if !full.get(0, j + 1).is_zero() {
                    return Err(Error::Domain);
                }
                for i in 0..d {
                    let entry = full.get(i + 1, j + 1).to_integer().ok_or(Error::Domain)?;
                    t2.set(i, j, entry);
                }
            }
            let chi = t2.charpoly();
            for (parity, kernel) in [(0, manin.odd_kernel()), (1, manin.even_kernel())] {
                let c = solve(weight as usize - 2, parity, kernel, &chi)?;
                for i in 0..c.rows() {
                    for j in 0..d {
                        matrix.set(2 * i + parity, j, c.get(i, j).clone());
                    }
                }
            }
        }
        Ok(Self { weight, t2, matrix })
    }

    /// Weight k of the level-one forms.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Dimension of the cusp space.
    pub fn dimension(&self) -> usize {
        self.t2.rows()
    }

    /// T₂ in the triangular basis restricted to cusp forms.
    pub fn t2_matrix(&self) -> &Matrix<Int> {
        &self.t2
    }

    /// The (k−1) × d matrix of coefficients. Row s−1 corresponds to Λ(f,s)
    /// and columns are in ascending powers of T₂ starting at the identity.
    pub fn matrix(&self) -> &Matrix<Rational> {
        &self.matrix
    }

    /// Coefficients for a critical integer s, or `None` outside 1 ≤ s < k.
    pub fn coefficients(&self, s: u32) -> Option<&[Rational]> {
        if s == 0 || s >= self.weight {
            return None;
        }
        let start = (s as usize - 1) * self.dimension();
        Some(&self.matrix.as_slice()[start..start + self.dimension()])
    }

    /// Return g = ∑ cⱼ T₂ʲ f, so Λ(f,s) equals Λ(g,1) for odd s or
    /// Λ(g,2) for even s. The form must have the same weight. Input
    /// coordinates have the same size limit as [`LevelOneCuspForm::checked_l`].
    pub fn reference_form(&self, f: &LevelOneCuspForm, s: u32) -> Result<LevelOneCuspForm> {
        if f.weight != self.weight {
            return Err(Error::Domain);
        }
        let coefficients = self.coefficients(s).ok_or(Error::Domain)?;
        let d = self.dimension();
        if d == 0 {
            return Ok(f.clone());
        }
        f.tail_bound()?;
        // Horner's rule on the d cusp coordinates. The initial coordinate
        // of a level-one form is the constant term and remains zero.
        let mut v = vec![Rational::ZERO; d + 1];
        for c in coefficients.iter().rev() {
            let mut next = vec![Rational::ZERO; d + 1];
            for (i, x) in next[1..].iter_mut().enumerate() {
                x.addmul(c, &f.coordinates[i + 1]);
                for (j, y) in v[1..].iter().enumerate() {
                    x.addmul(&Rational::from(self.t2.get(i, j).clone()), y);
                }
            }
            v = next;
        }
        Ok(LevelOneCuspForm {
            weight: self.weight,
            coordinates: v,
        })
    }
}

// Let K have the Manin kernel basis as columns. On actual periods v = Kx,
// H v gives the periods of T₂ f. Thus e₀ Hʲ Kx are the reference periods.
// For odd critical indices append e₀ χ(H) Kx, zero by Cayley–Hamilton on
// the cusp space. We need no assertion that H preserves the full kernel.
fn solve(
    w: usize,
    parity: usize,
    kernel: Vec<Vec<Rational>>,
    chi: &[Int],
) -> Result<Matrix<Rational>> {
    let d = chi.len() - 1;
    let r = d + 1 - parity;
    if kernel.len() != r {
        return Err(Error::Domain);
    }
    let k = Matrix::from_rows(kernel).transpose();
    let n = k.rows();
    let mut h = Matrix::<Int>::zeros(n, n);
    for row in 0..n {
        for col in 0..n {
            let (j, t) = (2 * row + parity, 2 * col + parity);
            let c = with_phase(with_phase(t2_entry(w, j, t), t), j);
            h.set(row, col, c);
        }
    }
    let mut powers = Matrix::<Int>::zeros(r, n);
    powers.set(0, 0, Int::ONE);
    for i in 1..r {
        for col in 0..n {
            let mut value = Int::ZERO;
            for row in 0..n {
                value.addmul(powers.get(i - 1, row), h.get(row, col));
            }
            powers.set(i, col, value);
        }
    }
    if parity == 0 {
        for col in 0..n {
            let mut value = powers.get(d, col).clone();
            for (i, a) in chi[..d].iter().enumerate() {
                value.addmul(a, powers.get(i, col));
            }
            powers.set(d, col, value);
        }
    }
    let rows = Matrix::new(
        r,
        n,
        powers
            .as_slice()
            .iter()
            .cloned()
            .map(Rational::from)
            .collect(),
    );
    let inverse = rows.mul(&k).inverse().ok_or(Error::Domain)?;
    Ok(k.mul(&inverse))
}
