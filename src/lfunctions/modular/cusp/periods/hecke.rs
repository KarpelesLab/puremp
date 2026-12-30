//! Express completed critical values in terms of T₂ translates.
use super::{LevelOneCuspForm, ManinRelations, integral_kernel, t2_entry, with_phase};
use crate::lfunctions::modular::arithmetic::clear_denominators;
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
        let t2 = basis.cusp_hecke_matrix(2)?;
        let d = t2.rows();
        let mut matrix = Matrix::<Rational>::zeros(weight as usize - 1, d);
        if d > 0 {
            let chi = t2.charpoly();
            for (parity, equations) in [manin.odd(), manin.even()].into_iter().enumerate() {
                let c = solve(weight as usize - 2, parity, equations, &chi)?;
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
        // Clear one denominator for the form and one for the polynomial.
        // Horner's rule then uses only integral T₂ matrix-vector products.
        let (input, df) = clear_denominators(&f.coordinates[1..])?;
        let (c, dc) = clear_denominators(coefficients)?;
        let mut v = vec![Int::ZERO; d];
        for a in c.iter().rev() {
            let mut next = Vec::with_capacity(d);
            for (row, x) in self.t2.as_slice().chunks_exact(d).zip(&input) {
                let mut y = x.mul(a);
                for (b, z) in row.iter().zip(&v) {
                    y.addmul(b, z);
                }
                next.push(y);
            }
            v = next;
        }
        let den = df.mul(&dc);
        let mut coordinates = Vec::with_capacity(d + 1);
        coordinates.push(Rational::ZERO);
        coordinates.extend(v.into_iter().map(|x| Rational::new(x, den.clone())));
        Ok(LevelOneCuspForm {
            weight: self.weight,
            coordinates,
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
    equations: &Matrix<Int>,
    chi: &[Int],
) -> Result<Matrix<Rational>> {
    let d = chi.len() - 1;
    let r = d + 1 - parity;
    let kernel = integral_kernel(equations);
    if kernel.len() != r {
        return Err(Error::Domain);
    }
    // Column scales cancel in K(PK)⁻¹ where P holds the rows of
    // powers below. Keep K and the reference system integral.
    let k = Matrix::from_rows(kernel.into_iter().map(|(_, v)| v).collect()).transpose();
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
    // Solve (PK)X = I[:, :d] by taking the kernel of [PK | −I[:, :d]].
    // The last column of (PK)⁻¹ in the odd system multiplies a known
    // zero. Exactly the last d variables must be free for PK to be
    // invertible. Each vector then gives one column of X with a single
    // common denominator at its free coordinate.
    let system = powers.mul(&k);
    let mut augmented = Matrix::<Int>::zeros(r, r + d);
    for i in 0..r {
        for j in 0..r {
            augmented.set(i, j, system.get(i, j).clone());
        }
        if i < d {
            augmented.set(i, r + i, -Int::ONE);
        }
    }
    let inverse = integral_kernel(&augmented);
    if inverse.len() != d {
        return Err(Error::Domain);
    }
    let mut out = Matrix::<Rational>::zeros(n, d);
    for (j, (variable, x)) in inverse.into_iter().enumerate() {
        if variable != r + j {
            return Err(Error::Domain);
        }
        for (i, row) in k.as_slice().chunks_exact(r).enumerate() {
            let mut y = Int::ZERO;
            for (a, b) in row.iter().zip(&x) {
                y.addmul(a, b);
            }
            out.set(i, j, Rational::new(y, x[variable].clone()));
        }
    }
    Ok(out)
}
