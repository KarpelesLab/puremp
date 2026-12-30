//! Exact Manin equations and the period polynomials of rational eigenforms.
use super::LevelOneCuspForm;
use crate::{Error, Int, Matrix, Poly, Rational, Result, RoundingMode};
use alloc::{vec, vec::Vec};

mod hecke;
pub use hecke::HeckePeriodRelations;

const MAX_WEIGHT: u32 = 128;

/// Integer relations satisfied by the completed critical values of any
/// rational level-one cusp form. Columns are grouped by parity of s.
#[doc = include_str!("../../../../docs/periods.md")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManinRelations {
    weight: u32,
    odd: Matrix<Int>,
    even: Matrix<Int>,
}

fn check_weight(weight: u32) -> Result<()> {
    if weight == 0 || !weight.is_multiple_of(2) {
        return Err(Error::Domain);
    }
    if weight > MAX_WEIGHT {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

impl ManinRelations {
    /// Construct both systems for a positive even weight k ≤ 128.
    pub fn new(weight: u32) -> Result<Self> {
        check_weight(weight)?;
        Ok(Self {
            weight,
            odd: equations(weight, 0, None),
            even: equations(weight, 1, None),
        })
    }

    /// The weight of the modular forms.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Equations on Λ(f,1), Λ(f,3), …, Λ(f,k−1).
    pub fn odd(&self) -> &Matrix<Int> {
        &self.odd
    }

    /// Equations on Λ(f,2), Λ(f,4), …, Λ(f,k−2).
    pub fn even(&self) -> &Matrix<Int> {
        &self.even
    }

    /// A rational basis of the kernel of [`Self::odd`]. The equations
    /// alone can admit solutions beyond the cuspidal periods.
    pub fn odd_kernel(&self) -> Vec<Vec<Rational>> {
        kernel(&self.odd)
    }

    /// A rational basis of the kernel of [`Self::even`].
    pub fn even_kernel(&self) -> Vec<Vec<Rational>> {
        kernel(&self.even)
    }
}

/// Exact critical ratios and normalized parts of the period polynomial
/// of a rational T₂ eigenform. See [`ManinRelations`] for the derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CriticalPeriods {
    weight: u32,
    eigenvalue: Int,
    ratios: Vec<Rational>,
}

impl CriticalPeriods {
    /// Weight k of the form.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// The exact T₂ eigenvalue used to isolate the periods.
    pub fn t2_eigenvalue(&self) -> &Int {
        &self.eigenvalue
    }

    /// Ratios in increasing order of s, starting at 1.
    pub fn ratios(&self) -> &[Rational] {
        &self.ratios
    }

    /// Λ(f,s) divided by Λ(f,1) for odd s and by Λ(f,2) for even s.
    /// Returns `None` outside the critical range.
    pub fn ratio(&self, s: u32) -> Option<&Rational> {
        self.ratios.get(s.checked_sub(1)? as usize)
    }

    /// Exact Λ(f,s)/Λ(f,t). Both indices must be critical and of the
    /// same parity, and the denominator must be nonzero.
    pub fn quotient(&self, s: u32, t: u32) -> Result<Rational> {
        let a = self.ratio(s).ok_or(Error::Domain)?;
        let b = self.ratio(t).ok_or(Error::Domain)?;
        if s % 2 != t % 2 || b.is_zero() {
            return Err(Error::Domain);
        }
        Ok(a.div(b))
    }

    /// Exact L(f,s) / ((2π)^(s−t) L(f,t)). The restrictions of
    /// [`Self::quotient`] apply.
    pub fn scaled_l_quotient(&self, s: u32, t: u32) -> Result<Rational> {
        let ratio = self.quotient(s, t)?;
        let factor = Rational::new(
            Int::factorial(u64::from(t - 1)),
            Int::factorial(u64::from(s - 1)),
        );
        Ok(ratio.mul(&factor))
    }

    /// Even part of ∫₀^{i∞} f(z)(z−X)^(k−2) dz divided by i Λ(f,1).
    pub fn even_polynomial(&self) -> Poly<Rational> {
        self.polynomial(0)
    }

    /// Odd part of ∫₀^{i∞} f(z)(z−X)^(k−2) dz divided by Λ(f,2).
    pub fn odd_polynomial(&self) -> Poly<Rational> {
        self.polynomial(1)
    }

    fn polynomial(&self, parity: usize) -> Poly<Rational> {
        let w = self.weight as usize - 2;
        let mut coefficients = vec![Rational::ZERO; w + 1];
        for j in (parity..=w).step_by(2) {
            let c = with_phase(choose(w, j), j);
            coefficients[w - j] = self.ratios[j].mul(&Rational::from(c));
        }
        Poly::new(coefficients)
    }
}

impl LevelOneCuspForm {
    /// Exact completed critical ratios and period polynomials of a
    /// nonzero rational T₂ eigenform. Verifies the eigenrelation from
    /// exact Fourier coefficients and requires one-dimensional augmented
    /// Manin kernels in both parities. Uses certified enclosures only to
    /// establish that the reference periods are nonzero.
    ///
    /// Unsupported forms give [`Error::Domain`]. Weights above 128 or
    /// exhaustion of the numerical certification budget give
    /// [`Error::ResourceLimit`].
    pub fn critical_periods(&self) -> Result<CriticalPeriods> {
        check_weight(self.weight)?;
        let pivot = self
            .coordinates
            .iter()
            .position(|x| !x.is_zero())
            .ok_or(Error::Domain)?;
        self.tail_bound()?;
        // A weight-k form in the exact basis is determined by the terms
        // through q^(dimension−1). Compute twice as many before applying T₂.
        let last = self.coordinates.len() - 1;
        let f = self.q_expansion(2 * last)?;
        let image = f.hecke(self.weight, 2)?;
        let eigenvalue = image.coefficients()[pivot].div(&f.coefficients()[pivot]);
        if image != f.truncate(last as i32)?.scale(&eigenvalue)? {
            return Err(Error::Domain);
        }
        // In the triangular integral basis T₂ has integral entries, so
        // any rational eigenvalue is integral.
        let eigenvalue = eigenvalue.to_integer().ok_or(Error::Domain)?;
        let mut ratios = vec![Rational::ZERO; self.weight as usize - 1];
        for parity in 0..2 {
            let matrix = equations(self.weight, parity, Some(&eigenvalue));
            let basis = kernel(&matrix);
            let [row] = basis.as_slice() else {
                return Err(Error::Domain);
            };
            if row[0].is_zero()
                || self
                    .checked_completed_l(parity as u32 + 1, 16, RoundingMode::TowardZero)?
                    .is_zero()
            {
                return Err(Error::Domain);
            }
            for (out, x) in ratios.iter_mut().skip(parity).step_by(2).zip(row) {
                *out = x.div(&row[0]);
            }
        }
        Ok(CriticalPeriods {
            weight: self.weight,
            eigenvalue,
            ratios,
        })
    }
}

fn choose(n: usize, k: usize) -> Int {
    Int::binomial(n as u64, k as u64)
}

// C_t = i^(t+1) Λ(f,t+1). In the even t columns factor out i,
// and in the odd t columns factor out −1.
fn with_phase(value: Int, t: usize) -> Int {
    if (t / 2).is_multiple_of(2) {
        value
    } else {
        -value
    }
}

// Coefficient of C_t(f) in C_j(T₂ f), before removing the phases.
fn t2_entry(w: usize, j: usize, t: usize) -> Int {
    // The third term in T₂ gives a path from 1/2 to ∞.
    // Split through 0 and substitute z=u/(2u+1) on 0→1/2.
    let mut coefficient = Int::ZERO;
    if t <= j {
        let v = choose(j, t);
        coefficient += if (j - t).is_multiple_of(2) { v } else { -v };
    }
    if t <= w - j {
        let v = choose(w - j, t);
        coefficient += if j.is_multiple_of(2) { -v } else { v };
    }
    coefficient = coefficient.mul_2k(t as u64);
    if t == j {
        coefficient += Int::ONE.mul_2k(j as u64);
        coefficient += Int::ONE.mul_2k((w - j) as u64);
    }
    coefficient
}

fn equations(weight: u32, parity: usize, eigenvalue: Option<&Int>) -> Matrix<Int> {
    let w = weight as usize - 2;
    let cols = (w + 2 - parity) / 2;
    let rows = cols + (w + 1) * (1 + usize::from(eigenvalue.is_some()));
    let mut a = Matrix::<Int>::zeros(rows, cols);
    // Reflection Λ(f,s) = ε Λ(f,k−s).
    let sign = if weight.is_multiple_of(4) {
        Int::ONE
    } else {
        -Int::ONE
    };
    for i in 0..cols {
        a.set(i, i, Int::ONE);
        a.as_mut_slice()[i * cols + cols - 1 - i] -= &sign;
    }
    for j in 0..=w {
        for c in 0..cols {
            let t = 2 * c + parity;
            // Split 0→∞ through 1, using z=u/(u+1) and z=u+1.
            let mut relation = Int::ZERO;
            if t >= j {
                relation += choose(w - j, t - j);
            }
            if t <= j {
                relation += choose(j, t);
            }
            if t == j {
                relation -= Int::ONE;
            }
            a.set(cols + j, c, with_phase(relation, t));

            if let Some(eigenvalue) = eigenvalue {
                let mut coefficient = t2_entry(w, j, t);
                if t == j {
                    coefficient -= eigenvalue;
                }
                a.set(cols + w + 1 + j, c, with_phase(coefficient, t));
            }
        }
    }
    a
}

// Normalize each basis vector at its designated free coordinate.
fn kernel(matrix: &Matrix<Int>) -> Vec<Vec<Rational>> {
    integral_kernel(matrix)
        .into_iter()
        .map(|(variable, v)| {
            let scale = v[variable].clone();
            v.into_iter()
                .map(|x| Rational::new(x, scale.clone()))
                .collect()
        })
        .collect()
}

// Fraction-free forward elimination bounds intermediates by minors.
fn integral_kernel(matrix: &Matrix<Int>) -> Vec<(usize, Vec<Int>)> {
    let (m, n) = (matrix.rows(), matrix.cols());
    let mut data = matrix.as_slice().to_vec();
    let mut pivots = Vec::new();
    let mut free = Vec::new();
    let mut prev = Int::ONE;
    for col in 0..n {
        let row = pivots.len();
        let Some(pivot) = (row..m).find(|&i| !data[i * n + col].is_zero()) else {
            free.push(col);
            continue;
        };
        if pivot != row {
            for j in col..n {
                data.swap(row * n + j, pivot * n + j);
            }
        }
        let (head, tail) = data[row * n..].split_at_mut(n);
        crate::matrix::bareiss_rows(head, tail, col, &prev, false);
        prev = head[col].clone();
        pivots.push(col);
    }
    // The last pivot is the signed determinant of the independent
    // rows and pivot columns. Setting a free variable to that value
    // makes every back substitution integral by Cramer's rule.
    let mut basis = Vec::with_capacity(free.len());
    for variable in free {
        let mut x = vec![Int::ZERO; n];
        x[variable] = prev.clone();
        for (i, &col) in pivots.iter().enumerate().rev() {
            let row = &data[i * n..(i + 1) * n];
            let mut v = Int::ZERO;
            for (a, b) in row[col + 1..].iter().zip(&x[col + 1..]) {
                v.submul(a, b);
            }
            x[col] = v.div_exact(&row[col]);
        }
        let content = x.iter().fold(Int::ZERO, |g, a| g.gcd(a));
        if !content.is_one() {
            for value in &mut x {
                *value = value.div_exact(&content);
            }
        }
        basis.push((variable, x));
    }
    basis
}
