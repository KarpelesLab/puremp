//! Exact Hecke operators on the full level-one cusp space.
use super::super::{
    MAX_LIMBS, MAX_ORDER, QExpansion, charge_rational, check_order,
    hecke::{index, prime_powers},
};
use super::{LevelOneCuspForm, ModularFormBasis};
use crate::{
    Int, Matrix, Rational, Result,
    lfunctions::{DirichletSeries, EulerFactor},
};
use alloc::{vec, vec::Vec};

mod coefficients;
mod eigenforms;
mod polynomial;
mod trace;
use crate::matrix::word;
pub use eigenforms::{HeckeEigenforms, HeckeEmbeddings};
use trace::TraceFormula;

// Positive cusp dimension and 1 ≤ n ≤ 65,536 are checked by the caller.
pub(in crate::lfunctions::modular) fn trace_at(weight: u32, n: usize) -> Int {
    TraceFormula::new(weight, n).trace(n)
}

// The direct formula visits O(N√N) terms. For long tables in small
// spaces it is cheaper to expand d basis vectors. The crossover is
// empirical and the basis construction itself is limited to N ≤ 8192.
fn prefer_sieve(d: usize, through: usize) -> bool {
    through > 8192 || through <= (8 * d).pow(2)
}

fn trace_expansion(weight: u32, through: usize) -> Result<QExpansion> {
    let mut a = Vec::with_capacity(through + 1);
    a.push(Rational::ZERO);
    a.extend(trace::prefix(weight, through).map(Rational::from));
    QExpansion::new(0, a)
}

impl ModularFormBasis {
    /// Dimension of the cusp space. Its basis omits the constant-term
    /// vector and starts at q¹ whenever the dimension is positive.
    pub fn cusp_dimension(&self) -> usize {
        self.dimension().saturating_sub(1)
    }

    /// Trace of Tₘ on all cusp forms of this weight, using the level-one
    /// Eichler–Selberg formula. Supports 1 ≤ m ≤ 65,536 independently
    /// of the stored Fourier precision.
    pub fn cusp_hecke_trace(&self, m: usize) -> Result<Int> {
        index(m)?;
        if self.cusp_dimension() == 0 {
            return Ok(Int::ZERO);
        }
        Ok(trace_at(self.weight(), m))
    }

    /// Traces of T₁ through T_N on the cusp space as an integral
    /// Dirichlet series, for 0 ≤ N ≤ 65,536. The basis may be shorter.
    /// Empty cusp spaces give a zero series. The table may contain
    /// at most 2²² integer limbs in total.
    pub fn cusp_hecke_traces(&self, through: usize) -> Result<DirichletSeries> {
        check_order(through)?;
        let d = self.cusp_dimension();
        if d == 0 {
            return DirichletSeries::new(vec![Int::ZERO; through]);
        }
        if d < through && through <= self.through() {
            // The triangular basis and trace coefficients are integral,
            // so all coordinates are integral too. Only combine the
            // requested columns, even if the basis is much longer.
            let form = self.cusp_trace_form()?;
            let mut values = Vec::with_capacity(through);
            for n in 1..=through {
                let mut x = Int::ZERO;
                for (i, c) in form.coordinates[1..].iter().take(n).enumerate() {
                    debug_assert!(c.denominator().is_one());
                    x.addmul(c.numerator(), self.cusp_entry(i, n));
                }
                values.push(x);
            }
            return DirichletSeries::new(values);
        }
        if self.weight() == 12 {
            return DirichletSeries::ramanujan_tau(through);
        }
        if d == 1 && through > 64 {
            // The trace form is E_{k−12} Δ. A single product needs
            // no full basis and supports the entire requested range.
            return super::super::basis::element(self.weight(), 1, through)?.to_dirichlet_series();
        }
        if !prefer_sieve(d, through) {
            return self
                .cusp_trace_form()?
                .q_expansion(through)?
                .to_dirichlet_series();
        }
        DirichletSeries::new(trace::prefix(self.weight(), through).collect())
    }

    /// The cusp form whose coefficient at qⁿ is the trace of Tₙ for
    /// every n ≥ 1. It is the sum of all normalized cusp eigenforms,
    /// with every conjugate counted. Requires a positive even weight.
    pub fn cusp_trace_form(&self) -> Result<LevelOneCuspForm> {
        let d = self.cusp_dimension();
        // These d coefficients determine a unique cusp form because
        // the cusp basis starts with q, q², …, qᵈ. The simultaneous
        // eigenbasis gives the stated identity at every later index.
        self.cusp_form(&trace_expansion(self.weight(), d)?)
    }

    /// Trace of Tₘ Tₙ on the cusp space. The two indices independently
    /// range from 1 to 65,536, including pairs whose product exceeds the
    /// limit for an individual operator.
    pub fn cusp_hecke_product_trace(&self, m: usize, n: usize) -> Result<Int> {
        index(m)?;
        index(n)?;
        let d = self.cusp_dimension();
        let mut sum = Int::ZERO;
        if d == 0 {
            return Ok(sum);
        }
        if m <= MAX_ORDER / n {
            // T_m T_n = ∑ a^(k−1) T_(mn/a²) over common divisors.
            let mut formula = TraceFormula::new(self.weight(), m * n);
            for a in 1..=m.min(n) {
                if m.is_multiple_of(a) && n.is_multiple_of(a) {
                    let c = Int::from(a).pow(u64::from(self.weight() - 1));
                    sum.addmul(&c, &formula.trace((m / a) * (n / a)));
                }
            }
        } else {
            // Only the diagonal of the product is needed. Avoid forming
            // m*n, which may overflow a 32-bit index.
            let x = self.cusp_hecke_matrix(m)?;
            let y = if m == n {
                &x
            } else {
                &self.cusp_hecke_matrix(n)?
            };
            for i in 0..d {
                for j in 0..d {
                    sum.addmul(x.get(i, j), y.get(j, i));
                }
            }
        }
        Ok(sum)
    }

    /// Traces of Tₘʲ on the cusp space for 0 ≤ j ≤ `through`, starting
    /// with the dimension. Requires 1 ≤ m ≤ 65,536 and through ≤ 65,536.
    /// The table may contain at most 2²² limbs in total.
    pub fn cusp_hecke_power_traces(&self, m: usize, through: usize) -> Result<Vec<Int>> {
        index(m)?;
        check_order(through)?;
        let d = self.cusp_dimension();
        if d == 0 || m == 1 || through == 0 {
            return Ok(vec![Int::from(d); through + 1]);
        }
        if through == 1 {
            return Ok(vec![Int::from(d), self.cusp_hecke_trace(m)?]);
        }
        // The logarithmic derivative of det(I − X T_m) encodes the
        // positive powers. Zero eigenvalues drop out of that polynomial
        // but still count toward the dimension at j=0.
        let chi = self.cusp_hecke_polynomial(m)?;
        let det = EulerFactor::new(chi.coeffs().iter().rev().cloned().collect())?;
        let mut sums = det.power_sums(through)?;
        sums[0] = Int::from(d);
        Ok(sums)
    }

    /// Integral matrix of Tₘ on the cusp space. Column j gives the
    /// coefficients of the image of `forms()[j + 1]` in `forms()[1..]`.
    /// Requires 1 ≤ m ≤ 65,536. Short prefixes are extended internally
    /// as needed. A zero-dimensional space gives a 0 × 0 matrix.
    pub fn cusp_hecke_matrix(&self, m: usize) -> Result<Matrix<Int>> {
        index(m)?;
        action(self.weight(), self.cusp_dimension(), m, Some(self))
    }

    // Every basis vector is integral. The seed weights are 0, 4, 6,
    // 8, 10, 14 and the remaining factors are E₄³ and Δ.
    fn cusp_entry(&self, i: usize, n: usize) -> &Int {
        let c = &self.forms()[i + 1].coefficients()[n];
        debug_assert!(c.denominator().is_one());
        c.numerator()
    }

    // The q¹,…,qᵈ coefficients form a unit lower triangular matrix A
    // on the cusp basis. Solve Aᵀ c = (a_m(f_j)) to get T_m = ∑ c_i T_i.
    fn fourier_coordinates(&self, m: usize) -> Vec<Int> {
        let d = self.cusp_dimension();
        let mut c = vec![Int::ZERO; d];
        for j in (0..d).rev() {
            let mut x = self.cusp_entry(j, m).clone();
            for (i, v) in c.iter().enumerate().skip(j + 1) {
                x.submul(self.cusp_entry(j, i + 1), v);
            }
            c[j] = x;
        }
        c
    }

    // Compute the first d coefficients of the images, then solve the
    // unit triangular system A M = images for all columns at once.
    fn combine_hecke<'a>(&self, terms: impl Iterator<Item = (usize, &'a Int)>) -> Matrix<Int> {
        let d = self.cusp_dimension();
        let mut images = Matrix::<Int>::zeros(d, d);
        let data = images.as_mut_slice();
        for (m, c) in terms {
            if c.is_zero() {
                continue;
            }
            for a in 1..=d.min(m) {
                if !m.is_multiple_of(a) {
                    continue;
                }
                let scale = c.mul(&Int::from(a).pow(u64::from(self.weight() - 1)));
                for i in 1..=d / a {
                    let row = &mut data[(a * i - 1) * d..a * i * d];
                    for (j, x) in row.iter_mut().enumerate() {
                        x.addmul(&scale, self.cusp_entry(j, (m / a) * i));
                    }
                }
            }
        }
        for i in 1..d {
            let (head, tail) = data.split_at_mut(i * d);
            for (j, row) in head.chunks_exact(d).enumerate() {
                let a = self.cusp_entry(j, i + 1);
                for (x, y) in tail.iter_mut().zip(row) {
                    x.submul(a, y);
                }
            }
        }
        images
    }

    // The Fourier formula needs m·d coefficients. Beyond that range
    // we use only T_1 through T_d, requiring d² coefficients. Large
    // primes may use the trace pairing to avoid tabulating up to p.
    fn single_operator(&self, m: usize) -> Result<Matrix<Int>> {
        let d = self.cusp_dimension();
        if m * d <= self.through() {
            return Ok(self.combine_hecke(core::iter::once((m, &Int::ONE))));
        }
        let c = if m <= self.through() {
            self.fourier_coordinates(m)
        } else {
            trace::prime_coordinates(self.weight(), d, m)?
        };
        Ok(self.combine_hecke((1..).zip(&c)))
    }
}

impl LevelOneCuspForm {
    // Recognize a trace form by all its coordinates. A leading
    // coefficient other than d rules it out without building a basis.
    fn is_trace_form(&self) -> Result<bool> {
        let d = self.coordinates.len().saturating_sub(1);
        if d == 0 {
            return Ok(true);
        }
        if self.coordinates[1] != Rational::from(d as i64) {
            return Ok(false);
        }
        Ok(d == 1 || *self == ModularFormBasis::new(self.weight, d)?.cusp_trace_form()?)
    }

    pub(super) fn trace_expansion(&self, through: usize) -> Result<Option<QExpansion>> {
        let d = self.coordinates.len().saturating_sub(1);
        if through >= 2 * d && prefer_sieve(d, through) && self.is_trace_form()? {
            return trace_expansion(self.weight, through).map(Some);
        }
        Ok(None)
    }

    /// Apply Tₘ and return the resulting cusp form in the same weight.
    /// Supports 1 ≤ m ≤ 65,536. The resulting form can be expanded at
    /// any supported precision, independently of m.
    pub fn hecke(&self, m: usize) -> Result<Self> {
        index(m)?;
        if m == 1 || self.coordinates.iter().all(Rational::is_zero) {
            return Ok(self.clone());
        }
        let d = self.coordinates.len() - 1;
        let matrix = action(self.weight, d, m, None)?;
        let mut coordinates = vec![Rational::ZERO; d + 1];
        let mut remaining = MAX_LIMBS - 1;
        for (x, row) in coordinates[1..]
            .iter_mut()
            .zip(matrix.as_slice().chunks_exact(d))
        {
            for (a, y) in row.iter().zip(&self.coordinates[1..]) {
                if !a.is_zero() && !y.is_zero() {
                    x.addmul(&Rational::from(a.clone()), y);
                }
            }
            charge_rational(&mut remaining, x)?;
        }
        Ok(Self {
            weight: self.weight,
            coordinates,
        })
    }
}

fn action(
    weight: u32,
    d: usize,
    m: usize,
    basis: Option<&ModularFormBasis>,
) -> Result<Matrix<Int>> {
    if d == 0 || m == 1 {
        return Ok(Matrix::<Int>::identity(d));
    }
    if let Some(b) = basis
        && b.through() >= (m * d).min(m.max(d * d))
    {
        return b.single_operator(m);
    }

    if d == 1 {
        return Ok(Matrix::new(1, 1, vec![trace_at(weight, m)]));
    }
    let factors = prime_powers(m)?;
    // Avoid generating a very long high-weight basis for a single
    // coefficient. A basis already present can be used in full.
    let p = factors.last().unwrap().0;
    let available = basis.map_or(0, ModularFormBasis::through);
    let limit = (80_000 / d).min(8192).max(available);
    let needed = if p > limit {
        d * d
    } else {
        (p * d).min(p.max(d * d))
    };
    let extended;
    let b = if let Some(b) = basis
        && b.through() >= needed
    {
        b
    } else {
        extended = ModularFormBasis::new(weight, needed)?;
        &extended
    };
    let mut result: Option<Matrix<Int>> = None;
    for (p, e) in factors {
        let t = b.single_operator(p)?;
        let term = if e == 1 {
            t
        } else {
            let scale = Int::from(p).pow(u64::from(weight - 1));
            let mut prev = Matrix::<Int>::identity(d);
            let mut current = t.clone();
            for _ in 1..e {
                let mut next = t.mul(&current);
                for (x, y) in next.as_mut_slice().iter_mut().zip(prev.as_slice()) {
                    x.submul(&scale, y);
                }
                prev = current;
                current = next;
            }
            current
        };
        result = Some(match result {
            None => term,
            Some(other) => other.mul(&term),
        });
    }
    Ok(result.unwrap())
}
