//! Exact simultaneous normalized eigenforms via the level-one trace form.
use super::{
    MAX_LIMBS, ModularFormBasis, coefficients::coefficient_row, polynomial::characteristic,
    prime_powers, word,
};
use crate::{Error, Int, Matrix, ModInt, Poly, Result, lfunctions::euler::charge};
use alloc::{vec, vec::Vec};

mod embeddings;
pub use embeddings::HeckeEmbeddings;

/// All normalized Hecke eigenforms in a nonzero level-one cusp space.
///
/// For each root α of the characteristic polynomial χ of T₂, the nth
/// coefficient is Nₙ(α) / χ′(α). Both polynomials are integral.
/// The construction certifies that the roots are simple.
#[doc = include_str!("../../../../../docs/hecke_eigenforms.md")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeckeEigenforms {
    weight: u32,
    polynomial: Poly<Int>,
    coordinates: Matrix<Int>,
    numerators: Vec<Poly<Int>>,
}

impl ModularFormBasis {
    /// Compute all normalized cusp eigenforms through the basis precision,
    /// parametrized by the eigenvalue of T₂. See [`HeckeEigenforms`].
    /// An empty cusp space gives [`Error::Domain`]. The table is limited
    /// to 2²² limbs. Failure to certify a simple spectrum with four word
    /// primes also gives [`Error::ResourceLimit`].
    pub fn cusp_eigenforms(&self) -> Result<HeckeEigenforms> {
        let d = self.cusp_dimension();
        if d == 0 {
            return Err(Error::Domain);
        }
        let t = self.cusp_hecke_matrix(2)?;
        let polynomial = Poly::new(characteristic(&t, self.weight(), 2));
        if !simple_spectrum(&polynomial) {
            return Err(Error::ResourceLimit);
        }
        let trace: Vec<_> = self
            .cusp_trace_form()?
            .coordinates
            .iter()
            .skip(1)
            .map(|x| x.to_integer().ok_or(Error::Domain))
            .collect::<Result<_>>()?;
        let coordinates = eigenvectors(&t, &polynomial, &trace);
        let mut remaining = MAX_LIMBS;
        for c in polynomial.coeffs().iter().chain(coordinates.as_slice()) {
            charge(&mut remaining, c)?;
        }
        let mut numerators = Vec::with_capacity(self.through() + 1);
        for n in 0..=self.through() {
            let row = (0..d.min(n)).map(|i| self.cusp_entry(i, n));
            let coeff = project(row, &coordinates);
            for x in coeff.coeffs() {
                charge(&mut remaining, x)?;
            }
            numerators.push(coeff);
        }
        debug_assert_eq!(numerators[1], polynomial.derivative());
        Ok(HeckeEigenforms {
            weight: self.weight(),
            polynomial,
            coordinates,
            numerators,
        })
    }
}

impl HeckeEigenforms {
    /// Weight of the simultaneous eigenforms.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Number of eigenforms including conjugates.
    pub fn dimension(&self) -> usize {
        self.coordinates.rows()
    }

    /// Last exponent in the precomputed Fourier table.
    pub fn through(&self) -> usize {
        self.numerators.len() - 1
    }

    /// Monic χ(X) = det(XI − T₂), with one root per eigenform.
    pub fn polynomial(&self) -> &Poly<Int> {
        &self.polynomial
    }

    /// The common denominator χ′(X). It equals N₁(X) by normalization.
    pub fn denominator(&self) -> &Poly<Int> {
        &self.numerators[1]
    }

    /// Integral Fourier numerators N₀ through N_N, starting with zero.
    pub fn coefficient_numerators(&self) -> &[Poly<Int>] {
        &self.numerators
    }

    /// Row i contains the ascending coefficients of the numerator of
    /// the coordinate on basis vector `forms()[i + 1]`.
    pub fn coordinate_numerators(&self) -> &Matrix<Int> {
        &self.coordinates
    }

    /// Integral numerator Nₙ, including indices beyond the stored table.
    /// Any machine-sized n whose prime divisors are at most 65,536 is
    /// supported. A larger prime divisor gives [`Error::ResourceLimit`].
    pub fn coefficient_numerator(&self, n: usize) -> Result<Poly<Int>> {
        if let Some(p) = self.numerators.get(n) {
            return Ok(p.clone());
        }
        let row = coefficient_row(self.weight, self.dimension(), prime_powers(n)?)?;
        Ok(project(row.iter(), &self.coordinates))
    }
}

// A monic polynomial with repeated roots in characteristic zero has
// a repeated monic factor modulo every prime. One squarefree reduction
// therefore certifies all the denominators at once.
fn simple_spectrum(chi: &Poly<Int>) -> bool {
    word::primes().take(4).any(|p| {
        let zero = ModInt::new(Int::ZERO, Int::from(p));
        let f = Poly::new(chi.coeffs().iter().map(|x| zero.of(x.clone())).collect());
        f.gcd(&f.derivative()).degree() == Some(0)
    })
}

// The columns of V represent the vector polynomial
// V(X) = (χ(X)−χ(T₂))/(X−T₂) applied to the trace form.
// For a root α only the α-eigencomponent survives, scaled by χ′(α).
fn eigenvectors(t: &Matrix<Int>, chi: &Poly<Int>, trace: &[Int]) -> Matrix<Int> {
    let d = t.rows();
    let mut v = Matrix::<Int>::zeros(d, d);
    for j in (0..d).rev() {
        for (i, c) in trace.iter().enumerate() {
            let mut x = c.mul(&chi.coeffs()[j + 1]);
            if j + 1 < d {
                for k in 0..d {
                    x.addmul(t.get(i, k), v.get(k, j + 1));
                }
            }
            v.set(i, j, x);
        }
    }
    v
}

fn project<'a>(row: impl Iterator<Item = &'a Int>, coordinates: &Matrix<Int>) -> Poly<Int> {
    let d = coordinates.rows();
    let mut out = vec![Int::ZERO; d];
    for (x, v) in row.zip(coordinates.as_slice().chunks_exact(d)) {
        if !x.is_zero() {
            for (y, z) in out.iter_mut().zip(v) {
                y.addmul(x, z);
            }
        }
    }
    Poly::new(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_spectrum_is_checked() {
        let factor = Poly::new(vec![Int::from(-2), Int::ONE]);
        assert!(!simple_spectrum(&factor.mul(&factor)));
        // The first reduction has a repeated root. A second prime suffices.
        let p = Int::from(word::primes().next().unwrap());
        assert!(simple_spectrum(&Poly::new(vec![Int::ZERO, p, Int::ONE])));
    }
}
