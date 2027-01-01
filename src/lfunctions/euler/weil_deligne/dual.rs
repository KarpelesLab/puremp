//! Determinants, contragredients and tensor products with duals.
use super::{
    Builder, DirichletCharacter, Error, EulerFactor, Int, Result, SCALAR, WeilDeligne,
    WeilDeligneBlock,
};
use crate::Rational;
use alloc::vec::Vec;

impl WeilDeligne {
    pub(super) fn q_power(&self, power: usize) -> Result<Int> {
        SCALAR.pow(&Int::from(self.prime), self.degree as u64 * power as u64)
    }

    /// Top exterior power with its inertia action. For dimension zero
    /// the result is the trivial one-dimensional parameter.
    pub fn determinant(&self) -> Result<Self> {
        let mut value = Int::ONE;
        let mut shift = 0;
        let mut ramified = Vec::new();
        for b in &self.blocks {
            let base = SCALAR.pow(&b.kernel.determinant(), b.length as u64)?;
            value = SCALAR.mul(&value, &base)?;
            shift += b.dimension() * (b.length - 1) / 2;
            if b.exponent != 0 {
                ramified.push(b);
            }
        }
        if shift > 0 {
            value = SCALAR.mul(&value, &self.q_power(shift)?)?;
        }
        // Keep the running period bounded by the next input period.
        ramified.sort_unstable_by_key(|b| b.exponent);
        let mut inertia = DirichletCharacter::principal(1)?;
        for b in ramified {
            inertia = inertia.checked_mul(&b.inertia.pow(b.dimension() as u64))?;
        }
        let mut result = Self::block(
            self.prime,
            EulerFactor::from_parameters(&[value])?,
            1,
            inertia,
        )?;
        result.degree = self.degree;
        Ok(result)
    }

    /// Scaled contragredient. Each eigenvalue α becomes scale/α and
    /// inertia characters are inverted. Zero scale and nonintegral
    /// kernel polynomials give [`Error::Domain`].
    pub fn scaled_dual(&self, scale: &Int) -> Result<Self> {
        if scale.is_zero() {
            return Err(Error::Domain);
        }
        let mut out = Builder::default();
        for b in &self.blocks {
            // Duality reverses the monodromy string. If both α and
            // scale/(q^(m−1) α) are integral, so is scale/q^(m−1).
            let (factor, remainder) = scale.div_rem_trunc(&self.q_power(b.length - 1)?);
            if !remainder.is_zero() {
                return Err(Error::Domain);
            }
            out.push(WeilDeligneBlock {
                kernel: b.kernel.scaled_dual(&factor)?,
                length: b.length,
                inertia: b.inertia.conjugate(),
                exponent: b.exponent,
            })?;
        }
        Ok(out.finish(self.prime, self.degree))
    }

    /// Tensor with the scaled contragredient of rhs, retaining monodromy
    /// and the quotient of the two inertia characters. A nonzero scale
    /// and integral output kernels are required. The dual itself need
    /// not have integral kernels.
    pub fn scaled_tensor_dual(&self, rhs: &Self, scale: &Int) -> Result<Self> {
        if scale.is_zero() {
            return Err(Error::Domain);
        }
        self.tensor_with(rhs, true, |a, b| {
            let ratio = Rational::new(scale.clone(), self.q_power(b.length - 1)?);
            a.kernel.tensor_dual_ratio(&b.kernel, &ratio)
        })
    }

    /// Scaled trace-zero endomorphisms. Remove the scalar line from
    /// V ⊗ V∨ before taking inertia invariants. Requires positive
    /// dimension and the conditions of [`Self::scaled_tensor_dual`].
    pub fn scaled_adjoint(&self, scale: &Int) -> Result<Self> {
        let first = self.blocks.first().ok_or(Error::Domain)?;
        let mut result = self.scaled_tensor_dual(self, scale)?;
        // The first diagonal product ends in a length-one string
        // with trivial inertia and an eigenvalue equal to scale.
        let index = first.length - 1;
        let block = &mut result.blocks[index];
        debug_assert!(block.length == 1 && block.exponent == 0);
        let line = EulerFactor::from_parameters(core::slice::from_ref(scale))?;
        block.kernel = block.kernel.exact_quotient(&line)?;
        if block.kernel.degree() == 0 {
            result.blocks.remove(index);
        }
        Ok(result)
    }
}
