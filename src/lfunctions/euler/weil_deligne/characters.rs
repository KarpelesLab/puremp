//! Extract the character on local units and the unramified Frobenius value.
use super::{DirichletCharacter, Error, EulerFactor, Int, Result, WeilDeligne};
use crate::lfunctions::QuadraticZeta;

impl DirichletCharacter {
    // Return the local character and the complementary modulus.
    fn split_at(&self, p: usize) -> Result<(Self, usize)> {
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let mut c = self.modulus();
        while c.is_multiple_of(p) {
            c /= p;
        }
        let local = if c == self.modulus() {
            Self::principal(1)?
        } else if c == 1 {
            self.clone()
        } else {
            self.local_character(self.modulus() / c, c)
        };
        Ok((local, c))
    }

    /// Primitive character on the p-adic units obtained by keeping the
    /// p-primary component of χ. Trivial when p does not divide the
    /// conductor. A nonprime index gives [`Error::Domain`].
    pub fn local_component(&self, p: usize) -> Result<Self> {
        Ok(self.split_at(p)?.0.primitive())
    }

    /// Local parameter of a primitive character at p. Write χ = χₚ χ′
    /// with χ′ of conductor coprime to p. Store χₚ as the character on
    /// units and χ′(p) as the Frobenius parameter. This supports nonreal
    /// inertia when χ′(p) is ±1.
    ///
    /// Returns [`Error::Domain`] for an imprimitive input, nonprime index
    /// or nonintegral Frobenius value. For an induced character use
    /// [`Self::primitive`] to select the primitive L-function.
    pub fn weil_deligne(&self, p: usize) -> Result<WeilDeligne> {
        let (inertia, phase) = self.local_data(p)?;
        let alpha = if phase == 0 {
            1
        } else if phase * 2 == self.order() {
            -1
        } else {
            return Err(Error::Domain);
        };
        WeilDeligne::block(
            p,
            EulerFactor::from_parameters(&[Int::from(alpha)])?,
            1,
            inertia,
        )
    }
    // Keep the Frobenius phase in the original character's order.
    pub(in crate::lfunctions) fn local_data(&self, p: usize) -> Result<(Self, usize)> {
        if !self.is_primitive() {
            return Err(Error::Domain);
        }
        let (inertia, c) = self.split_at(p)?;
        let complement;
        let unramified = if c == self.modulus() {
            self
        } else if c == 1 {
            return Ok((inertia, 0));
        } else {
            complement = self.local_character(c, self.modulus() / c);
            &complement
        };
        let phase = unramified.exponent(p).ok_or(Error::Domain)?;
        Ok((inertia, phase * (self.order() / unramified.order())))
    }
}

impl QuadraticZeta {
    /// Local parameter of ζ_K as the direct sum of 1 and χ_D.
    /// Its conductor exponent is the valuation of the discriminant at p.
    pub fn weil_deligne(&self, p: usize) -> Result<WeilDeligne> {
        let v = self.character().weil_deligne(p)?;
        WeilDeligne::unramified(p, EulerFactor::from_parameters(&[Int::ONE])?)?.direct_sum(&v)
    }
}

impl WeilDeligne {
    /// Tensor by a primitive character, including at primes dividing its
    /// conductor. Restrict the twist to the same unramified extension.
    /// See [`DirichletCharacter::weil_deligne`] for integrality requirements.
    pub fn twist(&self, chi: &DirichletCharacter) -> Result<Self> {
        self.tensor(&chi.weil_deligne(self.prime)?.base_change(self.degree)?)
    }
}
