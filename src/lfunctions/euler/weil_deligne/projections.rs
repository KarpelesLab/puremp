//! Compute only what survives in the Euler factor or conductor.
use super::{
    Builder, Error, EulerFactor, MAX_DEGREE, MAX_PRODUCTS, Result, WeilDeligne, WeilDeligneBlock,
    string,
};
use crate::lfunctions::DirichletCharacter;

fn charge(remaining: &mut usize, period: usize) -> Result<()> {
    *remaining = remaining.checked_sub(period).ok_or(Error::ResourceLimit)?;
    Ok(())
}

impl WeilDeligneBlock {
    fn cancels(&self, b: &Self, remaining: &mut usize) -> Result<bool> {
        let (x, y) = (&self.inertia, &b.inertia);
        if self.exponent != b.exponent || x.order() != y.order() {
            return Ok(false);
        }
        if self.exponent == 0 {
            return Ok(true);
        }
        charge(remaining, x.modulus())?;
        // The two primitive characters have the same modulus and order.
        Ok(
            (0..x.modulus()).all(|i| match (x.exponent(i), y.exponent(i)) {
                (None, None) | (Some(0), Some(0)) => true,
                (Some(u), Some(v)) => u + v == x.order(),
                _ => false,
            }),
        )
    }

    fn product_exponent(&self, b: &Self, prime: usize, remaining: &mut usize) -> Result<usize> {
        // Distinct conductors cannot cancel on the deepest subgroup.
        if self.exponent != b.exponent || self.exponent == 0 {
            return Ok(self.exponent.max(b.exponent));
        }
        if self.exponent == 1 {
            return Ok(usize::from(!self.cancels(b, remaining)?));
        }
        charge(remaining, self.inertia.modulus())?;
        Ok(self
            .inertia
            .checked_mul(&b.inertia)?
            .conductor()
            .ilog(prime) as usize)
    }
}

impl WeilDeligne {
    /// Euler factor of the tensor product, skipping pairs with nontrivial
    /// product inertia. Only the local degree must fit the degree limit,
    /// even if the dimension of the tensor product is larger.
    pub fn tensor_euler_factor(&self, rhs: &Self) -> Result<EulerFactor> {
        self.compatible(rhs)?;
        let mut remaining = MAX_PRODUCTS;
        let mut out = Builder::default();
        let mut q = None;
        for a in &self.blocks {
            for b in &rhs.blocks {
                if !a.cancels(b, &mut remaining)? {
                    continue;
                }
                let m = a.length.min(b.length);
                if a.kernel.degree() * b.kernel.degree() > (MAX_DEGREE - out.dimension) / m {
                    return Err(Error::ResourceLimit);
                }
                let f = a.kernel.tensor(&b.kernel)?;
                let kernel = if m == 1 {
                    f
                } else {
                    let cardinality = match &q {
                        Some(v) => v,
                        None => q.insert(self.residue_cardinality()?),
                    };
                    string(&f, m, cardinality)?
                };
                out.push(WeilDeligneBlock {
                    kernel,
                    length: 1,
                    inertia: DirichletCharacter::principal(1)?,
                    exponent: 0,
                })?;
            }
        }
        out.finish(self.prime, self.degree).kernel_factor()
    }

    /// Conductor exponent of the tensor product without multiplying
    /// Frobenius polynomials. Only products of equal-conductor inertia
    /// characters can require a fresh conductor calculation. This and
    /// [`Self::tensor_euler_factor`] inspect at most 2²⁴ character entries.
    pub fn tensor_conductor_exponent(&self, rhs: &Self) -> Result<usize> {
        self.compatible(rhs)?;
        let mut total = 0;
        let mut remaining = MAX_PRODUCTS;
        for a in &self.blocks {
            for b in &rhs.blocks {
                let c = a.product_exponent(b, self.prime, &mut remaining)?;
                let d = a.dimension() * b.dimension();
                total += if c == 0 {
                    d - a.length.min(b.length) * a.kernel.degree() * b.kernel.degree()
                } else {
                    c * d
                };
            }
        }
        Ok(total)
    }
}
