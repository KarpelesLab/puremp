//! Local factors retaining monodromy and abelian inertia.
use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, MAX_ORDER, MAX_PRODUCTS, charge};
use crate::{Error, Int, Limits, Result, lfunctions::DirichletCharacter};
use alloc::{vec, vec::Vec};

mod characters;
mod dual;
mod powers;
mod projections;

const SCALAR: Limits = Limits::new(0, 1 << 24, 0);

/// A family of equally long monodromy strings with common scalar inertia.
/// Each reciprocal root α of the kernel polynomial contributes the
/// Frobenius eigenvalues α, qα, …, q^(m−1)α. N maps each term to the
/// preceding term and kills the first.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WeilDeligneBlock {
    kernel: EulerFactor,
    length: usize,
    inertia: DirichletCharacter,
    exponent: usize,
}

impl WeilDeligneBlock {
    /// Frobenius on ker N before taking inertia invariants.
    pub fn kernel(&self) -> &EulerFactor {
        &self.kernel
    }

    /// Size m of each Jordan block of N.
    pub fn length(&self) -> usize {
        self.length
    }

    /// Primitive character of the local units, trivial for modulus one.
    pub fn inertia(&self) -> &DirichletCharacter {
        &self.inertia
    }

    /// Exponent c of the inertia character's conductor p^c.
    pub fn inertia_exponent(&self) -> usize {
        self.exponent
    }

    /// Total number of Frobenius eigenvalues with multiplicity.
    pub fn dimension(&self) -> usize {
        self.length * self.kernel.degree()
    }
}

/// Frobenius-semisimple local parameter at p, optionally after unramified
/// base change. Each block has integral kernel polynomial and scalar
/// inertia from a character of the units of Q_p. This includes wild
/// characters of prime-power conductor up to 65,536.
///
/// [`Self::euler_factor`] uses (ker N)^I. Operations on the entire
/// parameter retain the data needed to take invariants *after* tensoring.
/// Equality compares the ordered blocks, without testing isomorphism.
///
/// [`Error::Domain`] indicates inconsistent data or different base fields.
/// The total dimension is limited to 4096, the residue degree to 2²⁰,
/// stored character periods to 2²⁴ entries and polynomial coefficients
/// to 2²² limbs in aggregate. Scalar powers of q use at most 2²⁴ bits.
/// Exceeding a budget gives [`Error::ResourceLimit`].
///
/// ```
/// use puremp::{Int, lfunctions::WeilDeligne};
/// let v = WeilDeligne::multiplicative(5, true)?;
/// let w = v.tensor(&v)?;
/// assert_eq!(w.dimension(), 4);
/// assert_eq!(w.conductor_exponent(), 2);
/// assert_eq!(w.euler_factor()?.polynomial().coeffs(),
///            [Int::ONE, Int::from(-6), Int::from(5)]);
/// # Ok::<(), puremp::Error>(())
/// ```
#[doc = include_str!("../../../docs/weil_deligne.md")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WeilDeligne {
    prime: usize,
    degree: usize,
    blocks: Vec<WeilDeligneBlock>,
}

#[derive(Default)]
struct Builder {
    blocks: Vec<WeilDeligneBlock>,
    dimension: usize,
    limbs: usize,
    phases: usize,
}

impl Builder {
    fn push(&mut self, block: WeilDeligneBlock) -> Result<()> {
        if block.length == 0 {
            return Err(Error::Domain);
        }
        let d = block.kernel.degree();
        if d == 0 {
            return Ok(());
        }
        if block.length > (MAX_DEGREE - self.dimension) / d {
            return Err(Error::ResourceLimit);
        }
        self.dimension += block.dimension();
        self.phases += block.inertia.modulus();
        if self.phases > MAX_PRODUCTS {
            return Err(Error::ResourceLimit);
        }
        let mut remaining = MAX_LIMBS - self.limbs;
        for c in block.kernel.polynomial().coeffs() {
            charge(&mut remaining, c)?;
        }
        self.limbs = MAX_LIMBS - remaining;
        self.blocks.push(block);
        Ok(())
    }

    fn finish(self, prime: usize, degree: usize) -> WeilDeligne {
        WeilDeligne {
            prime,
            degree,
            blocks: self.blocks,
        }
    }
}

// Evaluate one block at a time and multiply in a balanced tree.
fn combine(
    blocks: &[WeilDeligneBlock],
    factor: &impl Fn(&WeilDeligneBlock) -> Result<EulerFactor>,
) -> Result<EulerFactor> {
    match blocks {
        [] => EulerFactor::new(vec![Int::ONE]),
        [b] => factor(b),
        _ => {
            let (left, right) = blocks.split_at(blocks.len() / 2);
            combine(left, factor)?.direct_sum(&combine(right, factor)?)
        }
    }
}

// For 2k terms, the second half is the first with X replaced by q^k X.
// Only the first half has to be constructed recursively.
fn string(kernel: &EulerFactor, m: usize, q: &Int) -> Result<EulerFactor> {
    if m == 1 {
        return Ok(kernel.clone());
    }
    let half = string(kernel, m / 2, q)?;
    let scale = SCALAR.pow(q, (m / 2) as u64)?;
    let mut full = half.direct_sum(&half.scale_parameters(&scale)?)?;
    if m % 2 == 1 {
        full = kernel.direct_sum(&full.scale_parameters(q)?)?;
    }
    Ok(full)
}

impl WeilDeligne {
    /// Construct one block at p. The Euler factor describes Frobenius
    /// on ker N, even when inertia is nontrivial. The length must be
    /// positive. Inertia is reduced to its primitive character and must
    /// have conductor a power of p, including 1. The prime check uses
    /// [`Int::is_prime_bpsw`].
    pub fn block(
        prime: usize,
        kernel: EulerFactor,
        length: usize,
        inertia: DirichletCharacter,
    ) -> Result<Self> {
        if !Int::from(prime).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        let inertia = inertia.primitive();
        let mut q = inertia.modulus();
        let mut exponent = 0;
        while q.is_multiple_of(prime) {
            q /= prime;
            exponent += 1;
        }
        if q != 1 {
            return Err(Error::Domain);
        }
        let mut out = Builder::default();
        out.push(WeilDeligneBlock {
            kernel,
            length,
            inertia,
            exponent,
        })?;
        Ok(out.finish(prime, 1))
    }

    /// Trivial inertia, zero monodromy.
    pub fn unramified(prime: usize, factor: EulerFactor) -> Result<Self> {
        Self::special(prime, factor, 1)
    }

    /// Strings of the given length with trivial inertia.
    pub fn special(prime: usize, kernel: EulerFactor, length: usize) -> Result<Self> {
        Self::block(prime, kernel, length, DirichletCharacter::principal(1)?)
    }

    /// Split (true) or nonsplit (false) multiplicative reduction.
    /// The length-two string starts at +1 or −1 respectively.
    pub fn multiplicative(prime: usize, split: bool) -> Result<Self> {
        let alpha = if split { Int::ONE } else { -Int::ONE };
        Self::special(prime, EulerFactor::from_parameters(&[alpha])?, 2)
    }

    /// Residue characteristic.
    pub fn prime(&self) -> usize {
        self.prime
    }

    /// Degree f of the current unramified extension, initially one.
    pub fn residue_degree(&self) -> usize {
        self.degree
    }

    /// Cardinality q = p^f of the residue field.
    pub fn residue_cardinality(&self) -> Result<Int> {
        SCALAR.pow(&Int::from(self.prime), self.degree as u64)
    }

    /// The stored blocks, in direct-sum order.
    pub fn blocks(&self) -> &[WeilDeligneBlock] {
        &self.blocks
    }

    /// Dimension of the full representation.
    pub fn dimension(&self) -> usize {
        self.blocks.iter().map(WeilDeligneBlock::dimension).sum()
    }

    /// Dimension of ker N before taking invariants.
    pub fn kernel_dimension(&self) -> usize {
        self.blocks.iter().map(|b| b.kernel.degree()).sum()
    }

    /// Rank of the nilpotent operator N.
    pub fn monodromy_rank(&self) -> usize {
        self.dimension() - self.kernel_dimension()
    }

    /// Dimension of the subspace fixed by inertia.
    pub fn inertia_invariants_dimension(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.exponent == 0)
            .map(WeilDeligneBlock::dimension)
            .sum()
    }

    /// Dimension of (ker N)^I, the degree of the Euler denominator.
    pub fn local_degree(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.exponent == 0)
            .map(|b| b.kernel.degree())
            .sum()
    }

    /// Swan conductor. A one-dimensional character of conductor p^c
    /// contributes max(c−1,0).
    pub fn swan_conductor(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.exponent.saturating_sub(1) * b.dimension())
            .sum()
    }

    /// Artin conductor exponent including the monodromy correction,
    /// dim V − dim (ker N)^I + Swan(V).
    pub fn conductor_exponent(&self) -> usize {
        self.dimension() - self.local_degree() + self.swan_conductor()
    }

    /// Local L-factor, with denominator det(1−XF | (ker N)^I).
    pub fn euler_factor(&self) -> Result<EulerFactor> {
        combine(&self.blocks, &|b| {
            if b.exponent == 0 {
                Ok(b.kernel.clone())
            } else {
                EulerFactor::new(vec![Int::ONE])
            }
        })
    }

    /// Frobenius on ker N before taking invariants.
    pub fn kernel_factor(&self) -> Result<EulerFactor> {
        combine(&self.blocks, &|b| Ok(b.kernel.clone()))
    }

    /// Frobenius on the whole space, including every level of each
    /// string. In general this differs from [`Self::euler_factor`].
    pub fn frobenius_factor(&self) -> Result<EulerFactor> {
        if self.monodromy_rank() == 0 {
            return self.kernel_factor();
        }
        let q = self.residue_cardinality()?;
        combine(&self.blocks, &|b| string(&b.kernel, b.length, &q))
    }

    fn compatible(&self, rhs: &Self) -> Result<()> {
        if self.prime != rhs.prime || self.degree != rhs.degree {
            return Err(Error::Domain);
        }
        Ok(())
    }

    /// Direct sum at the same place and residue degree.
    pub fn direct_sum(&self, rhs: &Self) -> Result<Self> {
        self.compatible(rhs)?;
        let mut out = Builder::default();
        for b in self.blocks.iter().chain(&rhs.blocks) {
            out.push(b.clone())?;
        }
        Ok(out.finish(self.prime, self.degree))
    }

    /// Restriction to the unramified extension of relative degree f.
    /// Inertia and string lengths remain unchanged, Frobenius becomes F^f.
    pub fn base_change(&self, f: usize) -> Result<Self> {
        if f == 0 {
            return Err(Error::Domain);
        }
        if f > MAX_ORDER / self.degree {
            return Err(Error::ResourceLimit);
        }
        let degree = self.degree * f;
        let mut out = Builder::default();
        for b in &self.blocks {
            out.push(WeilDeligneBlock {
                kernel: b.kernel.base_change(f)?,
                length: b.length,
                inertia: b.inertia.clone(),
                exponent: b.exponent,
            })?;
        }
        Ok(out.finish(self.prime, degree))
    }

    /// Tensor product before taking invariants. A pair of strings
    /// of lengths m,n gives lengths m+n−1−2j with kernel scaled by q^j,
    /// for 0 ≤ j < min(m,n). Characters multiply on the local units.
    pub fn tensor(&self, rhs: &Self) -> Result<Self> {
        self.tensor_with(rhs, false, |a, b| a.kernel.tensor(&b.kernel))
    }

    fn tensor_with(
        &self,
        rhs: &Self,
        conjugate: bool,
        kernel: impl Fn(&WeilDeligneBlock, &WeilDeligneBlock) -> Result<EulerFactor>,
    ) -> Result<Self> {
        self.compatible(rhs)?;
        if self.dimension() * rhs.dimension() > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        let mut out = Builder::default();
        let mut q = None;
        for a in &self.blocks {
            for b in &rhs.blocks {
                let inverse;
                let right = if conjugate && b.exponent != 0 {
                    inverse = b.inertia.conjugate();
                    &inverse
                } else {
                    &b.inertia
                };
                let inertia = if a.exponent == 0 {
                    right.clone()
                } else if b.exponent == 0 {
                    a.inertia.clone()
                } else {
                    a.inertia.checked_mul(right)?.primitive()
                };
                let exponent = inertia.modulus().ilog(self.prime) as usize;
                let count = a.length.min(b.length);
                let mut block = WeilDeligneBlock {
                    kernel: kernel(a, b)?,
                    length: a.length + b.length - 1,
                    inertia,
                    exponent,
                };
                if count > 1 {
                    let q = match &q {
                        Some(v) => v,
                        None => q.insert(self.residue_cardinality()?),
                    };
                    for _ in 1..count {
                        let shorter = WeilDeligneBlock {
                            kernel: block.kernel.scale_parameters(q)?,
                            length: block.length - 2,
                            inertia: block.inertia.clone(),
                            exponent,
                        };
                        out.push(block)?;
                        block = shorter;
                    }
                }
                out.push(block)?;
            }
        }
        Ok(out.finish(self.prime, self.degree))
    }
}
