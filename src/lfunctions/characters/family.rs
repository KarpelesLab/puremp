//! Orthogonality over exact families of Dirichlet characters.

use super::{check_modulus, gcd, primes};
use crate::{Error, Result};
use alloc::{vec, vec::Vec};

mod moment;

/// All Dirichlet characters modulo q, or those with a given conductor.
///
/// A family stores at most 64 signed divisor weights. It can evaluate
/// orthogonality sums and second moments without enumerating the
/// individual characters. See [`DirichletCharacter`](super::DirichletCharacter)
/// for the convention on inducing characters to a larger modulus.
///
/// ```
/// use puremp::lfunctions::CharacterFamily;
/// let primitive = CharacterFamily::primitive(5)?;
/// assert_eq!(primitive.counts_by_parity(), [1, 2]);
/// assert_eq!(primitive.orthogonality(1, 2), -1);
/// assert_eq!(primitive.orthogonality_by_parity(1, 4), [1, -2]);
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CharacterFamily {
    modulus: usize,
    conductor: Option<usize>,
    // Coefficient of [a ≡ b mod d] on pairs of units modulo q.
    weights: Vec<(usize, i32)>,
}

impl CharacterFamily {
    /// All characters modulo q. A zero modulus gives [`Error::Domain`],
    /// and a modulus above 65,536 gives [`Error::ResourceLimit`].
    pub fn all(modulus: usize) -> Result<Self> {
        check_modulus(modulus)?;
        Ok(Self::new(modulus, None))
    }

    /// Characters of conductor q modulo q. Uses the modulus limits
    /// of [`Self::all`]. A modulus congruent to 2 modulo 4 gives
    /// an empty family. Modulus one gives the single constant character.
    pub fn primitive(modulus: usize) -> Result<Self> {
        Self::of_conductor(modulus, modulus)
    }

    /// Characters modulo q induced from primitive characters of conductor f.
    /// The limits of [`Self::all`] apply. An f that is not a positive
    /// divisor of q gives [`Error::Domain`].
    pub fn of_conductor(modulus: usize, conductor: usize) -> Result<Self> {
        check_modulus(modulus)?;
        if conductor == 0 || !modulus.is_multiple_of(conductor) {
            return Err(Error::Domain);
        }
        Ok(Self::new(modulus, Some(conductor)))
    }

    fn new(modulus: usize, conductor: Option<usize>) -> Self {
        let f = conductor.unwrap_or(modulus);
        let primes = primes(f);
        let mut phi = f;
        for &p in &primes {
            phi -= phi / p;
        }
        let mut weights = vec![(f, phi as i32)];
        if conductor.is_some() {
            // Möbius inversion over conductors. Dividing d by p
            // negates μ(f/d) and divides φ(d) by p or p−1.
            for p in primes {
                let ratio = if (f / p).is_multiple_of(p) { p } else { p - 1 };
                for i in 0..weights.len() {
                    let (d, w) = weights[i];
                    weights.push((d / p, -w / ratio as i32));
                }
            }
        }
        Self {
            modulus,
            conductor,
            weights,
        }
    }

    /// Common modulus of the characters.
    pub fn modulus(&self) -> usize {
        self.modulus
    }

    /// The required conductor, or `None` for an unrestricted family.
    pub fn conductor(&self) -> Option<usize> {
        self.conductor
    }

    /// Number of characters in the family.
    pub fn count(&self) -> usize {
        self.kernel(0) as usize
    }

    /// Numbers of even and odd characters, in that order.
    pub fn counts_by_parity(&self) -> [usize; 2] {
        self.orthogonality_by_parity(1, 1).map(|v| v as usize)
    }

    /// Exact sum of χ(a) conjugate(χ(b)) over the family.
    /// Returns zero if either argument is a nonunit modulo q.
    pub fn orthogonality(&self, a: usize, b: usize) -> i32 {
        if gcd(a, self.modulus) != 1 || gcd(b, self.modulus) != 1 {
            return 0;
        }
        self.kernel(a.abs_diff(b))
    }

    /// Separate [`Self::orthogonality`] sums over even and odd characters.
    pub fn orthogonality_by_parity(&self, a: usize, b: usize) -> [i32; 2] {
        let q = self.modulus;
        let (a, b) = (a % q, b % q);
        if gcd(a, q) != 1 || gcd(b, q) != 1 {
            return [0; 2];
        }
        // Multiplication by χ(−1) replaces a−b by a+b. Reducing
        // first keeps the addition safe even at usize::MAX.
        let sum = self.kernel(a.abs_diff(b));
        let diff = self.kernel(a + b);
        [(sum + diff) / 2, (sum - diff) / 2]
    }

    fn kernel(&self, difference: usize) -> i32 {
        // At most six distinct primes divide f, so at most 64 terms
        // of magnitude ≤ 65536 occur, including in partial sums.
        self.weights
            .iter()
            .filter_map(|&(d, w)| difference.is_multiple_of(d).then_some(w))
            .sum()
    }
}
