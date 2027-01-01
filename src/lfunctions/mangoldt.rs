//! Exact coefficients of the logarithmic derivative at positive integers.
use super::DirichletCharacter;
use crate::{Error, Int, Result};

/// The exact logarithmic derivative coefficient at a prime power,
/// after dividing by the logarithm of the prime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpectralCoefficient {
    /// Zero, for example at a prime dividing the conductor.
    Zero,
    /// exp(2πi exponent/order), using the character's order as denominator.
    RootOfUnity {
        /// Phase numerator in 0..order.
        exponent: usize,
        /// Order of the character, or one for zeta.
        order: usize,
    },
}

/// How an individual coefficient was determined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MangoldtSource {
    /// A unique candidate in an enclosure from the explicit formula.
    Spectral,
    /// A direct prime-power test and, when applicable, a character lookup.
    Arithmetic,
}

/// The exact value of Λ(m) or χ(m)Λ(m), together with the method used.
/// A nonzero value is the product of a root of unity and log(prime).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MangoldtCoefficient {
    index: u64,
    prime: u64,
    power: u32,
    phase: SpectralCoefficient,
    source: MangoldtSource,
}

// Extract every possible prime divisor of the exponent. The largest
// exponent for a u64 is 63. We only test exact powers, so a non-power
// may return a composite base and must be tested separately.
pub(super) fn reduce(m: u64) -> (u64, u32) {
    debug_assert!(m >= 2);
    if m.is_power_of_two() {
        return (2, m.ilog2());
    }
    let mut root = Int::from(m);
    let mut power = 1;
    for k in [
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    ] {
        if k >= root.bit_len() {
            break;
        }
        while let Some(r) = root.nth_root_exact(k) {
            root = r;
            power *= k;
        }
    }
    (root.to_u64().expect("root of a u64"), power)
}

/// Exact von Mangoldt function at any positive 64-bit integer.
/// The value at one is zero. Zero as input gives [`Error::Domain`].
///
/// ```
/// use puremp::lfunctions::{von_mangoldt, MangoldtSource};
/// let c = von_mangoldt(729)?;
/// assert_eq!((c.prime(), c.power()), (Some(3), 6));
/// assert_eq!(c.source(), MangoldtSource::Arithmetic);
/// assert!(von_mangoldt(36)?.is_zero());
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn von_mangoldt(m: u64) -> Result<MangoldtCoefficient> {
    arithmetic(None, m)
}

impl DirichletCharacter {
    /// Exact χ(m)Λ(m). Also supports imprimitive characters.
    /// The domain is the same as for [`von_mangoldt`].
    pub fn von_mangoldt(&self, m: u64) -> Result<MangoldtCoefficient> {
        arithmetic(Some(self), m)
    }
}

fn arithmetic(chi: Option<&DirichletCharacter>, m: u64) -> Result<MangoldtCoefficient> {
    if m == 0 {
        return Err(Error::Domain);
    }
    let zero = || MangoldtCoefficient::zero(m, MangoldtSource::Arithmetic);
    if m == 1 || (m.is_multiple_of(2) && !m.is_power_of_two()) {
        return Ok(zero());
    }
    let (exponent, order) = match chi {
        Some(c) => {
            let Some(e) = c.exponent((m % c.modulus() as u64) as usize) else {
                return Ok(zero());
            };
            (e, c.order())
        }
        None => (0, 1),
    };
    let (base, power) = reduce(m);
    if !Int::from(base).is_prime_bpsw() {
        return Ok(zero());
    }
    Ok(MangoldtCoefficient {
        index: m,
        prime: base,
        power,
        phase: SpectralCoefficient::RootOfUnity { exponent, order },
        source: MangoldtSource::Arithmetic,
    })
}

impl MangoldtCoefficient {
    fn zero(index: u64, source: MangoldtSource) -> Self {
        Self {
            index,
            prime: 0,
            power: 0,
            phase: SpectralCoefficient::Zero,
            source,
        }
    }

    #[cfg(feature = "interval")]
    pub(super) fn spectral(index: u64, prime: u64, power: u32, phase: SpectralCoefficient) -> Self {
        let source = MangoldtSource::Spectral;
        if phase == SpectralCoefficient::Zero {
            Self::zero(index, source)
        } else {
            Self {
                index,
                prime,
                power,
                phase,
                source,
            }
        }
    }

    /// Index m at which the coefficient was evaluated.
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Whether the coefficient vanishes.
    pub fn is_zero(&self) -> bool {
        self.prime == 0
    }

    /// Base prime of the logarithm, or `None` for the zero coefficient.
    pub fn prime(&self) -> Option<u64> {
        (!self.is_zero()).then_some(self.prime)
    }

    /// Exponent j in m = pʲ, or zero for the zero coefficient.
    pub fn power(&self) -> u32 {
        self.power
    }

    /// Multiplier of log p, or [`SpectralCoefficient::Zero`].
    pub fn phase(&self) -> SpectralCoefficient {
        self.phase
    }

    /// Method used to establish this value.
    pub fn source(&self) -> MangoldtSource {
        self.source
    }
}
