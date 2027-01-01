//! Fixed binary interchange formats for mixed-precision computations.
mod mx;
pub use mx::MxBlock;
#[cfg(feature = "matrix")]
pub use mx::{MxMatrix, MxPacking};

use super::{Float, Nat, Repr, RoundingMode};
use crate::{
    Error, Result,
    binary::{Direction, F32, F64, Format},
};

/// Binary interchange formats, including OCP microscaling element types.
///
/// All support subnormals and signed zeros. Binary16/32/64, bfloat16 and
/// E5M2 have infinities and NaNs. E4M3FN reserves just the two encodings
/// with all magnitude bits set for NaN. The 4- and 6-bit formats use
/// every encoding for finite numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FloatFormat {
    /// IEEE binary64.
    Binary64,
    /// IEEE binary32.
    Binary32,
    /// IEEE binary16 (half).
    Binary16,
    /// Eight exponent bits, seven fraction bits.
    BFloat16,
    /// FP8 with five exponent bits and two fraction bits.
    E5M2,
    /// FP8 with four exponent bits, three fraction bits and maximum 448.
    E4M3Fn,
    /// Finite FP6 with three exponent bits and two fraction bits.
    E3M2,
    /// Finite FP6 with two exponent bits and three fraction bits.
    E2M3,
    /// Finite FP4 with two exponent bits and one fraction bit.
    E2M1,
}

/// Handling of values that overflow a [`FloatFormat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatOverflow {
    /// Clamp overflow and infinity to the largest finite magnitude.
    Saturate,
    /// Use infinity where available, NaN for E4M3FN, or
    /// [`Error::Overflow`] for the finite-only FP4 and FP6 types.
    Native,
}

#[derive(Clone, Copy)]
enum Specials {
    Ieee,
    Nan,
    None,
}

impl FloatFormat {
    const fn layout(self) -> (Format, Specials) {
        use FloatFormat::*;
        match self {
            Binary64 => (F64, Specials::Ieee),
            Binary32 => (F32, Specials::Ieee),
            Binary16 => (Format { frac: 10, bias: 15 }, Specials::Ieee),
            BFloat16 => (Format { frac: 7, bias: 127 }, Specials::Ieee),
            E5M2 => (Format { frac: 2, bias: 15 }, Specials::Ieee),
            E4M3Fn => (Format { frac: 3, bias: 7 }, Specials::Nan),
            E3M2 => (Format { frac: 2, bias: 3 }, Specials::None),
            E2M3 => (Format { frac: 3, bias: 1 }, Specials::None),
            E2M1 => (Format { frac: 1, bias: 1 }, Specials::None),
        }
    }

    /// Total bits per encoded element, including sign.
    pub fn bit_width(self) -> u32 {
        self.layout().0.infinity().ilog2() + 2
    }

    /// Significant bits including the leading bit. This is the
    /// precision of a decoded [`Float`], including for subnormals.
    pub fn precision(self) -> u64 {
        u64::from(self.layout().0.frac) + 1
    }

    /// Largest finite positive bit pattern.
    pub fn max_finite_bits(self) -> u64 {
        let (fmt, special) = self.layout();
        match special {
            Specials::Ieee => fmt.infinity() - 1,
            Specials::Nan => self.sign() - 2,
            Specials::None => self.sign() - 1,
        }
    }

    fn sign(self) -> u64 {
        1 << (self.bit_width() - 1)
    }

    /// Decode a bit pattern exactly. Nonzero bits above the format's
    /// width give [`Error::Domain`]. NaN payload and sign are discarded.
    pub fn decode(self, bits: u64) -> Result<Float> {
        let (fmt, special) = self.layout();
        let sign = self.sign();
        let neg = bits & sign != 0;
        let mag = bits & !sign;
        let p = self.precision();
        if mag >= sign {
            return Err(Error::Domain);
        }
        if mag > self.max_finite_bits() {
            return Ok(
                if matches!(special, Specials::Ieee) && mag == fmt.infinity() {
                    Float::inf_signed(neg, p)
                } else {
                    Float::nan(p)
                },
            );
        }
        let field = (mag >> fmt.frac) as i64;
        let unit = 1 << fmt.frac;
        let mantissa = if field == 0 {
            mag
        } else {
            unit | (mag & (unit - 1))
        };
        let exp = field.max(1) - fmt.bias - i64::from(fmt.frac);
        Ok(Float::round_raw(neg, Nat::from_u64(mantissa), exp, p, RoundingMode::Nearest).0)
    }

    /// Encode directly from the significand, without allocating or passing
    /// through a native float. Nearest breaks ties to even, including at
    /// the subnormal/normal boundary. Directed rounding toward smaller
    /// magnitude always gives a finite result for finite inputs.
    ///
    /// In [`FloatOverflow::Native`] mode infinities retain their sign in
    /// IEEE formats. E4M3FN converts overflow to NaN. NaN inputs always
    /// give a canonical quiet NaN, or [`Error::Domain`] in finite-only types.
    ///
    /// ```
    /// use puremp::{Float, FloatFormat::E4M3Fn, FloatOverflow::Saturate, RoundingMode::Nearest};
    /// let x = Float::from_f64(500., 53, Nearest);
    /// let bits = E4M3Fn.encode(&x, Nearest, Saturate)?;
    /// assert_eq!(bits, 0x7e);
    /// assert_eq!(E4M3Fn.decode(bits)?.to_f64(), 448.);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn encode(self, x: &Float, mode: RoundingMode, overflow: FloatOverflow) -> Result<u64> {
        self.encode_shifted(x, mode, overflow, 0)
    }

    fn encode_shifted(
        self,
        x: &Float,
        mode: RoundingMode,
        overflow: FloatOverflow,
        shift: i64,
    ) -> Result<u64> {
        let (fmt, special) = self.layout();
        let max = self.max_finite_bits();
        let mag = match &x.repr {
            Repr::Zero(_) => 0,
            Repr::Inf(_) => max + 1,
            Repr::NaN => {
                return match special {
                    Specials::Ieee => Ok(fmt.infinity() | (1 << (fmt.frac - 1))),
                    Specials::Nan => Ok(max + 1),
                    Specials::None => Err(Error::Domain),
                };
            }
            Repr::Normal { neg, sig, exp } => fmt.pack_max(
                sig.as_limbs(),
                exp.saturating_add(shift),
                Direction::for_sign(mode, *neg),
                max,
            ),
        };
        let sign = if x.is_sign_negative() { self.sign() } else { 0 };
        if mag <= max {
            return Ok(sign | mag);
        }
        match (overflow, special) {
            (FloatOverflow::Saturate, _) => Ok(sign | max),
            (_, Specials::Ieee) => Ok(sign | fmt.infinity()),
            (_, Specials::Nan) => Ok(max + 1),
            (_, Specials::None) => Err(Error::Overflow),
        }
    }

    /// Round to this format and return the decoded value at its native precision.
    pub fn quantize(self, x: &Float, mode: RoundingMode, overflow: FloatOverflow) -> Result<Float> {
        self.decode(self.encode(x, mode, overflow)?)
    }
}
