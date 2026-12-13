//! Compact, portable binary encoding with explicit type and version checks.
//!
//! Import [`Wire`] to encode or decode complete values. Use
//! [`Wire::from_wire_bytes_with_limits`] when accepting external data.
//! Each decoder consumes one entire message and rejects trailing bytes.
//!
//! ```
//! use puremp::{Error, Int, Limits, Wire};
//! let x = Int::from(-257);
//! let bytes = x.to_wire_bytes();
//! assert_eq!(bytes, b"PM\x01\x02\x05\x01\x01");
//! assert_eq!(Int::from_wire_bytes(&bytes)?, x);
//! let limits = Limits::new(32, 8, 128);
//! assert_eq!(Int::from_wire_bytes_with_limits(&bytes, &limits), Err(Error::ResourceLimit));
//! # Ok::<(), Error>(())
//! ```
//!
//! Version 1 uses minimal unsigned LEB128 lengths, little-endian magnitudes,
//! and ZigZag signed exponents. Machine word sizes and Rust layouts do not
//! appear on the wire. See `docs/wire.md` for type tags and golden vectors.

use crate::{Error, Int, Limits, ModInt, Nat, Result};
use alloc::vec::Vec;

const MAGIC: &[u8] = b"PM\x01";

/// Typed binary messages for enabled arithmetic types, independent of Serde.
///
/// The default decoder checks structural validity with no caller-supplied
/// size limits. Use limits before accepting untrusted messages. Limits apply
/// to the total input length and to each numeric component, and do not
/// constitute a bound on total memory or CPU time.
pub trait Wire: private::Codec {
    /// Encodes a single value with the version and type prefix.
    fn to_wire_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.write_wire(&mut bytes);
        bytes
    }
    /// Appends a complete message, preserving the existing contents.
    /// Frame concatenated messages externally.
    fn write_wire(&self, dest: &mut Vec<u8>) {
        dest.extend_from_slice(MAGIC);
        Self::tag(dest);
        self.put(dest);
    }
    /// Decodes a complete message. Wrong types, unsupported versions and
    /// malformed encodings yield [`Error::Parse`].
    fn from_wire_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_wire_bytes_with_limits(bytes, &Limits::new(usize::MAX, u64::MAX, u64::MAX))
    }
    /// Checks the byte budget, integer bit lengths and precision limits.
    /// Returns [`Error::ResourceLimit`] when a limit is exceeded.
    fn from_wire_bytes_with_limits(bytes: &[u8], limits: &Limits) -> Result<Self> {
        if bytes.len() > limits.max_input_bytes {
            return Err(Error::ResourceLimit);
        }
        let mut tag = Vec::new();
        Self::tag(&mut tag);
        let rest = bytes
            .strip_prefix(MAGIC)
            .and_then(|b| b.strip_prefix(tag.as_slice()))
            .ok_or(Error::Parse)?;
        let mut reader = private::Reader { rest, limits };
        let value = Self::get(&mut reader)?;
        if !reader.rest.is_empty() {
            return Err(Error::Parse);
        }
        Ok(value)
    }
}
impl<T: private::Codec> Wire for T {}

mod private {
    use super::*;
    pub trait Codec: Sized {
        fn tag(out: &mut Vec<u8>);
        fn put(&self, out: &mut Vec<u8>);
        fn get(reader: &mut Reader<'_>) -> Result<Self>;
    }
    pub struct Reader<'a> {
        pub(super) rest: &'a [u8],
        pub(super) limits: &'a Limits,
    }
}
use private::{Codec, Reader};

fn varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push(n as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}

#[cfg(any(feature = "decimal", feature = "float", feature = "dyadic"))]
fn signed(n: i64, out: &mut Vec<u8>) {
    varint(((n as u64) << 1) ^ ((n >> 63) as u64), out)
}

fn magnitude(limbs: &[u64], sign: Option<bool>, out: &mut Vec<u8>) {
    let tail = limbs
        .last()
        .map_or(0, |x| 8 - x.leading_zeros() as usize / 8);
    let size = limbs.len().saturating_sub(1) * 8 + tail;
    varint(
        sign.map_or(size as u64, |neg| 2 * size as u64 + u64::from(neg)),
        out,
    );
    if let Some((last, rest)) = limbs.split_last() {
        for limb in rest {
            out.extend_from_slice(&limb.to_le_bytes());
        }
        out.extend_from_slice(&last.to_le_bytes()[..tail]);
    }
}

impl Reader<'_> {
    fn byte(&mut self) -> Result<u8> {
        let (&v, rest) = self.rest.split_first().ok_or(Error::Parse)?;
        self.rest = rest;
        Ok(v)
    }
    fn varint(&mut self) -> Result<u64> {
        let mut n = 0;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            // The tenth byte carries just one bit. A final zero group
            // is only valid in the single-byte representation of zero.
            if (shift == 63 && b > 1) || (shift != 0 && b == 0) {
                return Err(Error::Parse);
            }
            n |= u64::from(b & 127) << shift;
            if b < 128 {
                return Ok(n);
            }
        }
        Err(Error::Parse)
    }
    #[cfg(any(feature = "decimal", feature = "float", feature = "dyadic"))]
    fn signed(&mut self) -> Result<i64> {
        let n = self.varint()?;
        Ok(((n >> 1) as i64) ^ -((n & 1) as i64))
    }
    fn magnitude(&mut self, size: u64, limit: u64) -> Result<Nat> {
        let len = usize::try_from(size).map_err(|_| Error::Overflow)?;
        let (bytes, rest) = self.rest.split_at_checked(len).ok_or(Error::Parse)?;
        if let Some(&b) = bytes.last() {
            if b == 0 {
                return Err(Error::Parse);
            }
            let bits = (size - 1)
                .checked_mul(8)
                .and_then(|x| x.checked_add(u64::from(8 - b.leading_zeros())))
                .ok_or(Error::Overflow)?;
            if bits > limit {
                return Err(Error::ResourceLimit);
            }
        }
        self.rest = rest;
        Ok(Nat::from_bytes_le(bytes))
    }
    #[cfg(feature = "float")]
    fn precision(&mut self) -> Result<u64> {
        let p = self.varint()?;
        if p == 0 {
            return Err(Error::Parse);
        }
        if p > self.limits.max_bits {
            return Err(Error::ResourceLimit);
        }
        self.limits.check_precision(p)?;
        Ok(p)
    }
}

macro_rules! tag {
    ($n:literal) => {
        fn tag(out: &mut Vec<u8>) {
            out.push($n);
        }
    };
}

impl Codec for Nat {
    tag!(1);
    fn put(&self, out: &mut Vec<u8>) {
        magnitude(self.as_limbs(), None, out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let len = r.varint()?;
        r.magnitude(len, r.limits.max_bits)
    }
}
impl Codec for Int {
    tag!(2);
    fn put(&self, out: &mut Vec<u8>) {
        magnitude(self.limbs(), Some(self.is_negative()), out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let meta = r.varint()?;
        if meta == 1 {
            return Err(Error::Parse);
        }
        let n = Int::from(r.magnitude(meta >> 1, r.limits.max_bits)?);
        Ok(if meta & 1 != 0 { n.neg() } else { n })
    }
}
#[cfg(feature = "rational")]
impl Codec for crate::Rational {
    tag!(3);
    fn put(&self, out: &mut Vec<u8>) {
        self.numerator().put(out);
        magnitude(self.denominator().limbs(), None, out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let n = Int::get(r)?;
        let d = Int::from(Nat::get(r)?);
        let value = Self::checked_new(n, d.clone()).ok_or(Error::Parse)?;
        if value.denominator() != &d {
            return Err(Error::Parse);
        }
        Ok(value)
    }
}
#[cfg(feature = "decimal")]
impl Codec for crate::Decimal {
    tag!(4);
    fn put(&self, out: &mut Vec<u8>) {
        self.coefficient().put(out);
        signed(self.exponent(), out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let x = Self::new(Int::get(r)?, r.signed()?);
        r.limits.check_decimal(&x)?;
        Ok(x)
    }
}
#[cfg(feature = "float")]
impl Codec for crate::Float {
    tag!(5);
    fn put(&self, out: &mut Vec<u8>) {
        let sign = u8::from(self.is_sign_negative());
        if let Some(sig) = self.significand() {
            out.push(sign);
            signed(self.exponent().unwrap(), out);
            sig.put(out);
        } else {
            out.push(if self.is_nan() {
                6
            } else if self.is_infinite() {
                4 + sign
            } else {
                2 + sign
            });
            varint(self.precision(), out);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        match r.byte()? {
            sign @ 0..=1 => {
                let exp = r.signed()?;
                if exp.unsigned_abs() > r.limits.max_bits {
                    return Err(Error::ResourceLimit);
                }
                let size = r.varint()?;
                let sig = r.magnitude(size, r.limits.max_bits.min(r.limits.max_precision))?;
                if sig.is_zero() {
                    return Err(Error::Parse);
                }
                let p = sig.bit_len();
                let n = Int::from(sig);
                let n = if sign == 1 { n.neg() } else { n };
                Self::checked_from_int_exp(&n, exp, p, crate::RoundingMode::Nearest)
            }
            2 => Ok(Self::zero(r.precision()?)),
            3 => Ok(Self::neg_zero(r.precision()?)),
            4 => Ok(Self::infinity(r.precision()?)),
            5 => Ok(Self::neg_infinity(r.precision()?)),
            6 => Ok(Self::nan(r.precision()?)),
            _ => Err(Error::Parse),
        }
    }
}
impl Codec for ModInt {
    tag!(6);
    fn put(&self, out: &mut Vec<u8>) {
        magnitude(self.to_int().limbs(), None, out);
        magnitude(self.modulus().limbs(), None, out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let x = Int::from(Nat::get(r)?);
        let m = Int::from(Nat::get(r)?);
        if x >= m {
            return Err(Error::Parse);
        }
        Self::checked_new(x, m).map_err(|_| Error::Parse)
    }
}
#[cfg(feature = "dyadic")]
impl Codec for crate::Dyadic {
    tag!(7);
    fn put(&self, out: &mut Vec<u8>) {
        self.numerator().put(out);
        signed(self.scale(), out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let n = Int::get(r)?;
        let k = r.signed()?;
        if !n.is_odd() && (!n.is_zero() || k != 0) {
            return Err(Error::Parse);
        }
        if k.unsigned_abs() > r.limits.max_bits {
            return Err(Error::ResourceLimit);
        }
        Ok(Self::new(n, k))
    }
}

#[cfg(feature = "interval")]
impl Codec for crate::Interval {
    tag!(8);
    fn put(&self, out: &mut Vec<u8>) {
        varint(self.precision(), out);
        self.lower().put(out);
        self.upper().put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let p = r.precision()?;
        let (a, b) = (crate::Float::get(r)?, crate::Float::get(r)?);
        if a.is_nan() || b.is_nan() || a > b {
            return Err(Error::Parse);
        }
        Ok(Self::new(a, b, p))
    }
}

#[cfg(feature = "complex")]
impl<T: Codec> Codec for crate::Complex<T> {
    fn tag(out: &mut Vec<u8>) {
        out.push(16);
        T::tag(out);
    }
    fn put(&self, out: &mut Vec<u8>) {
        self.re.put(out);
        self.im.put(out);
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        Ok(Self::new(T::get(r)?, T::get(r)?))
    }
}
#[cfg(feature = "matrix")]
impl<T: Codec> Codec for crate::Matrix<T> {
    fn tag(out: &mut Vec<u8>) {
        out.push(17);
        T::tag(out);
    }
    fn put(&self, out: &mut Vec<u8>) {
        varint(self.rows() as u64, out);
        varint(self.cols() as u64, out);
        for x in self.as_slice() {
            x.put(out);
        }
    }
    fn get(r: &mut Reader<'_>) -> Result<Self> {
        let rows = usize::try_from(r.varint()?).map_err(|_| Error::Overflow)?;
        let cols = usize::try_from(r.varint()?).map_err(|_| Error::Overflow)?;
        let size = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        // Every supported payload needs at least one byte. Reject truncated
        // messages before attempting a potentially enormous reservation.
        if size > r.rest.len() {
            return Err(Error::Parse);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|_| Error::ResourceLimit)?;
        for _ in 0..size {
            data.push(T::get(r)?);
        }
        Self::try_new(rows, cols, data).ok_or(Error::Parse)
    }
}
