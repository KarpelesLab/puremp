//! Finite 32-element blocks with a shared E8M0 scale.
#[cfg(feature = "matrix")]
mod matrix;
#[cfg(feature = "matrix")]
pub use matrix::MxMatrix;

use super::{Float, FloatFormat, FloatOverflow, RoundingMode};
use crate::{Error, Nat, Result};
use FloatFormat::*;
use alloc::vec::Vec;

/// A block of 32 finite FP4, FP6 or FP8 elements with one shared
/// power-of-two scale. Each value is the decoded element multiplied
/// by 2^(scale_bits − 127). Scale code 255 is reserved for NaN.
///
/// Use [`Self::quantize`] to select a scale from the largest magnitude
/// or [`Self::quantize_with_scale`] to study a fixed scaling policy.
/// The encoded elements are available as one byte each for inspection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MxBlock {
    format: FloatFormat,
    scale: u8,
    codes: [u8; 32],
}

impl MxBlock {
    /// Validate a block of raw element codes and an E8M0 scale.
    /// Rejects unsupported formats, nonfinite values and high bits.
    pub fn from_codes(format: FloatFormat, scale: u8, codes: [u8; 32]) -> Result<Self> {
        let (sign, max) = limits(format, scale)?;
        if codes.iter().any(|&b| (b & !sign) > max) {
            return Err(Error::Domain);
        }
        Ok(Self {
            format,
            scale,
            codes,
        })
    }

    /// Round 32 finite values to a shared scale, saturating outliers.
    ///
    /// The scale exponent is floor(log₂(max |x|)) minus the largest
    /// finite element exponent, clamped to [−127, 127]. An all-zero
    /// block uses unit scale. Preserves both signs of zero.
    pub fn quantize(format: FloatFormat, xs: &[Float], mode: RoundingMode) -> Result<Self> {
        let (_, max) = limits(format, 127)?;
        if xs.len() != 32 {
            return Err(Error::Domain);
        }
        let leading = xs
            .iter()
            .filter_map(|x| Some(i128::from(x.exponent()?) + i128::from(x.precision()) - 1))
            .max();
        let fmt = format.layout().0;
        let emax = i64::from(max >> fmt.frac) - fmt.bias;
        let scale = leading.map_or(127, |e| (e - i128::from(emax) + 127).clamp(0, 254) as u8);
        Self::quantize_with_scale(format, scale, xs, mode)
    }

    /// Divide by the supplied E8M0 scale before rounding, saturating
    /// outliers. Only finite inputs and scale codes 0 through 254 are valid.
    pub fn quantize_with_scale(
        format: FloatFormat,
        scale: u8,
        xs: &[Float],
        mode: RoundingMode,
    ) -> Result<Self> {
        limits(format, scale)?;
        if xs.len() != 32 {
            return Err(Error::Domain);
        }
        let mut codes = [0; 32];
        for (b, x) in codes.iter_mut().zip(xs) {
            if !x.is_finite() {
                return Err(Error::Domain);
            }
            *b = format.encode_shifted(x, mode, FloatOverflow::Saturate, 127 - i64::from(scale))?
                as u8;
        }
        Ok(Self {
            format,
            scale,
            codes,
        })
    }

    /// Element format before applying the scale.
    pub fn format(&self) -> FloatFormat {
        self.format
    }

    /// Biased E8M0 scale exponent. Code 127 is unit scale.
    pub fn scale_bits(&self) -> u8 {
        self.scale
    }

    /// Raw element patterns, one per byte.
    pub fn codes(&self) -> &[u8; 32] {
        &self.codes
    }

    /// Recover each scaled value exactly at the element precision.
    pub fn decode(&self) -> Vec<Float> {
        self.values().collect()
    }

    fn values(&self) -> impl Iterator<Item = Float> {
        self.codes.iter().map(|&b| {
            let x = self.format.decode(u64::from(b)).expect("validated element");
            x.ldexp(i64::from(self.scale) - 127)
        })
    }

    /// Pack the scale byte followed by 32 consecutive low-bit-first
    /// element fields into 17, 25 or 33 bytes. The format is external.
    pub fn to_bytes(&self) -> Vec<u8> {
        let width = self.format.bit_width();
        let mut bytes = Vec::with_capacity(1 + 4 * width as usize);
        self.append_bytes(&mut bytes);
        bytes
    }

    fn append_bytes(&self, bytes: &mut Vec<u8>) {
        let width = self.format.bit_width();
        bytes.push(self.scale);
        let mut reservoir = 0u16;
        let mut n = 0;
        for b in self.codes {
            reservoir |= u16::from(b) << n;
            n += width;
            if n >= 8 {
                bytes.push(reservoir as u8);
                reservoir >>= 8;
                n -= 8;
            }
        }
    }

    /// Inverse of [`Self::to_bytes`] for the specified element format.
    /// Rejects invalid lengths, nonfinite codes and unsupported formats.
    pub fn from_bytes(format: FloatFormat, bytes: &[u8]) -> Result<Self> {
        let (&scale, data) = bytes.split_first().ok_or(Error::Domain)?;
        limits(format, scale)?;
        let width = format.bit_width();
        if data.len() != 4 * width as usize {
            return Err(Error::Domain);
        }
        let mut codes = [0; 32];
        let mut reservoir = 0u16;
        let mut n = 0;
        let mut bytes = data.iter();
        for b in &mut codes {
            if n < width {
                reservoir |= u16::from(*bytes.next().ok_or(Error::Domain)?) << n;
                n += 8;
            }
            *b = (reservoir & ((1 << width) - 1)) as u8;
            reservoir >>= width;
            n -= width;
        }
        Self::from_codes(format, scale, codes)
    }

    /// Dot product of two equal-length block sequences, with one rounding
    /// across all elements and scales. Each block may use a different
    /// format. Preserves the signed-zero rules of [`Float::checked_dot`].
    /// Supports up to 2²⁴ bits of output precision.
    ///
    /// ```
    /// use puremp::{Float, FloatFormat::E2M1, MxBlock, RoundingMode::Nearest};
    /// let ones = vec![Float::from_f64(1., 53, Nearest); 32];
    /// let q = MxBlock::quantize(E2M1, &ones, Nearest)?;
    /// assert_eq!(q.scale_bits(), 125);
    /// assert_eq!(MxBlock::checked_dot(&[q], &[q], 53, Nearest)?.to_f64(), 32.);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_dot(xs: &[Self], ys: &[Self], p: u64, mode: RoundingMode) -> Result<Float> {
        if xs.len() != ys.len() {
            return Err(Error::Domain);
        }
        if p > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        // Each integer element is below 2^32 in magnitude. A block
        // sum is below 2^69 and is shifted by at most 538 places.
        // Even 2^58 blocks (more than fit in a slice) need only
        // 665 magnitude bits. Split each contribution over two bins
        // so both signed accumulators fit in i128, including carries.
        let mut bins = [0i128; 11];
        for (a, b) in xs.iter().zip(ys) {
            let (x, e) = table(a);
            let (y, f) = table(b);
            let mut sum = 0i128;
            for (&i, &j) in a.codes.iter().zip(&b.codes) {
                sum += i128::from(x[i as usize]) * i128::from(y[j as usize]);
            }
            let shift = (e + f) as usize;
            let (index, offset) = (shift / 64, shift % 64);
            bins[index] += i128::from((sum << offset) as u64);
            bins[index + 1] += sum >> (64 - offset);
        }
        // Propagate carries once. Convert a negative two's complement
        // result to the magnitude expected by the rounding kernel.
        let mut limbs = [0u64; 11];
        let mut carry = 0i128;
        for (limb, bin) in limbs.iter_mut().zip(bins) {
            let n = bin + carry;
            *limb = n as u64;
            carry = n >> 64;
        }
        let negative = carry < 0;
        if negative {
            let mut one = true;
            for limb in &mut limbs {
                (*limb, one) = (!*limb).overflowing_add(u64::from(one));
            }
        }
        let magnitude = Nat::from_limbs(&limbs);
        if magnitude.is_zero() {
            let mut pos = false;
            let mut neg = false;
            for (a, b) in xs.iter().zip(ys) {
                let s = a.format.bit_width() - 1;
                let t = b.format.bit_width() - 1;
                for (&i, &j) in a.codes.iter().zip(&b.codes) {
                    let minus = i >> s != j >> t;
                    pos |= !minus;
                    neg |= minus;
                }
                if pos && neg {
                    break;
                }
            }
            return Ok(Float::zero_signed(
                neg && (!pos || mode == RoundingMode::TowardNegative),
                p,
            ));
        }
        Ok(Float::round_raw(negative, magnitude, -286, p, mode).0)
    }
}

fn limits(format: FloatFormat, scale: u8) -> Result<(u8, u8)> {
    if scale == 255 || !matches!(format, E2M1 | E2M3 | E3M2 | E4M3Fn | E5M2) {
        return Err(Error::Domain);
    }
    Ok((format.sign() as u8, format.max_finite_bits() as u8))
}

// Smallest unit is 2^-16 (E5M2) times 2^-127 (E8M0). Each table entry
// is a signed integer in units of the element's least subnormal.
// The returned shift is relative to 2^-143 so each product is in
// units of 2^-286. No Float temporaries are needed in the inner loop.
fn table(block: &MxBlock) -> (&'static [i64; 256], u64) {
    const fn build(width: u32, frac: u32) -> [i64; 256] {
        let mut t = [0; 256];
        let mut i = 0;
        let sign = 1 << (width - 1);
        let unit = 1 << frac;
        while i < 2 * sign {
            let mag = i & (sign - 1);
            let exp = mag >> frac;
            let n = if exp == 0 {
                mag
            } else {
                (unit | (mag & (unit - 1))) << (exp - 1)
            };
            t[i] = if i < sign { n as i64 } else { -(n as i64) };
            i += 1;
        }
        t
    }
    let scale = u64::from(block.scale);
    match block.format {
        E2M1 => (&const { build(4, 1) }, scale + 15),
        E2M3 => (&const { build(6, 3) }, scale + 13),
        E3M2 => (&const { build(6, 2) }, scale + 12),
        E4M3Fn => (&const { build(8, 3) }, scale + 7),
        E5M2 => (&const { build(8, 2) }, scale),
        _ => unreachable!("validated format"),
    }
}
