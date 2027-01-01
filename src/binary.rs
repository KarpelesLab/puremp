//! Binary floating-point conversions shared by the numeric layers.

#[cfg(feature = "float")]
use crate::float::RoundingMode;

/// Decompose a finite value as an odd signed integer times a power of two.
/// Both zeros map to (0, 0). Converting an f32 to f64 first is exact.
pub(crate) fn decode(x: f64) -> Option<(i64, i32)> {
    let bits = x.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    let (mant, exp) = match field {
        0x7ff => return None,
        0 if frac == 0 => return Some((0, 0)),
        0 => (frac, -1074),
        _ => (frac | (1 << 52), field - 1075),
    };
    let zeros = mant.trailing_zeros();
    let odd = (mant >> zeros) as i64;
    Some((
        if x.is_sign_negative() { -odd } else { odd },
        exp + zeros as i32,
    ))
}

/// Guard bit and sticky bit (any lower bit set) when dropping `drop` bits
/// from a normalized, little-endian magnitude. Even a huge drop is cheap.
#[inline]
pub(crate) fn discarded(limbs: &[u64], drop: u64) -> (bool, bool) {
    if drop == 0 {
        return (false, false);
    }
    let i = (drop - 1) / 64;
    if i >= limbs.len() as u64 {
        return (false, !limbs.is_empty());
    }
    let i = i as usize;
    let mask = 1 << ((drop - 1) % 64);
    let guard = limbs[i] & mask != 0;
    let sticky = limbs[i] & (mask - 1) != 0 || limbs[..i].iter().any(|&l| l != 0);
    (guard, sticky)
}

/// Low word of the remaining magnitude. The caller guarantees that
/// the shift count in whole limbs fits in usize.
#[inline]
pub(crate) fn shifted_word(limbs: &[u64], drop: u64) -> u64 {
    let i = (drop / 64) as usize;
    let off = drop % 64;
    let mut word = limbs.get(i).copied().unwrap_or(0) >> off;
    if off != 0 && i + 1 < limbs.len() {
        word |= limbs[i + 1] << (64 - off);
    }
    word
}

/// Rounding direction for the unsigned magnitude, after accounting for sign.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    Nearest,
    Down,
    Up,
}

impl Direction {
    #[cfg(feature = "float")]
    pub(crate) fn for_sign(mode: RoundingMode, neg: bool) -> Self {
        match mode {
            RoundingMode::Nearest => Self::Nearest,
            RoundingMode::TowardZero => Self::Down,
            RoundingMode::AwayFromZero => Self::Up,
            RoundingMode::TowardPositive if !neg => Self::Up,
            RoundingMode::TowardNegative if neg => Self::Up,
            _ => Self::Down,
        }
    }

    #[inline]
    fn increment(self, odd: bool, guard: bool, sticky: bool) -> bool {
        match self {
            Self::Nearest => guard && (odd || sticky),
            Self::Down => false,
            Self::Up => guard || sticky,
        }
    }
}

#[cfg(feature = "float")]
#[inline]
pub(crate) fn increment(
    mode: RoundingMode,
    neg: bool,
    odd: bool,
    guard: bool,
    sticky: bool,
) -> bool {
    Direction::for_sign(mode, neg).increment(odd, guard, sticky)
}

/// IEEE binary format. The largest normal exponent equals the exponent bias.
#[derive(Clone, Copy)]
pub(crate) struct Format {
    pub(crate) frac: u32,
    pub(crate) bias: i64,
}

pub(crate) const F64: Format = Format {
    frac: 52,
    bias: 1023,
};
pub(crate) const F32: Format = Format {
    frac: 23,
    bias: 127,
};

impl Format {
    pub(crate) fn infinity(self) -> u64 {
        ((2 * self.bias + 1) as u64) << self.frac
    }

    /// Encode |limbs| · 2^exp directly in the target format, without any
    /// intermediate floating-point rounding or allocation. Returns unsigned bits.
    #[inline]
    pub(crate) fn pack(self, limbs: &[u64], exp: i64, dir: Direction) -> u64 {
        self.pack_max(limbs, exp, dir, self.infinity() - 1)
    }

    /// Like pack, with an explicit largest finite code. Several narrow
    /// formats reuse some or all of the all-ones exponent for finite values.
    /// A result of max + 1 signals overflow away from zero or to nearest.
    #[inline]
    pub(crate) fn pack_max(self, limbs: &[u64], exp: i64, dir: Direction, max: u64) -> u64 {
        let Some(&top) = limbs.last() else {
            return 0;
        };
        let bits = limbs.len() as u64 * 64 - u64::from(top.leading_zeros());
        let leading = exp.saturating_add((bits - 1) as i64);
        let upper = max + u64::from(dir != Direction::Down);
        if leading > (max >> self.frac) as i64 - self.bias {
            return upper;
        }
        // Subnormals use the same step as the smallest normal.
        let normal = leading.max(1 - self.bias);
        let unit = normal - i64::from(self.frac);
        if leading < unit - 1 {
            return u64::from(dir == Direction::Up);
        }

        let mant = if exp >= unit {
            // All significant bits fit, including the implicit leading bit.
            top << (exp - unit)
        } else {
            let drop = unit.abs_diff(exp);
            let q = shifted_word(limbs, drop);
            let (guard, sticky) = discarded(limbs, drop);
            q + u64::from(dir.increment(q & 1 != 0, guard, sticky))
        };
        // Add the leading bit into the exponent field. This also handles
        // a carry into the next binade, including from subnormal to normal
        // and from the largest finite value to infinity.
        let bits = (((normal + self.bias - 1) as u64) << self.frac) + mant;
        bits.min(upper)
    }

    /// Nearest unsigned bits for a nonzero ratio. The denominator is positive.
    #[cfg(any(feature = "rational", feature = "decimal"))]
    pub(crate) fn ratio(self, num: &crate::Int, den: &crate::Int) -> u64 {
        let a = num.magnitude_ref();
        let b = den.magnitude_ref();
        // The leading exponent is either e or e - 1.
        let e = a.bit_len() as i64 - b.bit_len() as i64;
        if e > self.bias + 1 {
            return self.infinity();
        }
        if e < -self.bias - i64::from(self.frac) {
            return 0;
        }
        let trailing = b.trailing_zeros();
        if trailing + 1 == b.bit_len() {
            return self.pack(a.as_limbs(), -(trailing as i64), Direction::Nearest);
        }
        // Retain at least two extra bits. The bottom one can then stand
        // for the entire nonzero remainder without disturbing a midpoint.
        let shift = i64::from(self.frac) + 3 - e;
        let (q, r) = if shift >= 0 {
            a.shl(shift as u64).div_rem(&b)
        } else {
            a.div_rem(&b.shl(shift.unsigned_abs()))
        }
        .expect("positive denominator");
        let mant = q.to_u64().expect("at most 56 bits") | u64::from(!r.is_zero());
        self.pack(&[mant], -shift, Direction::Nearest)
    }
}
