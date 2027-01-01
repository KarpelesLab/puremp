//! Exact dyadic reductions with dense and sparse base-2^64 bins.
use super::{Float, Repr, RoundingMode};
use crate::{ArithmeticScratch, Error, Nat, Result};
use alloc::{borrow::Cow, collections::BTreeMap, vec::Vec};
use core::{cmp::Ordering, mem};

const BASE: i128 = 1 << 64;

#[derive(Default)]
struct Accumulator {
    // A slice contains fewer than 2^63 Floats, and each term contributes
    // at most one u64 per position. Even the carry fits in a signed i128.
    // Keep the usual cluster of nearby exponents contiguous. Outliers
    // use the sparse map, so a gap can never force a large allocation.
    base: i128,
    dense: Vec<i128>,
    bins: BTreeMap<i128, i128>,
    positive_zero: bool,
    negative_zero: bool,
}

// Accumulate lower and upper endpoints separately without storing
// the intermediate terms. Callers add at most one pair per slice entry.
#[derive(Default)]
pub(super) struct BoundsSum {
    lo: Accumulator,
    hi: Accumulator,
}

impl BoundsSum {
    pub(super) fn push(&mut self, x: &crate::special::bounds::Bounds) -> Result<()> {
        for (sum, term) in [(&mut self.lo, &x.lo), (&mut self.hi, &x.hi)] {
            if !term.is_finite() {
                return Err(Error::Domain);
            }
            Product::default().accumulate_finite(sum, term, None, term.is_sign_negative());
        }
        Ok(())
    }

    // Deposit an interval times a finite dyadic. Keep every bit until
    // the complete dot product is rounded, including for negative weights.
    pub(super) fn push_product(
        &mut self,
        x: &crate::special::bounds::Bounds,
        y: &Float,
    ) -> Result<()> {
        if !y.is_finite() || !x.lo.is_finite() || !x.hi.is_finite() {
            return Err(Error::Domain);
        }
        let neg = y.is_sign_negative();
        let (lo, hi) = if neg { (&x.hi, &x.lo) } else { (&x.lo, &x.hi) };
        let mut product = Product::default();
        for (sum, term) in [(&mut self.lo, lo), (&mut self.hi, hi)] {
            product.accumulate_finite(sum, term, Some(y), term.is_sign_negative() ^ neg);
        }
        Ok(())
    }

    // Exact interval times integer. Deposit each product directly, so
    // there is no intermediate Float allocation or rounding per term.
    pub(super) fn push_scaled(
        &mut self,
        x: &crate::special::bounds::Bounds,
        y: &crate::Int,
    ) -> Result<()> {
        if y.is_zero() {
            return Ok(());
        }
        let neg = y.is_negative();
        let (lo, hi) = if neg { (&x.hi, &x.lo) } else { (&x.lo, &x.hi) };
        let mut product = Product::default();
        for (sum, term) in [(&mut self.lo, lo), (&mut self.hi, hi)] {
            match &term.repr {
                Repr::Normal { sig, exp, .. } => {
                    let sign = term.is_sign_negative() ^ neg;
                    let scale = i128::from(*exp);
                    if let Some(n) = y.to_i64()
                        && Product::small(sum, sign, sig.as_limbs(), &[n.unsigned_abs()], scale)
                    {
                        continue;
                    }
                    product.add_to(sum, sign, sig, &y.magnitude_ref(), scale);
                }
                Repr::Zero(_) => (),
                _ => return Err(Error::Domain),
            }
        }
        Ok(())
    }

    #[cfg(feature = "parallel")]
    pub(super) fn merge(&mut self, rhs: Self) {
        self.lo.merge(rhs.lo);
        self.hi.merge(rhs.hi);
    }

    pub(super) fn finish(self, w: u64) -> Result<crate::special::bounds::Bounds> {
        Ok(crate::special::bounds::Bounds {
            lo: self.lo.finish(w, RoundingMode::TowardNegative, false)?.0,
            hi: self.hi.finish(w, RoundingMode::TowardPositive, false)?.0,
        })
    }
}

impl Accumulator {
    fn zero(&mut self, negative: bool) {
        if negative {
            self.negative_zero = true
        } else {
            self.positive_zero = true
        }
    }

    // Keep expansion and sparse fallback out of the dense inner loop.
    #[inline(always)]
    fn dense_bins(&mut self, exp: i128, len: usize) -> Option<&mut [i128]> {
        let pos = exp >> 6;
        let mut offset = pos - self.base;
        if offset < 0 || offset + len as i128 >= self.dense.len() as i128 {
            if !self.make_room(pos, len) {
                return None;
            }
            offset = pos - self.base;
        }
        let start = offset as usize;
        Some(&mut self.dense[start..=start + len])
    }

    // The fixed sizes of stack products let the compiler unroll deposits.
    #[inline(always)]
    fn add(&mut self, negative: bool, words: &[u64], exp: i128) {
        let Some(bins) = self.dense_bins(exp, words.len()) else {
            return self.add_sparse(negative, words, exp);
        };
        let shift = (exp & 63) as u32;
        let sign = if negative { -1 } else { 1 };
        let mut carry = 0;
        for (digit, &word) in bins.iter_mut().zip(words) {
            let wide = (u128::from(word) << shift) | carry;
            *digit += sign * i128::from(wide as u64);
            carry = wide >> 64;
        }
        bins[words.len()] += sign * carry as i128;
    }

    #[inline(never)]
    fn make_room(&mut self, pos: i128, len: usize) -> bool {
        if self.dense.is_empty() {
            // Room for two words of drift on each side and a carry.
            self.base = pos - 2;
            self.dense.resize(len + 5, 0);
            true
        } else {
            self.expand(pos, len + 1)
        }
    }

    // Grow geometrically for nearby terms, but never chase gaps across
    // more than 128 bins (8192 bits). Both shifts and offsets use i128
    // until the bound is known to fit even on 32-bit targets.
    #[cold]
    fn expand(&mut self, pos: i128, len: usize) -> bool {
        let old = self.dense.len();
        let lo = self.base.min(pos);
        let hi = (self.base + old as i128).max(pos + len as i128);
        if hi - lo > 128 {
            return false;
        }
        let span = (hi - lo) as usize;
        let size = span.next_power_of_two();
        self.dense.resize(size, 0);
        if lo < self.base {
            let shift = (self.base - lo) as usize + (size - span) / 2;
            self.dense.copy_within(..old, shift);
            self.dense[..shift].fill(0);
            self.base -= shift as i128;
        }
        true
    }

    #[cold]
    fn add_sparse(&mut self, negative: bool, words: &[u64], exp: i128) {
        let mut pos = exp.div_euclid(64);
        let shift = exp.rem_euclid(64);
        let sign = if negative { -1 } else { 1 };
        let mut carry = 0;
        for &word in words {
            let wide = (u128::from(word) << shift) | carry;
            *self.bins.entry(pos).or_default() += sign * i128::from(wide as u64);
            carry = wide >> 64;
            pos += 1;
        }
        if carry != 0 {
            *self.bins.entry(pos).or_default() += sign * carry as i128;
        }
    }

    fn flush(&mut self) {
        for (i, x) in self.dense.drain(..).enumerate() {
            if x != 0 {
                *self.bins.entry(self.base + i as i128).or_default() += x;
            }
        }
        // Preserve the distinction between cancellation and all zeros.
        self.bins.entry(self.base).or_default();
    }

    fn finish_dense(&self, sig: &mut Nat, mode: RoundingMode) -> (bool, i128) {
        // Carry arithmetic right shifts through the dense window. The
        // signed final carry fits one limb since there are < 2^63 terms.
        let mut limbs = mem::take(sig).into_limbs();
        limbs.clear();
        limbs.reserve_exact(self.dense.len() + 1);
        let mut carry = 0;
        let mut base = self.base;
        for &x in &self.dense {
            let v = x + carry;
            if v as u64 == 0 && limbs.is_empty() {
                base += 1;
            } else {
                limbs.push(v as u64);
            }
            carry = v >> 64;
        }
        let negative = carry < 0;
        if carry != 0 {
            limbs.push(carry as u64);
        }
        if limbs.is_empty() {
            *sig = Nat::from_limb_vec(limbs);
            return (mode == RoundingMode::TowardNegative, 0);
        }
        if negative {
            // Negate the two's complement result. We skipped zero low
            // limbs, hence the initial +1 cannot carry beyond limb zero.
            limbs[0] = limbs[0].wrapping_neg();
            for w in &mut limbs[1..] {
                *w = !*w;
            }
        }
        *sig = Nat::from_limb_vec(limbs);
        (negative, base * 64)
    }

    // Store the unsigned magnitude, returning the sign (including for
    // zero) and binary scale. Sparse compression preserves the final
    // rounding decision for either the sum or its square root.
    fn collapse(
        &mut self,
        sig: &mut Nat,
        p: u64,
        mode: RoundingMode,
        root: bool,
    ) -> Result<(bool, i128)> {
        if !self.dense.is_empty() {
            if self.bins.is_empty() {
                return Ok(self.finish_dense(sig, mode));
            }
            self.flush();
        }
        let down = mode == RoundingMode::TowardNegative;
        if self.bins.is_empty() {
            let negative = self.negative_zero && (!self.positive_zero || down);
            sig.assign_u128(0);
            return Ok((negative, 0));
        }
        // Truncate carries toward zero, so a negative digit doesn't
        // propagate through an arbitrarily long gap. The highest surviving
        // digit determines the sign since |each digit| < BASE.
        let mut digits = Vec::with_capacity(self.bins.len());
        while let Some((i, x)) = self.bins.pop_first() {
            if x / BASE != 0 {
                *self.bins.entry(i + 1).or_default() += x / BASE;
            }
            if x % BASE != 0 {
                digits.push((i, x % BASE));
            }
        }
        let Some(&(_, top)) = digits.last() else {
            sig.assign_u128(0);
            return Ok((down, 0));
        };
        let negative = top < 0;
        // Convert to unsigned magnitude. A borrow through a gap creates
        // a run of all-ones limbs, stored as a single half-open range.
        let mut runs = Vec::new();
        let mut borrow = 0;
        let mut next = 0;
        for (i, d) in digits {
            if borrow != 0 && next < i {
                runs.push((next, i, u64::MAX));
            }
            let x = (if negative { -d } else { d }) - borrow;
            if x as u64 != 0 {
                runs.push((i, i + 1, x as u64));
            }
            borrow = i128::from(x < 0);
            next = i + 1;
        }
        debug_assert_eq!(borrow, 0);
        let end = runs.last().unwrap().1;
        // Keep the rounding bit and at least one sticky position even
        // if the leading limb contains only one significant bit.
        // Squared midpoints for a p-bit square root have at most
        // 2p+2 significant bits. Keep twice the width and two spare
        // limbs so compression cannot move a value across a midpoint.
        let width = i128::from(p.div_ceil(64)) * if root { 2 } else { 1 };
        let start = runs[0].0.max(end - width - 2);
        let n = usize::try_from(end - start).map_err(|_| Error::ResourceLimit)?;
        let mut limbs = mem::take(sig).into_limbs();
        limbs.clear();
        limbs
            .try_reserve_exact(n)
            .map_err(|_| Error::ResourceLimit)?;
        limbs.resize(n, 0);
        let sticky = runs[0].0 < start;
        for (lo, hi, v) in runs {
            if hi > start {
                limbs[(lo.max(start) - start) as usize..(hi - start) as usize].fill(v);
            }
        }
        limbs[0] |= u64::from(sticky);
        *sig = Nat::from_limb_vec(limbs);
        Ok((negative, start * 64))
    }

    // Divide an exact reduction by the sample count. Both the sum
    // and the mean square can have an exponent outside the Float range.
    fn average(mut self, n: usize, p: u64, mode: RoundingMode, root: bool) -> Result<Float> {
        if n == 0 {
            return Err(Error::Domain);
        }
        let p = p.max(1);
        let mut sig = Nat::zero();
        // A rounding boundary for the numerator has the form n*t,
        // or n*t² for RMS, where t is a p-bit value or a midpoint.
        // Retain the count's bits too when compressing a sparse sum.
        let keep = p
            .checked_add(u64::from(n.ilog2()) + 1)
            .ok_or(Error::Overflow)?;
        let (neg, mut exp) = self.collapse(&mut sig, keep, mode, root)?;
        if sig.is_zero() {
            return Ok(Float::zero_signed(neg, p));
        }
        if n.is_power_of_two() {
            exp -= i128::from(n.ilog2());
        } else {
            let bits = if root {
                p.checked_add(1)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(Error::Overflow)?
            } else {
                p
            };
            let (q, shift) = super::quotient_sig(&sig, 0, &Nat::from(n as u64), 0, bits)?;
            sig = q;
            exp += shift;
        }
        if root {
            debug_assert!(!neg);
            super::arithmetic::sqrt_scaled(&sig, exp, p, mode).map(|v| v.0)
        } else {
            Float::round_sig(neg, Cow::Owned(sig), exp, p, mode).map(|v| v.0)
        }
    }

    fn finish(mut self, p: u64, mode: RoundingMode, root: bool) -> Result<(Float, Ordering)> {
        let p = p.max(1);
        let mut sig = Nat::zero();
        let (negative, exp) = self.collapse(&mut sig, p, mode, root)?;
        if root && !sig.is_zero() {
            debug_assert!(!negative);
            return super::arithmetic::sqrt_scaled(&sig, exp, p, mode);
        }
        Float::round_sig(negative, Cow::Owned(sig), exp, p, mode)
    }
}

#[cfg(feature = "complex")]
mod complex;
#[cfg(feature = "parallel")]
mod parallel;

// Use stack buffers for factors of up to two limbs and equal widths
// through eight limbs. Other products share a workspace across terms.
#[derive(Default)]
struct Product {
    scratch: ArithmeticScratch,
    value: Nat,
}

// Exact small numbers stored at high precision can have dozens of
// zero low words. Ignore whole padding words by adjusting the bin
// position. The input is the significand of a normal (nonzero) float.
#[inline]
fn compact(sig: &Nat) -> (&[u64], i128) {
    let words = sig.as_limbs();
    if words.len() <= 2 || words[0] != 0 {
        return (words, 0);
    }
    let skip = words.iter().position(|&v| v != 0).unwrap();
    (&words[skip..], (skip as i128) * 64)
}

impl Product {
    fn accumulate<T: core::borrow::Borrow<Float>>(
        &mut self,
        acc: &mut Accumulator,
        xs: &[T],
        ys: Option<&[T]>,
        checked: bool,
    ) -> Result<Option<bool>> {
        if ys.is_some_and(|y| y.len() != xs.len()) {
            return Err(Error::Domain);
        }
        let mut infinity = None;
        for (i, x) in xs.iter().enumerate() {
            let x = x.borrow();
            let y = ys.map(|ys| ys[i].borrow());
            let neg = x.is_sign_negative() ^ y.is_some_and(Float::is_sign_negative);
            if !x.is_finite() || y.is_some_and(|v| !v.is_finite()) {
                if checked
                    || x.is_nan()
                    || x.is_zero()
                    || y.is_some_and(|v| v.is_nan() || v.is_zero())
                    || infinity.is_some_and(|s| s != neg)
                {
                    return Err(Error::Domain);
                }
                infinity = Some(neg);
                continue;
            }
            self.accumulate_finite(acc, x, y, neg);
        }
        Ok(infinity)
    }

    // Matrix products and iterative refinement validate their operands
    // before entering the row loops. A residual deposits b once, then
    // negates each product to compute b - row·col with one rounding.
    #[cfg(feature = "matrix")]
    fn matrix_dot<T: core::borrow::Borrow<Float>>(
        &mut self,
        acc: &mut Accumulator,
        row: &[Float],
        col: &[T],
        rhs: Option<&Float>,
    ) {
        debug_assert_eq!(row.len(), col.len());
        if let Some(b) = rhs {
            debug_assert!(b.is_finite());
            self.accumulate_finite(acc, b, None, b.is_sign_negative());
        }
        for (x, y) in row.iter().zip(col) {
            let y = y.borrow();
            debug_assert!(x.is_finite() && y.is_finite());
            let neg = x.is_sign_negative() ^ y.is_sign_negative() ^ rhs.is_some();
            self.accumulate_finite(acc, x, Some(y), neg);
        }
    }

    fn squares<T: core::borrow::Borrow<Float>>(
        &mut self,
        acc: &mut Accumulator,
        xs: &[T],
    ) -> Result<()> {
        for x in xs {
            match &x.borrow().repr {
                Repr::Normal { sig, exp, .. } => {
                    self.add_to(acc, false, sig, sig, 2 * i128::from(*exp))
                }
                Repr::Zero(_) => (),
                _ => return Err(Error::Domain),
            }
        }
        Ok(())
    }

    #[inline]
    fn accumulate_finite(
        &mut self,
        acc: &mut Accumulator,
        x: &Float,
        y: Option<&Float>,
        neg: bool,
    ) {
        match (&x.repr, y.map(|v| &v.repr)) {
            (Repr::Normal { sig, exp, .. }, None) => {
                let (words, shift) = compact(sig);
                acc.add(neg, words, i128::from(*exp) + shift);
            }
            (Repr::Normal { sig, exp, .. }, Some(Repr::Normal { sig: b, exp: e, .. })) => {
                self.add_to(acc, neg, sig, b, i128::from(*exp) + i128::from(*e));
            }
            _ => acc.zero(neg),
        }
    }

    #[inline]
    fn add_to(&mut self, acc: &mut Accumulator, negative: bool, a: &Nat, b: &Nat, exp: i128) {
        if !Self::small(acc, negative, a.as_limbs(), b.as_limbs(), exp) {
            self.add_wide(acc, negative, a, b, exp);
        }
    }

    // Small dense products fit on the stack, and the accumulator can
    // consume every word without normalizing or rounding a temporary Nat.
    #[inline]
    fn fixed<const N: usize>(
        acc: &mut Accumulator,
        negative: bool,
        left: &[u64],
        right: &[u64],
        scale: i128,
    ) {
        let mut buffer = [[0; N]; 2];
        let words = buffer.as_flattened_mut();
        crate::nat::mul_fixed::<N>(left, right, words);
        acc.add(negative, words, scale);
    }

    #[inline(never)]
    fn add_wide(&mut self, acc: &mut Accumulator, negative: bool, a: &Nat, b: &Nat, exp: i128) {
        let (left, ea) = compact(a);
        let (right, eb) = compact(b);
        let scale = exp + ea + eb;
        if (ea != 0 || eb != 0) && Self::small(acc, negative, left, right, scale) {
            return;
        }
        if left.len() == right.len() {
            match left.len() {
                3 => return Self::fixed::<3>(acc, negative, left, right, scale),
                4 => return Self::fixed::<4>(acc, negative, left, right, scale),
                5 => return Self::fixed::<5>(acc, negative, left, right, scale),
                6 => return Self::fixed::<6>(acc, negative, left, right, scale),
                7 => return Self::fixed::<7>(acc, negative, left, right, scale),
                8 => return Self::fixed::<8>(acc, negative, left, right, scale),
                _ => (),
            }
        }
        self.scratch.mul_into(&mut self.value, a, b);
        acc.add(negative, self.value.as_limbs(), exp);
    }

    // One ordinary word times a wider significand occurs in exact
    // sums with integer weights. Feed the unnormalized product to
    // the bins directly. Even (2^64−1)² plus a carry fits in u128.
    #[inline(never)]
    fn word(
        acc: &mut Accumulator,
        negative: bool,
        words: &[u64],
        multiplier: u64,
        scale: i128,
    ) -> bool {
        // Let the general path compact padded inputs and handle
        // sparse exponents. Reserve all bins before the first write.
        if words.first() == Some(&0) {
            return false;
        }
        let Some(bins) = acc.dense_bins(scale, words.len() + 1) else {
            return false;
        };
        let shift = (scale & 63) as u32;
        let sign = if negative { -1 } else { 1 };
        let (mut carry, mut bits) = (0, 0);
        for (out, &a) in bins.iter_mut().zip(words) {
            let t = u128::from(a) * u128::from(multiplier) + carry;
            carry = t >> 64;
            let wide = (u128::from(t as u64) << shift) | bits;
            *out += sign * i128::from(wide as u64);
            bits = wide >> 64;
        }
        let last = (carry << shift) | bits;
        bins[words.len()] += sign * i128::from(last as u64);
        bins[words.len() + 1] += sign * ((last >> 64) as i128);
        true
    }

    #[inline(always)]
    fn small(
        acc: &mut Accumulator,
        negative: bool,
        left: &[u64],
        right: &[u64],
        scale: i128,
    ) -> bool {
        let mul = |a: u64, b: u64| u128::from(a) * u128::from(b);
        match (left, right) {
            (&[x], &[y]) => {
                let p = mul(x, y);
                acc.add(negative, &[p as u64, (p >> 64) as u64], scale);
            }
            (&[x], &[y, yy]) | (&[y, yy], &[x]) => {
                let p = mul(x, y);
                let q = mul(x, yy) + (p >> 64);
                acc.add(negative, &[p as u64, q as u64, (q >> 64) as u64], scale);
            }
            (&[x, xx], &[y, yy]) => {
                // Split the middle column to avoid a 129-bit temporary.
                // The high product plus both carries fits in 128 bits
                // since (B-1)^2 + 2(B-1) = B^2-1 for B = 2^64.
                let p = mul(x, y);
                let q = mul(xx, y) + (p >> 64);
                let r = mul(x, yy) + u128::from(q as u64);
                let s = mul(xx, yy) + (q >> 64) + (r >> 64);
                acc.add(
                    negative,
                    &[p as u64, r as u64, s as u64, (s >> 64) as u64],
                    scale,
                );
            }
            (words, &[m]) | (&[m], words) => return Self::word(acc, negative, words, m, scale),
            _ => return false,
        }
        true
    }
}

// Accept borrowed C handles as well as contiguous Rust slices.
#[derive(Clone, Copy)]
pub(crate) enum Average {
    Mean,
    MeanSquare,
    RootMeanSquare,
}

impl Average {
    pub(crate) fn reduce<const PAR: bool>(
        self,
        xs: &[impl core::borrow::Borrow<Float> + Sync],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Float> {
        let squares = !matches!(self, Self::Mean);
        let root = matches!(self, Self::RootMeanSquare);
        #[cfg(feature = "parallel")]
        if PAR {
            return Float::parallel_accumulate(xs, None, squares)?.average(xs.len(), p, mode, root);
        }
        let acc = if squares {
            Float::squares(xs)?
        } else {
            Float::accumulate(xs, None, true)?.0
        };
        acc.average(xs.len(), p, mode, root)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Reduction<'a> {
    Sum(&'a [Float]),
    Dot(&'a [Float], &'a [Float]),
    Norm(&'a [Float]),
    #[cfg(feature = "matrix")]
    Column(&'a [Float], &'a [&'a Float]),
    #[cfg(feature = "linalg")]
    Residual(&'a [Float], &'a [Float], &'a Float),
}

impl Reduction<'_> {
    // Only the dense bins need extra persistent storage. Borrow the
    // scalar operation's multiplication buffers, returning all three
    // even if the caller supplied an invalid term or mismatched slices.
    pub(super) fn collapse(
        self,
        dense: &mut Vec<i128>,
        scratch: &mut ArithmeticScratch,
        value: &mut Nat,
        sig: &mut Nat,
        p: u64,
        mode: RoundingMode,
    ) -> Result<(bool, i128)> {
        let mut acc = Accumulator {
            dense: mem::take(dense),
            ..Accumulator::default()
        };
        let mut product = Product {
            scratch: mem::take(scratch),
            value: mem::take(value),
        };
        let result = match self {
            Self::Sum(xs) => product.accumulate(&mut acc, xs, None, true).map(|_| ()),
            Self::Dot(xs, ys) => product.accumulate(&mut acc, xs, Some(ys), true).map(|_| ()),
            Self::Norm(xs) => product.squares(&mut acc, xs),
            #[cfg(feature = "matrix")]
            Self::Column(row, col) => {
                product.matrix_dot(&mut acc, row, col, None);
                Ok(())
            }
            #[cfg(feature = "linalg")]
            Self::Residual(row, x, b) => {
                product.matrix_dot(&mut acc, row, x, Some(b));
                Ok(())
            }
        };
        *scratch = product.scratch;
        *value = product.value;
        let result =
            result.and_then(|()| acc.collapse(sig, p, mode, matches!(self, Self::Norm(_))));
        acc.dense.clear();
        *dense = acc.dense;
        result
    }
}

impl Float {
    // All columns have already been checked by stats::working. Traverse
    // them together so a sample's significand is still hot for its square
    // and cross product. One multiplication buffer serves all terms.
    #[cfg(feature = "stats")]
    pub(crate) fn moment_sums<const N: usize>(
        terms: [(&[Self], Option<&[Self]>); N],
        range: core::ops::Range<usize>,
        p: u64,
    ) -> Result<[Self; N]> {
        let mut bins: [Accumulator; N] = core::array::from_fn(|_| Accumulator::default());
        let mut product = Product::default();
        for i in range {
            for (acc, &(xs, ys)) in bins.iter_mut().zip(&terms) {
                let x = &xs[i];
                let y = ys.map(|s| &s[i]);
                let neg = x.is_sign_negative() ^ y.is_some_and(Self::is_sign_negative);
                product.accumulate_finite(acc, x, y, neg);
            }
        }
        let mut out = core::array::from_fn(|_| Self::zero(p));
        for (v, acc) in out.iter_mut().zip(bins) {
            *v = acc.finish(p, RoundingMode::Nearest, false)?.0;
        }
        Ok(out)
    }

    pub(crate) fn reduce<T: core::borrow::Borrow<Self>>(
        xs: &[T],
        ys: Option<&[T]>,
        p: u64,
        mode: RoundingMode,
        checked: bool,
    ) -> Result<(Self, Ordering)> {
        let (acc, infinity) = Self::accumulate(xs, ys, checked)?;
        if let Some(neg) = infinity {
            return Ok((Self::inf_signed(neg, p), Ordering::Equal));
        }
        acc.finish(p, mode, false)
    }

    fn accumulate<T: core::borrow::Borrow<Self>>(
        xs: &[T],
        ys: Option<&[T]>,
        checked: bool,
    ) -> Result<(Accumulator, Option<bool>)> {
        let mut acc = Accumulator::default();
        let infinity = Product::default().accumulate(&mut acc, xs, ys, checked)?;
        Ok((acc, infinity))
    }

    /// Returns `(self + rhs) / 2`, rounded once. The sum need not be
    /// representable. Returns [`Error::Domain`] for nonfinite operands and
    /// [`Error::Overflow`] for an unrepresentable final exponent.
    pub fn checked_midpoint(&self, rhs: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        use Repr::{Normal, Zero};
        let (negative, sig, exp) = match (&self.repr, &rhs.repr) {
            (
                Normal {
                    neg: na,
                    sig: a,
                    exp: ea,
                },
                Normal {
                    neg: nb,
                    sig: b,
                    exp: eb,
                },
            ) => {
                let mut value = Nat::zero();
                let (negative, exp) = super::arithmetic::sum_into(
                    &mut value,
                    (*na, a, i128::from(*ea)),
                    (*nb, b, i128::from(*eb)),
                    i128::from(p.max(1)),
                    mode,
                )?;
                (negative, Cow::Owned(value), exp)
            }
            (Normal { neg, sig, exp }, Zero(_)) | (Zero(_), Normal { neg, sig, exp }) => {
                (*neg, Cow::Borrowed(sig), i128::from(*exp))
            }
            (Zero(_), Zero(_)) => return self.checked_add(rhs, p, mode),
            _ => return Err(Error::Domain),
        };
        Self::round_sig(negative, sig, exp - 1, p, mode).map(|r| r.0)
    }

    /// Linear interpolation `(1 − t) self + t rhs` with a single rounding.
    /// Weights outside `[0, 1]` extrapolate. At zero and one, the result
    /// preserves the sign of the corresponding endpoint, including −0.
    /// All inputs must be finite, even for a zero weight. Only the final
    /// exponent has to fit.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let f = |x| Float::from_f64(x, 80, Nearest);
    /// assert_eq!(f(-2.).checked_lerp(&f(6.), &f(0.25), 80, Nearest)?, f(0.));
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_lerp(&self, rhs: &Self, t: &Self, p: u64, mode: RoundingMode) -> Result<Self> {
        if !self.is_finite() || !rhs.is_finite() || !t.is_finite() {
            return Err(Error::Domain);
        }
        if t.is_zero() {
            return self.checked_round(p, mode);
        }
        if let Repr::Normal {
            neg: false,
            sig,
            exp,
        } = &t.repr
        {
            let top = i128::from(*exp) + i128::from(t.precision()) - 1;
            if matches!(top, -1 | 0) && sig.trailing_zeros() == t.precision() - 1 {
                return if top == 0 {
                    rhs.checked_round(p, mode)
                } else {
                    self.checked_midpoint(rhs, p, mode)
                };
            }
        }
        if self.is_zero() && rhs.is_zero() {
            return self.checked_add(rhs, p, mode);
        }
        // Forming either 1-t or rhs-self first could lose the only bit
        // that resolves a tie. Deposit all three terms on the exact grid.
        let mut acc = Accumulator::default();
        let mut product = Product::default();
        let neg = t.is_sign_negative();
        product.accumulate_finite(&mut acc, self, None, self.is_sign_negative());
        product.accumulate_finite(&mut acc, rhs, Some(t), rhs.is_sign_negative() ^ neg);
        product.accumulate_finite(&mut acc, self, Some(t), self.is_sign_negative() == neg);
        acc.finish(p, mode, false).map(|r| r.0)
    }

    /// Sums finite inputs exactly and rounds once. Returns [`Error::Domain`]
    /// for nonfinite inputs and [`Error::Overflow`] for an unrepresentable
    /// final exponent. Storage follows the occupied limbs and output
    /// precision, so distant exponents do not force a dense accumulator.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let big = Float::from_f64(1e100, 53, Nearest);
    /// let one = Float::from_f64(1., 53, Nearest);
    /// assert_eq!(Float::checked_sum(&[big.clone(), one.clone(), -big], 53, Nearest)?, one);
    /// # Ok::<(),puremp::Error>(())
    /// ```
    pub fn checked_sum(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::reduce(xs, None, p, mode, true).map(|r| r.0)
    }
    /// Correctly rounded sum. Empty inputs give +0. An exact cancellation
    /// gives −0 only under downward rounding. A sum of like-signed zeros
    /// retains that sign. Opposite infinities or a NaN give NaN.
    pub fn sum(xs: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::sum_ternary(xs, p, mode).0
    }
    /// Like [`Self::sum`], also comparing the answer to the exact sum.
    pub fn sum_ternary(xs: &[Self], p: u64, mode: RoundingMode) -> (Self, Ordering) {
        Self::reduce(xs, None, p, mode, false).unwrap_or_else(|e| Self::reduction_error(e, p))
    }
    /// Dot product of finite slices with one final rounding. Neither
    /// products nor partial sums need a representable exponent. Unequal
    /// lengths and nonfinite inputs give [`Error::Domain`]. See [`Self::checked_sum`].
    pub fn checked_dot(xs: &[Self], ys: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::reduce(xs, Some(ys), p, mode, true).map(|r| r.0)
    }
    /// Correctly rounded dot product. Unequal lengths or a zero times
    /// infinity give NaN. Other special values follow [`Self::sum`].
    pub fn dot(xs: &[Self], ys: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::dot_ternary(xs, ys, p, mode).0
    }
    /// Like [`Self::dot`], also comparing the answer to the exact product sum.
    pub fn dot_ternary(xs: &[Self], ys: &[Self], p: u64, mode: RoundingMode) -> (Self, Ordering) {
        Self::reduce(xs, Some(ys), p, mode, false).unwrap_or_else(|e| Self::reduction_error(e, p))
    }
    /// Exact weighted sum with one final rounding. The two slices have
    /// equal length. This is the same operation as [`Self::checked_dot`].
    pub fn checked_weighted_sum(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> Result<Self> {
        Self::checked_dot(xs, weights, p, mode)
    }

    /// Sum of pairwise products. See [`Self::dot`] for special values.
    pub fn weighted_sum(xs: &[Self], weights: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::dot(xs, weights, p, mode)
    }

    /// Weighted sum and the direction of its final rounding.
    pub fn weighted_sum_ternary(
        xs: &[Self],
        weights: &[Self],
        p: u64,
        mode: RoundingMode,
    ) -> (Self, Ordering) {
        Self::dot_ternary(xs, weights, p, mode)
    }

    /// Arithmetic mean of a nonempty finite sample. Rounds once after
    /// dividing the exact sum by the length. Empty samples and nonfinite
    /// inputs give [`Error::Domain`]. The sum itself need not fit in a
    /// [`Float`]. Signed zeros follow [`Self::checked_sum`].
    pub fn checked_mean(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Average::Mean.reduce::<false>(xs, p, mode)
    }

    /// Mean of the exact squares of a nonempty finite sample with one
    /// final rounding. Use [`Self::checked_root_mean_square`] when the
    /// square root is needed. Errors are as for [`Self::checked_mean`].
    pub fn checked_mean_square(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Average::MeanSquare.reduce::<false>(xs, p, mode)
    }

    /// Root mean square of a nonempty finite sample. Rounds the square
    /// root of the exact mean of squares directly. The mean square need
    /// not have a representable exponent. Errors are as for [`Self::checked_mean`].
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = [1., 7.].map(|v|Float::from_f64(v,64,Nearest));
    /// assert_eq!(Float::checked_mean(&x,64,Nearest)?.to_f64(),4.);
    /// assert_eq!(Float::checked_mean_square(&x,64,Nearest)?.to_f64(),25.);
    /// assert_eq!(Float::checked_root_mean_square(&x,64,Nearest)?.to_f64(),5.);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_root_mean_square(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Average::RootMeanSquare.reduce::<false>(xs, p, mode)
    }

    /// Correctly rounded Euclidean norm of a finite vector. The sum of
    /// squares is accumulated exactly, even when individual squares would
    /// overflow. Only the final square root is rounded. Empty vectors give +0.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let v = [3., 4., 12.].map(|x|Float::from_f64(x, 53, Nearest));
    /// assert_eq!(Float::checked_norm(&v, 53, Nearest)?.to_f64(), 13.);
    /// # Ok::<(),puremp::Error>(())
    /// ```
    pub fn checked_norm(xs: &[Self], p: u64, mode: RoundingMode) -> Result<Self> {
        Self::finite_norm(xs, p, mode).map(|r| r.0)
    }

    /// Euclidean norm. An infinity takes precedence over a NaN.
    pub fn norm(xs: &[Self], p: u64, mode: RoundingMode) -> Self {
        Self::norm_ternary(xs, p, mode).0
    }

    /// Euclidean norm and the ordering of the rounded result relative to
    /// the exact length. A nonfinite result has flag `Ordering::Equal`.
    pub fn norm_ternary(xs: &[Self], p: u64, mode: RoundingMode) -> (Self, Ordering) {
        if xs.iter().any(Self::is_infinite) {
            return (Self::inf_signed(false, p), Ordering::Equal);
        }
        Self::finite_norm(xs, p, mode).unwrap_or_else(|e| Self::reduction_error(e, p))
    }

    pub(crate) fn finite_norm<T: core::borrow::Borrow<Self>>(
        xs: &[T],
        p: u64,
        mode: RoundingMode,
    ) -> Result<(Self, Ordering)> {
        Self::squares(xs)?.finish(p, mode, true)
    }

    fn squares<T: core::borrow::Borrow<Self>>(xs: &[T]) -> Result<Accumulator> {
        let mut acc = Accumulator::default();
        Product::default().squares(&mut acc, xs)?;
        Ok(acc)
    }

    fn reduction_error(error: Error, p: u64) -> (Self, Ordering) {
        if error == Error::Domain {
            (Self::nan(p), Ordering::Equal)
        } else {
            panic!("Float reduction failed: {error}")
        }
    }
}
