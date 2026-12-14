//! Reusable variable-time reduction of full products by a wide modulus.

use super::{
    Limb, Nat, bz_div_window, bz_width, mac_carry_last, mul_slices, shl_limbs_into,
    shr_limbs_in_place, sqr_slices, toom_scratch_len,
};
use alloc::{vec, vec::Vec};

/// Beyond this size use the subquadratic product and retain its low half.
const LOW_PRODUCT_LIMBS: usize = 96;

pub(crate) struct Wide {
    divisor: Vec<Limb>,
    mask: Option<Limb>,
    shift: u32,
    pad: usize,
    scratch: Vec<Limb>,
}

impl Wide {
    pub(crate) fn new(modulus: &Nat) -> Self {
        let m = modulus.as_limbs();
        let n = m.len();
        if modulus.multiword_power_of_two().is_some() {
            // The top limb may be one, in which case it is cleared.
            return Self {
                divisor: Vec::new(),
                mask: Some(m[n - 1] - 1),
                shift: 0,
                pad: 0,
                scratch: if n <= LOW_PRODUCT_LIMBS {
                    Vec::new()
                } else {
                    vec![0; 2 * n + toom_scratch_len(n)]
                },
            };
        }
        let shift = m[n - 1].leading_zeros();
        let width = bz_width(n);
        let pad = width - n;
        let mut divisor = vec![0; width];
        shl_limbs_into(m, shift, &mut divisor[pad..]);
        // Recycle the product's scratch for the quotient, the 3-by-2
        // correction product and the half-size multiplication workspace.
        let extra = toom_scratch_len(n).max(2 * width + toom_scratch_len(width / 2));
        Self {
            divisor,
            mask: None,
            shift,
            pad,
            scratch: vec![0; 2 * width + extra],
        }
    }

    pub(crate) fn is_power_of_two(&self) -> bool {
        self.mask.is_some()
    }

    // Both inputs are padded residues. An omitted second input squares a.
    pub(crate) fn product(&mut self, out: &mut [Limb], a: &[Limb], b: Option<&[Limb]>) {
        let n = a.len();
        if let Some(mask) = self.mask
            && n <= LOW_PRODUCT_LIMBS
        {
            // Only the low triangle contributes to a residue modulo 2^k.
            let b = b.unwrap_or(a);
            out.fill(0);
            for (i, &x) in a.iter().enumerate() {
                let mut carry = 0;
                for (dst, &y) in out[i..].iter_mut().zip(b) {
                    (*dst, carry) = mac_carry_last(*dst, x, y, carry);
                }
            }
            out[n - 1] &= mask;
            return;
        }
        let width = n + self.pad;
        let (product, ws) = self.scratch.split_at_mut(2 * width);
        let t = &mut product[self.pad..self.pad + 2 * n];
        match b {
            Some(b) => mul_slices(a, b, t, ws),
            None => sqr_slices(a, t, ws),
        }
        if let Some(mask) = self.mask {
            out.copy_from_slice(&t[..n]);
            out[n - 1] &= mask;
            return;
        }
        product[..self.pad].fill(0);
        product[self.pad + 2 * n..].fill(0);
        if self.shift != 0 {
            let mut carry = 0;
            for x in &mut product[self.pad..] {
                let y = *x;
                *x = (y << self.shift) | carry;
                carry = y >> (64 - self.shift);
            }
            debug_assert_eq!(carry, 0);
        }
        // Before scaling, a*b < m*β^n. The scaled product therefore
        // fits in two blocks, with high block strictly below divisor.
        let (q, rest) = ws.split_at_mut(width);
        bz_div_window(product, &self.divisor, q, rest);
        out.copy_from_slice(&product[self.pad..width]);
        shr_limbs_in_place(out, self.shift);
    }
}
