//! Reusable variable-time reduction of full products by a wide modulus.

use super::{
    BZ_BASE, Limb, Nat, bz_div_window, mul_slices, shl_limbs_into, shr_limbs_in_place, sqr_slices,
    toom_scratch_len,
};
use alloc::{vec, vec::Vec};

pub(crate) struct Wide {
    divisor: Vec<Limb>,
    shift: u32,
    pad: usize,
    scratch: Vec<Limb>,
}

impl Wide {
    pub(crate) fn new(modulus: &Nat) -> Self {
        let m = modulus.as_limbs();
        let n = m.len();
        let shift = m[n - 1].leading_zeros();
        // As in ArithmeticScratch::bz_into, pad the low end to allow
        // even splits down to the final schoolbook divisions.
        let mut block = 1;
        while n.div_ceil(block) >= BZ_BASE {
            block *= 2;
        }
        let width = n.next_multiple_of(block);
        let pad = width - n;
        let mut divisor = vec![0; width];
        shl_limbs_into(m, shift, &mut divisor[pad..]);
        // Recycle the product's scratch for the quotient, the 3-by-2
        // correction product and the half-size multiplication workspace.
        let extra = toom_scratch_len(n).max(2 * width + toom_scratch_len(width / 2));
        Self {
            divisor,
            shift,
            pad,
            scratch: vec![0; 2 * width + extra],
        }
    }

    // Both inputs are padded residues. An omitted second input squares a.
    pub(crate) fn product(&mut self, out: &mut [Limb], a: &[Limb], b: Option<&[Limb]>) {
        let width = self.divisor.len();
        let n = width - self.pad;
        let (product, ws) = self.scratch.split_at_mut(2 * width);
        let t = &mut product[self.pad..self.pad + 2 * n];
        match b {
            Some(b) => mul_slices(a, b, t, ws),
            None => sqr_slices(a, t, ws),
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
