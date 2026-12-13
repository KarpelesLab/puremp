//! Reusable signed fraction-free elimination.
use super::{Int, Repr};
use crate::{ArithmeticScratch, Nat};

#[derive(Default)]
pub(crate) struct Bareiss {
    work: ArithmeticScratch,
    left: Nat,
    right: Nat,
}

impl Bareiss {
    /// Replace x with (pivot*x - a*b)/prev, known to divide exactly.
    pub(crate) fn step(&mut self, x: &mut Int, pivot: &Int, a: &Int, b: &Int, prev: &Int) {
        if (a.is_zero() || b.is_zero()) && (x.is_zero() || pivot == prev) {
            return;
        }
        // Once the minors grow beyond a limb, retain both product
        // buffers and reuse the old entry to hold the new quotient.
        if let (
            Repr::Large { mag: xm, sign: xs },
            Repr::Large { mag: pm, sign: ps },
            Repr::Large {
                mag: am,
                sign: asgn,
            },
            Repr::Large { mag: bm, sign: bs },
            Repr::Large { mag: dm, sign: ds },
        ) = (&x.0, &pivot.0, &a.0, &b.0, &prev.0)
        {
            self.work.mul_into(&mut self.left, xm, pm);
            self.work.mul_into(&mut self.right, am, bm);
            let mut neg = xs != ps;
            if neg != (asgn != bs) {
                self.left.add_assign_limbs(self.right.as_limbs());
            } else if self.left < self.right {
                neg = !neg;
                self.left.rsub_assign_limbs(self.right.as_limbs());
            } else {
                self.left.sub_assign_limbs(self.right.as_limbs());
            }
            let sign = if neg { -*ds } else { *ds };
            let mut out = core::mem::take(x).into_magnitude();
            self.work
                .div_exact_into(&mut out, &self.left, dm)
                .expect("nonzero previous pivot");
            *x = Int::from_sign_magnitude(sign, out);
            return;
        }
        let mut next = x.mul(pivot);
        next.submul(a, b);
        *x = if prev.is_one() {
            next
        } else {
            next.div_exact(prev)
        };
    }
}
