//! Level-one Eichler–Selberg trace formula for even weights k ≥ 4.
use crate::Int;
use alloc::{vec, vec::Vec};

mod hurwitz;
mod lifting;

// Coefficient of X in X^(k−1) mod X²−tX+n. Equivalently the coefficient
// of z^(k−2) in 1/(1−tz+nz²). Binary powering also covers repeated roots.
fn gegenbauer(k: u32, t: usize, n: usize) -> Int {
    let (t, n) = (t as u64, n as u64);
    let e = k - 1;
    let (mut a, mut b) = (Int::ONE, Int::ZERO);
    for bit in (0..e.ilog2()).rev() {
        // (aX + b)² = (t a² + 2ab)X + b² − n a².
        let square = a.square();
        let linear = square.mul_u64(t) + a.mul(&b).mul_u64(2);
        let constant = b.square() - square.mul_u64(n);
        (a, b) = if e & (1 << bit) == 0 {
            (linear, constant)
        } else {
            (linear.mul_u64(t) + constant, -linear.mul_u64(n))
        };
    }
    a
}

pub(super) struct TraceFormula {
    weight: u32,
    classes: hurwitz::ClassNumbers,
}

impl TraceFormula {
    pub(super) fn new(weight: u32, bound: usize) -> Self {
        Self {
            weight,
            classes: hurwitz::ClassNumbers::new(bound),
        }
    }

    pub(super) fn trace(&mut self, n: usize) -> Int {
        // Multiply by 24 to make every term integral. Pair t with −t
        // and each proper divisor below √n with its complement.
        let mut sum = Int::ZERO;
        for (t, &h) in self.classes.row(n).iter().enumerate() {
            let scale = if t == 0 { h } else { 2 * h };
            sum.submul(&Int::from(scale), &gegenbauer(self.weight, t, n));
        }
        for d in 1..=n.isqrt() {
            if n.is_multiple_of(d) {
                let x = Int::from(d).pow(u64::from(self.weight - 1));
                sum -= x.mul_u64(if d * d == n { 12 } else { 24 });
            }
        }
        sum.div_exact(&Int::from(24))
    }
}

// Express T_p in the basis T_1,…,T_d using the trace pairing.
// The caller uses this only for p prime and greater than d. Thus
// Tr(T_i T_p) = Tr(T_{ip}) for all the required right-hand sides.
pub(super) fn prime_coordinates(weight: u32, d: usize, p: usize) -> crate::Result<Vec<Int>> {
    use crate::Error;
    let mut formula = TraceFormula::new(weight, d * p);
    let mut traces = vec![None; d * d + 1];
    let width = d + 1;
    let mut data = vec![Int::ZERO; d * width];
    // T_i T_j = ∑_{a | gcd(i,j)} a^(k−1) T_{ij/a²}.
    for a in 1..=d {
        let scale = Int::from(a).pow(u64::from(weight - 1));
        for i in 1..=d / a {
            for j in i..=d / a {
                let trace = traces[i * j].get_or_insert_with(|| formula.trace(i * j));
                data[(i * a - 1) * width + j * a - 1].addmul(&scale, trace);
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            data[i * width + j] = data[j * width + i].clone();
        }
        data[i * width + d] = formula.trace((i + 1) * p);
    }
    // For larger spaces, lift a word inverse until the residual
    // vanishes exactly. A bad prime or a long lift can always fall
    // back to the fraction-free method on the original equations.
    if d >= 10
        && let Some(c) = lifting::solve(d, &data)
    {
        return Ok(c);
    }
    // The trace Gram matrix is positive definite. Use Bareiss steps
    // followed by integral back substitution in the augmented matrix.
    let mut prev = Int::ONE;
    for i in 0..d {
        let (pivot, rest) = data[i * width..].split_at_mut(width);
        if pivot[i].is_zero() {
            return Err(Error::Domain);
        }
        crate::matrix::bareiss_rows(pivot, rest, i, &prev, false);
        prev = pivot[i].clone();
    }
    let mut c = vec![Int::ZERO; d];
    for i in (0..d).rev() {
        let row = &data[i * width..(i + 1) * width];
        let mut x = row[d].clone();
        for (a, y) in row[i + 1..].iter().zip(&c[i + 1..]) {
            x.submul(a, y);
        }
        let (value, rem) = x.div_rem_trunc(&row[i]);
        if !rem.is_zero() {
            return Err(Error::Domain);
        }
        c[i] = value;
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfunctions::ModularFormBasis;

    #[test]
    fn trace_coordinates_equal_independent_fourier_solutions() {
        for weight in [48, 120, 168] {
            let b = ModularFormBasis::new(weight, 131).unwrap();
            let d = b.cusp_dimension();
            for p in [17, 127, 131] {
                assert_eq!(
                    prime_coordinates(weight, d, p).unwrap(),
                    b.fourier_coordinates(p)
                );
            }
        }
    }
}
