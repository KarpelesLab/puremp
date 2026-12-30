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

// For t² ≤ 4n both roots have modulus √n. The complete homogeneous
// sum P_{2j} of their powers therefore has |P_{2j}| ≤ (2j+1)n^j.
// Bound this by 2^92 at the last index. In the recurrence below the
// two products then have absolute value at most 2^93 and 2^92.
fn small_trace(k: u32, n: usize, classes: &[i64]) -> Option<Int> {
    let e = k / 2 - 1;
    let m = n as i128;
    if n > 65_536 || m.checked_pow(e)? > (1i128 << 92) / i128::from(k - 1) {
        return None;
    }
    // Here a ≤ 295. At most 296² pairs (a,b) with b≥0 contribute
    // to a class number, each with weight ≤24. Including both signs
    // of t and at most 513 terms, the full sum is below 2^125.
    let mut sum = 0i128;
    let m2 = m * m;
    for (t, &h) in classes.iter().enumerate() {
        let t2 = (t * t) as i128;
        let (mut prev, mut p) = (1, t2 - m);
        for _ in 1..e {
            (prev, p) = (p, (t2 - 2 * m) * p - m2 * prev);
        }
        sum -= i128::from(if t == 0 { h } else { 2 * h }) * p;
    }
    // d^(k−1) ≤ 256·n^e for at most 256 divisors.
    for d in 1..=n.isqrt() {
        if n.is_multiple_of(d) {
            sum -= (d as i128).pow(k - 1) * if d * d == n { 12 } else { 24 };
        }
    }
    debug_assert_eq!(sum % 24, 0);
    Some(Int::from(sum / 24))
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
        let classes = self.classes.row(n);
        small_trace(self.weight, n, classes).unwrap_or_else(|| full_trace(self.weight, n, classes))
    }
}

fn full_trace(weight: u32, n: usize, classes: &[i64]) -> Int {
    // Multiply by 24 to make every term integral. Pair t with −t
    // and each proper divisor below √n with its complement.
    let mut sum = Int::ZERO;
    for (t, &h) in classes.iter().enumerate() {
        let scale = if t == 0 { h } else { 2 * h };
        sum.submul(&Int::from(scale), &gegenbauer(weight, t, n));
    }
    for d in 1..=n.isqrt() {
        if n.is_multiple_of(d) {
            let x = Int::from(d).pow(u64::from(weight - 1));
            sum -= x.mul_u64(if d * d == n { 12 } else { 24 });
        }
    }
    sum.div_exact(&Int::from(24))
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
    fn bounded_native_traces_match_binary_powering() {
        let mut table = hurwitz::ClassNumbers::new(65_537);
        for n in [
            1, 2, 3, 4, 8, 16, 64, 128, 177, 256, 625, 1024, 4096, 65_521, 65_536, 65_537,
        ] {
            let row = table.row(n);
            for k in (12..=512).step_by(2) {
                let Some(value) = small_trace(k, n, row) else {
                    assert!(k > 12 || n > 65_536);
                    break;
                };
                assert_eq!(value, full_trace(k, n, row), "k={k}, n={n}");
            }
        }
    }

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
