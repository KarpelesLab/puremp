//! Level-one Eichler–Selberg trace formula for even weights k ≥ 4.
use crate::Int;
use alloc::{vec, vec::Vec};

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
    factor: Vec<u16>,
    divisors: Vec<usize>,
}

impl TraceFormula {
    pub(super) fn new(weight: u32, bound: usize) -> Self {
        // For a reduced form [a,b,c], ac=(D+b²)/4 ≤ D/3 ≤ 4n/3.
        // The first prime divisor of a composite in this range fits in
        // u16 even for the internal bound 42·65536 on products of indices.
        let end = 4 * bound / 3;
        let mut factor = vec![0; end + 1];
        for p in 2..=end.isqrt() {
            if factor[p] == 0 {
                for x in factor[p * p..].iter_mut().step_by(p) {
                    if *x == 0 {
                        *x = p as u16;
                    }
                }
            }
        }
        Self {
            weight,
            factor,
            divisors: Vec::new(),
        }
    }

    // Enumerate the possible a ≤ c with ac = m. No allocation after
    // the scratch vector reaches the maximum divisor count.
    fn small_divisors(&mut self, mut m: usize) -> &[usize] {
        let root = m.isqrt();
        let v = &mut self.divisors;
        v.clear();
        v.push(1);
        while m > 1 {
            let p = match self.factor[m] {
                0 => m,
                p => p as usize,
            };
            let len = v.len();
            let mut q = 1;
            loop {
                q *= p;
                m /= p;
                if q <= root {
                    for i in 0..len {
                        if q * v[i] <= root {
                            v.push(q * v[i]);
                        }
                    }
                }
                if !m.is_multiple_of(p) {
                    break;
                }
            }
        }
        v
    }

    // 12 H(D) from reduced positive forms, including imprimitive ones.
    // Use b ≥ 0. Both signs occur in the interior, only one at b=0,
    // b=a or a=c. The square and hexagonal lattices get weights 1/2
    // and 1/3 respectively.
    fn hurwitz(&mut self, d: usize) -> i64 {
        if d == 0 {
            return -1;
        }
        let mut h = 0;
        for b in (d % 2..=(d / 3).isqrt()).step_by(2) {
            let m = (d + b * b) / 4;
            for &a in self.small_divisors(m) {
                if a >= b {
                    h += match (b == 0, b == a, a * a == m) {
                        (true, _, true) => 6,
                        (_, true, true) => 4,
                        (false, false, false) => 24,
                        _ => 12,
                    };
                }
            }
        }
        h
    }

    pub(super) fn trace(&mut self, n: usize) -> Int {
        // Multiply by 24 to make every term integral. Pair t with −t
        // and each proper divisor below √n with its complement.
        let mut sum = Int::ZERO;
        for t in 0..=(4 * n).isqrt() {
            let h = self.hurwitz(4 * n - t * t);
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
