//! Integral Hurwitz class numbers 12 H(D), by reduced forms [a,b,c].
use alloc::{vec, vec::Vec};

// For a dense table, keep all discriminants through D=4N. For a fixed
// 0 ≤ b ≤ a, the values D=4ac−b² start at 4a²−b² and increase by 4a.
// The first term has c=a and hence just one sign of b, with weight
// 1/2 for b=0 and 1/3 for b=a. Later terms have both signs in 0<b<a.
pub(super) fn sieve(through: usize) -> Vec<i64> {
    let mut h = vec![0; 4 * through + 1];
    h[0] = -1;
    for a in 1..=(4 * through / 3).isqrt() {
        for b in 0..=a {
            let d = 4 * a * a - b * b;
            if d > 4 * through {
                continue;
            }
            h[d] += if b == 0 {
                6
            } else if b == a {
                4
            } else {
                12
            };
            let weight = if b == 0 || b == a { 12 } else { 24 };
            for x in h[d..].iter_mut().step_by(4 * a).skip(1) {
                *x += weight;
            }
        }
    }
    h
}

// For isolated or widely spaced indices enumerate [a,b,c] together
// with t, sharing the congruence work across n.
pub(super) struct ClassNumbers {
    units: Vec<Vec<(u16, u16)>>,
    values: Vec<i64>,
}

impl ClassNumbers {
    pub(super) fn new(bound: usize) -> Self {
        // 3a² ≤ 4ac−b² ≤ 4n. Even at the internal bound 42·65536
        // the denominator a is at most 1915.
        let limit = (4 * bound / 3).isqrt();
        let mut units = vec![vec![]; limit + 1];
        if limit != 0 {
            units[1].push((0, 0));
            // Consecutive fractions a/b < c/d in the Farey sequence
            // of order limit have bc−ad = 1. This lists every unit
            // c mod d once, alongside its inverse b mod d.
            let (mut a, mut b, mut c, mut d) = (0, 1, 1, limit);
            while c < d {
                units[d].push((c as u16, (b % d) as u16));
                let k = (limit + b) / d;
                (a, b, c, d) = (c, d, k * c - a, k * d - b);
            }
        }
        Self {
            units,
            values: Vec::new(),
        }
    }

    pub(super) fn row(&mut self, n: usize) -> &[i64] {
        let limit = (4 * n / 3).isqrt();
        let last = (4 * n).isqrt();
        let h = &mut self.values;
        h.clear();
        h.resize(last + 1, 0);
        if last * last == 4 * n {
            h[last] = -1; // H(0) = −1/12
        }
        // Put u=(t−b)/2 and v=(t+b)/2. The discriminant condition
        // becomes uv ≡ n (mod a), with c determined by a, b and t.
        // For g=gcd(u,a), necessarily g | n. Write a=gm, u=gx.
        // Each unit x mod m gives g possible v modulo a.
        for g in 1..=limit {
            if !n.is_multiple_of(g) {
                continue;
            }
            for (m, units) in self.units[..=limit / g].iter().enumerate().skip(1) {
                let a = g * m;
                let r = (n / g) % m;
                for &(x, inv) in units {
                    let u = g * usize::from(x);
                    let first = (r * usize::from(inv)) % m;
                    for v in (first..a).step_by(m) {
                        let b = if v >= u { v - u } else { v + a - u };
                        // b in [0,a] is fixed modulo a. When u=v
                        // both endpoints are permitted.
                        add(h, n, a, b, u);
                        if b == 0 {
                            add(h, n, a, a, u);
                        }
                    }
                }
            }
        }
        h
    }
}

// The allowed t are exactly 2u+b mod 2a with t² ≤ 4n+b²−4a²,
// from c ≥ a. In the interior ±b are distinct, with just one sign
// used for b=0, b=a or a=c. Square and hexagonal lattices contribute
// 1/2 and 1/3 respectively. Imprimitive forms are included.
#[inline]
fn add(h: &mut [i64], n: usize, a: usize, b: usize, u: usize) {
    let Some(max) = (4 * n + b * b).checked_sub(4 * a * a) else {
        return;
    };
    let mut t = 2 * u + b;
    if t >= 2 * a {
        t -= 2 * a;
    }
    let weight = if b == 0 || b == a { 12 } else { 24 };
    while t * t < max {
        h[t] += weight;
        t += 2 * a;
    }
    if t * t == max {
        h[t] += if b == 0 {
            6
        } else if b == a {
            4
        } else {
            12
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Count the forms of a single discriminant directly with signed b.
    fn direct(d: usize) -> i64 {
        if d == 0 {
            return -1;
        }
        let mut total = 0;
        for a in 1..=(d / 3).isqrt() as isize {
            for b in 1 - a..=a {
                let ac4 = d + (b * b) as usize;
                if !ac4.is_multiple_of(4 * a as usize) {
                    continue;
                }
                let c = (ac4 / (4 * a as usize)) as isize;
                if c < a || (a == c && b < 0) {
                    continue;
                }
                total += match (a == c, b) {
                    (true, 0) => 6,
                    (true, b) if b == a => 4,
                    _ => 12,
                };
            }
        }
        total
    }

    #[test]
    fn every_discriminant_agrees_with_signed_reduced_forms() {
        let mut table = ClassNumbers::new(1024);
        let h: Vec<_> = (0..=4096).map(direct).collect();
        assert_eq!(sieve(0), [-1]);
        assert_eq!(sieve(1024), h);
        for n in (1..=1024).rev() {
            let row = table.row(n);
            assert_eq!(row.len(), (4 * n).isqrt() + 1);
            for (t, x) in row.iter().enumerate() {
                assert_eq!(*x, h[4 * n - t * t], "n={n}, t={t}");
            }
        }
    }
}
