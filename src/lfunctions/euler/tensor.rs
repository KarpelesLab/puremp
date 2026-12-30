//! Tensor products with cyclic support, repetitions and small degrees.

use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, charge, newton};
use crate::{Error, Int, Result, nat::u64_gcd};
use alloc::vec;

impl EulerFactor {
    /// Pairwise products `αᵢ βⱼ` of the two parameter multisets.
    /// For unramified factors this gives the tensor product factor.
    pub fn tensor(&self, rhs: &Self) -> Result<Self> {
        let degree = self.degree() * rhs.degree();
        if degree > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        if degree == 0 {
            return Self::new(vec![Int::ONE]);
        }
        if self.degree() == 1 {
            return rhs.scale_parameters(&-&self.polynomial.coeffs()[1]);
        }
        if rhs.degree() == 1 {
            return self.scale_parameters(&-&rhs.polynomial.coeffs()[1]);
        }
        if self.degree() == 2 && rhs.degree() == 2 {
            return self.quadratic_tensor(rhs);
        }
        // Reductions can require larger intermediate polynomials than
        // the trace algorithm. Preserve that path at budget boundaries.
        match self.reduce_tensor(rhs) {
            Ok(Some(value)) => return Ok(value),
            Ok(None) | Err(Error::ResourceLimit) => {}
            Err(err) => return Err(err),
        }
        self.tensor_by_traces(rhs)
    }

    fn tensor_by_traces(&self, rhs: &Self) -> Result<Self> {
        let degree = self.degree() * rhs.degree();
        let mut sums = self.power_sums(degree)?;
        let other = rhs.power_sums(degree)?;
        let mut remaining = MAX_LIMBS;
        for (x, y) in sums.iter_mut().zip(&other) {
            *x = x.mul(y);
            charge(&mut remaining, x)?;
        }
        Self::new(newton(&sums, degree, 1, false)?)
    }

    /// Direct sum of `copies` copies of this factor. Raises the local
    /// denominator to an ordinary polynomial power. Zero copies give one.
    pub fn direct_sum_power(&self, mut copies: usize) -> Result<Self> {
        if self.degree() == 0 || copies == 0 {
            return Self::new(vec![Int::ONE]);
        }
        if copies > MAX_DEGREE / self.degree() {
            return Err(Error::ResourceLimit);
        }
        if copies == 1 {
            return Ok(self.clone());
        }
        if self.degree() == 1 {
            let a = -&self.polynomial.coeffs()[1];
            return Self::repeated_parameter(&a, copies);
        }
        let mut x = self.clone();
        let mut out: Option<Self> = None;
        while copies > 1 {
            if copies % 2 == 1 {
                out = Some(match out {
                    Some(result) => result.direct_sum(&x)?,
                    None => x.clone(),
                });
            }
            x = x.direct_sum(&x)?;
            copies >>= 1;
        }
        match out {
            Some(result) => result.direct_sum(&x),
            None => Ok(x),
        }
    }

    fn reduce_tensor(&self, rhs: &Self) -> Result<Option<Self>> {
        let r = self.support_step();
        let s = rhs.support_step();
        if r > 1 || s > 1 {
            // For A(X^r), B(X^s), take all r-th and s-th roots of a
            // parameter pair a,b. Their products are the lcm(r,s)-th
            // roots of a^(s/g)b^(r/g), each repeated g=gcd(r,s) times.
            let g = u64_gcd(r as u64, s as u64) as usize;
            let a = self.deflate(r)?.base_change(s / g)?;
            let b = rhs.deflate(s)?.base_change(r / g)?;
            return a
                .tensor(&b)?
                .direct_sum_power(g)?
                .substitute_power(r / g * s)
                .map(Some);
        }
        if self.degree() >= 4 && self == rhs {
            // Diagonal products are squares and each unordered pair
            // appears in both orders.
            let pairs = self.exterior_power(2)?;
            return pairs
                .direct_sum(&pairs)?
                .direct_sum(&self.square_parameters()?)
                .map(Some);
        }
        Ok(None)
    }

    fn quadratic_tensor(&self, rhs: &Self) -> Result<Self> {
        let [_, a, b] = self.polynomial.coeffs() else {
            unreachable!()
        };
        let [_, c, d] = rhs.polynomial.coeffs() else {
            unreachable!()
        };
        let trace = -a.mul(c);
        let scale = b.mul(d);
        let mut second = -scale.mul_u64(2);
        second.addmul(&a.square(), d);
        second.addmul(&c.square(), b);
        let third = trace.mul(&scale);
        Self::new(vec![Int::ONE, trace, second, third, scale.square()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(n: usize) -> EulerFactor {
        let mut c = vec![Int::ONE];
        for i in 1..=n {
            c.push(Int::from(i as i64 % 4 - 2));
        }
        c[1] = Int::from(-3);
        c[n] = Int::from(2);
        EulerFactor::new(c).unwrap()
    }

    #[test]
    fn cyclic_support_and_tensor_squares() {
        for n in 2..=12 {
            let a = sample(n);
            assert_eq!(a.tensor(&a), a.tensor_by_traces(&a));
        }
        for r in 1..=6 {
            for s in 1..=6 {
                let a = sample(2).substitute_power(r).unwrap();
                let b = sample(3).substitute_power(s).unwrap();
                let expected = a.tensor_by_traces(&b).unwrap();
                assert_eq!(a.tensor(&b).unwrap(), expected);
                assert_eq!(b.tensor(&a).unwrap(), expected);
            }
        }
    }

    #[test]
    fn quadratic_and_power_limits() {
        let f = sample(2);
        let unit = sample(1).direct_sum_power(0).unwrap();
        assert_eq!(unit.direct_sum_power(usize::MAX), Ok(unit.clone()));
        assert_eq!(f.direct_sum_power(usize::MAX), Err(Error::ResourceLimit));
        let mut a = unit;
        for n in 0..=20 {
            assert_eq!(f.direct_sum_power(n).unwrap(), a);
            a = a.direct_sum(&f).unwrap();
        }
        for b in [-7, 0, 5] {
            for c in [-1, 2, 7] {
                let g = EulerFactor::new(vec![Int::ONE, Int::from(b), Int::from(c)]).unwrap();
                assert_eq!(f.tensor(&g), f.tensor_by_traces(&g));
                assert_eq!(g.tensor(&g), g.tensor_by_traces(&g));
            }
        }
        let sparse = sample(1).substitute_power(64).unwrap();
        assert_eq!(sparse.tensor(&sparse).unwrap().degree(), 4096);
        assert_eq!(sparse.tensor(&sample(65)), Err(Error::ResourceLimit));
        let big = EulerFactor::new(vec![Int::ONE, Int::ONE.mul_2k(128)]).unwrap();
        assert_eq!(big.direct_sum_power(4096), Err(Error::ResourceLimit));
    }

    #[test]
    #[ignore = "paired tensor timings against full trace tables"]
    #[cfg(feature = "std")]
    fn tensor_timings() {
        use std::{hint::black_box, time::Instant};
        for (n, r, s) in [
            (2, 1, 1),
            (3, 1, 2),
            (4, 1, 1),
            (8, 1, 1),
            (16, 1, 1),
            (24, 1, 1),
            (32, 1, 1),
            (2, 8, 8),
            (3, 7, 11),
            (1, 64, 64),
        ] {
            let a = sample(n).substitute_power(r).unwrap();
            let b = sample(n).substitute_power(s).unwrap();
            let count = (8192usize / (a.degree() * b.degree()).pow(2)).max(1);
            assert_eq!(a.tensor(&b).unwrap(), a.tensor_by_traces(&b).unwrap());
            let mut times = [vec![], vec![]];
            for i in 0..7 {
                for j in [i % 2, 1 - i % 2] {
                    let now = Instant::now();
                    for _ in 0..count {
                        black_box(if j == 0 {
                            a.tensor_by_traces(&b)
                        } else {
                            a.tensor(&b)
                        })
                        .unwrap();
                    }
                    times[j].push(now.elapsed().as_secs_f64() * 1e6 / count as f64);
                }
            }
            let [x, y] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                t[3]
            });
            std::println!(
                "degree {n}, steps {r} {s}, traces {x:.2} µs, reduced {y:.2} µs ({:.2}×)",
                x / y
            );
        }
    }
}
