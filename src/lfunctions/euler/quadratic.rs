//! Symmetric powers on two local parameters by the finite q-binomial theorem.
use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, charge};
use crate::{Error, Int, Limits, Result};
use alloc::vec::Vec;

impl EulerFactor {
    pub(super) fn quadratic_symmetric(&self, k: usize) -> Result<Self> {
        if k >= MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
        let d = k + 1;
        let det = &self.polynomial().coeffs()[2];
        // The leading coefficient has magnitude |det|^(kd/2).
        let bits = u64::from(det.bit_len() - 1);
        if bits * (k * d / 2) as u64 >= 64 * MAX_LIMBS as u64 {
            return Err(Error::ResourceLimit);
        }
        let h = self.coefficients(k)?;
        if bits != 0 {
            // Each nonzero c_j in the lower half requires a matching
            // c_(d−j) divisible by det^(k(d−2j)/2). In a cycle of
            // length r the residual degree d mod r leaves gaps between
            // blocks. All coefficients up to that degree are nonzero.
            let r = h.iter().position(Int::is_zero).map_or(d + 1, |i| i + 1);
            let required: u64 = (0..d.div_ceil(2))
                .filter(|j| j % r <= d % r)
                .map(|j| (k * (d - 2 * j) / 2) as u64)
                .sum();
            if required * bits >= 64 * MAX_LIMBS as u64 {
                return Err(Error::ResourceLimit);
            }
        }
        let mut c = Vec::with_capacity(d + 1);
        c.push(Int::ONE);
        let mut remaining = MAX_LIMBS - 1;
        let mut power = Int::ONE;
        let mut cycle: Option<(usize, Int)> = None;
        for j in 1..=d / 2 {
            // The new parameters α^k, α^(k-1)β, ..., β^k are a
            // geometric progression. Consecutive elementary symmetric
            // functions have ratio (αβ)^(j-1) h_(d-j) / h_(j-1).
            let next = if h[j - 1].is_zero() {
                // At the first zero r, α^r = β^r = -det h_(r-2).
                // Each full cycle gives 1 - (α^r)^k X^r. The remaining
                // degree is below r, so only complete cycles contribute
                // to multiples of r. Use the ordinary binomial recurrence.
                let (r, block) = cycle.get_or_insert_with(|| {
                    let common = -det.mul(&h[j - 2]);
                    (j, common.pow(k as u64))
                });
                let r = *r;
                let s = j / r;
                let coefficient = c[j - r]
                    .mul_u64((d / r + 1 - s) as u64)
                    .div_exact(&Int::from(s));
                -coefficient.mul(block)
            } else if c[j - 1].is_zero() || h[d - j].is_zero() {
                Int::ZERO
            } else {
                let a = c[j - 1].mul(&power).mul(&h[d - j]);
                -a.div_exact(&h[j - 1])
            };
            charge(&mut remaining, &next)?;
            c.push(next);
            if j < d / 2 {
                power = power.mul(det);
            }
        }

        // The reciprocal of every parameter occurs again after scaling
        // by det^k. Therefore c_(d-j) = (-1)^d det^(k(d-2j)/2) c_j.
        let step = det.pow(k as u64);
        let mut scale = if d.is_multiple_of(2) {
            step.clone()
        } else {
            -det.pow((k / 2) as u64)
        };
        for j in (0..d.div_ceil(2)).rev() {
            let limits = Limits::new(0, 64 * remaining as u64, 0);
            let next = if c[j].is_zero() {
                Int::ZERO
            } else {
                limits.mul(&c[j], &scale)?
            };
            charge(&mut remaining, &next)?;
            c.push(next);
            if j != 0 {
                scale = Limits::new(0, 64 * remaining as u64, 0).mul(&scale, &step)?;
            }
        }
        Self::new(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn factor(s: i32, d: i32) -> EulerFactor {
        EulerFactor::new([1, -s, d].map(Int::from).to_vec()).unwrap()
    }

    #[test]
    fn quadratic_agrees_with_newton() {
        for s in -4..=4 {
            for d in [-6, -3, -2, -1, 1, 2, 3, 4, 5] {
                let f = factor(s, d);
                for k in 2..=12 {
                    assert_eq!(
                        f.symmetric_power(k).unwrap(),
                        f.power(k, false).unwrap(),
                        "trace={s}, det={d}, k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn complete_cycles_and_reciprocity() {
        // β/α of order 2, 3, 4, 6, repeated parameters and general
        // complex and real pairs. Check by peeling off the endpoints.
        for (s, d) in [(0, 7), (1, 1), (2, 2), (3, 3), (4, 4), (-1, 5), (7, -2)] {
            let f = factor(s, d);
            for k in [13, 14, 25, 30, 31, 32, 63] {
                let endpoints = f.base_change(k).unwrap();
                let inside = f
                    .symmetric_power(k - 2)
                    .unwrap()
                    .scale_parameters(&Int::from(d))
                    .unwrap();
                assert_eq!(
                    f.symmetric_power(k).unwrap(),
                    endpoints.direct_sum(&inside).unwrap()
                );
            }
        }
        let f = factor(0, 1);
        let p = f.symmetric_power(4095).unwrap();
        assert_eq!(p.degree(), 4096);
        assert_eq!(p.polynomial().coeffs()[2048], Int::binomial(2048, 1024));
        assert_eq!(f.symmetric_power(4096), Err(Error::ResourceLimit));
        for s in [0, 1] {
            assert_eq!(
                factor(s, 2).symmetric_power(4095),
                Err(Error::ResourceLimit)
            );
        }
    }

    #[test]
    #[cfg(feature = "std")]
    #[ignore = "paired comparison with the generic Newton algorithm"]
    fn measure_quadratic_symmetric() {
        use std::{hint::black_box, time::Instant};
        for (s, d, k) in [
            (3, 5, 8),
            (-24, 2048, 12),
            (-24, 2048, 32),
            (3, 5, 64),
            (0, 1, 128),
        ] {
            let f = factor(s, d);
            assert_eq!(f.symmetric_power(k).unwrap(), f.power(k, false).unwrap());
            let mut ns = [Vec::with_capacity(9), Vec::with_capacity(9)];
            for i in 0..9 {
                for j in [i % 2, 1 - i % 2] {
                    let now = Instant::now();
                    let out = if j == 0 {
                        f.power(k, false)
                    } else {
                        f.symmetric_power(k)
                    };
                    black_box(out.unwrap());
                    ns[j].push(now.elapsed().as_nanos());
                }
            }
            for v in &mut ns {
                v.sort_unstable();
            }
            std::println!(
                "s={s} d={d} k={k} Newton={}ns quadratic={}ns",
                ns[0][4],
                ns[1][4]
            );
        }
    }
}
