//! Base change at large residue degrees via the characteristic polynomial.
use super::{EulerFactor, newton, product};
use crate::{Error, Int, Limits, Result};
use alloc::{vec, vec::Vec};

impl EulerFactor {
    // If P(X)=Q(X^r), each parameter a of Q contributes all r roots
    // of T^r=a. Taking f-th powers gives the r/g roots of T^(r/g)=a^(f/g)
    // with multiplicity g=gcd(r,f). Multiply before reintroducing gaps.
    pub(super) fn dilated_base_change(&self, f: usize, r: usize) -> Result<Self> {
        let g = crate::nat::u64_gcd(r as u64, f as u64) as usize;
        let base = self.deflate(r)?.base_change(f / g)?;
        if g == 1 {
            return base.substitute_power(r);
        }
        let mut power = base.clone();
        for i in (0..g.ilog2()).rev() {
            power = power.direct_sum(&power)?;
            if g >> i & 1 != 0 {
                power = power.direct_sum(&base)?;
            }
        }
        if r == g {
            Ok(power)
        } else {
            power.substitute_power(r / g)
        }
    }

    // Let Q(T)=T^d P(1/T). In Z[T]/(Q), first compute Y=T^f by
    // binary powering. If Y^j=Σ b_i T^i then s_(fj)=Σ b_i s_i,
    // by substitution at each parameter, counting multiplicities.
    pub(super) fn residue_power(&self, f: usize) -> Result<Self> {
        let c = self.polynomial().coeffs();
        let d = self.degree();
        let width = (1 << 20) / d as u32;
        if c.iter().any(|x| x.bit_len() > width) {
            return Err(Error::ResourceLimit);
        }
        // The last coefficient is (−1)^d times the new determinant.
        // Its size lower bound rejects huge f immediately for |c_d| > 1.
        let mut last = Limits::new(0, u64::from(width), 0).pow(&c[d], f as u64)?;
        if d % 2 == 1 && f.is_multiple_of(2) {
            last = -last;
        }
        let mut y = vec![Int::ZERO, Int::ONE];
        for i in (0..f.ilog2()).rev() {
            let mut next = product(&y, &y)?;
            if f >> i & 1 != 0 {
                next.insert(0, Int::ZERO);
            }
            y = reduce(next, c, width)?;
        }
        // Baby powers Y through Y^b. The last coefficient above saves
        // the final trace, so we need only d−1 projections.
        let block = (d - 1).isqrt();
        let mut baby = Vec::with_capacity(block);
        baby.push(y);
        for i in 1..block {
            baby.push(reduce(product(&baby[i - 1], &baby[0])?, c, width)?);
        }
        let mut weights = self.power_sums(d - 1)?;
        if weights.iter().any(|x| x.bit_len() > width) {
            return Err(Error::ResourceLimit);
        }
        let mut sums = Vec::with_capacity(d);
        sums.push(Int::from(d));
        loop {
            // At step q, weights[i] is the trace of Y^(qb) T^i.
            for small in baby.iter().take(d - sums.len()) {
                sums.push(dot(small, &weights, width)?);
            }
            if sums.len() == d {
                break;
            }

            // Extend by the recurrence Q(T)=0, then compose the
            // functional with multiplication by Y^b for the next block.
            let giant = &baby[block - 1];
            for i in 0..giant.len() - 1 {
                let mut x = Int::ZERO;
                for (w, a) in weights[i..].iter().rev().zip(&c[1..]) {
                    x.submul(w, a);
                }
                if x.bit_len() > width {
                    return Err(Error::ResourceLimit);
                }
                weights.push(x);
            }
            for i in 0..d {
                weights[i] = dot(giant, &weights[i..], width)?;
            }
            weights.truncate(d);
        }
        let mut coefficients = newton(&sums, d - 1, 1, false)?;
        coefficients.push(last);
        Self::new(coefficients)
    }
}

fn dot(a: &[Int], b: &[Int], width: u32) -> Result<Int> {
    let mut sum = Int::ZERO;
    for (x, y) in a.iter().zip(b) {
        sum.addmul(x, y);
    }
    if sum.bit_len() > width {
        return Err(Error::ResourceLimit);
    }
    Ok(sum)
}

// Q is monic, so long division needs only integer products. Its
// coefficients are in descending order, those of b in ascending order.
fn reduce(mut b: Vec<Int>, c: &[Int], width: u32) -> Result<Vec<Int>> {
    let d = c.len() - 1;
    while b.len() > d {
        let high = b.pop().unwrap();
        if high.is_zero() {
            continue;
        }
        if high.bit_len() > 2 * width + 8 {
            return Err(Error::ResourceLimit);
        }
        for (x, y) in b.iter_mut().rev().zip(&c[1..]) {
            x.submul(y, &high);
        }
    }
    while b.len() > 1 && b.last().unwrap().is_zero() {
        b.pop();
    }
    if b.iter().any(|x| x.bit_len() > width) {
        return Err(Error::ResourceLimit);
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_tables() -> Result<()> {
        for d in [3, 4, 5, 7, 8, 11, 17, 22] {
            let f = EulerFactor::new(
                (0..d)
                    .map(|i| Int::from((i * 3 + 4) % 7) - 3)
                    .chain([Int::from(-2)])
                    .collect(),
            )?;
            for index in [1, 2, 3, 7, 16, 23, 64, 95, 127] {
                let old = f.base_change_table(index)?;
                assert_eq!(f.residue_power(index)?, old);
                assert_eq!(f.base_change(index)?, old);
            }
        }
        Ok(())
    }

    #[test]
    fn all_index_bits_and_signed_parameters() -> Result<()> {
        for d in [3, 4, 5, 12, 16, 32, 64] {
            // Split signs with repeated parameters.
            let a: Vec<_> = (0..d)
                .map(|j| if j % 3 == 0 { -Int::ONE } else { Int::ONE })
                .collect();
            let f = EulerFactor::from_parameters(&a)?;
            assert_eq!(f.base_change(usize::MAX)?, f);
            assert_eq!(
                f.base_change(usize::MAX - 1)?,
                EulerFactor::from_parameters(&vec![Int::ONE; d])?
            );
        }
        // All nontrivial 129th roots of unity, permuted by powers of two.
        let cyclotomic = EulerFactor::new(vec![Int::ONE; 129])?;
        assert_eq!(cyclotomic.base_change(1 << (usize::BITS - 1))?, cyclotomic);
        let f = EulerFactor::new(vec![Int::ONE, -Int::ONE])?.substitute_power(35)?;
        let g = EulerFactor::from_parameters(&vec![Int::ONE; 5])?.substitute_power(7)?;
        assert_eq!(f.base_change(5 << 28)?, g);
        Ok(())
    }

    #[test]
    fn dilations_match_tables() -> Result<()> {
        for c in [vec![1, -2], vec![1, 2, 5], vec![1, 0, 3, -2]] {
            let base = EulerFactor::new(c.into_iter().map(Int::from).collect())?;
            for r in [2, 3, 4, 6, 12, 17] {
                let dilated = base.substitute_power(r)?;
                for f in [2, 3, 5, 6, 8, 12, 17, 30] {
                    assert_eq!(dilated.base_change(f)?, dilated.base_change_table(f)?);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_maximum_degree() -> Result<()> {
        let negative = EulerFactor::new(vec![Int::ONE, Int::ONE])?.substitute_power(4096)?;
        assert_eq!(negative.base_change(usize::MAX)?, negative);
        let positive = EulerFactor::new(vec![Int::ONE, -Int::ONE])?.substitute_power(4096)?;
        assert_eq!(
            positive.base_change(1 << (usize::BITS - 1))?,
            EulerFactor::from_parameters(&vec![Int::ONE; 4096])?
        );
        // The original period is preserved when the power is coprime to
        // the dilation and permutes the undilated parameters.
        let third = EulerFactor::new(vec![Int::ONE; 3])?.substitute_power(1024)?;
        assert_eq!(third.base_change(usize::MAX - 2)?, third);
        Ok(())
    }

    #[test]
    fn height_guards_and_fallback() -> Result<()> {
        let growing = EulerFactor::from_parameters(&[2, -3, 7].map(Int::from))?;
        assert_eq!(growing.base_change(usize::MAX), Err(Error::ResourceLimit));
        // The last coefficient exceeds the projection limit, but the
        // original table can still hold the short series.
        let wide = EulerFactor::new(vec![Int::ONE, Int::ONE, -Int::ONE, Int::ONE.mul_2k(27_000)])?;
        assert_eq!(wide.residue_power(13), Err(Error::ResourceLimit));
        assert_eq!(wide.base_change(13)?, wide.base_change_table(13)?);
        Ok(())
    }

    #[test]
    #[ignore = "paired release measurements for large residue degrees"]
    fn base_change_timings() -> Result<()> {
        use std::{hint::black_box, time::Instant};
        for (d, index, repeated) in [
            (3, 37, false),
            (3, 1001, false),
            (4, 4093, false),
            (8, 193, false),
            (8, 1001, false),
            (16, 193, false),
            (16, 4093, true),
            (32, 129, true),
            (32, 4093, true),
            (64, 257, true),
            (64, 4093, true),
            (128, 513, true),
        ] {
            let f = if repeated {
                EulerFactor::from_parameters(&vec![Int::ONE; d])?
            } else {
                EulerFactor::new(
                    (0..d)
                        .map(|i| Int::from((i * 3 + 4) % 7) - 3)
                        .chain([Int::from(-2)])
                        .collect(),
                )?
            };
            let trial = |fast| {
                if fast {
                    f.residue_power(black_box(index))
                } else {
                    f.base_change_table(black_box(index))
                }
            };
            assert_eq!(trial(false)?, trial(true)?);
            let mut ns = [Vec::with_capacity(9), Vec::with_capacity(9)];
            for i in 0..9 {
                for j in [i % 2, 1 - i % 2] {
                    let start = Instant::now();
                    black_box(trial(j == 1)?);
                    ns[j].push(start.elapsed());
                }
            }
            for v in &mut ns {
                v.sort_unstable();
            }
            let [old, new] = ns.map(|x| x[4]);
            std::println!("d={d} f={index} repeated={repeated} old {old:?} new {new:?}");
        }
        Ok(())
    }
}
