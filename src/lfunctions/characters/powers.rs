//! Exact partial sums with monomial weights.

use super::DirichletCharacter;
use crate::{
    Error, Int, Result, lfunctions::euler::MAX_LIMBS, rational::bernoulli::HurwitzPolynomial,
};
use alloc::{vec, vec::Vec};

impl DirichletCharacter {
    /// Exact sum of χ(n) nᵏ for 1 ≤ n ≤ end for a real character.
    ///
    /// A negative endpoint or nonreal character gives [`Error::Domain`].
    /// For k = 0 this is [`Self::summatory`]. For k > 0 the same work
    /// limits apply as in [`Self::power_sum_coefficients`].
    pub fn power_sum(&self, end: &Int, k: u64) -> Result<Int> {
        if k == 0 {
            return self.summatory(end);
        }
        if !self.is_real() {
            return Err(Error::Domain);
        }
        let sums = self.power_sum_coefficients(end, k)?;
        Ok(sums[0].sub(sums.get(1).unwrap_or(&Int::ZERO)))
    }

    /// Exact sums of nᵏ over 1 ≤ n ≤ end grouped by the exponent of χ(n).
    /// For r = [`Self::order`], entry e weights exp(2πi e/r). Terms with
    /// χ(n) = 0 are omitted. A negative endpoint gives [`Error::Domain`].
    ///
    /// For k = 0 this is [`Self::summatory_coefficients`]. Positive k
    /// requires k ≤ 512, (k+1) × (bit length of end + 1) ≤ 2¹⁸ and
    /// min(end, modulus) × (k+1)² ≤ 2²⁵. Large tables or endpoints may
    /// also hit the output and work limits in [`DirichletCharacter`].
    pub fn power_sum_coefficients(&self, end: &Int, k: u64) -> Result<Vec<Int>> {
        if k == 0 {
            return self.summatory_coefficients(end);
        }
        if end.is_negative() {
            return Err(Error::Domain);
        }
        if k > 512 {
            return Err(Error::ResourceLimit);
        }
        let m = k + 1;
        let bits = u64::from(end.bit_len()) + 1;
        let q = self.modulus() as u64;
        let n = end.to_u64().unwrap_or(u64::MAX);
        // Each nonempty bucket is at most N^(k+1).
        let limbs = (m * bits).div_ceil(64);
        if m * bits > 1 << 18
            || q.min(n) * m * m > 1 << 25
            || (self.order() as u64).min(n) * limbs > MAX_LIMBS as u64
        {
            return Err(Error::ResourceLimit);
        }
        if q == 1 {
            return Ok(vec![end.power_sum(k)?]);
        }
        if n <= q || n <= 4 * m {
            let mut sums = vec![Int::ZERO; self.order()];
            for a in 1..=n as usize {
                if let Some(e) = self.exponent(a) {
                    sums[e] += Int::from(a).pow(k);
                }
            }
            return Ok(sums);
        }

        let (periods, rem) = end.div_rem_trunc(&Int::from(q));
        let last = rem.to_u64().unwrap() as usize;
        if k == 1 {
            return Ok(self.linear_sums(&periods, last));
        }
        // Translation costs a quadratic recurrence and one word
        // evaluation per residue. For few roots and low degrees the
        // residue moments fit in u128, reducing the wide evaluations
        // to at most two dot products per root.
        let small = m * (bits - 1) <= 128;
        let order = self.order() as u64;
        let group = !small && k <= 7 && 8 * order <= q;
        let per_period = if group { 2 * order } else { q };
        let translate = (per_period + m) * m * limbs;
        let wide = q * bits.div_ceil(64) * m * limbs;
        if wide.min(translate) > 1 << 27 {
            return Err(Error::ResourceLimit);
        }
        // Measured crossover for a few progressions of high degree.
        if translate > 1 << 27 || (!small && q * bits < 128 * k && wide <= 1 << 27) {
            return Ok(self.progressions(&end.sub_u64(last as u64), last, m));
        }
        let (full, extra) = polynomials(&periods, last != 0, q, k);
        if group {
            return Ok(self.grouped(last, &full, &extra));
        }
        Ok(self.translated(last, full, extra, small))
    }

    // Each root occurs c times in a complete period. With L periods
    // every bucket gets q c L(L−1)/2 plus a linear polynomial in L.
    fn linear_sums(&self, periods: &Int, last: usize) -> Vec<Int> {
        let mut buckets = vec![(0u64, 0u64); self.order()];
        let q = self.modulus() as u64;
        let mut c = 0;
        for a in 1..=self.modulus() {
            if let Some(e) = self.exponent(a) {
                c += u64::from(e == 0);
                let (slope, constant) = &mut buckets[e];
                *slope += a as u64;
                if a <= last {
                    *slope += q;
                    *constant += a as u64;
                }
            }
        }
        let common = periods
            .mul(&periods.sub_u64(1))
            .div_2k_trunc(1)
            .mul_u64(q * c);
        buckets
            .into_iter()
            .map(|(slope, constant)| {
                let mut value = periods.mul_u64(slope);
                value.add_assign_u64(constant);
                value += &common;
                value
            })
            .collect()
    }

    // P(x) − P(x+q) = x^k, where P(x) = −q^k B_{k+1}(x/q)/(k+1).
    // Telescope each progression, clearing the denominator only once
    // per root of unity.
    fn progressions(&self, base: &Int, last: usize, m: u64) -> Vec<Int> {
        let q = self.modulus();
        let p = HurwitzPolynomial::new(m, &Int::from(q));
        let mut sums = vec![Int::ZERO; self.order()];
        for a in 1..=q {
            if let Some(e) = self.exponent(a) {
                let offset = if a <= last { q + a } else { a };
                sums[e] += p.at_word(a as u32);
                sums[e] -= p.at(&base.add_u64(offset as u64));
            }
        }
        for sum in &mut sums {
            *sum = sum.div_exact(&p.denominator);
        }
        sums
    }

    // Sum powers of a before multiplying by wide coefficients.
    // q > 1, so each row has at most q−1 terms with a < q ≤ 2^16.
    // For 0 ≤ j ≤ 7 even (q−1)^(j+1) fits in u128.
    fn grouped(&self, last: usize, full: &[Int], extra: &[Int]) -> Vec<Int> {
        let m = full.len();
        let rows = self.order() * m;
        let mut moments = vec![0u128; 2 * rows];
        for a in 1..self.modulus() {
            if let Some(e) = self.exponent(a) {
                let start = e * m + if a <= last { rows } else { 0 };
                let mut power = 1u128;
                for x in moments[start..start + m].iter_mut().rev() {
                    *x += power;
                    power *= a as u128;
                }
            }
        }
        let mut sums = vec![Int::ZERO; self.order()];
        let (first, second) = moments.split_at(rows);
        for (p, table) in [(full, first), (extra, second)] {
            for (sum, row) in sums.iter_mut().zip(table.chunks_exact(m)) {
                for (x, &weight) in p.iter().zip(row) {
                    sum.addmul(x, &Int::from_u128(weight));
                }
            }
        }
        sums
    }

    fn translated(&self, last: usize, full: Vec<Int>, extra: Vec<Int>, small: bool) -> Vec<Int> {
        if small {
            // All coefficients are nonnegative. Every Horner intermediate
            // at a ≥ 1 is bounded by the final sum, itself below 2^128.
            let words = |p: Vec<Int>| {
                p.into_iter()
                    .map(|x| x.to_u128().unwrap())
                    .collect::<Vec<_>>()
            };
            let (full, extra) = (words(full), words(extra));
            let mut sums = vec![0u128; self.order()];
            for a in 1..=self.modulus() {
                if let Some(e) = self.exponent(a) {
                    let p = if a <= last { &extra } else { &full };
                    sums[e] += p.iter().fold(0, |s, &x| s * a as u128 + x);
                }
            }
            return sums.into_iter().map(Int::from_u128).collect();
        }
        let mut sums = vec![Int::ZERO; self.order()];
        for a in 1..=self.modulus() {
            if let Some(e) = self.exponent(a) {
                let p = if a <= last { &extra } else { &full };
                let mut v = p[0].clone();
                for x in &p[1..] {
                    v.mul_assign_u64(a as u64);
                    v += x;
                }
                sums[e] += v;
            }
        }
        sums
    }
}

// Descending coefficients of T_L(x) = ∑_{0 ≤ t < L} (x + qt)^k
// and, when needed, T_{L+1}(x) for the final partial period.
fn polynomials(l: &Int, partial: bool, q: u64, k: u64) -> (Vec<Int>, Vec<Int>) {
    // M_j = ∑_{0 ≤ t < L} t^j. Telescope (t+1)^(j+1) − t^(j+1)
    // with successive rows of Pascal's triangle to find (j+1) M_j.
    let mut moments = vec![l.clone()];
    let mut extra = Vec::new();
    if partial {
        extra.push(l.add_u64(1));
    }
    let mut row = vec![Int::ONE, Int::ONE];
    let mut power = l.clone();
    for j in 1..=k as usize {
        row.push(Int::ONE);
        for i in (1..=j).rev() {
            let (left, right) = row.split_at_mut(i);
            right[0] += &left[i - 1];
        }
        let next = power.mul(l);
        let mut v = next.clone();
        for (factor, moment) in row.iter().zip(&moments) {
            v.submul(factor, moment);
        }
        let moment = v.div_exact(&Int::from(j + 1));
        if partial {
            extra.push(moment.add(&power));
        }
        moments.push(moment);
        power = next;
    }

    // Weight M_j and M_j + L^j by binomial(k,j) q^j.
    let mut weight = Int::ONE;
    for j in 1..=k {
        weight = weight.mul_u64(q * (k + 1 - j)).div_exact(&Int::from(j));
        let i = j as usize;
        moments[i] = moments[i].mul(&weight);
        if partial {
            extra[i] = extra[i].mul(&weight);
        }
    }
    (moments, extra)
}
