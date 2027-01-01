//! Reverse-mode derivatives of a single attention head.
use super::*;
use crate::Rational;

// Keep rational contributions exact. In particular several uniform
// rows may add to a dyadic breakpoint even though none is dyadic.
#[derive(Clone)]
struct Entry {
    base: Rational,
    rest: B,
}

impl Entry {
    fn zeros(n: usize, w: u64) -> Result<Vec<Self>> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(n)
            .map_err(|_| Error::ResourceLimit)?;
        entries.resize(
            n,
            Self {
                base: Rational::ZERO,
                rest: B::integer(0, w),
            },
        );
        Ok(entries)
    }

    fn rational(&mut self, x: Int, den: &Int) -> Result<()> {
        if !x.is_zero() {
            self.base = self.base.add(&Rational::new(x, den.clone()));
            if self.base.denominator().bit_len() > 1 << 20 {
                return Err(Error::ResourceLimit);
            }
        }
        Ok(())
    }

    fn add(&mut self, a: &B, x: &Int) -> Result<()> {
        if !x.is_zero() {
            let b = a.mul(&B::point(&exact(x)))?;
            self.rest = self.rest.add(&b);
        }
        Ok(())
    }

    fn round(&self, root: Option<&B>, p: u64, m: RoundingMode) -> Result<Option<Float>> {
        let w = self.rest.lo.precision();
        if self.base.is_zero() {
            if self.rest.lo.is_zero() && self.rest.hi.is_zero() {
                return Ok(Some(Float::zero(p)));
            }
            return match root {
                Some(r) => round_interval(&self.rest.div(r)?, p, m, false, false),
                None => round_interval(&self.rest, p, m, false, false),
            };
        }
        let b = B::at(|mode| Ok(Float::from_rational(&self.base, w, mode)))?;
        let value = self.rest.add(&b);
        let y = match root {
            Some(r) => value.div(r)?,
            None => value,
        };
        if y.lo.is_zero() && y.hi.is_zero() {
            return Ok(Some(Float::zero(p)));
        }
        // For a dominant key the exact probability is strictly less
        // than 1/r. At saturation approach that endpoint from below
        // (or above for negative upstream gradient).
        let zero = Float::zero(1);
        let lo = root.is_none() && self.rest.lo > zero && y.lo == b.lo;
        let hi = root.is_none() && self.rest.hi < zero && y.hi == b.hi;
        round_interval(&y, p, m, lo, hi)
    }
}

// For an ambiguous key/value gradient, two queries may have exactly
// the same denominator after their maxima have been subtracted. Use
// the sorted integer gaps as its signature. If this test is inconclusive,
// continue interval refinement.
struct Backward<'a> {
    q: &'a Aligned,
    k: &'a Aligned,
    v: &'a Aligned,
    g: &'a Aligned,
    mask: AttentionMask<'a>,
}

impl Backward<'_> {
    fn cancellation(&self, key: bool, j: usize, col: usize, entry: &Entry) -> Option<Rational> {
        use alloc::collections::BTreeMap;
        let rows = self.q.data.len() / self.q.cols;
        let n = self.k.data.len() / self.k.cols;
        if rows.checked_mul(n)? > 4096 {
            return None;
        }
        let mut groups = BTreeMap::<Vec<Int>, BTreeMap<Int, Int>>::new();
        let mut budget = 1usize << 24;
        for i in 0..rows {
            if !self.mask.visible(i, j) {
                continue;
            }
            let q = self.q.row(i);
            let g = self.g.row(i);
            let multiplier = if key { &q[col] } else { &g[col] };
            if multiplier.is_zero() {
                continue;
            }
            let scores = scores(q, self.k, self.mask, i).ok()?;
            let top = &scores[0].1;
            if key && scores.last()?.1 == *top {
                // Already included exactly in the rational part of dK.
                continue;
            }
            let mut gaps = Vec::with_capacity(scores.len());
            let mut gap = Int::ZERO;
            for (h, s) in &scores {
                let a = s.sub(top);
                budget = budget.checked_sub(a.bit_len() as usize)?;
                if *h == j {
                    gap = a.clone();
                }
                gaps.push(a);
            }
            let terms = groups.entry(gaps).or_default();
            if key {
                // Numerator of w_j Q_ic Σ_h w_h (U_ij − U_ih) / S².
                let u = dot(g, self.v.row(j));
                for (h, s) in &scores {
                    let c = u.sub(&dot(g, self.v.row(*h))).mul(multiplier);
                    if !c.is_zero() {
                        let power = gap.add(&s.sub(top));
                        budget =
                            budget.checked_sub(c.bit_len() as usize + power.bit_len() as usize)?;
                        *terms.entry(power).or_default() += c;
                    }
                }
            } else {
                *terms.entry(gap).or_default() += multiplier;
            }
        }
        if key {
            return groups
                .values()
                .all(|v| v.values().all(Int::is_zero))
                .then(|| entry.base.clone());
        }
        // For dV a numerator proportional to S gives a rational
        // contribution. Check every coefficient, including absent ones.
        let mut result = Rational::ZERO;
        for (gaps, terms) in groups {
            let mut parts = gaps.chunk_by(|a, b| a == b);
            let ratio = |chunk: &[Int]| {
                Rational::new(
                    terms.get(&chunk[0]).cloned().unwrap_or_default(),
                    Int::from(chunk.len()),
                )
            };
            let x = ratio(parts.next()?);
            if !parts.all(|g| ratio(g) == x) {
                return None;
            }
            result = result.add(&x);
        }
        Some(result)
    }

    fn finish(
        &self,
        entries: &[Entry],
        root: Option<&B>,
        shift: i128,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<M>> {
        let key = root.is_some();
        let cols = if key { self.k.cols } else { self.v.cols };
        let mut out = Vec::with_capacity(entries.len());
        for (idx, x) in entries.iter().enumerate() {
            let y = if let Some(y) = x.round(root, p, m)? {
                y
            } else if let Some(r) = self.cancellation(key, idx / cols, idx % cols, x) {
                if key {
                    let d = r.denominator().square().mul_u64(cols as u64);
                    ratio(r.numerator(), &exact(&d), 0, p, m)?
                } else {
                    Float::from_rational(&r, p, m)
                }
            } else {
                return Ok(None);
            };
            out.push(y.checked_ldexp(shift)?);
        }
        Ok(Some(M::new(out.len() / cols, cols, out)))
    }
}

impl Covariance<'_> {
    fn query(&self, k: &Aligned, p: u64, m: RoundingMode, out: &mut Vec<Float>) -> Result<bool> {
        for col in 0..k.cols {
            let y = self.component(k, col)?.div(&self.denominator)?;
            if y.lo.is_zero() && y.hi.is_zero() {
                out.push(Float::zero(p));
                continue;
            }
            let Some(x) = round_interval(&y, p, m, false, false)? else {
                return Ok(false);
            };
            out.push(x.checked_ldexp(self.x.exponent + k.exponent)?);
        }
        Ok(true)
    }

    fn accumulate(&self, q: &[Int], g: &[Int], dk: &mut [Entry], dv: &mut [Entry]) -> Result<()> {
        let dist = self.dist;
        let r = Int::from(self.r);
        let rr = r.square();
        let s = &dist.total;
        let rs2 = self.rs.mul(s)?;
        let uniform = dist.groups.len() == 1;
        let mut tail = BoundsSum::default();
        for group in &dist.groups[1..] {
            tail.push_scaled(&group.weight, &Int::from(group.count()))?;
        }
        let top_correction = tail.finish(dist.w)?.neg().div(&self.rs)?;
        for (index, group) in dist.groups.iter().enumerate() {
            // w_j / S = 1/r − tail/(r S) on the top group.
            let prob = if index == 0 {
                top_correction.clone()
            } else {
                group.weight.div(s)?
            };
            let factor = group.weight.div(&rs2)?;
            for (j, _) in group.members {
                let keys = &mut dk[j * q.len()..(j + 1) * q.len()];
                let values = &mut dv[j * g.len()..(j + 1) * g.len()];
                let x = &self.x.data[*j];
                if uniform {
                    for (y, a) in keys.iter_mut().zip(q) {
                        y.rational(x.mul(a), &rr)?;
                    }
                } else {
                    // w_j (S x_j − A) / (r S²) before the common √d.
                    let centered = s.mul(&B::point(&exact(x)))?.sub(&self.a);
                    let coeff = factor.mul(&centered)?;
                    for (y, a) in keys.iter_mut().zip(q) {
                        y.add(&coeff, a)?;
                    }
                }
                for (y, a) in values.iter_mut().zip(g) {
                    if index == 0 {
                        y.rational(a.clone(), &r)?;
                    }
                    if !uniform {
                        y.add(&prob, a)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Matrix<Float> {
    /// Reverse-mode derivative of [scaled dot-product attention](Self::checked_scaled_dot_product_attention).
    /// For an upstream matrix G shaped like the output, return gradients
    /// with respect to (queries, keys, values) of the sum of G times the
    /// output, element by element. The mask is fixed. Hidden pairs have
    /// zero contribution to all three derivatives.
    ///
    /// The alignment limits of the forward call apply to each complete
    /// input matrix separately. The score budget also applies to each
    /// row of G Vᵀ and its centered form. Exact rational contributions
    /// have a denominator limit of 2²⁰ bits. The result is rounded only
    /// at the end. Unresolved rounding gives [`Error::ResourceLimit`].
    pub fn checked_scaled_dot_product_attention_vjp(
        &self,
        keys: &Self,
        values: &Self,
        upstream: &Self,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<(Self, Self, Self)> {
        validate(self, keys, Some(values), mask, p)?;
        if self.rows() != upstream.rows() || values.cols() != upstream.cols() {
            return Err(Error::Domain);
        }
        let (rows, n, d) = (self.rows(), keys.rows(), self.cols());
        let k = Aligned::new(keys)?;
        let v = Aligned::new(values)?;
        if rows == 0 {
            return Ok((
                M::new(0, d, Vec::new()),
                M::zeros_with_precision(n, d, p),
                M::zeros_with_precision(n, v.cols, p),
            ));
        }
        let q = Aligned::new(self)?;
        let g = Aligned::new(upstream)?;
        let reverse = Backward {
            q: &q,
            k: &k,
            v: &v,
            g: &g,
            mask,
        };
        refine_batch(p, |w| {
            let w = w.max(64);
            let mut dq = Vec::with_capacity(q.data.len());
            let mut dk = Entry::zeros(k.data.len(), w)?;
            let mut dv = Entry::zeros(v.data.len(), w)?;
            let mut root = None;
            for i in 0..rows {
                let scores = scores(q.row(i), &k, mask, i)?;
                let x = Centered::new(&scores, n, g.exponent + v.exponent, |j| {
                    dot(g.row(i), v.row(j))
                })?;
                let dist = Distribution::new(&scores, d, q.exponent + k.exponent, w)?;
                let cov = Covariance::new(&dist, &x, d)?;
                if !cov.query(&k, p, m, &mut dq)? {
                    return Ok(None);
                }
                cov.accumulate(q.row(i), g.row(i), &mut dk, &mut dv)?;
                root = Some(cov.root);
            }
            let Some(dk) = reverse.finish(
                &dk,
                root.as_ref(),
                q.exponent + g.exponent + v.exponent,
                p,
                m,
            )?
            else {
                return Ok(None);
            };
            let Some(dv) = reverse.finish(&dv, None, g.exponent, p, m)? else {
                return Ok(None);
            };
            Ok(Some((M::new(rows, d, dq), dk, dv)))
        })
    }
}
