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
            let term = Rational::new(x, den.clone());
            self.base = if self.base.is_zero() {
                term
            } else {
                self.base.add(&term)
            };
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

    fn round(&self, root: Option<(&B, &B)>, p: u64, m: RoundingMode) -> Result<Option<Float>> {
        let w = self.rest.lo.precision();
        if self.base.is_zero() {
            if self.rest.lo.is_zero() && self.rest.hi.is_zero() {
                return Ok(Some(Float::zero(p)));
            }
            return match root {
                Some((r, inverse)) => {
                    // A shared reciprocal suffices for the non-rational
                    // terms. Divide point values directly to preserve
                    // exact quotients by an odd integral square root.
                    let value = if self.rest.lo == self.rest.hi {
                        self.rest.div(r)?
                    } else {
                        self.rest.mul(inverse)?
                    };
                    round_interval(&value, p, m, false, false)
                }
                None => round_interval(&self.rest, p, m, false, false),
            };
        }
        let b = B::at(|mode| Ok(Float::from_rational(&self.base, w, mode)))?;
        let value = self.rest.add(&b);
        let y = match root {
            Some((r, _)) => value.div(r)?,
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

// A reverse pass contributes two outer products per query. When the
// coefficient table fits, transpose it by key. Each output then needs
// just one exact dyadic reduction over the visible queries. Uniform
// rows and leading 1/r terms stay in the separate rational accumulator.
struct Contribution {
    query: usize,
    key: B,
    value: B,
}

struct Adjoints {
    keys: Vec<Entry>,
    values: Vec<Entry>,
    columns: Vec<Vec<Contribution>>,
}

impl Adjoints {
    fn new(pass: &Backward<'_>, w: u64) -> Result<Self> {
        let n = pass.k.data.len() / pass.k.cols;
        let rows = pass.q.data.len() / pass.q.cols;
        // Never allocate interval and rational accumulators for the
        // two regions outside all causal windows. Restore their exact
        // zeros in the final gradients.
        let first = pass.visibility.first(0);
        if pass.visibility.first(rows - 1) >= n {
            return Err(Error::Domain);
        }
        let last = match pass.visibility.mask {
            AttentionMask::Causal { offset } => n.min(offset.saturating_add(rows)),
            _ => n,
        };
        let active = last - first;
        // Bound both the number of intervals and their combined
        // significands. Larger heads stream one query at a time.
        let mut columns = Vec::new();
        let pairs = rows.saturating_mul(pass.visibility.width.unwrap_or(active).min(active));
        if pairs <= 1 << 16 && pairs as u64 * w <= 1 << 25 {
            columns.resize_with(active, Vec::new);
        }
        Ok(Self {
            keys: Entry::zeros(active * pass.k.cols, w)?,
            values: Entry::zeros(active * pass.v.cols, w)?,
            columns,
        })
    }

    fn reduce(&mut self, pass: &Backward<'_>, w: u64) -> Result<()> {
        for (key, terms) in self.columns.iter().enumerate() {
            if terms.is_empty() {
                continue;
            }
            for (is_key, data, entries) in [
                (true, pass.q, &mut self.keys),
                (false, pass.g, &mut self.values),
            ] {
                for col in 0..data.cols {
                    let mut sum = BoundsSum::default();
                    for term in terms {
                        let factor = if is_key { &term.key } else { &term.value };
                        sum.push_scaled(factor, &data.row(term.query)[col])?;
                    }
                    entries[key * data.cols + col].rest = sum.finish(w)?;
                }
            }
        }
        Ok(())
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
    visibility: Visibility<'a>,
}

impl Backward<'_> {
    fn cancellation(&self, key: bool, j: usize, col: usize, entry: &Entry) -> Option<Rational> {
        use alloc::collections::BTreeMap;
        let rows = self.q.data.len() / self.q.cols;
        let n = self.k.data.len() / self.k.cols;
        if rows.checked_mul(self.visibility.width.unwrap_or(n).min(n))? > 4096 {
            return None;
        }
        let mut groups = BTreeMap::<Vec<Int>, BTreeMap<Int, Int>>::new();
        let mut budget = 1usize << 24;
        for i in 0..rows {
            if !self.visibility.visible(i, j) {
                continue;
            }
            let q = self.q.row(i);
            let g = self.g.row(i);
            let multiplier = if key { &q[col] } else { &g[col] };
            if multiplier.is_zero() {
                continue;
            }
            let scores = self.visibility.scores(q, self.k, i).ok()?;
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
        let inverse = root
            .map(|r| B::integer(1, r.lo.precision()).div(r))
            .transpose()?;
        let scaling = root.zip(inverse.as_ref());
        let cols = if key { self.k.cols } else { self.v.cols };
        let total = if key {
            self.k.data.len()
        } else {
            self.v.data.len()
        };
        let mut out = Vec::with_capacity(total);
        let first = self.visibility.first(0);
        out.resize_with(first * cols, || Float::zero(p));
        for (idx, x) in entries.iter().enumerate() {
            let y = if let Some(y) = x.round(scaling, p, m)? {
                y
            } else if let Some(r) = self.cancellation(key, first + idx / cols, idx % cols, x) {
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
        out.resize_with(total, || Float::zero(p));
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

    fn accumulate(&self, pass: &Backward<'_>, query: usize, out: &mut Adjoints) -> Result<()> {
        let q = pass.q.row(query);
        let g = pass.g.row(query);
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
            for ((j, _), x) in group.members.iter().zip(self.x.group(group)) {
                let j = *j - pass.visibility.first(0);
                let keys = &mut out.keys[j * q.len()..(j + 1) * q.len()];
                let values = &mut out.values[j * g.len()..(j + 1) * g.len()];
                if uniform {
                    for (y, a) in keys.iter_mut().zip(q) {
                        y.rational(x.mul(a), &rr)?;
                    }
                } else {
                    // w_j (S x_j − A) / (r S²) before the common √d.
                    let centered = s.mul(&B::point(&exact(x)))?.sub(&self.a);
                    let coeff = factor.mul(&centered)?;
                    if out.columns.is_empty() {
                        for (y, a) in keys.iter_mut().zip(q) {
                            y.add(&coeff, a)?;
                        }
                        for (y, a) in values.iter_mut().zip(g) {
                            y.add(&prob, a)?;
                        }
                    } else {
                        out.columns[j].push(Contribution {
                            query,
                            key: coeff,
                            value: prob.clone(),
                        });
                    }
                }
                if index == 0 {
                    for (y, a) in values.iter_mut().zip(g) {
                        y.rational(a.clone(), &r)?;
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
        AttentionPlan::new(keys, values)?.vjp(self, upstream, mask, p, m)
    }
}

impl AttentionPlan {
    /// Reverse-mode gradients (dQ, dK, dV) using the cached head and
    /// a fixed mask. The upstream matrix has the output shape.
    pub fn vjp(
        &self,
        q: &M,
        upstream: &M,
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<(M, M, M)> {
        self.reverse(q, upstream, Visibility::masked(mask), p, m)
    }

    /// Reverse-mode gradients of [`Self::apply_window`]. The key and
    /// value gradients have the full cached shapes, with zeros for keys
    /// hidden from every query.
    pub fn vjp_window(
        &self,
        q: &M,
        upstream: &M,
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<(M, M, M)> {
        self.reverse(
            q,
            upstream,
            Visibility::window(q.rows(), offset, width)?,
            p,
            m,
        )
    }

    fn reverse(
        &self,
        queries: &M,
        upstream: &M,
        visibility: Visibility<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<(M, M, M)> {
        let (k, v) = (&self.keys, &self.values);
        let (rows, n, d) = (queries.rows(), self.key_count(), self.key_width());
        validate_queries(queries, n, d, visibility.mask, p)?;
        if rows != upstream.rows() || v.cols != upstream.cols() {
            return Err(Error::Domain);
        }
        if rows == 0 {
            return Ok((
                M::new(0, d, Vec::new()),
                M::zeros_with_precision(n, d, p),
                M::zeros_with_precision(n, v.cols, p),
            ));
        }
        let q = Aligned::new(queries)?;
        let g = Aligned::new(upstream)?;
        let reverse = Backward {
            q: &q,
            k,
            v,
            g: &g,
            visibility,
        };
        refine_batch(p, |w| {
            let w = w.max(64);
            let mut dq = Vec::with_capacity(q.data.len());
            let mut out = Adjoints::new(&reverse, w)?;
            let mut root = None;
            for i in 0..rows {
                let scores = visibility.scores(q.row(i), k, i)?;
                let x = Centered::new(&scores, g.exponent + v.exponent, |j| {
                    dot(g.row(i), v.row(j))
                })?;
                let dist = Distribution::new(&scores, d, q.exponent + k.exponent, w)?;
                let cov = Covariance::new(&dist, &x, d)?;
                if !cov.query(k, p, m, &mut dq)? {
                    return Ok(None);
                }
                cov.accumulate(&reverse, i, &mut out)?;
                root = Some(cov.root);
            }
            out.reduce(&reverse, w)?;
            let Some(dk) = reverse.finish(
                &out.keys,
                root.as_ref(),
                q.exponent + g.exponent + v.exponent,
                p,
                m,
            )?
            else {
                return Ok(None);
            };
            let Some(dv) = reverse.finish(&out.values, None, g.exponent, p, m)? else {
                return Ok(None);
            };
            Ok(Some((M::new(rows, d, dq), dk, dv)))
        })
    }
}
