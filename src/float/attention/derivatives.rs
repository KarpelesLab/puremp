//! Directional derivatives of a masked attention head.
use super::*;

mod reverse;

fn pair_scale(x: &[Float], dx: &[Float]) -> Result<i128> {
    let e = scale(x, None)?;
    scale(dx, x.iter().any(|v| !v.is_zero()).then_some(e))
}

fn same_shape(x: &M, dx: &M) -> bool {
    (x.rows(), x.cols()) == (dx.rows(), dx.cols())
}

fn scaled(mut b: B, shift: i128) -> Result<B> {
    b.lo.checked_ldexp_assign(shift)?;
    b.hi.checked_ldexp_assign(shift)?;
    Ok(b)
}

// T is a linear form on each visible key, e.g. the unscaled score
// tangent. Center at the exact mean on the r highest-scoring keys.
// Store r T_j − sum_top T. This removes the large common part even
// if all but the leading exponential are too small to affect 1 + tail.
struct Centered {
    data: Vec<Int>,
    exponent: i128,
}

impl Centered {
    fn new(
        scores: &[(usize, Int)],
        exponent: i128,
        mut get: impl FnMut(usize) -> Int,
    ) -> Result<Self> {
        let mut data = Vec::with_capacity(scores.len());
        let mut sum = Int::ZERO;
        let mut count = 0;
        let mut bits = 0u64;
        for (j, s) in scores {
            let x = get(*j);
            if *s == scores[0].1 {
                sum += &x;
                count += 1;
            }
            bits += u64::from(x.bit_len());
            if bits > 1 << 29 {
                return Err(Error::ResourceLimit);
            }
            data.push(x);
        }
        let mut bits = 0u64;
        for value in &mut data {
            let x = value.mul_u64(count).sub(&sum);
            bits += u64::from(x.bit_len());
            if bits > 1 << 29 {
                return Err(Error::ResourceLimit);
            }
            *value = x;
        }
        Ok(Self { data, exponent })
    }

    // The centered array follows sorted score order, so sparse masks
    // and narrow windows allocate only one integer per visible key.
    fn group(&self, g: &Group<'_>) -> &[Int] {
        &self.data[g.start..g.start + g.members.len()]
    }

    fn sum(&self, dist: &Distribution<'_>) -> Result<B> {
        let mut total = BoundsSum::default();
        for g in &dist.groups[1..] {
            let mut s = Int::ZERO;
            for x in self.group(g) {
                s += x;
            }
            total.push_scaled(&g.weight, &s)?;
        }
        total.finish(dist.w)
    }
}

// For one row with unnormalized weights w and S = sum w, let A, B
// be the weighted sums of the two centered vectors, C their weighted
// product sum. Their covariance is (S C − A B)/(r S)². Reduce each
// equal-score group exactly before multiplying by its exponential.
struct Covariance<'a> {
    dist: &'a Distribution<'a>,
    x: &'a Centered,
    a: B,
    r: u64,
    rs: B,
    denominator: B,
    root: B,
}

impl<'a> Covariance<'a> {
    fn new(dist: &'a Distribution<'a>, x: &'a Centered, d: usize) -> Result<Self> {
        let r = dist.groups[0].count();
        let rs = dist.total.mul(&B::integer(r, dist.w))?;
        let denominator = rs.mul(&rs)?;
        let root = B::at(|m| exact(&Int::from(d)).checked_sqrt(dist.w, m))?;
        Ok(Self {
            dist,
            x,
            a: x.sum(dist)?,
            r,
            rs,
            denominator,
            root,
        })
    }

    // Numerator of Cov(T,V)/sqrt(d) for one output component.
    fn component(&self, v: &Aligned, col: usize) -> Result<B> {
        let base = self.dist.groups[0].sum(v, col);
        let mut b = BoundsSum::default();
        let mut c = BoundsSum::default();
        for g in &self.dist.groups {
            if self.r == 1
                && let [(j, _)] = g.members
            {
                let delta = v.row(*j)[col].sub(&base);
                b.push_scaled(&g.weight, &delta)?;
                c.push_scaled(&g.weight, &self.x.group(g)[0].mul(&delta))?;
                continue;
            }
            let (mut y, mut xy) = (Int::ZERO, Int::ZERO);
            for ((j, _), x) in g.members.iter().zip(self.x.group(g)) {
                let delta = v.row(*j)[col].mul_u64(self.r).sub(&base);
                xy.addmul(x, &delta);
                y += &delta;
            }
            b.push_scaled(&g.weight, &y)?;
            c.push_scaled(&g.weight, &xy)?;
        }
        let w = self.dist.w;
        let z = self
            .dist
            .total
            .mul(&c.finish(w)?)?
            .sub(&self.a.mul(&b.finish(w)?)?);
        z.div(&self.root)
    }

    fn jvp(
        &self,
        v: &Aligned,
        dv: &Aligned,
        p: u64,
        m: RoundingMode,
    ) -> Result<Option<Vec<Float>>> {
        let mut out = Vec::with_capacity(v.cols);
        let w = self.dist.w;
        let shift = self.x.exponent + v.exponent - dv.exponent;
        let r = B::integer(self.r, w);
        let rs2 = self.rs.mul(&self.dist.total)?;
        for col in 0..v.cols {
            // Compute E[dV] around the leading mean b/r. Keep all
            // corrections on one denominator until the final division.
            let b = self.dist.groups[0].sum(dv, col);
            let mut delta = BoundsSum::default();
            for g in &self.dist.groups[1..] {
                let y = g.delta(dv, col, self.r, &b);
                delta.push_scaled(&g.weight, &y)?;
            }
            let cov = scaled(self.component(v, col)?, shift)?;
            let correction = cov.add(&self.rs.mul(&delta.finish(w)?)?);
            let base = exact(&b);
            let y = if self.dist.groups.len() == 1 {
                // An exact rational mean and covariance may sum to a
                // breakpoint even if the separate quotients do not.
                rs2.mul(&B::point(&base))?
                    .add(&correction)
                    .div(&self.denominator)?
            } else {
                // Cancel S² from the leading term symbolically. In
                // particular, constant columns retain an exact mean.
                correction.div(&rs2)?.add(&B::point(&base)).div(&r)?
            };
            if y.lo.is_zero() && y.hi.is_zero() {
                out.push(Float::zero(p));
                continue;
            }
            // A tiny nonzero correction can decide a directed mode or a tie.
            let at_base =
                |z: &Float| -> Result<bool> { Ok(z.checked_mul(&r.lo, w + 64, Down)? == base) };
            let zero = Float::zero(1);
            let lo = correction.lo > zero && at_base(&y.lo)?;
            let hi = correction.hi < zero && at_base(&y.hi)?;
            let Some(x) = round_interval(&y, p, m, lo, hi)? else {
                return Ok(None);
            };
            out.push(x.checked_ldexp(dv.exponent)?);
        }
        Ok(Some(out))
    }
}

impl Matrix<Float> {
    /// Directional derivative of [scaled dot-product attention](Self::checked_scaled_dot_product_attention).
    /// Pass (dQ, dK, dV) with the same shapes as the three inputs. The mask
    /// is held fixed. Given probabilities P and T = dQ Kᵀ + Q dKᵀ, the
    /// result in each row is `E_P[dV] + Cov_P(T,V)/√d`.
    ///
    /// Each output entry is rounded once. The alignment limits of the
    /// forward operation apply jointly to each input query row and its
    /// direction, jointly to keys and their direction, and separately to
    /// values and their direction. The same score budget applies to the
    /// tangent and its centered form. Ambiguous rounding after refinement
    /// gives [`Error::ResourceLimit`].
    pub fn checked_scaled_dot_product_attention_jvp(
        &self,
        keys: &Self,
        values: &Self,
        direction: (&Self, &Self, &Self),
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<Self> {
        validate(self, keys, Some(values), mask, p)?;
        AttentionPlan::new(keys, values)?.jvp(self, direction, mask, p, m)
    }
}

impl AttentionPlan {
    /// Differentiate [attention](Self::apply) along (dQ, dK, dV).
    /// Uses the joint alignment limits of
    /// [the matrix method](Matrix::checked_scaled_dot_product_attention_jvp).
    pub fn jvp(
        &self,
        q: &M,
        direction: (&M, &M, &M),
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.forward_tangent::<false>(q, direction, Visibility::masked(mask), p, m)
    }

    /// Differentiate [window attention](Self::apply_window) along
    /// (dQ, dK, dV). Directions have the full input shapes.
    pub fn jvp_window(
        &self,
        q: &M,
        direction: (&M, &M, &M),
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.forward_tangent::<false>(
            q,
            direction,
            Visibility::window(q.rows(), offset, width)?,
            p,
            m,
        )
    }

    /// Evaluate independent rows of [the directional derivative](Self::jvp) in parallel.
    #[cfg(feature = "parallel")]
    pub fn jvp_parallel(
        &self,
        q: &M,
        direction: (&M, &M, &M),
        mask: AttentionMask<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.forward_tangent::<true>(q, direction, Visibility::masked(mask), p, m)
    }

    /// Evaluate independent rows of [the window derivative](Self::jvp_window) in parallel.
    #[cfg(feature = "parallel")]
    pub fn jvp_window_parallel(
        &self,
        q: &M,
        direction: (&M, &M, &M),
        offset: usize,
        width: usize,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        self.forward_tangent::<true>(
            q,
            direction,
            Visibility::window(q.rows(), offset, width)?,
            p,
            m,
        )
    }

    fn forward_tangent<const PAR: bool>(
        &self,
        q: &M,
        direction: (&M, &M, &M),
        visibility: Visibility<'_>,
        p: u64,
        m: RoundingMode,
    ) -> Result<M> {
        let (dq, dk, dv) = direction;
        let (k, v) = (&self.keys, &self.values);
        let (rows, d, n) = (q.rows(), k.cols, self.key_count());
        validate_queries(q, n, d, visibility.mask, p)?;
        if !same_shape(q, dq)
            || (dk.rows(), dk.cols()) != (n, d)
            || (dv.rows(), dv.cols()) != (n, v.cols)
        {
            return Err(Error::Domain);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(rows.checked_mul(v.cols).ok_or(Error::Overflow)?)
            .map_err(|_| Error::ResourceLimit)?;
        // Keep cached K in its original scale. A finer dK requires only
        // one shift per visible dot product, with the same alignment
        // limits as materializing the whole shifted matrix.
        let nonzero = k.data.iter().any(|x| !x.is_zero());
        let ke = scale(dk.as_slice(), nonzero.then_some(k.exponent))?;
        let shift = if nonzero { k.exponent - ke } else { 0 };
        if shift > 0 {
            let mut bits = 0;
            for x in k.data.iter().filter(|x| !x.is_zero()) {
                let size = i128::from(x.bit_len()) + shift;
                bits += size;
                if size > super::super::normalization::MAX_BITS || bits > 1 << 29 {
                    return Err(Error::ResourceLimit);
                }
            }
        }
        let dk = Aligned {
            data: align(dk.as_slice(), ke)?,
            cols: d,
            exponent: ke,
        };
        let dv = Aligned::new(dv)?;
        collect_rows::<PAR>(rows, v.cols, out, |i| {
            let a = &q.as_slice()[i * d..(i + 1) * d];
            let b = &dq.as_slice()[i * d..(i + 1) * d];
            let e = pair_scale(a, b)?;
            let (a, b) = (align(a, e)?, align(b, e)?);
            let scores = visibility.scores(&a, k, i)?;
            let tangent = Centered::new(&scores, e + ke, |j| {
                let y = dot(&b, k.row(j));
                let y = if shift > 0 { y.mul_2k(shift as u64) } else { y };
                dot(&a, dk.row(j)).add(&y)
            })?;
            refine_batch(p, |w| {
                let dist = Distribution::new(&scores, d, e + k.exponent, w.max(64))?;
                Covariance::new(&dist, &tangent, d)?.jvp(v, &dv, p, m)
            })
        })
    }
}
