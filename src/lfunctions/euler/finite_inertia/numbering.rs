//! Herbrand's function and its inverse on the nonnegative half-line.
use super::InertiaGroup;
use crate::{Error, Rational as Q, Result};

impl InertiaGroup {
    // Lower endpoint, scaled upper endpoint |G₀| φ(i), order on the
    // interval ending at i. Endpoints fit in 27 bits by construction.
    pub(super) fn runs(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let (mut start, mut area) = (0, 0);
        self.wild.iter().map(move |(end, h)| {
            area += (end - start) * h.len();
            start = *end;
            (*end, area, h.len())
        })
    }

    /// Upper number φ(t) of a nonnegative rational lower index t.
    /// Integrates |G_ceil(t)| / |G₀|, including the infinite trivial tail.
    /// Negative indices give [`Error::Domain`].
    pub fn upper_index(&self, lower: &Q) -> Result<Q> {
        if lower.is_negative() {
            return Err(Error::Domain);
        }
        let (mut start, mut area, mut order) = (Q::ZERO, 0, 1);
        for (end, last, size) in self.runs() {
            let limit = Q::from(end as i64);
            if lower <= &limit {
                order = size;
                break;
            }
            start = limit;
            area = last;
        }
        Ok(lower
            .sub(&start)
            .mul(&Q::from(order as i64))
            .add(&Q::from(area as i64))
            .div(&Q::from(self.order() as i64)))
    }

    /// Lower number ψ(u) of a nonnegative rational upper index u.
    /// Inverse to [`Self::upper_index`]. Negative indices give [`Error::Domain`].
    pub fn lower_index(&self, upper: &Q) -> Result<Q> {
        let (scaled, start, area, order) = self.locate(upper)?;
        Ok(scaled
            .sub(&Q::from(area as i64))
            .div(&Q::from(order as i64))
            .add(&Q::from(start as i64)))
    }

    /// Order in the upper numbering at u ≥ 0. At a break the value
    /// includes the group on the left. Negative indices give [`Error::Domain`].
    pub fn upper_order(&self, upper: &Q) -> Result<usize> {
        self.locate(upper).map(|(_, _, _, order)| order)
    }

    fn locate(&self, upper: &Q) -> Result<(Q, usize, usize, usize)> {
        if upper.is_negative() {
            return Err(Error::Domain);
        }
        if upper.is_zero() {
            return Ok((Q::ZERO, 0, 0, self.order()));
        }
        let scaled = upper.mul(&Q::from(self.order() as i64));
        let (mut start, mut area) = (0, 0);
        for (end, last, size) in self.runs() {
            if scaled <= Q::from(last as i64) {
                return Ok((scaled, start, area, size));
            }
            start = end;
            area = last;
        }
        Ok((scaled, start, area, 1))
    }
}
