//! Cancellation between a linear exponential sum and a product of tails.
use super::{B, BoundsSum, Float, Int, Result, Vec};

// Entries are ordered by decreasing exponent key−origin. The linear
// sum and both factors use the same table of distinct weights.
pub(super) struct Term<'a> {
    pub key: Float,
    pub weight: &'a B,
    pub left: usize,
    pub right: usize,
    pub linear: B,
}

// In a geometric tail L = b(z + ... + z^n), the multiplicities in
// L² form a triangle. Combine the first half with the linear terms
// and factor z^n from the second half. Exact dyadic differences
// certify the progression before using this linear-time shortcut.
fn geometric(terms: &[Term<'_>], origin: &Float, w: u64) -> Result<Option<(Vec<Int>, B)>> {
    let first = &terms[0];
    if terms.iter().any(|t| t.left != first.left) {
        return Ok(None);
    }
    for pair in terms.windows(2) {
        let args = [
            origin.clone(),
            pair[1].key.clone(),
            first.key.neg(),
            pair[0].key.neg(),
        ];
        let d = B::at(|m| Float::checked_sum(&args, w, m))?;
        if !d.lo.is_zero() || !d.hi.is_zero() {
            return Ok(None);
        }
    }
    let square = Int::from(first.left).mul(&Int::from(first.left));
    let mut matches = Vec::with_capacity(terms.len());
    let mut rest = BoundsSum::default();
    for (i, t) in terms.iter().enumerate() {
        matches.push(square.mul_u64(i as u64));
        rest.push_scaled(t.weight, &square.mul_u64((terms.len() - i) as u64))?;
    }
    Ok(Some((
        matches,
        rest.finish(w)?.mul(terms.last().unwrap().weight)?,
    )))
}

fn evaluate(terms: &[Term<'_>], c: &B, counts: &[Int], remaining: B, w: u64) -> Result<B> {
    let mut total = BoundsSum::default();
    total.push(&remaining.mul(c)?)?;
    for (term, q) in terms.iter().zip(counts) {
        let mut coefficient = BoundsSum::default();
        coefficient.push(&term.linear)?;
        coefficient.push_scaled(c, q)?;
        total.push(&coefficient.finish(w)?.mul(term.weight)?)?;
    }
    total.finish(w)
}

// Evaluate Σ linear_i w_i + c L R. Expand successively larger
// rectangles, adding only newly exposed pairs. The rest is enclosed
// directly as L_small R + L_large R_small. This preserves tiny tails
// that would disappear in a subtraction from the full sum.
pub(super) fn resolve(
    terms: &[Term<'_>],
    origin: &Float,
    c: &B,
    square: bool,
    test: impl Fn(&B) -> Result<Option<Float>>,
) -> Result<Option<Float>> {
    let w = c.lo.precision();
    if square
        && terms.len() >= 16
        && let Some((counts, remaining)) = geometric(terms, origin, w)?
    {
        return test(&evaluate(terms, c, &counts, remaining, w)?);
    }
    let mut left = Vec::new();
    let mut right = Vec::new();
    for t in terms {
        if t.left != 0 {
            left.push((t, t.left))
        }
        if t.right != 0 {
            right.push((t, t.right))
        }
    }
    let mass = |v: &[(&Term<'_>, usize)]| {
        let mut acc = BoundsSum::default();
        for &(t, count) in v {
            acc.push_scaled(t.weight, &Int::from(count))?;
        }
        acc.finish(w)
    };
    let mut counts = alloc::vec![Int::ZERO;terms.len()];
    let mut rest = BoundsSum::default();
    let total_right = mass(&right)?;
    let mut prev = 0;
    let mut limit = 8;
    loop {
        let l = left.len().min(limit);
        let r = right.len().min(limit);
        // Bound the explicit work on irregular, adversarial inputs.
        // The last enclosure still includes every unexpanded product.
        if l.saturating_mul(r) > 1 << 20 {
            return Ok(None);
        }
        for (i, &(a, n)) in left[..l].iter().enumerate() {
            let start = if i < prev { prev.min(r) } else { 0 };
            let end = if square { r.min(i + 1) } else { r };
            for (j, &(b, q)) in right[..end].iter().enumerate().skip(start) {
                let mut count = Int::from(n).mul(&Int::from(q));
                if square && i != j {
                    count = count.mul_u64(2)
                }
                let args = [a.key.clone(), b.key.clone(), origin.neg()];
                let key = B::at(|m| Float::checked_sum(&args, w, m))?;
                if key.lo == key.hi
                    && let Ok(k) = terms.binary_search_by(|t| key.lo.partial_cmp(&t.key).unwrap())
                {
                    counts[k] += &count;
                } else {
                    rest.push_scaled(&a.weight.mul(b.weight)?, &count)?;
                }
            }
        }
        let unused = mass(&left[l..])?
            .mul(&total_right)?
            .add(&mass(&left[..l])?.mul(&mass(&right[r..])?)?);
        let unmatched = rest.finish(w)?;
        let value = evaluate(terms, c, &counts, unmatched.add(&unused), w)?;
        let trial = test(&value)?;
        if trial.is_some() || l == left.len() && r == right.len() {
            return Ok(trial);
        }
        rest = BoundsSum::default();
        rest.push(&unmatched)?;
        prev = limit;
        limit *= 2;
    }
}

// Normalized exponents from both vectors must be exact before they
// can be grouped. Retry at higher precision if a difference rounded.
pub(super) fn shared<'a>(
    xs: &[Float],
    a: &'a super::Mass,
    ys: &[Float],
    b: &'a super::Mass,
    w: u64,
) -> Result<Option<Vec<Term<'a>>>> {
    let mut terms = Vec::new();
    for (v, m, left) in [(xs, a, true), (ys, b, false)] {
        for (k, x) in v.iter().enumerate() {
            if x == &v[m.pivot] {
                continue;
            }
            let offset = super::difference(x, &v[m.pivot], w)?;
            if offset.lo != offset.hi {
                return Ok(None);
            }
            terms.push((offset.lo, &m.weights[k], left));
        }
    }
    terms.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut out = Vec::new();
    let r = Int::from(a.ties);
    let s = Int::from(b.ties);
    let (rr, ss) = (r.mul(&r), s.mul(&s));
    for group in terms.chunk_by(|a, b| a.0 == b.0) {
        let left = group.iter().filter(|x| x.2).count();
        let right = group.len() - left;
        let value = ss.mul_u64(left as u64).sub(&rr.mul_u64(right as u64));
        let linear = B::at(|m| Ok(Float::from_int(&value, w, m)))?;
        out.push(Term {
            key: group[0].0.clone(),
            weight: group[0].1,
            left,
            right,
            linear,
        });
    }
    Ok(Some(out))
}
