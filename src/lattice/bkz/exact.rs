//! Exact Schnorr–Euchner fallback for profiles and search coordinates
//! outside the range of the floating-point search.

use crate::lattice::twice_abs_cmp;
use crate::{Int, Rational};
use alloc::{vec, vec::Vec};

// Column i of μ and the corresponding target coordinate share a Gram
// determinant as denominator before reduction. Clear just those denominators so
// each center is an integer dot product. A single scale for the whole
// problem could grow with the product of the determinants.
struct Axis {
    scale: Int,
    target: Int,
    coefficients: Vec<(usize, Int)>,
    weight: Rational,
}

impl Axis {
    fn new(i: usize, mu: &[Vec<Rational>], norm: &Rational, target: &Rational) -> Self {
        let terms = mu
            .iter()
            .enumerate()
            .skip(i + 1)
            .filter_map(|(j, row)| (!row[i].is_zero()).then_some((j, &row[i])));
        let mut scale = target.denominator().clone();
        for (_, m) in terms.clone() {
            if m.denominator() != &scale && !m.denominator().is_one() {
                scale = scale.lcm(m.denominator());
            }
        }
        let scaled = |r: &Rational| {
            if r.denominator() == &scale {
                r.numerator().clone()
            } else {
                r.numerator().mul(&scale.div_exact(r.denominator()))
            }
        };
        Self {
            target: scaled(target),
            coefficients: terms.map(|(j, m)| (j, scaled(m))).collect(),
            weight: Rational::new(
                norm.numerator().clone(),
                norm.denominator().mul(&scale.square()),
            ),
            scale,
        }
    }

    // Start at floor(center + 1/2). Keep the signed, scaled difference
    // to update the distance exactly without recomputing the center.
    fn start(&self, x: &mut [Int], i: usize, symmetric: bool) -> (Int, Int) {
        if symmetric {
            // With a zero suffix the center is zero. At the final
            // level the nearest admissible coordinate is +1.
            if i == 0 {
                x[i] = Int::ONE;
                return (self.scale.clone(), Int::ONE);
            }
            x[i] = Int::ZERO;
            return (Int::ZERO, Int::ONE);
        }
        let mut center = self.target.clone();
        for (j, m) in &self.coefficients {
            center.submul(&x[*j], m);
        }
        let (value, offset, step) = nearest(center, &self.scale);
        x[i] = value;
        (offset, step)
    }
}

/// Nearest coefficient with ties rounded up, scaled error and initial step.
pub(super) fn nearest(center: Int, scale: &Int) -> (Int, Int, Int) {
    if center.is_zero() || scale.is_one() {
        return (center, Int::ZERO, Int::ONE);
    }
    if twice_abs_cmp(&center, scale).is_lt() {
        let step = if center.is_negative() {
            -Int::ONE
        } else {
            Int::ONE
        };
        return (Int::ZERO, -center, step);
    }
    let (q, r) = center.div_rem_floor(scale);
    if twice_abs_cmp(&r, scale).is_ge() {
        (q.add_u64(1), scale.sub(&r), Int::ONE.neg())
    } else {
        (q, -r, Int::ONE)
    }
}

pub(super) fn next_step(step: &Int) -> Int {
    if step.is_positive() {
        step.add_u64(1).neg()
    } else {
        step.neg().add_u64(1)
    }
}

#[derive(Default)]
struct Level {
    symmetric: bool,
    offset: Int,
    step: Int,
    partial: Rational,
}

/// Return the first minimizer strictly inside the initial squared bound.
/// With no target, exclude zero and require the highest nonzero coefficient
/// to be positive. The caller supplies positive Gram–Schmidt norms.
pub(super) fn enumerate(
    mu: &[Vec<Rational>],
    bn: &[Rational],
    target: Option<&[Rational]>,
    bound: Rational,
) -> Option<Vec<Int>> {
    enumerate_counted(mu, bn, target, bound, &mut 0)
}

pub(super) fn enumerate_counted(
    mu: &[Vec<Rational>],
    bn: &[Rational],
    target: Option<&[Rational]>,
    mut bound: Rational,
    visits: &mut u64,
) -> Option<Vec<Int>> {
    let n = bn.len();
    if n == 0 || !bound.is_positive() {
        return None;
    }
    let axes: Vec<_> = bn
        .iter()
        .enumerate()
        .map(|(i, b)| Axis::new(i, mu, b, target.map_or(&Rational::ZERO, |t| &t[i])))
        .collect();
    let mut x = vec![Int::ZERO; n];
    let mut levels: Vec<_> = (0..n).map(|_| Level::default()).collect();
    let mut best = None;
    let mut i = n - 1;
    levels[i].symmetric = target.is_none();
    let mut descend = true;
    loop {
        *visits = visits.saturating_add(1);
        let a = &axes[i];
        let l = &mut levels[i];
        if descend {
            (l.offset, l.step) = a.start(&mut x, i, l.symmetric);
        } else {
            x[i] = x[i].add(&l.step);
            l.offset.addmul(&l.step, &a.scale);
            if !l.symmetric {
                // Steps +1, −2, +3, ... or their negatives visit
                // siblings in nondecreasing order of distance.
                l.step = next_step(&l.step);
            }
        }
        let term = Rational::new(
            a.weight.numerator().mul(&l.offset.square()),
            a.weight.denominator().clone(),
        );
        let distance = l.partial.add(&term);
        if distance < bound {
            if i > 0 {
                let symmetric = l.symmetric && x[i].is_zero();
                i -= 1;
                levels[i].symmetric = symmetric;
                levels[i].partial = distance;
                descend = true;
                continue;
            }
            if distance.is_zero() {
                return Some(x);
            }
            best = Some(x.clone());
            bound = distance;
        }
        // At i=0 only the nearest admissible coordinate can improve
        // the bound. At higher levels a failed bound excludes siblings.
        i += 1;
        if i == n {
            return best;
        }
        descend = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ratio(n: i64, d: i64) -> Rational {
        Rational::new(Int::from_i64(n), Int::from_i64(d))
    }

    #[test]
    fn wide_coordinates_and_strict_boundary() {
        let big = Int::ONE.mul_2k(192);
        let half = ratio(1, 2);
        let epsilon = Rational::power_of_two(-220);
        let mu = [vec![]];
        let bn = [Rational::ONE];
        let t = [Rational::from_integer(big.neg()).add(&half).add(&epsilon)];
        let dist = half.sub(&epsilon).pow(2);
        assert_eq!(enumerate(&mu, &bn, Some(&t), dist), None);
        assert_eq!(
            enumerate(&mu, &bn, Some(&t), ratio(1, 4)),
            Some(vec![big.neg().add_u64(1)])
        );

        let mu = [
            vec![],
            vec![Rational::from_integer(big.clone()).add(&ratio(1, 3))],
        ];
        let bn = [Rational::ONE, ratio(1, 8)];
        assert_eq!(
            enumerate(&mu, &bn, None, Rational::ONE),
            Some(vec![big.neg(), Int::ONE])
        );
    }

    #[test]
    fn svp_skips_zero_and_resolves_close_norms() {
        let one = Rational::ONE;
        let smaller = one.sub(&Rational::power_of_two(-200));
        let mu = [vec![], vec![Rational::ZERO]];
        assert_eq!(enumerate(&[], &[], None, one.clone()), None);
        assert_eq!(
            enumerate(&mu[..1], &[Rational::ONE], None, one.clone()),
            None
        );
        assert_eq!(
            enumerate(&mu, &[one.clone(), one.clone()], None, ratio(2, 1)),
            Some(vec![Int::ONE, Int::ZERO])
        );
        assert_eq!(
            enumerate(&mu, &[one, smaller], None, ratio(2, 1)),
            Some(vec![Int::ZERO, Int::ONE])
        );
    }

    #[test]
    fn wide_sibling_changes_the_lower_center() {
        // Rounding x₁ first leaves a half-unit residual on axis zero.
        // Its predecessor cancels that residual and beats the initial leaf.
        let big = Int::ONE.mul_2k(192);
        let mu = [vec![], vec![ratio(1, 2)]];
        let bn = [Rational::ONE, ratio(1, 16)];
        let t = [
            Rational::ZERO,
            Rational::from_integer(big.clone()).add(&ratio(7, 8)),
        ];
        assert_eq!(
            enumerate(&mu, &bn, Some(&t), Rational::ONE),
            Some(vec![big.div_2k_trunc(1).neg(), big])
        );
    }

    #[test]
    fn zigzag_matches_exhaustive_search() {
        // With bound 1, |x₁−t₁| < 4 and |x₀−t₀+x₁μ| < 1.
        // These inputs keep every improving vector in [-4,4]².
        let bn = [Rational::ONE, ratio(1, 16)];
        for m in [ratio(1, 3), ratio(-1, 2), ratio(2, 5)] {
            let mu = [vec![], vec![m.clone()]];
            for t in [
                None,
                Some([ratio(1, 2), ratio(-1, 3)]),
                Some([ratio(-2, 5), ratio(1, 2)]),
            ] {
                let target = t.as_ref().map(|t| t.as_slice());
                let score = |x: &[Int]| {
                    let (a, b) = (
                        Rational::from_integer(x[0].clone()),
                        Rational::from_integer(x[1].clone()),
                    );
                    let (mut u, mut v) = (a.add(&b.mul(&m)), b);
                    if let Some(t) = target {
                        u = u.sub(&t[0]);
                        v = v.sub(&t[1]);
                    }
                    u.pow(2).add(&v.pow(2).mul(&bn[1]))
                };
                let mut best = Rational::ONE;
                for a in -4..=4 {
                    for b in -4..=4 {
                        if t.is_some() || a != 0 || b != 0 {
                            best = best.min(score(&[Int::from(a), Int::from(b)]));
                        }
                    }
                }
                let found = enumerate(&mu, &bn, target, Rational::ONE).unwrap();
                assert_eq!(score(&found), best);
                assert_eq!(enumerate(&mu, &bn, target, best), None);
            }
        }
    }
}
