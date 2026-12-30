//! Recover completed values from a central set of critical periods.
use super::{B, Float, HeckePeriodRelations, Rational, Result};
use crate::Matrix;

pub(super) struct Central {
    pub(super) first: usize,
    pub(super) count: usize,
    // Columns are alternate indices of the central block.
    rows: [Matrix<Rational>; 2],
}

impl Central {
    pub(super) fn for_evaluation(weight: u32, s: Option<u32>, p: u64) -> Option<Self> {
        // The exact table costs more than the saved integration steps at
        // high weights, low precision or for a single near-central value.
        let threshold = match weight {
            ..=22 => 256,
            23..=34 => 512,
            35..=42 => 1024,
            _ => return None,
        };
        if p < threshold || s.is_some_and(|s| s.min(weight - s) > weight / 6 || p < 2 * threshold) {
            return None;
        }
        let table = HeckePeriodRelations::new(weight).ok()?;
        let d = table.dimension();
        let k = weight as usize;
        if d == 0 {
            return None;
        }
        // Take the last 2d consecutive indices at or below the center,
        // excluding a central value forced to vanish by reflection.
        let last = k / 2 - usize::from(k % 4 == 2);
        let first = last + 1 - 2 * d;
        let parity = |offset: usize| {
            let rows = Matrix::from_rows(
                table
                    .matrix()
                    .as_slice()
                    .chunks_exact(d)
                    .skip(offset)
                    .step_by(2)
                    .map(<[Rational]>::to_vec)
                    .collect(),
            );
            // In this parity v = Cx, where x contains the reference
            // periods of T₂ translates. If its central rows M are
            // invertible, v = C M⁻¹ v_central.
            let base = (first - offset) / 2;
            let minor = Matrix::new(d, d, rows.as_slice()[base * d..(base + d) * d].to_vec());
            Some(rows.mul(&minor.inverse()?))
        };
        Some(Self {
            first,
            count: 2 * d,
            rows: [parity(0)?, parity(1)?],
        })
    }

    pub(super) fn restore(&self, moments: &[B], s: usize, w: u64) -> Result<B> {
        let row = &self.rows[(s - 1) % 2];
        let skip = (s + self.first) % 2;
        let mut sum = B::integer(0, w);
        for (j, v) in moments.iter().skip(skip).step_by(2).enumerate() {
            let a = row.get((s - 1) / 2, j);
            if !a.is_zero() {
                let q = B::at(|r| Ok(Float::from_rational(a, w, r)))?;
                sum = sum.add(&v.mul(&q)?);
            }
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ModularFormBasis, rounded};
    use super::*;
    use crate::RoundingMode::{self, Nearest};

    #[test]
    fn direct_and_central_enclosures_agree() {
        use RoundingMode::{AwayFromZero, TowardNegative, TowardPositive, TowardZero};
        for (k, j, p, completed, mode) in [
            (12, 1, 256, true, TowardNegative),
            (18, 1, 256, false, TowardPositive),
            (24, 2, 512, true, TowardZero),
            (30, 2, 512, false, AwayFromZero),
            (36, 3, 1024, true, Nearest),
        ] {
            let b = ModularFormBasis::new(k, j).unwrap();
            let f = b.cusp_form(&b.forms()[j]).unwrap();
            let tail = f.tail_bound().unwrap();
            let plan = Central::for_evaluation(k, None, p).unwrap();
            let evaluate = |method| {
                let rows = f
                    .enclose(1, k as usize - 1, completed, p + 48, &tail, method)
                    .unwrap();
                rounded(rows, p, mode).unwrap()
            };
            assert_eq!(evaluate(None), evaluate(Some(&plan)), "k={k}");
        }
    }

    #[test]
    fn critical_edges_and_exact_reflection() {
        let b = ModularFormBasis::new(24, 2).unwrap();
        let f = b.cusp_form(&b.forms()[2]).unwrap();
        let tail = f.tail_bound().unwrap();
        let p = 1024;
        for s in [1, 4, 20, 23] {
            assert!(Central::for_evaluation(24, Some(s), p).is_some());
            let direct = f
                .enclose(s as usize, s as usize, true, p + 48, &tail, None)
                .unwrap();
            assert_eq!(
                f.checked_completed_l(s, p, Nearest).unwrap(),
                rounded(direct, p, Nearest).unwrap()[0]
            );
        }
        assert!(Central::for_evaluation(24, Some(12), p).is_none());
        assert!(Central::for_evaluation(24, None, 128).is_none());
        assert!(Central::for_evaluation(128, None, 4096).is_none());
    }

    #[test]
    fn cancellation_at_high_precision_falls_back_to_direct_moments() {
        // The ratio is accurate to 42 decimal digits, beyond the initial
        // 48 guard bits. Independent quadrature as in tests/cusp_l.rs at
        // 255 decimal digits supplies the tiny residual at s=12.
        let ratio: Rational = "11196.7554864080576826158114479791510376771"
            .parse()
            .unwrap();
        let residual: Rational = concat!(
            "-0.000000000000000000000000000000000000000000034032896643046084829228",
            "974403801591969289059458779676811484603581842532709112555497086312753",
            "915489866820578195749713739362966135627354317628810095651940497567188",
            "64821142247830898575055781481744",
        )
        .parse()
        .unwrap();
        let b = ModularFormBasis::new(24, 2).unwrap();
        let combination = b.compose(&[Rational::ZERO, Rational::ONE, -ratio]).unwrap();
        let f = b.cusp_form(&combination).unwrap();
        let p = 512;
        let plan = Central::for_evaluation(24, None, p).unwrap();
        let rows = f
            .enclose(1, 23, true, p + 48, &f.tail_bound().unwrap(), Some(&plan))
            .unwrap();
        assert!(rounded(rows, p, Nearest).is_none());
        let batch = f.checked_completed_critical_values(p, Nearest).unwrap();
        assert_eq!(batch[11], Float::from_rational(&residual, p, Nearest));
        assert_eq!(batch[11], f.checked_completed_l(12, p, Nearest).unwrap());
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore = "manual paired release timings including exact table construction"]
    fn measure_central_periods() {
        use std::{hint::black_box, time::Instant, vec::Vec};
        for (k, j, p, s, completed) in [
            (12, 1, 512, None, true),
            (12, 1, 2048, Some(2), true),
            (24, 2, 1024, None, false),
            (24, 2, 2048, Some(1), true),
            (30, 2, 512, None, true),
            (36, 3, 1024, None, true),
            (42, 3, 2048, Some(5), true),
            (42, 3, 4096, None, true),
        ] {
            let b = ModularFormBasis::new(k, j).unwrap();
            let f = b.cusp_form(&b.forms()[j]).unwrap();
            let (lo, hi) = s.map_or((1, k as usize - 1), |i| (i as usize, i as usize));
            let trial = |central: bool| {
                let tail = f.tail_bound().unwrap();
                let plan = central.then(|| Central::for_evaluation(k, s, p).unwrap());
                let rows = f
                    .enclose(lo, hi, completed, p + 48, &tail, plan.as_ref())
                    .unwrap();
                rounded(rows, p, Nearest).unwrap()
            };
            assert_eq!(trial(false), trial(true));
            let mut samples = [Vec::with_capacity(9), Vec::with_capacity(9)];
            for i in 0..9 {
                for j in [i % 2, 1 - i % 2] {
                    let t = Instant::now();
                    black_box(trial(j == 1));
                    samples[j].push(t.elapsed());
                }
            }
            for times in &mut samples {
                times.sort_unstable();
            }
            let [a, b] = samples.map(|x| x[4]);
            std::println!("weight {k}, s={s:?}, {p} bits, direct {a:?}, central {b:?}");
        }
    }
}
