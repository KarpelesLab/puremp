//! Independent references and rounding-boundary tests for symmetric losses.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Result, RoundingMode, RoundingMode::*};

type Value = fn(&[F], &[F], u64, RoundingMode) -> Result<F>;
type Both = fn(&[F], &[F], u64, RoundingMode) -> Result<(F, Vec<F>, Vec<F>)>;
const METRICS: [(Value, Both); 6] = [
    (
        F::checked_softmax_jensen_shannon_divergence,
        F::checked_softmax_jensen_shannon_divergence_with_gradients,
    ),
    (
        F::checked_softmax_squared_hellinger_distance,
        F::checked_softmax_squared_hellinger_distance_with_gradients,
    ),
    (
        F::checked_softmax_bhattacharyya_distance,
        F::checked_softmax_bhattacharyya_distance_with_gradients,
    ),
    (
        F::checked_softmax_bhattacharyya_coefficient,
        F::checked_softmax_bhattacharyya_coefficient_with_gradients,
    ),
    (
        F::checked_softmax_triangular_discrimination,
        F::checked_softmax_triangular_discrimination_with_gradients,
    ),
    (
        F::checked_softmax_total_variation_distance,
        F::checked_softmax_total_variation_distance_with_gradients,
    ),
];

fn f(x: f64) -> F {
    F::from_f64(x, 113, Nearest)
}

#[test]
fn binary_distributions_and_both_gradients() -> Result<()> {
    // Independent direct formulas at 90 decimal places in mpmath.
    let reference = [
        [
            "0.018305589797428358784943078878605424208654864469405055609427314905",
            "0.041658538144204949026191758881998837651215567184762547431575926823",
            "-0.030250537297424624916629067633988650473148415254800772205005794821",
        ],
        [
            "0.018508152336770983052140523318067637960021097007002714988976750219",
            "0.042457324075989240131994240563471548591629502499693354706221876236",
            "-0.031026234119644542035788762785158865326214730074734397747938338192",
        ],
        [
            "0.018681571297845255746878341605988931420407945288814356405067544416",
            "0.043257948781819390178028968417205986590548101707924048666844526788",
            "-0.031611300892119392226255981323074273830071727524031829594175144283",
        ],
        [
            "0.98149184766322901694785947668193236203997890299299728501102324978053",
            "-0.042457324075989240131994240563471548591629502499693354706221876236045",
            "0.031026234119644542035788762785158865326214730074734397747938338192262",
        ],
        [
            "0.07167662362464735960271910020293543477300270993933954752650405300147",
            "0.16066357122937969871681204301664653571567852717209124511466464436985",
            "-0.11523610766042851958065939667747883128411974290555553130677457598843",
        ],
        [
            "0.14973849934787756480856989948056052084123965846391175652203934214194",
            "0.19661193324148185253742473358590902562226728542731357757632683248683",
            "-0.10499358540350651734862418476042536122929668205769273867832786006115",
        ],
    ];
    let x = [f(0.), f(1.)];
    let y = [f(-2.), f(0.)];
    for ((loss, gradient), values) in METRICS.into_iter().zip(reference) {
        let [value, a, b] = values.map(|s| F::eval(s, 202, Nearest).unwrap());
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            let (z, dx, dy) = gradient(&x, &y, 113, m)?;
            assert_eq!(z, value.round(113, m));
            assert_eq!(z, loss(&x, &y, 113, m)?);
            assert_eq!(dx, [a.round(113, m), a.neg().round(113, m)]);
            assert_eq!(dy, [b.round(113, m), b.neg().round(113, m)]);
            assert_eq!(gradient(&y, &x, 113, m)?, (z, dy, dx));
        }
    }
    Ok(())
}

#[test]
fn invariance_and_validation() -> Result<()> {
    let x = [f(0.), f(1.), f(-2.)];
    let shifted = [f(100.), f(101.), f(98.)];
    let y = [f(-6.), f(1.), f(0.)];
    for (index, (loss, gradient)) in METRICS.into_iter().enumerate() {
        assert_eq!(loss(&[], &[], 53, Nearest), Err(Error::Domain));
        assert_eq!(gradient(&x, &[], 53, Nearest), Err(Error::Domain));
        assert_eq!(
            loss(&[f(0.)], &[f(f64::INFINITY)], 53, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(loss(&x, &y, 1 << 25, Nearest), Err(Error::ResourceLimit));
        assert_eq!(
            gradient(&x, &shifted, 53, TowardNegative)?,
            (
                f(if index == 3 { 1. } else { 0. }),
                vec![f(0.); 3],
                vec![f(0.); 3]
            )
        );
        assert_eq!(
            gradient(&x, &y, 80, TowardPositive)?,
            gradient(&shifted, &y, 80, TowardPositive)?
        );
    }
    Ok(())
}

#[test]
fn geometric_midpoint_has_exact_component_cancellation() -> Result<()> {
    // The midpoint logits are a permutation of x fixing class zero.
    let x = [f(0.), f(1.), f(2.)];
    let y = [f(0.), f(3.), f(0.)];
    for (_, gradient) in &METRICS[1..4] {
        let (_, dx, _) = gradient(&x, &y, 80, TowardPositive)?;
        assert_eq!(dx[0], f(0.));
        assert_ne!(dx[1], f(0.));
    }
    Ok(())
}

#[test]
fn nearly_disjoint_distributions() -> Result<()> {
    let x = [f(0.), f(-8000.)];
    let y = [f(-8000.), f(0.)];
    let p = 113;
    let (js, a, b) = METRICS[0].1(&x, &y, p, Nearest)?;
    assert_eq!(js, f(2.).checked_ln(p, Nearest)?);
    assert!(a[0] > f(0.) && a[1] < f(0.));
    assert_eq!(a[0], b[1]);
    let (h, _, _) = METRICS[1].1(&x, &y, p, TowardNegative)?;
    assert_eq!(h, f(1.).next_down());
    let (z, a, b) = METRICS[2].1(&x, &y, p, TowardNegative)?;
    assert!(z > f(3999.) && z < f(4000.));
    assert_eq!(a[0], f(0.25).next_down());
    assert_eq!(b[0], f(-0.25));
    let (overlap, dx, _) = METRICS[3].1(&x, &y, p, TowardNegative)?;
    assert!(overlap > f(0.) && overlap < f(1.).ldexp(-5000));
    assert!(dx[0] < f(0.));
    assert_eq!(
        METRICS[4].1(&x, &y, p, TowardNegative)?.0,
        f(2.).next_down()
    );
    assert_eq!(
        METRICS[5].1(&x, &y, p, TowardNegative)?.0,
        f(1.).next_down()
    );
    Ok(())
}

#[test]
fn nearly_uniform_binary_logits() -> Result<()> {
    let x = [f(0.), f(0.)];
    let y = [f(1.).ldexp(-6000), f(0.)];
    // All three leading terms are t²/32 with a negative quartic correction.
    for (_, gradient) in &METRICS[..3] {
        let (z, dx, dy) = gradient(&x, &y, 113, TowardNegative)?;
        assert_eq!(z, f(1.).ldexp(-12005).next_down());
        assert!(dx[0] < f(0.) && dy[0] > f(0.));
    }
    Ok(())
}

#[test]
fn total_variation_ties_and_saturation() -> Result<()> {
    // The two vectors share the first probability, so its subgradient
    // before the softmax Jacobian is exactly zero.
    let x = [f(1.), f(2.), f(0.)];
    let y = [f(4.), f(3.), f(5.)];
    let (_, dx, dy) = METRICS[5].1(&x, &y, 113, TowardPositive)?;
    let direction = [f(0.), f(0.5), f(-0.5)];
    assert_eq!(
        dx,
        F::checked_softmax_jvp(&x, &direction, 113, TowardPositive)?
    );
    assert_eq!(dy, [dx[0].clone(), dx[2].clone(), dx[1].clone()]);
    let x = [f(0.), f(0.)];
    let y = [f(1.).ldexp(-6000), f(0.)];
    assert_eq!(
        METRICS[3].0(&x, &y, 113, TowardNegative)?,
        f(1.).next_down()
    );
    assert_eq!(
        METRICS[5].0(&x, &y, 113, TowardNegative)?,
        f(1.).ldexp(-6002).next_down()
    );
    Ok(())
}

#[test]
fn total_variation_with_exponentially_small_correction() -> Result<()> {
    let x = [f(0.), f(-8000.), f(0.)];
    let y = [f(0.), f(-8000.), f(-8000.)];
    let (_, dx, _) = METRICS[5].1(&x, &y, 113, TowardNegative)?;
    assert_eq!(dx[2], f(0.25).next_down());
    Ok(())
}
