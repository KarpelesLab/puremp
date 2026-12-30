//! Link exact coefficients, special values and certified zero brackets.
//! Run with `cargo run --example lfunctions`.
use puremp::{
    Float, Int, Interval, Rational, Result,
    RoundingMode::{Nearest, TowardNegative, TowardPositive},
    lfunctions::{EulerProductPlan, LevelOneCuspForm, ModularFormBasis, QExpansion, QuadraticZeta},
};

const BITS: u64 = 128;

fn gaussian_ideals() -> Result<()> {
    let field = QuadraticZeta::new(-4)?;
    let plan = EulerProductPlan::new(256)?;
    let ideals = plan.expand(|p| field.euler_factor(p))?;
    assert_eq!(ideals, field.coefficients(256)?);
    assert_eq!(ideals.summatory(256)?, field.summatory(256)?);

    // Each nonzero ideal of Z[i] has four generators of the same norm.
    let squares = QExpansion::theta_series(2, 256)?;
    for n in 1..=256 {
        let count = ideals.coefficient(n).unwrap().mul_u64(4);
        assert_eq!(squares.coefficient(n as i32), Some(&Rational::from(count)));
    }
    println!(
        "Gaussian ideals of norm at most 256 = {}",
        ideals.summatory(256)?
    );

    // The number of ideals of norm n is the divisor sum of a
    // quadratic character. Its magnitude is at most d(n) ≤ n.
    let s = Float::from_int(&Int::from(8), BITS, Nearest);
    let finite = ideals.checked_partial_sum(&s, BITS, Nearest)?;
    let enclosure = ideals.enclose_sum(&s, &Rational::ONE, 1, BITS)?;
    let analytic = field.checked_zeta(&s, BITS, Nearest)?;
    assert!(enclosure.contains(&analytic));
    assert!(finite < analytic);
    assert!(enclosure.width() < Float::from_f64(2.0e-15, BITS, Nearest));
    println!("256-term sum at 8 ≈ {}", finite.to_decimal_string(20));
    println!("Dedekind zeta at 8 ≈ {}", analytic.to_decimal_string(20));
    Ok(())
}

fn cusp_forms() -> Result<()> {
    let delta = LevelOneCuspForm::discriminant();
    let basis = ModularFormBasis::new(12, 1)?;
    // The weight-12 cusp space is spanned by Δ. Its full local factor
    // therefore recovers the prime-power coefficients of Δ itself.
    let at_two = basis.cusp_euler_factor(2)?;
    let coefficients = at_two.coefficients(4)?;
    let expansion = delta.q_expansion(16)?;
    for (j, a) in coefficients.into_iter().enumerate() {
        assert_eq!(expansion.coefficient(1 << j), Some(&Rational::from(a)));
    }
    let trace = basis.cusp_hecke_trace(2)?;
    assert_eq!(trace, Int::from(-24));
    assert_eq!(
        delta.hecke(2)?.q_expansion(16)?,
        expansion.scale(&Rational::from(trace))?
    );
    let periods = delta.critical_periods()?;
    let ratio = periods.quotient(3, 1)?;
    assert_eq!(ratio, "691/1620".parse()?);
    println!("Λ(Δ, 3) / Λ(Δ, 1) = {ratio}");
    Ok(())
}

fn critical_line() -> Result<()> {
    // These two Gram points bracket a sign change of Hardy Z. Other
    // consecutive Gram points need not do so. The solver checks signs.
    let left = Float::checked_gram_point(-1, BITS, TowardNegative)?;
    let right = Float::checked_gram_point(0, BITS, TowardPositive)?;
    let tolerance = Float::from_int_exp(&Int::ONE, -100, BITS, Nearest);
    let zero = Interval::new(left, right, BITS).hardy_z_zero(&tolerance, 128)?;
    assert!(zero.unique);
    assert!(zero.enclosure.width() <= tolerance);
    assert!(zero.enclosure.checked_hardy_z()?.contains_zero());
    println!(
        "Certified simple zero at t ≈ {}",
        zero.enclosure.lower().to_decimal_string(25)
    );
    Ok(())
}

fn main() -> Result<()> {
    gaussian_ideals()?;
    cusp_forms()?;
    critical_line()
}
