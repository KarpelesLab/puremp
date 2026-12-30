//! End-to-end checks of modular forms and their critical values at high weight.
#![cfg(feature = "lfunctions")]

use puremp::{
    Float, Int, Rational, Result,
    RoundingMode::Nearest,
    lfunctions::{HeckePeriodRelations, LevelOneCuspForm, ModularFormBasis, QExpansion},
};

// mpmath 1.4.1, 96 decimal digits. Integrate
// (512 η(i exp(t))^24)^j E_{k−12j}(i exp(t)) exp(s t) by Gauss–Legendre
// quadrature on [−4,−2,−1,0,1,2,4], then divide by 512^j. The power of
// two keeps the integrand near unit scale even in weight 512. Evaluate
// E₆ and E₈ = E₄² with Jacobi theta constants, with no use of reflection
// or the Fourier and Mellin recurrences.
fn check_integrals(k: u32, references: &[(u32, &str)]) -> Result<()> {
    let j = (k / 12) as usize;
    let basis = ModularFormBasis::new(k, j)?;
    let form = basis.cusp_form(&basis.forms()[j])?;
    let direct = form.checked_completed_critical_values(128, Nearest)?;
    let table = if k <= 128 {
        Some(HeckePeriodRelations::new(k)?)
    } else {
        None
    };
    for &(s, text) in references {
        let expected = Float::from_rational(&text.parse::<Rational>()?, 128, Nearest);
        assert_eq!(direct[s as usize - 1], expected, "weight {k}, s={s}");
        if let Some(t) = &table {
            let reference = t.reference_form(&form, s)?;
            assert_eq!(
                reference.checked_completed_l(2 - s % 2, 128, Nearest)?,
                expected
            );
        }
    }
    Ok(())
}

#[test]
fn highest_exact_period_weights_against_quadrature() -> Result<()> {
    check_integrals(
        126,
        &[
            (
                61,
                "-1.66801783598672509785216564747285911642367416420100612613297999048595989892955859433e-29",
            ),
            (
                62,
                "-8.18148725007572885755288205452779445316259255814839115138903942137265870287929189035e-30",
            ),
        ],
    )?;
    check_integrals(
        128,
        &[
            (
                63,
                "2.17230420527068913741916603829141644096069903605254985796103295269080419454635328322e-28",
            ),
            (
                64,
                "2.15622730787769937282024754479223280308939068142805468380047165251214229638162699211e-28",
            ),
        ],
    )
}

// The bracket of E₄ and E₆ has weight 10 + 2n. Reconstruct it from
// the first d coefficients, check the next d, then verify each of the
// first d coefficients of T₂ directly from its divisor formula.
fn bracket(k: u32) -> Result<LevelOneCuspForm> {
    let n = (k - 10) / 2;
    let d = (k / 12) as usize;
    let basis = ModularFormBasis::new(k, d)?;
    let e4 = QExpansion::eisenstein(4, 2 * d)?;
    let e6 = QExpansion::eisenstein(6, 2 * d)?;
    let h = e4.rankin_cohen(&e6, 4, 6, n)?;
    let form = basis.cusp_form(&h.truncate(d as i32)?)?;
    assert_eq!(form.q_expansion(2 * d)?, h);
    let n = u64::from(n);
    let leading = -Int::binomial(n + 3, n).mul_u64(504) - Int::binomial(n + 5, n).mul_u64(240);
    assert_eq!(h.coefficient(1), Some(&Rational::from(leading)));
    let image = form.hecke(2)?.q_expansion(d)?;
    let scale = Rational::from(Int::ONE.mul_2k(u64::from(k - 1)));
    for i in 1..=d as i32 {
        let mut expected = h.coefficient(2 * i).unwrap().clone();
        if i % 2 == 0 {
            expected.addmul(&scale, h.coefficient(i / 2).unwrap());
        }
        assert_eq!(image.coefficient(i), Some(&expected));
    }
    Ok(form)
}

#[test]
#[ignore = "release check at the maximum Fourier and exact period weights"]
fn brackets_hecke_and_critical_values_at_weight_limits() -> Result<()> {
    let f = bracket(128)?;
    let t = HeckePeriodRelations::new(128)?;
    for s in [63, 64] {
        let g = t.reference_form(&f, s)?;
        assert_eq!(
            g.checked_completed_l(2 - s % 2, 96, Nearest)?,
            f.checked_completed_l(s, 96, Nearest)?
        );
    }
    bracket(512)?;
    check_integrals(
        512,
        &[
            (
                1,
                "5.91390143506306916842853589014687578064718602706338028385449647340913601855643260909e-77",
            ),
            (
                255,
                "1.12189004403282028930981603209722320557069483762035457293120807742265429147429457326e-116",
            ),
            (
                256,
                "1.1201116510557096228576815676292611565107341108879552239893733166687415646250135336e-116",
            ),
        ],
    )
}
