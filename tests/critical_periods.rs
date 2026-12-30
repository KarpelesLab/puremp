//! Manin equations and exact critical ratios checked independently
//! against period-polynomial transformations and Mellin enclosures.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Matrix, Poly, Rational,
    RoundingMode::{TowardNegative, TowardPositive},
    lfunctions::{LevelOneCuspForm, ManinRelations, ModularFormBasis, QExpansion},
};

fn q(s: &str) -> Rational {
    s.parse().unwrap()
}

fn assert_kernel(matrix: &Matrix<Int>, kernel: &[Vec<Rational>]) {
    for v in kernel {
        assert_eq!(v.len(), matrix.cols());
        for row in 0..matrix.rows() {
            let mut sum = Rational::ZERO;
            for (col, x) in v.iter().enumerate() {
                sum.addmul(x, &Rational::from(matrix.get(row, col).clone()));
            }
            assert!(sum.is_zero());
        }
    }
    assert_eq!(Matrix::from_rows(kernel.to_vec()).rank(), kernel.len());
}

#[test]
fn manin_kernels_include_the_extra_odd_index_solution() {
    for k in (2..=48).step_by(2) {
        let equations = ManinRelations::new(k).unwrap();
        assert_eq!(equations.weight(), k);
        assert_eq!(equations.odd().cols(), k as usize / 2);
        assert_eq!(equations.even().cols(), k as usize / 2 - 1);
        let odd = equations.odd_kernel();
        let even = equations.even_kernel();
        // Independent dimension count using monomials in E₄ and E₆.
        let d = (0..=k / 6).filter(|b| (k - 6 * b) % 4 == 0).count();
        assert_eq!(odd.len(), d);
        assert_eq!(even.len(), d.saturating_sub(1));
        assert_kernel(equations.odd(), &odd);
        assert_kernel(equations.even(), &even);
    }
}

fn check_polynomial(poly: &Poly<Rational>, k: u32) {
    let w = k as i32 - 2;
    for x in 2..=w + 2 {
        let x = Rational::from(i64::from(x));
        let y = Rational::ONE.sub(&x);
        let reflected = poly.eval(&Rational::from(-1).div(&x)).mul(&x.pow(w));
        let triangle = poly
            .eval(&x.div(&y))
            .mul(&y.pow(w))
            .add(&poly.eval(&x.sub(&Rational::ONE)));
        assert_eq!(poly.eval(&x), -reflected);
        assert_eq!(poly.eval(&x), triangle);
    }
}

#[test]
fn discriminant_ratios_and_polynomials() {
    let periods = LevelOneCuspForm::discriminant().critical_periods().unwrap();
    assert_eq!(periods.weight(), 12);
    assert_eq!(periods.t2_eigenvalue(), &Int::from(-24));
    assert_eq!(
        periods.ratios(),
        [
            "1", "1", "691/1620", "25/48", "691/2520", "5/12", "691/2520", "25/48", "691/1620",
            "1", "1"
        ]
        .map(q)
    );
    assert_eq!(periods.quotient(3, 5), Ok(q("14/9")));
    assert_eq!(periods.quotient(4, 6), Ok(q("5/4")));
    assert_eq!(periods.scaled_l_quotient(4, 6), Ok(q("25")));
    assert_eq!(periods.scaled_l_quotient(6, 4), Ok(q("1/25")));
    assert_eq!(
        periods.even_polynomial().coeffs(),
        [
            "-1", "0", "691/36", "0", "-691/12", "0", "691/12", "0", "-691/36", "0", "1"
        ]
        .map(q)
    );
    assert_eq!(
        periods.odd_polynomial().coeffs(),
        [
            "0", "10", "0", "-125/2", "0", "105", "0", "-125/2", "0", "10"
        ]
        .map(q)
    );
    // Direct quadrature with mpmath at 96 decimal digits from tests/cusp_l.rs.
    let first = q(
        "0.005958964989578237853835564415810977324650617764375799140686972050076125225496911979755",
    );
    let third = q(
        "0.00254175605419664343024714506871937366131702276245906000383623313987814971038170751729",
    );
    let error = first.mul(periods.ratio(3).unwrap()).sub(&third).abs();
    assert!(error < Rational::new(Int::ONE, Int::pow10(85)));
}

fn enclosures(form: &LevelOneCuspForm) -> (Vec<Rational>, Vec<Rational>) {
    let evaluate = |mode| {
        form.checked_completed_critical_values(153, mode)
            .unwrap()
            .iter()
            .map(|x| x.to_rational().unwrap())
            .collect()
    };
    (evaluate(TowardNegative), evaluate(TowardPositive))
}

#[test]
fn eigenforms_checked_against_independent_mellin_enclosures() {
    for k in [12, 16, 18, 20, 22, 26] {
        let basis = ModularFormBasis::new(k, 8).unwrap();
        let f = basis.cusp_form(&basis.forms()[1]).unwrap();
        let p = f.critical_periods().unwrap();
        assert_eq!(
            p.t2_eigenvalue(),
            basis.forms()[1].coefficient(2).unwrap().numerator()
        );
        check_polynomial(&p.even_polynomial(), k);
        check_polynomial(&p.odd_polynomial(), k);
        let (lo, hi) = enclosures(&f);
        for (i, ratio) in p.ratios().iter().enumerate() {
            let a = lo[i % 2].mul(ratio);
            let b = hi[i % 2].mul(ratio);
            assert!((&a).min(&b) <= &hi[i]);
            assert!((&a).max(&b) >= &lo[i]);
        }
        let scaled = basis.forms()[1].scale(&q("-13/17")).unwrap();
        assert_eq!(
            basis
                .cusp_form(&scaled)
                .unwrap()
                .critical_periods()
                .unwrap(),
            p
        );
    }
}

#[test]
fn non_eigenforms_still_satisfy_the_manin_system() {
    let basis = ModularFormBasis::new(24, 8).unwrap();
    let m = ManinRelations::new(24).unwrap();
    for f in &basis.forms()[1..] {
        let form = basis.cusp_form(f).unwrap();
        assert_eq!(form.critical_periods(), Err(Error::Domain));
        let (lo, hi) = enclosures(&form);
        for (offset, a) in [(0, m.odd()), (1, m.even())] {
            for row in 0..a.rows() {
                let (mut min, mut max) = (Rational::ZERO, Rational::ZERO);
                for col in 0..a.cols() {
                    let i = offset + 2 * col;
                    let x = Rational::from(a.get(row, col).clone());
                    let (lower, upper) = if x.is_negative() {
                        (&hi[i], &lo[i])
                    } else {
                        (&lo[i], &hi[i])
                    };
                    min.addmul(&x, lower);
                    max.addmul(&x, upper);
                }
                assert!(min <= Rational::ZERO && Rational::ZERO <= max);
            }
        }
    }
}

#[test]
fn rejects_degenerate_forms_bounds_and_incompatible_periods() {
    for k in [0, 1, 3, 11] {
        assert_eq!(ManinRelations::new(k), Err(Error::Domain));
    }
    assert_eq!(ManinRelations::new(130), Err(Error::ResourceLimit));
    let b = ModularFormBasis::new(130, 10).unwrap();
    assert_eq!(
        b.cusp_form(&b.forms()[1]).unwrap().critical_periods(),
        Err(Error::ResourceLimit)
    );
    for k in [2, 4, 12, 14, 18] {
        let b = ModularFormBasis::new(k, 2).unwrap();
        let zero = QExpansion::new(0, vec![Rational::ZERO; 3]).unwrap();
        assert_eq!(
            b.cusp_form(&zero).unwrap().critical_periods(),
            Err(Error::Domain)
        );
    }
    let b = ModularFormBasis::new(18, 2).unwrap();
    let p = b
        .cusp_form(&b.forms()[1])
        .unwrap()
        .critical_periods()
        .unwrap();
    assert_eq!(p.ratio(9), Some(&Rational::ZERO));
    assert_eq!(p.quotient(9, 3), Ok(Rational::ZERO));
    assert_eq!(p.quotient(3, 9), Err(Error::Domain));
    assert_eq!(p.quotient(2, 3), Err(Error::Domain));
    for i in [0, 18, u32::MAX] {
        assert_eq!(p.ratio(i), None);
        assert_eq!(p.scaled_l_quotient(i, 1), Err(Error::Domain));
    }
}
