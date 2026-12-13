//! Multivariate arithmetic, polynomial division and Gröbner bases.
#![cfg(feature = "multivariate")]

use puremp::{
    Field, Int, ModInt,
    MonomialOrder::{self, *},
    MultiPoly, Rational, SparsePoly, groebner_basis,
};

fn xy() -> (
    MultiPoly<Rational>,
    MultiPoly<Rational>,
    MultiPoly<Rational>,
) {
    let x = MultiPoly::variable(2, 0, &Rational::ONE);
    let y = MultiPoly::variable(2, 1, &Rational::ONE);
    (x, y, MultiPoly::constant(2, Rational::ONE))
}

#[test]
fn evaluation_and_derivatives() {
    let f = MultiPoly::new(
        2,
        [
            ([3, 0], Int::ONE),
            ([0, 2], Int::from(7)),
            ([3, 0], Int::MINUS_ONE),
            ([2, 1], Int::from(-3)),
        ],
    );
    assert_eq!(f.nnz(), 2);
    let point = [Int::from(3), Int::from(2)];
    assert_eq!(f.eval(&point), Int::from(28 - 54));
    assert_eq!(f.derivative(0).eval(&point), Int::from(-36));
    assert_eq!(f.derivative(1).eval(&point), Int::ONE);
    assert_eq!(f.pow(3).eval(&point), f.eval(&point).pow(3));
    let t = SparsePoly::new([(0, Int::from(5)), (3, Int::ONE)]);
    let g = MultiPoly::from_univariate(&t, 2, 1);
    assert_eq!(g.to_univariate(1), Some(t));
    assert_eq!(g.to_univariate(0), None);
    assert_eq!(g.eval(&point), Int::from(13));
    assert_eq!(f.sub(&f).total_degree(), None);
}

#[test]
fn leading_orders() {
    let f = MultiPoly::new(
        3,
        [
            ([3, 0, 0], Int::ONE),
            ([2, 0, 2], Int::ONE),
            ([1, 3, 0], Int::ONE),
        ],
    );
    assert_eq!(f.leading_term(Lex).unwrap().0, [3, 0, 0]);
    assert_eq!(f.leading_term(GrLex).unwrap().0, [2, 0, 2]);
    assert_eq!(f.leading_term(GrevLex).unwrap().0, [1, 3, 0]);
    let big = MultiPoly::new(
        2,
        [([usize::MAX, 0], Int::ONE), ([usize::MAX - 1, 2], Int::ONE)],
    );
    assert_eq!(big.total_degree(), Some(usize::MAX as u128 + 1));
    assert_eq!(big.leading_term(GrevLex).unwrap().0, [usize::MAX - 1, 2]);
}

#[test]
fn division_and_normal_form() {
    let (x, y, one) = xy();
    let f = x.pow(2).mul(&y).add(&x.mul(&y.pow(2))).add(&y.pow(2));
    let divisors = [x.mul(&y).sub(&one), y.pow(2).sub(&one)];
    let (q, r) = f.div_rem(&divisors, Lex);
    assert_eq!(q, [x.add(&y), one.clone()]);
    assert_eq!(r, x.add(&y).add(&one));
    assert_eq!(r, f.normal_form(&divisors, Lex));
    for order in [Lex, GrLex, GrevLex] {
        let (q, r) = f.div_rem(&divisors, order);
        assert_eq!(
            q[0].mul(&divisors[0]).add(&q[1].mul(&divisors[1])).add(&r),
            f
        );
        assert_eq!(r.normal_form(&divisors, order), r);
    }
}

fn check_basis<T: Field + core::fmt::Debug>(input: &[MultiPoly<T>], order: MonomialOrder) {
    let g = groebner_basis(input, order);
    for p in input {
        assert!(p.normal_form(&g, order).is_zero());
    }
    for (i, p) in g.iter().enumerate() {
        let (_, c) = p.leading_term(order).unwrap();
        assert_eq!(c, &c.one());
        for (j, q) in g.iter().enumerate() {
            if i == j {
                continue;
            }
            // Reduced basis and Buchberger's criterion.
            assert_eq!(&p.normal_form(core::slice::from_ref(q), order), p);
            assert!(p.s_polynomial(q, order).normal_form(&g, order).is_zero());
        }
    }
    let mut reverse = input.to_vec();
    reverse.reverse();
    assert_eq!(groebner_basis(&reverse, order), g);
    assert_eq!(groebner_basis(&g, order), g);
}

#[test]
fn lex_elimination_and_reduced_bases() {
    let (x, y, one) = xy();
    // xy - 1 = 0 and y² - x = 0 lead to y³ - 1 = 0.
    let input = [x.mul(&y).sub(&one), y.pow(2).sub(&x)];
    let g = groebner_basis(&input, Lex);
    assert_eq!(g, [x.sub(&y.pow(2)), y.pow(3).sub(&one)]);
    assert!(!y.sub(&one).normal_form(&g, Lex).is_zero());
    for order in [Lex, GrLex, GrevLex] {
        check_basis(&input, order);
        check_basis(&[x.pow(2).sub(&y), x.mul(&y).sub(&one)], order);
    }
}

#[test]
fn finite_field_and_trivial_ideals() {
    let a = ModInt::new(Int::ONE, Int::from(5));
    let x = MultiPoly::variable(2, 0, &a);
    let y = MultiPoly::variable(2, 1, &a);
    let one = MultiPoly::constant(2, a);
    let zero = MultiPoly::zero(2);
    assert!(groebner_basis::<ModInt>(&[], Lex).is_empty());
    assert!(groebner_basis(&[zero.clone(), zero.clone()], Lex).is_empty());
    assert!(x.pow(5).derivative(0).is_zero());
    assert_eq!(
        groebner_basis(&[x.clone(), x.clone(), zero], Lex),
        core::slice::from_ref(&x)
    );
    assert_eq!(
        groebner_basis(&[x.clone(), x.add(&one)], Lex),
        core::slice::from_ref(&one)
    );
    for order in [Lex, GrLex, GrevLex] {
        check_basis(
            &[x.pow(2).add(&y.pow(2)).sub(&one), x.mul(&y).sub(&one)],
            order,
        );
    }
}

#[test]
#[should_panic(expected = "exponent count mismatch")]
fn bad_exponents() {
    MultiPoly::new(2, [([3], Int::ONE)]);
}

#[test]
#[should_panic(expected = "division by zero")]
fn zero_divisor() {
    let (x, _, _) = xy();
    x.div_rem(&[MultiPoly::zero(2)], Lex);
}
