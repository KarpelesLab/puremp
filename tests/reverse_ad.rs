//! Reverse-mode tape, weighted outputs and gradients.
#![cfg(feature = "rational")]

use puremp::{
    Dual, Rational as R,
    dual::{ReverseTape, gradient, reverse_gradient},
};

#[test]
fn shared_nodes_and_division() {
    let x = [2, 3, 9].map(R::from);
    let mut calls = 0;
    let (value, grad) = reverse_gradient(
        |v| {
            calls += 1;
            let shared = v[0] * v[1];
            (shared * shared + shared) / v[1] - v[0].constant(R::from(5))
        },
        &x,
    );
    assert_eq!(calls, 1);
    assert_eq!(value, R::from(9));
    assert_eq!(grad, [13, 4, 0].map(R::from));
    let (_, grad) = reverse_gradient(|v| v[0].pow(0), &x);
    assert_eq!(grad, [R::ZERO; 3]);
}

#[test]
fn weighted_intermediates_and_duplicate_outputs() {
    let tape = ReverseTape::new();
    let x = tape.variable(R::from(2));
    let y = tape.variable(R::from(-3));
    let z = -x * y;
    let w = z.pow(3);
    let outputs = [(z, R::from(2)), (w, R::from(1)), (z, R::from(1))];
    assert_eq!(
        tape.pullback(&outputs, &[x, y, z, w]),
        [333, -222, 111, 1].map(R::from)
    );
    assert_eq!(tape.pullback(&[], &[x, y]), [R::ZERO; 2]);
    assert_eq!(w.gradient(&[x, x]), [R::from(324), R::from(324)]);
    assert_eq!(x.gradient(&[x, y]), [R::ONE, R::ZERO]);
}

#[test]
fn all_powers_and_nested_reverse_mode() {
    for n in 0..32 {
        let x = [R::from(-3)];
        assert_eq!(
            reverse_gradient(|v| v[0].pow(n), &x),
            gradient(|v| v[0].pow(n), &x)
        );
    }
    let x = [Dual::variable(R::from(3))];
    let (_, grad) = reverse_gradient(|v| v[0].pow(4), &x);
    assert_eq!(grad[0], Dual::new(R::from(108), R::from(108)));
}

#[test]
#[should_panic(expected = "different tapes")]
fn separate_tapes_cannot_mix() {
    let a = ReverseTape::new();
    let b = ReverseTape::new();
    let _ = a.variable(R::ONE) + b.variable(R::ONE);
}

#[cfg(feature = "float")]
#[test]
fn elementary_chain_rule_and_disconnected_singularities() {
    use puremp::{Float, RoundingMode::Nearest};
    let f = |v| Float::from_f64(v, 128, Nearest);
    let x = [f(0.25), f(2.)];
    let (value, g) = reverse_gradient(
        |v| {
            let _dead = (-v[1]).ln();
            v[0].sin() * v[1].ln() + v[0].cos() * v[1].sqrt() + v[0].tan().exp()
        },
        &x,
    );
    let (expect, d) = gradient(
        |v| v[0].sin() * v[1].ln() + v[0].cos() * v[1].sqrt() + v[0].tan().exp(),
        &x,
    );
    assert_eq!(value, expect);
    for (a, b) in g.iter().zip(d) {
        assert!((a - b).abs() < f(1e-35));
    }
}
