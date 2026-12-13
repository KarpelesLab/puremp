//! Forward gradients, Jacobians, Hessians and directional derivatives.
#![cfg(all(feature = "matrix", feature = "rational"))]
use puremp::{
    Dual, Error, Rational as Q,
    dual::{gradient, hessian, hessian_vector_product, jacobian},
};

#[test]
fn exact_mixed_partials() {
    let x = [2, 3].map(Q::from);
    let (_, g) = gradient(|a| a[0].pow(2) / a[1].clone(), &x);
    let f = |a: &[Dual<Dual<Q>>]| a[0].pow(2) / a[1].clone();
    let out = hessian(f, &x).unwrap();
    assert_eq!(out.value, "4/3".parse().unwrap());
    assert_eq!(out.gradient, g);
    assert_eq!(
        out.hessian.as_slice(),
        ["2/3", "-4/9", "-4/9", "8/27"].map(|q| q.parse::<Q>().unwrap())
    );
    assert_eq!(
        hessian_vector_product(f, &x, &x).unwrap(),
        [Q::from(0), Q::from(0)]
    );
    assert_eq!(hessian_vector_product(f, &x, &[]), Err(Error::Domain));
}

#[test]
fn jacobians_and_shapes() {
    let x = [2, 3].map(Q::from);
    let (v, j) = jacobian(
        |a| vec![a[0].clone() * a[1].clone(), a[0].pow(3), a[1].pow(2)],
        &x,
    )
    .unwrap();
    assert_eq!(v, [6, 8, 9].map(Q::from));
    assert_eq!(j.as_slice(), [3, 2, 12, 0, 0, 6].map(Q::from));
    let (_, j) = jacobian(|_| vec![Dual::constant(Q::from(1))], &[]).unwrap();
    assert_eq!((j.rows(), j.cols()), (1, 0));
    let mut n = 0;
    assert_eq!(
        jacobian(
            |a| {
                n += 1;
                a[..n].to_vec()
            },
            &x
        ),
        Err(Error::Domain)
    );
    let out = hessian(|_| Dual::constant(Dual::constant(Q::from(2))), &[]).unwrap();
    assert!(out.gradient.is_empty());
    assert_eq!(out.value, Q::from(2));
}

#[cfg(feature = "series")]
#[test]
fn taylor_direction() {
    use puremp::dual::directional_derivatives;
    let x = [0, 0].map(Q::from);
    let v = [2, 3].map(Q::from);
    let out = directional_derivatives(|a| a[0].pow(2) * a[1].pow(3), &x, &v, 6).unwrap();
    assert_eq!(out, [0, 0, 0, 0, 0, 12960, 0].map(Q::from));
    assert_eq!(
        directional_derivatives(|a| a[0].pow(2), &v, &x, usize::MAX),
        Err(Error::Overflow)
    );
}

#[cfg(feature = "float")]
#[test]
fn second_order_chain_rule() {
    use puremp::{Float, RoundingMode::Nearest};
    let x = [0.5, 2.0].map(|x| Float::from_f64(x, 192, Nearest));
    let out = hessian(
        |a| a[0].ln().exp() * a[1].sqrt().pow(2) + a[0].cos().pow(2) + a[0].sin().pow(2),
        &x,
    )
    .unwrap();
    for (a, b) in out.hessian.as_slice().iter().zip([0., 1., 1., 0.]) {
        assert!((a.to_f64() - b).abs() < 1e-45);
    }
    assert_eq!(
        out.gradient.iter().map(Float::to_f64).collect::<Vec<_>>(),
        [2., 0.5]
    );
}
