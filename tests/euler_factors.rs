//! Exact local polynomials, their transforms and multiplicative coefficients.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int, Matrix,
    lfunctions::{EulerFactor, dirichlet_coefficients},
};

fn ints(xs: &[i64]) -> Vec<Int> {
    xs.iter().copied().map(Int::from_i64).collect()
}

fn factor(xs: &[i64]) -> EulerFactor {
    EulerFactor::new(ints(xs)).unwrap()
}

fn parameters(xs: &[i64]) -> EulerFactor {
    EulerFactor::from_parameters(&ints(xs)).unwrap()
}

#[test]
fn constant_term_and_matrix_conventions() {
    assert_eq!(EulerFactor::new(vec![]), Err(Error::Domain));
    assert_eq!(EulerFactor::new(ints(&[0, 1])), Err(Error::Domain));
    assert_eq!(EulerFactor::new(ints(&[-1, 1])), Err(Error::Domain));
    assert_eq!(factor(&[1, 0, 0]), parameters(&[]));
    assert_eq!(parameters(&[0, -3, 0, 7]), factor(&[1, -4, -21]));
    assert_eq!(
        EulerFactor::from_matrix(&Matrix::new(1, 2, ints(&[1, 2]))),
        Err(Error::Domain)
    );
    for (n, entries, expected) in [
        (0, vec![], vec![1]),
        (1, vec![5], vec![1, -5]),
        (2, vec![0, -1, 1, 0], vec![1, 0, 1]),
        (2, vec![1, 2, 3, 4], vec![1, -5, -2]),
        (2, vec![1, 2, 2, 4], vec![1, -5]),
    ] {
        let a = Matrix::new(n, n, ints(&entries));
        let f = EulerFactor::from_matrix(&a).unwrap();
        assert_eq!(f, factor(&expected));
        assert_eq!(f.degree() + 1, expected.len());
    }
}

#[cfg(feature = "series")]
#[test]
fn local_recurrence_agrees_with_rational_series() {
    use puremp::{Rational, Taylor};

    for c in [
        vec![1],
        vec![1, 0, -1],
        vec![1, -2, 1],
        vec![1, 3, 2, -8, 0, 7],
    ] {
        let f = factor(&c);
        for order in [0, 1, 3, 32, 128] {
            let mut den: Vec<_> = c.iter().copied().map(Rational::from).collect();
            den.resize(order + 1, Rational::ZERO);
            let expected = Taylor::new(den).checked_recip().unwrap();
            let actual: Vec<_> = f
                .coefficients(order)
                .unwrap()
                .into_iter()
                .map(Rational::from)
                .collect();
            assert_eq!(expected.coefficients(), actual);
        }
    }
}

#[test]
fn power_sums_ignore_zero_parameters() {
    let f = parameters(&[0, -2, 3, 3]);
    for (j, x) in f.power_sums(160).unwrap().iter().enumerate() {
        let expected = Int::from(-2).pow(j as u64) + Int::from(3).pow(j as u64).mul_u64(2);
        assert_eq!(x, &expected);
    }
}

#[test]
fn tensor_and_powers_with_nonreal_parameters() {
    // Parameters i and -i, with repeated products in the tensor square.
    let f = factor(&[1, 0, 1]);
    assert_eq!(f.tensor(&f).unwrap(), factor(&[1, 0, -2, 0, 1]));
    assert_eq!(f.symmetric_power(2).unwrap(), factor(&[1, 1, -1, -1]));
    assert_eq!(f.exterior_power(2).unwrap(), factor(&[1, -1]));
    assert_eq!(f.symmetric_power(3).unwrap(), factor(&[1, 0, 2, 0, 1]));
    let g = factor(&[1, 2, 3, 4]);
    assert_eq!(g.exterior_power(2).unwrap(), factor(&[1, -3, 8, -16]));
    assert_eq!(g.exterior_power(3).unwrap(), factor(&[1, 4]));
    assert_eq!(f.tensor(&g).unwrap(), g.tensor(&f).unwrap());
    for x in [f, g, factor(&[1, 2, 8, 3, -9, 7])] {
        let sym = x.symmetric_power(2).unwrap();
        let alt = x.exterior_power(2).unwrap();
        assert_eq!(sym.direct_sum(&alt).unwrap(), x.tensor(&x).unwrap());
    }
}

fn enumerate(xs: &[i64], k: usize, exterior: bool) -> Vec<i64> {
    if k == 0 {
        return vec![1];
    }
    let mut products = Vec::new();
    for (i, a) in xs.iter().enumerate() {
        let tail = &xs[i + usize::from(exterior)..];
        for x in enumerate(tail, k - 1, exterior) {
            products.push(a * x);
        }
    }
    products
}

#[test]
fn exact_transforms_preserve_multiplicity() {
    for xs in [
        vec![],
        vec![-2],
        vec![3, 3],
        vec![-2, 0, 3, 3],
        vec![-1, 2, 3, 5],
    ] {
        let f = parameters(&xs);
        for k in 0..=5 {
            assert_eq!(
                f.symmetric_power(k).unwrap(),
                parameters(&enumerate(&xs, k, false))
            );
            assert_eq!(
                f.exterior_power(k).unwrap(),
                parameters(&enumerate(&xs, k, true))
            );
        }
        let ys = [-7, 1, 1];
        let pairs: Vec<_> = xs.iter().flat_map(|x| ys.map(|y| x * y)).collect();
        assert_eq!(f.tensor(&parameters(&ys)).unwrap(), parameters(&pairs));
    }
}

#[test]
fn multiplicative_coefficients_and_zeros() {
    let mut primes = vec![];
    let a = dirichlet_coefficients(1_000, |p| {
        primes.push(p);
        EulerFactor::from_parameters(&[Int::ONE, Int::from(p)])
    })
    .unwrap();
    assert_eq!(primes.len(), 168);
    assert!(primes.windows(2).all(|p| p[0] < p[1]));
    // ζ(s) ζ(s-1) has coefficients σ₁(n).
    for (i, value) in a.iter().enumerate() {
        let n = i + 1;
        let sum: usize = (1..=n).filter(|d| n % d == 0).sum();
        assert_eq!(value, &Int::from(sum));
    }
    // ζ(2s) has precisely the squares in its support.
    let squares = dirichlet_coefficients(256, |_| Ok(factor(&[1, 0, -1]))).unwrap();
    for (i, value) in squares.iter().enumerate() {
        let n = i + 1;
        assert_eq!(value, &Int::from(usize::from(n.isqrt().pow(2) == n)));
    }
    assert!(
        dirichlet_coefficients(0, |_| unreachable!())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        dirichlet_coefficients(1, |_| unreachable!()).unwrap(),
        ints(&[1])
    );
    let mut seen = vec![];
    let err = dirichlet_coefficients(100, |p| {
        seen.push(p);
        if p == 7 {
            Err(Error::NoConvergence)
        } else {
            Ok(factor(&[1]))
        }
    });
    assert_eq!(seen, [2, 3, 5, 7]);
    assert_eq!(err, Err(Error::NoConvergence));
}

#[test]
fn compact_inputs_cannot_request_unbounded_work() {
    let f = factor(&[1, 2, 3]);
    let limit = usize::MAX;
    assert_eq!(
        dirichlet_coefficients(limit, |_| unreachable!()),
        Err(Error::ResourceLimit)
    );
    assert_eq!(f.coefficients(limit), Err(Error::ResourceLimit));
    assert_eq!(f.power_sums(limit), Err(Error::ResourceLimit));
    assert_eq!(f.symmetric_power(limit), Err(Error::ResourceLimit));
    assert_eq!(f.exterior_power(limit).unwrap(), factor(&[1]));
    assert_eq!(
        parameters(&[2]).symmetric_power(limit),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        parameters(&[-1]).symmetric_power(limit).unwrap(),
        parameters(&[-1])
    );
    assert_eq!(
        EulerFactor::new(vec![Int::ONE; 4098]),
        Err(Error::ResourceLimit)
    );
    let g = EulerFactor::new(vec![Int::ONE; 66]).unwrap();
    assert_eq!(g.tensor(&g), Err(Error::ResourceLimit));
    assert_eq!(g.exterior_power(5), Err(Error::ResourceLimit));
    assert_eq!(g.symmetric_power(5), Err(Error::ResourceLimit));
}

#[cfg(feature = "numberfield")]
mod fields {
    use super::*;
    use puremp::{NumberField, Order, Poly, Rational};

    fn order(c: &[i64]) -> Order {
        NumberField::new(Poly::new(c.iter().copied().map(Rational::from).collect()))
            .unwrap()
            .maximal_order()
    }

    #[test]
    fn gaussian_ideals_and_sums_of_two_squares() {
        let o = order(&[1, 0, 1]);
        for (p, c) in [(2, vec![1, -1]), (3, vec![1, 0, -1]), (5, vec![1, -2, 1])] {
            assert_eq!(o.dedekind_zeta_factor(&Int::from(p)).unwrap(), factor(&c));
        }
        let a = o.dedekind_zeta_coefficients(1_000).unwrap();
        let mut expected = [0; 1000];
        // Each orbit of generators contains exactly one x+iy with x>0 and y>=0.
        for x in 1..=31 {
            for y in 0..=31 {
                let n = x * x + y * y;
                if n <= 1000 {
                    expected[n - 1] += 1;
                }
            }
        }
        assert_eq!(a, ints(&expected));
    }

    #[test]
    fn field_discriminant_and_cubic_splitting() {
        let o = order(&[-5, 0, 1]);
        assert_eq!(o.index(), Int::from(2));
        assert_eq!(
            o.dedekind_zeta_factor(&Int::from(2)).unwrap(),
            factor(&[1, 0, -1])
        );
        let cubic = order(&[-2, 0, 0, 1]);
        for (p, c) in [
            (2, vec![1, -1]),
            (3, vec![1, -1]),
            (5, vec![1, -1, -1, 1]),
            (7, vec![1, 0, 0, -1]),
            (31, vec![1, -3, 3, -1]),
        ] {
            assert_eq!(
                cubic.dedekind_zeta_factor(&Int::from(p)).unwrap(),
                factor(&c)
            );
        }
        for p in [-2, 0, 1, 4, 9] {
            assert_eq!(
                cubic.dedekind_zeta_factor(&Int::from(p)),
                Err(Error::Domain)
            );
        }
    }
}

fn linear_product(params: &[Int]) -> EulerFactor {
    let mut coefficients = vec![Int::ONE];
    for a in params.iter().filter(|x| !x.is_zero()) {
        coefficients.push(Int::ZERO);
        for j in (1..coefficients.len()).rev() {
            let (left, right) = coefficients.split_at_mut(j);
            right[0].submul(a, &left[j - 1]);
        }
    }
    EulerFactor::new(coefficients).unwrap()
}

#[test]
fn large_products_preserve_signed_multiplicities() {
    for a in [-2, 1, 11] {
        let v = vec![Int::from(a); 513];
        assert_eq!(EulerFactor::from_parameters(&v), Ok(linear_product(&v)));
    }
    for n in [0, 62, 63, 64, 65, 127, 128, 129, 257, 511] {
        let mut params: Vec<_> = (0..n).map(|i| Int::from((i % 12) - 6)).collect();
        let expected = linear_product(&params);
        assert_eq!(EulerFactor::from_parameters(&params), Ok(expected.clone()));
        params.reverse();
        params.resize(params.len() + 4097, Int::ZERO);
        assert_eq!(EulerFactor::from_parameters(&params), Ok(expected));
    }
}

#[test]
fn sparse_long_denominators() {
    let mut c = vec![Int::ZERO; 1025];
    c[0] = Int::ONE;
    c[1024] = Int::from(3);
    let f = EulerFactor::new(c).unwrap();
    let h = f.coefficients(4096).unwrap();
    let s = f.power_sums(4096).unwrap();
    for i in 0..=4096 {
        let v = if i % 1024 == 0 {
            Int::from(-3).pow(i as u64 / 1024)
        } else {
            Int::ZERO
        };
        assert_eq!(h[i], v);
        assert_eq!(s[i], v.mul_u64(1024));
    }
}

#[test]
#[ignore = "paired release timings for parameter products"]
fn parameter_timings() {
    use std::{hint::black_box, time::Instant};
    for n in [64, 256, 1024, 2048] {
        let params: Vec<_> = (0..n).map(|i| Int::from((i % 11) - 5)).collect();
        let product = |fast| {
            if fast {
                EulerFactor::from_parameters(black_box(&params)).unwrap()
            } else {
                linear_product(black_box(&params))
            }
        };
        assert_eq!(product(false), product(true));
        let mut pairs = [Vec::with_capacity(9), Vec::with_capacity(9)];
        for i in 0..9 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                black_box(product(j == 1));
                pairs[j].push(start.elapsed().as_secs_f64() * 1000.);
            }
        }
        for row in &mut pairs {
            row.sort_by(f64::total_cmp);
        }
        eprintln!(
            "n={n} linear {:.3} ms, balanced {:.3} ms",
            pairs[0][4], pairs[1][4]
        );
    }
}

#[test]
fn trace_reconstruction_and_base_change() {
    for f in [
        parameters(&[]),
        parameters(&[-5]),
        parameters(&[1, 1, -1, -3]),
        factor(&[1, 0, 1]),
        factor(&[1, -2, 5, 1, 0, 3]),
        factor(&[1, 0, 0, -4]),
    ] {
        let traces = f.power_sums(f.degree()).unwrap();
        assert_eq!(EulerFactor::from_power_sums(&traces), Ok(f.clone()));
        let all = f.power_sums(256).unwrap();
        for d in 1..=16 {
            let base = f.base_change(d).unwrap();
            let expected: Vec<_> = all.iter().step_by(d).take(17).cloned().collect();
            assert_eq!(base.power_sums(16).unwrap(), expected);
            let local = f.substitute_power(d).unwrap();
            let h = f.coefficients(16).unwrap();
            for (i, a) in local.coefficients(16 * d).unwrap().iter().enumerate() {
                assert_eq!(a, if i % d == 0 { &h[i / d] } else { &Int::ZERO });
            }
        }
        for k in [-7, -2, 0, 1, 8] {
            let g = f.scale_parameters(&Int::from(k)).unwrap();
            let h = f.coefficients(12).unwrap();
            for (i, x) in g.coefficients(12).unwrap().iter().enumerate() {
                assert_eq!(x, &h[i].mul(&Int::from(k).pow(i as u64)));
            }
        }
    }
    let v = vec![Int::from(-2); 81];
    let f = EulerFactor::from_parameters(&v).unwrap();
    assert_eq!(
        f.base_change(4),
        EulerFactor::from_parameters(&vec![Int::from(16); 81])
    );
    assert_eq!(parameters(&[1, -1]).base_change(2), Ok(parameters(&[1, 1])));
    assert_eq!(factor(&[1, 0, 1]).base_change(2), Ok(parameters(&[-1, -1])));
    let wide = Int::ONE.mul_2k(500);
    let g = parameters(&[3, -5]).scale_parameters(&wide).unwrap();
    assert_eq!(
        g,
        EulerFactor::from_parameters(&[wide.mul_u64(3), -wide.mul_u64(5)]).unwrap()
    );
}

#[test]
fn local_transform_domains() {
    for row in [&[][..], &[1], &[1, 0], &[2, 1, 0], &[3, 0, 0, 1], &[0, 1]] {
        assert_eq!(EulerFactor::from_power_sums(&ints(row)), Err(Error::Domain));
    }
    assert_eq!(
        EulerFactor::from_power_sums(&vec![Int::ZERO; 4098]),
        Err(Error::ResourceLimit)
    );
    let f = factor(&[1, 0, -1]);
    assert_eq!(f.base_change(0), Err(Error::Domain));
    assert_eq!(f.substitute_power(0), Err(Error::Domain));
    // Every odd power preserves both 1 and -1.
    assert_eq!(f.base_change(usize::MAX), Ok(f.clone()));
    assert_eq!(
        factor(&[1, -5, 6]).base_change(usize::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(f.substitute_power(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(f.substitute_power(2048).unwrap().degree(), 4096);
    assert_eq!(
        parameters(&[]).substitute_power(usize::MAX),
        Ok(parameters(&[]))
    );
}
