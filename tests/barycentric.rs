//! Value and derivative checks for polynomial and rational interpolation.
#![cfg(feature = "numerics")]
use puremp::{BarycentricInterpolator as Fit, Error, Float, Rational, RoundingMode::Nearest};

fn f(n: i32) -> Float {
    Float::from_f64(n.into(), 144, Nearest)
}

#[test]
fn irregular_grid_matches_exact_rational_functions() {
    let x = [-3, -2, 0, 1, 5].map(f);
    let y = [7, -4, 3, 1, 2].map(f);
    let q = |s: &str| Float::from_rational(&s.parse::<Rational>().unwrap(), 112, Nearest);
    // Value and slope at -1/2, then the removable limit of the
    // derivative at zero. Obtained by combining the windows over Q.
    for (d, reference) in [
        ["19/147", "512716/64827", "91/30"],
        ["481/928", "89403/13456", "124/45"],
        ["2097/1648", "14717/3090", "1459/780"],
        ["5199/3584", "28867/6720", "2809/1680"],
        ["5199/3584", "28867/6720", "2809/1680"],
    ]
    .into_iter()
    .enumerate()
    {
        let r = Fit::floater_hormann(&x, &y, d, 112).unwrap();
        assert_eq!(r.nodes(), x);
        assert_eq!(r.degree(), d);
        assert_eq!(r.precision(), 112);
        assert_eq!(r.eval_many(&x).unwrap(), y);
        let t = f(-1).ldexp(-1);
        let [value, slope, limit] = reference.map(q);
        assert_eq!(r.eval(&t).unwrap(), value);
        assert_eq!(r.eval_with_derivative(&t).unwrap(), (value, slope));
        for t in [f(0), f(-1).ldexp(-2000), f(1).ldexp(-2000)] {
            assert_eq!(r.eval_with_derivative(&t).unwrap(), (f(3), limit.clone()));
        }
        if d == 4 {
            assert_eq!(r, Fit::polynomial(&x, &y, 112).unwrap());
        }
    }
}

#[test]
fn reproduction_with_widely_scaled_grids_and_sample_offsets() {
    for shift in [-50_000_000_000_000_000_i64, 0, 50_000_000_000_000_000] {
        let x: Vec<_> = (-96..=96).map(|i| f(i).ldexp(shift)).collect();
        let y: Vec<_> = (-96..=96).map(|i| f(3 * i + 1)).collect();
        let mut r = Fit::polynomial(&x, &y, 96).unwrap();
        let t = f(1).ldexp(shift - 1);
        assert_eq!(
            r.eval_with_derivative(&t).unwrap(),
            (f(5).ldexp(-1), f(3).ldexp(-shift))
        );
        // A change smaller than one output ulp still determines the slope.
        let offset = f(1).ldexp(120);
        let values: Vec<_> = y.iter().map(|v| &offset + v).collect();
        r.set_values(&values).unwrap();
        assert_eq!(
            r.eval_with_derivative(&t).unwrap(),
            (offset, f(3).ldexp(-shift))
        );
    }
}

#[test]
fn batch_reuses_storage_across_changes_of_nearest_node() {
    let x = [-3, -2, 0, 1, 5].map(f);
    let y = x.each_ref().map(|v| v * v * v);
    let pts: Vec<_> = (0..256).map(|i| f((i * 37 % 257) - 96).ldexp(-5)).collect();
    let expected: Vec<_> = pts.iter().map(|v| v * v * v).collect();
    for d in [3, 4] {
        let r = Fit::floater_hormann(&x, &y, d, 128).unwrap();
        let actual = r.eval_many(&pts).unwrap();
        assert_eq!(actual, expected);
        assert!(actual.iter().all(|v| v.precision() == 128));
        #[cfg(feature = "parallel")]
        assert_eq!(r.eval_many_parallel(&pts).unwrap(), expected);
        for t in &x {
            assert!((r.derivative(t).unwrap() - f(3) * t * t).abs() < f(1).ldexp(-126));
        }
    }
}

#[test]
fn validation_and_unchanged_fit_on_invalid_new_data() {
    let x = [0, 1].map(f);
    let y = [4, 7].map(f);
    let bad = [f(1), Float::nan(32)];
    for grid in [&x[1..], &[f(0), f(0)], &[f(1), f(0)], &bad] {
        assert_eq!(Fit::polynomial(grid, &y, 32), Err(Error::Domain));
    }
    assert_eq!(Fit::polynomial(&x, &bad, 32), Err(Error::Domain));
    assert_eq!(Fit::polynomial(&x, &y, 0), Err(Error::Domain));
    assert_eq!(Fit::floater_hormann(&x, &y, 2, 32), Err(Error::Domain));
    let mut fit = Fit::polynomial(&x, &y, 32).unwrap();
    assert_eq!(fit.set_values(&bad), Err(Error::Domain));
    assert_eq!(fit.set_values(&[]), Err(Error::Domain));
    assert_eq!(fit.eval_many(&x).unwrap(), y);
    assert!(fit.eval_many(&[]).unwrap().is_empty());
    for t in [f(-1), f(2), Float::nan(32)] {
        assert_eq!(fit.eval(&t), Err(Error::Domain));
        assert_eq!(fit.derivative(&t), Err(Error::Domain));
        assert_eq!(fit.eval_many(&[f(0), t]), Err(Error::Domain));
    }
}

#[test]
fn equally_spaced_weights_match_exact_window_products() {
    for n in 2..=14_i64 {
        let nodes: Vec<_> = (0..n).map(|i| f(3 * i as i32 - 2)).collect();
        let sample = |i: i64| (17 * i * i + 13) % 37 - 14;
        let values: Vec<_> = (0..n).map(|i| f(sample(i) as i32)).collect();
        for d in 0..n {
            // Evaluate at grid index 1/2. The common factors of 3
            // from the mesh spacing cancel in the quotient.
            let (mut num, mut den) = (Rational::ZERO, Rational::ZERO);
            for i in 0..n - d {
                for j in i..=i + d {
                    let product: i64 = (i..=i + d).filter(|&k| k != j).map(|k| j - k).product();
                    let sign = if i % 2 == 0 { 1_i64 } else { -1 };
                    let term = Rational::from(sign) / Rational::from(product * (1 - 2 * j));
                    num += &term * &Rational::from(sample(j));
                    den += term;
                }
            }
            let expected = Float::from_rational(&(num / den), 96, Nearest);
            let fit = Fit::floater_hormann(&nodes, &values, d as usize, 96).unwrap();
            assert_eq!(fit.eval(&f(-1).ldexp(-1)).unwrap(), expected, "n={n} d={d}");
        }
    }
}
