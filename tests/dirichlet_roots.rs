//! Normalized roots and rational powers of finite Dirichlet series.
#![cfg(feature = "lfunctions")]

use puremp::{Error, Int, lfunctions::DirichletSeries as Series};

fn values(a: &[i64]) -> Series {
    Series::new(a.iter().copied().map(Int::from).collect()).unwrap()
}

// Independent product over divisor pairs, with no prime-power formulas
// and no use of the logarithmic derivative recurrence.
fn product(a: &Series, b: &Series) -> Series {
    let n = a.through();
    let mut c = vec![Int::ZERO; n];
    for i in 1..=n {
        let x = a.coefficient(i).unwrap();
        if x.is_zero() {
            continue;
        }
        for j in 1..=n / i {
            c[i * j - 1].addmul(x, b.coefficient(j).unwrap());
        }
    }
    Series::new(c).unwrap()
}

fn repeated(a: &Series, k: u64) -> Series {
    (1..k).fold(a.clone(), |b, _| product(&b, a))
}

fn fixture(n: usize, bits: u64) -> Series {
    let mut c: Vec<_> = (1..=n)
        .map(|i| {
            let v = Int::from(((i * 7 + 3) % 19) as i32 - 9);
            v.mul_2k(bits * (i % 3) as u64)
        })
        .collect();
    c[0] = Int::ONE;
    Series::new(c).unwrap()
}

#[test]
fn finite_prefix_and_normalization() {
    for a in [
        values(&[]),
        values(&[0]),
        values(&[-1, 2, 3]),
        values(&[2, 0]),
    ] {
        assert_eq!(a.root(1), Err(Error::Domain));
        assert_eq!(a.root(3), Err(Error::Domain));
        assert_eq!(a.pow_ratio(0, 3), Err(Error::Domain));
    }
    let a = values(&[1, 2, 0, 0]);
    assert_eq!(a.root(0), Err(Error::Domain));
    assert_eq!(a.pow_ratio(0, 0), Err(Error::Domain));
    assert_eq!(a.pow_ratio(1, 0), Err(Error::Domain));
    assert_eq!(a.root(1), Ok(a.clone()));
    assert_eq!(a.root(2), Err(Error::Domain));
    assert_eq!(a.pow_ratio(-3, 2), Err(Error::Domain));
    assert_eq!(a.truncate(3).unwrap().root(2), Ok(values(&[1, 1, 0])));
    assert_eq!(values(&[1, 2, 0, 1]).root(2), Ok(values(&[1, 1, 0, 0])));
    assert_eq!(a.pow_ratio(0, u64::MAX), Series::unit(4));
    assert_eq!(a.pow_ratio(6, 3), a.pow(2));
    assert_eq!(a.pow_ratio(i64::MIN, 1 << 63), a.inverse());
    for n in [1, 32, 65, 1024] {
        let unit = Series::unit(n).unwrap();
        assert_eq!(unit.root(u64::MAX), Ok(unit));
    }
}

#[test]
fn recover_explicit_powers_and_reject_late_corruption() {
    for a in [
        fixture(17, 0),
        fixture(512, 0),
        fixture(129, 75),
        Series::divisor_sigma(17, 512).unwrap(),
    ] {
        let n = a.through();
        let square = product(&a, &a);
        let cube = product(&a, &square);
        for k in [2, 3, 5, 8] {
            let power = repeated(&a, k);
            assert_eq!(power.root(k), Ok(a.clone()));
            assert_eq!(power.pow_ratio(6, 2 * k), Ok(cube.clone()));
            let negative = power.pow_ratio(-2, k).unwrap();
            assert_eq!(product(&negative, &square), Series::unit(n).unwrap());
            let mut invalid = power.into_coefficients();
            invalid[n - 1] += &Int::ONE;
            assert_eq!(Series::new(invalid).unwrap().root(k), Err(Error::Domain));
        }
    }
}

// (1 + 2·2^−s)^e (1 − 3^−s)^e. This gives independent local
// coefficients for exponents too large for repeated multiplication.
fn two_primes(e: &Int, n: usize) -> Series {
    let mut c = vec![Int::ZERO; n];
    for i in 0..=n.ilog2() {
        let first = Int::binomial_int(e, u64::from(i)).mul_2k(u64::from(i));
        for j in 0..=(n >> i).ilog(3) {
            let x = first.mul(&Int::binomial_int(e, u64::from(j)));
            c[(3usize.pow(j) << i) - 1] = if j % 2 == 0 { x } else { -x };
        }
    }
    Series::new(c).unwrap()
}

#[test]
fn extreme_degrees_and_exact_local_divisions() {
    for n in [8, 256] {
        for q in [1 << 63, u64::MAX] {
            let a = two_primes(&Int::from(q), n);
            assert_eq!(a.root(q), Ok(two_primes(&Int::ONE, n)));
            for p in [i64::MIN, -3, 2, i64::MAX] {
                assert_eq!(a.pow_ratio(p, q), Ok(two_primes(&Int::from(p), n)));
            }
            let mut bad = a.into_coefficients();
            bad[n - 1] -= &Int::ONE;
            let bad = Series::new(bad).unwrap();
            assert!(bad.is_multiplicative());
            assert_eq!(bad.root(q), Err(Error::Domain));
        }
    }
}

// Independent finite binomial expansion. All powers past floor(log₂ N)
// vanish. Clear denominators by q^m m! before summing the integer rows.
fn expansion(a: &Series, p: i64, q: u64) -> Option<Series> {
    let n = a.through();
    let m = u64::from(n.ilog2());
    let den = Int::from(q).pow(m).mul(&Int::factorial(m));
    let mut result = vec![Int::ZERO; n];
    result[0] = den.clone();
    let mut v = a.clone().into_coefficients();
    v[0] = Int::ZERO;
    let v = Series::new(v).unwrap();
    let mut term = v.clone();
    let mut weight = den.clone();
    for j in 1..=m {
        let factor = Int::from(p).sub(&Int::from(q).mul_u64(j - 1));
        weight = weight.mul(&factor).div_exact(&Int::from(q).mul_u64(j));
        for (sum, x) in result.iter_mut().zip(term.coefficients()) {
            if !x.is_zero() {
                sum.addmul(&weight, x);
            }
        }
        if j < m {
            term = product(&term, &v);
        }
    }
    for x in &mut result {
        let (y, r) = x.div_rem_trunc(&den);
        if !r.is_zero() {
            return None;
        }
        *x = y;
    }
    Some(Series::new(result).unwrap())
}

#[test]
fn integrality_agrees_with_binomial_expansion() {
    for a in -3..=3 {
        for b in -3..=3 {
            for c in -3..=3 {
                let v = values(&[1, a, b, c]);
                for (p, q) in [(1, 2), (-1, 2), (6, 4), (-2, 3), (0, 5)] {
                    let want = expansion(&v, p, q).ok_or(Error::Domain);
                    assert_eq!(v.pow_ratio(p, q), want, "a={a}, b={b}, c={c}, p={p}, q={q}");
                }
            }
        }
    }
}

#[test]
#[ignore = "exercise the full 32 MiB coefficient budget"]
fn oversized_integral_root() {
    // p² > N makes X = p^(-s) square to zero. The exact root of
    // ζ² + 2 A X is ζ + A X μ, with at least 129 large coefficients.
    let mut c = Series::divisor_sigma(0, 65536).unwrap().into_coefficients();
    c[257 - 1] += Int::ONE.mul_2k((1 << 21) + 1);
    assert_eq!(Series::new(c).unwrap().root(2), Err(Error::ResourceLimit));
}

#[test]
#[ignore = "compare exact roots with the finite binomial expansion"]
fn root_timings() {
    use std::{
        hint::black_box,
        time::{Duration, Instant},
    };
    let n = 8192;
    for (name, b) in [
        ("dense", fixture(n, 0)),
        ("wide", fixture(n, 48)),
        ("multiplicative", Series::divisor_sigma(11, n).unwrap()),
    ] {
        let a = repeated(&b, 3);
        let reference = || expansion(&a, 1, 3).unwrap();
        let selected = || a.root(3).unwrap();
        assert_eq!(reference(), b);
        assert_eq!(selected(), b);
        let time = |f: &dyn Fn() -> Series| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        };
        let mut old = [Duration::ZERO; 7];
        let mut new = old;
        for i in 0..old.len() {
            if i % 2 == 0 {
                old[i] = time(&reference);
                new[i] = time(&selected);
            } else {
                new[i] = time(&selected);
                old[i] = time(&reference);
            }
        }
        old.sort_unstable();
        new.sort_unstable();
        println!("{name} N={n} expansion {:?}, root {:?}", old[3], new[3]);
    }
}
