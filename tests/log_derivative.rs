//! Prime-power and global checks for formal logarithmic derivatives.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Int,
    lfunctions::{DirichletCharacter, DirichletSeries as Series, EulerFactor},
};

fn round_trip(f: &Series) -> Vec<Int> {
    let b = f.log_derivative_coefficients().unwrap();
    assert_eq!(&Series::from_log_derivative_coefficients(&b).unwrap(), f);
    b
}

#[test]
fn normalization_support_and_divisibility() {
    let unit = Series::unit(1).unwrap();
    assert_eq!(round_trip(&unit), [Int::ZERO]);
    for values in [vec![], vec![0], vec![-1], vec![1, 1, 1, 1, 1, 0]] {
        let f = Series::new(values.into_iter().map(Int::from).collect()).unwrap();
        assert_eq!(f.log_derivative_coefficients(), Err(Error::Domain));
    }
    for values in [
        vec![],
        vec![1],
        vec![0, 1, 1, 1, 1, -1],
        vec![0, -1, 0, 0],            // a(4) = 1/2
        vec![0, 1, 1, 1, 1, 0, 1, 2], // a(8) = 4/3
    ] {
        let b = values.into_iter().map(Int::from).collect::<Vec<_>>();
        assert_eq!(
            Series::from_log_derivative_coefficients(&b),
            Err(Error::Domain)
        );
    }
}

#[test]
fn local_traces_at_all_known_powers() {
    for n in [1, 2, 3, 4, 5, 15, 16, 17, 48, 49, 50, 127, 128, 129, 4096] {
        let f = Series::from_euler_product(n, |p| {
            let local = match p % 5 {
                0 => vec![1],
                1 => vec![1, -3],
                2 => vec![1, 2, -5, 4, 1],
                3 => vec![1, 0, 3],
                _ => vec![1, 1, 1, 1],
            };
            EulerFactor::new(local.into_iter().map(Int::from).collect())
        })
        .unwrap();
        let mut expected = vec![Int::ZERO; n];
        for (p, factor) in f.to_euler_product().unwrap() {
            let sums = factor.power_sums(n.ilog(p) as usize).unwrap();
            let mut q = 1;
            for x in sums.into_iter().skip(1) {
                q *= p;
                expected[q - 1] = x;
            }
        }
        assert_eq!(round_trip(&f), expected);
    }
}

#[test]
fn powers_twists_and_large_integer_traces() {
    let n = 500;
    let z = Series::zeta(n).unwrap();
    let mut powers = vec![Int::ZERO; n];
    for p in 2..=n {
        if (2..p).all(|d| p % d != 0) {
            let mut q = p;
            while q <= n {
                powers[q - 1] = Int::ONE;
                q *= p;
            }
        }
    }
    assert_eq!(round_trip(&z), powers);
    for k in [-31, -1, 0, 1, 47] {
        let b = round_trip(&z.pow(k).unwrap());
        for (x, y) in b.iter().zip(&powers) {
            assert_eq!(*x, y * Int::from(k));
        }
    }
    let chi = DirichletCharacter::quadratic(-4).unwrap();
    let sigma = Series::divisor_sigma(100, n).unwrap();
    let b = round_trip(&sigma);
    for (i, x) in b.iter().enumerate() {
        assert_eq!(*x, &powers[i] * (Int::ONE + Int::from(i + 1).pow(100)));
    }
    assert_eq!(
        round_trip(&sigma.twist(&chi).unwrap()),
        Series::new(b)
            .unwrap()
            .twist(&chi)
            .unwrap()
            .into_coefficients()
    );
}

// Trial division gives Ω(n), counting prime divisors with multiplicity.
fn omega(mut n: usize) -> u64 {
    let mut count = 0;
    let mut p = 2;
    while n > 1 {
        while n.is_multiple_of(p) {
            count += 1;
            n /= p;
        }
        p += 1;
    }
    count
}

#[test]
fn global_convolution_identities() {
    let n = 512;
    let f = Series::ramanujan_tau(n).unwrap();
    let g = Series::divisor_sigma(11, n).unwrap();
    let h = f.convolve(&g).unwrap();
    let b = round_trip(&h);
    for ((x, y), z) in round_trip(&f).into_iter().zip(round_trip(&g)).zip(&b) {
        assert_eq!(x + y, *z);
    }
    let derivative = h.convolve(&Series::new(b).unwrap()).unwrap();
    for (i, a) in h.coefficients().iter().enumerate() {
        assert_eq!(
            derivative.coefficient(i + 1),
            Some(&a.mul_u64(omega(i + 1)))
        );
    }
}

#[test]
#[ignore = "manual check of maximum supported order"]
fn order_limit() {
    let n = 1 << 20;
    let mut b = round_trip(&Series::zeta(n).unwrap());
    assert_eq!(b[n - 1], Int::ONE);
    b.push(Int::ZERO);
    assert_eq!(
        Series::from_log_derivative_coefficients(&b),
        Err(Error::ResourceLimit)
    );
}
