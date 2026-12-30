//! Single coefficients beyond the local expansion limit.
#![cfg(feature = "lfunctions")]

use puremp::{Error, Int, Result, lfunctions::EulerFactor};

fn factor(c: &[i32]) -> EulerFactor {
    EulerFactor::new(c.iter().copied().map(Int::from).collect()).unwrap()
}

#[test]
fn isolated_terms_match_tables() -> Result<()> {
    for d in [0, 1, 2, 3, 5, 8, 29, 32, 63, 64, 65, 94] {
        let mut c = vec![Int::ONE];
        c.extend((1..=d).map(|i| Int::from((i * i + 3 * i + 1) % 7) - 3));
        if d != 0 {
            c[d] = Int::from(-3);
        }
        let f = EulerFactor::new(c)?;
        let coefficients = f.coefficients(513)?;
        let powers = f.power_sums(513)?;
        for j in [
            0, 1, 2, 5, 24, 25, 63, 64, 127, 128, 255, 256, 437, 512, 513,
        ] {
            assert_eq!(f.coefficient(j as u64)?, coefficients[j], "d={d}, j={j}");
            assert_eq!(f.power_sum(j as u64)?, powers[j], "d={d}, j={j}");
        }
    }
    Ok(())
}

#[test]
fn fibonacci_and_lucas() -> Result<()> {
    let f = factor(&[1, -1, -1]);
    for j in [1, 25, 1023, 1024, 32769, 100_000] {
        assert_eq!(f.coefficient(j)?, Int::fibonacci(j + 1));
        assert_eq!(f.power_sum(j)?, Int::lucas(j));
    }
    assert_eq!(f.coefficient(u64::MAX), Err(Error::ResourceLimit));
    assert_eq!(f.power_sum(u64::MAX), Err(Error::ResourceLimit));
    assert_eq!(
        factor(&[1, -2]).coefficient(u64::MAX),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

#[test]
fn quadratic_base_change_and_schur_rows() -> Result<()> {
    let f = factor(&[1, -2, 1]);
    assert_eq!(f.base_change(usize::MAX)?, f);
    assert_eq!(f.schur_trace(&[usize::MAX])?, Int::from(usize::MAX) + 1);
    for a in -3..=3 {
        for b in [-2, -1, 1, 2, 5] {
            let f = factor(&[1, a, b]);
            let sums = f.power_sums(1023)?;
            let coeffs = f.coefficients(1023)?;
            for j in [25, 26, 127, 256, 789, 1023] {
                assert_eq!(f.coefficient(j as u64)?, coeffs[j]);
                assert_eq!(f.schur_trace(&[j])?, coeffs[j]);
                assert_eq!(f.power_sum(j as u64)?, sums[j]);
                let g = f.base_change(j)?;
                assert_eq!(
                    g.polynomial().coeffs(),
                    &[Int::ONE, -&sums[j], Int::from(b).pow(j as u64)]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_and_dilated() -> Result<()> {
    let f = factor(&[1, -2, 1]).substitute_power(101)?;
    let j = u64::MAX / 101;
    assert_eq!(f.coefficient(101 * j)?, Int::from(j) + 1);
    assert_eq!(f.power_sum(101 * j)?, Int::from(202));
    assert_eq!(f.coefficient(101 * j - 1)?, Int::ZERO);
    assert_eq!(f.power_sum(101 * j - 1)?, Int::ZERO);
    let roots = factor(&[1, 1]).substitute_power(4096)?;
    for n in [0u64, 1, 2, 999_999_999] {
        let sign = if n.is_multiple_of(2) {
            Int::ONE
        } else {
            -Int::ONE
        };
        assert_eq!(roots.coefficient(4096 * n)?, sign);
        assert_eq!(roots.power_sum(4096 * n)?, sign.mul_u64(4096));
        assert_eq!(roots.coefficient(4096 * n + 1)?, Int::ZERO);
    }
    Ok(())
}

#[test]
fn full_width_indices_and_multiplicity() -> Result<()> {
    let n = u64::MAX;
    for d in [1, 2, 3, 12, 68, 129] {
        let f = EulerFactor::from_parameters(&vec![-Int::ONE; d])?;
        // Coefficient of (1+X)^(-d), computed without overflowing n+d.
        let mut choose = Int::ONE;
        for i in 1..d {
            choose = choose
                .mul(&(Int::from(n) + Int::from(i)))
                .div_exact(&Int::from(i));
        }
        assert_eq!(f.coefficient(n)?, -choose);
        assert_eq!(f.power_sum(n)?, -Int::from(d));
        assert_eq!(f.power_sum(n - 1)?, Int::from(d));
    }
    let cyclotomic = factor(&[1, 1, 1]);
    for j in 0..3 {
        assert_eq!(
            cyclotomic.coefficient(n - j)?,
            Int::from([1, 0, -1][j as usize])
        );
        assert_eq!(
            cyclotomic.power_sum(n - j)?,
            Int::from([2, -1, -1][j as usize])
        );
    }
    Ok(())
}

#[test]
#[ignore = "paired release timings for isolated Euler coefficients"]
fn isolated_timings() -> Result<()> {
    use std::{hint::black_box, time::Instant};
    for (f, n) in [
        (factor(&[1, -2, 1]), 65536),
        (EulerFactor::ramanujan(2)?, 2048),
        (factor(&[1, -2, 3, -5]), 8192),
        (EulerFactor::from_parameters(&vec![Int::ONE; 32])?, 16384),
    ] {
        let trial = |fast| {
            if fast {
                f.coefficient(black_box(n as u64))
            } else {
                Ok(f.coefficients(black_box(n))?.pop().unwrap())
            }
        };
        assert_eq!(trial(false)?, trial(true)?);
        let mut samples = [Vec::with_capacity(9), Vec::with_capacity(9)];
        for i in 0..9 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                black_box(trial(j == 1)?);
                samples[j].push(start.elapsed());
            }
        }
        for times in &mut samples {
            times.sort_unstable();
        }
        let [old, new] = samples.map(|x| x[4]);
        println!("d={}, n={n}, table {old:?}, isolated {new:?}", f.degree());
    }
    Ok(())
}
