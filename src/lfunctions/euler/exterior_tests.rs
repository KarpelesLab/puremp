//! Compare complementary exterior powers with explicit subsets and
//! the generic Newton calculation at the original index.
use super::{Error, EulerFactor, Int, MAX_DEGREE, Result, Vec, vec};

#[test]
fn complementary_subsets_keep_signs_zeros_and_multiplicity() -> Result<()> {
    let params = [-2, 3, 3, 0, -1, 2, -5, -1, 1, 7].map(Int::from);
    for end in 3..=params.len() {
        let input = &params[..end];
        let f = EulerFactor::from_parameters(input)?;
        for k in f.degree() / 2 + 1..=f.degree() {
            let mut products = Vec::new();
            for mask in 0..1usize << end {
                if mask.count_ones() as usize == k {
                    let product = input
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| (mask >> i) & 1 != 0)
                        .map(|(_, x)| x)
                        .product();
                    products.push(product);
                }
            }
            let expected = EulerFactor::from_parameters(&products)?;
            assert_eq!(f.exterior_power(k)?, expected, "end={end}, k={k}");
        }
    }
    Ok(())
}

#[test]
fn complementary_coefficients_agree_with_newton() -> Result<()> {
    for n in 3..=9 {
        let mut c: Vec<_> = (0..n).map(|i| Int::from((i * 5 + 4) % 7) - 3).collect();
        c.push(Int::ZERO);
        for leading in [
            Int::ONE,
            -Int::ONE,
            Int::from(6),
            Int::from(-5),
            -Int::ONE.mul_2k(71) + 3,
        ] {
            c[n] = leading;
            let f = EulerFactor::new(c.clone())?;
            for k in n / 2 + 1..n {
                let expected = f.power(k, true)?;
                assert_eq!(f.exterior_power(k)?, expected, "n={n}, k={k}");
            }
        }
    }
    Ok(())
}

#[test]
fn complementary_limits_and_sparse_inputs() -> Result<()> {
    let n = MAX_DEGREE;
    let mut c = vec![Int::ONE; n + 1];
    c[n] = -Int::ONE;
    let f = EulerFactor::new(c.clone())?;
    assert_eq!(f.power(n - 1, true), Err(Error::ResourceLimit));
    let g = f.exterior_power(n - 1)?;
    assert_eq!(g.degree(), n);
    for (j, x) in g.polynomial().coeffs().iter().enumerate() {
        assert_eq!(x, &Int::from(if j > 0 && j % 2 == 0 { -1 } else { 1 }));
    }
    assert_eq!(f.exterior_power(n - 2), Err(Error::ResourceLimit));
    // The last coefficient alone would exceed the limb budget.
    c[n] = Int::ONE.mul_2k(1 << 17);
    assert_eq!(
        EulerFactor::new(c)?.exterior_power(n - 1),
        Err(Error::ResourceLimit)
    );

    // Here each coefficient on its own fits. The collection exceeds
    // the limb limit only in the dense case, for both scaling paths.
    let scale = Int::ONE.mul_2k(33);
    let mut c = vec![Int::ONE; n + 1];
    c[n] = scale.clone();
    let dense = EulerFactor::new(c.clone())?;
    assert_eq!(dense.exterior_power(n - 1), Err(Error::ResourceLimit));
    assert_eq!(dense.scale_parameters(&scale), Err(Error::ResourceLimit));
    c[1..n].fill(Int::ZERO);
    let sparse = EulerFactor::new(c.clone())?;
    c[n] = Int::ONE.mul_2k(33 * (n - 1) as u64);
    assert_eq!(sparse.exterior_power(n - 1)?, EulerFactor::new(c.clone())?);
    c[n] = Int::ONE.mul_2k(33 * (n + 1) as u64);
    assert_eq!(sparse.scale_parameters(&scale)?, EulerFactor::new(c)?);

    // Every 91st root of unity occurs in exactly 45 pair products and
    // in their inverses. The degree is 4095 but the old work bound fails.
    let mut c = vec![Int::ZERO; 92];
    c[0] = Int::ONE;
    c[91] = -Int::ONE;
    let f = EulerFactor::new(c)?;
    assert_eq!(f.power(89, true), Err(Error::ResourceLimit));
    let expected = EulerFactor::from_parameters(&vec![Int::ONE; 45])?.substitute_power(91)?;
    assert_eq!(f.exterior_power(89)?, expected);
    Ok(())
}

#[test]
#[ignore = "paired release timings for complementary exterior powers"]
fn exterior_timings() -> Result<()> {
    use std::{hint::black_box, time::Instant};
    for (n, k) in [
        (16, 15),
        (48, 47),
        (96, 95),
        (12, 10),
        (20, 18),
        (12, 9),
        (9, 5),
    ] {
        let c = (0..=n).map(|i| Int::from((i * 5 + 4) % 7) - 3).collect();
        let f = EulerFactor::new(c)?;
        assert_eq!(f.degree(), n);
        let trial = |fast| {
            if fast {
                black_box(&f).exterior_power(k)
            } else {
                black_box(&f).power(k, true)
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
        std::println!("n={n}, k={k}, Newton {old:?}, complement {new:?}");
    }
    Ok(())
}
