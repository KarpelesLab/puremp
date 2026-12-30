//! Exact Machin verification, including signed winding and work limits.
#![cfg(feature = "float")]

use puremp::{Error, Int, pi::verify_machin};

fn verify(ns: &[i64], coefficients: &[i64]) -> bool {
    let a: Vec<_> = coefficients.iter().copied().map(Int::from).collect();
    verify_machin(ns, &a).unwrap()
}

#[test]
fn classical_identities_and_signed_full_turns() {
    let cases: &[(&[i64], &[i64])] = &[
        (&[5, 239], &[1, -4, 1]),
        (&[2, 3], &[1, -1, -1]),
        (&[3, 7], &[1, -2, -1]),
        (&[18, 57, 239], &[1, -12, -8, 5]),
        (&[57, 239, 682, 12943], &[1, -44, -7, 12, -24]),
        (&[2, 3, 7], &[0, 1, -1, -1]),
    ];
    for &(ns, relation) in cases {
        for multiple in [-101, -1, 1, 8, 13] {
            let mut scaled: Vec<_> = relation.iter().map(|x| x * multiple).collect();
            assert!(verify(ns, &scaled), "{ns:?} {scaled:?}");
            for offset in [-32, -8, -4, -2, -1, 1, 2, 4, 8, 32] {
                scaled[0] += offset;
                assert!(!verify(ns, &scaled), "{ns:?} {scaled:?}");
                scaled[0] -= offset;
            }
            scaled[1] += 1;
            assert!(!verify(ns, &scaled));
        }
    }
    // The two arctangent terms sum to 2π. The extra eight quarters
    // must be present even though both products are positive real.
    assert!(!verify(&[2, 3], &[0, 8, 8]));
    assert!(verify(&[2, 3], &[-8, 8, 8]));
}

#[test]
fn pure_arctangent_identities_and_near_misses() {
    // atan(1/n) = atan(1/(n+1)) + atan(1/(n²+n+1)).
    for n in [2, 3, 5, 99, 65_537, 3_000_000_000] {
        let m = n * n + n + 1;
        assert!(verify(&[n, n + 1, m], &[0, 1, -1, -1]));
        assert!(!verify(&[n, n + 1, m + 1], &[0, 1, -1, -1]));
    }
    assert!(verify(&[i64::MAX, i64::MAX], &[0, 1234, -1234]));
    assert!(!verify(&[i64::MAX, i64::MAX - 1], &[0, 1, -1]));
    assert!(verify(&[], &[0]));
    assert!(verify(&[2, 3], &[0, 0, 0]));
    assert!(!verify(&[], &[-8]));
    assert!(!verify(&[], &[8]));
}

#[test]
fn domain_and_preflight() {
    let limit = Err(Error::ResourceLimit);
    for n in [i64::MIN, -2, -1, 0, 1] {
        assert_eq!(
            verify_machin(&[n], &[Int::ONE, Int::ZERO]),
            Err(Error::Domain)
        );
    }
    assert_eq!(verify_machin(&[], &[]), Err(Error::Domain));
    assert_eq!(verify_machin(&[2], &[Int::ONE]), Err(Error::Domain));
    assert_eq!(
        verify_machin(&[], &[Int::ZERO, Int::ZERO]),
        Err(Error::Domain)
    );
    assert!(verify(&vec![2; 4096], &vec![0; 4097]));
    assert_eq!(verify_machin(&vec![2; 4097], &vec![Int::ZERO; 4098]), limit);
    assert!(!verify(&[], &[1 << 20]));
    assert_eq!(verify_machin(&[], &[Int::from((1 << 20) + 1)]), limit);
    for huge in [
        Int::from(i64::MIN),
        Int::from(i64::MAX),
        Int::ONE.mul_2k(5000),
    ] {
        assert_eq!(verify_machin(&[2], &[Int::ONE, huge]), limit);
    }
    // The two large terms would cancel but are still charged before work.
    let a = Int::from(1 << 18);
    assert_eq!(verify_machin(&[2, 2], &[Int::ONE, a.neg(), a]), limit);
}

#[cfg(feature = "identify")]
#[test]
fn discovery_checks_the_original_integer_denominators() {
    use puremp::identify::{machin_like, verify_machin};
    for ns in [[5, 239], [2, 3], [9, 9]] {
        let relation = machin_like(&ns, 200).unwrap();
        assert_eq!(verify_machin(&ns, &relation), Ok(true));
    }
    // The two inputs round to the same value at 53 bits. A numerical
    // zero residual for their difference cannot certify an identity.
    assert!(machin_like(&[i64::MAX, i64::MAX - 1], 53).is_none());
    assert!(machin_like(&[5, 239], 0).is_none());
    assert!(machin_like(&vec![2; 4097], 200).is_none());
}
