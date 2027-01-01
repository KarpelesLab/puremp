//! Arithmetic coefficients, independent of the optional interval feature.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Result,
    lfunctions::{DirichletCharacter, MangoldtSource, SpectralCoefficient::*, von_mangoldt},
};

#[test]
fn powers_and_nonsupport() -> Result<()> {
    assert_eq!(von_mangoldt(0), Err(Error::Domain));
    let c = DirichletCharacter::principal(12)?;
    let q = DirichletCharacter::quadratic(-4)?;
    for m in [1, 6, 12, 36, 216, 225, 35_u64.pow(10), u64::MAX] {
        let x = von_mangoldt(m)?;
        assert_eq!(x.index(), m);
        assert!(x.is_zero());
        assert_eq!((x.prime(), x.power(), x.phase()), (None, 0, Zero));
    }
    for p in [2_u64, 3, 5, 7, 97, 4294967291, u64::MAX - 58] {
        let mut m = p;
        let mut k = 1;
        loop {
            let x = von_mangoldt(m)?;
            assert_eq!(x.source(), MangoldtSource::Arithmetic);
            assert_eq!((x.prime(), x.power()), (Some(p), k));
            assert_eq!(
                x.phase(),
                RootOfUnity {
                    exponent: 0,
                    order: 1
                }
            );
            assert_eq!(c.von_mangoldt(m)?.is_zero(), p <= 3);
            let y = q.von_mangoldt(m)?;
            assert_eq!(
                y.phase(),
                match m % 4 {
                    1 => RootOfUnity {
                        exponent: 0,
                        order: 2
                    },
                    3 => RootOfUnity {
                        exponent: 1,
                        order: 2
                    },
                    _ => Zero,
                }
            );
            let Some(next) = m.checked_mul(p) else { break };
            k += 1;
            m = next;
        }
    }
    Ok(())
}
