//! Interchange with packed and byte-per-element tensors.
#![cfg(all(feature = "float", feature = "matrix"))]
use puremp::{
    Error,
    FloatFormat::{self, *},
    MxMatrix,
    MxPacking::{Bytes, Packed},
    Result,
};

fn codes(f: FloatFormat, n: usize) -> Vec<u8> {
    let sign = 1 << (f.bit_width() - 1);
    let span = f.max_finite_bits() as usize + 1;
    (0..n)
        .map(|j| ((37 * j % span) | (sign * (j % 2))) as u8)
        .collect()
}

#[test]
fn planes_and_blocks_agree() -> Result<()> {
    for f in [E2M1, E2M3, E3M2, E4M3Fn, E5M2] {
        let c = codes(f, 384);
        let s = [0, 1, 254, 126, 127, 128, 0, 17, 77, 125, 129, 234];
        let m = MxMatrix::from_planes(f, 4, 96, Bytes, &c, &s)?;
        assert_eq!(m.to_planes(Bytes), (c, s.to_vec()));
        let (packed, scales) = m.to_planes(Packed);
        assert_eq!(scales, s);
        let expected: Vec<_> = m
            .to_bytes()
            .chunks_exact(1 + 4 * f.bit_width() as usize)
            .flat_map(|b| b[1..].iter().copied())
            .collect();
        assert_eq!(packed, expected);
        assert_eq!(MxMatrix::from_planes(f, 4, 96, Packed, &packed, &s)?, m);
        for layout in [Bytes, Packed] {
            let (e, s) = m.to_planes(layout);
            let mut data = vec![77; e.len() + 1];
            assert_eq!(m.write_elements(layout, &mut data), Err(Error::Domain));
            assert_eq!(m.write_scales(&mut data), Err(Error::Domain));
            assert!(data.iter().all(|&b| b == 77));
            assert_eq!(
                MxMatrix::from_planes(f, 4, 96, layout, &e[1..], &s),
                Err(Error::Domain)
            );
            assert_eq!(
                MxMatrix::from_planes(f, 4, 96, layout, &e, &s[1..]),
                Err(Error::Domain)
            );
            let empty = MxMatrix::from_planes(f, 0, 96, layout, &[], &[])?;
            assert_eq!(empty.to_planes(layout), (vec![], vec![]));
        }
    }
    Ok(())
}

#[test]
fn bad_planes() {
    for (f, x) in [
        (E2M1, 16),
        (E3M2, 64),
        (E2M3, 128),
        (E4M3Fn, 127),
        (E5M2, 252),
    ] {
        assert_eq!(
            MxMatrix::from_planes(f, 1, 32, Bytes, &[x; 32], &[0]),
            Err(Error::Domain)
        );
        assert_eq!(
            MxMatrix::from_planes(f, 1, 32, Bytes, &[0; 32], &[255]),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        MxMatrix::from_planes(E4M3Fn, 1, 32, Packed, &[255; 32], &[1]),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::from_planes(Binary16, 0, 32, Packed, &[], &[]),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::from_planes(E2M1, usize::MAX, 32, Packed, &[], &[]),
        Err(Error::Overflow)
    );
}
