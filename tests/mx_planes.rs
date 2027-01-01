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

#[test]
fn partial_blocks_preserve_logical_shape_and_bit_order() -> Result<()> {
    for f in [E2M1, E2M3, E3M2, E4M3Fn, E5M2] {
        for n in 1..=97 {
            let c = codes(f, 3 * n);
            let s = (0..3 * n.div_ceil(32))
                .map(|j| 120 + j as u8)
                .collect::<Vec<_>>();
            let x = MxMatrix::from_planes(f, 3, n, Bytes, &c, &s)?;
            assert_eq!(x.blocks_per_row(), n.div_ceil(32));
            assert_eq!(x.to_planes(Bytes), (c.clone(), s.clone()));
            let width = f.bit_width() as usize;
            let mut expected = vec![0; (3 * n * width).div_ceil(8)];
            for (i, code) in c.iter().enumerate() {
                for k in 0..width {
                    let bit = i * width + k;
                    expected[bit / 8] |= ((code >> k) & 1) << (bit % 8);
                }
            }
            assert_eq!(x.to_planes(Packed), (expected.clone(), s.clone()));
            assert_eq!(MxMatrix::from_planes(f, 3, n, Packed, &expected, &s)?, x);
            if !(3 * n * width).is_multiple_of(8) {
                *expected.last_mut().unwrap() |= 128;
                assert_eq!(
                    MxMatrix::from_planes(f, 3, n, Packed, &expected, &s),
                    Err(Error::Domain)
                );
            }
            let mut raw = x.to_bytes();
            assert_eq!(MxMatrix::from_bytes(f, 3, n, &raw)?, x);
            if !n.is_multiple_of(32) {
                raw[x.byte_len() / 3 - 1] |= 128;
                assert_eq!(MxMatrix::from_bytes(f, 3, n, &raw), Err(Error::Domain));
            }
            let values = x.decode()?;
            assert_eq!((values.rows(), values.cols()), (3, n));
            assert_eq!(
                MxMatrix::quantize_padded(f, &values, Some(&s), puremp::RoundingMode::Nearest)?,
                x
            );
        }
    }
    Ok(())
}

#[test]
fn padding_does_not_change_signed_zeros_or_products() -> Result<()> {
    use puremp::{Float, Matrix, RoundingMode::*};
    for n in [1, 7, 31, 33, 65] {
        let a = Matrix::from_fn(2, n, |i, j| {
            if i == 0 {
                Float::neg_zero(53)
            } else {
                Float::from_f64((j % 11) as f64 - 2., 53, Nearest)
            }
        });
        let b = Matrix::from_fn(2, n, |i, j| {
            Float::from_f64((i * j + 1) as f64, 53, Nearest)
        });
        let x = MxMatrix::quantize_padded(E3M2, &a, None, Nearest)?;
        let y = MxMatrix::quantize_padded(E4M3Fn, &b, None, Nearest)?;
        let (u, v) = (x.decode()?, y.decode()?);
        for mode in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            let z = x.checked_matmul_transposed(&y, 13, mode)?;
            assert!(z.get(0, 0).is_sign_negative());
            for i in 0..2 {
                for j in 0..2 {
                    let d = Float::checked_dot(
                        &u.as_slice()[i * n..(i + 1) * n],
                        &v.as_slice()[j * n..(j + 1) * n],
                        13,
                        mode,
                    )?;
                    assert_eq!(z.get(i, j), &d);
                    assert_eq!(z.get(i, j).is_sign_negative(), d.is_sign_negative());
                }
            }
        }
    }
    Ok(())
}
