//! Finite microscaling blocks and exact reductions over mixed scales.
#![cfg(feature = "float")]
use puremp::{
    Error, Float,
    FloatFormat::{self, *},
    FloatOverflow::Saturate,
    MxBlock, Result,
    RoundingMode::*,
};

const FORMATS: [FloatFormat; 5] = [E2M1, E2M3, E3M2, E4M3Fn, E5M2];

fn f(x: f64) -> Float {
    Float::from_f64(x, 93, Nearest)
}

#[test]
fn scale_selection_and_clipping() -> Result<()> {
    let mut x = Float::zeros(32, 93);
    x[0] = Float::neg_zero(93);
    for fmt in FORMATS {
        let b = MxBlock::quantize(fmt, &x, Nearest)?;
        assert_eq!(b.scale_bits(), 127);
        assert!(b.decode()[0].is_sign_negative());
    }
    x[1] = f(1.);
    x[2] = f(15.);
    x[3] = f(-7.);
    let b = MxBlock::quantize(E2M1, &x, Nearest)?;
    assert_eq!(b.scale_bits(), 128);
    assert_eq!(&b.codes()[..4], &[8, 1, 7, 14]);
    assert_eq!(&b.decode()[1..4], &[f(1.), f(12.), f(-8.)]);
    for fmt in FORMATS {
        for scale in [0, 1, 127, 253, 254] {
            for mode in [
                Nearest,
                TowardPositive,
                TowardNegative,
                TowardZero,
                AwayFromZero,
            ] {
                let z = MxBlock::quantize_with_scale(fmt, scale, &x, mode)?;
                for (&code, v) in z.codes().iter().zip(&x) {
                    assert_eq!(
                        u64::from(code),
                        fmt.encode(&v.ldexp(127 - i64::from(scale)), mode, Saturate)?
                    );
                }
            }
        }
        let tiny = Float::zero(65).next_up();
        let large = Float::infinity(65).next_down();
        let b = MxBlock::quantize(fmt, &vec![tiny; 32], TowardPositive)?;
        assert_eq!(b.scale_bits(), 0);
        assert_eq!(b.codes(), &[1; 32]);
        let b = MxBlock::quantize(fmt, &vec![large; 32], Nearest)?;
        assert_eq!(b.scale_bits(), 254);
        assert_eq!(b.codes(), &[fmt.max_finite_bits() as u8; 32]);
    }
    Ok(())
}

#[test]
fn packing_and_validation() -> Result<()> {
    for fmt in FORMATS {
        let codes = core::array::from_fn(|i| (i & ((1 << fmt.bit_width()) - 1)) as u8);
        let block = MxBlock::from_codes(fmt, 17, codes)?;
        let mut data = block.to_bytes();
        assert_eq!(data.len(), 1 + 4 * fmt.bit_width() as usize);
        assert_eq!(data[0], 17);
        match fmt.bit_width() {
            4 => assert_eq!(&data[1..3], &[0x10, 0x32]),
            6 => assert_eq!(&data[1..4], &[0x40, 0x20, 0x0c]),
            8 => assert_eq!(&data[1..5], &[0, 1, 2, 3]),
            _ => unreachable!(),
        }
        assert_eq!(MxBlock::from_bytes(fmt, &data)?, block);
        assert_eq!(MxBlock::from_bytes(fmt, &data[1..]), Err(Error::Domain));
        data[0] = 255;
        assert_eq!(MxBlock::from_bytes(fmt, &data), Err(Error::Domain));
        let bad = if fmt.bit_width() == 8 {
            0xff
        } else {
            1 << fmt.bit_width()
        };
        assert_eq!(MxBlock::from_codes(fmt, 0, [bad; 32]), Err(Error::Domain));
    }
    assert_eq!(
        MxBlock::from_codes(Binary16, 127, [0; 32]),
        Err(Error::Domain)
    );
    assert_eq!(
        MxBlock::from_codes(E5M2, 127, [0xfc; 32]),
        Err(Error::Domain)
    );
    assert_eq!(MxBlock::quantize(E2M1, &[], Nearest), Err(Error::Domain));
    assert_eq!(
        MxBlock::quantize(E2M1, &vec![Float::nan(1); 32], Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxBlock::quantize(E2M1, &vec![Float::infinity(1); 32], Nearest),
        Err(Error::Domain)
    );
    Ok(())
}

fn compare(x: &[MxBlock], y: &[MxBlock]) -> Result<()> {
    let decode = |blocks: &[MxBlock]| blocks.iter().flat_map(MxBlock::decode).collect::<Vec<_>>();
    let a = decode(x);
    let b = decode(y);
    for p in [1, 8, 24, 53, 127, 700] {
        for mode in [
            Nearest,
            TowardZero,
            TowardNegative,
            TowardPositive,
            AwayFromZero,
        ] {
            let actual = MxBlock::checked_dot(x, y, p, mode)?;
            let expected = Float::checked_dot(&a, &b, p, mode)?;
            assert_eq!(actual, expected);
            assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
            assert_eq!(actual.precision(), p);
        }
    }
    Ok(())
}

#[test]
fn mixed_formats_and_signed_cancellation() -> Result<()> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut state = 929u64;
    let mut block = |fmt: FloatFormat, scale| {
        let sign = 1 << (fmt.bit_width() - 1);
        let max = fmt.max_finite_bits() as u8;
        let codes = core::array::from_fn(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 56) as u8 & sign) | ((state >> 44) as u8 % (max + 1))
        });
        MxBlock::from_codes(fmt, scale, codes)
    };
    for a in FORMATS {
        for b in FORMATS {
            for scale in [0, 1, 125, 126, 127, 128, 253, 254] {
                x.push(block(a, scale)?);
                y.push(block(b, scale)?);
            }
        }
    }
    compare(&x, &y)?;
    let neg = MxBlock::from_codes(E5M2, 254, [0xfb; 32])?;
    let pos = MxBlock::from_codes(E5M2, 254, [0x7b; 32])?;
    let tiny = MxBlock::from_codes(E5M2, 0, [1; 32])?;
    let zero = MxBlock::from_codes(E2M1, 0, [0; 32])?;
    compare(&[pos, tiny, neg], &[pos, tiny, pos])?;
    compare(&[pos, neg], &[neg, neg])?;
    compare(&[neg], &[zero])?;
    compare(&[pos, neg], &[zero, zero])?;
    compare(&[], &[])?;
    assert_eq!(
        MxBlock::checked_dot(&[], &[pos], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxBlock::checked_dot(&[], &[], u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

#[test]
fn maximum_magnitude_block_products() -> Result<()> {
    let block = |fmt: FloatFormat, negative: bool| {
        let sign = u8::from(negative) << (fmt.bit_width() - 1);
        MxBlock::from_codes(fmt, 254, [fmt.max_finite_bits() as u8 | sign; 32])
    };
    for a in FORMATS {
        for b in FORMATS {
            let x = block(a, false)?;
            let y = block(b, false)?;
            let neg = block(b, true)?;
            compare(&[x], &[y])?;
            compare(&[x], &[neg])?;
            compare(&[x, x], &[y, neg])?;
        }
    }
    Ok(())
}

#[test]
fn carries_across_bins_and_scale_extremes() -> Result<()> {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for shift in [0, 1, 31, 62, 63, 64, 65, 127, 128, 191, 192, 253, 254] {
        let x = MxBlock::from_codes(E5M2, shift, [0x7b; 32])?;
        let y = MxBlock::from_codes(E5M2, 0, [0xfb; 32])?;
        left.push(x);
        right.push(y);
        compare(&[x], &[y])?;
    }
    compare(&left, &right)?;
    let tiny = MxBlock::from_codes(E5M2, 0, [1; 32])?;
    let big = MxBlock::from_codes(E2M1, 254, [7; 32])?;
    let minus = MxBlock::from_codes(E2M1, 254, [15; 32])?;
    compare(&[big, tiny, minus], &[big, tiny, big])
}

#[test]
fn packed_groups_match_individual_bits() -> Result<()> {
    for fmt in FORMATS {
        let width = fmt.bit_width() as usize;
        let sign = 1 << (width - 1);
        let span = fmt.max_finite_bits() as usize + 1;
        for start in 0..2 * span {
            let codes = core::array::from_fn(|j| {
                let v = (start + 37 * j) % (2 * span);
                (v % span + sign * (v / span)) as u8
            });
            let b = MxBlock::from_codes(fmt, (start % 255) as u8, codes)?;
            let mut expected = vec![0; b.byte_len()];
            expected[0] = b.scale_bits();
            for (i, code) in codes.iter().enumerate() {
                for k in 0..width {
                    let bit = i * width + k;
                    expected[1 + bit / 8] |= ((code >> k) & 1) << (bit % 8);
                }
            }
            let mut out = vec![0xa5; b.byte_len()];
            assert_eq!(b.write_bytes(&mut out[1..]), Err(Error::Domain));
            assert!(out.iter().all(|&x| x == 0xa5));
            b.write_bytes(&mut out)?;
            assert_eq!(out, expected);
            assert_eq!(MxBlock::from_bytes(fmt, &expected)?, b);
        }
    }
    for fmt in [Binary16, BFloat16, Binary32, Binary64] {
        let bytes = vec![0; 1 + 4 * fmt.bit_width() as usize];
        assert_eq!(MxBlock::from_bytes(fmt, &bytes), Err(Error::Domain));
    }
    Ok(())
}
