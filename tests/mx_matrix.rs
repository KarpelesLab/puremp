//! Linear layers over mixed microscaling formats.
#![cfg(all(feature = "float", feature = "matrix"))]
use puremp::{Error, Float, FloatFormat::*, Matrix, MxMatrix, Result, RoundingMode::*};

fn input(rows: usize, cols: usize) -> Matrix<Float> {
    Matrix::from_fn(rows, cols, |i, j| {
        let x = ((i * 233 + j * 113) % 251) as f64 - 125.;
        let e = ((i * 13 + (j / 32) * 11) % 29) as i64 - 14;
        Float::from_f64(x, 89, Nearest).ldexp(e)
    })
}

#[test]
fn mixed_linear_layers() -> Result<()> {
    let xs = input(3, 96);
    let weights = input(7, 96);
    for f in [E2M1, E2M3, E3M2, E4M3Fn, E5M2] {
        let x = MxMatrix::quantize(f, &xs, Nearest)?;
        assert_eq!((x.rows(), x.cols(), x.format()), (3, 96, f));
        let scales = x
            .blocks()
            .iter()
            .map(|b| b.scale_bits())
            .collect::<Vec<_>>();
        assert_eq!(MxMatrix::quantize_with_scales(f, &scales, &xs, Nearest)?, x);
        let bytes = x.to_bytes();
        assert_eq!(bytes.len(), x.byte_len());
        let mut out = vec![0xaa; bytes.len()];
        assert_eq!(x.write_bytes(&mut out[1..]), Err(Error::Domain));
        assert!(out.iter().all(|&b| b == 0xaa));
        x.write_bytes(&mut out)?;
        assert_eq!(out, bytes);
        assert_eq!(MxMatrix::from_bytes(f, 3, 96, &bytes)?, x);
        assert_eq!(
            x.decode()?.as_slice(),
            x.blocks()
                .iter()
                .flat_map(|b| b.decode())
                .collect::<Vec<_>>()
        );
        let w = MxMatrix::quantize(E4M3Fn, &weights, TowardPositive)?;
        for mode in [
            Nearest,
            TowardPositive,
            TowardNegative,
            TowardZero,
            AwayFromZero,
        ] {
            let y = x.checked_matmul_transposed(&w, 12, mode)?;
            let reference = x
                .decode()?
                .checked_mul(&w.decode()?.transpose(), 12, mode)?;
            assert_eq!(y, reference);
            let gram = x.checked_matmul_transposed(&x, 17, mode)?;
            assert_eq!(gram, gram.transpose());
            assert_eq!(gram, x.checked_matmul_transposed(&x.clone(), 17, mode)?);
        }
    }
    Ok(())
}

#[test]
fn size_and_encoding_errors() -> Result<()> {
    let xs = input(3, 32);
    let x = MxMatrix::quantize(E2M1, &xs, Nearest)?;
    let w = MxMatrix::quantize(E2M3, &input(3, 64), Nearest)?;
    assert_eq!(
        x.checked_matmul_transposed(&w, 20, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_matmul_transposed(&x, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_matmul_transposed(&x, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        MxMatrix::quantize(E2M1, &input(3, 0), Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::quantize(E2M1, &input(1, 31), Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::quantize(Binary16, &xs, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::quantize_with_scales(E2M1, &[0], &xs, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::quantize_with_scales(E2M1, &[0, 1, 255], &xs, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        MxMatrix::from_bytes(E2M1, usize::MAX, 32, &[]),
        Err(Error::Overflow)
    );
    let mut data = x.to_bytes();
    assert_eq!(
        MxMatrix::from_bytes(E2M1, 3, 32, &data[1..]),
        Err(Error::Domain)
    );
    data[17] = 255;
    assert_eq!(MxMatrix::from_bytes(E2M1, 3, 32, &data), Err(Error::Domain));
    let empty = MxMatrix::from_bytes(E2M1, 0, 32, &[])?;
    assert_eq!(empty.decode()?, input(0, 32));
    assert_eq!(
        empty.checked_matmul_transposed(&x, 53, Nearest)?,
        input(0, 3)
    );
    assert_eq!(
        x.checked_matmul_transposed(&empty, 53, Nearest)?,
        input(3, 0)
    );
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_gram_and_single_query() -> Result<()> {
    let a = MxMatrix::quantize(E5M2, &input(64, 2048), Nearest)?;
    let b = MxMatrix::quantize(E2M1, &input(1, 2048), Nearest)?;
    for (x, y) in [(&a, &a), (&b, &a), (&a, &b)] {
        let product = x.checked_matmul_transposed(y, 113, Nearest)?;
        for n in [1, 2, 5] {
            let r = puremp::parallel::with_threads(n, || {
                x.checked_matmul_transposed_parallel(y, 113, Nearest)
            })?;
            assert_eq!(r, product);
        }
    }
    Ok(())
}
