//! Streaming filters must reproduce the whole-signal block grid and lag order.
#![cfg(feature = "fft")]

use puremp::{Error, Float, RealConvolutionPlan, RoundingMode::Nearest};

fn signal(n: usize) -> Vec<Float> {
    (0..n)
        .map(|i| {
            let x = Float::from_f64((37 * i % 97) as f64 - 40.25, 149, Nearest);
            x.ldexp((i * 11 % 67) as i64 - 32) / Float::from_f64(31., 149, Nearest)
        })
        .collect()
}

fn check(plan: &RealConvolutionPlan, x: &[Float], widths: &[usize]) {
    for corr in [true, false] {
        let (mut filter, expected) = if corr {
            (plan.correlation_stream(), plan.correlate(x).unwrap())
        } else {
            (plan.convolution_stream(), plan.convolve(x).unwrap())
        };
        for &width in widths {
            let mut out = vec![Float::from_f64(1., 12, Nearest)];
            for (i, chunk) in x.chunks(width).enumerate() {
                filter.push(chunk, &mut out).unwrap();
                filter.push(&[], &mut out).unwrap();
                assert_eq!(
                    out.len() - 1 + filter.pending_len(),
                    ((i + 1) * width).min(x.len())
                );
                assert!(filter.pending_len() <= plan.block_len());
            }
            filter.finish(&mut out).unwrap();
            filter.finish(&mut out).unwrap();
            assert_eq!(filter.pending_len(), 0);
            assert_eq!(out[0], Float::from_f64(1., 12, Nearest));
            assert_eq!(&out[1..], expected);
            for (a, b) in out[1..].iter().zip(&expected) {
                assert_eq!(a.precision(), plan.precision());
                assert_eq!(a.is_sign_negative(), b.is_sign_negative());
            }
        }
    }
}

#[test]
fn direct_and_fft_boundaries() {
    let x = signal(39);
    for m in [1, 2, 4, 5, 7, 8] {
        let h = signal(m);
        let direct = RealConvolutionPlan::new(&h, 61).unwrap();
        let fft = RealConvolutionPlan::with_fft_len(&h, 8, 61).unwrap();
        let step = fft.block_len();
        for n in [0, 1, step - 1, step, step + 1, 2 * step, 39] {
            for plan in [&direct, &fft] {
                check(plan, &x[..n], &[1, step, 11, 40]);
            }
        }
    }
}

#[test]
fn invalid_chunks_are_atomic_and_reset_discards_the_tail() {
    let x = signal(17);
    let h = signal(5);
    for plan in [
        RealConvolutionPlan::new(&h, 90).unwrap(),
        RealConvolutionPlan::with_fft_len(&h, 8, 90).unwrap(),
    ] {
        let mut filter = plan.convolution_stream();
        let mut out = Vec::new();
        filter.push(&x[..7], &mut out).unwrap();
        filter.reset();
        filter.finish(&mut out).unwrap();
        out.clear();
        filter.push(&x[..3], &mut out).unwrap();
        let prefix = out.clone();
        let pending = filter.pending_len();
        for (bad, err) in [
            (Float::nan(53), Error::Domain),
            (
                Float::from_f64(1., 53, Nearest).ldexp(1i64 << 59),
                Error::Overflow,
            ),
        ] {
            let mut chunk = x.clone();
            chunk.push(bad);
            assert_eq!(filter.push(&chunk, &mut out), Err(err));
            assert_eq!(out, prefix);
            assert_eq!(filter.pending_len(), pending);
        }
        let first = core::mem::take(&mut out);
        filter.push(&x[3..], &mut out).unwrap();
        filter.finish(&mut out).unwrap();
        assert_eq!([first, out].concat(), plan.convolve(&x).unwrap());
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_chunks_and_independent_streams() {
    let x = signal(5501);
    let h = signal(55);
    for plan in [
        RealConvolutionPlan::new(&h, 107).unwrap(),
        RealConvolutionPlan::with_fft_len(&h, 128, 107).unwrap(),
    ] {
        let mut a = plan.convolution_stream();
        let mut b = plan.correlation_stream();
        let mut y = Vec::new();
        let mut z = Vec::new();
        for chunk in x.chunks(2603) {
            a.push_parallel(chunk, &mut y).unwrap();
            b.push_parallel(chunk, &mut z).unwrap();
        }
        a.finish(&mut y).unwrap();
        b.finish_parallel(&mut z).unwrap();
        assert_eq!(y, plan.convolve(&x).unwrap());
        assert_eq!(z, plan.correlate(&x).unwrap());
    }
}
