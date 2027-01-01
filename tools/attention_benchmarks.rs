//! Paired workloads for tools/benchmarks.py --attention.
use puremp::{AttentionMask, AttentionPlan, Float, Matrix, RoundingMode::Nearest};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

fn inputs(rows: usize, cols: usize, seed: u64) -> Matrix<Float> {
    let mut state = seed;
    Matrix::from_fn(rows, cols, |_, _| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        Float::from_f64((state >> 48) as f64 / 32768. - 1., 53, Nearest)
    })
}

fn main() {
    let keys = inputs(1024, 64, 11);
    let values = inputs(1024, 16, 19);
    let build = || AttentionPlan::new(black_box(&keys), black_box(&values)).unwrap();
    let plan = build();
    let q = inputs(1, 64, 77);
    let full = || {
        plan.apply(black_box(&q), AttentionMask::Full, 53, Nearest)
            .unwrap()
    };
    let one_shot = || {
        black_box(&q)
            .checked_scaled_dot_product_attention(&keys, &values, AttentionMask::Full, 53, Nearest)
            .unwrap()
    };
    assert_eq!(full(), one_shot());
    measure("align 1024 keys of width 64 and values of width 16", build);
    measure("full, 1 query, 53 bits, one shot", one_shot);
    measure("full, 1 query, 53 bits, prepared", full);

    // End each chunk at the last stored key. Time the explicit reference
    // with a mask built once, so mask construction is free on both sides.
    for (rows, width, uniform) in [(1, 32, false), (8, 32, false), (8, 32, true), (8, 1, false)] {
        let q = if uniform {
            Matrix::filled(Float::zero(53), rows, 64)
        } else {
            inputs(rows, 64, 77)
        };
        let offset = keys.rows() - rows;
        let first = |i: usize| offset + i + 1 - width;
        let visible = Matrix::from_fn(rows, keys.rows(), |i, j| {
            (first(i)..=offset + i).contains(&j)
        });
        let mask = AttentionMask::Explicit(&visible);
        let reference = || {
            black_box(&q)
                .checked_scaled_dot_product_attention(&keys, &values, mask, 128, Nearest)
                .unwrap()
        };
        let evaluate = || {
            plan.apply_window(black_box(&q), offset, width, 128, Nearest)
                .unwrap()
        };
        let weights = || {
            plan.weights_window(black_box(&q), offset, width, 128, Nearest)
                .unwrap()
        };
        assert_eq!(evaluate(), reference());
        let dense = q
            .checked_attention_weights(&keys, mask, 128, Nearest)
            .unwrap();
        let expected = Matrix::from_fn(rows, width, |i, j| dense.get(i, first(i) + j).clone());
        assert_eq!(weights(), expected);
        if width == 1 {
            let selected = Matrix::from_fn(rows, values.cols(), |i, j| {
                values.get(offset + i, j).clone()
            });
            assert_eq!(evaluate(), selected);
        }
        let kind = match (rows, uniform) {
            (1, _) => "query",
            (_, true) => "zero queries",
            _ => "queries",
        };
        let case = format!("window {width}, {rows} {kind}, 128 bits");
        measure(&format!("{case}, one shot with mask"), reference);
        measure(&format!("{case}, prepared"), evaluate);
        measure(&format!("{case}, compact weights"), weights);
    }
}
