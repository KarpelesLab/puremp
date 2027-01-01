//! Paired workloads for tools/benchmarks.py --learning.
use puremp::{
    AttentionMask::Full,
    Float,
    FloatFormat::{E2M1, E4M3Fn},
    Matrix, MxMatrix,
    RoundingMode::Nearest,
};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

fn main() {
    for p in [53, 128] {
        rows(p);
        attention(p);
    }
    linear_layer();
}

fn rows(p: u64) {
    let f = |i: i32| Float::from_f64(f64::from(i) / 128., p, Nearest);
    let x = (0..4096)
        .map(|i| f(i * 193 % 4099 - 2049))
        .collect::<Vec<_>>();
    let v = (0..4096).map(|i| f(i % 41 - 20)).collect::<Vec<_>>();
    let ce = || {
        Float::checked_softmax_cross_entropy_with_gradient(black_box(&x), 0, p, Nearest).unwrap()
    };
    let (loss, g) = ce();
    assert_eq!(
        loss,
        Float::checked_softmax_cross_entropy(&x, 0, p, Nearest).unwrap()
    );
    let tolerance = f(128).ldexp(12 - p as i64);
    assert!(Float::sum(&g, p, Nearest).abs() < tolerance);
    measure(
        &format!("cross-entropy and gradient, 4096 classes, {p} bits"),
        ce,
    );

    let repeated: Vec<_> = x
        .iter()
        .take(128)
        .flat_map(|v| std::iter::repeat_n(v.clone(), 32))
        .collect();
    let grouped = || {
        Float::checked_softmax_cross_entropy_with_gradient(black_box(&repeated), 15, p, Nearest)
            .unwrap()
    };
    let (loss, gradient) = grouped();
    assert_eq!(
        loss,
        Float::checked_softmax_cross_entropy(&repeated, 15, p, Nearest).unwrap()
    );
    assert!(Float::sum(&gradient, p, Nearest).abs() < tolerance);
    measure(
        &format!("cross-entropy and gradient, 128 groups of 32, {p} bits"),
        grouped,
    );

    // Preserve the same multiset of logits but put equal values far
    // apart. The target at index 15 in grouped order moves to 15*128.
    let interleaved: Vec<_> = (0..4096).map(|i| x[i % 128].clone()).collect();
    let ce = || {
        Float::checked_softmax_cross_entropy_with_gradient(
            black_box(&interleaved),
            15 * 128,
            p,
            Nearest,
        )
        .unwrap()
    };
    let (z, dy) = ce();
    assert_eq!(loss, z);
    for (i, v) in gradient.iter().enumerate() {
        assert_eq!(v, &dy[(i % 32) * 128 + i / 32]);
    }
    measure(
        &format!("cross-entropy and gradient, 128 interleaved levels, {p} bits"),
        ce,
    );
    let lse = || Float::checked_logsumexp(black_box(&interleaved), p, Nearest).unwrap();
    assert_eq!(
        lse(),
        Float::checked_logsumexp(&repeated, p, Nearest).unwrap()
    );
    measure(
        &format!("log-sum-exp, 128 interleaved levels, {p} bits"),
        lse,
    );
    let ent = || Float::checked_softmax_entropy(black_box(&interleaved), p, Nearest).unwrap();
    assert_eq!(
        ent(),
        Float::checked_softmax_entropy(&repeated, p, Nearest).unwrap()
    );
    measure(&format!("entropy, 128 interleaved levels, {p} bits"), ent);

    let entropy = || Float::checked_softmax_entropy(black_box(&x), p, Nearest).unwrap();
    let weights = Float::checked_softmax(&x, p, Nearest).unwrap();
    let logs = Float::checked_log_softmax(&x, p, Nearest).unwrap();
    assert!((entropy() + Float::dot(&weights, &logs, p, Nearest)).abs() < tolerance);
    measure(&format!("entropy, 4096 classes, {p} bits"), entropy);

    let epsilon = Float::zero(p);
    let jvp = || Float::checked_layer_norm_jvp(black_box(&x), &v, &epsilon, p, Nearest).unwrap();
    // At zero epsilon both translation and radial scaling leave LayerNorm unchanged.
    let dy = jvp();
    assert!(Float::sum(&dy, p, Nearest).abs() < tolerance);
    assert!(Float::dot(&x, &dy, p, Nearest).abs() < tolerance);
    measure(&format!("LayerNorm JVP, width 4096, {p} bits"), jvp);
}

// Generate repeatable binary fractions. Avoid a dependence on the host math library.
fn inputs(rows: usize, cols: usize, offset: usize) -> Matrix<Float> {
    Matrix::from_fn(rows, cols, |i, j| {
        let a = (i * cols + j + offset) % 8191;
        let n = (a * 179 + a * a * 37) % 8191;
        Float::from_f64(n as f64 / 4096. - 1., 53, Nearest)
    })
}

fn attention(p: u64) {
    let q = inputs(2, 32, 0);
    let k = inputs(128, 32, 113);
    let v = inputs(128, 32, 389);
    let dq = inputs(2, 32, 497);
    let dk = inputs(128, 32, 543);
    let dv = inputs(128, 32, 765);
    let g = inputs(2, 32, 983);
    let forward = || {
        black_box(&q)
            .checked_scaled_dot_product_attention(&k, &v, Full, p, Nearest)
            .unwrap()
    };
    let jvp = || {
        black_box(&q)
            .checked_scaled_dot_product_attention_jvp(&k, &v, (&dq, &dk, &dv), Full, p, Nearest)
            .unwrap()
    };
    let vjp = || {
        black_box(&q)
            .checked_scaled_dot_product_attention_vjp(&k, &v, &g, Full, p, Nearest)
            .unwrap()
    };

    // Verify the forward output with wider weights and check the adjoint identity.
    let prob = q
        .checked_attention_weights(&k, Full, p + 64, Nearest)
        .unwrap();
    assert_eq!(forward(), prob.checked_mul(&v, p, Nearest).unwrap());
    let dot = |x: &Matrix<Float>, y: &Matrix<Float>| {
        Float::dot(x.as_slice(), y.as_slice(), p + 32, Nearest)
    };
    let (a, b, c) = vjp();
    let residual = dot(&jvp(), &g) - dot(&dq, &a) - dot(&dk, &b) - dot(&dv, &c);
    assert!(residual.abs() < Float::from_f64(1., p, Nearest).ldexp(12 - p as i64));
    let size = format!("2 queries, 128 keys, width 32, {p} bits");
    measure(&format!("attention forward, {size}"), forward);
    measure(&format!("attention JVP, {size}"), jvp);
    measure(&format!("attention VJP, {size}"), vjp);
}

fn linear_layer() {
    let x = MxMatrix::quantize(E4M3Fn, &inputs(8, 1024, 0), Nearest).unwrap();
    let w = MxMatrix::quantize(E2M1, &inputs(32, 1024, 19), Nearest).unwrap();
    let run = || {
        black_box(&x)
            .checked_matmul_transposed(&w, 53, Nearest)
            .unwrap()
    };
    let decoded = x
        .decode()
        .unwrap()
        .checked_mul(&w.decode().unwrap().transpose(), 53, Nearest)
        .unwrap();
    assert_eq!(run(), decoded);
    measure("MXFP8 by MXFP4, 8 by 1024 by 32, 53 bits", run);
}
