//! Direct weight enumeration for Schur functors of diagonal matrices.
#![cfg(feature = "lfunctions")]

use puremp::{Int, Poly, lfunctions::EulerFactor};

// Fill the Young diagram from left to right, top to bottom. Entries
// index the parameters, so equal parameter values remain distinct letters.
fn weights(xs: &[Int], shape: &[usize]) -> Vec<Int> {
    fn fill(
        xs: &[Int],
        rows: &mut [Vec<usize>],
        r: usize,
        c: usize,
        product: Int,
        out: &mut Vec<Int>,
    ) {
        if r == rows.len() {
            out.push(product);
            return;
        }
        if c == rows[r].len() {
            fill(xs, rows, r + 1, 0, product, out);
            return;
        }
        // Rows increase weakly and columns strictly.
        let left = if c == 0 { 0 } else { rows[r][c - 1] };
        let above = if r == 0 { 0 } else { rows[r - 1][c] + 1 };
        for (i, x) in xs.iter().enumerate().skip(left.max(above)) {
            rows[r][c] = i;
            fill(xs, rows, r, c + 1, product.mul(x), out);
        }
    }

    let mut rows: Vec<_> = shape.iter().map(|&n| vec![0; n]).collect();
    let mut out = Vec::new();
    fill(xs, &mut rows, 0, 0, Int::ONE, &mut out);
    out
}

// Multiply one linear factor per tableau, keeping all multiplicities.
fn denominator(values: &[Int]) -> Poly<Int> {
    match values {
        [] => Poly::new(vec![Int::ONE]),
        [x] => Poly::new(vec![Int::ONE, -x]),
        _ => {
            let (a, b) = values.split_at(values.len() / 2);
            denominator(a).mul(&denominator(b))
        }
    }
}

fn check(f: &EulerFactor, xs: &[Int], shape: &[usize]) {
    let values = weights(xs, shape);
    let trace: Int = values.iter().sum();
    assert_eq!(
        f.schur_trace(shape),
        Ok(trace),
        "xs={xs:?}, shape={shape:?}"
    );
    let image = f
        .schur_functor(shape)
        .unwrap_or_else(|e| panic!("xs={xs:?}, shape={shape:?}: {e}"));
    assert_eq!(image.degree(), values.len(), "xs={xs:?}, shape={shape:?}");
    assert_eq!(
        image.polynomial(),
        &denominator(&values),
        "xs={xs:?}, shape={shape:?}"
    );
}

fn partitions(left: usize, shape: &mut Vec<usize>, visit: &mut impl FnMut(&[usize])) {
    if left == 0 {
        visit(shape);
        return;
    }
    let max = left.min(shape.last().copied().unwrap_or(left));
    for next in 1..=max {
        shape.push(next);
        partitions(left - next, shape, visit);
        shape.pop();
    }
}

fn sweep(parameters: &[i64], boxes: core::ops::RangeInclusive<usize>) {
    let xs = parameters
        .iter()
        .copied()
        .map(Int::from)
        .collect::<Vec<_>>();
    let f = EulerFactor::from_parameters(&xs).unwrap();
    for n in boxes {
        partitions(n, &mut Vec::new(), &mut |shape| check(&f, &xs, shape));
    }
}

#[test]
fn every_small_shape_including_zero_and_trivial_representations() {
    for xs in [
        &[][..],
        &[-2],
        &[2, 3],
        &[-3, -3],
        &[-2, 2],
        &[2, 2, -3],
        &[1, 1, 1],
        &[-3, 5, -7],
        &[2, 3, 5, 7],
        &[-1, 1, -2, 2],
        &[2, -3, 2, -1],
    ] {
        sweep(xs, 0..=5);
    }
}

#[test]
fn repeated_letters_and_padded_rows() {
    let xs = [2, 2, -3].map(Int::from);
    // The shape (2,1) has the six ordered weights x_i² x_j (i ≠ j)
    // and two copies of x₁ x₂ x₃. Here four weights coincide at −12.
    let mut actual = weights(&xs, &[2, 1]);
    actual.sort_unstable();
    assert_eq!(actual, [-12, -12, -12, -12, 8, 8, 18, 18].map(Int::from));
    let f = EulerFactor::from_parameters(&xs).unwrap();
    for shape in [
        &[0, 0, 0, 0][..],
        &[2, 1, 0, 0],
        &[2, 2, 1, 0],
        &[1, 1, 1, 1, 0],
    ] {
        check(&f, &xs, shape);
    }
}

#[test]
fn products_beyond_machine_words() {
    let a = Int::ONE.mul_2k(133).add_u64(17);
    let xs = [-&a, a, Int::from(-5)];
    let f = EulerFactor::from_parameters(&xs).unwrap();
    for shape in [&[2, 1][..], &[2, 2], &[3, 1, 1], &[3, 2, 1]] {
        check(&f, &xs, shape);
    }
}

#[test]
#[ignore = "larger semistandard tableaux through rank five, run in release mode"]
fn larger_shapes_and_ranks() {
    for xs in [&[-2, 2, 3][..], &[1, -2, 3, -5], &[-1, -1, 2, 2, 3]] {
        sweep(xs, 6..=8);
    }
}
