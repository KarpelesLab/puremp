//! Forward derivatives of functions of several variables.

use super::Dual;
#[cfg(feature = "matrix")]
use crate::Matrix;
use crate::{Error, Result, Ring};
use alloc::vec::Vec;

fn seed<T: Ring>(x: &[T], i: usize) -> Vec<Dual<T>> {
    x.iter()
        .enumerate()
        .map(|(k, t)| {
            if i == k {
                Dual::variable(t.clone())
            } else {
                Dual::constant(t.clone())
            }
        })
        .collect()
}

/// Returns the value and gradient of a scalar function. The callback is
/// evaluated once per coordinate (once for empty input) and must describe
/// the same function on each invocation.
pub fn gradient<T: Ring>(mut f: impl FnMut(&[Dual<T>]) -> Dual<T>, x: &[T]) -> (T, Vec<T>) {
    let y = f(&seed(x, 0));
    let mut g = Vec::with_capacity(x.len());
    if !x.is_empty() {
        g.push(y.derivative);
        g.extend((1..x.len()).map(|i| f(&seed(x, i)).derivative));
    }
    (y.value, g)
}

/// Returns the values and Jacobian, with entry `(i, j) = ∂fᵢ/∂xⱼ`.
/// The callback must be deterministic. A change in the output dimension
/// across evaluations yields [`Error::Domain`]. Empty input or output is
/// allowed. Requires `matrix`.
#[cfg(feature = "matrix")]
pub fn jacobian<T: Ring>(
    mut f: impl FnMut(&[Dual<T>]) -> Vec<Dual<T>>,
    x: &[T],
) -> Result<(Vec<T>, Matrix<T>)> {
    let first = f(&seed(x, 0));
    let rows = first.len();
    let mut data = Vec::new();
    data.try_reserve_exact(rows.checked_mul(x.len()).ok_or(Error::Overflow)?)
        .map_err(|_| Error::ResourceLimit)?;
    let mut values = Vec::with_capacity(rows);
    for y in first {
        values.push(y.value);
        data.extend(core::iter::repeat_n(y.derivative, x.len()));
    }
    for j in 1..x.len() {
        let out = f(&seed(x, j));
        if out.len() != rows {
            return Err(Error::Domain);
        }
        for (i, y) in out.into_iter().enumerate() {
            data[i * x.len() + j] = y.derivative;
        }
    }
    Ok((values, Matrix::new(rows, x.len(), data)))
}

/// A scalar function and its first two derivatives at the same point.
#[cfg(feature = "matrix")]
#[derive(Clone, Debug, PartialEq)]
pub struct Hessian<T> {
    /// Function value.
    pub value: T,
    /// First derivatives in coordinate order.
    pub gradient: Vec<T>,
    /// Symmetric matrix of second partial derivatives.
    pub hessian: Matrix<T>,
}

/// Evaluates a scalar function using nested dual numbers to recover
/// its value, gradient and Hessian. Assumes a twice continuously
/// differentiable function. Uses `n(n+1)/2` evaluations for nonempty
/// input and one for empty input. Requires `matrix`.
///
/// ```
/// # #[cfg(feature = "rational")] {
/// use puremp::{Rational, dual::hessian};
/// let x = [2, 3].map(Rational::from);
/// let out = hessian(|t| t[0].pow(2) * t[1].clone(), &x)?;
/// assert_eq!(out.gradient, [12, 4].map(Rational::from));
/// assert_eq!(out.hessian.as_slice(), [6, 4, 4, 0].map(Rational::from));
/// # }
/// # Ok::<(), puremp::Error>(())
/// ```
#[cfg(feature = "matrix")]
pub fn hessian<T: Ring>(
    mut f: impl FnMut(&[Dual<Dual<T>>]) -> Dual<Dual<T>>,
    x: &[T],
) -> Result<Hessian<T>> {
    let n = x.len();
    let mut data = Vec::new();
    let len = n.checked_mul(n).ok_or(Error::Overflow)?;
    data.try_reserve_exact(len)
        .map_err(|_| Error::ResourceLimit)?;
    if let Some(t) = x.first() {
        data.resize(len, t.zero());
    }
    let mut gradient = Vec::with_capacity(n);
    let mut value = None;
    for i in 0..n {
        let inner = seed(x, i);
        for j in 0..=i {
            let y = f(&seed(&inner, j));
            if i == j {
                gradient.push(y.value.derivative);
                if i == 0 {
                    value = Some(y.value.value);
                }
            }
            data[i * n + j] = y.derivative.derivative.clone();
            data[j * n + i] = y.derivative.derivative;
        }
    }
    Ok(Hessian {
        value: value.unwrap_or_else(|| f(&[]).value.value),
        gradient,
        hessian: Matrix::new(n, n, data),
    })
}

/// Computes `H(x) v` in one forward pass per input coordinate with
/// linear seed storage, avoiding construction of a dense Hessian.
/// Returns [`Error::Domain`] when `x` and `v` have different lengths.
pub fn hessian_vector_product<T: Ring>(
    mut f: impl FnMut(&[Dual<Dual<T>>]) -> Dual<Dual<T>>,
    x: &[T],
    v: &[T],
) -> Result<Vec<T>> {
    if v.len() != x.len() {
        return Err(Error::Domain);
    }
    let inner = x
        .iter()
        .zip(v)
        .map(|(a, b)| Dual::new(a.clone(), b.clone()))
        .collect::<Vec<_>>();
    Ok((0..x.len())
        .map(|j| f(&seed(&inner, j)).derivative.derivative)
        .collect())
}

/// Returns derivatives of `t ↦ f(x + t v)` at zero, starting with the
/// function value and including the derivative of order `order`. A single
/// Taylor evaluation propagates all orders. The seeds and result must have
/// the requested order. Incompatible dimensions yield [`Error::Domain`].
/// Requires `series`.
#[cfg(feature = "series")]
pub fn directional_derivatives<T: Ring>(
    f: impl FnOnce(&[crate::Taylor<T>]) -> crate::Taylor<T>,
    x: &[T],
    v: &[T],
    order: usize,
) -> Result<Vec<T>> {
    if v.len() != x.len() {
        return Err(Error::Domain);
    }
    let size = order.checked_add(1).ok_or(Error::Overflow)?;
    let mut input = Vec::with_capacity(x.len());
    for (a, b) in x.iter().zip(v) {
        let mut terms = Vec::new();
        terms
            .try_reserve_exact(size)
            .map_err(|_| Error::ResourceLimit)?;
        terms.push(a.clone());
        if order > 0 {
            terms.push(b.clone());
        }
        terms.resize(size, a.zero());
        input.push(crate::Taylor::new(terms));
    }
    let y = f(&input);
    if y.order() != order {
        return Err(Error::Domain);
    }
    Ok(y.derivatives())
}

/// Forward-mode gradient with independent coordinate seeds evaluated in
/// parallel. The callback must give the same result regardless of call
/// order. Small inputs and single-thread scopes use [`gradient`].
#[cfg(feature = "parallel")]
pub fn gradient_parallel<T: Ring + Send + Sync>(
    f: impl Fn(&[Dual<T>]) -> Dual<T> + Sync,
    x: &[T],
) -> (T, Vec<T>) {
    if x.len() < 4 || crate::parallel::threads() == 1 {
        return gradient(f, x);
    }
    let mut columns = crate::parallel::map_indices(x.len(), 2, |i| f(&seed(x, i))).into_iter();
    let first = columns.next().unwrap();
    let derivatives = core::iter::once(first.derivative)
        .chain(columns.map(|y| y.derivative))
        .collect();
    (first.value, derivatives)
}

/// Parallel [`jacobian`] with the same row and column ordering. The callback
/// may run concurrently and must have a consistent output dimension.
#[cfg(all(feature = "parallel", feature = "matrix"))]
pub fn jacobian_parallel<T: Ring + Send + Sync>(
    f: impl Fn(&[Dual<T>]) -> Vec<Dual<T>> + Sync,
    x: &[T],
) -> Result<(Vec<T>, Matrix<T>)> {
    if x.len() < 4 || crate::parallel::threads() == 1 {
        return jacobian(f, x);
    }
    let mut columns = crate::parallel::map_indices(x.len(), 2, |j| {
        let mut values = Vec::new();
        let mut column = Vec::new();
        for y in f(&seed(x, j)) {
            if j == 0 {
                values.push(y.value);
            }
            column.push(y.derivative);
        }
        (values, column.into_iter())
    });
    let values = core::mem::take(&mut columns[0].0);
    let rows = values.len();
    if columns.iter().any(|(_, c)| c.len() != rows) {
        return Err(Error::Domain);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(rows.checked_mul(x.len()).ok_or(Error::Overflow)?)
        .map_err(|_| Error::ResourceLimit)?;
    for _ in 0..rows {
        data.extend(columns.iter_mut().map(|(_, c)| c.next().unwrap()));
    }
    Ok((values, Matrix::new(rows, x.len(), data)))
}

/// Computes the value, gradient and symmetric Hessian. As in [`hessian`],
/// each distinct second partial is evaluated once. The callback may run
/// concurrently on independently seeded inputs.
#[cfg(all(feature = "parallel", feature = "matrix"))]
pub fn hessian_parallel<T: Ring + Send + Sync>(
    f: impl Fn(&[Dual<Dual<T>>]) -> Dual<Dual<T>> + Sync,
    x: &[T],
) -> Result<Hessian<T>> {
    let n = x.len();
    if n < 3 || crate::parallel::threads() == 1 {
        return hessian(f, x);
    }
    let mut data = Vec::new();
    let len = n.checked_mul(n).ok_or(Error::Overflow)?;
    data.try_reserve_exact(len)
        .map_err(|_| Error::ResourceLimit)?;
    data.resize(len, x[0].zero());
    // Pair short and long triangular rows to balance contiguous tasks.
    let rows = crate::parallel::map_indices(n, 1, |k| {
        let i = if k % 2 == 0 { k / 2 } else { n - 1 - k / 2 };
        let inner = seed(x, i);
        let mut row = Vec::with_capacity(i + 1);
        for j in 0..i {
            row.push(f(&seed(&inner, j)).derivative.derivative);
        }
        let diagonal = f(&seed(&inner, i));
        row.push(diagonal.derivative.derivative);
        (i, diagonal.value, row)
    });
    let mut gradient = alloc::vec![x[0].zero(); n];
    let value = rows[0].1.value.clone();
    for (i, d, row) in rows {
        gradient[i] = d.derivative;
        for (j, entry) in row.into_iter().enumerate() {
            data[i * n + j] = entry.clone();
            data[j * n + i] = entry;
        }
    }
    Ok(Hessian {
        value,
        gradient,
        hessian: Matrix::new(n, n, data),
    })
}

/// Computes a Hessian-vector product using parallel forward seeds, without
/// forming the full Hessian. See [`hessian_vector_product`] for dimensions.
#[cfg(feature = "parallel")]
pub fn hessian_vector_product_parallel<T: Ring + Send + Sync>(
    f: impl Fn(&[Dual<Dual<T>>]) -> Dual<Dual<T>> + Sync,
    x: &[T],
    v: &[T],
) -> Result<Vec<T>> {
    if v.len() != x.len() {
        return Err(Error::Domain);
    }
    if x.len() < 4 || crate::parallel::threads() == 1 {
        return hessian_vector_product(f, x, v);
    }
    let inner = x
        .iter()
        .zip(v)
        .map(|(a, b)| Dual::new(a.clone(), b.clone()))
        .collect::<Vec<_>>();
    Ok(crate::parallel::map_indices(x.len(), 2, |j| {
        f(&seed(&inner, j)).derivative.derivative
    }))
}
