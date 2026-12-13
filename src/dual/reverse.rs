//! A local reverse-mode tape. The append order is a topological ordering,
//! so a single backward scan accumulates contributions from shared nodes.
use super::{Add, Div, Field, Mul, Neg, Ring, Sub};
use alloc::{vec, vec::Vec};
use core::{cell::RefCell, ptr};

struct Node<T> {
    value: T,
    parents: [Option<(usize, T)>; 2],
}

/// Storage for a reverse-mode computation over commutative scalars.
///
/// A tape retains every primal value and the local derivatives of each
/// operation until the tape is dropped. Use a fresh tape per evaluation.
/// Handles borrow the tape, so they cannot outlive it. Mixing handles from
/// different tapes panics.
///
/// Use [`reverse_gradient`] for a single scalar output. A tape can also
/// differentiate several outputs in a single weighted backward pass.
///
/// ```
/// # #[cfg(feature = "int")] {
/// use puremp::{Int, dual::ReverseTape};
/// let tape = ReverseTape::new();
/// let x = tape.variable(Int::from(3));
/// let y = tape.variable(Int::from(5));
/// let outputs = [(x*y, Int::from(2)), (x+y, Int::from(-1))];
/// // ∇(2xy − x − y)
/// assert_eq!(tape.pullback(&outputs, &[x, y]), [Int::from(9), Int::from(5)]);
/// # }
/// ```
pub struct ReverseTape<T> {
    nodes: RefCell<Vec<Node<T>>>,
}

/// A cheap, copyable handle to a value on a [`ReverseTape`].
///
/// Use ordinary arithmetic, [`Reverse::pow`] and, for `Float`, the
/// elementary functions supported by `Dual<Float>`. The underlying scalar's
/// rounding, domain and overflow behavior applies.
pub struct Reverse<'a, T> {
    tape: &'a ReverseTape<T>,
    index: usize,
}

impl<T> Copy for Reverse<'_, T> {}
impl<T> Clone for Reverse<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Default for ReverseTape<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> ReverseTape<T> {
    /// Creates an empty tape. No storage is allocated until the first node.
    pub const fn new() -> Self {
        Self {
            nodes: RefCell::new(Vec::new()),
        }
    }

    fn record(&self, value: T, parents: [Option<(usize, T)>; 2]) -> Reverse<'_, T> {
        let mut nodes = self.nodes.borrow_mut();
        let index = nodes.len();
        nodes.push(Node { value, parents });
        Reverse { tape: self, index }
    }

    /// Records a new independent variable.
    pub fn variable(&self, value: T) -> Reverse<'_, T> {
        self.record(value, [None, None])
    }

    fn check(&self, x: Reverse<'_, T>) {
        assert!(
            ptr::eq(self, x.tape),
            "reverse variables belong to different tapes"
        );
    }
}

impl<T: Ring> ReverseTape<T> {
    /// Returns the vector-Jacobian product for the given (output, weight)
    /// pairs. Weights are treated as constants. Duplicate outputs accumulate
    /// and disconnected inputs have zero derivative. When requesting the
    /// derivative with respect to an intermediate node, its value is treated
    /// as independent for that component.
    ///
    /// # Panics
    ///
    /// Panics if any input or output belongs to a different tape.
    pub fn pullback(&self, outputs: &[(Reverse<'_, T>, T)], inputs: &[Reverse<'_, T>]) -> Vec<T> {
        fn accumulate<T: Ring>(slot: &mut Option<T>, x: T) {
            *slot = Some(match slot.take() {
                None => x,
                Some(sum) => sum + x,
            });
        }
        let nodes = self.nodes.borrow();
        let mut adjoints = vec![None; nodes.len()];
        for &(node, ref weight) in outputs {
            self.check(node);
            accumulate(&mut adjoints[node.index], weight.clone());
        }
        for (i, node) in nodes.iter().enumerate().rev() {
            // A disconnected computation may contain infinities. Skip it
            // entirely instead of multiplying its derivatives by zero.
            if let Some(seed) = adjoints[i].clone() {
                for (j, slope) in node.parents.iter().flatten() {
                    accumulate(&mut adjoints[*j], seed.clone() * slope.clone());
                }
            }
        }
        inputs
            .iter()
            .map(|&x| {
                self.check(x);
                adjoints[x.index]
                    .clone()
                    .unwrap_or_else(|| nodes[x.index].value.zero())
            })
            .collect()
    }
}

impl<'a, T: Ring> Reverse<'a, T> {
    /// Returns a copy of the primal value.
    pub fn value(self) -> T {
        self.tape.nodes.borrow()[self.index].value.clone()
    }

    /// Creates a new leaf independent of the current inputs.
    pub fn constant(self, value: T) -> Self {
        self.tape.variable(value)
    }

    /// Returns the derivatives of this value with respect to `inputs`.
    ///
    /// # Panics
    ///
    /// Panics if the inputs do not belong to this value's tape.
    pub fn gradient(self, inputs: &[Self]) -> Vec<T> {
        self.tape.pullback(&[(self, self.value().one())], inputs)
    }

    /// Raises to an unsigned integer exponent by repeated squaring.
    pub fn pow(self, mut n: u64) -> Self {
        if n == 0 {
            return self.constant(self.value().one());
        }
        let mut x = self;
        while n.is_multiple_of(2) {
            x = x * x;
            n >>= 1;
        }
        let mut result = x;
        while n > 1 {
            n >>= 1;
            x = x * x;
            if n & 1 == 1 {
                result = result * x;
            }
        }
        result
    }

    fn unary(self, value: T, slope: T) -> Self {
        self.tape.record(value, [Some((self.index, slope)), None])
    }

    fn binary(self, rhs: Self, f: impl FnOnce(T, T) -> (T, T, T)) -> Self {
        self.tape.check(rhs);
        let (value, dx, dy) = f(self.value(), rhs.value());
        self.tape
            .record(value, [Some((self.index, dx)), Some((rhs.index, dy))])
    }
}

impl<T: Ring> Add for Reverse<'_, T> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.binary(rhs, |x, y| {
            let (dx, dy) = (x.one(), y.one());
            (x + y, dx, dy)
        })
    }
}

impl<T: Ring> Sub for Reverse<'_, T> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.binary(rhs, |x, y| {
            let (dx, dy) = (x.one(), -y.one());
            (x - y, dx, dy)
        })
    }
}

impl<T: Ring> Neg for Reverse<'_, T> {
    type Output = Self;
    fn neg(self) -> Self {
        let x = self.value();
        let slope = -x.one();
        self.unary(-x, slope)
    }
}

impl<T: Ring> Mul for Reverse<'_, T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.binary(rhs, |x, y| (x.clone() * y.clone(), y, x))
    }
}

impl<T: Field> Div for Reverse<'_, T> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.binary(rhs, |x, y| {
            let value = x / y.clone();
            let dx = y.one() / y.clone();
            let dy = -value.clone() / y;
            (value, dx, dy)
        })
    }
}

#[cfg(feature = "float")]
impl Reverse<'_, crate::Float> {
    fn elementary(
        self,
        f: impl FnOnce(super::Dual<crate::Float>) -> super::Dual<crate::Float>,
    ) -> Self {
        let z = f(super::Dual::variable(self.value()));
        self.unary(z.value, z.derivative)
    }

    /// Exponential.
    pub fn exp(self) -> Self {
        self.elementary(|x| x.exp())
    }

    /// Natural logarithm.
    pub fn ln(self) -> Self {
        self.elementary(|x| x.ln())
    }

    /// Principal square root.
    pub fn sqrt(self) -> Self {
        self.elementary(|x| x.sqrt())
    }

    /// Sine in radians.
    pub fn sin(self) -> Self {
        self.elementary(|x| x.sin())
    }

    /// Cosine in radians.
    pub fn cos(self) -> Self {
        self.elementary(|x| x.cos())
    }

    /// Tangent in radians.
    pub fn tan(self) -> Self {
        self.elementary(|x| x.tan())
    }
}

/// Evaluates `f` once and computes its gradient in a single reverse pass.
/// Suitable for many inputs and one output. Each recorded operation uses
/// storage for its value and at most two partial derivatives. Construct
/// constants with [`Reverse::constant`] on any input. For a constant
/// function with no inputs, use [`ReverseTape`] directly.
///
/// ```
/// # #[cfg(feature = "rational")] {
/// use puremp::{Rational, dual::reverse_gradient};
/// let x = [2, 3].map(Rational::from);
/// let (value, grad) = reverse_gradient(|v| v[0].pow(2) * v[1] + v[0], &x);
/// assert_eq!(value, Rational::from(14));
/// assert_eq!(grad, [13, 4].map(Rational::from));
/// # }
/// ```
pub fn reverse_gradient<T: Ring>(
    f: impl for<'a> FnOnce(&[Reverse<'a, T>]) -> Reverse<'a, T>,
    x: &[T],
) -> (T, Vec<T>) {
    let tape = ReverseTape::new();
    let inputs: Vec<_> = x.iter().cloned().map(|v| tape.variable(v)).collect();
    let y = f(&inputs);
    (y.value(), y.gradient(&inputs))
}
