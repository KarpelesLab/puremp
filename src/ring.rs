//! The [`Ring`] abstraction: identities relative to a sample element.
//!
//! Generic containers such as `Poly` and `Matrix` need an additive zero
//! and, for identity matrices, a multiplicative one from the *same* ring
//! as the elements they hold.
//! For `Int`, `Rational` and `Float`, zero is a constant. For `ModInt`
//! (`ℤ/nℤ`) or `GfElement` (`GF(pᵏ)`), its construction requires the
//! modulus or the field.
//!
//! [`Ring`] takes `&self` as the context. The methods `a.zero()` and
//! `a.one()` return the additive and multiplicative identities of the
//! same ring as `a`. Types with canonical constants can also implement
//! the external `num-traits` traits `Zero` and `One`.

#![cfg_attr(
    feature = "int",
    doc = "\nSee [`ModInt`](crate::mod_int::ModInt) for modular arithmetic."
)]
#![cfg_attr(
    feature = "galois",
    doc = "\nSee [`GfElement`](crate::galois::GfElement) for finite extension fields."
)]
#![cfg_attr(
    feature = "poly",
    doc = "\nSee [`Poly::mul`](crate::poly::Poly::mul) for polynomial multiplication."
)]
#![cfg_attr(
    feature = "matrix",
    doc = "\nSee [`Matrix::mul`](crate::matrix::Matrix::mul) for matrix multiplication."
)]

use core::ops::{Add, Mul, Neg, Sub};

/// A ring: a type with `+ − ×` and additive/multiplicative identities that are
/// taken *relative to a sample element* (`&self`).
///
/// The sample preserves the modulus of a `ModInt` or the field of a
/// `GfElement`. Types with a single canonical zero and one ignore it.
pub trait Ring:
    Clone
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    /// The additive identity of the *same* ring as `self` (same modulus/field).
    fn zero(&self) -> Self;

    /// Return an additive identity when the type alone determines it.
    /// This makes products with an empty inner dimension possible for
    /// rings such as the integers and rationals. Leave this unset for
    /// types whose values carry a modulus, precision or other context.
    fn canonical_zero() -> Option<Self> {
        None
    }
    /// The multiplicative identity of the same ring as `self`.
    fn one(&self) -> Self;
    /// Whether `self` is the additive identity.
    fn is_zero(&self) -> bool;

    /// Whether this ring's `+`/`−`/`×` are *exact and associative*, so that a
    /// re-associating fast matrix multiply (Strassen–Winograd, which forms
    /// products of sums of blocks and recombines them in a different order) is
    /// **bit-identical** to the naive triple loop.
    ///
    /// The exact rings `Int` and `Rational` opt in. Rounding types such as
    /// `Float` keep the default `false`, so `Matrix::mul` uses the naive
    /// algorithm and preserves evaluation order.
    const REASSOCIATIVE: bool = false;

    /// Whether this ring's arithmetic is **exact** (no rounding), so that an
    /// algebraic algorithm whose mathematical result is *unique* — fast
    /// polynomial division (Newton) and the Half-GCD — is **bit-identical** to
    /// the schoolbook/Euclid reference it replaces.
    ///
    /// The exact rings `Int`, `Rational`, `ModInt` and `GfElement` opt in.
    /// Rounding types such as `Float` keep the default `false`, so `Poly`
    /// division and GCD use the schoolbook algorithm.
    const EXACT: bool = false;

    /// Optional fast dense-polynomial multiply hook, keyed on the coefficient
    /// type, letting `Poly::mul` route to a specialized
    /// algorithm that Rust's coherence rules forbid expressing as a `Poly<T>`
    /// override. The inputs are the two operands' coefficient slices (low-to-high,
    /// each trimmed with a nonzero leading term); the return value is the product
    /// coefficient vector (low-to-high). Returning `None` — the default — falls
    /// back to the generic Karatsuba/schoolbook path.
    ///
    /// Above a degree threshold, `Int` and `Rational` use Kronecker
    /// substitution. They pack coefficients into large integers, multiply
    /// once and unpack the exact product.
    #[cfg(feature = "alloc")]
    fn poly_mul(_a: &[Self], _b: &[Self]) -> Option<alloc::vec::Vec<Self>> {
        None
    }

    /// Optional fast characteristic polynomial in ascending order.
    /// Called for nonempty square matrices. Return `None` to use
    /// the division-free Samuelson–Berkowitz algorithm.
    #[cfg(feature = "matrix")]
    fn matrix_charpoly(_a: &crate::Matrix<Self>) -> Option<alloc::vec::Vec<Self>> {
        None
    }

    /// Optional dense product for a block of complete rows. The slices
    /// hold row-major matrices A, B, and the zero-initialized output.
    /// A has `inner` columns, B has `inner` rows and `cols` columns.
    /// All dimensions must be positive and lengths must match the shapes.
    /// Return `true` after filling every output entry, or `false` to
    /// leave the buffer unchanged and use the generic product.
    #[cfg(feature = "matrix")]
    fn matrix_mul_rows(
        _a: &[Self],
        _b: &[Self],
        _inner: usize,
        _cols: usize,
        _out: &mut [Self],
    ) -> bool {
        false
    }

    /// A cheap proxy for the *cost of multiplying two ring elements of roughly
    /// `self`'s magnitude* — for the arbitrary-precision integers/rationals, the
    /// operand's bit length.
    ///
    /// Strassen–Winograd trades one element multiply (per 8) for a handful of
    /// extra element additions and block allocations; that is a win only when a
    /// multiply is far dearer than an add, i.e. when the operands are large.
    /// `Matrix::mul` samples this on one entry to decide whether to use
    /// Strassen. The default `0` (a free multiply) selects the naive
    /// algorithm. Both paths produce the same result.
    fn multiply_cost_hint(&self) -> u64 {
        0
    }
}

#[cfg(feature = "int")]
impl Ring for crate::int::Int {
    #[cfg(feature = "matrix")]
    fn matrix_charpoly(a: &crate::Matrix<Self>) -> Option<alloc::vec::Vec<Self>> {
        crate::matrix::word::integers(a, false)
    }

    #[cfg(feature = "matrix")]
    fn matrix_mul_rows(
        a: &[Self],
        b: &[Self],
        inner: usize,
        cols: usize,
        out: &mut [Self],
    ) -> bool {
        crate::matrix::exact::integers(a, b, inner, cols, out);
        true
    }

    fn canonical_zero() -> Option<Self> {
        Some(Self::ZERO)
    }

    // Arbitrary-precision integer arithmetic is exact and associative.
    const REASSOCIATIVE: bool = true;
    const EXACT: bool = true;
    #[inline]
    fn multiply_cost_hint(&self) -> u64 {
        u64::from(self.bit_len())
    }
    #[cfg(feature = "poly")]
    fn poly_mul(a: &[Self], b: &[Self]) -> Option<alloc::vec::Vec<Self>> {
        crate::poly::kronecker_mul_int(a, b)
    }
    #[inline]
    fn zero(&self) -> Self {
        crate::int::Int::ZERO
    }
    #[inline]
    fn one(&self) -> Self {
        crate::int::Int::ONE
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::int::Int::is_zero(self)
    }
}

#[cfg(feature = "rational")]
impl Ring for crate::rational::Rational {
    #[cfg(feature = "matrix")]
    fn matrix_charpoly(a: &crate::Matrix<Self>) -> Option<alloc::vec::Vec<Self>> {
        crate::matrix::word::rationals(a, false)
    }

    #[cfg(feature = "matrix")]
    fn matrix_mul_rows(
        a: &[Self],
        b: &[Self],
        inner: usize,
        cols: usize,
        out: &mut [Self],
    ) -> bool {
        crate::matrix::exact::rationals(a, b, inner, cols, out);
        true
    }

    fn canonical_zero() -> Option<Self> {
        Some(Self::ZERO)
    }

    // Exact reduced fractions: addition and multiplication are exact/associative.
    const REASSOCIATIVE: bool = true;
    const EXACT: bool = true;
    #[inline]
    fn multiply_cost_hint(&self) -> u64 {
        // A rational multiply costs roughly both numerator and denominator
        // products (plus a gcd); size it by their combined bit length.
        u64::from(self.numerator().bit_len()) + u64::from(self.denominator().bit_len())
    }
    #[cfg(feature = "poly")]
    fn poly_mul(a: &[Self], b: &[Self]) -> Option<alloc::vec::Vec<Self>> {
        crate::poly::kronecker_mul_rational(a, b)
    }
    #[inline]
    fn zero(&self) -> Self {
        crate::rational::Rational::ZERO
    }
    #[inline]
    fn one(&self) -> Self {
        crate::rational::Rational::ONE
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::rational::Rational::is_zero(self)
    }
}

#[cfg(feature = "float")]
impl Ring for crate::float::Float {
    /// Zero at the same working precision as `self`.
    #[inline]
    fn zero(&self) -> Self {
        crate::float::Float::zero(self.precision())
    }
    /// One at the same working precision as `self`.
    #[inline]
    fn one(&self) -> Self {
        crate::float::Float::from_int(
            &crate::int::Int::ONE,
            self.precision(),
            crate::float::RoundingMode::Nearest,
        )
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::float::Float::is_zero(self)
    }
}

#[cfg(feature = "dyadic")]
impl Ring for crate::dyadic::Dyadic {
    #[inline]
    fn zero(&self) -> Self {
        crate::dyadic::Dyadic::zero()
    }
    #[inline]
    fn one(&self) -> Self {
        crate::dyadic::Dyadic::one()
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::dyadic::Dyadic::is_zero(self)
    }
}

#[cfg(feature = "decimal")]
impl Ring for crate::decimal::Decimal {
    #[inline]
    fn zero(&self) -> Self {
        crate::decimal::Decimal::zero()
    }
    #[inline]
    fn one(&self) -> Self {
        crate::decimal::Decimal::one()
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::decimal::Decimal::is_zero(self)
    }
}

#[cfg(feature = "int")]
impl Ring for crate::mod_int::ModInt {
    // Modular integer arithmetic is exact.
    const EXACT: bool = true;
    #[cfg(feature = "poly")]
    fn poly_mul(a: &[Self], b: &[Self]) -> Option<alloc::vec::Vec<Self>> {
        crate::poly::kronecker_mul_modint(a, b)
    }
    /// Zero in the same ring `ℤ/nℤ` as `self` (shares the modulus).
    #[inline]
    fn zero(&self) -> Self {
        self.of(crate::int::Int::ZERO)
    }
    /// One in the same ring `ℤ/nℤ` as `self` (shares the modulus).
    #[inline]
    fn one(&self) -> Self {
        self.of(crate::int::Int::ONE)
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::mod_int::ModInt::is_zero(self)
    }
}

#[cfg(feature = "galois")]
impl Ring for crate::galois::GfElement {
    // Finite-field arithmetic is exact.
    const EXACT: bool = true;
    #[cfg(feature = "poly")]
    fn poly_mul(a: &[Self], b: &[Self]) -> Option<alloc::vec::Vec<Self>> {
        crate::galois::gf_kronecker_mul(a, b)
    }
    /// Zero in the same field `GF(pᵏ)` as `self`.
    #[inline]
    fn zero(&self) -> Self {
        self.field().zero()
    }
    /// One in the same field `GF(pᵏ)` as `self`.
    #[inline]
    fn one(&self) -> Self {
        self.field().one()
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::galois::GfElement::is_zero(self)
    }
}

#[cfg(feature = "complex")]
impl<T: Ring> Ring for crate::complex::Complex<T> {
    fn canonical_zero() -> Option<Self> {
        let zero = T::canonical_zero()?;
        Some(Self::new(zero.clone(), zero))
    }

    // Exact exactly when the component ring is exact.
    const EXACT: bool = T::EXACT;
    /// Componentwise zero (`0 + 0·i`), each component in the same ring as
    /// `self`'s.
    #[inline]
    fn zero(&self) -> Self {
        crate::complex::Complex::new(self.re.zero(), self.im.zero())
    }
    /// The multiplicative identity `1 + 0·i`.
    #[inline]
    fn one(&self) -> Self {
        crate::complex::Complex::new(self.re.one(), self.im.zero())
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
}

#[cfg(feature = "poly")]
impl<T: Ring> Ring for crate::poly::Poly<T> {
    // A polynomial ring is exact exactly when its coefficient ring is.
    const EXACT: bool = T::EXACT;
    /// The zero polynomial.
    #[inline]
    fn zero(&self) -> Self {
        crate::poly::Poly::zero()
    }
    /// The constant polynomial `1` (its `1` drawn from a coefficient's ring).
    ///
    /// # Panics
    /// On the zero polynomial, which has no coefficient to source the ring from.
    fn one(&self) -> Self {
        crate::poly::Poly::constant(
            self.leading()
                .expect("Poly::one: the zero polynomial has no ring context")
                .one(),
        )
    }
    #[inline]
    fn is_zero(&self) -> bool {
        crate::poly::Poly::is_zero(self)
    }
}

/// An element of a (commutative) field: a [`Ring`] whose nonzero elements are
/// invertible (it also has division).
///
/// Caveat: `ModInt` is a genuine field only when its modulus is prime, and
/// `Float` only up to rounding. Both implement `Field` so the generic
/// linear-algebra / polynomial machinery can run over them, but it is the
/// caller's responsibility that the ring is actually a field (a prime modulus,
/// numerically well-conditioned data, …).
pub trait Field: Ring + core::ops::Div<Output = Self> {
    /// Whether inversion in this field is *cheap* relative to multiplication.
    ///
    /// For `Rational` a reciprocal is a near-free numerator/denominator swap, so
    /// algorithms that trade inversions for extra multiplications (e.g. Jacobian
    /// projective elliptic-curve arithmetic) do NOT pay off — the extra work on
    /// larger coordinates loses. For fields where inversion is a full algorithm
    /// (modular inverse in `ModInt`/`GfElement`, `Float` division) the default
    /// `false` is correct and such trades win. Only `Rational` overrides this.
    const CHEAP_INV: bool = false;

    /// The multiplicative inverse of `self`, or `None` when `self` is zero.
    fn inv(&self) -> Option<Self> {
        if self.is_zero() {
            None
        } else {
            Some(self.one() / self.clone())
        }
    }
}

#[cfg(feature = "rational")]
impl Field for crate::rational::Rational {
    // A rational reciprocal is just a num/den swap — cheaper than a multiply.
    const CHEAP_INV: bool = true;
}

#[cfg(feature = "float")]
impl Field for crate::float::Float {}

#[cfg(feature = "int")]
impl Field for crate::mod_int::ModInt {
    #[inline]
    fn inv(&self) -> Option<Self> {
        crate::mod_int::ModInt::inv(self)
    }
}

#[cfg(feature = "galois")]
impl Field for crate::galois::GfElement {
    #[inline]
    fn inv(&self) -> Option<Self> {
        crate::galois::GfElement::inv(self)
    }
}

#[cfg(feature = "complex")]
impl<F: Field> Field for crate::complex::Complex<F> {}

/// A **finite** field `GF(q)`: a [`Field`] that additionally exposes its size
/// `q` (the number of elements) and characteristic `p`.
///
/// This is the marker the generic Cantor–Zassenhaus factorizer
/// (`FactorOverField`, with the `poly` feature) keys on: the algorithm
/// needs the field order `q`, which only *finite* fields have. The infinite
/// fields (`Rational`, `Float`) deliberately do **not** implement it, so the
/// factorizer cannot be misapplied to them.
///
/// Caveat (as with [`Field`]): a [`ModInt`] is a genuine field only when its
/// modulus is prime — it is the caller's responsibility that the ring really is
/// a field.
///
/// [`ModInt`]: crate::mod_int::ModInt
#[cfg(feature = "int")]
pub trait FiniteField: Field {
    /// The field order `q`: the number of elements (`p` for the prime field
    /// `ℤ/pℤ`, `pᵏ` for `GF(pᵏ)`).
    fn order(&self) -> crate::int::Int;

    /// The characteristic `p` (a prime): the additive order of `1`.
    fn characteristic(&self) -> crate::int::Int;

    /// Maps an integer to a field element — a bijection of `[0, q)` onto the
    /// field (the index is first reduced modulo `q`). Lets generic code
    /// enumerate or randomly sample field elements without knowing the concrete
    /// representation. Takes `&self` for the field context (modulus/field data),
    /// not as a value to convert.
    #[allow(clippy::wrong_self_convention)]
    fn from_index(&self, index: &crate::int::Int) -> Self;
}

#[cfg(feature = "int")]
impl FiniteField for crate::mod_int::ModInt {
    /// The order equals the modulus `p` (a genuine field only when it is prime).
    #[inline]
    fn order(&self) -> crate::int::Int {
        self.modulus()
    }
    /// The characteristic equals the modulus `p`.
    #[inline]
    fn characteristic(&self) -> crate::int::Int {
        self.modulus()
    }
    #[inline]
    fn from_index(&self, index: &crate::int::Int) -> Self {
        self.of(index.clone())
    }
}

#[cfg(feature = "galois")]
impl FiniteField for crate::galois::GfElement {
    /// The order `pᵏ`.
    #[inline]
    fn order(&self) -> crate::int::Int {
        self.field().order()
    }
    /// The characteristic `p`.
    #[inline]
    fn characteristic(&self) -> crate::int::Int {
        self.field().characteristic()
    }
    /// Writes `index mod pᵏ` in base `p` (`k` little-endian digits) and reads the
    /// digits back as the coefficient vector of an element of `GF(pᵏ)`.
    fn from_index(&self, index: &crate::int::Int) -> Self {
        let field = self.field();
        let p = field.characteristic();
        let mut n = index.rem_euclid(&field.order());
        let mut digits = alloc::vec::Vec::with_capacity(field.degree());
        for _ in 0..field.degree() {
            digits.push(n.rem_euclid(&p));
            n = n.div_floor(&p);
        }
        field.element(&digits)
    }
}
