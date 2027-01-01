# puremp for Python

Python 3.10+ can use puremp's integers, fractions, binary floats, decimals,
complex numbers, intervals and exact rational matrices through the standard
library's `ctypes`. A platform wheel contains both the
wrapper and the Rust shared library. Download a matching wheel from the
[GitHub release](https://github.com/KarpelesLab/puremp/releases) or a
[wheel workflow run](https://github.com/KarpelesLab/puremp/actions/workflows/wheels.yml)
and install it with `python3 -m pip install /path/to/puremp-...whl`.

## Building from a checkout

Run `python3 -m pip install ./python` from the repository root with Cargo on
your PATH. Use `python3 -m pip wheel --no-deps ./python` to save the wheel.
The build uses the crate version from Cargo.toml. Build directly from the
complete Git checkout because the Rust sources live outside `python/`.

For arbitrary-precision arrays, install the optional NumPy dependency
with `python3 -m pip install './python[numpy]'`. The
[NumPy guide](NUMPY.md) shows how to preserve input precision and use
elementwise functions. The [Fourier guide](FFT.md) covers real and
complex transforms, periodic resampling and linear filtering. The
[machine learning guide](MACHINE_LEARNING.md) covers activations,
probabilities, gradients, normalization and attention.

The loader checks `PUREMP_LIBRARY` first, then the packaged library, then
the system library search path. Leave the variable unset when using the
bundled binary. `puremp.__version__` reports the loaded library version.

## Running from the source directory

To test a separate development build without installing the package, run
these commands from the repository root on Linux.

```sh
cargo rustc --lib --release --features ffi,parallel --crate-type cdylib
export PUREMP_LIBRARY="$PWD/target/release/libpuremp.so"
PYTHONPATH=python python3 -m unittest discover -s python/tests
PYTHONPATH=python python3 -m doctest python/README.md
```

On macOS, use `libpuremp.dylib`. On Windows, set `$env:PUREMP_LIBRARY` in
PowerShell to the full path of `puremp.dll`. Adjust the path if Cargo uses a
custom target directory.

## Native worker limits

Wheels enable the Rust `parallel` feature. The keyword-only `threads` setting
applies to `Float.sum`, `dot`, `weighted_sum`, `norm`, `logsumexp`,
`weighted_logsumexp`, `signed_logsumexp`, `mean`, `mean_square`, `root_mean_square`,
`FloatMatrix.matmul`, `stats.bootstrap_mean_interval` and all
[`lattice` operations](#integer-lattices). The default of
one uses the serial path. Zero chooses automatically. Larger limits include
the calling thread and require a threaded library. Small inputs can still
run serially. Python converts iterables before the native workers start.

```python
>>> from puremp import Float, FloatMatrix, parallel_threads
>>> parallel_threads() >= 1
True
>>> Float.dot([1, 2], [3, 4], precision=53, threads=0) == 11
True
>>> a = FloatMatrix([[1, 2], [3, 4]])
>>> a.matmul(a, threads=0)[1, 1] == 22
True

```

## Integer lattices

Supply one generator per row. Each coordinate can be a Python integer, an
`Int` or a decimal integer string. Vector results are tuples of `Int` values.
Use a `CvpPlan` to reduce the basis once and reuse it across searches.
The plan owns its data. Preprocessing and closest-vector searches accept
separate thread limits.

```pycon
>>> from puremp import lattice
>>> basis = [(3, 0), (0, 5), (6, 0)]
>>> lattice.closest_vector(basis, (4, 8))
(Int('3'), Int('10'))
>>> plan = lattice.CvpPlan(basis, threads=0)
>>> plan.closest_vectors([(4, 8), (-8, 1)], threads=0)
((Int('3'), Int('10')), (Int('-9'), Int('0')))
>>> plan.closest_vector((2, -6))
(Int('3'), Int('-5'))
>>> sum(x*x for x in lattice.shortest_vector(basis))
Int('9')
>>> len(lattice.lll_reduce_fp(basis)), len(lattice.bkz_reduce(basis, 2))
(2, 2)

```

Babai's nearest-plane method finds a nearby lattice vector without enumerating
candidates. It gives a closest vector for an orthogonal reduced basis. Use
`closest_vector` for an exact search on a general basis. Membership and
coordinate queries are exact and skip enumeration.

```pycon
>>> lattice.babai_nearest_plane(basis, (4, 8))
(Int('3'), Int('10'))
>>> plan.babai_nearest_plane((4, 8))
(Int('3'), Int('10'))
>>> lattice.lattice_contains(basis, (6, -5)), plan.contains((4, 8))
(True, False)
>>> lattice.lattice_coordinates(basis, (4, 8)) is None
True
>>> len(lattice.lattice_coordinates(basis, (6, -5)))
3
>>> rows = plan.reduced_basis()
>>> coords = plan.reduced_coordinates((6, -5))
>>> len(rows), len(coords)
(2, 2)
>>> tuple(sum(c * x for c, x in zip(coords, column)) for column in zip(*rows))
(Int('6'), Int('-5'))

```

`lattice_coordinates` returns one coefficient per original row. Dependent
rows can give several valid solutions. A plan's `reduced_coordinates` refer
to the independent rows returned by `reduced_basis()`. Both return `None`
when the target is outside the lattice and raise `ValueError` on a width
mismatch. A zero target has the empty solution `()` in an empty basis.

The certified floating-point LLL and BKZ reductions remove dependent rows.
`shortest_vector` returns `None` for the zero lattice. Tied searches return
one minimizing vector. A target must have the basis width, though an empty
basis accepts any width. Batch targets must form a rectangular array and
results preserve input order. Search time can grow exponentially with the
lattice rank or BKZ block size.

## Integers and exact fractions

`Rational` and `Float` parse decimal strings with an optional scientific
exponent of magnitude at most 65,536. Use a string to preserve the exact
decimal input before any rounding.

```pycon
>>> from puremp import Int, Rational
>>> n = Int("-7")
>>> divmod(n, 3)
(Int('-3'), Int('2'))
>>> print(n.div_trunc(3), n.rem_trunc(3))
-2 -1
>>> print(n / 3)
-7/3
>>> print(Int(12345).isqrt(), Int(42).gcd(12))
111 6
>>> print(pow(Int(7), 123, 19))
1
>>> print(Rational("0.1") + Rational(1, 5))
3/10
>>> Rational("1.25e-2") == Rational(1, 80)
True
>>> print(Rational(0.1))
3602879701896397/36028797018963968
>>> r = Rational(14, -21)
>>> r.as_integer_ratio()
(-2, 3)
>>> print(r.square(), r.reciprocal(), r ** -3)
4/9 -3/2 -27/8
>>> print(round(Rational("2.5")), round(Rational("1.245"), 2))
2 31/25

```

`Int` accepts a Python integer or decimal integer string. Use `int(n)` to
convert back. The operators `//`, `%` and `divmod` follow Python's floor
division convention. The methods `div_trunc` and `rem_trunc` expose the C
library's division toward zero. The `/` operator returns a reduced `Rational`.

For `Int`, exponents must be nonnegative. For ordinary powers they fit in 32
unsigned bits, extended to 64 bits for bases 0, 1 and −1. Modular powers accept
arbitrary-size exponents. For a negative modulus, `pow(n, e, m)` uses Python's
remainder convention and `n.modpow(e, m)` returns the nonnegative residue.

`Rational` accepts two integers, a single integer, a fraction or decimal
string, or a finite Python float. Passing a float preserves its exact binary
value. Use a decimal string to preserve decimal input. Calling `float(r)`
rounds to binary64 with ties to even.

The `numerator` and `denominator` properties return independent `Int` values.
Use `as_integer_ratio()` for a pair of Python integers. `int`, `math.trunc`,
`math.floor`, `math.ceil` and `round` convert directly to Python integers.
Passing a decimal place count to `round` gives a reduced fraction. Ties go
to the even neighbor at the requested scale. Powers accept signed 32-bit
exponents. Each fraction component for a power must fit in 2³² − 1 bits.
A negative power or reciprocal of zero raises `ZeroDivisionError`.

## Binary floats

```pycon
>>> from puremp import Float, RoundingMode
>>> x = Float("0.1", precision=80)
>>> x.precision
80
>>> print(Float(2, 100).sqrt().to_string(20))
1.41421356237309504880
>>> print(Float(5).div(4, precision=2, rounding=RoundingMode.TOWARD_POSITIVE))
1.5
>>> print(Float(1, 100).tan().to_string(15))
1.557407724654902
>>> Float.from_exact_string(x.to_exact_string()) == x
True

```

`Float(value, precision, rounding)` accepts integers, fractions, Python
floats, other `Float` values and strings accepted by `Rational`. Precision
counts binary bits and defaults to 53 or the input `Float`'s precision.
The operators `+`, `-`, `*` and `/` use the larger precision of two `Float`
operands. When mixing with an integer or a Python float, the result uses the
`Float` operand's precision. The conversion of the other operand is exact.

Use `add`, `sub`, `mul` or `div` to specify the output precision and rounding.
The methods `sqrt`, `ln`, `exp`, `sin`, `cos`, `tan` and `Float.pi` take the same
optional arguments. Angles are in radians. `RoundingMode.NEAREST` is the default
and breaks ties to even. Other directions are `TOWARD_ZERO`, `TOWARD_POSITIVE`,
`TOWARD_NEGATIVE` and `AWAY_FROM_ZERO`.

For an integer power, `powi` accepts any signed 64-bit exponent.
For an exact rational exponent use `pow_ratio(n, d)` with a signed
64-bit numerator and a positive 32-bit denominator. A negative base
requires an odd denominator after reduction. Both methods also
enclose powers of a real interval.

```pycon
>>> from puremp import Float, Interval
>>> Float(-8, 96).pow_ratio(-4, 6) == 0.25
True
>>> value = Interval(-8, 27, 96).pow_ratio(2, 3)
>>> value.lower == 0 and value.upper == 9
True

```

For finite inputs use `checked_add`, `checked_sub`, `checked_mul`,
`checked_div`, `checked_round` or `checked_sqrt`. The same prefix is
available for `ln`, `exp`, `sin`, `cos` and `tan`. These methods raise
`ValueError` on invalid inputs or failure to certify the result.

`Float.sum(values)` and `Float.dot(xs, ys)` round once after exact
accumulation. They accept finite floats and integers, including iterators.
The default precision is the largest converted operand precision, or 53
bits for empty inputs. A dot product requires equal lengths.

```pycon
>>> big = 2**1000
>>> Float.sum([big, 1, -big], precision=53) == 1
True
>>> Float.dot([big + 1, -big], [big - 1, big], precision=53) == -1
True
>>> Float(-32).rootn(5) == -2
True

```

`x.add_sub(y)` returns both the sum and the difference in that order.
`Float.weighted_sum(values, weights)` uses the same one-rounding rule
as `dot`. `Float.norm(values)` rounds the Euclidean length once.
`Float.mean`, `Float.mean_square` and `Float.root_mean_square` also
round once. They require a nonempty iterable of finite values. The
default precision is the largest input precision. For small integers,
pass an explicit precision to retain more than a few bits.
`Float.logsumexp(values)` takes a nonempty iterable. Use `x.logaddexp(y)`
for two terms, `x.logsubexp(y)` for ln(exp(x) − exp(y)) at x > y,
`x.log1mexp()` for ln(1 − exp(x)) at x < 0 and `erfcx()`
for the scaled complementary error function.

For S = Σ wᵢ exp(xᵢ), `Float.weighted_logsumexp(values, weights)`
returns ln S for S > 0. `Float.signed_logsumexp(values, weights)`
returns `(ln_abs, sign)` for either sign and `None` for exact cancellation.
The weights may be negative. Both iterables must have the same length.

```pycon
>>> from puremp import Float
>>> v, sign = Float.signed_logsumexp([10000, 2, 10000], [1, -1, -1], 96)
>>> v == 2 and sign == -1
True
>>> Float.signed_logsumexp([1, 1], [1, -1]) is None
True

```

`x.frexp()` gives a fraction and integer exponent for exact binary scaling.
`fmod` uses the truncated quotient, while `remainder` uses the nearest
integer quotient with ties to even. `remquo` also returns the signed low
31 bits of that quotient. The methods `sin_cospi`, `tanpi`, `asinpi`,
`acospi`, `atanpi` and `atan2pi` use half turns.

```pycon
>>> f, e = Float(-12, 120).frexp()
>>> f.ldexp(e) == -12
True
>>> Float(7).remquo(2) == (-1, 4)
True
>>> Float.norm([3, 4, 12], 80) == 13
True
>>> Float.mean([4, 3.5, Float(1).ldexp(-5000)], 2) == 3
True
>>> Float.mean_square([1, 7], 80) == 25 and Float.root_mean_square([1, 7], 80) == 5
True
>>> Float(0.5).sin_cospi() == (1, 0)
True

```

`ln`, `exp`, `sin`, `cos` and `tan` raise `ArithmeticError` on exponent overflow
or when rounding cannot be certified within the requested precision plus
65,536 working bits, capped at 2³⁰ − 1 bits. Special results such as
`Float(0).ln()` (negative infinity) remain `Float` values.
Older shared libraries without `puremp_float_tan` still load. Calling
`Float.tan()` with one raises `NotImplementedError`. Rebuild the library
or install a matching wheel to enable tangent.

`str(x)` uses a short decimal representation for ordinary values. When the
precision or absolute stored binary exponent exceeds 4096, it uses the exact
encoding to avoid expanding the decimal representation. `x.to_string(places)`
requests fixed decimal places with half-up rounding and requires an absolute
stored exponent below 2³². Use `to_exact_string()` and `from_exact_string()`
for a lossless exchange including precision, signed zero and special values.

## Decimals

```pycon
>>> from puremp import Decimal, Rounding
>>> price = Decimal("19.99")
>>> print(price * 3)
59.97
>>> print(price.div(3, digits=5))
6.6633
>>> print(price.div_quantized(3, exponent=-2))
6.66
>>> print(Decimal("1.225").quantize(-2, Rounding.HALF_UP))
1.23

```

`Decimal` accepts integers and decimal strings including scientific notation.
Use `+`, `-`, `*` and nonnegative integer powers for exact arithmetic.
Division requires an explicit precision. `div` and `sqrt` take significant
decimal digits. `quantize` and `div_quantized` round once to a multiple of
10 raised to a signed 64-bit exponent. For cents, use exponent −2.

The default `Rounding.HALF_EVEN` rounds to nearest with ties to even.
`HALF_UP` and `HALF_DOWN` direct ties away from or toward zero. `CEILING`
and `FLOOR` round toward positive or negative infinity. `UP` rounds away from
zero and `DOWN` truncates. Use `to_scientific_string()` to retain the exact
scale, including trailing zeros and positive exponents. `str(x)` switches to
scientific notation when the absolute scientific exponent exceeds 10,000.

## Complex numbers

```pycon
>>> from puremp import Complex
>>> z = Complex(3, 4, precision=100)
>>> print(z.real, z.imag, abs(z))
3 4 5
>>> print(z.sqrt(), z.conjugate())
(2+1j) (3-4j)
>>> z * z.conjugate() == 25
True

```

`Complex(real, imag, precision)` accepts two finite values understood by
`Float`, or a single Python complex number. The two components use the
same precision, defaulting to the largest input `Float` precision or 53
bits. Arithmetic uses `+`, `-`, `*` and `/`. The principal square root
respects a negative imaginary zero on the negative real axis.
`complex(z)` converts both components to Python binary64 floats.

Use `z.mul(w)`, `z.div(w)` or `z.fma(w, t)` for a product, quotient or
fused multiply-add with one rounding per component. These methods and
the reductions below take optional `precision` and `rounding` arguments.
`Complex.dot` multiplies corresponding entries directly.
`Complex.inner_product` conjugates the first vector. `norm` and
`squared_norm` each return a real `Float`.

```pycon
>>> z.fma(1-2j, -11+2j, precision=2) == 0
True
>>> Complex.dot([z], [z]) == -7+24j
True
>>> Complex.inner_product([z], [z]) == Complex.squared_norm([z]) == 25
True
>>> Complex.sum([z, z.conjugate()]) == 6 and Complex.norm([z]) == 5
True

```

## Exact special values and zeta functions

`Rational.bernoulli_numbers(n)` returns all values from B₀ through Bₙ with
B₁ = −1/2. For one index use `Rational.bernoulli(n)` or the signed
`Int.euler_number(n)`. The polynomial methods evaluate at the receiver.
The nonpositive zeta methods take a nonnegative index n and evaluate at −n.

```pycon
>>> from puremp import Int, Rational, Float, Complex, RoundingMode
>>> Rational.bernoulli_numbers(3)
(Rational('1'), Rational('-1/2'), Rational('1/6'), Rational('0'))
>>> a = Rational(1, 3)
>>> a.bernoulli_polynomial(2), a.euler_polynomial(2)
(Rational('-1/18'), Rational('-2/9'))
>>> a.hurwitz_zeta_at_nonpositive(1), Rational.riemann_zeta_at_nonpositive(3)
(Rational('1/36'), Rational('1/120'))
>>> Int(10).power_sum(3), Int.ramanujan_tau(6)
(Int('3025'), Int('-6048'))

```

`Float` and `Complex` provide `riemann_zeta`, `zeta_derivative`,
`zeta_log_derivative`, `zeta_regularized` and
`zeta_regularized_derivative`. The logarithmic derivative returns
ζ′(s)/ζ(s), raising `ValueError` at zeros and poles. Regularization
subtracts 1/(s−1) before evaluation or differentiation and includes s=1.
The matching `hurwitz_zeta` family takes a positive real shift. Passing a
`Rational` keeps that shift exact. Derivatives are with respect to s.

```pycon
>>> p = 128
>>> Float(-1, 8).hurwitz_zeta(a, p) == Float(Rational(1, 36), p)
True
>>> Float(1).zeta_regularized() == Float.euler_gamma()
True
>>> s = Complex(1, 1, precision=p)
>>> s.riemann_xi() == (1-s).riemann_xi()
True
>>> Float(1).dirichlet_eta(3, RoundingMode.TOWARD_POSITIVE) == 0.75
True
>>> Float(14).hardy_z() < 0 < Float(15).hardy_z()
True

```

Both types also implement `dirichlet_eta`, `dirichlet_beta` and the entire
`riemann_xi`. Use `dirichlet_eta_derivative`, `dirichlet_beta_derivative`
and `riemann_xi_derivative` for the first derivatives. The derivative of
xi vanishes at 1/2. For real ordinates use `riemann_siegel_theta`
and `hardy_z`. A `Complex` argument also provides `digamma`,
`polygamma(order)`, `gamma_r`, `gamma_c` and `completed_zeta`.
For the first derivatives use `gamma_r_derivative`, `gamma_c_derivative`
and `completed_zeta_derivative`. The completed derivative stays finite
at the negative even integers where zeta has trivial zeros.
These methods accept a bit precision and a `RoundingMode`. Domain
errors, poles and failures to certify rounding within the native work
limits raise `ValueError`.

`Float.stieltjes(n)` returns γₙ for 0 ≤ n ≤ 256. Use
`Float.stieltjes_constants(n)` for the whole tuple from γ₀ through γₙ.
Pass a positive shift as `a=` for generalized constants. A `Rational`
shift stays exact. The convention is ζ(1+z,a) = 1/z + ∑ γⱼ(a) (−z)ʲ/j!.

```pycon
>>> Float.stieltjes(0, 96) == Float.euler_gamma(96)
True
>>> g0, g1 = Float.stieltjes_constants(1, 128, a=a)
>>> -g1 == Float(1, 128).hurwitz_zeta_regularized_derivative(a)
True

```

## Dirichlet characters and L-functions

A character holds one exact period. Use `principal(q)` for the principal
character or `quadratic(D)` for the Kronecker symbol (D/n). For general
characters give an exponent for each residue starting at zero. An exponent
e encodes exp(2πi e/order) and `None` encodes zero. The constructor checks
multiplicativity and reduces the order.

```pycon
>>> from puremp import DirichletCharacter, Float, Complex
>>> chi = DirichletCharacter.from_exponents(5, 4, [None, 0, 1, 3, 2])
>>> chi(2) == 1j and chi(-2) == -1j
True
>>> (chi ** 2).real_value(2), (chi * chi.conjugate()).is_principal
(-1, True)
>>> chi.jacobi_sum(chi) == -1 - 2j
True
>>> beta = DirichletCharacter.quadratic(-4)
>>> beta.induce(8).conductor, beta.induce(8).primitive() == beta
(4, True)
>>> beta.l_at_nonpositive(2)
Rational('-1/2')
>>> beta.l(2, precision=128) == Float.catalan(128)
True
>>> beta.l(Complex(1, 1)) == Complex(1, 1).dirichlet_beta()
True
>>> beta.completed_l(1) == beta.root_number() == 1
True
>>> beta.l_log_derivative(1) == 0.24560958477731418
True
>>> DirichletCharacter.principal(1).l_log_derivative(s) == s.zeta_log_derivative()
True

```

`l(s)`, `l_derivative(s)` and `l_log_derivative(s)` return a `Float`
when both the input and the character are real.
`l_log_derivative(s)` evaluates L′(s,χ)/L(s,χ). This sign is the
opposite of the weighted prime-power series encoded by
`DirichletSeries.log_derivative_coefficients()`.
A complex input or nonreal character gives
a `Complex`. Use `completed_l(s)` for the complex completion and
`completed_l_derivative(s)` for its derivative. These calls default
to the input precision or 53 bits for Python numbers.
Pass a `Float` or `Complex` to control the precision of the input.
`gauss_sum()`, `gauss_sum_at(k)`, `jacobi_sum(other)` and the primitive
`root_number()` also accept precision and rounding arguments.

For exact arithmetic, `l_at_nonpositive(n)` returns the rational L(−n,χ)
of a real character. For any character, `l_at_nonpositive_coefficients(n)`
and `jacobi_sum_coefficients(other)` return coefficients in ascending
powers of the corresponding root of unity. The Jacobi sum uses the least
common multiple of the character orders.

Character sums accept arbitrary nonnegative integer endpoints. For
real characters `summatory(N)` returns the exact sum over 1 through N.
For any character `summatory_coefficients(N)` counts occurrences of
each root of unity in exponent order. Use `complex_summatory(N)` for
the rounded sum. Complete periods cancel for nonprincipal characters.

```pycon
>>> beta.summatory(10**100 + 1) == 1
True
>>> chi.summatory_coefficients(7) == (2, 2, 1, 1)
True
>>> chi.complex_summatory(5 * 2**4096 + 2, precision=120) == 1 + 1j
True

```

### Pole subtraction and certified zeros

`l_residue()` is exact. `l_laurent(n)` returns the regular coefficients
of powers zero through n of s−1, so the first two entries give the finite
part and the derivative after pole subtraction. Periodic series and
quadratic zeta functions expose these coefficients as `laurent(n)`.

```pycon
>>> principal = DirichletCharacter.principal(6)
>>> str(principal.l_residue())
'1/3'
>>> principal.l_laurent(1) == (principal.l_regularized(1), principal.l_regularized_derivative(1))
True

```

For a primitive character, `hardy_z_and_derivative(t)` shares the sum for
the real Hardy function and its height derivative. Use `hardy_z_zeros`
to isolate all simple zeros on the line in a window within [−65536, 65536].
The independent count across the full strip includes multiplicities.
When the counts agree, the brackets account for all nontrivial zeros
in that window. An unresolved search raises `ValueError`.

```pycon
>>> from puremp import Interval
>>> window = Interval(0, 16, 90)
>>> roots = beta.hardy_z_zeros(window, 1e-18)
>>> len(roots), beta.critical_strip_zero_count(window)
(3, 3)
>>> 0 in beta.hardy_z_interval(roots[0])
True
>>> Float(16).zeta_zero_count()
1

```

Use `ZeroTable` for repeated spectral sums. Zeta uses positive heights.
Pass `character=chi` to either constructor for signed ordinates of
a primitive character. `from_brackets` verifies each saved interval
and `certified_through` checks completeness with a separate strip count.
Use `a.merged(b)` to [combine disjoint verified ranges](../docs/explicit_formula.md#combining-verified-ranges)
for the same function. The returned table retains the larger certified cutoff.

```pycon
>>> from puremp import ZeroTable
>>> table = ZeroTable.isolate(Interval(0, 30, 96), "1e-18")
>>> verified = ZeroTable.from_brackets(table).certified_through(30)
>>> len(verified), len(verified.landau_coefficients(2, 4, 30))
(3, 4)
>>> len(verified.compare_powers(sigma=6, first=2, last=8, through=512))
7
>>> terms = verified.compare(sigma=6, power=5, through=512)
>>> 0.00005849 < terms.intersection().real.lower < 0.00005850
True

```

The Landau methods enclose finite sums. The smoothed comparison bounds
both infinite remainders. See [Zeros and prime powers](../docs/explicit_formula.md)
for the formulas and normalization.

To [bound an individual coefficient](../docs/coefficient_recovery.md),
cache the table's remaining mass once. The default spline order
uses the certified height. At a prime power, `identify_prime_power`
returns an exact phase, zero, or `None` when the enclosure is too wide.

```pycon
>>> t = ZeroTable.isolate(Interval(0, 128, 96), "1e-19", 4096)
>>> plan = t.certified_through(128).mangoldt_plan()
>>> plan.recover(4).identify_prime_power(2)
RootOfUnity(exponent=0, order=1)
>>> plan.recover(6).certifies_zero()
True
>>> plan.recover(2, 14).zero_tail < 1e-6
True

```

Use `identify()` when the prime is unknown. The result is `None`
if the enclosure leaves several possibilities. For a guaranteed
decision use `resolve`, which falls back to arithmetic and records
the source. To skip the spectral calculation use `von_mangoldt(m)`
or `chi.von_mangoldt(m)` directly.

```pycon
>>> from puremp import von_mangoldt
>>> v = plan.recover(4).identify()
>>> v.source, v.prime, v.power
('spectral', 2, 2)
>>> v = plan.resolve(729)
>>> v.source, v.prime, v.power
('arithmetic', 3, 6)
>>> v.enclosure(96).real.upper < 1.099
True
>>> von_mangoldt(36).phase
0

```

## Periodic Dirichlet series

`PeriodicDirichletSeries` takes one period a(1), …, a(q) of an infinite
Dirichlet series F(s), with 1 ≤ q ≤ 65536. Each coefficient may be a
rational number, a pair of rational real and imaginary parts or a Python
`complex`. Binary floats are converted to their exact binary fractions.
You can also pass a real or quartic character to `from_character`.

```pycon
>>> from puremp import PeriodicDirichletSeries
>>> eta = PeriodicDirichletSeries([1, -1, 1, -1])
>>> eta.period, eta[10**100], eta.residue
(2, Rational('-1'), Rational('0'))
>>> eta.value_at_nonpositive(0)
Rational('1/2')
>>> v, d = eta.value_and_derivative(1, 96)
>>> v == Float(1, 96).dirichlet_eta() and d == eta.derivative(1, 96)
True

```

`coefficients()` returns one shortest period. Indexing accepts any
positive integer. Exact results are `Rational` for real periods and
pairs of `Rational` otherwise. `value_at_nonpositive(n)` computes F(−n)
for 0 ≤ n ≤ 512 within the [work limits](../docs/periodic_dirichlet.md).

`value(s)` and `derivative(s)` return a `Float` for real inputs and real
periods, or a `Complex` otherwise. `value_and_derivative(s)` computes
both with shared work. The residue R at s = 1 equals the mean of the
coefficients. Use `regularized(s)`, `regularized_derivative(s)` and
`regularized_and_derivative(s)` for F(s) − R/(s−1) and its derivative,
including the finite parts at the pole.

```pycon
>>> g = PeriodicDirichletSeries([(1, 1), (-1, 1)])  # eta(s) + i zeta(s)
>>> g.residue
(Rational('0'), Rational('1'))
>>> value, slope = g.regularized_and_derivative(1, 96)
>>> value.imag == Float.euler_gamma(96) and slope.imag == -Float.stieltjes(1, 96)
True

```

## Euler factors and Dirichlet series

Use [Weil–Deligne parameters](../docs/weil_deligne.md) for local
operations involving ramification or monodromy. For instance, a
quadratic character ramified at 2 has no invariant line there until
it is tensored with itself.

```pycon
>>> from puremp import DirichletCharacter, WeilDeligne
>>> v = DirichletCharacter.quadratic(8).weil_deligne(2)
>>> v.conductor_exponent, v.local_degree, v.tensor(v).local_degree
(3, 0, 1)
>>> m = WeilDeligne.multiplicative(5)
>>> m.symmetric_power(3).blocks[0].length
4
>>> m.exterior_power(2) == m.determinant()
True

```

For [finite inertia matrices](../docs/finite_inertia.md), give one
matrix for each label in `group.generators`. Here geometric
Frobenius exchanges the two nontrivial characters of a tame group
of order three. Omitting the monodromy matrix sets it to zero.

```pycon
>>> from puremp import InertiaGroup, MatrixWeilDeligne
>>> group = InertiaGroup.tame(2, 3)
>>> group.generators, group.frobenius
((1,), (0, 2, 1))
>>> v = MatrixWeilDeligne(group, [[1, -1], [0, -1]], generators=[[[0, -1], [1, -1]]])
>>> v.local_degree, v.tensor(v).euler_denominator()
(0, (Rational('1'), Rational('0'), Rational('-1')))
>>> v.tensor(v).break_profile()
((Rational('-1'), 2), (Rational('0'), 2))
>>> invariants, tame = v.tensor(v).break_decomposition()
>>> invariants.parameter.euler_denominator() == v.tensor(v).euler_denominator()
True
>>> (tame.projector() @ invariants.basis).rank() == 0
True

```

For a nonabelian group, `InertiaGroup(p, table, frobenius, depths)`
takes a multiplication table, a permutation, and the last lower
ramification index of each nonidentity element. Label the identity
zero and give it depth zero. The result of `euler_denominator()`
can be fractional. Use `euler_factor()` when it is integral.
`monodromy_primitives()` gives pairs of Jordan length and
[quotient action](../docs/finite_inertia.md#monodromy-by-jordan-length)
on the kernel ends of chains of that length.

`EulerFactor([1, c1, ...])` represents the reciprocal of the polynomial
1 + c1 X + … . You can also build one from integer parameters, a square
matrix, a Hecke eigenvalue or a real character. Use `direct_sum`,
`tensor`, `symmetric_power`, `exterior_power` and `twist` to combine them.

```pycon
>>> from puremp import DirichletSeries, EulerFactor, EulerProductPlan
>>> f = EulerFactor.from_parameters([2, 3])
>>> f.polynomial(), f.coefficients(2)
((Int('1'), Int('-5'), Int('6')), (Int('1'), Int('5'), Int('19')))
>>> f == EulerFactor.from_matrix([[2, -17], [0, 3]])
True
>>> f.tensor(f) == f.symmetric_power(2).direct_sum(f.exterior_power(2))
True
>>> EulerFactor.from_power_sums(f.power_sums(f.degree)) == f
True
>>> f.scale_parameters(-2) == EulerFactor.from_parameters([-4, -6])
True
>>> f.base_change(2).substitute_power(2).polynomial() == (1, 0, -13, 0, 36)
True

```

`base_change(d)` raises each parameter to power d. At an unramified
place of residue degree d, `substitute_power(d)` then expresses the
result in the variable of the underlying rational prime.

Use `coefficient(j)` and `power_sum(j)` for a single term at any unsigned
64-bit index, subject to the size of the intermediate integers.

```pycon
>>> split = EulerFactor.from_parameters([1, 1])
>>> split.coefficient(10**12), split.power_sum(10**12)
(Int('1000000000001'), Int('2'))

```

For a partition given by weakly decreasing row lengths, `schur_trace`
evaluates the Schur polynomial on the local parameters. `schur_functor`
builds the full factor. Trailing zeros are allowed. For example, shape
(2, 1) on parameters 2 and 3 has weights 2²·3 and 2·3².

```pycon
>>> f.schur_trace([2, 1])
Int('30')
>>> f.schur_functor([2, 1]) == EulerFactor.from_parameters([12, 18])
True
>>> g = EulerFactor([1, -2, 3, -5])
>>> hook = g.schur_functor([2, 1])
>>> hook.degree
8
>>> g.tensor(g.symmetric_power(2)) == g.symmetric_power(3).direct_sum(hook)
True

```

A `DirichletSeries` stores integer coefficients a(1) through a(N).
Indexing uses these **one-based** indices. Iteration yields the same
coefficients in order. Multiplication is Dirichlet convolution and the
two bounds must match. Inversion and negative powers require a(1) = ±1.

```pycon
>>> zeta = DirichletSeries.zeta(10)
>>> zeta ** 2 == DirichletSeries.divisor_sigma(0, 10)
True
>>> zeta * (zeta ** -1) == DirichletSeries.unit(10)
True
>>> a = zeta * zeta.twist(beta)
>>> [int(x) for x in a]
[1, 1, 0, 1, 2, 0, 0, 1, 1, 2]
>>> a[5], a.summatory(10)
(Int('2'), Int('9'))

```

An Euler product accepts ordered (prime, factor) pairs, one per prime
through N. For repeated expansions at one bound, reuse an
`EulerProductPlan`. A multiplicative series can also export the known
part of its product to a `Matrix` with rows [p, 1, c1, …] padded on the
right with zeros. Only prime powers through N determine the recovered
coefficients. `coefficient_matrix()` copies the series into one row.

```pycon
>>> plan = EulerProductPlan(10)
>>> tau = plan.expand((p, EulerFactor.ramanujan(p)) for p in [2, 3, 5, 7])
>>> tau == DirichletSeries.ramanujan_tau(10)
True
>>> tau[6], tau.is_multiplicative
(Int('-6048'), True)
>>> plan.expand(a.to_euler_product()) == a
True

```

### Large summatory functions

The class methods `divisor_count_summatory(n)` and
`divisor_sigma_summatory(k, n)` group terms by their quotients.
For repeated Möbius and totient sums, `MertensPlan` reuses a sieve
through a fixed upper bound of at most 2⁴⁰.

```pycon
>>> from puremp import DirichletSeries, MertensPlan
>>> DirichletSeries.divisor_count_summatory(10**12) == 27785452449086
True
>>> plan = MertensPlan(10**6)
>>> plan.mertens_and_totient(10**6) == (212, 303963552392)
True
>>> plan.mertens(1000) == DirichletSeries.mertens(1000)
True

```

### Finite sums and error bounds

Use `partial_sum_at_integer(s)` for the exact rational sum of
a(n)n^(−s) over the known terms. `partial_sum(s)` returns a rounded
`Float` or `Complex`. Use `partial_sum_derivative(s)` for the finite
derivative, with an extra factor −ln n on each term.
For multiplicative data with a(1) = 1,
`log_derivative_coefficients()` gives the coefficients of −F′/F
after removing the factor log(p) at every prime power pʲ.

```pycon
>>> z = DirichletSeries.zeta(4)
>>> z.partial_sum_at_integer(1)
Rational('25/12')
>>> z.partial_sum(0.5, precision=100).precision
100
>>> traces = z.log_derivative_coefficients()
>>> DirichletSeries.from_log_derivative_coefficients(traces) == z
True

```

For an infinite series, supply a valid bound |a(n)| ≤ C nᵏ for
**every omitted term**. Then `enclose_sum(s, bound=C, growth=k)`
includes the possible tail for Re(s) > k+1. The default growth is
zero. With C = 0 the result encloses just the finite polynomial.
Real inputs give an `Interval` and complex inputs a `ComplexInterval`
with two interval fields, `real` and `imag`. Use `enclose_sum_derivative`
with the same bound on the original coefficients to enclose the derivative.

```pycon
>>> z = DirichletSeries.zeta(100)
>>> Float(2, 140).riemann_zeta() in z.enclose_sum(2, bound=1, precision=96)
True
>>> Float(2, 140).zeta_derivative() in z.enclose_sum_derivative(2, bound=1, precision=96)
True
>>> box = z.enclose_sum(2 + 3j, bound=1, precision=96)
>>> value = Complex(2, 3, 140).riemann_zeta()
>>> value.real in box.real and value.imag in box.imag
True

```

## Quadratic fields

Pass the fundamental discriminant D with |D| ≤ 65,536 to
`QuadraticZeta`. The field ℚ(i) has D = −4. Its Dedekind zeta is the
product of the Riemann zeta function and Dirichlet beta.

```pycon
>>> from puremp import QuadraticZeta, Float, Rational
>>> k = QuadraticZeta(-4)
>>> k.character == DirichletCharacter.quadratic(-4)
True
>>> k.coefficients(10).coefficient(5) == 2
True
>>> k.coefficient_from_prime_powers([(2, 7), (3, 2), (5, 2**64 - 1)]) == 2**64
True
>>> k.summatory(10) == 9
True
>>> k.zeta_at_nonpositive(0) == Rational(-1, 4)
True
>>> k.residue(100) == Float.pi(100) / 4
True
>>> QuadraticZeta(5).completed_zeta(-2) == QuadraticZeta(5).completed_zeta(3)
True

```

`coefficients(N)` returns a `DirichletSeries` counting ideals of each
positive norm through N ≤ 2²⁰. `summatory(N)` counts the ideals directly
for N ≤ 2⁴⁸. `euler_factor(p)` gives the local factor at a prime.

For one norm, `coefficient_from_prime_powers(factors)` accepts an iterable
of up to 2²⁰ pairs `(prime, exponent)` of unsigned 64-bit integers. Supply
strictly increasing primes and positive exponents. The empty iterable
represents norm one. The result is an exact `Int`.

`zeta(s)` and `zeta_derivative(s)` return a `Float` for real arguments
and a `Complex` for complex arguments. At the pole s = 1 use `residue()`,
`finite_part()` and `euler_kronecker()` to get the leading coefficient,
constant term and their ratio (constant term divided by residue).
`completed_zeta(s)` includes the archimedean factors and has poles at
0 and 1. `xi(s)` multiplies the completion by s(s−1)/2 and evaluates
the limits at both poles. Use `completed_zeta_derivative(s)` and
`xi_derivative(s)` for the first derivatives, which change sign under
reflection. All four methods return a `Complex`.

```pycon
>>> k = QuadraticZeta(5)
>>> k.completed_zeta_derivative(-2) == -k.completed_zeta_derivative(3)
True
>>> k.xi_derivative(0) == -k.xi_derivative(1)
True

```

## Modular forms and critical L-values

Index a `QExpansion` by its actual exponent. The known range runs from
`first_exponent` through `through`, inclusive. The Laurent expansion of
j starts at −1. Terms beyond the upper bound are unknown, so multiplication
by a pole can reduce the number of known coefficients.

```pycon
>>> from puremp import QExpansion, ModularFormBasis, LevelOneCuspForm
>>> j = QExpansion.j_invariant(5)
>>> j[-1], j[0], j[1], (j*j).through
(Rational('1'), Rational('744'), Rational('196884'), 4)
>>> e4, e6 = (QExpansion.eisenstein(k, 24) for k in (4, 6))
>>> delta = QExpansion.discriminant(24)
>>> e4 * e4 * e4 - e6 * e6 == 1728 * delta
True
>>> e4.rankin_cohen(e6, 4, 6, 1) == -3456 * delta
True
>>> delta.hecke(12, 2) == -24 * delta.truncate(12)
True
>>> QExpansion.eta_quotient([(1, 24)], 24) == delta
True
>>> QExpansion.partitions(50)[50], QExpansion.theta_series(4, 5)[5]
(Rational('204226'), Rational('48'))

```

The cusp-space methods `cusp_hecke_matrix(m)`, `cusp_hecke_trace(m)`
and `cusp_hecke_polynomial(m)` work independently of the stored Fourier
precision. The polynomial is in ascending coefficient order.
At a prime p, `cusp_euler_factor(p)` includes every normalized cusp
eigenform in the space, including conjugates.

Other operations include `q_product`, `theta` for q d/dq,
`serre_derivative`, `twist`, `u_operator`, `v_operator` and
`to_dirichlet_series`. The last extracts integral coefficients at
positive indices. For a level-one basis, `decompose` checks every
coefficient of the supplied prefix. The result identifies a linear
combination of basis forms. A finite prefix alone cannot establish
that an unknown series is modular.

```pycon
>>> basis = ModularFormBasis(12, 24)
>>> basis.dimension, basis.decompose(delta), basis.hecke_matrix(2)[1, 1]
(2, (Rational('0'), Rational('1')), Rational('-24'))
>>> f = basis.cusp_form(delta)
>>> f.hecke(2).q_expansion(24) == -24 * delta
True
>>> basis.cusp_euler_factor(2).polynomial() == (1, 24, 2048)
True
>>> b24 = ModularFormBasis(24, 2)
>>> b24.cusp_dimension, b24.cusp_hecke_trace(2) == 1080
(2, True)
>>> b24.cusp_hecke_polynomial(2) == (-20468736, -1080, 1)
True
>>> f.q_expansion(48) == QExpansion.discriminant(48)
True
>>> f.l(6) == 0.7921228386460306
True
>>> completed = f.completed_critical_values(128)
>>> len(completed), completed == completed[::-1]
(11, True)

```

For a cusp form of weight k, the critical integers are 1 through k−1.
`l(s)` and `completed_l(s)` return a `Float`. Completion multiplies the
ordinary value by Γ(s)/(2π)ˢ. The batch methods `critical_values()` and
`completed_critical_values()` reuse the Fourier expansion and Mellin
integrals, returning the value at s in slot s−1. All four accept precision
and rounding arguments. Construct Δ directly with
`LevelOneCuspForm.discriminant()`.

For a nonzero rational T₂ eigenform with uniquely determined period
ratios, `critical_periods()` solves exact linear equations. It divides
each completed value by the one at 1 for odd indices or 2 for even
indices. `quotient(s,t)` uses any two critical integers of the same
parity with nonzero denominator. The scaled quotient removes the power
of 2π from the corresponding quotient of ordinary L-values.

```pycon
>>> from puremp import ManinRelations
>>> periods = f.critical_periods()
>>> periods.t2_eigenvalue, periods.ratio(3)
(Int('-24'), Rational('691/1620'))
>>> periods.quotient(4, 6), periods.scaled_l_quotient(4, 6)
(Rational('5/4'), Rational('25'))
>>> system = ManinRelations(12)
>>> system.odd_kernel().shape, system.even_kernel().shape
((2, 6), (1, 5))

```

The normalized period polynomials `even_polynomial()` and
`odd_polynomial()` return tuples in ascending powers. The Manin matrices
`odd()` and `even()` apply to all level-one cusp forms of the given
weight. Columns follow increasing critical integers of the indicated
parity. Each kernel has one rational basis vector per row and can
include solutions beyond those from cusp forms.

`HeckePeriodRelations(k)` applies to every rational level-one cusp
form of even weight 2 through 128. The method `coefficients(s)` gives
the row of `matrix()` for critical index s, in ascending powers of T₂.
`reference_form(f, s)` applies that polynomial to f. The result g
satisfies Λ(g,1) = Λ(f,s) for odd s and Λ(g,2) = Λ(f,s) for even s.

```pycon
>>> from puremp import HeckePeriodRelations
>>> relations = HeckePeriodRelations(24)
>>> relations.dimension, relations.matrix().shape
(2, (23, 2))
>>> space = ModularFormBasis(24, 2)
>>> square = space.cusp_form(space[2])
>>> g = relations.reference_form(square, 12)
>>> g.completed_l(2, 100) == square.completed_l(12, 100)
True

```

## Real intervals

```pycon
>>> from puremp import Interval, Rational
>>> x = Interval("0.1", precision=80)
>>> x.lower < x.upper and Rational(1, 10) in x
True
>>> Rational(1, 100) in x * x
True
>>> print(Interval(-1, 4).sqrt())
[0, 2]
>>> 1 in Interval(1, 2).sin()
True

```

`Interval(lower, upper, precision)` rounds endpoints outwards. Omit
`upper` to enclose one input, including an exact decimal string or fraction.
`x.contains(y)` and `y in x` test membership or full interval containment.
Arithmetic uses the greater operand precision. A divisor enclosing zero
raises `ZeroDivisionError`. The methods `sqrt`, `exp`, `ln`, `sin`, `cos`
and `tan` return enclosures. Square root uses the nonnegative part of the
input. A wholly negative square root or a tangent interval containing a
pole raises `ValueError`.

For both `Complex` and `Interval`, precision ranges from 1 through
2³⁰ − 1 bits. Absolute stored binary exponents must be below 2⁵⁹.

### Gram points and the Riemann–Siegel phase

`Float.gram_point(n, precision, rounding)` solves θ(t) = nπ on the
increasing branch t ≥ 9. Supported indices run from −1 through
3,068,616,521. The derivative of the phase is even.

```pycon
>>> from puremp import Float
>>> t = Float.gram_point(0, 128)
>>> t.to_string(12)
'17.845599540411'
>>> t.riemann_siegel_theta_derivative() > 0
True

```

### Certified zeros of Hardy Z

Start from an interval with opposite signs at its endpoints. A successful
`hardy_z_zero` call proves that at least one zero of ζ(1/2+it) has an
ordinate t inside the returned enclosure. The tolerance is an absolute
width. The evaluation budget includes both Z and its derivative.

```pycon
>>> from puremp import Interval
>>> result = Interval(14, 15, 128).hardy_z_zero("1e-24")
>>> result.unique and result.evaluations <= 96
True
>>> 0 in result.enclosure.hardy_z()
True
>>> 0 in result.enclosure.hardy_z_derivative()
False

```

`unique` applies only to the **returned enclosure**. The initial interval
can contain other zeros. A false flag leaves uniqueness unresolved. A
sign test can miss zeros of even multiplicity.

Use `hardy_z_zeros(tolerance, budget=1024)` to isolate every zero in
the interval, even when the endpoint signs agree. It returns a tuple
of strictly disjoint intervals in increasing order. Each encloses
exactly one simple zero and has width at most the positive, finite
tolerance. An empty tuple proves there are no zeros. Both searches
require endpoints in [−65536, 65536] and at most 8160 bits of precision.
The plural method shares the evaluation budget across all subdivisions
and refinements. If it cannot certify the entire interval it raises
`ValueError` without returning partial results.

```pycon
>>> roots = Interval(282, 284, 96).hardy_z_zeros("1e-20")
>>> len(roots)
2
>>> roots[0].upper < 283 < roots[1].lower
True
>>> Interval(8, 10, 96).hardy_z_zeros("1e-20")
()

```

## Exact rational matrices

```pycon
>>> from puremp import Matrix
>>> a = Matrix([[1, 2], [3, 4]])
>>> a.shape, a.rank()
((2, 2), 2)
>>> print(a.determinant(), a.inverse()[1, 0])
-2 3/2
>>> a @ a.inverse() == Matrix([[1, 0], [0, 1]])
True

```

Each row must have the same length. Entries use the `Rational` constructor.
Use `a[i, j]` for a single entry, `a[i]` for an immutable row, and
`a.T` or `a.transpose()` for the transpose. Indexing starts at zero and
accepts negative indices. Use `+` and `-` for matrices of equal shape
and `@` for matrix multiplication. Incompatible dimensions and singular
inverses raise `ValueError`.

For rectangular systems, `solve_columns(rhs)` requires a unique solution.
`solve_affine(rhs)` gives a particular solution and a kernel basis.
An inconsistent equation raises `ValueError`. Both accept a flat sequence
for one column or a `Matrix` for multiple right-hand sides.

```pycon
>>> a = Matrix([[1, 2, 0], [0, 1, 1]])
>>> p, k = a.solve_affine([1, 1])
>>> a @ p == Matrix([[1], [1]]) and a @ k == Matrix([[0], [0]])
True
>>> a.rref()[1], a.skeleton_indices()
((0, 1), ((0, 1), (0, 1)))
>>> c, r = a.rank_factorization()
>>> c @ r == a and c == a.image_basis() and k == a.right_kernel_basis()
True

```

The [matrix equation solvers](../docs/exact_linear_algebra.md#sylvester-stein-and-lyapunov-equations)
return exact solutions and raise `ValueError` when the solution is
absent or nonunique. `solve_sylvester(b, c)` solves AX + XB = C and
`solve_stein(b, c)` solves X − AXB = C. The Lyapunov methods use
AX + XAᵀ + Q = 0 and X = AXAᵀ + Q, respectively.

```pycon
>>> a = Matrix([["1/2"]])
>>> print(a.solve_continuous_lyapunov([[1]])[0, 0])
-1
>>> print(a.solve_discrete_lyapunov([[1]])[0, 0])
4/3

```

[Matrix polynomials](../docs/exact_linear_algebra.md#matrix-polynomials-and-recurrences)
use coefficients from the constant term up. `characteristic_polynomial()`
requires a nonempty square matrix. `minimal_polynomial_on(rhs)` finds
the shortest recurrence for a vector or a set of columns.

```pycon
>>> a = Matrix([[1, 2], [0, 1]])
>>> a.minimal_polynomial() == (1, -2, 1)
True
>>> a.minimal_polynomial_on([1, 0]) == (-1, 1)
True
>>> a.apply_polynomial([0, 0, 1], [1, 2]) == Matrix([[9], [2]])
True
>>> a.evaluate_polynomial([0, 0, 1]) == a @ a
True
>>> a.evaluate_rational_function([0, 0, 1], [0, 1]) == a
True

```

Use `polynomial_jvp(p, direction)` and `polynomial_vjp(p, upstream)`
for forward and reverse derivatives with respect to the matrix.
`rational_function_jvp` and `rational_function_vjp` take p and q
before the direction or upstream gradient. A singular q(A) raises
`ValueError` even when numerator and denominator share a factor.

For a square matrix, `jordan_chains(x)` returns a basis at a rational
eigenvalue x and a tuple of chain lengths. `spectral_projector(x)`
projects onto that generalized eigenspace. Both default to zero.
`drazin_inverse()` also returns the index. When the index is at most
one, `group_inverse()` gives the same inverse.

```pycon
>>> a = Matrix([[0, 1, 0], [0, 0, 0], [0, 0, 2]])
>>> a.jordan_block_lengths()
(2,)
>>> d, k = a.drazin_inverse()
>>> k, a @ d == a.spectral_projector(2)
(2, True)

```

The [exact regression guide](../docs/exact_linear_algebra.md) covers the
Moore–Penrose inverse, orthogonal projectors and leverage scores. For
dependent features `least_squares` chooses the minimum-norm coefficients.
`ridge_least_squares(rhs, lambda_)` adds λ² times their squared norm.
Both accept nonnegative `weights=` multiplying squared residuals per row.

```pycon
>>> a = Matrix([[1, 1], [2, 2], [0, 0]])
>>> x = a.least_squares([2, 4, 7])
>>> x == Matrix([[1], [1]]) and x == a.pseudoinverse() @ Matrix([[2], [4], [7]])
True
>>> [str(h) for h in a.leverage_scores()]
['1/5', '4/5', '0']
>>> print(a.ridge_least_squares([2, 4, 7], 1, weights=[1, 0, 0])[0, 0])
2/3

```

Older shared libraries without a requested aggregate type raise
`NotImplementedError` when constructing that type. Install a matching wheel
or rebuild the library to enable it.

## Ownership and limits

Values are immutable. The wrapper owns each handle and releases it when the
value is collected. It frees native strings after copying them into Python.
Shallow and deep copies share the same value. Pickling records numeric values
and reconstructs a fresh handle on load. Only unpickle trusted data.

Use trusted, bounded inputs. The wrapper rejects embedded NULs, invalid
rounding modes and out-of-range integer arguments. Binary precision and
significant decimal digits range from 1 through 2³² − 1. Fixed decimal
places and decimal power exponents range from 0 through 2³² − 1. These are
representation limits. Check input lengths, precision, scale differences,
exponents and output sizes against available resources before calling into
the library. Excessive requests can exhaust memory and abort the process.

## Constants and digits of π

`Float.pi`, `Float.e`, `Float.ln2`, `Float.euler_gamma`, `Float.catalan`,
`Float.tau`, `Float.sqrt_pi`, `Float.inv_pi`, `Float.golden_ratio`,
`Float.apery`, `Float.glaisher` and `Float.khinchin` accept `precision`
and `rounding`. They default to 53 bits and nearest-even rounding.
`Float.pi_machin` and `Float.pi_chudnovsky` select the indicated series
directly. All these names also work in `Float.eval`. The Glaisher and
Khinchin series use at most 32,768 working bits, including guard bits.
Failure to certify the requested rounding raises `ArithmeticError`.

```pycon
>>> from puremp import Float, Int, Rational, RoundingMode
>>> Float.pi_machin(256) == Float.pi_chudnovsky(256) == Float.pi(256)
True
>>> Float.apery(113) == Float(3).zeta(113)
True
>>> Float.inv_pi(12, RoundingMode.TOWARD_NEGATIVE) < Float.inv_pi(12, RoundingMode.TOWARD_POSITIVE)
True

```

`Float.pi_digits(places)` and `Float.pi_hex_digits(places)` truncate π
after exactly the requested number of fractional digits, up to 2²⁴.
`Float.pi_hex_block(offset, count)` starts at fractional digit zero
and preserves leading zeros. It can extract up to 4,096 digits at
offsets through 2²⁶ without generating the entire prefix.
For a complete prefix, use `pi_hex_digits`.

```pycon
>>> Float.pi_digits(6)
'3.141592'
>>> Float.pi_hex_digits(8)
'3.243f6a88'
>>> Float.pi_hex_block(12, 6)
'08d313'

```

`best_pi(max_denominator)` returns the closest `Rational` to π under
the given bound. `best_rational(name, max_denominator)` accepts any
constant name above and returns a `RationalApproximation` named tuple.
The fields `value`, `error_lower` and `error_upper` are exact rationals.
The error bounds enclose the constant minus `value`. For example, a
negative upper bound proves the chosen fraction is too large. Pass a
positive Python integer or `Int` of at most 4,096 bits as the bound.

```pycon
>>> from puremp import best_pi, best_rational, verify_machin
>>> best_pi(7) == Rational(22, 7)
True
>>> a = best_rational("pi", Int(314))
>>> a.value == Rational(355, 113) and a.error_upper < 0
True
>>> best_rational("golden_ratio", 314).value == Rational(377, 233)
True

```

`verify_machin(denominators, coefficients)` checks the exact angle sum
`a[0] π/4 + Σ a[i+1] atan(1/n[i]) = 0`, including full turns. Both
iterables contain signed 64-bit integers. Supply at most 4,096
denominators of at least two and one more coefficient than denominator.
Invalid inputs or excessive work raise an exception. The verifier and
both fraction functions are also available as static methods on `Float`.

```pycon
>>> verify_machin([5, 239], [1, -4, 1])
True
>>> verify_machin([5, 239], [9, -4, 1])
False

```

## Numerical functions

`Float.eval("sqrt(2) + pi", precision=128)` evaluates a real arithmetic
expression using puremp's parser. Each literal, constant and operation
rounds at the requested precision. Use `^` for right-associative powers
and `*` for multiplication. Invalid expressions, division by zero and
exhausted evaluation budgets raise `ValueError`. The parser accepts up
to 16,384 ASCII bytes and 65,536 bits of precision.

`Float.fma(multiplier, addend)` rounds the product and sum once. `hypot`,
`atan2` and `pow` accept a second numeric argument. The default precision
is the largest among the `Float` operands. Use `precision=` and `rounding=`
to choose a different result precision or rounding direction.

`exp2`, `exp10`, `expm1`, `exp2m1`, `exp10m1`, `log2`, `log10`, `log1p`,
`log2p1`, `log10p1`, `sinc`, `sincpi`, `sinpi`, `cospi`, `asin`, `acos`, `atan`,
`sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`,
`gamma`, `ln_gamma` and `zeta` use the
same controls. These checked methods reject nonfinite and out-of-domain
arguments with `ValueError`. For `zeta`, supply a nonnegative argument
other than one.

For tiny inputs, `x.exp2m1()` computes 2ˣ − 1 without losing the small
difference. Its inverse is `log2p1`. Use `exp10m1` and `log10p1` for base
ten. The cardinal sines `sinc` and `sincpi` evaluate sin(x)/x and
sin(πx)/(πx) respectively. Both return 1 at zero.

Use `exprel` for (exp(x) − 1)/x with value 1 at zero,
`expm1mx` for exp(x) − 1 − x and `log1pmx` for
ln(1 + x) − x when x > −1. The cosine differences `cosm1` and
`cospi_m1` take radians and half turns respectively. Each computes
the result with a single final rounding, even near zero.

`x.coshm1()` similarly retains the small difference cosh(x) − 1.
`sinhc`, `tanhc` and `asinhc` divide the corresponding hyperbolic
function by x and return 1 at zero. When both values are needed,
`x.sinh_cosh()` shares work and returns a pair in that order.

```pycon
>>> from puremp import Float
>>> x = Float(1, 96).ldexp(-2000)
>>> x.cosm1() == x.log1pmx() == Float(-1, 96).ldexp(-4001)
True
>>> x.expm1mx() == x.coshm1() == Float(1, 96).ldexp(-4001)
True
>>> x.sinh_cosh() == (x, 1)
True

```

`sigmoid` converts log odds to a probability and `logit` inverts it on
the open interval (0, 1). `softplus` computes ln(1 + exp(x)). Use
`log_sigmoid` to retain the log probability when the probability itself
would round to one.

```pycon
>>> x = Float(1000, 113)
>>> x.sigmoid() == 1
True
>>> x.log_sigmoid() == -(-x).softplus() < 0
True

```

```pycon
>>> from puremp import Float
>>> print(Float(1.25, 3).fma(1.25, -1.5).to_string(4))
0.0625
>>> a = Float(1, precision=128)
>>> print(a.regularized_beta(2, 0.5))
0.75
>>> a.gamma_q(100) == Float(-100, 128).exp()
True

```

`a.gamma_p(x)` and `a.gamma_q(x)` evaluate the regularized lower and
upper incomplete gamma functions. `lower_incomplete_gamma` and
`upper_incomplete_gamma` omit normalization. `a.incomplete_beta(b, x)`,
`a.regularized_beta(b, x)` and `a.regularized_beta_complement(b, x)`
evaluate the incomplete beta and its probability tails. `erf_inv` and
`erfc_inv` invert the error functions. All accept an optional `precision=`.
Supply a `rounding=` mode to certify rounding, including
`RoundingMode.NEAREST`. Omitting the mode preserves the faster approximate
gamma and beta methods. The inverse error methods default to certified
nearest rounding. Use complementary functions directly for small upper tails.

`riemann_zeta()` includes negative arguments and `s.hurwitz_zeta(a)` takes
a positive shift. `digamma()`, `polygamma(n)`, `airy_ai()`, `airy_bi()`,
`bessel_j(n)`, `bessel_i(n)`, `bessel_y(n)`, `bessel_k(n)` and `polylog(n)`
also support certified `rounding=`, defaulting to nearest. The integer
argument specifies the order. Arithmetic domain errors and exhausted
precision budgets raise `ValueError`.

```pycon
>>> from puremp import Float, RoundingMode
>>> Float(-2).riemann_zeta() == 0
True
>>> Float(0.5).polylog(-3) == 26
True
>>> Float(1).gamma_p(1, 3, RoundingMode.TOWARD_POSITIVE) == 0.75
True

```

The methods `cbrt()`, `rootn(n)`, `recip_sqrt()`, `log10()`, `exp10()`
and `agm(other)` round in the requested direction. For inverse tails,
call `a.gamma_p_inv(q)`, `a.gamma_q_inv(q)`, `a.regularized_beta_inv(b, q)`
or `a.regularized_beta_complement_inv(b, q)` with the probability you have.
The upper-tail methods accept tiny probabilities directly.

Use `lambert_w()` or `lambert_wm1()` to choose the real branch. The
methods `ei()`, `e1()`, `fresnel_s()` and `fresnel_c()` use the real
argument as receiver. For elliptic functions the receiver is the
parameter m = k². Call `m.elliptic_k()`, `m.elliptic_e()`,
`m.elliptic_pi(n)`, `m.elliptic_f(phi)`, `m.incomplete_elliptic_e(phi)`
or `m.incomplete_elliptic_pi(n, phi)` with amplitudes in radians. Use
`m.jacobi_sn(u)`, `m.jacobi_cn(u)` and `m.jacobi_dn(u)` for 0 ≤ m ≤ 1.

For positive x, `x.si_ci()` returns the sine and cosine integrals together
and `x.shi_chi()` returns their hyperbolic counterparts. The individual
methods are `si()`, `ci()`, `shi()` and `chi()`. Both sine integrals accept
negative arguments too. Use `cin()` for the even integral of (1 − cos(t))/t
from zero to x. It retains the small difference near zero.

```pycon
>>> x = Float(1, 96)
>>> x.si_ci() == (x.si(), x.ci())
True
>>> x.ldexp(-2000).cin() == x.ldexp(-4002)
True

```

For Dawson’s integral use `x.dawson()`. The real hypergeometric methods
are `x.hypergeometric_0f1(b)`, `x.hypergeometric_1f1(a, b)` and
`x.hypergeometric_2f1(a, b, c)`. The last accepts x < 1, and x = 1 when c − a − b > 0.
Terminating series also accept larger x. Lower parameters cannot be nonpositive integers.
Orthogonal polynomial methods take a nonnegative degree n. They include
`legendre(n)`, `laguerre(n)`, `hermite(n)` (physicists’ normalization),
`chebyshev_t(n)` and `chebyshev_u(n)`.

## Floating matrices and NumPy

`FloatMatrix` stores finite binary floating-point entries. Supply
`precision=` in bits to round all entries on construction. Otherwise a
`Float` keeps its precision and ordinary numbers default to 53 bits.
Use the exact `Matrix` class for rational linear algebra.

```pycon
>>> from puremp import FloatMatrix
>>> a = FloatMatrix([[4, 0], [0, 9]], precision=160)
>>> print(a.cholesky()[1, 1])
3
>>> print(a.solve([8, 27])[0, 0])
2
>>> x = FloatMatrix([[0, 2], [0, 0]], precision=128)
>>> x.exp() == FloatMatrix([[1, 2], [0, 1]])
True
>>> x.exp().log() == x
True
>>> print(FloatMatrix([[1], [1], [1]]).least_squares([2, 3, 4])[0, 0])
3

```

Use `+` and `-` for matrices of equal shape and `@` for matrix
multiplication. These operators round to nearest at the largest entry
precision in either matrix. Each dot product rounds once after exact
accumulation. For explicit precision and rounding, call `add`, `sub` or
`matmul`. Existing code using nested loops can move to `@` and preserve
small residuals that rounding individual products can lose.

```pycon
>>> row = FloatMatrix([[1e100, 1, -1e100]])
>>> (row @ FloatMatrix([[1], [1], [1]]))[0, 0] == 1
True
>>> (a + a - a) == a
True

```

`solve` uses LU with partial pivoting and accepts a flat sequence or a
column matrix. `least_squares` and `ridge_least_squares` also accept a
`FloatMatrix` with several right-hand sides. For an m × n design and
m × s observations, they use one SVD and return n × s coefficients.

`ridge_least_squares(rhs, lambda_)` minimizes ‖Ax − b‖² + λ² ‖x‖²
for each observation column b. Supply a finite nonnegative λ. For
example, `lambda_=2` gives a penalty coefficient of 4. Zero selects
the minimum-norm solution of `least_squares`.

```pycon
>>> design = FloatMatrix([[1, 1]], precision=128)
>>> observations = FloatMatrix([[6, 12]])
>>> design.least_squares(observations) == FloatMatrix([[3, 6], [3, 6]])
True
>>> design.ridge_least_squares(observations, lambda_=2) == FloatMatrix([[1, 2], [1, 2]])
True

```

Both least-squares methods, `singular_values`, `svd`, `pseudoinverse`
and `condition_number` accept `max_sweeps=` for the SVD.
`mean`, `mean_square`, `root_mean_square`, `median`, `quantile`, `variance`
and `std_dev` operate on all
entries. Pass `sample=True` for the sample variance or standard deviation.

`qr()` returns the thin factors Q and R. `svd()` returns U, the singular
values as a descending tuple of `Float` objects, and the transpose of V.
Use `singular_values()` to obtain just the tuple and skip computing the vectors.
For an m × n matrix, Q and U have min(m, n) columns, while R and Vᵀ
have min(m, n) rows. `eigen()` returns a tuple of complex eigenvalues and
a tuple of rows of complex right eigenvectors. Column j corresponds to
eigenvalue j. Factorizations are numerical estimates and vector signs
or phases can vary.

Use `solve_refined` in place of `solve` to obtain a `RefinedSolution`.
Its `residual_bound` and `error_bound` bound the infinity norms of b − Ax
and x − A⁻¹b for the returned column x and stored binary inputs. Supply
a `FloatMatrix` column to retain an existing right-hand side's precision.
A flat sequence is converted at the requested solve precision or the
matrix precision. If verification fails, the method raises `ValueError`.

```pycon
>>> a = FloatMatrix([[3, 0], [0, 4]], precision=128)
>>> q, r = a.qr()
>>> q @ r == a
True
>>> u, values, vt = a.svd()
>>> values == (4, 3)
True
>>> a.singular_values() == values
True
>>> result = a.solve_refined([6, 12])
>>> result.solution == FloatMatrix([[2], [3]]) and result.error_bound == 0
True
>>> values, vectors = FloatMatrix([[0, -1], [1, 0]]).eigen()
>>> sorted(float(x.imag) for x in values)
[-1.0, 1.0]

```

`exp` and `log` evaluate the matrix exponential and the principal real
matrix logarithm of a square matrix. The logarithm requires all eigenvalues
to lie off the nonpositive real axis. The `max_steps=` argument limits
QR steps and square roots separately. These numerical approximations can
lose accuracy near the branch cut or for ill-conditioned matrices.
Invalid inputs and failures to converge raise `ValueError`.

Use `a.sqrt()` for the principal square root, `a.powi(n)` for an integer
power or `a.pow(x)` for a real power. A negative integer exponent requires
an invertible matrix. `a.solve_sylvester(b, c)` returns the numerical
solution X to A X + X B = C.

```pycon
>>> a = FloatMatrix([[4, 0], [0, 9]], precision=160)
>>> a.sqrt().powi(2) == a
True
>>> a.solve_sylvester(a, FloatMatrix([[8, 0], [0, 18]])) == FloatMatrix([[1, 0], [0, 1]])
True

```

NumPy is optional. With NumPy installed, `Matrix.from_numpy(array)` and
`FloatMatrix.from_numpy(array, precision=160)` copy two-dimensional integer,
binary16/32/64 and object arrays. Use `np.asarray(a)` or `a.to_numpy()` to
retain the original values in an object array. `a.to_numpy(dtype=np.float64)`
converts each entry and can lose precision. Conversion always makes a copy.

## Quantiles, ranks and empirical distributions

`Float.lerp`, `Float.midpoint` and `Float.sqrt_ratio` each round once.
`Float.sqrt_rational("9/4", 96)` takes a square root directly from
an exact fraction.

For several quantiles, pass an iterable of probabilities. The default
`method="linear"` interpolates at q(n−1). Other choices are `lower`,
`higher`, `nearest` (ties to an even index), `midpoint` and
`inverted_cdf`. Pass `rounding=RoundingMode.TOWARD_POSITIVE`, for example,
to change the final rounding. `FloatMatrix.quantiles` preserves the
shape of a probability matrix. A flat iterable gives a column.

```pycon
>>> from puremp.stats import quantiles, Empirical
>>> data = [1, 5, 1, 9]
>>> [float(x) for x in quantiles(data, [0.5, 0.75], 96)]
[3.0, 6.0]
>>> sample = Empirical(data, 96)
>>> float(sample.quantile(0.5)), float(sample.median())
(1.0, 3.0)
>>> float(sample.pmf(1)), float(sample.sf(5))
(0.5, 0.25)
>>> float(sample.interquartile_range()), float(sample.median_absolute_deviation())
(5.0, 2.0)

```

`Empirical` sorts once. Its quantiles default to `inverted_cdf`, so
they return observations. Its median and five-number summary always
interpolate. Use `sample.trimmed_mean(k)` to exclude k values at each end.

`rank_data` accepts tie methods `average`, `minimum`, `maximum`, `dense`
and `ordinal`. `spearman_correlation` uses average ranks. To classify
all unordered pairs once, use `kendall_counts` and then select `tau_a`,
`tau_b` or `gamma`. `kendall_tau_b` also works directly on two samples.

```pycon
>>> from puremp.stats import rank_data, kendall_counts
>>> [float(x) for x in rank_data([4, 2, 4])]
[2.5, 1.0, 2.5]
>>> counts = kendall_counts([1, 2, 3, 4], [1, 1, 3, 2])
>>> counts.concordant, counts.discordant, counts.tied_y
(4, 1, 1)
>>> float(counts.tau_a())
0.5

```

## Probability distributions

`puremp.stats` provides `Normal(mean=0, std_dev=1)`, `StudentT(df)`,
`ChiSquared(df)`, `FisherF(numerator, denominator)`, `Uniform(lower=0, upper=1)`
and `Exponential(rate=1)`. Supply finite
parameters, positive standard deviation and positive degrees of freedom.
Each object provides `pdf(x)`, `cdf(x)`, `sf(x)`, `quantile(q)` and
`isf(q)`. Use the survival function `sf` and its inverse `isf` directly
to preserve small upper tails.

```pycon
>>> from puremp.stats import Normal, StudentT
>>> StudentT(1).sf(1) == 0.25
True
>>> normal = Normal()
>>> normal.cdf(15) == 1 and normal.sf(15) > 0
True
>>> from puremp.stats import Uniform
>>> Uniform(2, 6).quantile(0.25, rounding=RoundingMode.NEAREST) == 3
True
>>> normal.isf(0.5, precision=128).precision
128

```

Pass `Float` arguments to retain their precision. Ordinary parameters
default to 53 bits, with enough extra bits to represent large integers.
Results use the largest input precision unless you pass `precision=`.
Passing a `rounding=` mode requests a certified result, including for
`RoundingMode.NEAREST`. Without a mode the methods use numerical
approximations, which can lose accuracy through cancellation or in
extreme tails. Invalid parameters, probabilities
outside `[0, 1]` and failures to converge raise `ValueError`.

The same methods are available for `Gamma(shape, scale=1)`,
`Beta(alpha, beta)`, `Weibull(shape, scale=1)`, `LogNormal(mu=0, sigma=1)`,
`Cauchy(location=0, scale=1)`, `Logistic(location=0, scale=1)` and the type I
`Pareto(minimum, shape)` with both parameters positive. The gamma
parameter is a scale. To convert from a rate, pass its reciprocal.
For logarithms of densities or small tails, use `logpdf`, `logcdf` or
`logsf` directly. This retains information when a probability rounds to
one at your output precision.

```pycon
>>> from puremp.stats import Normal, Logistic
>>> Normal().cdf(20) == 1 and Normal().logcdf(20) < 0
True
>>> Logistic(2, 3).quantile(0.5) == 2
True

```

`Binomial(n, p)` counts successes in n independent trials, `Poisson(rate)`
counts events, and `NegativeBinomial(r, p)` counts failures before r
successes. The last law also accepts positive nonintegral r.
`Geometric(p)` counts failures before the first success.
`Hypergeometric(population, successes, draws)` counts successes in a sample
drawn without replacement. Use
`pmf(k)`, `cdf(k)`, `sf(k)` or their `logpmf`, `logcdf` and `logsf`
counterparts with a nonnegative integer k. These methods default to
nearest-even rounding. `quantile(q)` and `isf(q)` return the least integer
in the support with CDF ≥ q or survival probability ≤ q. Counts and trial
numbers must fit in unsigned 64 bits. Unbounded quantiles raise `ValueError`.

```pycon
>>> from puremp.stats import Binomial, NegativeBinomial
>>> Binomial(4, 0.5).pmf(2) == 0.375
True
>>> NegativeBinomial(1, 0.5).isf(2**-100)
99

```

### Fitting distributions

All univariate models expose a `parameters` tuple in Python constructor
order. Call `fit_mle(observations, precision=...)` on the class for an
estimate from independent observations. Continuous models accept `Float`
values, native numbers and numeric strings. The default precision is the
largest input precision. Pass decimal strings and an explicit precision
when more than 53 bits matter. The fit can raise `ValueError` for a sample
outside the support, a missing finite optimum or failure to converge.
Student's t estimates degrees of freedom with location zero and scale one.

```pycon
>>> from puremp.stats import Normal, Binomial, Hypergeometric
>>> model = Normal.fit_mle([1, 3], precision=96)
>>> model.parameters == (2, 1) and model.cdf(2) == 0.5
True
>>> Binomial.fit_mle(4, [1, 2, 3]).parameters == (4, 0.5)
True
>>> Hypergeometric.fit_mle(10, 5, [0, 5]).parameters
(10, 5, 5)

```

For counts, pass nonnegative integers. `Poisson` and `Geometric` take
observations directly. Supply the fixed parameters first for
`Binomial.fit_mle(n, counts)`, `NegativeBinomial.fit_mle(r, counts)` and
`Hypergeometric.fit_mle(population, draws, counts)`. The last estimates
the number of successes as an integer, choosing the larger value in a tie.

### Category counts

Use `Multinomial(n, probabilities)` when the stored probabilities sum to
one exactly. For ratios such as one third, `from_weights` normalizes
nonnegative weights exactly. `fit_mle` takes one count vector and retains
the exact proportions. `pmf` and `logpmf` evaluate joint probabilities
using these proportions. `probabilities(precision)` returns individually
rounded values, which may sum to slightly more or less than one.

```pycon
>>> from puremp.stats import Multinomial
>>> d = Multinomial.from_weights(3, [2, 1, 1])
>>> d.pmf([1, 1, 1]) == 0.1875
True
>>> Multinomial.fit_mle([1, 3]).probabilities() == (0.25, 0.75)
True

```


### Simulation and inference

Each distribution supports `sample(rng, precision=None)`. Passing an unsigned
64-bit integer starts a fresh stream. Reuse a `SeedRng` instance for a sequence
of draws. Its `clone()` method copies the current position. Continuous models
return a `Float`. Count models return a Python integer or a tuple of counts
for the multinomial. The stream is intended for statistical simulation.

`StreamingStats` and `StreamingCovariance` summarize observations without
storing them. Each call to `push` or `merge` returns a new summary. Merge
partitions of equal precision. Population variances and covariances divide
by n and sample versions divide by n−1. The paired summary exposes the two
marginal summaries as `x` and `y`.

```pycon
>>> from puremp.stats import SeedRng, Normal, StreamingStats, StreamingCovariance
>>> rng = SeedRng(42)
>>> Normal().sample(rng) == Normal().sample(42)
True
>>> summary = StreamingStats(96).push(1).push(3)
>>> summary.mean() == 2 and summary.sample_variance() == 2
True
>>> pairs = StreamingCovariance().push(1, 2).push(3, 1)
>>> pairs.correlation() == -1
True

```

`linear_regression(xs, ys, precision=None)` fits a line with an intercept.
Use `bootstrap_mean_interval(observations, confidence, resamples, rng,
precision=None, threads=1)` for a percentile interval for the mean. Pass a
keyword argument `threads=0` for automatic selection. Explicit counts above
one require the native library built with `ffi,parallel`. Successful calls
use the same random stream and give the same limits at any worker count.

```pycon
>>> from puremp.stats import linear_regression, bootstrap_mean_interval
>>> fit = linear_regression([1, 2, 3], [3, 5, 7])
>>> fit.slope == 2 and fit.predict(4) == 9 and fit.r_squared == 1
True
>>> ci = bootstrap_mean_interval([1, 2, 3], 0.95, 500, rng, threads=0)
>>> ci.lower < 2 < ci.upper
True

```

## Scalar and vector solvers and arrays

See [integration and initial value problems](NUMERICS.md) for synchronous
Python callbacks, `solve_system`, tolerances and solver diagnostics. The [NumPy guide](NUMPY.md)
covers object arrays, broadcasting, axis reductions and batched matrix products.

### Exact polynomial roots

Pass rational coefficients in ascending degree order. A Sturm sequence
reuses the same integer chain for counts, isolation and rounding. Repeated
roots count once. Python's `fractions.Fraction` is accepted anywhere a
`Rational` is constructed, including in matrices and polynomial inputs.

```pycon
>>> from fractions import Fraction
>>> from puremp import SturmSequence
>>> s = SturmSequence([1, Fraction(-7, 2), 2, 2])
>>> s.real_root_count
2
>>> s.has_all_roots_in(-2, Fraction(1, 2))
True
>>> s.count_real_roots_in(-2, Fraction(1, 2))
1
>>> [float(x) for x in s.real_roots(80)]
[-2.0, 0.5]
>>> float(s.real_root(1, 80))
0.5

```

`has_all_roots_in` tests the closed interval including both endpoints
and rejects non-real roots. Counts and `isolate_real_roots()` use
`(lo, hi]`. `isolate_real_root(i)` and `real_root(i)` follow just
one branch, indexed from zero. The coefficient limit is 129 entries,
including trailing zeros, with the height check from Rust's
`SturmSequence.checked_from_coefficients`. Rounding supports 1 to 4096
bits in each of the five modes.

`EulerFactor.direct_sum_power(n)` raises the local denominator to
the nonnegative integer power n, including the unit when n is zero.

### Rational Euler factors

`EulerRatio(A, B)` represents A(X)/B(X) for two integer polynomials with
constant term one. Use ascending coefficient lists. The
[local ratio guide](../docs/euler_ratios.md) covers signed traces,
arithmetic and reconstruction from a finite prefix.

```pycon
>>> from puremp import EulerFactor, EulerRatio, EulerProductPlan
>>> z = EulerFactor([1, -1])
>>> r = z.quotient(z.substitute_power(2)).reduced()
>>> r == EulerRatio([1, 1], [1])
True
>>> EulerRatio.from_coefficients([1, 1, 0, 0, 0], 1, 1) == r
True
>>> EulerRatio.from_power_sums(r.power_sums(4), 1, 1) == r
True
>>> plan = EulerProductPlan(10)
>>> squarefree = plan.expand_ratios((p, r) for p in [2, 3, 5, 7])
>>> int(squarefree.summatory(10))
7

```

`DirichletSeries.from_euler_ratios(through, pairs)` accepts the same ordered
pairs for a one-time expansion. Each prime through the bound appears once.
