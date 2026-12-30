# Almost π

[The example](../examples/almost_pi.rs) computes π eight ways. Each
calculation certifies **3141 digits after the decimal point**, including
the final truncated digit.

```sh
cargo run --release --example almost_pi > pi.txt
cargo test --release --example almost_pi
```

The first command writes a single line of digits to `pi.txt`. It shows
a bound on each interval's width and the computation time on standard
error. The example only requires the `std` and `interval` features.

## The decimal certificate

Each method produces a closed interval [a, b] containing π, using
10,500-bit binary endpoints. The example converts the two endpoints
to exact rationals and requires

```text
floor(a · 10^3141) = floor(b · 10^3141).
```

Every point in the interval has that same truncated prefix. Even a
very narrow interval can straddle a decimal boundary, so the program
checks the floors explicitly. It also requires a nonempty intersection
of all eight intervals. The resulting integer supplies the digits.
The test compares them with `Float::pi_digits`.

## Independence and shared arithmetic

The eight derivations share `puremp` integer arithmetic and directed
rounding. Ramanujan, the character sum and the gamma integral use the
same binary splitting routine for different positive series. The zeta
and gamma paths share elementary functions. The Machin and Chudnovsky
methods call the library's two table-free π algorithms directly. No
method takes another method's approximation to π as input.

The separate decimal API comparison is a regression test. At this
precision it reads the library's 65,536-bit π table. The character
calculation below uses an Euler transform to go beyond the general
Dirichlet L evaluator's 8192-bit budget. The gamma calculation uses a
direct integral because the general Stirling implementation uses π.

## Geometric and elliptic methods

### 1. Polygon doubling

A regular n-gon inscribed in the unit circle has semiperimeter
n sin(π/n). The corresponding circumscribed semiperimeter is
n tan(π/n). For n a power of two, put cₙ = cos(π/n) and
Pₙ = c₄ c₈ ⋯ cₙ. The double-angle identity for sine gives

```text
c₂ = 0,   P₂ = 1,   c₂ₙ = √((1+cₙ)/2),   P₂ₙ = Pₙ c₂ₙ
2/Pₙ ≤ π ≤ 2/(Pₙ cₙ)    for n ≥ 4.
```

The implementation performs 5250 doublings using integers scaled by
S = 2^10500. Each update rounds down with one integer square root
and one shifted product. On [0, 1] the derivative of the cosine
update is at most 1/(2√2) < 1/2. An error below two units therefore
stays below two units after truncation. Both factors in the product
lie in [0, 1], so its error grows by at most two units from the
cosine and one from truncation per step. After j steps the stored
product p encloses the true product between p/S and (p+3j)/S.
The upper semiperimeter uses the lower bounds on both factors.

### 2. Gauss–Legendre arithmetic–geometric mean

Start with a₀ = 1, b₀ = 1/√2, t₀ = 1/4. Each step uses

```text
cⱼ = (aⱼ − bⱼ)/2
aⱼ₊₁ = (aⱼ + bⱼ)/2,   bⱼ₊₁ = √(aⱼ bⱼ)
tⱼ₊₁ = tⱼ − 2^j cⱼ².
```

The Gauss–Legendre formula is π = M²/t∞, where M is the common
limit of a and b. In terms of the complete elliptic integrals at
modulus 1/√2, the AGM identities give K = π/(2M) and
E/K = 3/4 − Σ 2^j cⱼ². Legendre's relation 2KE − K² = π/2 gives
the formula.

After n steps bₙ ≤ M ≤ aₙ. Since
cⱼ₊₁ = (√aⱼ − √bⱼ)²/4 ≤ cⱼ/2, each omitted correction is at most
half the previous one. Thus tₙ − 2^(n+1) cₙ² ≤ t∞ ≤ tₙ.
The code encloses both limits before dividing.

## Three positive series

The helper `series` normalizes the first term to one. It multiplies
ratios tₖ₊₁/tₖ by binary splitting with exact integer numerators and
denominators. For N included terms it returns the partial sum T/Q
and the first omitted term P/Q, sharing a positive denominator Q.
In each application tₖ₊₁/tₖ ≤ 1/2 for k ≥ N. Therefore the full
sum lies in [T/Q, (T+2P)/Q]. Conversion and division round outward.

### 3. Ramanujan

The reciprocal series is

```text
1/π = (2√2/9801) Σ (4k)! (1103+26390k) / ((k!)⁴ 396^(4k)),   k ≥ 0.
```

The quotient of successive factorial factors is at most 4⁴. The
linear factor increases by a ratio below 25. Each term ratio is
therefore below 4⁴ · 25 / 396⁴ < 2^−21. The program sums 500 terms,
restores the initial factor 1103, and encloses the reciprocal by
interval division.

### 4. The quadratic character modulo four

The character χ₋₄ vanishes on even integers and alternates between
+1 and −1 on consecutive odd integers. Integrating the geometric
expansion of 1/(1+x²) gives L(1, χ₋₄) = 1 − 1/3 + 1/5 − ⋯ = π/4.
For fast convergence, use

```text
1/(1+x²) = (1/2) Σ ((1−x²)/2)^k,    0 ≤ x ≤ 1.
```

Integration on [0, 1] gives an initial term of 1/2. Integration by
parts gives successive ratios (k+1)/(2k+3), strictly below 1/2.
The example sums 10,500 terms and multiplies the normalized sum by
two to obtain π.

### 5. The gamma integral

The Gaussian integral gives Γ(1/2)² = π. Split the defining gamma
integral at A = 10,500. On [0, A] expand exp(A−t) in the integrand
t^(-1/2) exp(−A) exp(A−t). Integrating each nonnegative term gives

```text
∫₀ᴬ t^(−1/2) exp(−t) dt = 2√A exp(−A) Σ tₖ
t₀ = 1,    tₖ₊₁/tₖ = 2A/(2k+3).
```

From k = 3A onward the ratio is below 1/3, so the positive-series
bound applies. On [A, ∞) the integral is at most exp(−A)/√A since
t^(−1/2) ≤ A^(−1/2). The example adds this bound to the upper
endpoint before squaring.

## Remaining series and their error bounds

### 6. The Basel sum

Euler's evaluation gives π = √(6ζ(2)). At the positive argument 2,
[the zeta implementation](../src/float/certified/zeta.rs) uses the
alternating sum η(2) = ζ(2)/2. This equals the integral of 1/(1+x)
against the probability measure −log(x) dx on [0, 1], whose kth
moment is 1/(k+1)².

For the Chebyshev polynomial Tₙ set D = Tₙ(3). The polynomial
(D − Tₙ(1−2x))/(D(1+x)) approximates 1/(1+x) with uniform error
at most 1/D, because |Tₙ| ≤ 1 on [−1, 1]. The same bound applies
after integration. The library uses D > 2^(5n/2−1) to choose the
degree and also encloses rounding errors.

### 7. Machin

[Exact winding verification](machin.md) first checks that
π = 16 atan(1/5) − 4 atan(1/239). The method
`Float::checked_pi_machin` sums the alternating terms
(−1)^k / ((2k+1) q^(2k+1)) for each denominator q.
At working scale 2^w, it takes floor(w/floor(log₂(q²))) + 2 terms.
The first omitted term bounds the tail by less than one scaled
unit. The final division costs less than another unit. The
coefficients 16 and −4 thus give a total error below 40 units.

### 8. Chudnovsky

[The Chudnovsky implementation](../src/float/certified/chudnovsky.rs)
uses π = 426880√10005 / S with

```text
S = Σ (−1)^k (13591409 + 545140134 k) uₖ
u₀ = 1,    uⱼ/uⱼ₋₁ = (6j−5)(2j−1)(6j−1) / ((640320³/24) j³).
```

Each ratio of the u terms is below 2^−47. The linear factor grows
by a ratio below 42, so the alternating terms decrease. With
N = ceil((w+54)/47), the first omitted term is below 2^−w since
its linear factor is below 2^54 throughout the supported range.
The library includes integer square root and division errors in a
two-unit radius. Both dedicated π methods refine their enclosures
until each requested directed rounding is certified.
