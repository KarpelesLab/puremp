# High-precision calculations for machine learning

Use the `float` feature for the vector operations in this guide. The inputs
are finite binary numbers. The checked methods round each output independently
to the requested precision in one of five rounding modes. They return an error
if they cannot certify the result. Losses and entropies use natural logarithms.

For a worked example see [checking a backward pass in Python](../python/MACHINE_LEARNING.md#checking-a-backward-pass-with-finite-differences).
The [JavaScript guide](../wasm/README.md#machine-learning) covers Node
and browser builds. The
[C header](../include/puremp.h) documents `puremp_float_*` and
`puremp_fmatrix_*` functions. In C and Python each matrix row is a separate example
for the vector operations.

For exact references on small linear models, see
[rank-deficient regression and projections](exact_linear_algebra.md#regression-and-projections).
These use rational entries, including the weights and ridge parameter.

## Categorical probabilities and gradients

Suppose the correct class has a logit of 1000 and the only other class has
a logit of zero. The first probability rounds to one at 53 bits. Computing
the gradient by subtracting one from this rounded result loses the entire
target gradient. The combined loss and gradient retain it.

```rust
use puremp::{Float, RoundingMode::Nearest};

let xs = [Float::from_f64(1000., 53, Nearest), Float::zero(53)];
let p = Float::checked_softmax(&xs, 53, Nearest)?;
let (loss, grad) = Float::checked_softmax_cross_entropy_with_gradient(
    &xs, 0, 53, Nearest)?;
assert_eq!(p[0], Float::from_f64(1., 53, Nearest));
assert!(loss > Float::zero(53));
assert!(grad[0] < Float::zero(53));
assert_eq!(grad[0], grad[1].neg());
# Ok::<(), puremp::Error>(())
```

For a nonempty vector x, choose an index j of a maximum and form
wᵢ = exp(xᵢ − xⱼ). Keep the term wⱼ = 1 separate from the sum r of the
remaining weights. The loss at j is log1p(r) and its derivative with
respect to xⱼ is −r/(1+r). The log of the normalizer never needs the
large common offset. Each pass encloses the result with directed bounds.
An ambiguous rounding triggers more working precision.

For rows with runs of equal logits, the probability and log-probability
kernels can evaluate one exponential per run and reuse the rounded result.
When a small set of logits occurs in separate positions, a bounded table
can share that work across the row. Entropy and categorical loss use the
same multiplicities. Each occurrence contributes to the normalizer.
The target gradient is computed separately even for ties at the maximum.

| `Float` method | Result for logits x |
| --- | --- |
| `checked_softmax` | Probabilities pᵢ = wᵢ/(1+r) |
| `checked_log_softmax` | Log probabilities xᵢ − xⱼ − log1p(r) |
| `checked_softmax_cross_entropy` | Loss −log pₖ for zero-based class k |
| `checked_softmax_cross_entropy_with_gradient` | Loss and gradient p − eₖ |
| `checked_softmax_entropy` | Shannon entropy −Σ pᵢ log pᵢ |
| `checked_softmax_kl_divergence` | D(p ∥ q) where q is the softmax of a second logit vector |
| `checked_softmax_jvp` | pᵢ (vᵢ − Σ pⱼvⱼ) for a direction v |
| `checked_log_softmax_jvp` | vᵢ − Σ pⱼvⱼ |
| `checked_log_softmax_vjp` | vᵢ − pᵢ Σ vⱼ |
| `checked_softmax_entropy_with_gradient` | Entropy H and gradient −pᵢ (log pᵢ + H) |
| `checked_softmax_kl_divergence_with_gradients` | Divergence D, then pᵢ (log(pᵢ/qᵢ) − D) and qᵢ − pᵢ |

The softmax Jacobian is symmetric. Its Jacobian-vector product (JVP)
therefore also gives the reverse-mode gradient for an upstream vector
v and the Hessian-vector product of the categorical cross-entropy.
Both products use linear storage. No dense Jacobian is formed.

Log-softmax has a nonsymmetric Jacobian. Use its vector-Jacobian product
(VJP) in a backward pass. The sum of the upstream derivatives is exact
and subject to the alignment limits given below for normalization.
Passing −1 at the target class and zero elsewhere gives the categorical
cross-entropy gradient.

For distillation, pass the teacher logits first to the KL function.
The final vector is the gradient with respect to the student logits.
A common shift of either input leaves the answer unchanged. On refinement,
equal exponential terms cancel before the normalizers are subtracted,
so permuted logits can give exact zero components.

With very confident predictions the result can be almost dyadic.
For example, the divergence between `[d, 0]` and `[0, d]` is
d tanh(d/2), strictly less than d for d > 0. The implementation
separates the contribution from the maximal logits and bounds
the correction from the tail. If the correction has a certified
sign, directed rounding can still distinguish the result from d
even with a gap of thousands of bits. For tied maxima, equal
exponentials share signed coefficients. If a leading correction cancels,
the gradient can combine products of two teacher weights or a teacher
and student weight with the matching linear terms. Equal spacing and
multiplicities give a geometric square with triangular coefficients
in linear time. For irregular tails, successively larger groups of
products are expanded, keeping an enclosure for the entire remainder.
An unresolved boundary after the precision and work budgets (up to
2²⁰ candidate pairs in an irregular expansion) gives `ResourceLimit`.

When the teacher and student nearly agree, subtracting two log
normalizers can demand thousands of extra bits. Choose a teacher
maximum j and set dᵢ = (xᵢ − xⱼ) − (yᵢ − yⱼ). For small differences
the implementation uses two quadratic remainders. With expectation
under the teacher, set R = E[`expm1mx`(−d)] and z = R − E[d].
Then 1 + z = E[exp(−d)] and D = R + `log1pmx`(z).
This also gives the student gradient as
pᵢ ((`expm1mx`(−dᵢ) − R) − (dᵢ − E[d])) / (1 + z).
Both [remainder functions](functions.md) preserve their leading
quadratic term near zero.

All classes are active. To omit a class, remove its logit and the
corresponding direction entry before calling these functions. Invalid
indices, mismatched lengths and nonfinite inputs give `Error::Domain`.
A sum of independently rounded probabilities can differ from one.

For softmax and log-softmax directional derivatives, tied maximum
logits can give an exactly representable leading term. Refinement
separates this term from the contribution of the remaining classes.
The softmax derivative can also need the square of the tail when
the first correction cancels.

### Symmetric comparisons

For two logit vectors x and y, let P and Q denote their softmax
distributions, M their arithmetic mean, and C = Σ √(Pᵢ Qᵢ) their
Bhattacharyya coefficient. Each method accepts `(&x, &y, p, mode)`.

| `Float` method | Value | Range before rounding |
| --- | --- | --- |
| `checked_softmax_jensen_shannon_divergence` | (KL(P ∥ M) + KL(Q ∥ M))/2 | [0, ln 2) |
| `checked_softmax_squared_hellinger_distance` | ½ Σ (√Pᵢ − √Qᵢ)² | [0, 1) |
| `checked_softmax_bhattacharyya_distance` | −ln C | [0, ∞) |
| `checked_softmax_bhattacharyya_coefficient` | C | (0, 1] |
| `checked_softmax_triangular_discrimination` | Σ (Pᵢ − Qᵢ)² / (Pᵢ + Qᵢ) | [0, 2) |
| `checked_softmax_total_variation_distance` | ½ Σ abs(Pᵢ − Qᵢ) | [0, 1) |

The `_with_gradients` variants return the value followed by gradients
with respect to x and y. The Jensen–Shannon gradient with respect to x
is half the softmax Jacobian applied to the vector ln(P/M). The
Bhattacharyya gradient is (P − R)/2, where R is the softmax of (x+y)/2.
Multiplying this gradient by C gives the squared Hellinger gradient.
The coefficient gradient has the opposite sign to that of squared
Hellinger distance. Use the coefficient directly to retain tiny
overlaps when the rounded squared Hellinger distance is one.

For triangular discrimination, the derivative with respect to Pᵢ
before applying the softmax Jacobian is 1 − 4(Qᵢ/(Pᵢ+Qᵢ))². For
total variation it is sign(Pᵢ − Qᵢ)/2, using zero at an exact tie.
The total variation gradient at a tie follows that subgradient
convention and need not be a directional derivative. Exchange P and
Q for the gradients with respect to y.

When the distributions nearly coincide, the computation subtracts
unnormalized weights using `expm1` and keeps the change in their sums.
For example, the difference of square roots is computed as
(Pᵢ − Qᵢ)/(√Pᵢ + √Qᵢ). Near disjointness it sums the overlap directly.
A final refinement can use 16,384 extra bits when the working precision
times the class count fits in 2²² bits. Unresolved rounding returns
`Error::ResourceLimit`.

```rust
use puremp::{Float, RoundingMode::Nearest};
let f = |x| Float::from_f64(x, 80, Nearest);
let x = [f(10000.), f(0.)];
let y = [f(9999.), f(0.)];
let (h, dx, dy) = Float::checked_softmax_squared_hellinger_distance_with_gradients(
    &x, &y, 80, Nearest)?;
assert!(h > f(0.) && dx[0] > f(0.) && dy[0] < f(0.));
# Ok::<(), puremp::Error>(())
```

### Soft targets and label smoothing

`checked_softmax_weighted_cross_entropy` accepts one nonnegative
weight per logit. The weights can represent a distribution, class
counts or a mixture of labels. The library forms qᵢ = wᵢ / Σ wⱼ
exactly from the supplied binary inputs. The loss is −Σ qᵢ log pᵢ.
Its `_with_gradient` variant also returns p − q. At least one weight
must be positive. The alignment limits in the normalization section
apply to each row of weights.

For 10% label smoothing with three classes and class 1 as the target,
use weights `[1, 28, 1]`. This gives the target probability 0.9 + 0.1/3
without rounding any thirds. Scaling all weights by the same positive
power of two preserves the result.

## Sparse class probabilities

Use [sparsemax](https://proceedings.mlr.press/v48/martins16.html)
or [1.5-entmax](https://aclanthology.org/P19-1146/) for a distribution
that can give an exact zero to a class with a finite logit. The
threshold τ makes the probabilities sum to one before rounding.
The support consists of the classes with xᵢ > τ.

| Transform | Probability pᵢ | Regularizer Ω(p) |
| --- | --- | --- |
| `checked_sparsemax` | max(xᵢ − τ, 0) | (Σ pᵢ² − 1)/2 |
| `checked_entmax15` | max((xᵢ − τ)/2, 0)² | 4(Σ pᵢ^(3/2) − 1)/3 |

For each transform the `_loss` method computes the Fenchel–Young loss
x·p − xᵧ − Ω(p) for a zero-based target y. It stays finite even when
pᵧ = 0. The `_loss_with_gradient` method also returns the logit
gradient p − eᵧ. Both outputs are evaluated before rounding.

```rust
use puremp::{Float, RoundingMode::Nearest};

let f = |x| Float::from_f64(x, 80, Nearest);
let logits = [f(1.), f(0.5), f(-2.)];
assert_eq!(Float::checked_sparsemax(&logits, 80, Nearest)?,
           [f(0.75), f(0.25), f(0.)]);
let (loss, grad) = Float::checked_sparsemax_loss_with_gradient(
    &logits, 2, 80, Nearest)?;
assert_eq!(loss, f(3.0625));
assert_eq!(grad, [f(0.75), f(0.25), f(-1.)]);
# Ok::<(), puremp::Error>(())
```

Both Jacobians are symmetric, so each `_jvp` also evaluates the
reverse derivative. For sparsemax, subtract the mean of the active
directions from each active entry and set the rest to zero.
At xᵢ = τ the Jacobian is undefined and `checked_sparsemax_jvp`
returns `Error::Domain`. Use `checked_sparsemax_directional_derivative`
for the right derivative of sparsemax(x + t v) at t = 0. It includes
tied entries whose direction exceeds the new active mean.
The entmax Jacobian diag(s) − s sᵀ/Σ sᵢ with sᵢ = √pᵢ remains
defined at the boundary.

The inputs must be nonempty and finite. The alignment limits below
apply to logits together with 1, and to the direction separately.
For wide rows the largest scores give an exact lower bound on τ.
If at least k scores reach t, the bound is t − 1/k for sparsemax
or t − 2/√k for entmax. Scores strictly below the bound can be
discarded while retaining every possible tie. A separate test at
the smallest remaining score can certify the full support without
sorting. The worst case takes O(n log n) comparisons. Each candidate
threshold is tested by integer arithmetic. For 1.5-entmax the
probabilities, losses and derivatives share a single square root.
When two neighboring rounded values are possible, comparing integer
squares locates the exact result relative to the rounding boundary.

## Binary loss

`x.checked_binary_cross_entropy_with_logits(&target, p, mode)` computes
the loss softplus(x) − target × x for a finite logit and a probability
in [0, 1]. The `_and_gradient` variant returns the loss together with
σ(x) − target, including for fractional targets. Use
`x.checked_sigmoid_derivative(p, mode)` for the curvature σ(x) σ(−x).

```rust
use puremp::{Float, RoundingMode::Nearest};
let x = Float::from_f64(1000., 80, Nearest);
let y = Float::from_f64(1., 80, Nearest);
let (loss, gradient) = x.checked_binary_cross_entropy_with_logits_and_gradient(
    &y, 80, Nearest)?;
assert!(loss > Float::zero(80));
assert!(gradient < Float::zero(80));
assert!(x.checked_sigmoid_derivative(80, Nearest)? > Float::zero(80));
# Ok::<(), puremp::Error>(())
```

## Normalization and cosine similarity

The following functions use exact integer reductions of the supplied
binary floats. Each quotient involving a square root is rounded only at
the end. This preserves small centered differences even in the presence
of a large offset.

| `Float` method | Formula or result |
| --- | --- |
| `checked_layer_norm` | (xᵢ − mean(x)) / √(population variance + ε) |
| `checked_rms_norm` | xᵢ / √(mean(x²) + ε) |
| `checked_l2_normalize` | xᵢ / ‖x‖₂ |
| `checked_cosine_similarity` | x·y / (‖x‖₂ ‖y‖₂) |
| `checked_cosine_similarity_with_gradients` | Similarity, gradient in x, gradient in y |

Each of the three normalization methods also has a `_jvp` variant
with the direction vector immediately after x. The Jacobians are
symmetric, so the same call handles reverse-mode derivatives.
These methods exclude learned gains and biases. Apply such a gain
to an upstream gradient before passing it to the JVP.

```rust
use puremp::{Float, RoundingMode::Nearest};

let f = |v| Float::from_f64(v, 80, Nearest);
let x = [f(3.), f(4.)];
let v = [f(-4.), f(3.)];
let (cos, dx, dy) = Float::checked_cosine_similarity_with_gradients(
    &x, &v, 80, Nearest)?;
assert!(cos.is_zero());
assert_eq!(dx[0].to_f64(), -0.16);
assert_eq!(dy[1].to_f64(), 0.16);
let radial = Float::checked_l2_normalize_jvp(&x, &x, 80, Nearest)?;
assert!(radial.iter().all(Float::is_zero));
# Ok::<(), puremp::Error>(())
```

Inputs must be finite and have matching nonzero lengths. The denominator
must be positive. A nonnegative ε is added inside the square root, so a
positive ε makes LayerNorm defined even on a constant vector. Zero
vectors have undefined cosine similarity.

For these operations the alignment limit is 2²⁰ occupied or intervening
bits per component and 2²⁹ aligned bits per vector. The common scale is
chosen independently for each vector. An extreme common exponent is
inexpensive, while very different exponents in one vector can exhaust
the alignment budget.

## Smooth activations

Use `x.checked_silu(p, mode)` for x σ(x) and `x.checked_gelu(p, mode)`
for x Φ(x), where Φ is the standard normal cumulative distribution
function. The latter evaluates the Gaussian definition of GELU. It is
useful for measuring the error of a polynomial or tanh approximation.

The `_derivative` variants give the derivative at x. Each
`_and_derivative` variant shares the distribution tail between the
value and slope. For positive x the derivative can be greater than
one, even when the function value rounds to x.

```rust
use puremp::{Float, RoundingMode::Nearest};
let x = Float::from_f64(1., 53, Nearest);
let (y, slope) = x.checked_gelu_and_derivative(53, Nearest)?;
assert_eq!(y.to_f64(), 0.8413447460685429);
assert_eq!(slope.to_f64(), 1.0833154705876864);
# Ok::<(), puremp::Error>(())
```

## Scaled dot-product attention

With the `matrix` and `float` features, use
`queries.checked_scaled_dot_product_attention(&keys, &values, mask, p, mode)`
for a single head. Queries and keys have width d. Each key has a value
row of any positive width. The result has one row per query and the
same width as the values.

```rust
use puremp::{AttentionMask, Float, Matrix, RoundingMode::Nearest};
let f = |x| Float::from_f64(x, 80, Nearest);
let q = Matrix::new(2, 1, vec![f(1.), f(0.)]);
let k = Matrix::new(2, 1, vec![f(2.), f(1.)]);
let v = Matrix::new(2, 1, vec![f(4.), f(8.)]);
let mask = AttentionMask::Causal { offset: 0 };
let y = q.checked_scaled_dot_product_attention(&k, &v, mask, 80, Nearest)?;
assert_eq!(y.as_slice(), [f(4.), f(6.)]);
# Ok::<(), puremp::Error>(())
```

Use `AttentionMask::Full` for all keys, `Causal { offset }` to include a
cached prefix of the given length, or `Explicit(&mask)` with a Boolean
matrix of shape (queries, keys). A true entry makes the key visible.
Every query must see at least one key. All data entries must be finite.

For each query, the implementation takes exact differences of the
dot products before division by √d. Equal scores share an exponential.
The value sum is centered at the exact mean of the highest-scoring
group, which preserves small corrections even in highly concentrated
attention. If all visible scores agree, the output is the exact
arithmetic mean of the visible values rounded once per column.
The alignment limits above apply separately to each query,
to the keys and to the values. There is also a 2²⁹-bit limit on integer
scores per query.

Use `checked_attention_weights` to inspect the probabilities, with
zeros in masked positions. Multiplying these rounded weights by the
values can give different results from the fused call, which rounds
only the output. The fused call works one query at a time. With the
`parallel` feature, `checked_scaled_dot_product_attention_parallel`
processes independent query rows concurrently.

### Reusing keys and values

`AttentionPlan::new(&keys, &values)` stores the aligned integers for a
fixed head. It owns the data, so callers can drop the input matrices.
Use `apply` for the weighted values or `weights` for probabilities,
passing the queries, mask, precision and rounding mode on each call.
`apply_parallel` and `weights_parallel` distribute query rows with the
`parallel` feature.

For a query chunk starting at absolute position `offset`,
`apply_window(&q, offset, width, p, m)` visits only the last `width`
keys through each query's position. Width includes the current key.
This avoids allocating the rectangular Boolean mask. Width must be
positive and every query must see an existing key.

`weights_window` returns only `min(width, key_count)` probabilities
per row. Row i starts at key max(0, offset + i + 1 − width), lists
visible keys in order and fills unused columns on the right with zeros.
The `parallel` feature adds `apply_window_parallel` and
`weights_window_parallel` for batches of queries.

```rust
use puremp::{AttentionPlan, Float, Matrix, RoundingMode::Nearest};
let f = |x| Float::from_f64(x, 53, Nearest);
let keys = Matrix::filled(f(0.), 4, 1);
let values = Matrix::new(4, 1, [1., 3., 5., 7.].map(f).to_vec());
let plan = AttentionPlan::new(&keys, &values)?;
let q = Matrix::filled(f(0.), 2, 1);
let out = plan.apply_window(&q, 2, 2, 80, Nearest)?;
assert_eq!(out.as_slice(), [f(4.), f(6.)]);
let w = plan.weights_window(&q, 0, 2, 80, Nearest)?;
assert_eq!(w.as_slice(), [f(1.), f(0.), f(0.5), f(0.5)]);
let g = Matrix::filled(f(1.), 2, 1);
let (dq, dk, dv) = plan.vjp_window(&q, &g, 2, 2, 80, Nearest)?;
assert_eq!(dq, q);
assert_eq!(dk, keys);
assert_eq!(dv.as_slice(), [f(0.), f(0.5), f(1.), f(0.5)]);
let tangent = plan.jvp_window(&q, (&q, &keys, &values), 2, 2, 80, Nearest)?;
assert_eq!(tangent, out);
# Ok::<(), puremp::Error>(())
```

### Incremental decoding

Save the current `key_count()` before appending a chunk. This is the
offset for the new queries. For example, a two-row chunk after a
three-row prefix has positions 3 and 4.

```rust
use puremp::{AttentionPlan, Float, Matrix, RoundingMode::Nearest};
let f = |x| Float::from_f64(x, 53, Nearest);
let keys = Matrix::filled(f(0.), 3, 1);
let values = Matrix::new(3, 1, [1., 2., 3.].map(f).to_vec());
let mut plan = AttentionPlan::new(&keys, &values)?;
let prefix = plan.key_count();
let q = Matrix::filled(f(0.), 2, 1);
let next = Matrix::new(2, 1, [4., 5.].map(f).to_vec());
plan.append(&q, &next)?;
let y = plan.apply_window(&q, prefix, 2, 80, Nearest)?;
assert_eq!(y.as_slice(), [f(3.5), f(4.5)]);
let recent = plan.slice(3, 2)?;
assert_eq!(recent.key_count(), 2);
# Ok::<(), puremp::Error>(())
```

`append` checks both matrices and the combined alignment budgets before
changing either matrix. It shifts existing integers only if the new
chunk needs a finer binary scale. `extended` keeps the original prefix
available and returns a separate plan. `slice(start, count)` copies a
nonempty contiguous range, resets its positions to start at zero, and
recomputes its alignment. Use the new length for subsequent offsets.

### Differentiating attention

A plan accepts `jvp(&q, (&dq, &dk, &dv), mask, p, m)` and
`vjp(&q, &upstream, mask, p, m)`. Replace `mask` with `offset, width`
in `jvp_window` and `vjp_window` to avoid allocating an explicit mask.
All directions and gradients have the full shapes of their inputs.
Keys outside every window receive exact zero gradients. Temporary
score and tangent arrays use one entry per visible key.

All four methods have `_parallel` variants. Reverse mode computes
query contributions in bounded batches. It combines them in query
order before rounding, so the thread count does not change results.
Calls with very large individual rows can fall back to serial evaluation.

Pass the three directions together to
`checked_scaled_dot_product_attention_jvp`. For fixed visibility, let
T = dQ Kᵀ + Q dKᵀ. The output direction in each row is the weighted
mean of dV plus the weighted covariance of T and V divided by √d.
Both terms use the original attention distribution. Centering on
the highest scores retains small derivatives at saturation.

```rust
use puremp::{AttentionMask, Float, Matrix, RoundingMode::Nearest};
let f = |x| Float::from_f64(x, 80, Nearest);
let q = Matrix::filled(f(0.), 1, 1);
let k = Matrix::new(2, 1, vec![f(2.), f(1.)]);
let v = Matrix::new(2, 1, vec![f(4.), f(8.)]);
let dq = Matrix::filled(f(1.), 1, 1);
let zero = Matrix::filled(f(0.), 2, 1);
let dy = q.checked_scaled_dot_product_attention_jvp(
    &k, &v, (&dq, &zero, &zero), AttentionMask::Full, 80, Nearest)?;
assert_eq!(dy.get(0, 0), &f(-1.));
# Ok::<(), puremp::Error>(())
```

For reverse mode use `checked_scaled_dot_product_attention_vjp` with an
upstream matrix G of the same shape as the output. It returns gradients
for Q, K and V, in that order. If P is the attention matrix, U = G Vᵀ
and Hᵢⱼ = Pᵢⱼ (Uᵢⱼ − Σₖ Pᵢₖ Uᵢₖ), the three gradients are

```text
dQ = H K / √d       dK = Hᵀ Q / √d       dV = Pᵀ G.
```

Both derivative calls use the exact scores and fixed visibility.
The reverse pass aligns each complete matrix separately and accumulates
uniform-row contributions as rational numbers. For small attention
matrices it groups the other coefficients by key and accumulates the
products for dK and dV exactly between directed bounds. Large inputs
stream one query at a time to bound storage. A small ambiguous result
can trigger an exact check for cancellation between rows whose sorted
score differences coincide. If the available precision and exact checks
cannot settle a rounding decision, the method returns a resource error.

## Low-precision interchange formats

Use `FloatFormat::encode` to round an arbitrary-precision value directly
to its bit pattern. `decode` recovers the value at the format's precision.
`quantize` combines both operations. Signed zeros and subnormals are
preserved. NaNs use a canonical encoding where available.

| Format | Width | Precision | Smallest positive | Largest finite |
| --- | ---: | ---: | ---: | ---: |
| `Binary16` | 16 | 11 | 2⁻²⁴ | 65504 |
| `BFloat16` | 16 | 8 | 2⁻¹³³ | 255 × 2¹²⁰ |
| `E5M2` | 8 | 3 | 2⁻¹⁶ | 57344 |
| `E4M3Fn` | 8 | 4 | 2⁻⁹ | 448 |
| `E3M2` | 6 | 3 | 2⁻⁴ | 28 |
| `E2M3` | 6 | 4 | 2⁻³ | 7.5 |
| `E2M1` | 4 | 2 | 2⁻¹ | 6 |

`Binary32` and `Binary64` are also available. Use `FloatOverflow::Saturate`
to clamp overflow and infinities to the largest finite magnitude.
`FloatOverflow::Native` produces infinity for IEEE formats and E5M2,
NaN for E4M3Fn, and an overflow error for FP4 and FP6. Directed
rounding toward the smaller magnitude maps finite inputs above the
range to the finite endpoint in either policy. NaN inputs to FP4 or
FP6 give a domain error.

A value immediately above the midpoint between 1 and 1.125 illustrates
why a single rounding matters.

```rust
use puremp::{Float, FloatFormat::E4M3Fn, FloatOverflow::Native, RoundingMode::Nearest};
let tie = Float::from_f64(1.0625, 128, Nearest);
let x = tie.next_up();
assert_eq!(tie.to_f64(), x.to_f64());
assert_eq!(E4M3Fn.encode(&tie, Nearest, Native)?, 0x38);
assert_eq!(E4M3Fn.encode(&x, Nearest, Native)?, 0x39);
assert_eq!(E4M3Fn.quantize(&x, Nearest, Native)?.to_f64(), 1.125);
# Ok::<(), puremp::Error>(())
```

## Microscaling and exact dot products

`MxBlock` represents 32 FP4, FP6 or FP8 numbers with a shared E8M0
power-of-two scale. The default scale exponent is the difference
between the leading exponent of the largest magnitude and the largest
finite element exponent. It is clamped to [−127, 127]. An all-zero
block uses unit scale. Rounding may saturate the largest elements.
Use `quantize_with_scale` to compare alternative scaling policies.

```rust
use puremp::{Float, FloatFormat::{E2M1, E4M3Fn}, MxBlock, RoundingMode::Nearest};
let x = (0..32).map(|i| Float::from_f64(i as f64, 53, Nearest)).collect::<Vec<_>>();
let a = MxBlock::quantize(E2M1, &x, Nearest)?;
let b = MxBlock::quantize(E4M3Fn, &x, Nearest)?;
let dot = MxBlock::checked_dot(&[a], &[b], 80, Nearest)?;
assert_eq!(dot, Float::checked_dot(&a.decode(), &b.decode(), 80, Nearest)?);
assert_eq!(a.to_bytes().len(), 17);
assert_eq!(MxBlock::from_bytes(E2M1, &a.to_bytes())?, a);
# Ok::<(), puremp::Error>(())
```

A dot product accepts equal numbers of blocks. Formats and scales can
vary independently on each side. Each element becomes an integer
multiple of its least subnormal. Products and block sums are exact,
with one rounding at the end of the whole vector. This separates
the effects of quantizing the inputs from those of a low-precision
accumulator.

The scale byte is the exponent plus 127. `to_bytes` writes this byte
followed by the 32 element fields, starting at the least significant
bit of the first data byte. Keep the format separately. This packing
is specific to puremp. The block API rejects code 255 for the scale,
nonfinite elements and incorrect lengths. For repeated writes, allocate
`byte_len()` bytes once and pass the buffer to `write_bytes` on each
block or matrix. A length error leaves the destination unchanged.

### Separate element and scale tensors

With `matrix` enabled, use `MxMatrix::to_planes` and `from_planes`
to exchange two row-major tensors. The element tensor has the
logical matrix shape. The E8M0 tensor has shape
`[rows, ceil(cols/32)]`. A short final block in a row has one
scale. Its elements run directly into the next row's elements,
even when the next row starts inside a byte. Only the unused high
bits of the final byte are zero-padded.

| Format | ONNX element type | `ml_dtypes` element dtype |
| --- | --- | --- |
| `E2M1` | `FLOAT4E2M1` | `float4_e2m1fn` |
| `E2M3` | `FLOAT6E2M3` | `float6_e2m3fn` |
| `E3M2` | `FLOAT6E3M2` | `float6_e3m2fn` |
| `E4M3Fn` | `FLOAT8E4M3FN` | `float8_e4m3fn` |
| `E5M2` | `FLOAT8E5M2` | `float8_e5m2` |
| shared scale | `FLOAT8E8M0` | `float8_e8m0fnu` |

Use `MxPacking::Packed` for ONNX
[TensorProto.raw_data](https://github.com/onnx/onnx/blob/v1.24.0/onnx/onnx.proto).
FP4 stores the earlier element in the low nibble. FP6 stores four
successive codes in three bytes, least significant bits first.
FP8 uses one byte per element. FP6 requires ONNX IR 14.
Use `MxPacking::Bytes` for `ml_dtypes`, with one byte per element and
the unused high bits clear. The scale tensor is identical for both.
The pairing and choice of block axis are conventions of this API.
Keep the two tensor names, shapes and types alongside the payloads.

### Quantized linear layers

With `matrix` enabled, `MxMatrix` stores feature vectors in rows.
`quantize` and `quantize_with_scales` require a positive multiple
of 32 columns. For any positive width use `quantize_padded`, with
either `None` or an explicit row-major scale tensor. The local
`to_bytes` representation always writes complete blocks. It fills
the unused codes with positive zeros, which `from_bytes` checks
when reading a partial row. Decoding, signed-zero handling and
matrix products use only the logical columns.

```rust
use puremp::{Float, FloatFormat::{E2M1, E4M3Fn}, Matrix, MxMatrix, RoundingMode::Nearest};
let inputs = Matrix::filled(Float::from_f64(1., 53, Nearest), 3, 64);
let weights = Matrix::filled(Float::from_f64(2., 53, Nearest), 5, 64);
let x = MxMatrix::quantize(E4M3Fn, &inputs, Nearest)?;
let w = MxMatrix::quantize(E2M1, &weights, Nearest)?;
let y = x.checked_matmul_transposed(&w, 53, Nearest)?;
assert_eq!((y.rows(), y.cols()), (3, 5));
assert_eq!(y.get(0, 0).to_f64(), 128.);
# Ok::<(), puremp::Error>(())
```

The product X Wᵀ works on the codes directly, with a single rounding
per output entry. Passing the same matrix as both operands builds its
Gram matrix and uses symmetry to skip duplicate dot products.
`checked_matmul_transposed_parallel` splits the output across workers,
including for a single input row.
