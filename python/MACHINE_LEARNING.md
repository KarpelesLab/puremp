# Machine learning reference calculations

Use `puremp.ml` to check forward and backward passes with arbitrary
precision. Each output is rounded directly to the requested precision
in bits. The default is the largest input precision and ties round to
even. You can also request directed rounding with `RoundingMode`.
All logarithms are natural. Invalid inputs or failure to certify the
rounding raise `ValueError`.

## Gradients for confident predictions

A target probability that rounds to one can still have a measurable
logit gradient. Evaluate the loss and gradient together to retain it.

```pycon
>>> from puremp import Float, FloatMatrix, RoundingMode, ml
>>> x = Float(1000, 80)
>>> ml.softmax([x, 0])[0] == 1
True
>>> loss, grad = ml.softmax_cross_entropy_with_gradient([x, 0], 0)
>>> loss > 0 and grad[0] < 0 and grad[0] == -grad[1]
True
>>> x.binary_cross_entropy_with_logits_and_gradient(1) == (loss, grad[0])
True
>>> x.sigmoid_derivative() > 0
True

```

For binary loss, the target can be any probability in [0, 1].
Use `x.binary_cross_entropy_with_logits(target)` for just the loss.
The sigmoid derivative is the second derivative of this loss.

For soft labels or class counts, supply one nonnegative weight per
class. Weights are normalized by the row sum, which must be positive.
Use `ml.softmax_weighted_cross_entropy` for just the loss.

```pycon
>>> loss, g = ml.softmax_weighted_cross_entropy_with_gradient([0, 0], [1, 3])
>>> g == (0.25, -0.25)
True
>>> loss == ml.softmax_weighted_cross_entropy([0, 0], [2, 6])
True

```

## Vectors and batches

Pass a flat iterable for one example. Vector results are tuples of
`Float` values. Pass a `FloatMatrix` to work on all rows in one call.
For batches, every result is a matrix, including a one-column matrix
for each scalar result. The class indices start at zero.

```pycon
>>> logits = FloatMatrix([[1, 1, 1], [0, 2, -1]], 113)
>>> losses, gradients = ml.softmax_cross_entropy_with_gradient(logits, [1, 2])
>>> losses.shape, gradients.shape
((2, 1), (2, 3))
>>> losses[1, 0] == ml.softmax_cross_entropy(logits[1], 2)
True
>>> hv = ml.softmax_jvp(logits, FloatMatrix([[1, 1, 1], [0, 1, 0]]))
>>> hv[0] == (0, 0, 0)
True
>>> ml.softmax_entropy(logits)[0, 0] > ml.softmax_entropy(logits)[1, 0]
True

```

Use `ml.log_softmax` for log probabilities and `ml.softmax_kl_divergence(x, y)`
for KL divergence between the distributions given by two logit vectors.
`ml.softmax_jvp(x, v)` computes both the softmax Jacobian applied to v
and the categorical cross-entropy Hessian applied to v. The analogous
forward product for log probabilities is `ml.log_softmax_jvp(x, v)`.
For a backward pass use `ml.log_softmax_vjp(x, upstream)`. The two
log-softmax products generally give different answers.

Use `ml.softmax_entropy_with_gradient(x)` for an entropy regularizer.
For distillation, the last output of
`ml.softmax_kl_divergence_with_gradients(teacher, student)` is the
gradient with respect to the student logits. All three outputs below
remain nonzero even when the leading probabilities round to one.

```pycon
>>> teacher, student = [10000, 0], [9999, 0]
>>> loss, dt, ds = ml.softmax_kl_divergence_with_gradients(teacher, student)
>>> loss > 0 and dt[0] > 0 and ds[0] < 0
True
>>> ml.log_softmax_vjp(teacher, [-1, 0]) == ml.softmax_cross_entropy_with_gradient(teacher, 0)[1]
True

```

### Symmetric comparisons

Use `ml.softmax_jensen_shannon_divergence` for a symmetric loss bounded
by ln 2. `ml.softmax_squared_hellinger_distance` ranges from zero to one.
`ml.softmax_bhattacharyya_distance` returns the negative logarithm of
the overlap, while `ml.softmax_bhattacharyya_coefficient` gives the
overlap directly. `ml.softmax_triangular_discrimination` sums
(Pᵢ − Qᵢ)² / (Pᵢ + Qᵢ). `ml.softmax_total_variation_distance` gives
half the sum of absolute differences and takes sign(0) = 0 for a tie.
All take two logit vectors or two matching batches. Append
`_with_gradients` for the two gradients in argument order.

```pycon
>>> metric = ml.softmax_jensen_shannon_divergence_with_gradients
>>> value, dx, dy = metric([0, 1], [-2, 0], precision=113)
>>> metric([-2, 0], [0, 1], precision=113) == (value, dy, dx)
True
>>> 0 < value < 1 and dx[0] > 0 and dy[0] < 0
True

```

## Sparse class probabilities

`ml.sparsemax` projects onto the probability simplex. `ml.entmax15`
uses the 1.5-entmax transformation. Both select the support exactly
and accept either a vector or a batch. The associated losses stay
finite for a class with zero probability.

```pycon
>>> x = [1, .5, -2]
>>> ml.sparsemax(x) == (.75, .25, 0)
True
>>> ml.sparsemax_loss_with_gradient(x, 2) == (3.0625, (.75, .25, -1))
True
>>> ml.entmax15(x)[2] == 0
True
>>> ml.entmax15_loss_with_gradient(x, 2)[1][2] == -1
True

```

Use `ml.sparsemax_loss` or `ml.entmax15_loss` for the value alone.
Both Jacobians are symmetric, so `ml.entmax15_jvp` and
`ml.sparsemax_jvp` work in either direction. The latter raises
`ValueError` at support changes. Use
`ml.sparsemax_directional_derivative(x, v)` to differentiate from the
right even at those points. The [formulas and alignment limits](../docs/machine_learning.md#sparse-class-probabilities)
also apply to matrix rows.

## Normalization and activations

`layer_norm` uses population variance. `rms_norm` uses the mean square.
Both add `epsilon` inside the square root and omit learned weights and
biases. `l2_normalize` produces unit vectors. Each has a `_jvp` variant
taking a direction vector as its second argument. The same product
applies to an upstream gradient because these Jacobians are symmetric.

```pycon
>>> ml.layer_norm([2**400, 2**400 + 1]) == (-1, 1)
True
>>> ml.rms_norm_jvp([3, 4], [3, 4]) == (0, 0)
True
>>> cos, dx, dy = ml.cosine_similarity_with_gradients([3, 4], [-4, 3])
>>> cos == 0 and dx == (-.16, .12) and dy == (.12, .16)
True
>>> y, slope = Float(1).gelu_and_derivative()
>>> float(y), float(slope)
(0.8413447460685429, 1.0833154705876864)

```

`Float.silu` and `Float.gelu` have separate `_derivative` and joint
`_and_derivative` methods. GELU uses the Gaussian CDF. The activation,
binary loss and derivative methods are also object ufuncs in
[`puremp.numpy`](NUMPY.md).

## Single-head attention

Queries and keys have the same positive width d. Each key has a value
row. The result is softmax(Q Kᵀ / √d) V. Inspect probabilities separately
with `ml.attention_weights`. The fused calculation retains precision
through the weighted sum, so rounding intermediate probabilities can
produce a different result.

```pycon
>>> q = FloatMatrix([[1], [0]], 96)
>>> k = FloatMatrix([[2], [1]], 96)
>>> v = FloatMatrix([[4], [8]], 96)
>>> out = ml.scaled_dot_product_attention(q, k, v, causal_offset=0, threads=0)
>>> out == FloatMatrix([[4], [6]])
True
>>> weights = ml.attention_weights(q, k, mask=[[False, True], [True, True]])
>>> weights == FloatMatrix([[0, 1], [.5, .5]])
True

```

By default every key is visible. A causal offset includes keys through
index i + offset for query i. Use the length of a cached prefix as the
offset. Alternatively pass a Boolean mask with one entry per query/key
pair. Each query needs at least one visible key. `threads=1` is serial,
`threads=0` selects automatic scheduling and larger limits require a
parallel build.

For repeated queries with fixed keys and values, `ml.AttentionPlan`
aligns and stores the data once. `apply_window` visits the last
`width` keys through the current position without building a mask.
`weights_window` lists probabilities from the oldest visible key,
padding on the right with zeros to `min(width, plan.key_count)` columns.
All plan evaluations accept `threads`. Use `jvp` and `vjp` to differentiate
with a fixed mask, or `jvp_window` and `vjp_window` for a sliding window.
Pass the full key and value directions. The returned key and value
gradients include zeros for keys outside every window.

```pycon
>>> plan = ml.AttentionPlan(k, v)
>>> plan.apply(q, causal_offset=0) == out
True
>>> plan.apply_window(q, offset=0, width=1) == v
True
>>> plan.weights_window(q, offset=0, width=2) == FloatMatrix([[1, 0], [.5, .5]])
True

```

Python plans are immutable. `extended` returns a copy with additional
rows and `slice(start, count)` makes a separate plan for a nonempty range.
A slice retains the default precision and restarts positions at zero.

```pycon
>>> longer = plan.extended(k, v)
>>> plan.key_count, longer.key_count
(2, 4)
>>> longer.apply_window(q, offset=plan.key_count, width=1) == v
True
>>> longer.slice(2, 2).apply(q) == plan.apply(q)
True

```

Use the same mask for forward and reverse differentiation. A directional
derivative takes three input directions. Reverse mode takes a matrix
shaped like the output and returns gradients for the three inputs.

```pycon
>>> zero = FloatMatrix([[0], [0]])
>>> ones = FloatMatrix([[1], [1]])
>>> dy = ml.scaled_dot_product_attention_jvp(q, k, v, ones, zero, zero, causal_offset=0)
>>> dy == FloatMatrix([[0], [-1]])
True
>>> dq, dk, dv = ml.scaled_dot_product_attention_vjp(q, k, v, ones, causal_offset=0)
>>> dq == dy, dk == zero, dv == FloatMatrix([[1.5], [.5]])
(True, True, True)
>>> plan.jvp_window(q, ones, zero, zero, 0, 2, threads=0) == dy
True
>>> plan.vjp_window(q, ones, 0, 2) == (dq, dk, dv)
True

```

See the [mathematical guide](../docs/machine_learning.md) for the
algorithms, domain restrictions and alignment limits.

### Checking a backward pass with finite differences

This example uses a cached key, two queries and three classes. The output
of attention goes through RMSNorm and then a cross-entropy loss with 10%
label smoothing. Sum the two losses, so each row of the loss gradient
enters the backward pass without a batch-size factor.

```pycon
>>> q = FloatMatrix([[1, 2], [0, -1]], 192)
>>> k = FloatMatrix([[1, 0], [-1, 1], [2, -1]], 192)
>>> v = FloatMatrix([[2, 1, 0], [1, -2, 3], [1, 1, -1]], 192)
>>> labels = FloatMatrix([[28, 1, 1], [1, 1, 28]])
>>> def forward(q, k, v):
...     a = ml.scaled_dot_product_attention(q, k, v, causal_offset=1)
...     logits = ml.rms_norm(a, epsilon=1/64)
...     return a, logits
>>> a, logits = forward(q, k, v)
>>> losses, g = ml.softmax_weighted_cross_entropy_with_gradient(logits, labels)
>>> upstream = ml.rms_norm_jvp(a, g, epsilon=1/64)
>>> gradients = ml.scaled_dot_product_attention_vjp(q, k, v, upstream, causal_offset=1)
>>> [grad.shape for grad in gradients]
[(2, 2), (3, 2), (3, 3)]

```

Perturb each of the 19 input entries separately. A centered difference
has truncation error of order h², while the subtraction and division can
amplify rounding errors by a factor of 1/h. Here 192 bits leave room for
a step of 2⁻⁶⁰. Keep the operands as `Float` throughout the calculation.
Converting the perturbed inputs to binary64 would erase the step at 1.

```pycon
>>> h = Float(2.**-60, 192)
>>> def difference(which, i, j):
...     def shifted(step):
...         args = [q, k, v]
...         rows = [list(row) for row in args[which]]
...         rows[i][j] += step
...         args[which] = FloatMatrix(rows)
...         _, logits = forward(*args)
...         losses = ml.softmax_weighted_cross_entropy(logits, labels)
...         return Float.sum(row[0] for row in losses)
...     return (shifted(h) - shifted(-h)) / (2*h)
>>> errors = [abs(difference(which, i, j) - grad[i, j])
...           for which, grad in enumerate(gradients)
...           for i in range(grad.rows) for j in range(grad.cols)]
>>> len(errors), max(errors) < 2.**-110
(19, True)

```

The tolerance applies to this example. Each operation rounds its own
outputs, so a composition also carries the errors of earlier operations.

## Low-precision experiments

`FloatFormat` rounds directly from a `Float`, preserving tiny differences
at rounding boundaries. Choose binary16, bfloat16, FP8 (E5M2 or
E4M3FN), FP6 (E2M3 or E3M2) or FP4 (E2M1). Binary32 and binary64 are
available as reference formats.

```pycon
>>> from puremp.ml import FloatFormat as F, FloatOverflow, MxMatrix
>>> tie = Float("1.0625", 128)
>>> above = tie + Float(2.**-100, 128)
>>> float(above) == float(tie)
True
>>> hex(F.E4M3FN.encode(tie)), hex(F.E4M3FN.encode(above))
('0x38', '0x39')
>>> F.E4M3FN.decode(0x39) == 1.125
True
>>> F.E4M3FN.quantize(500, overflow=FloatOverflow.SATURATE) == 448
True

```

Use `MxMatrix` to experiment with a shared power-of-two scale for every
32 columns of each row. For widths other than a positive multiple of 32,
use `pad=True` to allow a short final block. Width zero is invalid.
Inputs and weights can use different formats. Their dot products are
exact until the single rounding of each output entry.

```pycon
>>> x = MxMatrix(FloatMatrix([[1]*64, [2]*64]), F.E4M3FN)
>>> w = MxMatrix(FloatMatrix([[3]*64]), F.E2M1)
>>> x.matmul_transposed(w, 80) == FloatMatrix([[192], [384]])
True
>>> saved = w.to_bytes()
>>> len(saved), list(w.scales)
(34, [126, 126])
>>> restored = MxMatrix.from_bytes(w.format, *w.shape, saved)
>>> restored.decode() == w.decode()
True

```

Supply `scales=` with one E8M0 code per block to override the automatic
choice. Code 127 means unit scale. Each block saturates outliers.
Packed bytes exclude dimensions and format, so store all three together.

### Exchange with NumPy and ONNX

Use separate row-major tensors for elements and E8M0 scales.
The elements have the original shape and the scales have shape
`(rows, ceil(cols / 32))`. There is no padding between rows.
The [packing table](../docs/machine_learning.md#separate-element-and-scale-tensors)
lists the element types.

```pycon
>>> w = MxMatrix(FloatMatrix([[1, 2, 3]] * 2), F.E2M1, scales=[127, 127], pad=True)
>>> e, s = w.to_planes()
>>> e.hex(), s.hex()
('422554', '7f7f')
>>> MxMatrix.from_planes(w.format, *w.shape, e, s).to_bytes() == w.to_bytes()
True
>>> list(w.to_planes(packed=False)[0])
[2, 4, 5, 2, 4, 5]

```

With NumPy and `ml_dtypes` installed, `w.to_numpy_planes()` gives
two read-only arrays with native element and scale dtypes.
`MxMatrix.from_numpy_planes(elements, scales)` accepts strided inputs
and preserves the codes, including signed zeros.

With ONNX installed, `elements, scales = w.to_onnx("W", "W_scale")`
returns two `TensorProto` objects ready to use as initializers.
`MxMatrix.from_onnx(elements, scales)` accepts inline `raw_data`
and `int32_data`. Load any external data first. FP6 needs ONNX IR 14.
These methods exchange tensor data. The graph must apply the E8M0
scale to each block along the last axis.
