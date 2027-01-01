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

See the [mathematical guide](../docs/machine_learning.md) for the
algorithms, domain restrictions and alignment limits.
