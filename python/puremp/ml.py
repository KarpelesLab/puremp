"""High-precision reference operations for machine learning.

A vector is a flat iterable. For batches use a FloatMatrix with one
example per row. Scalar outputs become one-column matrices for batches.
All inputs are finite, logarithms are natural, and indices start at zero.
"""
import ctypes as _ct
import operator as _op

from . import (Float, FloatMatrix, Int, RoundingMode, _CInt, _F, _FM, _Size,
               _U64, _fm, _mode, _precision, _size)

__all__ = [
    "softmax", "log_softmax", "softmax_entropy", "softmax_kl_divergence",
    "softmax_cross_entropy", "softmax_cross_entropy_with_gradient",
    "softmax_jvp", "log_softmax_jvp", "layer_norm", "layer_norm_jvp",
    "rms_norm", "rms_norm_jvp", "l2_normalize", "l2_normalize_jvp",
    "cosine_similarity", "cosine_similarity_with_gradients",
    "attention_weights", "scaled_dot_product_attention",
]

for _name in ("softmax", "log_softmax", "softmax_entropy", "l2_normalize"):
    _fm.optional(_name, _FM, _FM, _U64, _CInt)
for _name in ("softmax_jvp", "log_softmax_jvp", "softmax_kl_divergence",
              "l2_normalize_jvp", "cosine_similarity", "cosine_similarity_with_gradients"):
    _fm.optional(_name, _FM, _FM, _FM, _U64, _CInt)
for _name in ("layer_norm", "rms_norm"):
    _fm.optional(_name, _FM, _FM, _F, _U64, _CInt)
    _fm.optional(_name + "_jvp", _FM, _FM, _FM, _F, _U64, _CInt)
for _name in ("softmax_cross_entropy", "softmax_cross_entropy_with_gradient"):
    _fm.optional(_name, _FM, _FM, _ct.POINTER(_Size), _Size, _U64, _CInt)
_mask_args = (_ct.POINTER(_ct.c_uint8), _Size, _Size, _U64, _CInt)
_fm.optional("attention_weights", _FM, _FM, _FM, *_mask_args)
_fm.optional("scaled_dot_product_attention", _FM, _FM, _FM, _FM, *_mask_args, _Size)


def _vector(x):
    if isinstance(x, FloatMatrix):
        return x
    # Preserve integers wider than binary64 and existing Float precisions.
    return FloatMatrix(([Float(v, max(53, int(v).bit_length())) if isinstance(v, (Int, int))
                         else Float(v) for v in x],))


def _call(name, inputs, precision, rounding, *, before=(), after=()):
    bits = (max(v.precision for v in inputs) or 53) if precision is None else _precision(precision)
    ptr = _fm.require(name)(*inputs, *before, bits, _mode(rounding, RoundingMode), *after)
    return FloatMatrix._own(ptr, ValueError)


_no_epsilon = object()


def _rows(name, x, precision, rounding, *others, epsilon=_no_epsilon, scalar=False):
    batch = isinstance(x, FloatMatrix)
    if any(isinstance(v, FloatMatrix) != batch for v in others):
        raise TypeError("expected either all vectors or all FloatMatrix inputs")
    inputs = [_vector(x)] + [_vector(v) for v in others]
    if epsilon is not _no_epsilon:
        inputs.append(Float(epsilon))
    result = _call(name, inputs, precision, rounding)
    if batch:
        return result
    return result[0, 0] if scalar else result[0]


def softmax(x, precision=None, rounding=RoundingMode.NEAREST):
    """Probabilities from logits, separately for each row."""
    return _rows("softmax", x, precision, rounding)


def log_softmax(x, precision=None, rounding=RoundingMode.NEAREST):
    """Log probabilities without first rounding probabilities."""
    return _rows("log_softmax", x, precision, rounding)


def softmax_entropy(x, precision=None, rounding=RoundingMode.NEAREST):
    """Shannon entropy in nats from logits."""
    return _rows("softmax_entropy", x, precision, rounding, scalar=True)


def softmax_kl_divergence(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """KL(softmax(x) || softmax(y)) in nats."""
    return _rows("softmax_kl_divergence", x, precision, rounding, y, scalar=True)


def _loss(x, target, precision, rounding, gradient):
    batch = isinstance(x, FloatMatrix)
    a = _vector(x)
    indices = tuple(_size(k) for k in target) if batch else (_size(target),)
    if len(indices) != a.rows or any(i >= a.cols for i in indices):
        raise ValueError("expected one valid class index per row")
    labels = (_Size * len(indices))(*indices)
    name = "softmax_cross_entropy" + ("_with_gradient" if gradient else "")
    y = _call(name, (a,), precision, rounding, before=(labels, len(indices)))
    if not gradient:
        return y if batch else y[0, 0]
    if batch:
        return y.columns(0, 1), y.columns(1, a.cols)
    row = y[0]
    return row[0], row[1:]


def softmax_cross_entropy(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Loss for a zero-based class index or one index per batch row."""
    return _loss(x, target, precision, rounding, False)


def softmax_cross_entropy_with_gradient(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Return (loss, gradient) with the logit gradient rounded directly."""
    return _loss(x, target, precision, rounding, True)


def softmax_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the softmax Jacobian or cross-entropy Hessian to v."""
    return _rows("softmax_jvp", x, precision, rounding, v)


def log_softmax_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the log-softmax Jacobian to v."""
    return _rows("log_softmax_jvp", x, precision, rounding, v)


def layer_norm(x, epsilon=0, precision=None, rounding=RoundingMode.NEAREST):
    """Center and scale using population variance plus epsilon."""
    return _rows("layer_norm", x, precision, rounding, epsilon=epsilon)


def layer_norm_jvp(x, v, epsilon=0, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the LayerNorm Jacobian to v."""
    return _rows("layer_norm_jvp", x, precision, rounding, v, epsilon=epsilon)


def rms_norm(x, epsilon=0, precision=None, rounding=RoundingMode.NEAREST):
    """Scale by the reciprocal square root of mean square plus epsilon."""
    return _rows("rms_norm", x, precision, rounding, epsilon=epsilon)


def rms_norm_jvp(x, v, epsilon=0, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the RMSNorm Jacobian to v."""
    return _rows("rms_norm_jvp", x, precision, rounding, v, epsilon=epsilon)


def l2_normalize(x, precision=None, rounding=RoundingMode.NEAREST):
    """Return a unit vector in the direction of x."""
    return _rows("l2_normalize", x, precision, rounding)


def l2_normalize_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the unit-vector Jacobian to v."""
    return _rows("l2_normalize_jvp", x, precision, rounding, v)


def cosine_similarity(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return the normalized dot product."""
    return _rows("cosine_similarity", x, precision, rounding, y, scalar=True)


def cosine_similarity_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (cosine similarity, x gradient, y gradient)."""
    packed = _rows("cosine_similarity_with_gradients", x, precision, rounding, y)
    if isinstance(packed, FloatMatrix):
        n = x.cols
        return packed.columns(0, 1), packed.columns(1, n), packed.columns(1 + n, n)
    n = len(packed) // 2
    return packed[0], packed[1:1+n], packed[1+n:]


def _attention(name, inputs, mask, causal_offset, precision, rounding, after=()):
    if not all(isinstance(x, FloatMatrix) for x in inputs):
        raise TypeError("attention requires FloatMatrix operands")
    full = _Size(-1).value
    data, count, offset = None, 0, full
    if causal_offset is not None:
        offset = _size(causal_offset)
        if offset == full:
            raise OverflowError("causal offset must be smaller than SIZE_MAX")
    if mask is not None:
        if causal_offset is not None:
            raise ValueError("a causal offset and an explicit mask cannot be combined")
        q, k = inputs[:2]
        rows, cols = q.rows, k.rows
        flat = []
        height = 0
        for row in mask:
            values = [_op.index(v) for v in row]
            if len(values) != cols or any(v not in (0, 1) for v in values):
                raise ValueError("expected one Boolean per key")
            flat.extend(values)
            height += 1
        if height != rows:
            raise ValueError("expected one mask row per query")
        count = len(flat)
        data = (_ct.c_uint8 * count)(*flat)
    return _call(name, inputs, precision, rounding, before=(data, count, offset), after=after)


def attention_weights(queries, keys, *, mask=None, causal_offset=None, precision=None,
                      rounding=RoundingMode.NEAREST):
    """Return softmax(Q K^T / sqrt(d)) with zeros at hidden keys."""
    return _attention("attention_weights", (queries, keys), mask, causal_offset, precision, rounding)


def scaled_dot_product_attention(queries, keys, values, *, mask=None, causal_offset=None,
                                 precision=None, rounding=RoundingMode.NEAREST, threads=1):
    """Single-head attention with one final rounding and optional causal or Boolean mask."""
    return _attention("scaled_dot_product_attention", (queries, keys, values), mask, causal_offset,
                      precision, rounding, (_size(threads),))
