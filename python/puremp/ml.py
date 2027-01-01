"""High-precision reference operations for machine learning.

A vector is a flat iterable. For batches use a FloatMatrix with one
example per row. Scalar outputs become one-column matrices for batches.
Vector inputs are finite, logarithms are natural, and indices start at zero.
"""
import ctypes as _ct
import operator as _op
from enum import IntEnum as _IntEnum

from . import (Float, FloatMatrix, Int, RoundingMode, _CInt, _F, _FM, _Size,
               _U64, _API, _Handle, _f, _fm, _integer, _mode, _precision, _size)

__all__ = [
    "sparsemax", "sparsemax_jvp", "sparsemax_directional_derivative",
    "sparsemax_loss", "sparsemax_loss_with_gradient",
    "entmax15", "entmax15_jvp", "entmax15_loss", "entmax15_loss_with_gradient",
    "softmax", "log_softmax", "softmax_entropy", "softmax_kl_divergence",
    "softmax_bhattacharyya_distance", "softmax_bhattacharyya_distance_with_gradients",
    "softmax_bhattacharyya_coefficient", "softmax_bhattacharyya_coefficient_with_gradients",
    "softmax_triangular_discrimination", "softmax_triangular_discrimination_with_gradients",
    "softmax_total_variation_distance", "softmax_total_variation_distance_with_gradients",
    "softmax_squared_hellinger_distance", "softmax_squared_hellinger_distance_with_gradients",
    "softmax_jensen_shannon_divergence", "softmax_jensen_shannon_divergence_with_gradients",
    "softmax_entropy_with_gradient", "softmax_kl_divergence_with_gradients", "log_softmax_vjp",
    "softmax_cross_entropy", "softmax_cross_entropy_with_gradient",
    "softmax_weighted_cross_entropy", "softmax_weighted_cross_entropy_with_gradient",
    "softmax_jvp", "log_softmax_jvp", "layer_norm", "layer_norm_jvp",
    "rms_norm", "rms_norm_jvp", "l2_normalize", "l2_normalize_jvp",
    "cosine_similarity", "cosine_similarity_with_gradients",
    "AttentionPlan", "attention_weights", "scaled_dot_product_attention", "scaled_dot_product_attention_jvp",
    "scaled_dot_product_attention_vjp", "FloatFormat", "FloatOverflow", "MxMatrix",
]

for _name in ("sparsemax", "entmax15", "softmax", "log_softmax", "softmax_entropy",
              "softmax_entropy_with_gradient", "l2_normalize"):
    _fm.optional(_name, _FM, _FM, _U64, _CInt)
for _name in ("sparsemax_jvp", "sparsemax_directional_derivative", "entmax15_jvp",
              "softmax_jvp", "log_softmax_jvp", "log_softmax_vjp",
              "softmax_bhattacharyya_distance", "softmax_bhattacharyya_distance_with_gradients",
              "softmax_bhattacharyya_coefficient", "softmax_bhattacharyya_coefficient_with_gradients",
              "softmax_triangular_discrimination", "softmax_triangular_discrimination_with_gradients",
              "softmax_total_variation_distance", "softmax_total_variation_distance_with_gradients",
              "softmax_squared_hellinger_distance", "softmax_squared_hellinger_distance_with_gradients",
              "softmax_jensen_shannon_divergence", "softmax_jensen_shannon_divergence_with_gradients",
              "softmax_kl_divergence", "softmax_kl_divergence_with_gradients",
              "softmax_weighted_cross_entropy", "softmax_weighted_cross_entropy_with_gradient",
              "l2_normalize_jvp", "cosine_similarity", "cosine_similarity_with_gradients"):
    _fm.optional(_name, _FM, _FM, _FM, _U64, _CInt)
for _name in ("layer_norm", "rms_norm"):
    _fm.optional(_name, _FM, _FM, _F, _U64, _CInt)
    _fm.optional(_name + "_jvp", _FM, _FM, _FM, _F, _U64, _CInt)
for _name in ("sparsemax_loss", "sparsemax_loss_with_gradient",
              "entmax15_loss", "entmax15_loss_with_gradient",
              "softmax_cross_entropy", "softmax_cross_entropy_with_gradient"):
    _fm.optional(_name, _FM, _FM, _ct.POINTER(_Size), _Size, _U64, _CInt)
_mask_args = (_ct.POINTER(_ct.c_uint8), _Size, _Size, _U64, _CInt)
_plan = _API("attention_plan", aggregate=True)
_AP = _plan.ptr
_plan.optional("new", _AP, _FM, _FM)
_plan.optional("extended", _AP, _AP, _FM, _FM)
_plan.optional("slice", _AP, _AP, _Size, _Size)
_plan.optional("apply", _FM, _AP, _FM, *_mask_args, _Size)
_plan.optional("weights", _FM, _AP, _FM, *_mask_args)
_plan.optional("weights_parallel", _FM, _AP, _FM, *_mask_args, _Size)
for _suffix, _args in (("", _mask_args), ("_window", (_Size, _Size, _U64, _CInt))):
    _plan.optional("jvp" + _suffix, _FM, _AP, _FM, _FM, _FM, _FM, *_args, _Size)
    _plan.optional("vjp" + _suffix, _FM, _AP, _FM, _FM, *_args, _Size,
                   _ct.POINTER(_FM), _ct.POINTER(_FM))
_plan.optional("apply_window", _FM, _AP, _FM, _Size, _Size, _U64, _CInt)
for _name in ("apply_window_parallel", "weights_window"):
    _plan.optional(_name, _FM, _AP, _FM, _Size, _Size, _U64, _CInt, _Size)
_fm.optional("attention_weights", _FM, _FM, _FM, *_mask_args)
_fm.optional("scaled_dot_product_attention", _FM, _FM, _FM, _FM, *_mask_args, _Size)
_fm.optional("scaled_dot_product_attention_jvp", _FM, _FM, _FM, _FM, _FM, _FM, _FM, *_mask_args)
_fm.optional("scaled_dot_product_attention_vjp", _FM, _FM, _FM, _FM, _FM, *_mask_args,
             _ct.POINTER(_FM), _ct.POINTER(_FM))


def _vector(x):
    if isinstance(x, FloatMatrix):
        return x
    # Preserve integers wider than binary64 and existing Float precisions.
    return FloatMatrix(([_input_float(v) for v in x],))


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


def _split_gradient(packed):
    if isinstance(packed, FloatMatrix):
        return packed.columns(0, 1), packed.columns(1, packed.cols - 1)
    return packed[0], packed[1:]


def _split_gradients(packed):
    if isinstance(packed, FloatMatrix):
        n = packed.cols // 2
        return packed.columns(0, 1), packed.columns(1, n), packed.columns(1 + n, n)
    n = len(packed) // 2
    return packed[0], packed[1:1+n], packed[1+n:]


def softmax_entropy_with_gradient(x, precision=None, rounding=RoundingMode.NEAREST):
    """Return Shannon entropy in nats and its gradient with respect to logits."""
    return _split_gradient(_rows("softmax_entropy_with_gradient", x, precision, rounding))


def softmax_jensen_shannon_divergence(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Jensen–Shannon divergence between the two softmax distributions."""
    return _rows("softmax_jensen_shannon_divergence", x, precision, rounding, y, scalar=True)


def softmax_jensen_shannon_divergence_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (value, dx, dy) for the Jensen–Shannon divergence."""
    return _split_gradients(
        _rows("softmax_jensen_shannon_divergence_with_gradients", x, precision, rounding, y))


def softmax_squared_hellinger_distance(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Squared Hellinger distance between the two softmax distributions."""
    return _rows("softmax_squared_hellinger_distance", x, precision, rounding, y, scalar=True)


def softmax_squared_hellinger_distance_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (value, dx, dy) for the squared Hellinger distance."""
    return _split_gradients(
        _rows("softmax_squared_hellinger_distance_with_gradients", x, precision, rounding, y))


def softmax_bhattacharyya_distance(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Bhattacharyya distance between the two softmax distributions."""
    return _rows("softmax_bhattacharyya_distance", x, precision, rounding, y, scalar=True)


def softmax_bhattacharyya_distance_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (value, dx, dy) for the Bhattacharyya distance."""
    return _split_gradients(
        _rows("softmax_bhattacharyya_distance_with_gradients", x, precision, rounding, y))


def softmax_bhattacharyya_coefficient(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Bhattacharyya coefficient between the two softmax distributions."""
    return _rows("softmax_bhattacharyya_coefficient", x, precision, rounding, y, scalar=True)


def softmax_bhattacharyya_coefficient_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (value, dx, dy) for the Bhattacharyya coefficient."""
    return _split_gradients(
        _rows("softmax_bhattacharyya_coefficient_with_gradients", x, precision, rounding, y))


def softmax_triangular_discrimination(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Triangular discrimination between the two softmax distributions."""
    return _rows("softmax_triangular_discrimination", x, precision, rounding, y, scalar=True)


def softmax_triangular_discrimination_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (value, dx, dy) for the triangular discrimination."""
    return _split_gradients(
        _rows("softmax_triangular_discrimination_with_gradients", x, precision, rounding, y))


def softmax_total_variation_distance(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Total variation distance between the two softmax distributions."""
    return _rows("softmax_total_variation_distance", x, precision, rounding, y, scalar=True)


def softmax_total_variation_distance_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return (value, dx, dy) for total variation, using sign(0) = 0."""
    return _split_gradients(
        _rows("softmax_total_variation_distance_with_gradients", x, precision, rounding, y))


def softmax_kl_divergence_with_gradients(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """Return KL(softmax(x) || softmax(y)), its x gradient and its y gradient."""
    return _split_gradients(
        _rows("softmax_kl_divergence_with_gradients", x, precision, rounding, y))


def softmax_kl_divergence(x, y, precision=None, rounding=RoundingMode.NEAREST):
    """KL(softmax(x) || softmax(y)) in nats."""
    return _rows("softmax_kl_divergence", x, precision, rounding, y, scalar=True)


def _loss(name, x, target, precision, rounding, gradient):
    batch = isinstance(x, FloatMatrix)
    a = _vector(x)
    indices = tuple(_size(k) for k in target) if batch else (_size(target),)
    if len(indices) != a.rows or any(i >= a.cols for i in indices):
        raise ValueError("expected one valid class index per row")
    labels = (_Size * len(indices))(*indices)
    if gradient:
        name += "_with_gradient"
    y = _call(name, (a,), precision, rounding, before=(labels, len(indices)))
    if not gradient:
        return y if batch else y[0, 0]
    return _split_gradient(y if batch else y[0])


def sparsemax(x, precision=None, rounding=RoundingMode.NEAREST):
    """Project each row of logits onto the probability simplex."""
    return _rows("sparsemax", x, precision, rounding)


def sparsemax_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Sparsemax Jacobian product. Raises ValueError at changes of support."""
    return _rows("sparsemax_jvp", x, precision, rounding, v)


def sparsemax_directional_derivative(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Derivative of sparsemax(x + t v) from the right at zero."""
    return _rows("sparsemax_directional_derivative", x, precision, rounding, v)


def sparsemax_loss(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Sparsemax Fenchel-Young loss for zero-based target indices."""
    return _loss("sparsemax_loss", x, target, precision, rounding, False)


def sparsemax_loss_with_gradient(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Return sparsemax loss and its gradient with respect to the logits."""
    return _loss("sparsemax_loss", x, target, precision, rounding, True)


def entmax15(x, precision=None, rounding=RoundingMode.NEAREST):
    """Return 1.5-entmax probabilities, selecting the support before rounding."""
    return _rows("entmax15", x, precision, rounding)


def entmax15_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the 1.5-entmax Jacobian to a direction or upstream gradient."""
    return _rows("entmax15_jvp", x, precision, rounding, v)


def entmax15_loss(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """1.5-entmax Fenchel-Young loss for zero-based target indices."""
    return _loss("entmax15_loss", x, target, precision, rounding, False)


def entmax15_loss_with_gradient(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Return 1.5-entmax loss and its gradient with respect to the logits."""
    return _loss("entmax15_loss", x, target, precision, rounding, True)


def softmax_cross_entropy(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Loss for a zero-based class index or one index per batch row."""
    return _loss("softmax_cross_entropy", x, target, precision, rounding, False)


def softmax_cross_entropy_with_gradient(x, target, precision=None, rounding=RoundingMode.NEAREST):
    """Return (loss, gradient) with the logit gradient rounded directly."""
    return _loss("softmax_cross_entropy", x, target, precision, rounding, True)


def softmax_weighted_cross_entropy(x, weights, precision=None, rounding=RoundingMode.NEAREST):
    """Cross-entropy for soft targets normalized by the sum of the supplied weights."""
    return _rows("softmax_weighted_cross_entropy", x, precision, rounding, weights, scalar=True)


def softmax_weighted_cross_entropy_with_gradient(x, weights, precision=None,
                                                 rounding=RoundingMode.NEAREST):
    """Soft-target loss and logit gradient for nonnegative counts or weights."""
    return _split_gradient(
        _rows("softmax_weighted_cross_entropy_with_gradient", x, precision, rounding, weights))


def softmax_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the softmax Jacobian or cross-entropy Hessian to v."""
    return _rows("softmax_jvp", x, precision, rounding, v)


def log_softmax_jvp(x, v, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the log-softmax Jacobian to v."""
    return _rows("log_softmax_jvp", x, precision, rounding, v)


def log_softmax_vjp(x, upstream, precision=None, rounding=RoundingMode.NEAREST):
    """Apply the transpose of the log-softmax Jacobian to upstream derivatives."""
    return _rows("log_softmax_vjp", x, precision, rounding, upstream)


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
    return _split_gradients(
        _rows("cosine_similarity_with_gradients", x, precision, rounding, y))


def _mask_data(rows, cols, mask, causal_offset):
    full = _Size(-1).value
    data, count, offset = None, 0, full
    if causal_offset is not None:
        offset = _size(causal_offset)
        if offset == full:
            raise OverflowError("causal offset must be smaller than SIZE_MAX")
    if mask is not None:
        if causal_offset is not None:
            raise ValueError("a causal offset and an explicit mask cannot be combined")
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
    return data, count, offset


def _attention(name, inputs, mask, causal_offset, precision, rounding, after=()):
    if not all(isinstance(x, FloatMatrix) for x in inputs):
        raise TypeError("attention requires FloatMatrix operands")
    before = _mask_data(inputs[0].rows, inputs[1].rows, mask, causal_offset)
    return _call(name, inputs, precision, rounding, before=before, after=after)


class AttentionPlan(_Handle):
    """Immutable, aligned keys and values for repeated attention queries."""

    __slots__ = ("key_count", "key_width", "value_width", "_bits", "_key_bits")
    _api = _plan

    def __new__(cls, keys, values):
        if not isinstance(keys, FloatMatrix) or not isinstance(values, FloatMatrix):
            raise TypeError("expected FloatMatrix keys and values")
        ptr = _plan.require("new")(keys, values)
        return cls._from_plan(ptr, keys.rows, keys.cols, values.cols, keys.precision,
                              max(keys.precision, values.precision))

    @classmethod
    def _from_plan(cls, ptr, count, key_width, value_width, key_bits, bits):
        obj = cls._own(ptr, ValueError)
        object.__setattr__(obj, "key_count", count)
        object.__setattr__(obj, "key_width", key_width)
        object.__setattr__(obj, "value_width", value_width)
        object.__setattr__(obj, "_key_bits", key_bits)
        object.__setattr__(obj, "_bits", bits)
        return obj

    def extended(self, keys, values):
        """Copy this prefix into a new plan and append matching key and value rows."""
        if not isinstance(keys, FloatMatrix) or not isinstance(values, FloatMatrix):
            raise TypeError("expected FloatMatrix keys and values")
        ptr = _plan.require("extended")(self, keys, values)
        return self._from_plan(ptr, self.key_count + keys.rows, self.key_width, self.value_width,
                               max(self._key_bits, keys.precision),
                               max(self._bits, keys.precision, values.precision))

    def slice(self, start, count):
        """Copy count rows starting at start. Positions restart at zero, precision is retained."""
        count = _size(count)
        ptr = _plan.require("slice")(self, _size(start), count)
        return self._from_plan(ptr, count, self.key_width, self.value_width, self._key_bits, self._bits)

    def _query(self, name, q, precision, rounding, *, mask=None, offset=None, width=None,
               operands=(), after=()):
        if not all(isinstance(x, FloatMatrix) for x in (q, *operands)):
            raise TypeError("expected FloatMatrix operands")
        if "_window" in name:
            args = _size(offset), _size(width)
        else:
            args = _mask_data(q.rows, self.key_count, mask, offset)
        default = self._key_bits if name.startswith("weights") else self._bits
        p = (max(default, q.precision, *(x.precision for x in operands))
             if precision is None else _precision(precision))
        ptr = _plan.require(name)(self, q, *operands, *args, p, _mode(rounding, RoundingMode), *after)
        return FloatMatrix._own(ptr, ValueError)

    def apply(self, queries, *, mask=None, causal_offset=None, precision=None,
              rounding=RoundingMode.NEAREST, threads=1):
        """Compute the weighted values with a single final rounding."""
        return self._query("apply", queries, precision, rounding, mask=mask,
                           offset=causal_offset, after=(_size(threads),))

    def weights(self, queries, *, mask=None, causal_offset=None, precision=None,
                rounding=RoundingMode.NEAREST, threads=1):
        """Query-by-key attention probabilities."""
        threads = _size(threads)
        name, after = ("weights", ()) if threads == 1 else ("weights_parallel", (threads,))
        return self._query(name, queries, precision, rounding, mask=mask, offset=causal_offset,
                           after=after)

    def apply_window(self, queries, offset, width, *, precision=None, rounding=RoundingMode.NEAREST,
                     threads=1):
        """Use a positive causal width ending at position offset + query index."""
        threads = _size(threads)
        if threads == 1:
            return self._query("apply_window", queries, precision, rounding, offset=offset, width=width)
        return self._query("apply_window_parallel", queries, precision, rounding, offset=offset,
                           width=width, after=(threads,))

    def weights_window(self, queries, offset, width, *, precision=None, rounding=RoundingMode.NEAREST,
                       threads=1):
        """Window probabilities in increasing key order, with zero padding on the right."""
        return self._query("weights_window", queries, precision, rounding, offset=offset, width=width,
                           after=(_size(threads),))

    def jvp(self, queries, dq, dk, dv, *, mask=None, causal_offset=None, precision=None,
            rounding=RoundingMode.NEAREST, threads=1):
        """Differentiate apply along full-size directions (dq, dk, dv)."""
        return self._query("jvp", queries, precision, rounding, mask=mask, offset=causal_offset,
                           operands=(dq, dk, dv), after=(_size(threads),))

    def jvp_window(self, queries, dq, dk, dv, offset, width, *, precision=None,
                   rounding=RoundingMode.NEAREST, threads=1):
        """Differentiate apply_window along full-size directions (dq, dk, dv)."""
        return self._query("jvp_window", queries, precision, rounding, offset=offset, width=width,
                           operands=(dq, dk, dv), after=(_size(threads),))

    def _reverse(self, name, queries, upstream, precision, rounding, threads, **kwargs):
        dk, dv = _FM(), _FM()
        dq = self._query(name, queries, precision, rounding, operands=(upstream,),
                         after=(_size(threads), _ct.byref(dk), _ct.byref(dv)), **kwargs)
        return dq, FloatMatrix._own(dk), FloatMatrix._own(dv)

    def vjp(self, queries, upstream, *, mask=None, causal_offset=None, precision=None,
            rounding=RoundingMode.NEAREST, threads=1):
        """Return gradients (dq, dk, dv) for an upstream matrix shaped like the output."""
        return self._reverse("vjp", queries, upstream, precision, rounding, threads,
                             mask=mask, offset=causal_offset)

    def vjp_window(self, queries, upstream, offset, width, *, precision=None,
                   rounding=RoundingMode.NEAREST, threads=1):
        """Return full-size gradients (dq, dk, dv) of apply_window."""
        return self._reverse("vjp_window", queries, upstream, precision, rounding, threads,
                             offset=offset, width=width)


def attention_weights(queries, keys, *, mask=None, causal_offset=None, precision=None,
                      rounding=RoundingMode.NEAREST):
    """Return softmax(Q K^T / sqrt(d)) with zeros at hidden keys."""
    return _attention("attention_weights", (queries, keys), mask, causal_offset, precision, rounding)


def scaled_dot_product_attention(queries, keys, values, *, mask=None, causal_offset=None,
                                 precision=None, rounding=RoundingMode.NEAREST, threads=1):
    """Single-head attention with one final rounding and optional causal or Boolean mask."""
    return _attention("scaled_dot_product_attention", (queries, keys, values), mask, causal_offset,
                      precision, rounding, (_size(threads),))


def scaled_dot_product_attention_jvp(queries, keys, values, dq, dk, dv, *, mask=None,
                                     causal_offset=None, precision=None, rounding=RoundingMode.NEAREST):
    """Directional derivative with respect to queries, keys and values at fixed mask."""
    return _attention("scaled_dot_product_attention_jvp", (queries, keys, values, dq, dk, dv),
                      mask, causal_offset, precision, rounding)


def scaled_dot_product_attention_vjp(queries, keys, values, upstream, *, mask=None,
                                     causal_offset=None, precision=None, rounding=RoundingMode.NEAREST):
    """Reverse-mode gradients (dQ, dK, dV) for a matrix shaped like the output."""
    dk, dv = _FM(), _FM()
    dq = _attention("scaled_dot_product_attention_vjp", (queries, keys, values, upstream),
                    mask, causal_offset, precision, rounding, (_ct.byref(dk), _ct.byref(dv)))
    return dq, FloatMatrix._own(dk), FloatMatrix._own(dv)


_f.optional("encode", _CInt, _F, _CInt, _CInt, _CInt, _ct.POINTER(_U64))
_f.optional("decode", _F, _CInt, _U64)
_f.optional("quantize", _F, _F, _CInt, _CInt, _CInt)


class FloatOverflow(_IntEnum):
    """Native overflow behavior or clamping to finite endpoints."""

    NATIVE = 0
    SATURATE = 1


def _input_float(x):
    if isinstance(x, (int, Int)):
        return Float(x, max(53, int(x).bit_length()))
    return Float(x)


class FloatFormat(_IntEnum):
    """Fixed binary formats with direct rounding from arbitrary-precision Float."""

    BINARY64 = 0
    BINARY32 = 1
    BINARY16 = 2
    BFLOAT16 = 3
    E5M2 = 4
    E4M3FN = 5
    E3M2 = 6
    E2M3 = 7
    E2M1 = 8

    @property
    def bit_width(self):
        """Total element width, including sign."""
        return (64, 32, 16, 16, 8, 8, 6, 6, 4)[self]

    def encode(self, x, rounding=RoundingMode.NEAREST, overflow=FloatOverflow.NATIVE):
        """Return the unsigned integer bit pattern."""
        bits = _U64()
        if not _f.require("encode")(_input_float(x), self, _mode(rounding, RoundingMode),
                                     _mode(overflow, FloatOverflow), _ct.byref(bits)):
            raise ValueError("value cannot be encoded in this format")
        return bits.value

    def decode(self, bits):
        """Recover a value exactly, discarding NaN payload and sign."""
        return Float._own(_f.require("decode")(self, _integer(bits, 64)), ValueError)

    def quantize(self, x, rounding=RoundingMode.NEAREST, overflow=FloatOverflow.NATIVE):
        """Round to this format and return the corresponding Float."""
        ptr = _f.require("quantize")(_input_float(x), self, _mode(rounding, RoundingMode),
                                     _mode(overflow, FloatOverflow))
        return Float._own(ptr, ValueError)


_mx = _API("mxmatrix", aggregate=True)
_MX = _mx.ptr
_Bytes = _ct.POINTER(_ct.c_uint8)
for _name in ("quantize", "quantize_padded"):
    _mx.optional(_name, _MX, _FM, _CInt, _Bytes, _Size, _CInt)
_mx.optional("from_planes", _MX, _CInt, _Size, _Size, _CInt, _Bytes, _Size, _Bytes, _Size)
_mx.optional("element_byte_len", _Size, _MX, _CInt)
_mx.optional("write_elements", _CInt, _MX, _CInt, _Bytes, _Size)
_mx.optional("write_scales", _CInt, _MX, _Bytes, _Size)
_mx.optional("from_bytes", _MX, _CInt, _Size, _Size, _Bytes, _Size)
_mx.optional("to_bytes", _CInt, _MX, _Bytes, _Size)
for _name in ("rows", "cols", "byte_len", "blocks_per_row"):
    _mx.optional(_name, _Size, _MX)
_mx.optional("format", _CInt, _MX)
_mx.optional("decode", _FM, _MX)
_mx.optional("matmul_transposed", _FM, _MX, _MX, _U64, _CInt, _Size)


def _packing(packed):
    if not isinstance(packed, bool):
        raise TypeError("packed must be a bool")
    return 0 if packed else 1


def _plane(data):
    buf = memoryview(data).tobytes()
    return (_ct.c_uint8 * len(buf)).from_buffer_copy(buf)


class MxMatrix(_Handle):
    """Immutable 32-element microscaling blocks, grouped along matrix rows."""

    __slots__ = ()
    _api = _mx

    def __new__(cls, matrix, format, *, scales=None, rounding=RoundingMode.NEAREST, pad=False):
        """Quantize a FloatMatrix. Pass pad=True to allow a partial block per row."""
        if not isinstance(pad, bool):
            raise TypeError("pad must be a bool")
        if not isinstance(matrix, FloatMatrix):
            raise TypeError("expected a FloatMatrix")
        raw, length = None, 0
        if scales is not None:
            data = bytes(_op.index(s) for s in scales)
            length = len(data)
            if length != matrix.rows * ((matrix.cols + 31) // 32):
                raise ValueError("expected one scale per block of 32 entries")
            raw = (_ct.c_uint8 * length).from_buffer_copy(data)
        quantize = _mx.require("quantize_padded" if pad else "quantize")
        ptr = quantize(matrix, _mode(format, FloatFormat), raw, length, _mode(rounding, RoundingMode))
        return cls._own(ptr, ValueError)

    @classmethod
    def from_planes(cls, format, rows, cols, elements, scales, *, packed=True):
        """Import separate element and E8M0 tensors. Use packed=False for byte codes."""
        layout = _packing(packed)
        codes, scale = _plane(elements), _plane(scales)
        ptr = _mx.require("from_planes")(_mode(format, FloatFormat), _size(rows), _size(cols),
                                         layout, codes, len(codes), scale, len(scale))
        return cls._own(ptr, ValueError)

    def to_planes(self, *, packed=True):
        """Return (elements, scales) as row-major bytes, without row padding."""
        layout = _packing(packed)
        n = _mx.require("element_byte_len")(self, layout)
        elements = (_ct.c_uint8 * n)()
        if not _mx.require("write_elements")(self, layout, elements, n):
            raise ValueError("element plane could not be packed")
        return bytes(elements), self.scales

    def to_numpy_planes(self):
        """Return two NumPy arrays in their native ml_dtypes formats."""
        from ._mx_tensors import to_numpy
        return to_numpy(self)

    @classmethod
    def from_numpy_planes(cls, elements, scales):
        """Import a pair of 2-D ml_dtypes arrays without rounding."""
        from ._mx_tensors import from_numpy
        return from_numpy(cls, elements, scales)

    def to_onnx(self, element_name="elements", scale_name="scales"):
        """Return two ONNX TensorProto objects with inline raw data."""
        from ._mx_tensors import to_onnx
        return to_onnx(self, element_name, scale_name)

    @classmethod
    def from_onnx(cls, elements, scales):
        """Import inline element and scale TensorProto objects."""
        from ._mx_tensors import from_onnx
        return from_onnx(cls, elements, scales)

    @classmethod
    def from_bytes(cls, format, rows, cols, data):
        """Read the scale and packed element bytes for each block in row order."""
        data = memoryview(data).tobytes()
        raw = (_ct.c_uint8 * len(data)).from_buffer_copy(data)
        ptr = _mx.require("from_bytes")(_mode(format, FloatFormat), _size(rows), _size(cols),
                                        raw, len(data))
        return cls._own(ptr, ValueError)

    @property
    def format(self):
        return FloatFormat(_mx.format(self))

    @property
    def rows(self):
        return _mx.rows(self)

    @property
    def cols(self):
        return _mx.cols(self)

    @property
    def shape(self):
        return self.rows, self.cols

    def to_bytes(self):
        """Packed bytes, omitting the dimensions and format."""
        n = _mx.byte_len(self)
        raw = (_ct.c_uint8 * n)()
        if not _mx.to_bytes(self, raw, n):
            raise ValueError("matrix could not be packed")
        return bytes(raw)

    def __reduce__(self):
        return type(self).from_bytes, (self.format, self.rows, self.cols, self.to_bytes())

    @property
    def scales(self):
        """E8M0 codes in block order. The scale multiplier is 2**(code-127)."""
        if not hasattr(_mx, "write_scales"):
            return self.to_bytes()[::1 + 4 * self.format.bit_width]
        n = self.rows * self.blocks_per_row
        raw = (_ct.c_uint8 * n)()
        if not _mx.write_scales(self, raw, n):
            raise ValueError("scale plane could not be written")
        return bytes(raw)

    @property
    def blocks_per_row(self):
        """Width of the E8M0 scale tensor."""
        return (self.cols + 31) // 32

    def decode(self):
        """Return a FloatMatrix of the exact scaled elements."""
        return FloatMatrix._own(_mx.decode(self), ValueError)

    def matmul_transposed(self, weights, precision=53, rounding=RoundingMode.NEAREST, *, threads=1):
        """Return X W^T with one rounding per output, allowing mixed formats."""
        if not isinstance(weights, MxMatrix):
            raise TypeError("expected MxMatrix weights")
        ptr = _mx.matmul_transposed(self, weights, _precision(precision),
                                    _mode(rounding, RoundingMode), _size(threads))
        return FloatMatrix._own(ptr, ValueError)
