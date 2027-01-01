"""Lazy adapters for native microscaling element and E8M0 scale tensors."""
from .ml import FloatFormat as F

_TYPES = {
    F.E2M1: ("float4_e2m1fn", "FLOAT4E2M1"),
    F.E2M3: ("float6_e2m3fn", "FLOAT6E2M3"),
    F.E3M2: ("float6_e3m2fn", "FLOAT6E3M2"),
    F.E4M3FN: ("float8_e4m3fn", "FLOAT8E4M3FN"),
    F.E5M2: ("float8_e5m2", "FLOAT8E5M2"),
}


def _check_shapes(shape, scales):
    if len(shape) != 2 or shape[0] < 0 or shape[1] <= 0:
        raise ValueError("expected a matrix of positive width")
    if tuple(scales) != (shape[0], (shape[1] + 31) // 32):
        raise ValueError("expected one E8M0 scale per block in each row")


def to_numpy(x):
    import ml_dtypes
    import numpy as np

    dtype = getattr(ml_dtypes, _TYPES[x.format][0])
    e, s = x.to_planes(packed=False)
    return (np.frombuffer(e, dtype=dtype).reshape(x.shape),
            np.frombuffer(s, dtype=ml_dtypes.float8_e8m0fnu).reshape(x.rows, x.blocks_per_row))


def from_numpy(cls, elements, scales):
    import ml_dtypes
    import numpy as np

    e, s = np.asarray(elements), np.asarray(scales)
    _check_shapes(e.shape, s.shape)
    fmt = next((f for f, (name, _) in _TYPES.items()
                if getattr(ml_dtypes, name, None) is e.dtype.type), None)
    if fmt is None or s.dtype.type is not ml_dtypes.float8_e8m0fnu:
        raise TypeError("expected MX element and E8M0 scale dtypes")
    return cls.from_planes(fmt, *e.shape, e.view(np.uint8), s.view(np.uint8), packed=False)


def to_onnx(x, element_name, scale_name):
    from onnx import TensorProto

    def tensor(name, shape, kind, data):
        if not hasattr(TensorProto, kind):
            raise NotImplementedError(f"installed ONNX lacks {kind}")
        return TensorProto(name=name, dims=shape, data_type=getattr(TensorProto, kind),
                           raw_data=data)

    e, s = x.to_planes()
    return (tensor(element_name, x.shape, _TYPES[x.format][1], e),
            tensor(scale_name, (x.rows, x.blocks_per_row), "FLOAT8E8M0", s))


def from_onnx(cls, elements, scales):
    from onnx import TensorProto

    for t in (elements, scales):
        if not isinstance(t, TensorProto):
            raise TypeError("expected ONNX TensorProto inputs")
        if t.external_data or t.data_location == TensorProto.EXTERNAL or t.HasField("segment"):
            raise ValueError("load both tensors fully into memory first")
        if (t.HasField("raw_data") and t.int32_data) or any((
                t.float_data, t.int64_data, t.string_data, t.double_data, t.uint64_data)):
            raise ValueError("expected a single raw_data or int32_data payload")
    _check_shapes(elements.dims, scales.dims)
    fmt = next((f for f, (_, name) in _TYPES.items()
                if getattr(TensorProto, name, None) == elements.data_type), None)
    if fmt is None or scales.data_type != getattr(TensorProto, "FLOAT8E8M0", None):
        raise TypeError("expected MX elements and FLOAT8E8M0 scales")
    # FP6 uses one 6-bit code per int32 entry and dense raw bytes.
    # FP4 uses two codes per byte in either field.
    raw = elements.HasField("raw_data")
    e = elements.raw_data if raw else bytes(elements.int32_data)
    s = scales.raw_data if scales.HasField("raw_data") else bytes(scales.int32_data)
    return cls.from_planes(fmt, *elements.dims, e, s, packed=raw or fmt.bit_width != 6)
