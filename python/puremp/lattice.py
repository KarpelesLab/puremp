"""Integer lattice reduction and closest-vector searches over row vectors."""

import ctypes as _ct

from . import Int, _API, _Handle, _I, _MatrixBase, _Size, _integer

__all__ = ["CvpPlan", "bkz_reduce", "closest_vector", "lll_reduce_fp", "shortest_vector"]

_matrix = _API("imatrix", aggregate=True)
_plan = _API("cvp_plan", aggregate=True)
_M, _P = _matrix.ptr, _plan.ptr
_matrix.bind("new", _M, _Size, _Size, _ct.POINTER(_I), _Size)
_matrix.bind("rows", _Size, _M)
_matrix.bind("cols", _Size, _M)
_matrix.bind("get", _I, _M, _Size, _Size)
_matrix.bind("lll_reduce_fp", _M, _M, _Size)
_matrix.bind("bkz_reduce", _M, _M, _Size, _Size)
_matrix.bind("shortest_vector", _M, _M, _Size)
_matrix.bind("closest_vector", _M, _M, _M, _Size)
_plan.bind("new", _P, _M, _Size)
_plan.bind("closest_vector", _M, _P, _M, _Size)
_plan.bind("closest_vectors", _M, _P, _M, _Size)


def _size(value):
    return _integer(value, 8 * _ct.sizeof(_Size))


class _Rows(_MatrixBase):
    __slots__ = ()
    _api = _matrix
    _scalar = Int

    def __new__(cls, rows):
        return cls._build(rows, Int)


def lll_reduce_fp(basis, *, threads=1):
    """Return a certified LLL basis as tuples of Int, dropping dependent rows."""
    result = _matrix.lll_reduce_fp(_Rows(basis), _size(threads))
    return tuple(_Rows._own(result, ValueError))


def bkz_reduce(basis, block_size, *, threads=1):
    """Reduce until a BKZ tour makes no changes. Block sizes below two use LLL."""
    result = _matrix.bkz_reduce(_Rows(basis), _size(block_size), _size(threads))
    return tuple(_Rows._own(result, ValueError))


def shortest_vector(basis, *, threads=1):
    """Return one shortest nonzero vector or None for the zero lattice."""
    result = _Rows._own(_matrix.shortest_vector(_Rows(basis), _size(threads)), ValueError)
    return result[0] if result else None


def closest_vector(basis, target, *, threads=1):
    """Find one closest vector in Euclidean distance. For many targets use CvpPlan."""
    result = _matrix.closest_vector(_Rows(basis), _Rows([target]), _size(threads))
    return _Rows._own(result, ValueError)[0]


class CvpPlan(_Handle):
    """Preprocess the basis once for repeated closest-vector queries.

    Each call has its own thread limit. One means serial and zero lets the
    library select automatically. The plan owns its reduced basis.
    """

    __slots__ = ()
    _api = _plan

    def __new__(cls, basis, *, threads=1):
        return cls._own(_plan.new(_Rows(basis), _size(threads)), ValueError)

    def closest_vector(self, target, *, threads=1):
        """Return one closest lattice vector as a tuple of Int."""
        result = _plan.closest_vector(self, _Rows([target]), _size(threads))
        return _Rows._own(result, ValueError)[0]

    def closest_vectors(self, targets, *, threads=1):
        """Return one closest lattice vector per target row, preserving input order."""
        result = _plan.closest_vectors(self, _Rows(targets), _size(threads))
        return tuple(_Rows._own(result, ValueError))
