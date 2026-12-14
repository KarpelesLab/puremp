"""Integer lattice reduction and closest-vector searches over row vectors."""

import ctypes as _ct

from . import Int, _API, _CInt, _Handle, _I, _MatrixBase, _Size, _integer

__all__ = [
    "CvpPlan",
    "babai_nearest_plane",
    "bkz_reduce",
    "closest_vector",
    "lattice_contains",
    "lattice_coordinates",
    "lll_reduce_fp",
    "shortest_vector",
]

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
_matrix.bind("babai_nearest_plane", _M, _M, _M)
_matrix.bind("lattice_contains", _CInt, _M, _M)
_matrix.bind("lattice_coordinates", _M, _M, _M)
_plan.bind("new", _P, _M, _Size)
_plan.bind("reduced_basis", _M, _P)
_plan.bind("babai_nearest_plane", _M, _P, _M)
_plan.bind("contains", _CInt, _P, _M)
_plan.bind("reduced_coordinates", _M, _P, _M)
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


def babai_nearest_plane(basis, target):
    """Find a nearby lattice vector by rounding without exhaustive search."""
    result = _matrix.babai_nearest_plane(_Rows(basis), _Rows([target]))
    return _Rows._own(result, ValueError)[0]


def _membership(status):
    if status < 0:
        raise ValueError("lattice membership query failed, check the target width")
    return bool(status)


def lattice_contains(basis, target):
    """Return whether target is an integer combination of the input rows."""
    return _membership(_matrix.lattice_contains(_Rows(basis), _Rows([target])))


def _coordinates(result):
    rows = _Rows._own(result, ValueError)
    return rows[0] if rows else None


def lattice_coordinates(basis, target):
    """Return one coefficient per original row, or None outside the lattice.

    Dependent rows can have several valid solutions. A wrong target width
    raises ValueError.
    """
    return _coordinates(_matrix.lattice_coordinates(_Rows(basis), _Rows([target])))


class CvpPlan(_Handle):
    """Preprocess the basis once for repeated closest-vector queries.

    Preprocessing and closest-vector searches have separate thread limits.
    One means serial and zero lets the library select automatically. The
    plan owns its reduced basis.
    """

    __slots__ = ()
    _api = _plan

    def __new__(cls, basis, *, threads=1):
        return cls._own(_plan.new(_Rows(basis), _size(threads)), ValueError)

    def reduced_basis(self):
        """Return the independent LLL-reduced rows used by this plan."""
        return tuple(_Rows._own(_plan.reduced_basis(self), ValueError))

    def babai_nearest_plane(self, target):
        """Find a nearby vector using the plan's preprocessed basis."""
        return _Rows._own(_plan.babai_nearest_plane(self, _Rows([target])), ValueError)[0]

    def contains(self, target):
        """Return whether target belongs to the lattice, without enumeration."""
        return _membership(_plan.contains(self, _Rows([target])))

    def reduced_coordinates(self, target):
        """Return coefficients in reduced_basis(), or None outside the lattice."""
        return _coordinates(_plan.reduced_coordinates(self, _Rows([target])))

    def closest_vector(self, target, *, threads=1):
        """Return one closest lattice vector as a tuple of Int."""
        result = _plan.closest_vector(self, _Rows([target]), _size(threads))
        return _Rows._own(result, ValueError)[0]

    def closest_vectors(self, targets, *, threads=1):
        """Return one closest lattice vector per target row, preserving input order."""
        result = _plan.closest_vectors(self, _Rows(targets), _size(threads))
        return tuple(_Rows._own(result, ValueError))
