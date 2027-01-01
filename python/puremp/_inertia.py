"""Exact finite inertia and rational matrices for local factors."""
import ctypes as _ct
from collections import namedtuple as _namedtuple
from itertools import islice as _islice

from . import Matrix, Rational, _API, _I64, _M, _R, _Size, _integer, _size
from .lfunctions import EulerFactor, _E, _MAX_SIZE, _Object, _checked, _expect, _row

_ig = _API("inertia_group", aggregate=True)
_rep = _API("matrix_weil_deligne", aggregate=True)
_G, _V = _ig.ptr, _rep.ptr
_Labels = _ct.POINTER(_Size)
_ig.optional("tame", _G, _Size, _Size)
_ig.optional("cyclotomic", _G, _Size, _Size)
_ig.optional("regular", _V, _G)
for _name in ("permutation", "augmentation"):
    _ig.optional(_name, _V, _G, _Labels, _Size)
_rep.optional("quadratic", _V, _Size, _I64)
_rep.optional("special", _V, _Size, _Size)
_ig.optional("new", _G, _Size, _Size, _Labels, _Labels, _Labels)
for _name in ("prime", "order", "generator_count"):
    _ig.optional(_name, _Size, _G)
for _name in ("frobenius", "depth", "generator", "lower_order"):
    _ig.optional(_name, _Size, _G, _Size)
_ig.optional("product", _Size, _G, _Size, _Size)
for _name in ("upper_index", "lower_index"):
    _ig.optional(_name, _R, _G, _R)
_ig.optional("upper_order", _Size, _G, _R)
_primitives = _API("monodromy_primitives", aggregate=True)
_U = _primitives.ptr
_rep.optional("monodromy_primitives", _U, _V)
_primitives.optional("len", _Size, _U)
_primitives.optional("length", _Size, _U, _Size)
_primitives.optional("parameter", _V, _U, _Size)
_parts = _API("ramification_pieces", aggregate=True)
_P = _parts.ptr
_rep.optional("break_decomposition", _P, _V)
_rep.optional("break_profile", _M, _V)
_parts.optional("len", _Size, _P)
_parts.optional("upper", _R, _P, _Size)
_parts.optional("basis", _M, _P, _Size)
_parts.optional("coordinates", _M, _P, _Size)
_parts.optional("parameter", _V, _P, _Size)
_rep.optional("new", _V, _G, _M, _M, _ct.POINTER(_M), _Size)
for _name in ("prime", "dimension", "residue_degree", "local_degree", "monodromy_rank"):
    _rep.optional(_name, _Size, _V)
_rep.optional("fixed_dimension", _Size, _V, _Size)
_rep.optional("group", _G, _V)
_rep.optional("inertia", _M, _V, _Size)
for _name in ("frobenius", "monodromy", "inertia_basis", "local_basis", "local_frobenius",
              "euler_denominator", "frobenius_denominator"):
    _rep.optional(_name, _M, _V)
for _name in ("swan_conductor", "conductor_exponent"):
    _rep.optional(_name, _R, _V)
_rep.optional("euler_factor", _E, _V)
for _name in ("dual", "determinant"):
    _rep.optional(_name, _V, _V)
for _name in ("symmetric_power", "exterior_power", "base_change"):
    _rep.optional(_name, _V, _V, _Size)
_rep.optional("unramified_twist", _V, _V, _R)
for _name in ("direct_sum", "tensor"):
    _rep.optional(_name, _V, _V, _V)
_rep.optional("pullback", _V, _V, _G, _Labels, _Size)


def _labels(xs, n):
    values = tuple(_islice(xs, n + 1))
    if len(values) != n:
        raise ValueError(f"expected {n} labels")
    return (_Size * n)(*map(_size, values))


class InertiaGroup(_Object):
    """Labelled inertia with identity 0 and a geometric Frobenius permutation.

    Each depth is the last lower ramification index containing that element.
    Use zero for the identity. Omit depths for a tame quotient.
    """

    __slots__ = ()
    _api = _ig

    def __new__(cls, prime, multiplication, frobenius, depths=None):
        table = tuple(_islice(multiplication, 1025))
        n = len(table)
        if not 1 <= n <= 1024:
            raise ValueError("group order must be between 1 and 1024")
        rows = (_labels(row, n) for row in table)
        data = (_Size * (n*n))(*(i for row in rows for i in row))
        levels = None if depths is None else _labels(depths, n)
        return cls._call("new", _size(prime), n, data, _labels(frobenius, n), levels)

    @classmethod
    def tame(cls, prime, order):
        """Cyclic tame inertia with the inverse-p action on exponents."""
        return cls._call("tame", _size(prime), _size(order))

    @classmethod
    def cyclotomic(cls, prime, level):
        """Inertia on roots of unity of order prime ** level, in unit order."""
        return cls._call("cyclotomic", _size(prime), _size(level))

    def regular(self):
        """Regular representation with Frobenius permuting the basis."""
        return self._call("regular", self, result=MatrixWeilDeligne)

    def _cosets(self, name, subgroup):
        n = self.order
        labels = tuple(_islice(subgroup, n + 1))
        if not 1 <= len(labels) <= n:
            raise ValueError("invalid subgroup order")
        return self._call(name, self, _labels(labels, len(labels)), len(labels),
                          result=MatrixWeilDeligne)

    def permutation(self, subgroup):
        """Left action on cosets of a Frobenius-stable subgroup."""
        return self._cosets("permutation", subgroup)

    def augmentation(self, subgroup=(0,)):
        """Sum-zero part of the coset action, in the basis e_i - e_0."""
        return self._cosets("augmentation", subgroup)

    @classmethod
    def cyclic(cls, prime, order, image, wild=()):
        """Cyclic inertia with pairs of (last lower index, subgroup order)."""
        n, image = _size(order), _size(image)
        if not 1 <= n <= 1024 or image >= n:
            raise ValueError("invalid group order or generator image")
        depths = [0] * n
        last, previous = 0, n + 1
        for end, size in wild:
            end, size = _size(end), _size(size)
            if not (last < end and 1 < size < previous and n % size == 0
                    and (last == 0 or previous % size == 0)):
                raise ValueError("invalid wild subgroup filtration")
            for j in range(n // size, n, n // size):
                depths[j] = end
            last, previous = end, size
        return cls(prime, [[(i + j) % n for j in range(n)] for i in range(n)],
                   [(i * image) % n for i in range(n)], depths)

    @property
    def prime(self):
        return _checked(_ig.prime(self), _MAX_SIZE)

    @property
    def order(self):
        return _checked(_ig.order(self), _MAX_SIZE)

    @property
    def generators(self):
        n = _checked(_ig.generator_count(self), _MAX_SIZE)
        return tuple(_checked(_ig.generator(self, j), _MAX_SIZE) for j in range(n))

    @property
    def frobenius(self):
        return tuple(_checked(_ig.frobenius(self, j), _MAX_SIZE) for j in range(self.order))

    @property
    def depths(self):
        return tuple(_checked(_ig.depth(self, j), _MAX_SIZE) for j in range(self.order))

    @property
    def multiplication(self):
        labels = range(self.order)
        return tuple(tuple(_checked(_ig.product(self, i, j), _MAX_SIZE) for j in labels)
                     for i in labels)

    def lower_order(self, index):
        return _checked(_ig.lower_order(self, _size(index)), _MAX_SIZE)

    def upper_index(self, lower):
        """Herbrand's function at a nonnegative rational lower index."""
        return self._call("upper_index", self, Rational(lower), result=Rational)

    def lower_index(self, upper):
        """Inverse Herbrand at a nonnegative rational upper index."""
        return self._call("lower_index", self, Rational(upper), result=Rational)

    def upper_order(self, upper):
        """Order in upper numbering, using the left limit at breaks."""
        return _checked(_ig.require("upper_order")(self, Rational(upper)), _MAX_SIZE)

    def __reduce__(self):
        return type(self), (self.prime, self.multiplication, self.frobenius, self.depths)


class RamificationPiece(_namedtuple("RamificationPiece", "upper basis coordinates parameter")):
    """A rational break space with inclusion and coordinate matrices."""

    __slots__ = ()

    def projector(self):
        """Idempotent on the ambient space with image this summand."""
        return self.basis @ self.coordinates


class _Primitives(_Object):
    __slots__ = ()
    _api = _primitives

    def unpack(self):
        return tuple((_checked(_primitives.require("length")(self, i), _MAX_SIZE),
                      self._call("parameter", self, i, result=MatrixWeilDeligne))
                     for i in range(_checked(_primitives.require("len")(self), _MAX_SIZE)))


class _Pieces(_Object):
    __slots__ = ()
    _api = _parts

    def unpack(self):
        return tuple(RamificationPiece(
            self._call("upper", self, i, result=Rational),
            self._call("basis", self, i, result=Matrix),
            self._call("coordinates", self, i, result=Matrix),
            self._call("parameter", self, i, result=MatrixWeilDeligne))
            for i in range(_checked(_parts.require("len")(self), _MAX_SIZE)))


class MatrixWeilDeligne(_Object):
    """Rational F, N and one action matrix per label in group.generators."""

    __slots__ = ()
    _api = _rep

    def __new__(cls, group, frobenius, monodromy=None, generators=()):
        _expect(group, InertiaGroup)
        f = Matrix(frobenius)
        if f.rows > 256 or f.rows != f.cols:
            raise ValueError("expected square Frobenius of dimension at most 256")
        n = Matrix([[0] * f.cols] * f.rows if monodromy is None else monodromy)
        count = len(group.generators)
        owners = tuple(Matrix(g) for g in _islice(generators, count + 1))
        if len(owners) != count:
            raise ValueError(f"expected matrices for generators {group.generators}")
        ptrs = (_M * count)(*(g._as_parameter_ for g in owners))
        return cls._call("new", group, f, n, ptrs, count)

    @classmethod
    def quadratic(cls, prime, d):
        """Local quadratic character for a nonzero signed 64-bit radicand."""
        return cls._call("quadratic", _size(prime), _integer(d, 64, signed=True))

    @classmethod
    def special(cls, prime, length):
        """Trivial inertia with a single monodromy chain and local root one."""
        return cls._call("special", _size(prime), _size(length))

    @classmethod
    def unramified(cls, prime, frobenius, monodromy=None):
        """Use trivial finite inertia."""
        return cls(InertiaGroup.tame(prime, 1), frobenius, monodromy)

    @property
    def group(self):
        return self._call("group", self, result=InertiaGroup)

    @property
    def prime(self):
        return _checked(_rep.prime(self), _MAX_SIZE)

    @property
    def residue_degree(self):
        return _checked(_rep.residue_degree(self), _MAX_SIZE)

    @property
    def dimension(self):
        return _checked(_rep.dimension(self), _MAX_SIZE)

    @property
    def local_degree(self):
        return _checked(_rep.local_degree(self), _MAX_SIZE)

    @property
    def monodromy_rank(self):
        return _checked(_rep.monodromy_rank(self), _MAX_SIZE)

    @property
    def frobenius(self):
        return self._call("frobenius", self, result=Matrix)

    @property
    def monodromy(self):
        return self._call("monodromy", self, result=Matrix)

    def inertia(self, label):
        """Return the action at any group label."""
        return self._call("inertia", self, _size(label), result=Matrix)

    def fixed_dimension(self, index=0):
        return _checked(_rep.fixed_dimension(self, _size(index)), _MAX_SIZE)

    @property
    def swan_conductor(self):
        return self._call("swan_conductor", self, result=Rational)

    @property
    def conductor_exponent(self):
        return self._call("conductor_exponent", self, result=Rational)

    def monodromy_primitives(self):
        """Pairs of Jordan length and quotient action at the kernel end."""
        return self._call("monodromy_primitives", self, result=_Primitives).unpack()

    def break_profile(self):
        """Pairs of upper break and dimension, with -1 for finite inertia invariants."""
        rows = self._call("break_profile", self, result=Matrix)
        return tuple((u, int(d.numerator)) for u, d in rows)

    def break_decomposition(self):
        """Return RamificationPiece objects in increasing break order."""
        return self._call("break_decomposition", self, result=_Pieces).unpack()

    def inertia_basis(self):
        return self._call("inertia_basis", self, result=Matrix)

    def local_basis(self):
        return self._call("local_basis", self, result=Matrix)

    def local_frobenius(self):
        return self._call("local_frobenius", self, result=Matrix)

    def euler_denominator(self):
        """Rational coefficients in ascending degree on the local space."""
        return _row(_rep.require("euler_denominator")(self))

    def frobenius_denominator(self):
        return _row(_rep.require("frobenius_denominator")(self))

    def euler_factor(self):
        """Convert an integral local denominator to an EulerFactor."""
        return self._call("euler_factor", self, result=EulerFactor)

    def dual(self):
        return self._call("dual", self)

    def determinant(self):
        return self._call("determinant", self)

    def direct_sum(self, other):
        return self._call("direct_sum", self, _expect(other, MatrixWeilDeligne))

    def tensor(self, other):
        return self._call("tensor", self, _expect(other, MatrixWeilDeligne))

    def base_change(self, degree):
        return self._call("base_change", self, _size(degree))

    def unramified_twist(self, scalar):
        return self._call("unramified_twist", self, Rational(scalar))

    def symmetric_power(self, k):
        return self._call("symmetric_power", self, _size(k))

    def exterior_power(self, k):
        return self._call("exterior_power", self, _size(k))

    def pullback(self, group, labels):
        """Pull back along the supplied map from group to self.group."""
        _expect(group, InertiaGroup)
        return self._call("pullback", self, group, _labels(labels, group.order), group.order)
