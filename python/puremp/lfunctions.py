"""Exact Dirichlet data and certified L-functions."""

import ctypes as _ct
from collections import namedtuple as _namedtuple
from itertools import islice as _islice
from operator import index as _index

from . import (
    Complex, Float, FloatMatrix, Int, Interval, Matrix, Rational, RoundingMode,
    _API, _C, _CInt, _F, _FM, _Handle, _I, _I64, _M, _R, _Size, _U32, _U64, _V,
    _integer, _interval_list, _mode, _precision, _size,
)

__all__ = [
    "CharacterFamily", "PowerFreePlan", "SturmSequence",
    "DirichletCharacter", "DirichletSeries", "EulerFactor", "EulerRatio", "EulerProductPlan", "MertensPlan",
    "PeriodicDirichletSeries", "QuadraticIdealPlan", "QuadraticZeta",
    "EisensteinSeries", "QExpansion", "ModularFormBasis", "LevelOneCuspForm", "ManinRelations", "CriticalPeriods",
    "HeckeEigenforms", "HeckeEmbeddings", "HeckePeriodRelations", "ComplexInterval",
    "WeilDeligne", "WeilDeligneBlock", "InertiaGroup", "MatrixWeilDeligne", "RamificationPiece",
    "ZeroTable", "WeilComparison",
    "MangoldtPlan", "MangoldtRecovery", "RootOfUnity", "MangoldtCoefficient", "von_mangoldt",
]


def _rounded(precision, rounding):
    return _precision(precision), _mode(rounding, RoundingMode)


def _expect(obj, cls):
    if not isinstance(obj, cls):
        raise TypeError(f"expected {cls.__name__}")
    return obj


def _row(ptr):
    return Matrix._own(ptr, ValueError)[0]


def _checked(value, error):
    if value == error:
        raise ValueError("invalid argument or failed puremp operation")
    return value


def _argument(s, precision):
    if precision is None:
        precision = s.precision if isinstance(s, (Float, Complex)) else 53
    if isinstance(s, complex):
        s = Complex(s)
    if not isinstance(s, Complex):
        s = Float._coerce(s)
        if s is NotImplemented:
            raise TypeError("expected a real or complex number")
    return s, precision


class _Object(_Handle):
    """Immutable aggregate with optional bindings on earlier libraries."""

    __slots__ = ()

    @classmethod
    def _call(cls, name, *args, result=None, error=ValueError):
        ptr = cls._api.require(name)(*args)
        return (result or cls)._own(ptr, error)

    def _evaluate(self, name, s, precision, rounding, *, real=True, completed=False):
        s, precision = _argument(s, precision)
        args = _rounded(precision, rounding)
        if completed:
            result, s = Complex, Complex(s)
        elif isinstance(s, Complex) or not real:
            result, s, name = Complex, Complex(s), "complex_" + name
        else:
            result = Float
        return self._call(name, self, s, *args, result=result)


def _laurent(obj, name, n, precision, rounding, *, real):
    if not real:
        name = "complex_" + name
    row = obj._call(name, obj, _size(n), *_rounded(precision, rounding), result=FloatMatrix)
    if real:
        return row[0]
    return tuple(Complex(x, y) for x, y in zip(row[0], row[1]))


_ch = _API("character", aggregate=True)
_H = _ch.ptr
_MAX_SIZE = _Size(-1).value
_ch.optional("principal", _H, _Size)
_ch.optional("quadratic", _H, _I64)
_ch.optional("from_exponents", _H, _Size, _Size, _ct.POINTER(_Size))
for _name in ("modulus", "order", "conductor"):
    _ch.optional(_name, _Size, _H)
for _name in ("parity", "is_real", "is_principal", "is_primitive"):
    _ch.optional(_name, _CInt, _H)
for _name in ("exponent", "real_value"):
    _ch.optional(_name, _CInt, _H, _Size)
for _name in ("primitive", "conjugate"):
    _ch.optional(_name, _H, _H)
_ch.optional("local_component", _H, _H, _Size)
_ch.optional("l_residue", _R, _H)
_ch.optional("l_finite_part", _F, _H, _U64, _CInt)
_ch.optional("complex_l_finite_part", _C, _H, _U64, _CInt)
_ch.optional("euler_kronecker", _F, _H, _U64, _CInt)
for _name in ("l_laurent", "complex_l_laurent"):
    _ch.optional(_name, _FM, _H, _Size, _U64, _CInt)
for _name in ("theta", "theta_derivative", "hardy_z", "hardy_z_derivative"):
    _ch.optional(_name, _F, _H, _F, _U64, _CInt)
_ch.optional("hardy_z_and_derivative", _FM, _H, _F, _U64, _CInt)
_ch.optional("hardy_z_interval", _V, _H, _V)
_ch.optional("hardy_z_derivative_interval", _V, _H, _V)
_ch.optional("hardy_z_zero", _V, _H, _V, _F, _Size, _ct.POINTER(_CInt), _ct.POINTER(_Size))
_ch.optional("hardy_z_zeros", _interval_list.ptr, _H, _V, _F, _Size)
_ch.optional("critical_strip_zero_count", _Size, _H, _V, _Size)
_ch.optional("induce", _H, _H, _Size)
_ch.optional("pow", _H, _H, _U64)
_ch.optional("mul", _H, _H, _H)
_ch.optional("l_at_nonpositive", _R, _H, _U64)
_ch.optional("l_at_nonpositive_coefficients", _M, _H, _U64)
_ch.optional("jacobi_sum_coefficients", _M, _H, _H)
_ch.optional("summatory", _I, _H, _I)
_ch.optional("summatory_coefficients", _M, _H, _I)
_ch.optional("power_sum", _I, _H, _I, _U64)
_ch.optional("power_sum_coefficients", _M, _H, _I, _U64)
_ch.optional("complex_summatory", _C, _H, _I, _U64, _CInt)
_ch.optional("value", _C, _H, _Size, _U64, _CInt)
for _name in ("l", "l_derivative", "l_log_derivative", "l_regularized", "l_regularized_derivative"):
    _ch.optional(_name, _F, _H, _F, _U64, _CInt)
    _ch.optional("complex_" + _name, _C, _H, _C, _U64, _CInt)
for _name in ("completed_l", "completed_l_derivative"):
    _ch.optional(_name, _C, _H, _C, _U64, _CInt)
for _name in ("gauss_sum", "root_number"):
    _ch.optional(_name, _C, _H, _U64, _CInt)
_ch.optional("gauss_sum_at", _C, _H, _I64, _U64, _CInt)
_ch.optional("jacobi_sum", _C, _H, _H, _U64, _CInt)


class DirichletCharacter(_Object):
    """One exact period of a Dirichlet character, with modulus at most 65536.

    Use principal(q), quadratic(D) or from_exponents(q, order, table).
    The character's argument is reduced modulo q, including negative indices.
    """

    __slots__ = ()
    _api = _ch

    def __new__(cls):
        raise TypeError("use principal, quadratic or from_exponents")

    @classmethod
    def principal(cls, modulus):
        """Return the character equal to one on the units modulo modulus."""
        return cls._call("principal", _size(modulus))

    @classmethod
    def quadratic(cls, discriminant):
        """Return the Kronecker character (D/n) of discriminant D."""
        return cls._call("quadratic", _integer(discriminant, 64, signed=True))

    @classmethod
    def from_exponents(cls, modulus, order, table):
        """Validate a full period given as exponents of exp(2 pi i/order).

        Use None for a zero character value. The result has minimal order.
        """
        q, r = _size(modulus), _size(order)
        if not 1 <= q <= 65536 or not r:
            raise ValueError("invalid modulus or order")
        entries = tuple(None if e is None else _size(e) for e in _islice(table, q + 1))
        if len(entries) != q:
            raise ValueError("expected one exponent per residue")
        if any(e is not None and e >= r for e in entries):
            raise ValueError("exponent must be below the order")
        data = (_Size * q)(*(_MAX_SIZE if e is None else e for e in entries))
        return cls._call("from_exponents", q, r, data)

    @property
    def modulus(self):
        return _checked(_ch.modulus(self), 0)

    @property
    def order(self):
        return _checked(_ch.order(self), 0)

    @property
    def conductor(self):
        return _checked(_ch.conductor(self), 0)

    @property
    def parity(self):
        """Zero for even characters and one for odd characters."""
        return _checked(_ch.parity(self), -1)

    @property
    def is_principal(self):
        return bool(_checked(_ch.is_principal(self), -1))

    @property
    def is_real(self):
        return bool(_checked(_ch.is_real(self), -1))

    @property
    def is_primitive(self):
        return bool(_checked(_ch.is_primitive(self), -1))

    def exponent(self, n):
        """Return the exponent at n in the reduced order, or None for zero."""
        e = _checked(_ch.exponent(self, _index(n) % self.modulus), -2)
        return None if e == -1 else e

    def real_value(self, n):
        """Return -1, 0 or 1 for a real character."""
        return _checked(_ch.real_value(self, _index(n) % self.modulus), -2)

    def value(self, n, precision=53, rounding=RoundingMode.NEAREST):
        """Return a rounded Complex value of the character at n."""
        return self._call("value", self, _index(n) % self.modulus,
                          *_rounded(precision, rounding), result=Complex)

    __call__ = value

    def summatory(self, end):
        """Return the exact sum of a real character from 1 through end."""
        return self._call("summatory", self, Int(end), result=Int)

    def summatory_coefficients(self, end):
        """Count each root of unity from 1 through end, in exponent order."""
        return _integers(_ch.require("summatory_coefficients")(self, Int(end)))

    def power_sum(self, end, k):
        """Sum chi(n) * n**k for a real character over 1 through end, with 0 <= k <= 512."""
        return self._call("power_sum", self, Int(end), _integer(k, 64), result=Int)

    def power_sum_coefficients(self, end, k):
        """Sum n**k over 1 through end grouped by root exponent, with 0 <= k <= 512."""
        return _integers(_ch.require("power_sum_coefficients")(self, Int(end), _integer(k, 64)))

    def complex_summatory(self, end, precision=53, rounding=RoundingMode.NEAREST):
        """Return the rounded Complex sum from 1 through end for any character."""
        return self._call("complex_summatory", self, Int(end),
                          *_rounded(precision, rounding), result=Complex)

    def __reduce__(self):
        q = self.modulus
        return type(self).from_exponents, (q, self.order, tuple(self.exponent(n) for n in range(q)))

    def __eq__(self, other):
        if not isinstance(other, DirichletCharacter):
            return NotImplemented
        return self is other or (
            self.modulus == other.modulus and self.order == other.order and
            all(_ch.exponent(self, n) == _ch.exponent(other, n) for n in range(self.modulus))
        )

    def primitive(self):
        """Return the primitive character of modulus equal to the conductor."""
        return self._call("primitive", self)

    def conjugate(self):
        return self._call("conjugate", self)

    def weil_deligne(self, p):
        """Return a local parameter, requiring primitive data and integral Frobenius."""
        return self._call("weil_deligne", self, _size(p), result=WeilDeligne)

    def matrix_weil_deligne(self, p):
        """Rational action of all Galois conjugates of this primitive character."""
        return self._call("matrix_weil_deligne", self, _size(p), result=MatrixWeilDeligne)

    def local_component(self, p):
        """Return the primitive local character of conductor a power of p."""
        return self._call("local_component", self, _size(p))

    def induce(self, modulus):
        """Induce to a multiple of this character's modulus."""
        return self._call("induce", self, _size(modulus))

    def __mul__(self, other):
        if not isinstance(other, DirichletCharacter):
            return NotImplemented
        return self._call("mul", self, other)

    def __pow__(self, n, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self._call("pow", self, _integer(n, 64))

    def l_at_nonpositive(self, n):
        """Return exact L(-n, chi) for a real character."""
        return self._call("l_at_nonpositive", self, _integer(n, 64), result=Rational)

    def l_at_nonpositive_coefficients(self, n):
        """Return rational coefficients in ascending powers of exp(2 pi i/order)."""
        return _row(_ch.require("l_at_nonpositive_coefficients")(self, _integer(n, 64)))

    def jacobi_sum_coefficients(self, other):
        """Return coefficients in the common order for characters of equal modulus."""
        return _row(_ch.require("jacobi_sum_coefficients")(self, _expect(other, DirichletCharacter)))

    def l_residue(self):
        """Return the exact residue at one, zero for a nonprincipal character."""
        return self._call("l_residue", self, result=Rational)

    def l_finite_part(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return the constant term of L at one."""
        name, result = ("l_finite_part", Float) if self.is_real else ("complex_l_finite_part", Complex)
        return self._call(name, self, *_rounded(precision, rounding), result=result)

    def euler_kronecker(self, precision=53, rounding=RoundingMode.NEAREST):
        """For a principal character, return the finite part divided by the residue."""
        return self._call("euler_kronecker", self, *_rounded(precision, rounding), result=Float)

    def l_laurent(self, n, precision=53, rounding=RoundingMode.NEAREST):
        """Return regular coefficients of (s-1)^0 through (s-1)^n, excluding the residue."""
        return _laurent(self, "l_laurent", n, precision, rounding, real=self.is_real)

    def l_regularized(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate L(s) minus residue/(s-1), continued through one."""
        return self._evaluate("l_regularized", s, precision, rounding, real=self.is_real)

    def l_regularized_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate the derivative after pole subtraction."""
        return self._evaluate("l_regularized_derivative", s, precision, rounding, real=self.is_real)

    def _height(self, name, t, precision, rounding, result=Float):
        t, precision = _argument(t, precision)
        return self._call(name, self, _expect(t, Float), *_rounded(precision, rounding), result=result)

    def theta(self, t, precision=None, rounding=RoundingMode.NEAREST):
        """Continuous phase on the critical line of a primitive character."""
        return self._height("theta", t, precision, rounding)

    def theta_derivative(self, t, precision=None, rounding=RoundingMode.NEAREST):
        """Height derivative of the continuous phase."""
        return self._height("theta_derivative", t, precision, rounding)

    def von_mangoldt(self, m):
        """Exact character-weighted von Mangoldt coefficient at a positive index."""
        return self._call("von_mangoldt", self, _integer(m, 64), result=MangoldtCoefficient)

    def hardy_z(self, t, precision=None, rounding=RoundingMode.NEAREST):
        """Real Hardy function for a primitive character at absolute height at most 65536."""
        return self._height("hardy_z", t, precision, rounding)

    def hardy_z_derivative(self, t, precision=None, rounding=RoundingMode.NEAREST):
        """Height derivative of the real Hardy function."""
        return self._height("hardy_z_derivative", t, precision, rounding)

    def hardy_z_and_derivative(self, t, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate Hardy Z and its height derivative with one shared sum."""
        return self._height("hardy_z_and_derivative", t, precision, rounding, FloatMatrix)[0]

    def hardy_z_interval(self, window):
        """Enclose Hardy Z over an Interval of heights."""
        return self._call("hardy_z_interval", self, _expect(window, Interval), result=Interval)

    def hardy_z_derivative_interval(self, window):
        """Enclose the height derivative of Hardy Z over an Interval."""
        return self._call("hardy_z_derivative_interval", self, _expect(window, Interval), result=Interval)

    def hardy_z_zero(self, window, tolerance, budget=96):
        """Refine a sign-changing Interval to a CertifiedZero of Hardy Z."""
        op = _ch.require("hardy_z_zero")
        return _expect(window, Interval)._hardy_zero(op, tolerance, budget, self)

    def hardy_z_zeros(self, window, tolerance, budget=1024):
        """Isolate all line zeros in the window as ordered, disjoint intervals."""
        op = _ch.require("hardy_z_zeros")
        return _expect(window, Interval)._hardy_zeros(op, tolerance, budget, self)

    def critical_strip_zero_count(self, window, budget=1024):
        """Count all strip zeros with multiplicity in a signed height interval."""
        op = _ch.require("critical_strip_zero_count")
        return _checked(op(self, _expect(window, Interval), _size(budget)), _MAX_SIZE)

    def l(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return L(s,chi), as a Float when both arguments are real."""
        return self._evaluate("l", s, precision, rounding, real=self.is_real)

    def l_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the derivative with respect to s."""
        return self._evaluate("l_derivative", s, precision, rounding, real=self.is_real)

    def l_log_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return L'(s,chi)/L(s,chi), including all missing Euler factors."""
        return self._evaluate("l_log_derivative", s, precision, rounding, real=self.is_real)

    def completed_l(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return completed L(s,chi) as a Complex value."""
        return self._evaluate("completed_l", s, precision, rounding, completed=True)

    def completed_l_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the derivative of the completed L-function with respect to s."""
        return self._evaluate("completed_l_derivative", s, precision, rounding, completed=True)

    def gauss_sum(self, precision=53, rounding=RoundingMode.NEAREST):
        return self._call("gauss_sum", self, *_rounded(precision, rounding), result=Complex)

    def gauss_sum_at(self, k, precision=53, rounding=RoundingMode.NEAREST):
        """Return the Gauss sum with additive frequency k."""
        return self._call("gauss_sum_at", self, _integer(k, 64, signed=True),
                          *_rounded(precision, rounding), result=Complex)

    def jacobi_sum(self, other, precision=53, rounding=RoundingMode.NEAREST):
        return self._call("jacobi_sum", self, _expect(other, DirichletCharacter),
                          *_rounded(precision, rounding), result=Complex)

    def root_number(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return the root number of a primitive character."""
        return self._call("root_number", self, *_rounded(precision, rounding), result=Complex)

    def euler_factor(self, p):
        """Return the local factor of a real character at the prime p."""
        return self._call("euler_factor", self, _size(p), result=EulerFactor)


_periodic = _API("periodic_dirichlet_series", aggregate=True)
_PD = _periodic.ptr
_periodic.optional("new", _PD, _M)
_periodic.optional("from_character", _PD, _H)
_periodic.optional("period", _Size, _PD)
_periodic.optional("is_real", _CInt, _PD)
_periodic.optional("coefficient", _M, _PD, _Size)
_periodic.optional("coefficients", _M, _PD)
for _name in ("laurent", "complex_laurent"):
    _periodic.optional(_name, _FM, _PD, _Size, _U64, _CInt)
_periodic.optional("residue", _M, _PD)
_periodic.optional("value_at_nonpositive", _M, _PD, _U64)
for _name in ("value", "derivative", "regularized", "regularized_derivative"):
    _periodic.optional(_name, _F, _PD, _F, _U64, _CInt)
    _periodic.optional("complex_" + _name, _C, _PD, _C, _U64, _CInt)
for _name in ("complex_value_and_derivative", "complex_regularized_and_derivative"):
    _periodic.optional(_name, _FM, _PD, _C, _U64, _CInt)


class PeriodicDirichletSeries(_Object):
    """Continue the Dirichlet series of a periodic sequence a(1), ..., a(q).

    Supply 1 through 65536 rational entries or (real, imag) pairs.
    Exact results are Rational for real periods and pairs of Rational
    otherwise. Iteration yields one shortest period starting at index 1.
    """

    __slots__ = ()
    _api = _periodic

    def __new__(cls, coefficients):
        if isinstance(coefficients, (str, bytes)):
            raise TypeError("expected a sequence of coefficients")
        entries = tuple(_islice(coefficients, 65537))
        if not 1 <= len(entries) <= 65536:
            raise ValueError("expected 1 through 65536 coefficients")
        re, im = [], []
        for entry in entries:
            if isinstance(entry, complex):
                x, y = entry.real, entry.imag
            elif isinstance(entry, (tuple, list)):
                x, y = entry
            else:
                x, y = entry, 0
            re.append(x)
            im.append(y)
        return cls._call("new", Matrix([re, im]))

    @classmethod
    def from_character(cls, character):
        """Construct the series of a real or quartic character."""
        return cls._call("from_character", _expect(character, DirichletCharacter))

    @property
    def period(self):
        """Least positive period of the sequence."""
        return _checked(_periodic.require("period")(self), 0)

    @property
    def is_real(self):
        return bool(_checked(_periodic.require("is_real")(self), -1))

    def _exact(self, name, *args):
        column = self._call(name, self, *args, result=Matrix)
        return column[0, 0] if self.is_real else (column[0, 0], column[1, 0])

    def coefficient(self, n):
        """Return a(n) for any positive integer n."""
        n = _index(n)
        if n < 1:
            raise IndexError("expected a positive coefficient index")
        return self._exact("coefficient", 1 + (n - 1) % self.period)

    __getitem__ = coefficient

    def coefficients(self):
        """Return a(1) through a(q) for the shortest period q."""
        m = self._call("coefficients", self, result=Matrix)
        return m[0] if self.is_real else tuple(zip(m[0], m[1]))

    def __len__(self):
        return self.period

    def __iter__(self):
        return iter(self.coefficients())

    def __reduce__(self):
        return type(self), (self.coefficients(),)

    def __eq__(self, other):
        if not isinstance(other, PeriodicDirichletSeries):
            return NotImplemented
        return self is other or (
            len(self) == len(other) and self.coefficients() == other.coefficients()
        )

    @property
    def residue(self):
        """The residue at s=1 is the exact mean of one period."""
        return self._exact("residue")

    def value_at_nonpositive(self, n):
        """Return the exact continuation at s=-n for 0 <= n <= 512."""
        return self._exact("value_at_nonpositive", _integer(n, 64))

    def value(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate F(s), returning a Float for a real period and real s."""
        return self._evaluate("value", s, precision, rounding, real=self.is_real)

    __call__ = value

    def derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate the derivative of F with respect to s."""
        return self._evaluate("derivative", s, precision, rounding, real=self.is_real)

    def laurent(self, n, precision=53, rounding=RoundingMode.NEAREST):
        """Return regular coefficients c_0 through c_n at one, excluding the residue."""
        return _laurent(self, "laurent", n, precision, rounding, real=self.is_real)

    def regularized(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate G(s) = F(s) - residue/(s-1), including the finite part at 1."""
        return self._evaluate("regularized", s, precision, rounding, real=self.is_real)

    def regularized_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate the derivative of G, including at s=1."""
        return self._evaluate("regularized_derivative", s, precision, rounding, real=self.is_real)

    def _pair(self, name, s, precision, rounding):
        s, precision = _argument(s, precision)
        m = self._call(name, self, Complex(s), *_rounded(precision, rounding), result=FloatMatrix)
        if isinstance(s, Float) and self.is_real:
            return m[0]
        return Complex(m[0, 0], m[1, 0]), Complex(m[0, 1], m[1, 1])

    def value_and_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the value and derivative in a single evaluation."""
        return self._pair("complex_value_and_derivative", s, precision, rounding)

    def regularized_and_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the regularized value and its derivative together."""
        return self._pair("complex_regularized_and_derivative", s, precision, rounding)


_I32 = _ct.c_int32
_box = _API("complex_interval", aggregate=True)
_box.optional("real", _V, _box.ptr)
_box.optional("imag", _V, _box.ptr)


ComplexInterval = _namedtuple("ComplexInterval", ["real", "imag"])
ComplexInterval.__doc__ = "Rectangular enclosure with independent real and imaginary intervals."


class _Enclosure(_Object):
    __slots__ = ()
    _api = _box

    def intervals(self):
        return ComplexInterval(self._call("real", self, result=Interval),
                               self._call("imag", self, result=Interval))


_factor = _API("euler_factor", aggregate=True)
_series = _API("dirichlet_series", aggregate=True)
_plan = _API("euler_product_plan", aggregate=True)
_E, _S, _P = _factor.ptr, _series.ptr, _plan.ptr

_ch.optional("euler_factor", _E, _H, _Size)
for _name in ("new", "from_parameters", "from_power_sums", "from_matrix"):
    _factor.optional(_name, _E, _M)
_factor.optional("hecke", _E, _I, _U32, _Size)
_factor.optional("ramanujan", _E, _Size)
_factor.optional("degree", _Size, _E)
_factor.optional("polynomial", _M, _E)
for _name in ("coefficients", "power_sums"):
    _factor.optional(_name, _M, _E, _Size)
for _name in ("coefficient", "power_sum"):
    _factor.optional(_name, _I, _E, _U64)
_factor.optional("determinant", _I, _E)
_factor.optional("is_pure", _CInt, _E, _I)
_factor.optional("real_weil_polynomial", _M, _E, _I)
_factor.optional("from_real_weil_polynomial", _E, _M, _I)
_factor.optional("scale_parameters_rational", _E, _E, _R)
for _name in ("scaled_dual", "scaled_adjoint"):
    _factor.optional(_name, _E, _E, _I)
for _name in ("direct_sum", "tensor", "exact_quotient"):
    _factor.optional(_name, _E, _E, _E)
for _name in ("symmetric_power", "exterior_power", "base_change", "substitute_power", "direct_sum_power"):
    _factor.optional(_name, _E, _E, _Size)
_factor.optional("schur_trace", _I, _E, _ct.POINTER(_Size), _Size)
_factor.optional("schur_functor", _E, _E, _ct.POINTER(_Size), _Size)
_factor.optional("scale_parameters", _E, _E, _I)
_factor.optional("twist", _E, _E, _H, _Size)

_series.optional("new", _S, _M)
_series.optional("weil_sum", _V, _S, _U32, _U32, _U64)
_series.optional("weil_sums", _interval_list.ptr, _S, _U32, _U32, _U32, _U64)
for _name in ("unit", "zeta", "ramanujan_tau"):
    _series.optional(_name, _S, _Size)
_series.optional("from_character", _S, _H, _Size)
_series.optional("from_euler_product", _S, _M, _Size)
_series.optional("from_factors", _S, _ct.POINTER(_Size), _ct.POINTER(_E), _Size, _Size)
_series.optional("divisor_sigma", _S, _U32, _Size)
for _name in ("divisor_count_summatory", "euler_phi_summatory", "mertens", "squarefree_count"):
    _series.optional(_name, _I, _U64)
_series.optional("divisor_sigma_summatory", _I, _U32, _U64)
_series.optional("power_free_count", _I, _U32, _U64)
_series.optional("through", _Size, _S)
_series.optional("is_multiplicative", _CInt, _S)
for _name in ("coefficient", "summatory"):
    _series.optional(_name, _I, _S, _Size)
for _name in ("coefficients", "partial_sums", "to_euler_product"):
    _series.optional(_name, _M, _S)
_series.optional("twisted_summatory", _M, _S, _H, _Size)
_series.optional("truncate", _S, _S, _Size)
_series.optional("convolve", _S, _S, _S)
_series.optional("inverse", _S, _S)
_series.optional("root", _S, _S, _U64)
_series.optional("pow_ratio", _S, _S, _I64, _U64)
_series.optional("pow", _S, _S, _I64)
_series.optional("twist", _S, _S, _H)
_series.optional("euler_factor", _E, _S, _Size)
_series.optional("log_derivative_coefficients", _M, _S)
_series.optional("from_log_derivative_coefficients", _S, _M)
_series.optional("partial_sum_at_integer", _R, _S, _I32)
for _suffix in ("", "_derivative"):
    _series.optional("partial_sum" + _suffix, _F, _S, _F, _U64, _CInt)
    _series.optional("complex_partial_sum" + _suffix, _C, _S, _C, _U64, _CInt)
    _series.optional("enclose_sum" + _suffix, _V, _S, _F, _R, _I32, _U64)
    _series.optional("enclose_complex_sum" + _suffix, _box.ptr, _S, _C, _R, _I32, _U64)
_plan.optional("new", _P, _Size)
_plan.optional("through", _Size, _P)
_plan.optional("expand", _S, _P, _M)
_plan.optional("expand_factors", _S, _P, _ct.POINTER(_Size), _ct.POINTER(_E), _Size)


def _integers(ptr):
    row = Matrix._own(ptr, ValueError)
    return tuple(row.integer(0, j) for j in range(row.cols))


class EulerFactor(_Object):
    """A local Euler factor 1/P(X). Supply P in ascending order starting with 1."""

    __slots__ = ()
    _api = _factor

    def __new__(cls, polynomial):
        return cls._call("new", Matrix([polynomial]))

    @classmethod
    def from_parameters(cls, parameters):
        """Use P(X) = product of (1 - a X) for each integer parameter a."""
        return cls._call("from_parameters", Matrix([parameters]))

    @classmethod
    def from_power_sums(cls, sums):
        """Recover an integral denominator from the degree and that many traces."""
        return cls._call("from_power_sums", Matrix([sums]))

    @classmethod
    def from_matrix(cls, matrix):
        """Use P(X) = det(I - X A) for an integral square matrix A."""
        return cls._call("from_matrix", Matrix(matrix))

    @classmethod
    def hecke(cls, weight, p, eigenvalue):
        """Use P(X) = 1 - eigenvalue X + p**(weight-1) X**2."""
        return cls._call("hecke", Int(eigenvalue), _integer(weight, 32), _size(p))

    @classmethod
    def ramanujan(cls, p):
        """Return the Euler factor of the modular discriminant at p."""
        return cls._call("ramanujan", _size(p))

    @property
    def degree(self):
        return _checked(_factor.degree(self), _MAX_SIZE)

    def polynomial(self):
        """Return all coefficients of the denominator, starting at degree 0."""
        return _integers(_factor.polynomial(self))

    def coefficients(self, through):
        """Expand the reciprocal from its constant term through X**through."""
        return _integers(_factor.coefficients(self, _size(through)))

    def power_sums(self, through):
        """Return the parameter power sums, with the degree at index 0."""
        return _integers(_factor.power_sums(self, _size(through)))

    def coefficient(self, index):
        """Return one coefficient of 1/P(X) at an unsigned 64-bit index."""
        return self._call("coefficient", self, _integer(index, 64), result=Int)

    def power_sum(self, index):
        """Return one parameter power sum at an unsigned 64-bit index."""
        return self._call("power_sum", self, _integer(index, 64), result=Int)

    def determinant(self):
        """Return the product of the nonzero parameters."""
        return self._call("determinant", self, result=Int)

    def is_pure(self, q):
        """Test exactly whether each parameter has squared modulus q."""
        return bool(_checked(_factor.require("is_pure")(self, Int(q)), -1))

    def real_weil_polynomial(self, q):
        """Return the coefficients of H where P(X) = X**m H(1/X + qX)."""
        return _integers(_factor.require("real_weil_polynomial")(self, Int(q)))

    @classmethod
    def from_real_weil_polynomial(cls, h, q):
        """Use the ascending coefficients of a monic H and a positive q."""
        return cls._call("from_real_weil_polynomial", Matrix([h]), Int(q))

    def scaled_dual(self, q):
        """Replace each parameter a by q/a. Require integral coefficients."""
        return self._call("scaled_dual", self, Int(q))

    def scaled_adjoint(self, q):
        """Use all ratios q*a_i/a_j with one copy of q removed."""
        return self._call("scaled_adjoint", self, Int(q))

    def scaled_tensor_dual(self, other, scale):
        """Tensor with the scaled dual, allowing cancellation before division."""
        return self._call("scaled_tensor_dual", self, _expect(other, EulerFactor), Int(scale))

    def scale_parameters_rational(self, scale):
        """Multiply parameters by a rational, requiring integral coefficients."""
        return self._call("scale_parameters_rational", self, Rational(scale))

    def quotient(self, divisor):
        """Return the ratio of the two local functions, keeping common factors."""
        return self._call("quotient", self, _expect(divisor, EulerFactor), result=EulerRatio)

    def exact_quotient(self, summand):
        """Remove a direct summand, raising ValueError on a nonzero remainder."""
        return self._call("exact_quotient", self, _expect(summand, EulerFactor))

    def direct_sum(self, other):
        return self._call("direct_sum", self, _expect(other, EulerFactor))

    def tensor(self, other):
        return self._call("tensor", self, _expect(other, EulerFactor))

    def direct_sum_power(self, copies):
        """Repeat this factor in a direct sum. Zero copies give the unit."""
        return self._call("direct_sum_power", self, _size(copies))

    def symmetric_power(self, k):
        return self._call("symmetric_power", self, _size(k))

    def exterior_power(self, k):
        return self._call("exterior_power", self, _size(k))

    def _schur(self, name, partition, result):
        rows = tuple(map(_size, partition))
        n = len(rows)
        return self._call(name, self, (_Size * n)(*rows), n, result=result)

    def schur_trace(self, partition):
        """Evaluate the Schur polynomial for weakly decreasing row lengths."""
        return self._schur("schur_trace", partition, Int)

    def schur_functor(self, partition):
        """Return the local factor of the given Schur functor."""
        return self._schur("schur_functor", partition, type(self))

    def scale_parameters(self, a):
        """Multiply each parameter by the integer a."""
        return self._call("scale_parameters", self, Int(a))

    def base_change(self, f):
        """Raise each parameter to its f-th power, preserving multiplicity."""
        return self._call("base_change", self, _size(f))

    def substitute_power(self, f):
        """Substitute X**f for X in the denominator."""
        return self._call("substitute_power", self, _size(f))

    def twist(self, character, p):
        return self._call("twist", self, _expect(character, DirichletCharacter), _size(p))

    def __reduce__(self):
        return type(self), (self.polynomial(),)

    def __eq__(self, other):
        if not isinstance(other, EulerFactor):
            return NotImplemented
        return self is other or self.polynomial() == other.polynomial()


_ratio = _API("euler_ratio", aggregate=True)
_ER = _ratio.ptr
_factor.optional("quotient", _ER, _E, _E)
_ratio.optional("new", _ER, _M, _M)
for _name in ("numerator", "denominator"):
    _ratio.optional(_name, _M, _ER)
for _name in ("from_coefficients", "from_power_sums"):
    _ratio.optional(_name, _ER, _M, _Size, _Size)
for _name in ("coefficients", "power_sums"):
    _ratio.optional(_name, _M, _ER, _Size)
for _name in ("coefficient", "power_sum"):
    _ratio.optional(_name, _I, _ER, _U64)
for _name in ("reduced", "reciprocal"):
    _ratio.optional(_name, _ER, _ER)
for _name in ("mul", "div", "tensor"):
    _ratio.optional(_name, _ER, _ER, _ER)
for _name in ("base_change", "substitute_power"):
    _ratio.optional(_name, _ER, _ER, _Size)
_ratio.optional("scale_parameters", _ER, _ER, _I)
_ratio.optional("to_euler_factor", _E, _ER)
_series.optional("from_ratios", _S, _ct.POINTER(_Size), _ct.POINTER(_ER), _Size, _Size)
_plan.optional("expand_ratios", _S, _P, _ct.POINTER(_Size), _ct.POINTER(_ER), _Size)


class EulerRatio(_Object):
    """Rational local function A(X)/B(X), with both polynomials starting at 1.

    Equality compares the stored polynomials. Use reduced() to cancel
    common factors before comparing two rational functions.
    """

    __slots__ = ()
    _api = _ratio

    @staticmethod
    def _input(values, limit):
        values = tuple(_islice(values, limit + 1))
        if len(values) > limit:
            raise ValueError("too many local coefficients")
        return Matrix([values])

    def __new__(cls, numerator, denominator):
        return cls._call("new", cls._input(numerator, 4097), cls._input(denominator, 4097))

    @classmethod
    def from_coefficients(cls, coefficients, m, n):
        """Recover A/B with degree bounds m and n, checking all extra terms."""
        return cls._call("from_coefficients", cls._input(coefficients, (1 << 20) + 1),
                         _size(m), _size(n))

    @classmethod
    def from_power_sums(cls, sums, m, n):
        """Recover A/B from signed power sums starting with deg B minus deg A."""
        return cls._call("from_power_sums", cls._input(sums, (1 << 20) + 1), _size(m), _size(n))

    def numerator(self):
        return _integers(_ratio.require("numerator")(self))

    def denominator(self):
        return _integers(_ratio.require("denominator")(self))

    def coefficient(self, index):
        """Single coefficient of A/B at a nonnegative index."""
        return self._call("coefficient", self, _integer(index, 64), result=Int)

    def coefficients(self, through):
        return _integers(_ratio.require("coefficients")(self, _size(through)))

    def power_sum(self, index):
        return self._call("power_sum", self, _integer(index, 64), result=Int)

    def power_sums(self, through):
        return _integers(_ratio.require("power_sums")(self, _size(through)))

    def reduced(self):
        """Cancel the polynomial GCD."""
        return self._call("reduced", self)

    def to_euler_factor(self):
        """Return the factor 1/(B/A) if B is divisible by A."""
        return self._call("to_euler_factor", self, result=EulerFactor)

    def reciprocal(self):
        return self._call("reciprocal", self)

    def __mul__(self, other):
        if not isinstance(other, EulerRatio):
            return NotImplemented
        return self._call("mul", self, other)

    def __truediv__(self, other):
        if not isinstance(other, EulerRatio):
            return NotImplemented
        return self._call("div", self, other)

    def tensor(self, other):
        """Take the tensor product, multiplying signed traces pointwise."""
        return self._call("tensor", self, _expect(other, EulerRatio))

    def base_change(self, f):
        return self._call("base_change", self, _size(f))

    def substitute_power(self, f):
        return self._call("substitute_power", self, _size(f))

    def scale_parameters(self, a):
        return self._call("scale_parameters", self, Int(a))

    def __reduce__(self):
        return type(self), (self.numerator(), self.denominator())

    def __eq__(self, other):
        if not isinstance(other, EulerRatio):
            return NotImplemented
        return self is other or (self.numerator() == other.numerator()
                                 and self.denominator() == other.denominator())


def _product(factors, bound, plan=None, *, ratios=False):
    # A recovered table can stay entirely in Rust. For prime/factor
    # iterables pass pointers directly, avoiding a padded matrix when
    # only a few local factors have high degree.
    if bound > 1 << 20:
        raise ValueError("Euler product bound exceeds 2**20")
    if plan is None:
        direct = _series.require("from_ratios") if ratios else getattr(_series, "from_factors", None)
        prefix, suffix = (), (bound,)
    else:
        direct = _plan.require("expand_ratios") if ratios else getattr(_plan, "expand_factors", None)
        prefix, suffix = (plan,), ()
    if isinstance(factors, Matrix) and not ratios:
        table = factors
    else:
        primes, owners = [], []
        for p, f in factors:
            if len(primes) >= (bound + 1) // 2:
                raise ValueError("too many local factors")
            primes.append(_size(p))
            owners.append(_expect(f, EulerRatio if ratios else EulerFactor))
        if direct is not None:
            n = len(primes)
            pointer_type = _ER if ratios else _E
            pointers = (pointer_type * n)(*(f._as_parameter_ for f in owners))
            pointers._owners = owners
            return DirichletSeries._own(direct(
                *prefix, (_Size * n)(*primes), pointers, n, *suffix), ValueError)
        # Libraries that only expose the matrix ABI need zero padding.
        rows = [(p, *f.polynomial()) for p, f in zip(primes, owners)]
        width = max(map(len, rows), default=0)
        table = Matrix(row + (0,) * (width - len(row)) for row in rows)
    op = _series.require("from_euler_product") if plan is None else _plan.require("expand")
    return DirichletSeries._own(op(*prefix, table, *suffix), ValueError)


class DirichletSeries(_Object):
    """A finite exact prefix a(1), ..., a(N) of a Dirichlet series.

    Indices are one-based. Multiplication is Dirichlet convolution.
    """

    __slots__ = ()
    _api = _series

    def weil_sums(self, sigma, first, last, precision=53):
        """Finite smoothed sums for consecutive powers, inclusive at both ends."""
        row = _series.require("weil_sums")(self, _integer(sigma, 32), _integer(first, 32),
                                           _integer(last, 32), _precision(precision))
        if not row:
            raise ValueError("failed to evaluate smoothed series")
        try:
            return tuple(Interval._own(_interval_list.get(row, i))
                         for i in range(_checked(_interval_list.len(row), _MAX_SIZE)))
        finally:
            _interval_list.free(row)

    def weil_sum(self, sigma, power, precision=53):
        """Finite smoothed sum of logarithmic derivative coefficients over this prefix."""
        return self._call("weil_sum", self, _integer(sigma, 32), _integer(power, 32),
                          _precision(precision), result=Interval)

    def __new__(cls, coefficients):
        return cls._call("new", Matrix([coefficients]))

    @classmethod
    def unit(cls, through):
        return cls._call("unit", _size(through))

    @classmethod
    def zeta(cls, through):
        return cls._call("zeta", _size(through))

    @classmethod
    def ramanujan_tau(cls, through):
        return cls._call("ramanujan_tau", _size(through))

    @classmethod
    def divisor_sigma(cls, k, through):
        """Return the sums of kth powers of divisors at 1 through N."""
        return cls._call("divisor_sigma", _integer(k, 32), _size(through))

    @classmethod
    def divisor_count_summatory(cls, through):
        """Count positive integer pairs with product at most through."""
        return cls._call("divisor_count_summatory", _integer(through, 64), result=Int)

    @classmethod
    def divisor_sigma_summatory(cls, k, through):
        """Sum the kth powers of the divisors of every integer up to through."""
        return cls._call("divisor_sigma_summatory", _integer(k, 32),
                         _integer(through, 64), result=Int)

    @classmethod
    def squarefree_count(cls, through):
        """Count squarefree positive integers through the inclusive u64 bound."""
        return cls._call("squarefree_count", _integer(through, 64), result=Int)

    @classmethod
    def power_free_count(cls, k, through):
        """Count positive integers through the bound divisible by no d**k for d > 1."""
        return cls._call("power_free_count", _integer(k, 32),
                         _integer(through, 64), result=Int)

    @classmethod
    def mertens(cls, through):
        """Sum the Möbius function up to through, inclusive."""
        return cls._call("mertens", _integer(through, 64), result=Int)

    @classmethod
    def euler_phi_summatory(cls, through):
        """Sum Euler's totient up to through, including phi(1) = 1."""
        return cls._call("euler_phi_summatory", _integer(through, 64), result=Int)

    @classmethod
    def from_character(cls, character, through):
        return cls._call("from_character", _expect(character, DirichletCharacter), _size(through))

    @classmethod
    def from_euler_product(cls, through, factors):
        """Expand ordered (prime, EulerFactor) pairs or a to_euler_product() matrix."""
        return _product(factors, _size(through))

    @classmethod
    def from_euler_ratios(cls, through, ratios):
        """Expand ordered (prime, EulerRatio) pairs."""
        return _product(ratios, _size(through), ratios=True)

    @property
    def through(self):
        return _checked(_series.through(self), _MAX_SIZE)

    @property
    def is_multiplicative(self):
        return bool(_checked(_series.is_multiplicative(self), -1))

    def coefficient(self, n):
        """Return a(n) for 1 <= n <= N."""
        n = _index(n)
        if not 1 <= n <= _MAX_SIZE:
            raise IndexError("coefficient index out of range")
        return Int._own(_series.coefficient(self, n), IndexError)

    __getitem__ = coefficient

    def __len__(self):
        return self.through

    def __iter__(self):
        for n in range(1, self.through + 1):
            yield Int._own(_series.coefficient(self, n))

    def coefficients(self):
        return tuple(self)

    def coefficient_matrix(self):
        """Copy all coefficients directly to a one-row Matrix."""
        return self._call("coefficients", self, result=Matrix)

    def __reduce__(self):
        return type(self), (self.coefficients(),)

    def __eq__(self, other):
        if not isinstance(other, DirichletSeries):
            return NotImplemented
        return self is other or (len(self) == len(other) and all(a == b for a, b in zip(self, other)))

    def truncate(self, through):
        return self._call("truncate", self, _size(through))

    def convolve(self, other):
        return self._call("convolve", self, _expect(other, DirichletSeries))

    def __mul__(self, other):
        if not isinstance(other, DirichletSeries):
            return NotImplemented
        return self.convolve(other)

    def inverse(self):
        """Inverse under Dirichlet convolution, requiring a(1) = 1 or -1."""
        return self._call("inverse", self)

    def root(self, degree):
        """Exact convolution root through this prefix, requiring a(1) = 1.

        Raise ValueError for a zero degree or a nonintegral coefficient.
        """
        return self._call("root", self, _integer(degree, 64))

    def pow_ratio(self, numerator, denominator):
        """Exact normalized convolution power through the known bound.

        Require a(1) = 1 and a positive denominator. A nonintegral
        coefficient raises ValueError.
        """
        return self._call("pow_ratio", self, _integer(numerator, 64, signed=True),
                          _integer(denominator, 64))

    def __pow__(self, exponent, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self._call("pow", self, _integer(exponent, 64, signed=True))

    def twist(self, character):
        return self._call("twist", self, _expect(character, DirichletCharacter))

    def summatory(self, n):
        """Sum a(1) through a(n), inclusive."""
        return self._call("summatory", self, _size(n), result=Int)

    def partial_sums(self):
        return _integers(_series.partial_sums(self))

    @classmethod
    def from_log_derivative_coefficients(cls, coefficients):
        """Recover a multiplicative series from the integral traces of -F'/F."""
        return cls._call("from_log_derivative_coefficients", Matrix([coefficients]))

    def log_derivative_coefficients(self):
        """Return the coefficients of -F'/F with log(p) removed at each prime power."""
        return _integers(_series.require("log_derivative_coefficients")(self))

    def partial_sum_at_integer(self, s):
        """Return the exact Rational sum of a(n) n**(-s) over all known indices."""
        return self._call("partial_sum_at_integer", self,
                          _integer(s, 32, signed=True), result=Rational)

    def partial_sum(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate just the known terms at a real or complex argument."""
        return self._evaluate("partial_sum", s, precision, rounding)

    def partial_sum_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Differentiate the known terms at a real or complex argument."""
        return self._evaluate("partial_sum_derivative", s, precision, rounding)

    def enclose_sum(self, s, bound, growth=0, precision=None):
        """Enclose the series assuming abs(a(n)) <= bound * n**growth after the prefix.

        With positive bound, the real part of s must exceed growth + 1.
        Zero bound encloses just the supplied polynomial.
        """
        return self._enclose(s, bound, growth, precision, "")

    def enclose_sum_derivative(self, s, bound, growth=0, precision=None):
        """Enclose the derivative using the same coefficient bound as enclose_sum."""
        return self._enclose(s, bound, growth, precision, "_derivative")

    def _enclose(self, s, bound, growth, precision, suffix):
        s, precision = _argument(s, precision)
        args = self, s, Rational(bound), _integer(growth, 32, signed=True), _precision(precision)
        if isinstance(s, Complex):
            return self._call("enclose_complex_sum" + suffix, *args, result=_Enclosure).intervals()
        return self._call("enclose_sum" + suffix, *args, result=Interval)

    def twisted_summatory(self, character, n):
        """Group a(j) for j <= n by character exponent, omitting nonunits."""
        return _integers(_series.twisted_summatory(
            self, _expect(character, DirichletCharacter), _size(n)))

    def euler_factor(self, p):
        """Recover the local denominator through the known powers of p."""
        return self._call("euler_factor", self, _size(p), result=EulerFactor)

    def to_euler_product(self):
        """Return a matrix with one padded row [p, 1, c1, ...] per prime."""
        return self._call("to_euler_product", self, result=Matrix)


class EulerProductPlan(_Object):
    """Precompute the index splits for repeated products through the same bound."""

    __slots__ = ()
    _api = _plan

    def __new__(cls, through):
        return cls._call("new", _size(through))

    @property
    def through(self):
        return _checked(_plan.through(self), _MAX_SIZE)

    def expand(self, factors):
        """Expand ordered (prime, EulerFactor) pairs or a to_euler_product() matrix."""
        return _product(factors, self.through, self)

    def expand_ratios(self, ratios):
        """Expand ordered (prime, EulerRatio) pairs using this plan."""
        return _product(ratios, self.through, self, ratios=True)

    def __reduce__(self):
        return type(self), (self.through,)


_mertens = _API("mertens_plan", aggregate=True)
_MP = _mertens.ptr
_mertens.optional("new", _MP, _U64)
_mertens.optional("through", _U64, _MP)
for _name in ("mertens", "euler_phi_summatory"):
    _mertens.optional(_name, _I, _MP, _U64)
_mertens.optional("mertens_and_totient", _I, _MP, _U64, _ct.POINTER(_I))


class MertensPlan(_Object):
    """Reuse a Möbius sieve for endpoints at most through <= 2**40."""

    __slots__ = ()
    _api = _mertens

    def __new__(cls, through):
        return cls._call("new", _integer(through, 64))

    @property
    def through(self):
        return _checked(_mertens.through(self), _U64(-1).value)

    def __reduce__(self):
        return type(self), (self.through,)

    def mertens(self, n):
        """Return M(n) for n within this plan."""
        return self._call("mertens", self, _integer(n, 64), result=Int)

    def euler_phi_summatory(self, n):
        """Return the sum of Euler's totient through n."""
        return self._call("euler_phi_summatory", self, _integer(n, 64), result=Int)

    def mertens_and_totient(self, n):
        """Return M(n) and the totient sum, sharing the quotient table."""
        second = _I()
        op = _mertens.require("mertens_and_totient")
        first = op(self, _integer(n, 64), _ct.byref(second))
        return Int._own(first, ValueError), Int._own(second, ValueError)


_power_free = _API("power_free_plan", aggregate=True)
_PF = _power_free.ptr
_power_free.optional("new", _PF, _U32, _U64)
_power_free.optional("exponent", _U32, _PF)
_power_free.optional("through", _CInt, _PF, _ct.POINTER(_U64))
_power_free.optional("count", _I, _PF, _U64)


class PowerFreePlan(_Object):
    """Reuse one sieve for k-free counts with k >= 2 and through < 2**64."""

    __slots__ = ()
    _api = _power_free

    def __new__(cls, k, through):
        return cls._call("new", _integer(k, 32), _integer(through, 64))

    @property
    def exponent(self):
        return _checked(_power_free.require("exponent")(self), 0)

    @property
    def through(self):
        value = _U64()
        _checked(_power_free.require("through")(self, _ct.byref(value)), 0)
        return value.value

    def __reduce__(self):
        return type(self), (self.exponent, self.through)

    def count(self, n):
        """Count k-free positive integers up to n, inclusive."""
        return self._call("count", self, _integer(n, 64), result=Int)


_family = _API("character_family", aggregate=True)
_CF = _family.ptr
_family.optional("all", _CF, _Size)
_family.optional("primitive", _CF, _Size)
_family.optional("of_conductor", _CF, _Size, _Size)
for _name in ("modulus", "conductor", "count"):
    _family.optional(_name, _Size, _CF)
_family.optional("counts_by_parity", _M, _CF)
_family.optional("orthogonality", _I32, _CF, _Size, _Size)
_family.optional("orthogonality_by_parity", _M, _CF, _Size, _Size)
_family.optional("twisted_second_moment", _I, _CF, _S, _Size)
_family.optional("twisted_second_moment_by_parity", _M, _CF, _S, _Size)


class CharacterFamily(_Object):
    """Dirichlet characters modulo q, optionally restricted by conductor.

    Construct with all(q), primitive(q) or of_conductor(q, f).
    Parity pairs always list the even part first.
    """

    __slots__ = ()
    _api = _family

    def __new__(cls):
        raise TypeError("use all, primitive or of_conductor")

    @classmethod
    def all(cls, modulus):
        """All characters of modulus 1 through 65536."""
        return cls._call("all", _size(modulus))

    @classmethod
    def primitive(cls, modulus):
        """All characters whose conductor equals the modulus."""
        return cls._call("primitive", _size(modulus))

    @classmethod
    def of_conductor(cls, modulus, conductor):
        """Characters induced from the given conductor dividing the modulus."""
        return cls._call("of_conductor", _size(modulus), _size(conductor))

    @property
    def modulus(self):
        return _checked(_family.require("modulus")(self), 0)

    @property
    def conductor(self):
        """The required conductor, or None for all characters."""
        return _checked(_family.require("conductor")(self), _MAX_SIZE) or None

    @property
    def count(self):
        """Number of characters in this family."""
        return _checked(_family.require("count")(self), _MAX_SIZE)

    def __len__(self):
        return self.count

    def __reduce__(self):
        conductor = self.conductor
        if conductor is None:
            return type(self).all, (self.modulus,)
        return type(self).of_conductor, (self.modulus, conductor)

    def __eq__(self, other):
        if not isinstance(other, CharacterFamily):
            return NotImplemented
        return self is other or (
            self.modulus == other.modulus and self.conductor == other.conductor
        )

    def counts_by_parity(self):
        """Return the numbers of even and odd characters."""
        row = _family.require("counts_by_parity")(self)
        return tuple(map(int, _integers(row)))

    def orthogonality(self, a, b):
        """Sum chi(a) times the complex conjugate of chi(b)."""
        q = self.modulus
        value = _family.require("orthogonality")(self, _index(a) % q, _index(b) % q)
        return _checked(value, -(1 << 31))

    def orthogonality_by_parity(self, a, b):
        """Return the even and odd orthogonality sums."""
        q = self.modulus
        row = _family.require("orthogonality_by_parity")(self, _index(a) % q, _index(b) % q)
        return tuple(map(int, _integers(row)))

    def twisted_second_moment(self, series, n):
        """Sum the squared absolute values of the twisted sums through n."""
        return self._call("twisted_second_moment", self,
                          _expect(series, DirichletSeries), _size(n), result=Int)

    def twisted_second_moment_by_parity(self, series, n):
        """Return the even and odd twisted second moments through n."""
        op = _family.require("twisted_second_moment_by_parity")
        return _integers(op(self, _expect(series, DirichletSeries), _size(n)))


_k = _API("quadratic_zeta", aggregate=True)
_K = _k.ptr
_k.optional("new", _K, _I64)
_k.optional("discriminant", _I64, _K)
_k.optional("laurent", _FM, _K, _Size, _U64, _CInt)
_k.optional("character", _H, _K)
_k.optional("euler_factor", _E, _K, _Size)
_k.optional("coefficients", _S, _K, _Size)
_k.optional("coefficient_from_prime_powers", _I, _K, _ct.POINTER(_U64), _ct.POINTER(_U64), _Size)
_k.optional("summatory", _I, _K, _U64)
_k.optional("at_nonpositive", _R, _K, _U64)
for _name in ("residue", "finite_part", "euler_kronecker"):
    _k.optional(_name, _F, _K, _U64, _CInt)
for _name in ("value", "derivative"):
    _k.optional(_name, _F, _K, _F, _U64, _CInt)
    _k.optional("complex_" + _name, _C, _K, _C, _U64, _CInt)
for _name in ("completed", "completed_derivative", "xi", "xi_derivative"):
    _k.optional(_name, _C, _K, _C, _U64, _CInt)


class QuadraticZeta(_Object):
    """Dedekind zeta function of a quadratic field with fundamental discriminant D."""

    __slots__ = ()
    _api = _k

    def __new__(cls, discriminant):
        return cls._call("new", _integer(discriminant, 64, signed=True))

    def __reduce__(self):
        return type(self), (self.discriminant,)

    def __eq__(self, other):
        if not isinstance(other, QuadraticZeta):
            return NotImplemented
        return self.discriminant == other.discriminant

    @property
    def discriminant(self):
        return _checked(_k.discriminant(self), 0)

    @property
    def character(self):
        """The primitive Kronecker character (D/n)."""
        return self._call("character", self, result=DirichletCharacter)

    def euler_factor(self, p):
        """Return the local Euler factor at a prime."""
        return self._call("euler_factor", self, _size(p), result=EulerFactor)

    def weil_deligne(self, p):
        """Return the local parameter retaining both inertia characters."""
        return self._call("weil_deligne", self, _size(p), result=WeilDeligne)

    def matrix_weil_deligne(self, p):
        """Rational local parameter for the trivial and quadratic characters."""
        return self._call("matrix_weil_deligne", self, _size(p), result=MatrixWeilDeligne)

    def coefficients(self, through):
        """Return a DirichletSeries counting ideals of each positive norm."""
        return self._call("coefficients", self, _size(through), result=DirichletSeries)

    def coefficient_from_prime_powers(self, factors):
        """Count ideals of a norm given by up to 2**20 (prime, exponent) pairs.

        Primes must be strictly increasing and exponents positive. Both
        entries are unsigned 64-bit integers. The empty iterable gives one.
        """
        primes, exponents = [], []
        for p, e in factors:
            if len(primes) >= 1 << 20:
                raise ValueError("expected at most 2**20 prime powers")
            primes.append(_integer(p, 64))
            exponents.append(_integer(e, 64))
        n = len(primes)
        return self._call("coefficient_from_prime_powers", self, (_U64 * n)(*primes),
                          (_U64 * n)(*exponents), n, result=Int)

    def summatory(self, through):
        """Count nonzero integral ideals of norm at most through, up to 2**48."""
        return self._call("summatory", self, _integer(through, 64), result=Int)

    def zeta_at_nonpositive(self, n):
        """Return exact zeta_K(-n) as a Rational."""
        return self._call("at_nonpositive", self, _integer(n, 64), result=Rational)

    def laurent(self, n, precision=53, rounding=RoundingMode.NEAREST):
        """Return regular coefficients c_0 through c_n at one, with n <= 255."""
        return _laurent(self, "laurent", n, precision, rounding, real=True)

    def residue(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return the residue at s=1."""
        return self._call("residue", self, *_rounded(precision, rounding), result=Float)

    def finite_part(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return the constant term of the Laurent expansion at s=1."""
        return self._call("finite_part", self, *_rounded(precision, rounding), result=Float)

    def euler_kronecker(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return the finite part divided by the residue, rounded once."""
        return self._call("euler_kronecker", self, *_rounded(precision, rounding), result=Float)

    def zeta(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return zeta_K(s), with a pole at s=1."""
        return self._evaluate("value", s, precision, rounding)

    def zeta_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the derivative of zeta_K with respect to s."""
        return self._evaluate("derivative", s, precision, rounding)

    def completed_zeta(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the completed zeta function as a Complex, with poles at 0 and 1."""
        return self._evaluate("completed", s, precision, rounding, completed=True)

    def completed_zeta_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Differentiate the completed zeta function, which has poles at 0 and 1."""
        return self._evaluate("completed_derivative", s, precision, rounding, completed=True)

    def xi(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return s*(s-1)/2 times the completion, including limits at 0 and 1."""
        return self._evaluate("xi", s, precision, rounding, completed=True)

    def xi_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Differentiate the entire quadratic xi function, including at 0 and 1."""
        return self._evaluate("xi_derivative", s, precision, rounding, completed=True)


_ideal_plan = _API("quadratic_ideal_plan", aggregate=True)
_QIP = _ideal_plan.ptr
_ideal_plan.optional("new", _QIP, _K, _U64)
_ideal_plan.optional("through", _U64, _QIP)
_ideal_plan.optional("discriminant", _I64, _QIP)
_ideal_plan.optional("summatory", _I, _QIP, _U64)


class QuadraticIdealPlan(_Object):
    """Reuse character sums to count quadratic ideals through a bound <= 2**56."""

    __slots__ = ()
    _api = _ideal_plan

    def __new__(cls, field, through):
        return cls._call("new", _expect(field, QuadraticZeta), _integer(through, 64))

    @property
    def through(self):
        return _checked(_ideal_plan.require("through")(self), _U64(-1).value)

    @property
    def discriminant(self):
        return _checked(_ideal_plan.require("discriminant")(self), 0)

    def summatory(self, n):
        """Count nonzero integral ideals of norm at most n."""
        return self._call("summatory", self, _integer(n, 64), result=Int)

    def __reduce__(self):
        return type(self), (QuadraticZeta(self.discriminant), self.through)


_q = _API("qexpansion", aggregate=True)
_basis = _API("modular_form_basis", aggregate=True)
_cusp = _API("level_one_cusp_form", aggregate=True)
_Q, _B, _L = _q.ptr, _basis.ptr, _cusp.ptr
_eigen = _API("hecke_eigenforms", aggregate=True)
_HE = _eigen.ptr
_embeddings = _API("hecke_embeddings", aggregate=True)
_HEM = _embeddings.ptr
_q.optional("new", _Q, _M, _I32)
for _name in ("eisenstein", "theta_series"):
    _q.optional(_name, _Q, _U32, _Size)
for _name in ("discriminant", "j_invariant", "partitions"):
    _q.optional(_name, _Q, _Size)
for _name in ("q_product", "eta_quotient"):
    _q.optional(_name, _Q, _M, _Size)
for _name in ("first_exponent", "through"):
    _q.optional(_name, _I32, _Q)
_q.optional("coefficient", _R, _Q, _I32)
_q.optional("coefficients", _M, _Q)
_q.optional("truncate", _Q, _Q, _I32)
_q.optional("to_dirichlet_series", _S, _Q)
for _name in ("add", "sub", "mul"):
    _q.optional(_name, _Q, _Q, _Q)
_q.optional("scale", _Q, _Q, _R)
_q.optional("rankin_cohen", _Q, _Q, _Q, _U32, _U32, _U32)
_q.optional("theta", _Q, _Q)
_q.optional("serre_derivative", _Q, _Q, _U32)
_q.optional("twist", _Q, _Q, _H)
for _name in ("u_operator", "v_operator"):
    _q.optional(_name, _Q, _Q, _Size)
_q.optional("hecke", _Q, _Q, _U32, _Size)

_basis.optional("new", _B, _U32, _Size)
_basis.optional("weight", _U32, _B)
for _name in ("dimension", "through"):
    _basis.optional(_name, _Size, _B)
_basis.optional("form", _Q, _B, _Size)
_basis.optional("compose", _Q, _B, _M)
_basis.optional("decompose", _M, _B, _Q)
_basis.optional("hecke_matrix", _M, _B, _Size)
_basis.optional("cusp_form", _L, _B, _Q)
_basis.optional("cusp_dimension", _Size, _B)
_basis.optional("cusp_hecke_matrix", _M, _B, _Size)
_basis.optional("cusp_hecke_trace", _I, _B, _Size)
_basis.optional("cusp_hecke_traces", _S, _B, _Size)
_basis.optional("cusp_trace_form", _L, _B)
_basis.optional("cusp_hecke_product_trace", _I, _B, _Size, _Size)
_basis.optional("cusp_hecke_power_traces", _M, _B, _Size, _Size)
_basis.optional("cusp_eigenforms", _HE, _B)
_basis.optional("cusp_hecke_polynomial", _M, _B, _Size)
_basis.optional("cusp_euler_factor", _E, _B, _Size)

_cusp.optional("discriminant", _L)
_cusp.optional("weight", _U32, _L)
_cusp.optional("root_number", _CInt, _L)
_cusp.optional("q_expansion", _Q, _L, _Size)
_cusp.optional("coefficient", _R, _L, _Size)
_cusp.optional("hecke", _L, _L, _Size)
for _name in ("l", "completed_l"):
    _cusp.optional(_name, _F, _L, _U32, _U64, _CInt)
for _name in ("critical_values", "completed_critical_values"):
    _cusp.optional(_name, _FM, _L, _U64, _CInt)

_eigen.optional("weight", _U32, _HE)
for _name in ("dimension", "through"):
    _eigen.optional(_name, _Size, _HE)
for _name in ("polynomial", "denominator", "coordinate_numerators", "coefficient_numerators"):
    _eigen.optional(_name, _M, _HE)
_eigen.optional("coefficient_numerator", _M, _HE, _Size)
_eigen.optional("real_embeddings", _HEM, _HE, _U64)
_embeddings.optional("weight", _U32, _HEM)
for _name in ("dimension", "through"):
    _embeddings.optional(_name, _Size, _HEM)
_embeddings.optional("precision", _U64, _HEM)
_embeddings.optional("eigenvalue", _F, _HEM, _Size, _CInt)
_embeddings.optional("coefficient", _F, _HEM, _Size, _Size, _CInt)
_embeddings.optional("coefficient_interval", _V, _HEM, _Size, _Size)
_embeddings.optional("conjugates", _FM, _HEM, _Size, _CInt)


_eisenstein = _API("eisenstein_series", aggregate=True)
_ES = _eisenstein.ptr
_eisenstein.optional("new", _ES, _H, _H, _U32)
_eisenstein.optional("weight", _U32, _ES)
_eisenstein.optional("level", _U64, _ES)
_eisenstein.optional("is_quasimodular", _CInt, _ES)
_eisenstein.optional("first_character", _H, _ES)
_eisenstein.optional("second_character", _H, _ES)
_eisenstein.optional("constant_term", _R, _ES)
_eisenstein.optional("coefficient", _R, _ES, _Size)
_eisenstein.optional("coefficients", _S, _ES, _Size)
_eisenstein.optional("q_expansion", _Q, _ES, _Size)
_eisenstein.optional("euler_factor", _E, _ES, _Size)


class EisensteinSeries(_Object):
    """Eisenstein series E_k(first, second) normalized by a(1) = 1.

    The characters must be primitive and real with parity sum equal to
    k modulo two. Weights 1 through 512 are supported. At level one
    weight two gives the quasimodular series -E2/24.
    """

    __slots__ = ()
    _api = _eisenstein

    def __new__(cls, weight, first, second):
        return cls._call("new", _expect(first, DirichletCharacter),
                         _expect(second, DirichletCharacter), _integer(weight, 32))

    def __reduce__(self):
        return type(self), (self.weight, self.first_character, self.second_character)

    def __eq__(self, other):
        if not isinstance(other, EisensteinSeries):
            return NotImplemented
        return (self.weight == other.weight and self.first_character == other.first_character
                and self.second_character == other.second_character)

    @property
    def weight(self):
        return _checked(_eisenstein.require("weight")(self), 0)

    @property
    def level(self):
        return _checked(_eisenstein.require("level")(self), 0)

    @property
    def is_quasimodular(self):
        return bool(_checked(_eisenstein.require("is_quasimodular")(self), -1))

    @property
    def first_character(self):
        """Character evaluated at n/d in the divisor sum."""
        return self._call("first_character", self, result=DirichletCharacter)

    @property
    def second_character(self):
        """Character evaluated at d in the divisor sum."""
        return self._call("second_character", self, result=DirichletCharacter)

    def constant_term(self):
        """Exact rational constant at infinity, symmetric in weight one."""
        return self._call("constant_term", self, result=Rational)

    def coefficient(self, n):
        """One rational coefficient, including the constant at index zero."""
        return self._call("coefficient", self, _size(n), result=Rational)

    def coefficients(self, through):
        """DirichletSeries of positive-index coefficients through N <= 2**20."""
        return self._call("coefficients", self, _size(through), result=DirichletSeries)

    def q_expansion(self, through):
        """QExpansion including the constant term through N <= 65536."""
        return self._call("q_expansion", self, _size(through), result=QExpansion)

    def euler_factor(self, p):
        """Exact local factor at a prime, including primes dividing the level."""
        return self._call("euler_factor", self, _size(p), result=EulerFactor)


class QExpansion(_Object):
    """A finite Laurent expansion in q with exact rational coefficients.

    Index by the actual exponent, including negative powers. Lower powers
    than first_exponent are zero in arithmetic and higher terms are unknown.
    """

    __slots__ = ()
    _api = _q

    def __new__(cls, coefficients, first=0):
        return cls._call("new", Matrix([coefficients]), _integer(first, 32, signed=True))

    @classmethod
    def eisenstein(cls, weight, through):
        """Normalized E_k, including the quasimodular series E_2."""
        return cls._call("eisenstein", _integer(weight, 32), _size(through))

    @classmethod
    def discriminant(cls, through):
        """The weight-12 modular discriminant Delta."""
        return cls._call("discriminant", _size(through))

    @classmethod
    def j_invariant(cls, through):
        """The modular j-invariant, starting with q**(-1) + 744."""
        return cls._call("j_invariant", _size(through))

    @classmethod
    def partitions(cls, through):
        """Ordinary partition counts, including p(0) = 1."""
        return cls._call("partitions", _size(through))

    @classmethod
    def theta_series(cls, dimension, through):
        """Representation counts as ordered sums of signed integer squares."""
        return cls._call("theta_series", _integer(dimension, 32), _size(through))

    @classmethod
    def q_product(cls, pairs, through):
        """Multiply (1 - q**(d*m))**r for (d,r) in pairs and m >= 1."""
        return cls._call("q_product", Matrix(pairs), _size(through))

    @classmethod
    def eta_quotient(cls, pairs, through):
        """Include the leading exponent sum(d*r)/24, which must be integral."""
        return cls._call("eta_quotient", Matrix(pairs), _size(through))

    @property
    def first_exponent(self):
        return _checked(_q.first_exponent(self), -(1 << 31))

    @property
    def through(self):
        return _checked(_q.through(self), -(1 << 31))

    def coefficient(self, n):
        n = _index(n)
        if not -(1 << 31) <= n < (1 << 31):
            raise IndexError("exponent out of range")
        return Rational._own(_q.coefficient(self, n), IndexError)

    __getitem__ = coefficient

    def __len__(self):
        return self.through - self.first_exponent + 1

    def __iter__(self):
        for n in range(self.first_exponent, self.through + 1):
            yield Rational._own(_q.coefficient(self, n))

    def coefficients(self):
        return _row(_q.coefficients(self))

    def __reduce__(self):
        return type(self), (self.coefficients(), self.first_exponent)

    def __eq__(self, other):
        if not isinstance(other, QExpansion):
            return NotImplemented
        return self is other or (
            self.first_exponent == other.first_exponent and self.through == other.through and
            all(a == b for a, b in zip(self, other))
        )

    def truncate(self, through):
        return self._call("truncate", self, _integer(through, 32, signed=True))

    def to_dirichlet_series(self):
        """Extract the positive-index coefficients, which must be integral."""
        return self._call("to_dirichlet_series", self, result=DirichletSeries)

    def __add__(self, other):
        if not isinstance(other, QExpansion):
            return NotImplemented
        return self._call("add", self, other)

    def __sub__(self, other):
        if not isinstance(other, QExpansion):
            return NotImplemented
        return self._call("sub", self, other)

    def __neg__(self):
        return self.scale(-1)

    def __mul__(self, other):
        if isinstance(other, QExpansion):
            return self._call("mul", self, other)
        if isinstance(other, (Rational, Int, int, float)):
            return self.scale(other)
        return NotImplemented

    __rmul__ = __mul__

    def scale(self, scalar):
        return self._call("scale", self, Rational(scalar))

    def rankin_cohen(self, other, weight, rhs_weight, order):
        """Return the Rankin-Cohen bracket of the given weights and order."""
        return self._call("rankin_cohen", self, _expect(other, QExpansion),
                          _integer(weight, 32), _integer(rhs_weight, 32), _integer(order, 32))

    def theta(self):
        """Apply q d/dq."""
        return self._call("theta", self)

    def serre_derivative(self, weight):
        return self._call("serre_derivative", self, _integer(weight, 32))

    def twist(self, character):
        return self._call("twist", self, _expect(character, DirichletCharacter))

    def u_operator(self, m):
        return self._call("u_operator", self, _size(m))

    def v_operator(self, m):
        return self._call("v_operator", self, _size(m))

    def hecke(self, weight, m):
        """Apply the level-one Hecke operator T_m in the given weight."""
        return self._call("hecke", self, _integer(weight, 32), _size(m))


class ModularFormBasis(_Object):
    """An exact basis of level-one forms of fixed weight through q**through."""

    __slots__ = ()
    _api = _basis

    def __new__(cls, weight, through):
        return cls._call("new", _integer(weight, 32), _size(through))

    @property
    def weight(self):
        return _checked(_basis.weight(self), _U32(-1).value)

    @property
    def dimension(self):
        return _checked(_basis.dimension(self), _MAX_SIZE)

    @property
    def through(self):
        return _checked(_basis.through(self), _MAX_SIZE)

    def __reduce__(self):
        return type(self), (self.weight, self.through)

    def __len__(self):
        return self.dimension

    def form(self, index):
        return self._call("form", self, Matrix._index(index, self.dimension), result=QExpansion)

    __getitem__ = form

    def compose(self, coordinates):
        return self._call("compose", self, Matrix([coordinates]), result=QExpansion)

    def decompose(self, expansion):
        """Recover coordinates and check every supplied coefficient."""
        return _row(_basis.decompose(self, _expect(expansion, QExpansion)))

    def hecke_matrix(self, m):
        """Matrix of T_m with basis images in columns."""
        return self._call("hecke_matrix", self, _size(m), result=Matrix)

    @property
    def cusp_dimension(self):
        """Dimension of the subspace with zero constant coefficient."""
        return _checked(_basis.require("cusp_dimension")(self), _MAX_SIZE)

    def cusp_hecke_trace(self, m):
        """Trace of T_m on the cusp space, independent of stored Fourier precision."""
        return self._call("cusp_hecke_trace", self, _size(m), result=Int)

    def cusp_hecke_traces(self, through):
        """DirichletSeries of Tr(T_n) for n = 1 through the given bound, at most 65536."""
        return self._call("cusp_hecke_traces", self, _size(through), result=DirichletSeries)

    def cusp_trace_form(self):
        """Cusp form whose nth Fourier coefficient is the trace of T_n."""
        return self._call("cusp_trace_form", self, result=LevelOneCuspForm)

    def cusp_hecke_product_trace(self, m, n):
        """Trace of T_m T_n for independent indices 1 through 65536."""
        return self._call("cusp_hecke_product_trace", self, _size(m), _size(n), result=Int)

    def cusp_hecke_power_traces(self, m, through):
        """Traces of T_m**j for j from zero through the requested exponent."""
        return _integers(_basis.require("cusp_hecke_power_traces")(self, _size(m), _size(through)))

    def cusp_eigenforms(self):
        """All normalized eigenforms in a nonzero cusp space, including conjugates."""
        return self._call("cusp_eigenforms", self, result=HeckeEigenforms)

    def cusp_hecke_matrix(self, m):
        """Integral action of T_m on cusp forms, with basis images in columns."""
        return self._call("cusp_hecke_matrix", self, _size(m), result=Matrix)

    def cusp_hecke_polynomial(self, m):
        """Coefficients of det(X I - T_m) on cusp forms, constant term first."""
        return _integers(_basis.require("cusp_hecke_polynomial")(self, _size(m)))

    def cusp_euler_factor(self, p):
        """Product of the local factors of all normalized cusp eigenforms at p."""
        return self._call("cusp_euler_factor", self, _size(p), result=EulerFactor)

    def cusp_form(self, expansion):
        """Recover the basis combination with the supplied prefix and zero constant."""
        return self._call("cusp_form", self, _expect(expansion, QExpansion), result=LevelOneCuspForm)


class LevelOneCuspForm(_Object):
    """An exact rational combination of cusp forms of even weight k."""

    __slots__ = ()
    _api = _cusp

    def __new__(cls, weight, expansion):
        _expect(expansion, QExpansion)
        return ModularFormBasis(weight, expansion.through).cusp_form(expansion)

    @classmethod
    def discriminant(cls):
        return cls._call("discriminant")

    @property
    def weight(self):
        return _checked(_cusp.weight(self), _U32(-1).value)

    @property
    def root_number(self):
        """The sign (-1)**(k/2) in the functional equation."""
        return _checked(_cusp.root_number(self), 0)

    def __reduce__(self):
        return type(self), (self.weight, self.q_expansion(self.weight // 12))

    def hecke(self, m):
        """Apply T_m to this form, retaining its exact coordinates."""
        return self._call("hecke", self, _size(m))

    def q_expansion(self, through):
        """Generate an exact q-expansion, even beyond the original prefix."""
        return self._call("q_expansion", self, _size(through), result=QExpansion)

    def coefficient(self, n):
        """One exact Fourier coefficient, for n with prime divisors at most 65536."""
        return self._call("coefficient", self, _size(n), result=Rational)

    def l(self, s, precision=53, rounding=RoundingMode.NEAREST):
        """Return L(f,s) at a critical integer 1 <= s < k."""
        return self._call("l", self, _integer(s, 32), *_rounded(precision, rounding), result=Float)

    def completed_l(self, s, precision=53, rounding=RoundingMode.NEAREST):
        """Return Gamma(s) L(f,s) / (2 pi)**s."""
        return self._call("completed_l", self, _integer(s, 32),
                          *_rounded(precision, rounding), result=Float)

    def critical_values(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return L(f,1) through L(f,k-1), sharing one Mellin computation."""
        return self._call("critical_values", self, *_rounded(precision, rounding), result=FloatMatrix)[0]

    def completed_critical_values(self, precision=53, rounding=RoundingMode.NEAREST):
        """Return completed values at all critical integers, starting at 1."""
        return self._call("completed_critical_values", self,
                          *_rounded(precision, rounding), result=FloatMatrix)[0]

    def critical_periods(self):
        """Recover exact period ratios of a nonzero rational T_2 eigenform."""
        return CriticalPeriods(self)


class HeckeEigenforms(_Object):
    """Normalized eigenforms of a level-one cusp space.

    For a root a of the T_2 characteristic polynomial, the nth Fourier
    coefficient is N_n(a) / D(a). Get these polynomials in ascending
    degree order via coefficient_numerator(n) and denominator().
    """

    __slots__ = ()
    _api = _eigen

    def __new__(cls, weight, through):
        return ModularFormBasis(weight, through).cusp_eigenforms()

    def __reduce__(self):
        return type(self), (self.weight, self.through)

    @property
    def weight(self):
        return _checked(_eigen.require("weight")(self), _U32(-1).value)

    @property
    def dimension(self):
        """Number of normalized eigenforms, counting conjugates."""
        return _checked(_eigen.require("dimension")(self), _MAX_SIZE)

    @property
    def through(self):
        """Last precomputed Fourier exponent."""
        return _checked(_eigen.require("through")(self), _MAX_SIZE)

    def polynomial(self):
        """Monic characteristic polynomial of T_2 in ascending order."""
        return _integers(_eigen.require("polynomial")(self))

    def denominator(self):
        """Common denominator D, the derivative of polynomial()."""
        return _integers(_eigen.require("denominator")(self))

    def coordinate_numerators(self):
        """Integer matrix with a numerator row for each cusp basis vector."""
        return self._call("coordinate_numerators", self, result=Matrix)

    def coefficient_numerators(self):
        """Integer matrix with one row N_n for each n from zero through the table."""
        return self._call("coefficient_numerators", self, result=Matrix)

    def coefficient_numerator(self, n):
        """N_n as a tuple of dimension entries, including any trailing zeros.

        Also accepts indices beyond the table if every prime divisor is at most 65536.
        """
        return _integers(_eigen.require("coefficient_numerator")(self, _size(n)))

    def real_embeddings(self, precision=53):
        """Cache all T_2 roots for certified real coefficients at 1 through 4096 bits."""
        return self._call("real_embeddings", self, _precision(precision), result=HeckeEmbeddings)


class HeckeEmbeddings(_Object):
    """Real embeddings in increasing order of the exact T_2 eigenvalues.

    The plan owns a copy of the exact table. Embedding indices start at
    zero. Fourier indices past the table require prime divisors <= 65536.
    The root table supports dimensions through 42. Unresolved
    rounding after 4096 extra bits raises ValueError.
    """

    __slots__ = ()
    _api = _embeddings

    def __new__(cls, forms, precision=53):
        return _expect(forms, HeckeEigenforms).real_embeddings(precision)

    @staticmethod
    def _restore(weight, through, precision):
        return HeckeEigenforms(weight, through).real_embeddings(precision)

    def __reduce__(self):
        return self._restore, (self.weight, self.through, self.precision)

    @property
    def weight(self):
        return _checked(_embeddings.require("weight")(self), _U32(-1).value)

    @property
    def dimension(self):
        return _checked(_embeddings.require("dimension")(self), _MAX_SIZE)

    @property
    def through(self):
        """Last Fourier exponent in the precomputed table."""
        return _checked(_embeddings.require("through")(self), _MAX_SIZE)

    @property
    def precision(self):
        """Output precision in bits."""
        return _checked(_embeddings.require("precision")(self), 0)

    def eigenvalue(self, index, rounding=RoundingMode.NEAREST):
        """Correctly rounded T_2 eigenvalue for this embedding."""
        return self._call("eigenvalue", self, _size(index), _mode(rounding, RoundingMode), result=Float)

    def coefficient(self, index, n, rounding=RoundingMode.NEAREST):
        """Correctly rounded coefficient of q**n for this embedding."""
        return self._call("coefficient", self, _size(index), _size(n),
                          _mode(rounding, RoundingMode), result=Float)

    def coefficient_interval(self, index, n):
        """Tight outward interval at the plan precision."""
        return self._call("coefficient_interval", self, _size(index), _size(n), result=Interval)

    def conjugates(self, n, rounding=RoundingMode.NEAREST):
        """Coefficients of q**n for all embeddings in increasing T_2 order."""
        return self._call("conjugates", self, _size(n), _mode(rounding, RoundingMode),
                          result=FloatMatrix)[0]


_manin = _API("manin_relations", aggregate=True)
_periods = _API("critical_periods", aggregate=True)
_MR, _CP = _manin.ptr, _periods.ptr
_manin.optional("new", _MR, _U32)
_manin.optional("weight", _U32, _MR)
for _name in ("odd", "even", "odd_kernel", "even_kernel"):
    _manin.optional(_name, _M, _MR)

_cusp.optional("critical_periods", _CP, _L)
_periods.optional("weight", _U32, _CP)
_periods.optional("t2_eigenvalue", _I, _CP)
_periods.optional("ratio", _R, _CP, _U32)
for _name in ("quotient", "scaled_l_quotient"):
    _periods.optional(_name, _R, _CP, _U32, _U32)
for _name in ("ratios", "odd_polynomial", "even_polynomial"):
    _periods.optional(_name, _M, _CP)


class ManinRelations(_Object):
    """Integral equations for completed critical values at a fixed even weight."""

    __slots__ = ()
    _api = _manin

    def __new__(cls, weight):
        return cls._call("new", _integer(weight, 32))

    @property
    def weight(self):
        return _checked(_manin.weight(self), _U32(-1).value)

    def __reduce__(self):
        return type(self), (self.weight,)

    def odd(self):
        """Return the system for critical integers 1, 3, ..., k-1."""
        return self._call("odd", self, result=Matrix)

    def even(self):
        """Return the system for critical integers 2, 4, ..., k-2."""
        return self._call("even", self, result=Matrix)

    def odd_kernel(self):
        """Basis of the rational nullspace of odd(), one vector per row."""
        return self._call("odd_kernel", self, result=Matrix)

    def even_kernel(self):
        """Basis of the rational nullspace of even(), one vector per row."""
        return self._call("even_kernel", self, result=Matrix)


class CriticalPeriods(_Object):
    """Exact ratios and normalized polynomial parts of a rational T_2 eigenform."""

    __slots__ = ("_form",)
    _api = _periods

    def __new__(cls, form):
        result = cls._own(_cusp.require("critical_periods")(
            _expect(form, LevelOneCuspForm)), ValueError)
        # Store the defining form for lossless reconstruction on unpickling.
        object.__setattr__(result, "_form", form)
        return result

    def __reduce__(self):
        return type(self), (self._form,)

    @property
    def weight(self):
        return _checked(_periods.weight(self), _U32(-1).value)

    @property
    def t2_eigenvalue(self):
        return self._call("t2_eigenvalue", self, result=Int)

    def ratios(self):
        """Return ratio(s) for s = 1, ..., k-1."""
        return _row(_periods.ratios(self))

    def ratio(self, s):
        """Divide the completed value by the one at 1 (odd s) or 2 (even s)."""
        return self._call("ratio", self, _integer(s, 32), result=Rational)

    def quotient(self, s, t):
        """Return Lambda(f,s) / Lambda(f,t) for same-parity critical integers."""
        return self._call("quotient", self, _integer(s, 32), _integer(t, 32), result=Rational)

    def scaled_l_quotient(self, s, t):
        """Return L(f,s) / ((2 pi)**(s-t) L(f,t)) exactly."""
        return self._call("scaled_l_quotient", self,
                          _integer(s, 32), _integer(t, 32), result=Rational)

    def even_polynomial(self):
        """Even part divided by i Lambda(f,1), coefficients in ascending order."""
        return _row(_periods.even_polynomial(self))

    def odd_polynomial(self):
        """Odd part divided by Lambda(f,2), coefficients in ascending order."""
        return _row(_periods.odd_polynomial(self))


_hecke = _API("hecke_period_relations", aggregate=True)
_HP = _hecke.ptr
_hecke.optional("new", _HP, _U32)
_hecke.optional("weight", _U32, _HP)
_hecke.optional("dimension", _Size, _HP)
for _name in ("t2_matrix", "matrix"):
    _hecke.optional(_name, _M, _HP)
_hecke.optional("coefficients", _M, _HP, _U32)
_hecke.optional("reference_form", _L, _HP, _L, _U32)


class HeckePeriodRelations(_Object):
    """Exact completed period identities for level-one cusp forms of even weight 2 to 128."""

    __slots__ = ()
    _api = _hecke

    def __new__(cls, weight):
        return cls._call("new", _integer(weight, 32))

    def __reduce__(self):
        return type(self), (self.weight,)

    @property
    def weight(self):
        return _checked(_hecke.weight(self), _U32(-1).value)

    @property
    def dimension(self):
        """Dimension of the cusp space."""
        return _checked(_hecke.dimension(self), _MAX_SIZE)

    def t2_matrix(self):
        """Return the matrix of T_2 on the cusp space, with basis images in columns."""
        return self._call("t2_matrix", self, result=Matrix)

    def matrix(self):
        """Return all coefficient rows in order from 1 through weight - 1."""
        return self._call("matrix", self, result=Matrix)

    def coefficients(self, s):
        """Return rational coefficients in ascending powers of T_2 at critical s."""
        return _row(_hecke.require("coefficients")(self, _integer(s, 32)))

    def reference_form(self, form, s):
        """Return g with Lambda(g, 1 if s is odd else 2) equal to Lambda(form, s)."""
        return self._call("reference_form", self, _expect(form, LevelOneCuspForm),
                          _integer(s, 32), result=LevelOneCuspForm)


_sturm = _API("sturm_sequence", aggregate=True)
_Sturm = _sturm.ptr
_sturm.optional("new", _Sturm, _M)
for _name in ("real_root_count", "distinct_degree"):
    _sturm.optional(_name, _Size, _Sturm)
_sturm.optional("count_real_roots_in", _Size, _Sturm, _R, _R)
for _name in ("count_real_roots_at_most", "count_real_roots_greater_than"):
    _sturm.optional(_name, _Size, _Sturm, _R)
_sturm.optional("tarski_query", _I32, _Sturm, _M, _R, _R)
_sturm.optional("has_all_roots_in", _CInt, _Sturm, _R, _R)
_sturm.optional("squarefree_part", _M, _Sturm)
_sturm.optional("isolate_real_roots", _M, _Sturm)
_sturm.optional("isolate_real_root", _M, _Sturm, _Size)
_sturm.optional("real_roots", _FM, _Sturm, _U64, _CInt)
_sturm.optional("real_root", _F, _Sturm, _Size, _U64, _CInt)


class SturmSequence(_Object):
    """Cache exact root queries for up to 129 ascending rational coefficients.

    Indices start at zero and count each distinct real root once in
    increasing order. Large coefficient heights can raise ValueError.
    """

    __slots__ = ()
    _api = _sturm

    def __new__(cls, coefficients):
        return cls._call("new", cls._coefficient_row(coefficients))

    @staticmethod
    def _coefficient_row(coefficients):
        if isinstance(coefficients, (str, bytes)):
            raise TypeError("expected a sequence of coefficients")
        values = tuple(_islice(coefficients, 130))
        if len(values) > 129:
            raise ValueError("at most 129 coefficients are supported")
        return Matrix([values])

    @property
    def distinct_degree(self):
        """Number of distinct complex roots, including real roots."""
        return _checked(_sturm.require("distinct_degree")(self), _MAX_SIZE)

    @property
    def real_root_count(self):
        return _checked(_sturm.require("real_root_count")(self), _MAX_SIZE)

    def count_real_roots_in(self, lo, hi):
        """Count distinct real roots in (lo, hi]."""
        count = _sturm.require("count_real_roots_in")(self, Rational(lo), Rational(hi))
        return _checked(count, _MAX_SIZE)

    def count_real_roots_at_most(self, x):
        """Count distinct real roots less than or equal to x."""
        return _checked(_sturm.require("count_real_roots_at_most")(self, Rational(x)), _MAX_SIZE)

    def count_real_roots_greater_than(self, x):
        """Count distinct real roots strictly greater than x."""
        return _checked(_sturm.require("count_real_roots_greater_than")(self, Rational(x)), _MAX_SIZE)

    def tarski_query(self, q, lo, hi):
        """Sum sign(Q(r)) over distinct real roots r in (lo, hi].

        Supply q as up to 129 ascending rational coefficients. Excessive
        combined coefficient heights raise ValueError.
        """
        value = _sturm.require("tarski_query")(self, self._coefficient_row(q), Rational(lo), Rational(hi))
        return _checked(value, -(1 << 31))

    def has_all_roots_in(self, lo, hi):
        """Test whether every root is real and lies in [lo, hi]."""
        value = _sturm.require("has_all_roots_in")(self, Rational(lo), Rational(hi))
        return bool(_checked(value, -1))

    def squarefree_part(self):
        """Coefficients of the monic squarefree part, or () for zero."""
        return _row(_sturm.require("squarefree_part")(self))

    def isolate_real_roots(self):
        """One half-open (lo, hi] isolating interval per distinct root."""
        return tuple(self._call("isolate_real_roots", self, result=Matrix))

    def _root_index(self, index):
        index = _index(index)
        if not 0 <= index < self.real_root_count:
            raise IndexError("real root index out of range")
        return index

    def isolate_real_root(self, index):
        """Isolate just the distinct root at a zero-based index."""
        return _row(_sturm.require("isolate_real_root")(self, self._root_index(index)))

    def real_roots(self, precision=53, rounding=RoundingMode.NEAREST):
        """Round each distinct real root to 1 through 4096 bits."""
        return self._call("real_roots", self, *_rounded(precision, rounding), result=FloatMatrix)[0]

    def real_root(self, index, precision=53, rounding=RoundingMode.NEAREST):
        """Round just the root at a zero-based index."""
        return self._call("real_root", self, self._root_index(index),
                          *_rounded(precision, rounding), result=Float)


_wd = _API("weil_deligne", aggregate=True)
_WD = _wd.ptr
_ch.optional("weil_deligne", _WD, _H, _Size)
_k.optional("weil_deligne", _WD, _K, _Size)
_factor.optional("scaled_tensor_dual", _E, _E, _E, _I)
_wd.optional("block", _WD, _E, _H, _Size, _Size)
_wd.optional("special", _WD, _E, _Size, _Size)
_wd.optional("multiplicative", _WD, _Size, _CInt)
for _name in ("prime", "residue_degree", "dimension", "kernel_dimension", "monodromy_rank",
              "inertia_invariants_dimension", "local_degree", "swan_conductor",
              "conductor_exponent", "block_count"):
    _wd.optional(_name, _Size, _WD)
_wd.optional("residue_cardinality", _I, _WD)
for _name, _ret in (("kernel", _E), ("length", _Size), ("inertia", _H), ("inertia_exponent", _Size)):
    _wd.optional("block_" + _name, _ret, _WD, _Size)
for _name in ("euler_factor", "kernel_factor", "frobenius_factor"):
    _wd.optional(_name, _E, _WD)
_wd.optional("determinant", _WD, _WD)
for _name in ("base_change", "symmetric_power", "exterior_power"):
    _wd.optional(_name, _WD, _WD, _Size)
_wd.optional("twist", _WD, _WD, _H)
for _name in ("direct_sum", "tensor"):
    _wd.optional(_name, _WD, _WD, _WD)
_wd.optional("tensor_euler_factor", _E, _WD, _WD)
_wd.optional("tensor_conductor_exponent", _Size, _WD, _WD)
for _name in ("scaled_dual", "scaled_adjoint"):
    _wd.optional(_name, _WD, _WD, _I)
_wd.optional("scaled_tensor_dual", _WD, _WD, _WD, _I)


WeilDeligneBlock = _namedtuple("WeilDeligneBlock", "kernel length inertia inertia_exponent")


class WeilDeligne(_Object):
    """Integral local parameter with monodromy and scalar characters on local units.

    Each parameter a of the kernel contributes a string a, qa, ..., q^(length-1)a.
    Equality compares the ordered blocks and the residue field.
    """

    __slots__ = ()
    _api = _wd

    def __new__(cls, prime, kernel, length=1, inertia=None):
        _expect(kernel, EulerFactor)
        if inertia is None:
            return cls._call("special", kernel, _size(prime), _size(length))
        return cls._call("block", kernel, _expect(inertia, DirichletCharacter),
                         _size(prime), _size(length))

    @classmethod
    def multiplicative(cls, prime, split=True):
        """Length-two string with kernel parameter +1 or -1."""
        return cls._call("multiplicative", _size(prime), int(_expect(split, bool)))

    def __eq__(self, other):
        if not isinstance(other, WeilDeligne):
            return NotImplemented
        return (self is other or (self.prime == other.prime and
                                  self.residue_degree == other.residue_degree and
                                  self.blocks == other.blocks))

    @property
    def prime(self):
        return _checked(_wd.prime(self), _MAX_SIZE)

    @property
    def residue_degree(self):
        return _checked(_wd.residue_degree(self), _MAX_SIZE)

    @property
    def dimension(self):
        return _checked(_wd.dimension(self), _MAX_SIZE)

    @property
    def kernel_dimension(self):
        return _checked(_wd.kernel_dimension(self), _MAX_SIZE)

    @property
    def monodromy_rank(self):
        return _checked(_wd.monodromy_rank(self), _MAX_SIZE)

    @property
    def inertia_invariants_dimension(self):
        return _checked(_wd.inertia_invariants_dimension(self), _MAX_SIZE)

    @property
    def local_degree(self):
        return _checked(_wd.local_degree(self), _MAX_SIZE)

    @property
    def swan_conductor(self):
        return _checked(_wd.swan_conductor(self), _MAX_SIZE)

    @property
    def conductor_exponent(self):
        return _checked(_wd.conductor_exponent(self), _MAX_SIZE)

    @property
    def residue_cardinality(self):
        """Prime raised to the residue degree."""
        return self._call("residue_cardinality", self, result=Int)

    @property
    def blocks(self):
        """Independent copies of the monodromy strings, grouped by kernel."""
        return tuple(WeilDeligneBlock(
            self._call("block_kernel", self, i, result=EulerFactor),
            _checked(_wd.block_length(self, i), _MAX_SIZE),
            self._call("block_inertia", self, i, result=DirichletCharacter),
            _checked(_wd.block_inertia_exponent(self, i), _MAX_SIZE),
        ) for i in range(_checked(_wd.block_count(self), _MAX_SIZE)))

    def euler_factor(self):
        """Frobenius on the inertia-invariant part of the kernel."""
        return self._call("euler_factor", self, result=EulerFactor)

    def kernel_factor(self):
        """Frobenius on the full kernel before taking invariants."""
        return self._call("kernel_factor", self, result=EulerFactor)

    def frobenius_factor(self):
        """Frobenius on all levels of all strings."""
        return self._call("frobenius_factor", self, result=EulerFactor)

    def determinant(self):
        return self._call("determinant", self)

    def base_change(self, degree):
        """Restrict to an unramified extension of the given degree."""
        return self._call("base_change", self, _size(degree))

    def symmetric_power(self, k):
        return self._call("symmetric_power", self, _size(k))

    def exterior_power(self, k):
        return self._call("exterior_power", self, _size(k))

    def twist(self, character):
        return self._call("twist", self, _expect(character, DirichletCharacter))

    def direct_sum(self, other):
        return self._call("direct_sum", self, _expect(other, WeilDeligne))

    def tensor(self, other):
        return self._call("tensor", self, _expect(other, WeilDeligne))

    def tensor_euler_factor(self, other):
        """Compute the tensor factor directly, skipping ramified summands."""
        return self._call("tensor_euler_factor", self, _expect(other, WeilDeligne), result=EulerFactor)

    def tensor_conductor_exponent(self, other):
        """Conductor exponent without constructing the tensor product."""
        return _checked(_wd.tensor_conductor_exponent(self, _expect(other, WeilDeligne)), _MAX_SIZE)

    def scaled_dual(self, scale):
        return self._call("scaled_dual", self, Int(scale))

    def scaled_tensor_dual(self, other, scale):
        return self._call("scaled_tensor_dual", self, _expect(other, WeilDeligne), Int(scale))

    def scaled_adjoint(self, scale):
        return self._call("scaled_adjoint", self, Int(scale))


_zt = _API("zero_table", aggregate=True)
_zeta_tables = _API("zeta_zero_table", aggregate=True)
_wc = _API("weil_comparison", aggregate=True)
_boxes = _API("complex_interval_list", aggregate=True)
_ZT, _WC = _zt.ptr, _wc.ptr
_zeta_tables.optional("isolate", _ZT, _V, _F, _Size)
_zeta_tables.optional("from_brackets", _ZT, _ct.POINTER(_V), _Size)
_ch.optional("zero_table_isolate", _ZT, _H, _V, _F, _Size)
_ch.optional("zero_table_from_brackets", _ZT, _H, _ct.POINTER(_V), _Size)
_zt.optional("len", _Size, _ZT)
_zt.optional("precision", _U64, _ZT)
_zt.optional("get", _V, _ZT, _Size)
_zt.optional("merged", _ZT, _ZT, _ZT)
_zt.optional("complete_through", _F, _ZT)
_zt.optional("certified_through", _ZT, _ZT, _F, _Size)
_zt.optional("remaining_reciprocal_mass", _V, _ZT)
_zt.optional("exponential_sum", _box.ptr, _ZT, _F)
_zt.optional("landau_sum", _box.ptr, _ZT, _F, _U64)
_zt.optional("landau_coefficients", _boxes.ptr, _ZT, _F, _Size, _Size)
_zt.optional("compare", _WC, _ZT, _U32, _U32, _Size)
_comparisons = _API("weil_comparison_list", aggregate=True)
_zt.optional("compare_powers", _comparisons.ptr, _ZT, _U32, _U32, _U32, _Size)
_comparisons.optional("len", _Size, _comparisons.ptr)
_comparisons.optional("get", _WC, _comparisons.ptr, _Size)
_boxes.optional("len", _Size, _boxes.ptr)
_boxes.optional("get", _box.ptr, _boxes.ptr, _Size)
for _name in ("poles", "archimedean"):
    _wc.optional(_name, _V, _WC)
for _name in ("prime_tail", "zero_tail"):
    _wc.optional(_name, _F, _WC)
for _name in ("primes", "zeros", "arithmetic", "spectral", "intersection"):
    _wc.optional(_name, _box.ptr, _WC)


_mg_plan = _API("mangoldt_plan", aggregate=True)
_mg = _API("mangoldt_recovery", aggregate=True)
_mc = _API("mangoldt_coefficient", aggregate=True)
_mc.optional("new", _mc.ptr, _U64)
_ch.optional("von_mangoldt", _mc.ptr, _H, _U64)
_mg_plan.optional("resolve", _mc.ptr, _mg_plan.ptr, _U64)
_mg.optional("identify", _I32, _mg.ptr, _ct.POINTER(_mc.ptr))
_mc.optional("index", _U64, _mc.ptr)
_mc.optional("prime", _U64, _mc.ptr)
_mc.optional("power", _U32, _mc.ptr)
_mc.optional("is_spectral", _I32, _mc.ptr)
_mc.optional("exponent", _Size, _mc.ptr)
_mc.optional("order", _Size, _mc.ptr)
_mc.optional("enclosure", _box.ptr, _mc.ptr, _U64)
_zt.optional("mangoldt_plan", _mg_plan.ptr, _ZT)
_mg_plan.optional("suggested_order", _U32, _mg_plan.ptr, _U64)
_mg_plan.optional("zero_tail_bound", _F, _mg_plan.ptr, _U64, _U32)
_mg_plan.optional("recover", _mg.ptr, _mg_plan.ptr, _U64, _U32)
_mg.optional("index", _U64, _mg.ptr)
_mg.optional("certifies_zero", _I32, _mg.ptr)
_mg.optional("prime_power_coefficient", _box.ptr, _mg.ptr, _U64)
_mg.optional("identify_prime_power", _I32, _mg.ptr, _U64, _ct.POINTER(_Size), _ct.POINTER(_Size))
for _name in ("pole", "trivial_zeros"):
    _mg.optional(_name, _V, _mg.ptr)
for _name in ("zeros", "value"):
    _mg.optional(_name, _box.ptr, _mg.ptr)
_mg.optional("zero_tail", _F, _mg.ptr)


class ZeroTable(_Object):
    """Immutable simple-zero brackets for zeta or a primitive character.

    Use isolate or from_brackets. Zeta uses positive heights. With a
    character, pass signed heights and include both signs for a symmetric
    cutoff. Brackets are independent of the lifetimes of the original inputs.
    """

    __slots__ = ()
    _api = _zt

    def __new__(cls):
        raise TypeError("use ZeroTable.isolate or ZeroTable.from_brackets")

    @classmethod
    def _construct(cls, name, character, *args):
        if character is None:
            ptr = _zeta_tables.require(name)(*args)
        else:
            _expect(character, DirichletCharacter)
            ptr = _ch.require("zero_table_" + name)(character, *args)
        return cls._own(ptr, ValueError)

    @classmethod
    def isolate(cls, window, tolerance, budget=1024, *, character=None):
        """Isolate all critical-line zeros in an Interval."""
        _expect(window, Interval)
        if not isinstance(tolerance, Float):
            tolerance = Float(tolerance, window.precision, RoundingMode.TOWARD_NEGATIVE)
        return cls._construct("isolate", character, window, tolerance, _size(budget))

    @classmethod
    def from_brackets(cls, brackets, *, character=None):
        """Verify a nonempty sequence of disjoint brackets in increasing order."""
        limit = 131072 if character is None else 524288
        owners = tuple(_expect(x, Interval) for x in _islice(brackets, limit + 1))
        if not 1 <= len(owners) <= limit:
            raise ValueError(f"expected between 1 and {limit} brackets")
        ptrs = (_V * len(owners))(*(x._as_parameter_ for x in owners))
        return cls._construct("from_brackets", character, ptrs, len(owners))

    def __len__(self):
        return _checked(_zt.len(self), _MAX_SIZE)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[j] for j in range(*index.indices(len(self))))
        index = _index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("zero table index out of range")
        return self._call("get", self, index, result=Interval)

    @property
    def precision(self):
        return _checked(_zt.precision(self), 0)

    def _real(self, x):
        return x if isinstance(x, Float) else Float(x, self.precision)

    @property
    def complete_through(self):
        """Highest certified cutoff or None if there is no certificate."""
        ptr = _zt.require("complete_through")(self)
        return Float._own(ptr) if ptr else None

    def merged(self, other):
        """Combine disjoint tables for the same function, keeping the higher cutoff."""
        return self._call("merged", self, _expect(other, ZeroTable))

    def certified_through(self, height, budget=1024):
        """Return a certified copy or raise ValueError if the count fails to match."""
        return self._call("certified_through", self, self._real(height), _size(budget))

    def remaining_reciprocal_mass(self):
        """Return an interval for the omitted mass used to bound the spectral tail."""
        return self._call("remaining_reciprocal_mass", self, result=Interval)

    def exponential_sum(self, x):
        """Enclose the sum of exp(i gamma x) over all stored ordinates."""
        return self._call("exponential_sum", self, self._real(x), result=_Enclosure).intervals()

    def landau_sum(self, m, height):
        """Enclose the finite Landau sum at m, without an asymptotic error bound."""
        return self._call("landau_sum", self, self._real(height), _integer(m, 64),
                          result=_Enclosure).intervals()

    def landau_coefficients(self, prime, through, height):
        """Finite prime-power estimates divided by log(prime), real for zeta."""
        boxes = _zt.require("landau_coefficients")(self, self._real(height),
                                                   _size(prime), _size(through))
        if not boxes:
            raise ValueError("failed to compute Landau coefficients")
        try:
            return tuple(_Enclosure._own(_boxes.get(boxes, i)).intervals()
                         for i in range(_checked(_boxes.len(boxes), _MAX_SIZE)))
        finally:
            _boxes.free(boxes)

    def mangoldt_plan(self):
        """Cache the spectral data for repeated single-coefficient recovery."""
        return self._call("mangoldt_plan", self, result=MangoldtPlan)

    def compare_powers(self, sigma, first, last, through):
        """Compare both sides for every power from first through last inclusive."""
        row = _zt.require("compare_powers")(self, _integer(sigma, 32), _integer(first, 32),
                                            _integer(last, 32), _size(through))
        if not row:
            raise ValueError("failed to compare consecutive powers")
        try:
            return tuple(WeilComparison._own(_comparisons.get(row, i))
                         for i in range(_checked(_comparisons.len(row), _MAX_SIZE)))
        finally:
            _comparisons.free(row)

    def compare(self, sigma, power, through):
        """Compare the smoothed prime sum through an integer cutoff with the zero sum."""
        return self._call("compare", self, _integer(sigma, 32), _integer(power, 32),
                          _size(through), result=WeilComparison)


class WeilComparison(_Object):
    """Terms of a smoothed explicit formula, as returned by ZeroTable.compare."""

    __slots__ = ()
    _api = _wc

    def __new__(cls):
        raise TypeError("use ZeroTable.compare")

    @property
    def poles(self):
        return self._call("poles", self, result=Interval)

    @property
    def archimedean(self):
        return self._call("archimedean", self, result=Interval)

    @property
    def prime_tail(self):
        return self._call("prime_tail", self, result=Float)

    @property
    def zero_tail(self):
        return self._call("zero_tail", self, result=Float)

    @property
    def primes(self):
        return self._call("primes", self, result=_Enclosure).intervals()

    @property
    def zeros(self):
        return self._call("zeros", self, result=_Enclosure).intervals()

    def arithmetic(self):
        """Enclose the infinite sum using the prime-power remainder."""
        return self._call("arithmetic", self, result=_Enclosure).intervals()

    def spectral(self):
        """Enclose the infinite sum using the bound for all missing zeros."""
        return self._call("spectral", self, result=_Enclosure).intervals()

    def intersection(self):
        """Intersect both enclosures component by component."""
        return self._call("intersection", self, result=_Enclosure).intervals()


RootOfUnity = _namedtuple("RootOfUnity", "exponent order")
RootOfUnity.__doc__ = "Exact phase exp(2 pi i exponent/order)."


def von_mangoldt(m):
    """Exact von Mangoldt coefficient at a positive 64-bit index."""
    return MangoldtCoefficient._call("new", _integer(m, 64))


class MangoldtCoefficient(_Object):
    """A root of unity times log(prime), or zero."""

    __slots__ = ()
    _api = _mc

    def __new__(cls):
        raise TypeError("use von_mangoldt, MangoldtPlan.resolve or MangoldtRecovery.identify")

    @property
    def index(self):
        return _checked(_mc.require("index")(self), 0)

    @property
    def prime(self):
        """Base prime, or None when the coefficient is zero."""
        return _mc.require("prime")(self) or None

    @property
    def power(self):
        """Exponent of the base prime, or zero for a vanishing coefficient."""
        return _mc.require("power")(self)

    @property
    def phase(self):
        """A RootOfUnity for a nonzero coefficient, otherwise 0."""
        order = _checked(_mc.require("order")(self), _MAX_SIZE)
        if not order:
            return 0
        return RootOfUnity(_checked(_mc.require("exponent")(self), _MAX_SIZE), order)

    @property
    def source(self):
        """Whether the coefficient came from zeros or direct arithmetic."""
        return "spectral" if _checked(_mc.require("is_spectral")(self), -1) else "arithmetic"

    def enclosure(self, precision=128):
        """Outward-rounded complex enclosure at 1 through 8160 bits."""
        return self._call("enclosure", self, _precision(precision), result=_Enclosure).intervals()


class MangoldtPlan(_Object):
    """Spectral data for recovering individual von Mangoldt coefficients."""

    __slots__ = ()
    _api = _mg_plan

    def __new__(cls):
        raise TypeError("use ZeroTable.mangoldt_plan")

    def resolve(self, m):
        """Use spectral identification with a direct arithmetic fallback."""
        return self._call("resolve", self, _integer(m, 64), result=MangoldtCoefficient)

    def suggested_order(self, m):
        """Choose an even spline order based on m and the certified height."""
        return _checked(_mg_plan.require("suggested_order")(self, _integer(m, 64)), 0)

    def zero_tail_bound(self, m, order=None):
        """Bound missing zeros without summing over stored ordinates."""
        if order is None:
            order = self.suggested_order(m)
        return self._call("zero_tail_bound", self, _integer(m, 64), _integer(order, 32),
                          result=Float)

    def recover(self, m, order=None):
        """Enclose chi(m) Lambda(m) with a spline of even order from 2 to 256."""
        if order is None:
            order = self.suggested_order(m)
        return self._call("recover", self, _integer(m, 64), _integer(order, 32),
                          result=MangoldtRecovery)


class MangoldtRecovery(_Object):
    """Terms of an explicit formula that isolates a single coefficient."""

    __slots__ = ()
    _api = _mg

    def __new__(cls):
        raise TypeError("use MangoldtPlan.recover")

    @property
    def index(self):
        return _checked(_mg.require("index")(self), 0)

    @property
    def pole(self):
        return self._call("pole", self, result=Interval)

    @property
    def trivial_zeros(self):
        return self._call("trivial_zeros", self, result=Interval)

    @property
    def zeros(self):
        return self._call("zeros", self, result=_Enclosure).intervals()

    @property
    def zero_tail(self):
        return self._call("zero_tail", self, result=Float)

    @property
    def value(self):
        """Enclosure of the coefficient, including the truncation error."""
        return self._call("value", self, result=_Enclosure).intervals()

    def certifies_zero(self):
        """True for a proven zero. False leaves the question open."""
        return bool(_checked(_mg.require("certifies_zero")(self), -1))

    def prime_power_coefficient(self, prime):
        """Divide both components by log(prime) at a power of the given prime."""
        return self._call("prime_power_coefficient", self, _integer(prime, 64),
                          result=_Enclosure).intervals()

    def identify(self):
        """Identify the full coefficient from the enclosure, or return None."""
        out = _mc.ptr()
        status = _checked(_mg.require("identify")(self, _ct.byref(out)), -1)
        return MangoldtCoefficient._own(out) if status else None

    def identify_prime_power(self, prime):
        """Return a RootOfUnity, 0 for a proven zero or None if inconclusive."""
        exponent, order = _Size(), _Size()
        status = _mg.require("identify_prime_power")(self, _integer(prime, 64),
                                                     _ct.byref(exponent), _ct.byref(order))
        if _checked(status, -1) == 2:
            return RootOfUnity(exponent.value, order.value)
        return 0 if status else None


# This adapter shares the aggregate and Euler factor types defined above.
from ._inertia import InertiaGroup, MatrixWeilDeligne, RamificationPiece

_ch.optional("matrix_weil_deligne", MatrixWeilDeligne._api.ptr, _H, _Size)
_k.optional("matrix_weil_deligne", MatrixWeilDeligne._api.ptr, _K, _Size)
