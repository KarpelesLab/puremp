"""Exact Dirichlet data and certified L-functions."""

import ctypes as _ct
from itertools import islice as _islice
from operator import index as _index

from . import (
    Complex, Float, Int, Matrix, Rational, RoundingMode,
    _API, _C, _CInt, _F, _Handle, _I64, _M, _R, _Size, _U64,
    _integer, _mode, _precision, _size,
)

__all__ = ["DirichletCharacter"]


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


class _Object(_Handle):
    """Immutable aggregate with optional bindings on earlier libraries."""

    __slots__ = ()

    @classmethod
    def _call(cls, name, *args, result=None, error=ValueError):
        ptr = cls._api.require(name)(*args)
        return (result or cls)._own(ptr, error)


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
_ch.optional("induce", _H, _H, _Size)
_ch.optional("pow", _H, _H, _U64)
_ch.optional("mul", _H, _H, _H)
_ch.optional("l_at_nonpositive", _R, _H, _U64)
_ch.optional("l_at_nonpositive_coefficients", _M, _H, _U64)
_ch.optional("jacobi_sum_coefficients", _M, _H, _H)
_ch.optional("value", _C, _H, _Size, _U64, _CInt)
for _name in ("l", "l_derivative"):
    _ch.optional(_name, _F, _H, _F, _U64, _CInt)
    _ch.optional("complex_" + _name, _C, _H, _C, _U64, _CInt)
_ch.optional("completed_l", _C, _H, _C, _U64, _CInt)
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

    def _evaluate(self, name, s, precision, rounding):
        if precision is None:
            precision = s.precision if isinstance(s, (Float, Complex)) else 53
        args = _rounded(precision, rounding)
        if isinstance(s, complex):
            s = Complex(s)
        if not isinstance(s, Complex):
            s = Float._coerce(s)
            if s is NotImplemented:
                raise TypeError("expected a real or complex number")
        if name == "completed_l":
            result, s = Complex, Complex(s)
        elif isinstance(s, Complex) or not self.is_real:
            result, s, name = Complex, Complex(s), "complex_" + name
        else:
            result = Float
        return self._call(name, self, s, *args, result=result)

    def l(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return L(s,chi), as a Float when both arguments are real."""
        return self._evaluate("l", s, precision, rounding)

    def l_derivative(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return the derivative with respect to s."""
        return self._evaluate("l_derivative", s, precision, rounding)

    def completed_l(self, s, precision=None, rounding=RoundingMode.NEAREST):
        """Return completed L(s,chi) as a Complex value."""
        return self._evaluate("completed_l", s, precision, rounding)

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
