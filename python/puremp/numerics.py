"""Synchronous scalar quadrature and initial value problems."""

import ctypes as _ct
from collections import namedtuple

from . import Float, _bind, _CInt, _F, _integer, _precision, _Raw, _Size, _U64

Estimate = namedtuple("Estimate", "value error evaluations")
Estimate.__doc__ = "Computed Float, estimated absolute error and callback evaluation count."

_Callback = _ct.CFUNCTYPE(_Raw, _F, _F, _Raw)
_clone = _bind("float_clone", _F, _F)
_solve = _bind("solve_scalar", _Raw, _CInt, _Callback, _Callback, _Raw, _F, _F, _F,
               _U64, _F, _Size)
_value = _bind("estimate_value", _F, _Raw)
_error = _bind("estimate_error", _F, _Raw)
_evaluations = _bind("estimate_evaluations", _Size, _Raw)
_free = _bind("estimate_free", None, _Raw)


def _run(method, f, jacobian, a, b, initial, precision, tolerance, max_evaluations):
    p = _precision(precision)
    budget = _integer(max_evaluations, _ct.sizeof(_Size) * 8)
    if not budget:
        raise ValueError("max_evaluations must be positive")
    failure = []

    def callback(function):
        if not callable(function):
            raise TypeError("expected a callable")

        @_Callback
        def call(t, y, _):
            # ctypes callbacks cannot unwind the Rust stack. Pass a null
            # handle on failure and re-raise once the native call returns.
            try:
                x = Float._own(_clone(t))
                result = function(x, Float._own(_clone(y))) if y else function(x)
                if not isinstance(result, Float):
                    result = Float(result, x.precision)
                return _clone(result).value
            except BaseException as exc:
                failure.append(exc)
                return None
        return call

    def number(value):
        return value if isinstance(value, Float) else Float(value, p)

    jac = callback(jacobian) if method in (2, 3) else _Callback()
    state = number(initial) if method else None
    result = _solve(method, callback(f), jac, None, number(a), number(b),
                    state, p, number(tolerance), budget)
    try:
        if failure:
            raise failure[0]
        if not result:
            raise ArithmeticError("invalid numerical input or solver failed to reach tolerance")
        return Estimate(Float._own(_value(result)), Float._own(_error(result)),
                        _evaluations(result))
    finally:
        _free(result)


def integrate(f, a, b, *, tolerance, precision=53, max_evaluations=10000):
    """Approximate the integral of f(x) from a to b with absolute tolerance."""
    return _run(0, f, None, a, b, None, precision, tolerance, max_evaluations)


def solve_ivp(f, a, b, initial, *, tolerance, precision=53, method="dopri5",
              jacobian=None, max_evaluations=10000):
    """Estimate y(b) for y' = f(t, y) with y(a) = initial.

    The implicit sdirk2 and bdf2 methods require jacobian(t, y) = df/dy.
    The explicit dopri5 method uses only f.
    """
    choice = {"dopri5": 1, "sdirk2": 2, "bdf2": 3}.get(method)
    if choice is None:
        raise ValueError("expected dopri5, sdirk2 or bdf2")
    if choice == 1 and jacobian is not None:
        raise ValueError("dopri5 does not take a Jacobian")
    return _run(choice, f, jacobian, a, b, initial, precision, tolerance, max_evaluations)
