"""Synchronous quadrature and scalar and vector initial value problems."""

import ctypes as _ct
from collections import namedtuple

from . import Float, FloatMatrix, _bind, _CInt, _F, _FM, _integer, _precision, _Raw, _Size, _U64

Estimate = namedtuple("Estimate", "value error evaluations")
Estimate.__doc__ = "Computed value, estimated absolute error and callback evaluation count."

_Callback = _ct.CFUNCTYPE(_Raw, _F, _F, _Raw)
_clone = _bind("float_clone", _F, _F)
_solve = _bind("solve_scalar", _Raw, _CInt, _Callback, _Callback, _Raw, _F, _F, _F,
               _U64, _F, _Size)
_value = _bind("estimate_value", _F, _Raw)
_error = _bind("estimate_error", _F, _Raw)
_evaluations = _bind("estimate_evaluations", _Size, _Raw)
_free = _bind("estimate_free", None, _Raw)

_SystemCallback = _ct.CFUNCTYPE(_Raw, _F, _FM, _Raw)
_matrix_clone = _bind("fmatrix_clone", _FM, _FM)
_solve_system = _bind("solve_system", _Raw, _CInt, _SystemCallback, _SystemCallback, _Raw,
                      _F, _F, _FM, _U64, _F, _Size)
_system_value = _bind("system_estimate_value", _FM, _Raw)
_system_error = _bind("system_estimate_error", _F, _Raw)
_system_evaluations = _bind("system_estimate_evaluations", _Size, _Raw)
_system_free = _bind("system_estimate_free", None, _Raw)


def _column(values, bits):
    if isinstance(values, FloatMatrix):
        return values
    return FloatMatrix(([x if isinstance(x, Float) else Float(x, bits)] for x in values))


def _vector(matrix):
    return tuple(matrix[i, 0] for i in range(matrix.rows))


def _run(method, f, jacobian, a, b, initial, precision, tolerance, max_evaluations, *, system=False):
    signature = _SystemCallback if system else _Callback
    solve = _solve_system if system else _solve
    free = _system_free if system else _free
    p = _precision(precision)
    budget = _integer(max_evaluations, _ct.sizeof(_Size) * 8)
    if not budget:
        raise ValueError("max_evaluations must be positive")
    failure = []

    def callback(function, *, matrix=False):
        if not callable(function):
            raise TypeError("expected a callable")

        @signature
        def call(t, y, _):
            # ctypes callbacks cannot unwind the Rust stack. Pass a null
            # handle on failure and re-raise once the native call returns.
            try:
                x = Float._own(_clone(t))
                if system:
                    args = _vector(FloatMatrix._own(_matrix_clone(y)))
                    result = function(x, args)
                    if matrix:
                        if not isinstance(result, FloatMatrix):
                            result = FloatMatrix(result, precision=x.precision)
                    else:
                        result = _column(result, x.precision)
                    return _matrix_clone(result).value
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

    jac = callback(jacobian, matrix=True) if method in (2, 3) else signature()
    state = _column(initial, p) if system else (number(initial) if method else None)
    result = solve(method, callback(f), jac, None, number(a), number(b),
                   state, p, number(tolerance), budget)
    try:
        if failure:
            raise failure[0]
        if not result:
            raise ArithmeticError("invalid numerical input or solver failed to reach tolerance")
        if system:
            return Estimate(_vector(FloatMatrix._own(_system_value(result))),
                            Float._own(_system_error(result)), _system_evaluations(result))
        return Estimate(Float._own(_value(result)), Float._own(_error(result)),
                        _evaluations(result))
    finally:
        free(result)


def integrate(f, a, b, *, tolerance, precision=53, max_evaluations=10000):
    """Approximate the integral of f(x) from a to b with absolute tolerance."""
    return _run(0, f, None, a, b, None, precision, tolerance, max_evaluations)


def solve_ivp(f, a, b, initial, *, tolerance, precision=53, method="dopri5",
              jacobian=None, max_evaluations=10000):
    """Estimate y(b) for y' = f(t, y) with y(a) = initial.

    The implicit sdirk2 and bdf2 methods require jacobian(t, y) = df/dy.
    The explicit dopri5 method uses only f.
    """
    return _run(_method(method, jacobian), f, jacobian, a, b, initial, precision, tolerance,
                max_evaluations)


def solve_system(f, a, b, initial, *, tolerance, precision=53, method="dopri5",
                 jacobian=None, max_evaluations=10000):
    """Estimate a vector y(b) from y' = f(t, y) and a nonempty initial state.

    State arguments and the result are tuples of Float. Return one derivative
    per component. Implicit methods require a square Jacobian in row order.
    """
    return _run(_method(method, jacobian), f, jacobian, a, b, initial, precision, tolerance,
                max_evaluations, system=True)


def _method(method, jacobian):
    choice = {"dopri5": 1, "sdirk2": 2, "bdf2": 3}.get(method)
    if choice is None:
        raise ValueError("expected dopri5, sdirk2 or bdf2")
    if choice == 1 and jacobian is not None:
        raise ValueError("dopri5 does not take a Jacobian")
    return choice
