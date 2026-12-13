# Integration and differential equations

Specify an absolute tolerance and the number of bits in the output.
The result contains a value, an empirical absolute error estimate and
the evaluation count. The estimate does not certify an enclosure.

```python
>>> from puremp import Float
>>> from puremp.numerics import integrate, solve_ivp
>>> area = integrate(lambda x: x*x, 0, 1, precision=120, tolerance=1e-22)
>>> area.value == Float("1/3", 120)
True
>>> y = solve_ivp(lambda t, y: y, 0, 1, 1, precision=96, tolerance=1e-10)
>>> y.value.to_string(6)
'2.718282'

```

Callbacks are synchronous. Their arguments are independent Float values
at the solver's working precision. You may retain them or return them.
A callback exception is re-raised after the solver stops. Invalid inputs,
nonfinite results and failure to reach tolerance raise ArithmeticError.
The default budget is 10,000 evaluations. Set `max_evaluations` to change it.

The default `method="dopri5"` suits smooth nonstiff equations. For stiff
equations choose `"bdf2"` or `"sdirk2"` and supply the derivative of
the right-hand side with respect to the state. Each evaluation then
counts one pair of calls.

```python
>>> result = solve_ivp(lambda t, y: 2 - y, 0, 1, 2, method="bdf2",
...                    jacobian=lambda t, y: -1, tolerance=1e-10)
>>> result.value == 2
True

```

## Vector initial value problems

Pass a sequence of initial values to `solve_system`. The callback receives
a tuple of independent `Float` objects and returns one derivative per
component. The error estimate uses the maximum absolute component error.
For either implicit method, return the Jacobian as rows or a `FloatMatrix`.

```python
>>> from puremp.numerics import solve_system
>>> result = solve_system(lambda t, y: (y[1], -y[0]), 0, 1, [0, 1],
...                       precision=96, tolerance=1e-10)
>>> [x.to_string(6) for x in result.value]
['0.841471', '0.540302']

```
