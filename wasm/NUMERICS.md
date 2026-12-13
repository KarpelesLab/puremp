# Solving initial value problems in JavaScript

Use `solveSystem` for a system of ordinary differential equations
`y′ = f(t, y)` with a known state at time `a`. Supply a nonempty
`FloatVector` and return one derivative per component in the same order.
The solver advances to `b` in either direction. This example follows the
oscillator `y′ = (y₁, −y₀)` from `(0, 1)` to `(sin 1, cos 1)`.

```js
const { Float, FloatVector, solveSystem } = require('puremp-wasm')
const a = new Float('0', 128), b = new Float('1', 128)
const tolerance = new Float('0.000000001', 128)
const initial = new FloatVector()
initial.push(a)
initial.push(b)

function oscillator(t, y) {
    const dy = new FloatVector()
    const x = y.get(0), v = y.get(1), acceleration = x.neg()
    dy.push(v)
    dy.push(acceleration)
    t.free()
    y.free()
    x.free()
    v.free()
    acceleration.free()
    return dy
}

const result = solveSystem(oscillator, a, b, initial, 96, tolerance)
const state = result.value, error = result.error
const x = state.get(0), v = state.get(1)
console.log(x.toFixed(6), v.toFixed(6)) // 0.841471 0.540302
console.log(result.evaluations, error.toNumber())
for (const handle of [x, v, state, error, result, initial, tolerance, a, b]) {
    handle.free()
}
```

## Methods and accuracy

The full call is
`solveSystem(f, a, b, initial, bits, tolerance, method?, jacobian?, maxEvaluations?)`.
Use a positive absolute tolerance and a positive evaluation budget
(default 10,000).

| Method | Jacobian | Use |
| --- | --- | --- |
| `"dopri5"` (default) | Omit or pass `undefined` | Adaptive Dormand–Prince 5(4) for smooth, nonstiff systems |
| `"sdirk2"` | Required | Two-stage implicit solver for stiff systems |
| `"bdf2"` | Required | Variable-step backward differentiation for stiff systems |

For the implicit solvers, `jacobian(t, y)` must return a square
`FloatMatrix` with entry `(i, j)` equal to `∂fᵢ/∂yⱼ` at the given state.
For the oscillator above the row-major entries are `[0, 1, -1, 0]`.
The matrix limit of 1,048,576 entries allows up to 1,024 state components
for these methods. A derivative and Jacobian pair counts as one evaluation.
Rejected steps also count.

The returned `SystemEstimate` exposes the endpoint `value` as a
`FloatVector`, the estimated absolute `error` as a `Float`, and
`evaluations` as a number. Error estimates include rounding, but rapid
transients and error growth can escape detection. Repeat with tighter
tolerance and higher precision to check stability. Split the interval at
known discontinuities.

## Callbacks and handles

Callbacks are synchronous and should be deterministic. Each receives
independent copies of the time and state. A callback may return the state
itself or a shared constant. The solver copies the returned handle, so
keep it live until the callback returns. In long solves, free temporary
handles as soon as they are no longer needed. Each read of `value` or
`error` creates an independent handle. A thrown exception stops the solve
and propagates to the caller. Invalid shapes, incompatible arguments and
exhausted evaluation budgets also throw.

For scalar equations and quadrature see
[`solveIVP` and `integrate`](README.md).
