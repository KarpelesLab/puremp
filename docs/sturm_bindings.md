# Exact root counts and Sturm–Tarski queries

A Sturm sequence stores the squarefree part of a polynomial P and a
chain of integer polynomials for sign evaluation. Each distinct real
root counts once. Input coefficients are rational and begin with the
constant term. An empty list represents zero. The zero polynomial has
zero root counts by convention.

The two one-sided counts partition the roots into r ≤ x and r > x.
Their sum is the total real root count. Interval counts use (lo, hi],
so a root at the right endpoint contributes and a root at the left
endpoint is excluded. The all-roots predicate uses the closed interval
[lo, hi] and also checks that all complex roots are real.

The Sturm–Tarski query sums sign(Q(r)) over the distinct real roots r
of P in (lo, hi]. A positive value contributes +1, a negative value
contributes −1 and a common root contributes zero. The sum is zero for
lo ≥ hi. On an interval isolating one root, the result gives the sign
of Q at that root exactly. No floating-point approximation is needed.

For example, take P = X² − 2 and Q = 1 − X. The signs of Q at −√2 and
√2 are +1 and −1, respectively. The query on (0, 2] gives −1 and the
query on (−2, 2] gives zero.

## Limits

Rust's `SturmSequence::checked_from_coefficients` and
`SturmSequence::checked_tarski_query` check the coefficient rows of P
and Q before copying. Each may have at most 129 entries, including
trailing zeros. For a row of degree e, let h be the maximum numerator
bit length plus the sum of the bit lengths of all denominators greater
than one. Require h ≤ 16,384 and max(1, e)³(h + 16) ≤ 2²⁷.

A nonconstant Q may require a second chain. Let d and b be the degree
and maximum coefficient bit length of the stored primitive squarefree
part of P. For this chain, require d ≤ 128, H ≤ 16,384 and
d³(H + 16) ≤ 2²⁷, with H = b + h + e(b + 1) using e and h from Q.
The last term accounts for e steps of pseudo-division when reducing
P′Q modulo P. Constant queries use the sign of Q and the existing
interval count. The checks estimate chain storage. Callers should also
bound the sizes of rational endpoints.

## C

Supply each polynomial as a one-row `PurempMatrix`. The constructor
copies P. The query borrows Q and both endpoints for the call. Counts
return `SIZE_MAX` on failure. The signed query returns `INT32_MIN` on
failure, including a budget error. Its valid results lie in [−128, 128].

```c
#include "puremp.h"
#include <assert.h>

int main(void) {
    PurempRat *a = puremp_rat_from_str("-2");
    PurempRat *zero = puremp_rat_from_str("0");
    PurempRat *one = puremp_rat_from_str("1");
    PurempRat *minus_one = puremp_rat_from_str("-1");
    PurempRat *b = puremp_rat_from_str("2");
    const PurempRat *p_data[] = {a, zero, one};
    const PurempRat *q_data[] = {one, minus_one};
    PurempMatrix *p = puremp_matrix_new(1, 3, p_data, 3);
    PurempMatrix *q = puremp_matrix_new(1, 2, q_data, 2);
    PurempSturmSequence *s = puremp_sturm_sequence_new(p);
    puremp_matrix_free(p);
    assert(s && q);
    assert(puremp_sturm_sequence_count_real_roots_at_most(s, zero) == 1);
    assert(puremp_sturm_sequence_count_real_roots_greater_than(s, zero) == 1);
    assert(puremp_sturm_sequence_tarski_query(s, q, zero, b) == -1);
    assert(puremp_sturm_sequence_tarski_query(s, q, a, b) == 0);
    puremp_sturm_sequence_free(s);
    puremp_matrix_free(q);
    puremp_rat_free(a);
    puremp_rat_free(zero);
    puremp_rat_free(one);
    puremp_rat_free(minus_one);
    puremp_rat_free(b);
    return 0;
}
```

## Python

The constructor and `tarski_query` accept iterables of rational
coefficients, including `fractions.Fraction` values. A storage limit
raises `ValueError`.

```python
from puremp import SturmSequence

s = SturmSequence([-2, 0, 1])
q = [1, -1]
assert s.count_real_roots_at_most(0) == 1
assert s.count_real_roots_greater_than(0) == 1
assert s.tarski_query(q, 0, 2) == -1
assert s.tarski_query(q, -2, 2) == 0
assert [s.tarski_query(q, *pair) for pair in s.isolate_real_roots()] == [1, -1]
```

## WebAssembly

The Node and browser builds with the `lfunctions` feature accept
`RationalVector` coefficients and `Rational` endpoints. Each vector
copies the values you push. A storage limit throws a resource error.
This example runs from the `wasm` directory after `npm run build:lfunctions`.

```js
const { Rational, RationalVector, SturmSequence } = require('./pkg/lfunctions/puremp.js');
function coefficients(...xs) {
    const v = new RationalVector();
    for (const x of xs) {
        const r = new Rational(String(x));
        v.push(r);
        r.free();
    }
    return v;
}
const p = coefficients(-2, 0, 1);
const s = new SturmSequence(p);
p.free();
const q = coefficients(1, -1);
const a = new Rational('-2'), b = new Rational('2'), zero = new Rational('0');
console.log(s.countRealRootsAtMost(zero), s.countRealRootsGreaterThan(zero)); // 1 1
console.log(s.tarskiQuery(q, zero, b), s.tarskiQuery(q, a, b)); // -1 0
for (const x of [s, q, a, b, zero]) x.free();
```
