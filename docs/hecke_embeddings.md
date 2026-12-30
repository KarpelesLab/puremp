
## Choosing a real embedding

For the level-one cusp space of dimension d, the exact
[`HeckeEigenforms`] table represents each normalized Fourier coefficient
as Nₙ(α) / χ′(α), where χ is the characteristic polynomial of T₂.
The plan numbers the d distinct real roots α from 0 through d−1 in
increasing order. This order is fixed before rounding and applies to
every Fourier coefficient. It need not sort a coefficient other than a₂.

At weight 24 the eigenvalues are 540 ± 12√144169 and each a₃ equals
195660 − 48α. The two a₃ values are therefore in decreasing order.

```rust
use puremp::{RoundingMode::Nearest, lfunctions::ModularFormBasis};

let family = ModularFormBasis::new(24, 2)?.cusp_eigenforms()?;
let plan = family.real_embeddings(96)?;
let a2 = plan.checked_conjugates(2, Nearest)?;
let a3 = plan.checked_conjugates(3, Nearest)?;
assert!(a2[0] < a2[1]);
assert!(a3[0] > a3[1]);
assert_eq!(a2[0], plan.checked_eigenvalue(0, Nearest)?);
assert_eq!(a3[1], plan.checked_coefficient(1, 3, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The plan owns a copy of the exact table. A query past its stored order
computes the numerator at that index using the same prime-factor limit
as `HeckeEigenforms::coefficient_numerator`. For all embeddings at one
index, `checked_conjugates` shares that computation. With the `interval`
feature, `coefficient_interval(index, n)` returns the two directed
roundings as a closed interval.

## Certification and limits

Set s = k/2 + 1 and change variables to X = 2ˢ Y before constructing
[`RealRootTable`]. Deligne's bound puts every Y root inside (−1,1).
The signs of successive derivatives at t give the signs of the
coefficients of χ(2ˢ(t+X)). For a polynomial with only real roots,
Descartes' rule of signs counts roots greater than t exactly.
Bisection uses these counts to propose d disjoint half-open intervals.

The certificate checks each interval independently. A root at the
included upper endpoint suffices. Otherwise the signs just to the
right of the lower endpoint and at the upper endpoint must differ.
These d distinct witnesses exhaust the degree. The table then
discards the derivatives and keeps just the polynomial and intervals.

The downward
rounding of a root and its immediate successor enclose that root.
The plan caches enclosures of α and 1/χ′(α) after verifying that the
enclosure of χ′(α) excludes zero.

Horner evaluation with directed rounding encloses each Nₙ(α).
A result is accepted only when both enclosing endpoints round to the
same value and sign. Otherwise the plan refines the selected root.
When Nₙ is an integer multiple of χ′, direct integer rounding also
resolves exact midpoint ties. This includes all coefficients of Δ.

Output precision ranges from 1 through 4096 bits. For h the largest
coefficient bit length of χ(2ˢ Y), require h ≤ 16,384 and
(d+1)(d+2)(h+6d)/2 ≤ 2²⁷. The derivative table has at most
(d+1)(d+2)/2 entries, and each derivative adds at most six bits per
coefficient for d ≤ 42. All 250 nonempty spaces through weight 512
fit this bound. The table allows 4096 interval splits. Rounding uses
96, 256, 1024 and 4096 extra bits on successive attempts. An exhausted
budget gives `Error::ResourceLimit`. Zero precision or an embedding
index outside the plan gives `Error::Domain`.

To check the eigenvalue ordering and verify that sums of directed
enclosures contain exact traces across the full weight range, run

```sh
cargo test --release --no-default-features --features lfunctions \
  --test hecke_embeddings all_weights_and_exact_traces -- --ignored --nocapture
```
