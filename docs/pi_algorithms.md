# Computing π

Use `Float::checked_pi(precision, mode)` for a correctly rounded binary
value. The first attempt uses 24 extra fractional bits. Working precisions
through 65,536 fractional bits use the embedded table. Larger attempts use
the Chudnovsky series. The same choice applies to the π/2 used in argument
reduction.

For a decimal expansion, `Float::pi_digits(places)` returns the integer
part and exactly the requested number of fractional digits, truncating
the last one. It checks that the lower and upper bounds give the same
integer after scaling by the requested power of ten. At zero places the
result is `"3"`. The limit is 2²⁴ places.

```rust
use puremp::{Float, RoundingMode::Nearest};

fn main() -> puremp::Result<()> {
    let a = Float::checked_pi_chudnovsky(4096, Nearest)?;
    let b = Float::checked_pi_machin(4096, Nearest)?;
    assert_eq!(a, b);
    assert_eq!(Float::pi_digits(12)?, "3.141592653589");
    Ok(())
}
```

## Choosing a series

Both explicit series bypass the table. They accept the same precision and
rounding mode as `checked_pi`, including the convention that zero precision
means one bit. All three binary APIs round both endpoints of a proven
enclosure. If the rounded values differ, they increase the working
precision until the endpoints agree or the budget is exhausted.

| Choice | Serial | With the `parallel` feature |
| --- | --- | --- |
| Automatic | `checked_pi` | `checked_pi_parallel` |
| Chudnovsky | `checked_pi_chudnovsky` | `checked_pi_chudnovsky_parallel` |
| Machin | `checked_pi_machin` | `checked_pi_machin_parallel` |
| Decimal string | `pi_digits` | `pi_digits_parallel` |

Append `_with_limit` to any binary method above for a third argument,
`max_work_bits`. The default allows 4096 extra bits. The absolute limit
is 2³⁰ − 1 working fractional bits. Exact integer products can be wider.
Exhausting the budget returns `Error::ResourceLimit`. Different series may
need different budgets to certify the same rounded value.

Parallel methods split sufficiently large series into independent ranges
and merge exact integer products in order. Use `puremp::parallel::with_threads`
to cap the worker count, including the caller.

## Error bounds

For Machin’s formula, π = 16 atan(1/5) − 4 atan(1/239). At working
precision *w*, each arctangent has less than two units of error, from its
alternating tail and the truncated division. One unit is 2⁻ʷ. The resulting
radius is 40 units.

The Chudnovsky evaluation uses π = 426880 √10005 / S. Define

```text
L(k) = 13591409 + 545140134 k
p(k) = (6k − 5)(2k − 1)(6k − 1)
q(k) = (640320³ / 24) k³
S    = Σ_{k≥0} (−1)^k L(k) ∏_{j=1}^k p(j)/q(j)
```

Each ratio p(k)/q(k) is below 2⁻⁴⁷ for k ≥ 1, and L(k+1)/L(k) is below
42. After n = ceil((w + 54)/47) terms, the alternating tail is smaller
than L(n) 2⁻⁴⁷ⁿ. The working limit gives n < 23,000,000 and L(n) < 2⁵⁴,
so the tail is less than one unit.

Binary splitting computes the finite sum T/Q exactly. Both S and T/Q
lie between 13591408 and 13591409. Replacing S by T/Q costs less than
1/16 unit in π, and taking the integer square root of 10005 × 2²ʷ costs
less than another 1/16 unit. Before the final division, the implementation
can drop the same number of low bits from Q and T. Keeping at least w + 5
bits in Q bounds the relative error by 2⁻⁽ʷ⁺⁴⁾, or less than 1/4 unit in
π. The integer quotient costs less than one unit. The total radius is
therefore bounded by two units.

## Reproducing the timings

```sh
cargo run --release --no-default-features --features float,parallel \
  --example pi_bench -- 1000000 3 4
```

The arguments specify maximum fractional decimal places, an odd repetition
count and a thread limit. For serial measurements use `float,std` and omit
the thread limit. Each binary column times a downward-rounded value at the
initial bit precision used by `pi_digits`. Decimal columns time the whole
automatic computation, including conversion, string allocation and
certification of the last digit. Printing is outside the measurements.

These are median wall times in milliseconds over three runs on an AMD
Ryzen Threadripper 9970X with rustc 1.101.0. Parallel runs used up to four
threads. Other workloads and hardware affect the timings.

| Decimal places | Bits | Machin | Chudnovsky | Decimal | Parallel Machin | Parallel Chudnovsky | Parallel decimal |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3,348 | 0.093 | 0.020 | 0.007 | 0.084 | 0.020 | 0.007 |
| 10,000 | 33,246 | 2.940 | 0.655 | 0.175 | 2.846 | 0.638 | 0.175 |
| 100,000 | 332,219 | 94.163 | 23.081 | 27.183 | 54.771 | 15.910 | 21.736 |
| 1,000,000 | 3,321,956 | 1971.004 | 519.051 | 613.885 | 908.753 | 302.188 | 448.907 |

The first two decimal computations use the table. The benchmark checks
that both binary algorithms agree and that parallel results match the
serial values, including every character of the decimal strings.
