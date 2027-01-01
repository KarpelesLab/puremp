//! Calculator functions. Exact arithmetic stays rational in both modes.
//! Only functions without an exact rational result use guarded binary floats.

use super::eval::{MAX_BITS, as_int};
use puremp::{Int, Rational};

fn arity(name: &str, args: &[Rational], n: usize) -> Result<(), String> {
    if args.len() == n {
        Ok(())
    } else {
        Err(format!(
            "{name}() takes {n} argument(s), got {}",
            args.len()
        ))
    }
}

fn unsigned(x: &Int, name: &str) -> Result<u64, String> {
    x.to_u64()
        .ok_or_else(|| format!("{name} requires a nonnegative integer fitting u64"))
}

fn bounded(count: u64, bits: u64) -> Result<(), String> {
    if count.saturating_mul(bits) > MAX_BITS {
        Err("result too large".into())
    } else {
        Ok(())
    }
}

#[cfg(feature = "float")]
fn verify_machin(args: &[Rational]) -> Result<Int, String> {
    if args.len().is_multiple_of(2) {
        return Err("verify_machin needs a0 followed by denominator, coefficient pairs".into());
    }
    if args.len() / 2 > 4096 {
        return Err("verify_machin accepts at most 4096 denominators".into());
    }
    let mut denominators = Vec::with_capacity(args.len() / 2);
    let mut coefficients = Vec::with_capacity(args.len() / 2 + 1);
    coefficients.push(as_int(&args[0], "verify_machin")?);
    for [n, a] in args[1..].as_chunks::<2>().0 {
        let n = as_int(n, "verify_machin")?
            .to_i64()
            .filter(|&n| n >= 2)
            .ok_or("verify_machin denominators must be in 2..=9223372036854775807")?;
        denominators.push(n);
        coefficients.push(as_int(a, "verify_machin")?);
    }
    let valid = puremp::pi::verify_machin(&denominators, &coefficients)
        .map_err(|e| format!("verify_machin: {e}"))?;
    Ok(Int::from(i64::from(valid)))
}

#[cfg(all(feature = "poly", feature = "float"))]
fn root_precision(name: &str, places: Option<u32>) -> Result<u64, String> {
    let digits = places.ok_or_else(|| format!("{name} requires approximate mode (use :approx)"))?;
    let precision = 4 * u64::from(digits) + 48;
    if precision > 4096 {
        return Err(format!("{name} supports up to 1012 decimal places"));
    }
    Ok(precision)
}

pub(crate) fn call(name: &str, args: &[Rational], places: Option<u32>) -> Result<Rational, String> {
    let int = |i: usize| as_int(&args[i], name);
    #[cfg(feature = "float")]
    if let Some(constant) = name.strip_prefix("best_") {
        arity(name, args, 1)?;
        let den = int(0)?;
        if !den.is_positive() {
            return Err("denominator bound must be positive".into());
        }
        return puremp::RationalApproximation::for_constant(constant, &den)
            .map(|approximation| approximation.value)
            .map_err(|e| match e {
                puremp::Error::Parse | puremp::Error::Domain => {
                    format!("unknown constant `{constant}`")
                }
                _ => format!("{name}: {e}"),
            });
    }
    let integer = match name {
        "abs" | "sign" | "floor" | "ceil" | "trunc" | "round" | "frac" | "recip" | "num"
        | "den" => {
            arity(name, args, 1)?;
            let x = &args[0];
            match name {
                "abs" => return Ok(x.abs()),
                "sign" => Int::from(i64::from(x.signum())),
                "floor" => x.floor(),
                "ceil" => x.ceil(),
                "trunc" => x.trunc(),
                "frac" => return Ok(x.sub(&Rational::from(x.trunc()))),
                "round" => x.round(),
                "num" => x.numerator().clone(),
                "den" => x.denominator().clone(),
                _ if x.is_zero() => return Err("division by zero".into()),
                _ => return Ok(x.recip()),
            }
        }
        "min" | "max" => {
            let v = if name == "min" {
                args.iter().min()
            } else {
                args.iter().max()
            };
            return v
                .cloned()
                .ok_or_else(|| format!("{name} needs at least one argument"));
        }
        "approx" => {
            arity(name, args, 2)?;
            let den = int(1)?;
            if !den.is_positive() {
                return Err("denominator bound must be positive".into());
            }
            return Ok(args[0].approximate(&den));
        }
        #[cfg(feature = "float")]
        "verify_machin" => verify_machin(args)?,
        #[cfg(not(feature = "float"))]
        _ if name == "verify_machin" || name.starts_with("best_") => {
            return Err(format!("{name} requires the float feature"));
        }
        // The real constant τ and the integer divisor count share a name.
        "tau" if args.is_empty() => return floating(name, args, places),
        "cf" => {
            if args.is_empty() {
                return Err("cf needs at least one term".into());
            }
            let terms = (0..args.len()).map(int).collect::<Result<Vec<_>, _>>()?;
            if terms[1..].iter().any(|x| !x.is_positive()) {
                return Err("continued fraction terms after the first must be positive".into());
            }
            return Ok(Rational::from_continued_fraction(&terms));
        }
        #[cfg(feature = "poly")]
        "real_root_count"
        | "count_real_roots_in"
        | "has_all_roots_in"
        | "count_real_roots_at_most"
        | "count_real_roots_greater_than" => {
            let first = match name {
                "real_root_count" => 0,
                "count_real_roots_at_most" | "count_real_roots_greater_than" => 1,
                _ => 2,
            };
            if args.len() <= first {
                return Err(format!("{name} needs at least one polynomial coefficient"));
            }
            let s = puremp::SturmSequence::checked_from_coefficients(&args[first..])
                .map_err(|e| format!("{name}: {e}"))?;
            match name {
                "real_root_count" => Int::from(s.real_root_count()),
                "count_real_roots_at_most" => Int::from(s.count_real_roots_at_most(&args[0])),
                "count_real_roots_greater_than" => {
                    Int::from(s.count_real_roots_greater_than(&args[0]))
                }
                "count_real_roots_in" => Int::from(s.count_real_roots_in(&args[0], &args[1])),
                _ => Int::from(i64::from(s.has_all_roots_in(&args[0], &args[1]))),
            }
        }
        #[cfg(feature = "poly")]
        "tarski_query" | "real_root_sign" => {
            let first = if name == "tarski_query" { 3 } else { 2 };
            if args.len() < first + 2 {
                return Err(format!("{name} needs two polynomials"));
            }
            let len = unsigned(&int(first - 1)?, name)?;
            if len == 0 || len >= (args.len() - first) as u64 {
                return Err("invalid first polynomial length".into());
            }
            let (p, q) = args[first..].split_at(len as usize);
            let s = puremp::SturmSequence::checked_from_coefficients(p)
                .map_err(|e| format!("{name}: {e}"))?;
            let interval;
            let (lo, hi) = if name == "tarski_query" {
                (&args[0], &args[1])
            } else {
                let index = usize::try_from(unsigned(&int(0)?, name)?)
                    .map_err(|_| "real root index out of range")?;
                interval = s
                    .isolate_real_root(index)
                    .ok_or("real root index out of range")?;
                (&interval.0, &interval.1)
            };
            Int::from(
                s.checked_tarski_query(q, lo, hi)
                    .map_err(|e| format!("{name}: {e}"))? as i64,
            )
        }
        #[cfg(all(feature = "poly", feature = "float"))]
        "real_root" => {
            let [index, _, ..] = args else {
                return Err("real_root needs an index and polynomial coefficients".into());
            };
            let i = unsigned(&as_int(index, name)?, name)?;
            let i = usize::try_from(i).map_err(|_| "real root index out of range")?;
            let precision = root_precision(name, places)?;
            let sequence = puremp::SturmSequence::checked_from_coefficients(&args[1..])
                .map_err(|e| format!("{name}: {e}"))?;
            let root = |p| {
                sequence
                    .real_root(i, p, puremp::RoundingMode::Nearest)
                    .ok_or("real root index out of range")
            };
            let mut value = root(precision)?;
            // Decimal places count from the radix point. Keep enough
            // leading bits for a large integer part within the work cap.
            if let Some(e) = value.exponent() {
                let integer_bits = (e + precision as i64).max(0) as u64;
                if integer_bits > 16 && precision < 4096 {
                    value = root((precision + integer_bits).min(4096))?;
                }
            }
            return value.to_rational().ok_or_else(|| "nonfinite root".into());
        }
        #[cfg(feature = "lfunctions")]
        "character_count"
        | "character_orthogonality"
        | "primitive_character_count"
        | "primitive_character_orthogonality" => {
            use puremp::lfunctions::CharacterFamily;
            let count = name.ends_with("_count");
            let primitive = name.starts_with("primitive_");
            let required = if count { 1 } else { 3 };
            let conductor = !primitive && args.len() == required + 1;
            arity(name, args, required + usize::from(conductor))?;
            let index = |i| {
                usize::try_from(unsigned(&int(i)?, name)?)
                    .map_err(|_| format!("{name}: index out of range"))
            };
            let q = index(0)?;
            let family = if primitive {
                CharacterFamily::primitive(q)
            } else if conductor {
                CharacterFamily::of_conductor(q, index(required)?)
            } else {
                CharacterFamily::all(q)
            }
            .map_err(|e| format!("{name}: {e}"))?;
            if count {
                Int::from(family.count())
            } else {
                Int::from(family.orthogonality(index(1)?, index(2)?))
            }
        }
        #[cfg(feature = "lfunctions")]
        "euler_coefficient" | "euler_power_sum" | "euler_is_pure" => {
            if args.len() < 2 {
                return Err(format!(
                    "{name} needs a parameter and denominator coefficients"
                ));
            }
            let coefficients = (1..args.len()).map(int).collect::<Result<Vec<_>, _>>()?;
            let f = puremp::lfunctions::EulerFactor::new(coefficients)
                .map_err(|e| format!("{name}: {e}"))?;
            match name {
                "euler_is_pure" => f.is_pure(&int(0)?).map(|test| Int::from(i64::from(test))),
                "euler_coefficient" => f.coefficient(unsigned(&int(0)?, name)?),
                _ => f.power_sum(unsigned(&int(0)?, name)?),
            }
            .map_err(|e| format!("{name}: {e}"))?
        }
        #[cfg(feature = "lfunctions")]
        "cusp_eigenvalue" | "cusp_eigenform_coefficient" => {
            let eigenvalue = name == "cusp_eigenvalue";
            arity(name, args, if eigenvalue { 2 } else { 3 })?;
            let k = u32::try_from(unsigned(&int(0)?, name)?).map_err(|_| "weight out of range")?;
            let index = usize::try_from(unsigned(&int(1)?, name)?)
                .map_err(|_| "embedding index out of range")?;
            let n = if eigenvalue {
                2
            } else {
                usize::try_from(unsigned(&int(2)?, name)?).map_err(|_| "index out of range")?
            };
            let precision = root_precision(name, places)?;
            // Deligne gives |a_n| ≤ d(n) n^((k−1)/2), with d(n) ≤ n.
            let integer_bits = u64::from(n.max(1).ilog2() + 1) * u64::from(k / 2 + 1);
            let value = puremp::lfunctions::ModularFormBasis::new(k, (k / 12) as usize)
                .and_then(|b| b.cusp_eigenforms())
                .and_then(|forms| forms.real_embeddings((precision + integer_bits).min(4096)))
                .and_then(|plan| plan.checked_coefficient(index, n, puremp::RoundingMode::Nearest))
                .map_err(|e| format!("{name}: {e}"))?;
            return value
                .to_rational()
                .ok_or_else(|| "nonfinite coefficient".into());
        }
        #[cfg(feature = "lfunctions")]
        "cusp_hecke_product_trace" | "cusp_hecke_power_trace" => {
            arity(name, args, 3)?;
            let k = u32::try_from(unsigned(&int(0)?, name)?).map_err(|_| "weight out of range")?;
            let m = usize::try_from(unsigned(&int(1)?, name)?).map_err(|_| "index out of range")?;
            let n = usize::try_from(unsigned(&int(2)?, name)?).map_err(|_| "index out of range")?;
            let b = puremp::lfunctions::ModularFormBasis::new(k, (k / 12) as usize)
                .map_err(|e| format!("{name}: {e}"))?;
            if name == "cusp_hecke_product_trace" {
                b.cusp_hecke_product_trace(m, n)
            } else {
                b.cusp_hecke_power_traces(m, n)
                    .map(|mut v| v.pop().unwrap())
            }
            .map_err(|e| format!("{name}: {e}"))?
        }
        #[cfg(feature = "lfunctions")]
        "periodic_l"
        | "periodic_l_derivative"
        | "periodic_l_regularized"
        | "periodic_l_regularized_derivative"
        | "periodic_l_residue" => {
            return periodic(name, args, places);
        }
        "bernoulli" | "euler_number" => {
            arity(name, args, 1)?;
            let n = unsigned(&int(0)?, name)?;
            if name == "bernoulli" {
                return Rational::bernoulli(n).map_err(|e| format!("{name}: {e}"));
            }
            Int::euler_number(n).map_err(|e| format!("{name}: {e}"))?
        }
        "bernoulli_polynomial" | "euler_polynomial" => {
            arity(name, args, 2)?;
            let n = unsigned(&int(0)?, name)?;
            return if name == "bernoulli_polynomial" {
                args[1].bernoulli_polynomial(n)
            } else {
                args[1].euler_polynomial(n)
            }
            .map_err(|e| format!("{name}: {e}"));
        }
        "power_sum" => {
            arity(name, args, 2)?;
            int(0)?
                .power_sum(unsigned(&int(1)?, name)?)
                .map_err(|e| format!("{name}: {e}"))?
        }
        "gamma" if matches!(args,[x] if x.is_integer() && x.is_positive()) => {
            let n = int(0)?.sub_u64(1);
            let k = unsigned(&n, name)?;
            bounded(k, u64::from(n.bit_len()))?;
            Int::factorial(k)
        }
        #[cfg(feature = "lfunctions")]
        "divisor_count_summatory" | "euler_phi_summatory" | "mertens" | "squarefree_count" => {
            use puremp::lfunctions::DirichletSeries;
            arity(name, args, 1)?;
            let n = unsigned(&int(0)?, name)?;
            match name {
                "divisor_count_summatory" => DirichletSeries::divisor_count_summatory(n),
                "euler_phi_summatory" => DirichletSeries::euler_phi_summatory(n),
                "squarefree_count" => DirichletSeries::squarefree_count(n),
                _ => DirichletSeries::mertens(n),
            }
            .map_err(|e| format!("{name}: {e}"))?
        }
        #[cfg(feature = "lfunctions")]
        "divisor_sigma_summatory" | "cusp_hecke_trace" | "power_free_count" => {
            use puremp::lfunctions::{DirichletSeries, ModularFormBasis};
            arity(name, args, 2)?;
            let k = u32::try_from(unsigned(&int(0)?, name)?).map_err(|_| "order out of range")?;
            let n = unsigned(&int(1)?, name)?;
            if name == "power_free_count" {
                DirichletSeries::power_free_count(k, n)
            } else if name == "divisor_sigma_summatory" {
                DirichletSeries::divisor_sigma_summatory(k, n)
            } else {
                let m = usize::try_from(n).map_err(|_| "Hecke index out of range")?;
                ModularFormBasis::new(k, (k / 12) as usize).and_then(|b| b.cusp_hecke_trace(m))
            }
            .map_err(|e| format!("{name}: {e}"))?
        }
        #[cfg(feature = "lfunctions")]
        "character_eisenstein_coefficient" => {
            use puremp::lfunctions::{DirichletCharacter, EisensteinSeries};
            arity(name, args, 4)?;
            let k = u32::try_from(unsigned(&int(0)?, name)?).map_err(|_| "weight out of range")?;
            let first = int(1)?.to_i64().ok_or("discriminant must fit i64")?;
            let second = int(2)?.to_i64().ok_or("discriminant must fit i64")?;
            let n = usize::try_from(unsigned(&int(3)?, name)?).map_err(|_| "index out of range")?;
            return DirichletCharacter::quadratic(first)
                .and_then(|a| EisensteinSeries::new(k, &a, &DirichletCharacter::quadratic(second)?))
                .and_then(|f| f.coefficient(n))
                .map_err(|e| format!("{name}: {e}"));
        }
        #[cfg(feature = "lfunctions")]
        "quadratic_power_sum" => {
            arity(name, args, 3)?;
            let d = int(0)?.to_i64().ok_or("discriminant must fit i64")?;
            let end = int(1)?;
            let k = unsigned(&int(2)?, name)?;
            puremp::lfunctions::DirichletCharacter::quadratic(d)
                .and_then(|chi| chi.power_sum(&end, k))
                .map_err(|e| format!("{name}: {e}"))?
        }
        #[cfg(feature = "lfunctions")]
        "quadratic_character_sum" | "quadratic_ideal_count" => {
            arity(name, args, 2)?;
            let d = int(0)?.to_i64().ok_or("discriminant must fit i64")?;
            let end = int(1)?;
            if name == "quadratic_character_sum" {
                puremp::lfunctions::DirichletCharacter::quadratic(d)
                    .and_then(|chi| chi.summatory(&end))
            } else {
                let n = unsigned(&end, name)?;
                puremp::lfunctions::QuadraticZeta::new(d).and_then(|k| k.summatory(n))
            }
            .map_err(|e| format!("{name}: {e}"))?
        }
        "zeta" | "hurwitz_zeta" | "dirichlet_eta" | "dirichlet_beta" | "quadratic_l"
        | "quadratic_zeta"
            if !name.starts_with("quadratic_") || cfg!(feature = "lfunctions") =>
        {
            let quadratic = name.starts_with("quadratic_");
            arity(
                name,
                args,
                if quadratic || name == "hurwitz_zeta" {
                    2
                } else {
                    1
                },
            )?;
            let s = &args[usize::from(quadratic)];
            if !s.is_integer() || s.is_positive() {
                return floating(name, args, places);
            }
            let n = unsigned(&s.numerator().abs(), name)?;
            return exact_l(name, args, n).map_err(|e| format!("{name}: {e}"));
        }
        #[cfg(feature = "lfunctions")]
        "delta_period_ratio" | "delta_scaled_l_ratio" => {
            arity(name, args, 2)?;
            let index = |i| {
                u32::try_from(unsigned(&int(i)?, name)?)
                    .map_err(|_| format!("{name}: critical index too large"))
            };
            let (s, t) = (index(0)?, index(1)?);
            let periods = puremp::lfunctions::LevelOneCuspForm::discriminant()
                .critical_periods()
                .map_err(|e| format!("{name}: {e}"))?;
            return if name == "delta_period_ratio" {
                periods.quotient(s, t)
            } else {
                periods.scaled_l_quotient(s, t)
            }
            .map_err(|e| format!("{name}: {e}"));
        }
        #[cfg(feature = "lfunctions")]
        "ramanujan_tau"
        | "partitions"
        | "j_coefficient"
        | "eisenstein_coefficient"
        | "sums_of_squares" => {
            let count = if matches!(name, "eisenstein_coefficient" | "sums_of_squares") {
                2
            } else {
                1
            };
            arity(name, args, count)?;
            return modular(name, args).map_err(|e| format!("{name}: {e}"));
        }
        "sqrt" => {
            arity(name, args, 1)?;
            let x = &args[0];
            if x.is_negative() {
                return Err("sqrt of a negative number".into());
            }
            if let (Some(n), Some(d)) = (x.numerator().sqrt_exact(), x.denominator().sqrt_exact()) {
                return Ok(Rational::new(n, d));
            }
            return floating(name, args, places);
        }
        "isqrt" | "fact" | "fib" | "lucas" | "isprime" | "nextprime" | "prevprime" | "phi"
        | "mu" | "tau" | "lambda" | "primitive_root" => {
            arity(name, args, 1)?;
            let n = int(0)?;
            match name {
                "isqrt" => n
                    .checked_isqrt()
                    .map_err(|_| "isqrt of a negative number")?,
                "fact" => {
                    let k = unsigned(&n, name)?;
                    bounded(k, u64::from(n.bit_len()))?;
                    Int::factorial(k)
                }
                "fib" | "lucas" => {
                    let k = unsigned(&n, name)?;
                    bounded(k, 1)?;
                    if name == "fib" {
                        Int::fibonacci(k)
                    } else {
                        Int::lucas(k)
                    }
                }
                "isprime" => Int::from(i64::from(n.is_prime_bpsw())),
                "nextprime" => n.next_prime(),
                "prevprime" => n.prev_prime().ok_or("no smaller prime")?,
                "phi" => n.euler_phi(),
                "mu" => Int::from(n.moebius_mu()),
                "tau" => n.divisor_count(),
                "lambda" => n.carmichael_lambda(),
                _ => n.primitive_root().ok_or("no primitive root")?,
            }
        }
        "gcd" | "lcm" | "binom" | "iroot" | "sigma" | "jacobi" | "kronecker" | "mod" | "modinv"
        | "sqrtmod" | "order" => {
            arity(name, args, 2)?;
            let (x, y) = (int(0)?, int(1)?);
            match name {
                "gcd" => x.gcd(&y),
                "lcm" => x.lcm(&y),
                "binom" => {
                    let k = unsigned(&y, name)?;
                    let terms = x.to_u64().map_or(k, |n| k.min(n.saturating_sub(k)));
                    bounded(terms, u64::from(x.bit_len().max(y.bit_len())) + 1)?;
                    Int::binomial_int(&x, k)
                }
                "iroot" => x
                    .checked_root(unsigned(&y, name)?)
                    .map_err(|e| e.to_string())?,
                "sigma" => {
                    let k = unsigned(&y, name)?;
                    bounded(k, u64::from(x.bit_len()))?;
                    x.divisor_sigma(u32::try_from(k).map_err(|_| "sigma exponent out of range")?)
                }
                "jacobi" => {
                    if !y.is_positive() || y.is_even() {
                        return Err("Jacobi denominator must be positive and odd".into());
                    }
                    Int::from(i64::from(x.jacobi(&y)))
                }
                "kronecker" => Int::from(i64::from(x.kronecker(&y))),
                _ if y.is_zero() => return Err("zero modulus".into()),
                "mod" => x.rem_euclid(&y),
                "modinv" => x.modinv(&y).ok_or("no modular inverse")?,
                "order" => x
                    .multiplicative_order(&y)
                    .ok_or("no multiplicative order")?,
                _ => {
                    if !y.is_prime_bpsw() {
                        return Err("sqrtmod requires a prime modulus".into());
                    }
                    x.sqrt_mod(&y).ok_or("no modular square root")?
                }
            }
        }
        "modpow" => {
            arity(name, args, 3)?;
            let (base, exp, modulus) = (int(0)?, int(1)?, int(2)?);
            if modulus.is_zero() {
                return Err("zero modulus".into());
            }
            if exp.is_negative() {
                base.modinv(&modulus)
                    .ok_or("no modular inverse")?
                    .modpow(&exp.abs(), &modulus)
            } else {
                base.modpow(&exp, &modulus)
            }
        }
        "crt" => {
            if args.is_empty() || !args.len().is_multiple_of(2) {
                return Err("crt needs residue, modulus pairs".into());
            }
            let mut residues = Vec::new();
            let mut moduli = Vec::new();
            for pair in args.as_chunks::<2>().0 {
                let m = as_int(&pair[1], name)?;
                if m.is_zero() {
                    return Err("zero modulus".into());
                }
                residues.push(as_int(&pair[0], name)?);
                moduli.push(m);
            }
            Int::crt(&residues, &moduli).ok_or("crt needs pairwise coprime moduli")?
        }
        _ => return floating(name, args, places),
    };
    Ok(Rational::from_integer(integer))
}

// The calculator still has the exact rational arguments here. In
// particular a Hurwitz shift of 1/3 has not been rounded to a dyadic.
fn exact_l(name: &str, args: &[Rational], n: u64) -> puremp::Result<Rational> {
    match name {
        "zeta" => Rational::riemann_zeta_at_nonpositive(n),
        "hurwitz_zeta" => args[1].hurwitz_zeta_at_nonpositive(n),
        "dirichlet_eta" => {
            let z = Rational::riemann_zeta_at_nonpositive(n)?;
            Ok(z.mul(&Rational::from(Int::ONE.sub(&Int::ONE.mul_2k(n + 1)))))
        }
        "dirichlet_beta" => Ok(Rational::new(Int::euler_number(n)?, Int::from(2))),
        #[cfg(feature = "lfunctions")]
        "quadratic_l" | "quadratic_zeta" => {
            let d = args[0]
                .to_integer()
                .and_then(|v| v.to_i64())
                .ok_or(puremp::Error::Domain)?;
            if name == "quadratic_l" {
                puremp::lfunctions::DirichletCharacter::quadratic(d)?.l_at_nonpositive(n)
            } else {
                puremp::lfunctions::QuadraticZeta::new(d)?.zeta_at_nonpositive(n)
            }
        }
        _ => Err(puremp::Error::Domain),
    }
}

#[cfg(feature = "lfunctions")]
fn modular(name: &str, args: &[Rational]) -> puremp::Result<Rational> {
    use puremp::{
        Error,
        lfunctions::{QExpansion, ramanujan_tau},
    };
    let index = |x: &Rational| x.to_integer().and_then(|v| v.to_i64()).ok_or(Error::Domain);
    let k = index(args.last().unwrap())?;
    let n = if name == "j_coefficient" && k == -1 {
        0
    } else {
        usize::try_from(k).map_err(|_| Error::Domain)?
    };
    if name == "ramanujan_tau" {
        return Ok(Rational::from(ramanujan_tau(n)?));
    }
    let weight = || u32::try_from(index(&args[0])?).map_err(|_| Error::Domain);
    let f = match name {
        "j_coefficient" => QExpansion::j_invariant(n)?,
        "partitions" => QExpansion::partitions(n)?,
        "sums_of_squares" => QExpansion::theta_series(weight()?, n)?,
        _ => QExpansion::eisenstein(weight()?, n)?,
    };
    f.coefficient(i32::try_from(k).map_err(|_| Error::ResourceLimit)?)
        .cloned()
        .ok_or(Error::Domain)
}

#[cfg(feature = "lfunctions")]
fn periodic(name: &str, args: &[Rational], places: Option<u32>) -> Result<Rational, String> {
    use puremp::{Float, RoundingMode::Nearest, lfunctions::PeriodicDirichletSeries};
    let residue = name == "periodic_l_residue";
    let first = usize::from(!residue);
    if args.len() <= first || args.len() - first > 65536 {
        return Err(format!("{name} needs 1 through 65536 period entries"));
    }
    let f = PeriodicDirichletSeries::from_rationals(args[first..].to_vec())
        .map_err(|e| format!("{name}: {e}"))?;
    if residue {
        return Ok(f.residue().re.clone());
    }
    let s = &args[0];
    if name == "periodic_l" && s.is_integer() && !s.is_positive() {
        return f
            .value_at_nonpositive(unsigned(&s.numerator().abs(), name)?)
            .map(|z| z.re)
            .map_err(|e| format!("{name}: {e}"));
    }
    let digits = places.ok_or_else(|| format!("{name} requires approximate mode (use :approx)"))?;
    let p = 4 * u64::from(digits) + 48;
    let arg = Float::from_rational(s, p, Nearest);
    let value = match name {
        "periodic_l" => f.checked_value(&arg, p, Nearest),
        "periodic_l_derivative" => f.checked_derivative(&arg, p, Nearest),
        "periodic_l_regularized" => f.checked_regularized(&arg, p, Nearest),
        _ => f.checked_regularized_derivative(&arg, p, Nearest),
    }
    .map_err(|e| format!("{name}: {e}"))?;
    expanded(name, value)
}

fn floating(name: &str, args: &[Rational], places: Option<u32>) -> Result<Rational, String> {
    #[cfg(not(feature = "float"))]
    {
        let nargs = match name {
            "pi" | "e" | "ln2" | "catalan" | "euler_gamma" | "pi_machin" | "pi_chudnovsky"
            | "tau" | "sqrt_pi" | "inv_pi" | "golden_ratio" | "apery" | "glaisher" | "khinchin" => {
                0
            }
            "sqrt" | "exp" | "exp2" | "exp10" | "expm1" | "expm1mx" | "exp2m1" | "exp10m1"
            | "exprel" | "ln" | "log2" | "log10" | "log1p" | "log2p1" | "log10p1" | "log1pmx"
            | "sin" | "cos" | "tan" | "sinpi" | "cospi" | "sinc" | "sincpi" | "cosm1"
            | "cospi_m1" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh"
            | "acosh" | "atanh" | "coshm1" | "sinhc" | "tanhc" | "asinhc" | "sigmoid"
            | "softplus" | "log_sigmoid" | "sigmoid_derivative" | "silu" | "silu_derivative"
            | "gelu" | "gelu_derivative" | "logit" | "si" | "ci" | "cin" | "shi" | "chi" | "ei"
            | "e1" | "fresnel_c" | "fresnel_s" => 1,
            "binary_cross_entropy_with_logits"
            | "atan2"
            | "hypot"
            | "hurwitz_zeta"
            | "polygamma"
            | "polylog" => 2,
            "gamma" | "zeta" | "dirichlet_beta" | "dirichlet_eta" | "digamma" => 1,
            _ => return Err(format!("unknown function `{name}`")),
        };
        arity(name, args, nargs)?;
        let _ = places;
        Err(format!("{name} requires the float feature"))
    }
    #[cfg(feature = "float")]
    {
        let function =
            puremp::RealFunction::get(name).ok_or_else(|| format!("unknown function `{name}`"))?;
        arity(name, args, function.parameters().len())?;
        let digits =
            places.ok_or_else(|| format!("{name} requires approximate mode (use :approx)"))?;
        approximate(function, args, 4 * u64::from(digits) + 48)
    }
}

#[cfg(feature = "float")]
fn approximate(
    function: puremp::RealFunction,
    args: &[Rational],
    p: u64,
) -> Result<Rational, String> {
    use puremp::{Float, RoundingMode::Nearest};
    let name = function.name();
    let arg = |i: usize| Float::from_rational(&args[i], p, Nearest);
    let value = match name {
        // Preserve the distance to a domain boundary before rounding.
        "acosh" if args[0] < Rational::from(2) => {
            // acosh(1+d) = 2 asinh(√(d/2)).
            let t = args[0].sub(&Rational::ONE).div(&Rational::from(2));
            Float::from_rational(&t, p, Nearest)
                .checked_sqrt(p, Nearest)
                .and_then(|v| v.checked_asinh(p, Nearest))
                .and_then(|v| v.checked_ldexp(1))
                .map_err(|e| format!("{name}: {e}"))?
        }
        "atanh" if args[0].abs() > Rational::new(Int::ONE, Int::from(2)) => {
            // atanh(x) = −sign(x) logit((1−|x|)/2) / 2.
            let t = Rational::ONE.sub(&args[0].abs()).div(&Rational::from(2));
            Float::from_rational(&t, p, Nearest)
                .checked_logit(p, Nearest)
                .and_then(|v| v.checked_ldexp(-1))
                .map(|v| if args[0].is_negative() { v } else { v.neg() })
                .map_err(|e| format!("{name}: {e}"))?
        }
        "logit" => {
            // Form the distance to the centre or nearest endpoint
            // before rounding the calculator's exact rational input.
            let a = &args[0];
            let t = a.add(a).sub(&Rational::ONE);
            let result = if t.abs() <= Rational::new(Int::ONE, Int::from(2)) {
                // logit(a) = 2 atanh(2a−1)
                Float::from_rational(&t, p, Nearest)
                    .checked_atanh(p, Nearest)
                    .and_then(|v| v.checked_ldexp(1))
            } else if t.is_negative() {
                arg(0).checked_logit(p, Nearest)
            } else {
                Float::from_rational(&Rational::ONE.sub(a), p, Nearest)
                    .checked_logit(p, Nearest)
                    .map(|v| v.neg())
            };
            result.map_err(|e| format!("{name}: {e}"))?
        }
        "asin" | "acos" | "asinpi" | "acospi" if args[0].abs() > Rational::ONE => {
            return Err(format!("{name}: {}", puremp::Error::Domain));
        }
        "generalized_stieltjes" => {
            let n = unsigned(&as_int(&args[0], name)?, name)?;
            Float::checked_generalized_stieltjes_rational(n, &args[1], p, Nearest)
                .map_err(|e| format!("{name}: {e}"))?
        }
        #[cfg(feature = "complex")]
        "hurwitz_zeta" => arg(0)
            .checked_hurwitz_zeta_rational(&args[1], p, Nearest)
            .map_err(|e| format!("{name}: {e}"))?,
        #[cfg(feature = "complex")]
        "hurwitz_zeta_regularized" => arg(0)
            .checked_hurwitz_zeta_regularized_rational(&args[1], p, Nearest)
            .map_err(|e| format!("{name}: {e}"))?,
        #[cfg(feature = "complex")]
        "hurwitz_zeta_derivative" => arg(0)
            .checked_hurwitz_zeta_derivative_rational(&args[1], p, Nearest)
            .map_err(|e| format!("{name}: {e}"))?,
        #[cfg(feature = "complex")]
        "hurwitz_zeta_regularized_derivative" => arg(0)
            .checked_hurwitz_zeta_regularized_derivative_rational(&args[1], p, Nearest)
            .map_err(|e| format!("{name}: {e}"))?,
        _ => {
            let mut values = Vec::with_capacity(args.len());
            for (arg, &parameter) in args.iter().zip(function.parameters()) {
                let v = if matches!(parameter, "n" | "d") {
                    let n = as_int(arg, name)?;
                    if n.bit_len() > 64 {
                        return Err(format!("{name}: integer parameter too large"));
                    }
                    Float::from_int(&n, p.max(64), Nearest)
                } else {
                    Float::from_rational(arg, p, Nearest)
                };
                values.push(v);
            }
            function
                .evaluate(&values, p, Nearest)
                .map_err(|e| format!("{name}: {e}"))?
        }
    };
    expanded(name, value)
}

#[cfg(feature = "float")]
fn expanded(name: &str, value: puremp::Float) -> Result<Rational, String> {
    if value
        .exponent()
        .is_some_and(|e| e.unsigned_abs() > MAX_BITS)
    {
        return Err("binary result too large to expand".into());
    }
    value
        .to_rational()
        .ok_or_else(|| format!("{name} returned a nonfinite result"))
}

/// Show the signatures compiled into this calculator, optionally by prefix.
pub(crate) fn list(prefix: &str) {
    let mut functions = std::collections::BTreeMap::new();
    let exact = [
        "abs(x)",
        "sign(x)",
        "floor(x)",
        "ceil(x)",
        "trunc(x)",
        "round(x)",
        "frac(x)",
        "recip(x)",
        "num(x)",
        "den(x)",
        "min(x, ...)",
        "max(x, ...)",
        "approx(x, max_den)",
        "cf(a, ...)",
        "sqrt(x)",
        "isqrt(n)",
        "fact(n)",
        "fib(n)",
        "lucas(n)",
        "isprime(n)",
        "nextprime(n)",
        "prevprime(n)",
        "phi(n)",
        "mu(n)",
        #[cfg(not(feature = "float"))]
        "tau(n)",
        #[cfg(feature = "float")]
        "tau([n])",
        #[cfg(feature = "float")]
        "verify_machin(a0, n1, a1, ...)",
        "lambda(n)",
        "primitive_root(n)",
        "gcd(a, b)",
        "lcm(a, b)",
        "binom(n, k)",
        "iroot(x, n)",
        "sigma(n, k)",
        "jacobi(a, n)",
        "kronecker(a, n)",
        "mod(a, n)",
        "modinv(a, n)",
        "sqrtmod(a, p)",
        "order(a, n)",
        "modpow(a, k, n)",
        "crt(a, n, ...)",
        #[cfg(feature = "poly")]
        "real_root_count(c0, ...)",
        #[cfg(feature = "poly")]
        "count_real_roots_in(lo, hi, c0, ...)",
        #[cfg(feature = "poly")]
        "count_real_roots_at_most(x, c0, ...)",
        #[cfg(feature = "poly")]
        "count_real_roots_greater_than(x, c0, ...)",
        #[cfg(feature = "poly")]
        "tarski_query(lo, hi, len_p, p0, ..., q0, ...)",
        #[cfg(feature = "poly")]
        "real_root_sign(index, len_p, p0, ..., q0, ...)",
        #[cfg(feature = "poly")]
        "has_all_roots_in(lo, hi, c0, ...)",
        #[cfg(all(feature = "poly", feature = "float"))]
        "real_root(index, c0, ...)",
        #[cfg(feature = "lfunctions")]
        "character_count(q [, conductor])",
        #[cfg(feature = "lfunctions")]
        "character_orthogonality(q, a, b [, conductor])",
        #[cfg(feature = "lfunctions")]
        "primitive_character_count(q)",
        #[cfg(feature = "lfunctions")]
        "primitive_character_orthogonality(q, a, b)",
        #[cfg(feature = "lfunctions")]
        "euler_coefficient(n, c0, ...)",
        #[cfg(feature = "lfunctions")]
        "euler_power_sum(n, c0, ...)",
        #[cfg(feature = "lfunctions")]
        "euler_is_pure(q, c0, ...)",
        #[cfg(feature = "lfunctions")]
        "cusp_hecke_product_trace(weight, m, n)",
        #[cfg(feature = "lfunctions")]
        "cusp_hecke_power_trace(weight, m, j)",
        #[cfg(feature = "lfunctions")]
        "cusp_eigenvalue(weight, index)",
        #[cfg(feature = "lfunctions")]
        "cusp_eigenform_coefficient(weight, index, n)",
        #[cfg(feature = "lfunctions")]
        "squarefree_count(n)",
        #[cfg(feature = "lfunctions")]
        "power_free_count(k, n)",
        #[cfg(feature = "lfunctions")]
        "periodic_l_residue(a1, ...)",
        #[cfg(feature = "lfunctions")]
        "periodic_l(s, a1, ...)",
        #[cfg(feature = "lfunctions")]
        "periodic_l_derivative(s, a1, ...)",
        #[cfg(feature = "lfunctions")]
        "periodic_l_regularized(s, a1, ...)",
        #[cfg(feature = "lfunctions")]
        "periodic_l_regularized_derivative(s, a1, ...)",
        "bernoulli(n)",
        "euler_number(n)",
        "bernoulli_polynomial(n, x)",
        "euler_polynomial(n, x)",
        "power_sum(end, k)",
        "gamma(x)",
        "zeta(s)",
        "hurwitz_zeta(s, a)",
        "dirichlet_eta(s)",
        "dirichlet_beta(s)",
        #[cfg(feature = "lfunctions")]
        "divisor_count_summatory(n)",
        #[cfg(feature = "lfunctions")]
        "divisor_sigma_summatory(k, n)",
        #[cfg(feature = "lfunctions")]
        "euler_phi_summatory(n)",
        #[cfg(feature = "lfunctions")]
        "mertens(n)",
        #[cfg(feature = "lfunctions")]
        "cusp_hecke_trace(weight, m)",
        #[cfg(feature = "lfunctions")]
        "quadratic_character_sum(d, n)",
        #[cfg(feature = "lfunctions")]
        "quadratic_power_sum(d, n, k)",
        #[cfg(feature = "lfunctions")]
        "quadratic_ideal_count(d, n)",
        #[cfg(feature = "lfunctions")]
        "ramanujan_tau(n)",
        #[cfg(feature = "lfunctions")]
        "delta_period_ratio(s, t)",
        #[cfg(feature = "lfunctions")]
        "delta_scaled_l_ratio(s, t)",
        #[cfg(feature = "lfunctions")]
        "character_eisenstein_coefficient(weight, d1, d2, n)",
        #[cfg(feature = "lfunctions")]
        "eisenstein_coefficient(weight, n)",
        #[cfg(feature = "lfunctions")]
        "j_coefficient(n)",
        #[cfg(feature = "lfunctions")]
        "partitions(n)",
        #[cfg(feature = "lfunctions")]
        "sums_of_squares(dimension, n)",
    ];
    for sig in exact {
        functions.insert(sig.split_once('(').unwrap().0.to_owned(), sig.to_owned());
    }
    #[cfg(feature = "float")]
    for f in puremp::RealFunction::ALL {
        if f.parameters().is_empty() {
            let name = format!("best_{}", f.name());
            functions.insert(name.clone(), format!("{name}(max_den)"));
        }
        functions
            .entry(f.name().to_owned())
            .or_insert_with(|| format!("{}({})", f.name(), f.parameters().join(", ")));
    }
    for (name, sig) in functions {
        if name.starts_with(prefix) {
            println!("{sig}");
        }
    }
}
