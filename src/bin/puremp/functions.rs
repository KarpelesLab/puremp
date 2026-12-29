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

pub(crate) fn call(name: &str, args: &[Rational], places: Option<u32>) -> Result<Rational, String> {
    let int = |i: usize| as_int(&args[i], name);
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

fn floating(name: &str, args: &[Rational], places: Option<u32>) -> Result<Rational, String> {
    let nargs = match name {
        "pi" | "e" | "ln2" => 0,
        "sqrt" | "exp" | "exp2" | "exp10" | "expm1" | "exp2m1" | "exp10m1" | "exprel" | "ln"
        | "log2" | "log10" | "log1p" | "log2p1" | "log10p1" | "log1pmx" | "sin" | "cos" | "tan"
        | "sinpi" | "cospi" | "sinc" | "sincpi" | "cosm1" | "cospi_m1" | "asin" | "acos"
        | "atan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "coshm1" | "sinhc"
        | "tanhc" | "asinhc" | "sigmoid" | "softplus" | "log_sigmoid" | "logit" | "si" | "ci"
        | "cin" | "shi" | "chi" | "ei" | "e1" | "fresnel_c" | "fresnel_s" => 1,
        "atan2" | "hypot" => 2,
        _ => return Err(format!("unknown function `{name}`")),
    };
    arity(name, args, nargs)?;
    #[cfg(not(feature = "float"))]
    {
        let _ = places;
        Err(format!("{name} requires the float feature"))
    }
    #[cfg(feature = "float")]
    {
        let digits =
            places.ok_or_else(|| format!("{name} requires approximate mode (use :approx)"))?;
        approximate(name, args, 4 * u64::from(digits) + 48)
    }
}

#[cfg(feature = "float")]
fn approximate(name: &str, args: &[Rational], p: u64) -> Result<Rational, String> {
    use puremp::{Float, RoundingMode::Nearest};
    let arg = |i: usize| Float::from_rational(&args[i], p, Nearest);
    let value = match name {
        "pi" => Float::pi(p, Nearest),
        "e" => Float::e(p, Nearest),
        "ln2" => Float::ln2(p, Nearest),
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
        _ => {
            let x = arg(0);
            let result = match name {
                "asin" | "acos" if args[0].abs() > Rational::ONE => Err(puremp::Error::Domain),
                "sqrt" => x.checked_sqrt(p, Nearest),
                "exp" => x.checked_exp(p, Nearest),
                "exp2" => x.checked_exp2(p, Nearest),
                "exp10" => x.checked_exp10(p, Nearest),
                "expm1" => x.checked_expm1(p, Nearest),
                "exp2m1" => x.checked_exp2m1(p, Nearest),
                "exp10m1" => x.checked_exp10m1(p, Nearest),
                "exprel" => x.checked_exprel(p, Nearest),
                "ln" => x.checked_ln(p, Nearest),
                "log2" => x.checked_log2(p, Nearest),
                "log10" => x.checked_log10(p, Nearest),
                "log1p" => x.checked_log1p(p, Nearest),
                "log2p1" => x.checked_log2p1(p, Nearest),
                "log10p1" => x.checked_log10p1(p, Nearest),
                "log1pmx" => x.checked_log1pmx(p, Nearest),
                "sigmoid" => x.checked_sigmoid(p, Nearest),
                "softplus" => x.checked_softplus(p, Nearest),
                "log_sigmoid" => x.checked_log_sigmoid(p, Nearest),
                "sinh" => x.checked_sinh(p, Nearest),
                "cosh" => x.checked_cosh(p, Nearest),
                "tanh" => x.checked_tanh(p, Nearest),
                "asinh" => x.checked_asinh(p, Nearest),
                "acosh" => x.checked_acosh(p, Nearest),
                "atanh" => x.checked_atanh(p, Nearest),
                "si" => x.checked_si(p, Nearest),
                "ci" => x.checked_ci(p, Nearest),
                "cin" => x.checked_cin(p, Nearest),
                "shi" => x.checked_shi(p, Nearest),
                "chi" => x.checked_chi(p, Nearest),
                "ei" => x.checked_ei(p, Nearest),
                "e1" => x.checked_e1(p, Nearest),
                "fresnel_c" => x.checked_fresnel_c(p, Nearest),
                "fresnel_s" => x.checked_fresnel_s(p, Nearest),
                "coshm1" => x.checked_coshm1(p, Nearest),
                "sinhc" => x.checked_sinhc(p, Nearest),
                "tanhc" => x.checked_tanhc(p, Nearest),
                "asinhc" => x.checked_asinhc(p, Nearest),
                "sin" => x.checked_sin(p, Nearest),
                "cos" => x.checked_cos(p, Nearest),
                "cosm1" => x.checked_cosm1(p, Nearest),
                "tan" => x.checked_tan(p, Nearest),
                "sinpi" => x.checked_sinpi(p, Nearest),
                "cospi" => x.checked_cospi(p, Nearest),
                "cospi_m1" => x.checked_cospi_m1(p, Nearest),
                "sinc" => x.checked_sinc(p, Nearest),
                "sincpi" => x.checked_sincpi(p, Nearest),
                "asin" => x.checked_asin(p, Nearest),
                "acos" => x.checked_acos(p, Nearest),
                "atan" => x.checked_atan(p, Nearest),
                "atan2" => x.checked_atan2(&arg(1), p, Nearest),
                "hypot" => x.checked_hypot(&arg(1), p, Nearest),
                _ => unreachable!(),
            };
            result.map_err(|e| format!("{name}: {e}"))?
        }
    };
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
