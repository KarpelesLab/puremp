//! Exact rational calculator with an optional floating-point mode.
//! Read a session from standard input or evaluate an expression with `-e`.
//! See `docs/cli.md` for operators, functions and examples.

use std::io::{self, BufRead, IsTerminal, Write};
use std::process::ExitCode;

use puremp::{Int, Rational};

mod eval;
mod functions;

use eval::{Env, eval_line, expression};

struct Session {
    env: Env,
    base: u32,
    places: Option<u32>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut session = Session {
        env: Env::new(),
        base: 10,
        places: None,
    };
    let mut args = std::env::args().skip(1);
    let mut eval = None;
    let mut digits = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--functions" => {
                functions::list("");
                return Ok(());
            }
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            "--version" | "-V" => {
                println!("puremp {}", puremp::VERSION);
                return Ok(());
            }
            "--base" => session.base = radix(&args.next().ok_or("--base needs a radix")?)?,
            "--approx" => {
                session.places = Some(places(
                    &args.next().ok_or("--approx needs a decimal place count")?,
                )?)
            }
            "--eval" | "-e" => {
                if eval.is_some() {
                    return Err("supply only one expression with --eval".into());
                }
                eval = Some(args.next().ok_or("--eval needs an expression")?);
            }
            "--pi-digits" | "--pi-hex" | "--pi-hex-block" => {
                if digits.is_some() {
                    return Err("supply only one pi digit command".into());
                }
                let count = if arg == "--pi-hex-block" { 2 } else { 1 };
                digits = Some((arg, args.by_ref().take(count).collect::<Vec<_>>()));
            }
            _ => return Err(format!("unknown option `{arg}` (try --help)")),
        }
    }
    if let Some((option, values)) = digits {
        if eval.is_some() {
            return Err("choose either --eval or a pi digit command".into());
        }
        println!(
            "{}",
            pi_digits(&option[2..], values.iter().map(String::as_str))?
        );
        return Ok(());
    }
    if let Some(text) = eval {
        let value = expression(&text, &session.env, session.places)?;
        println!("{}", session.format(&value));
        return Ok(());
    }
    let stdin = io::stdin();
    let interactive = stdin.is_terminal();
    if interactive {
        println!(
            "puremp {} — arbitrary-precision calculator",
            puremp::VERSION
        );
        println!("Type an expression, `name = expr`, or `:help`.");
    }
    let mut lines = stdin.lock().lines();
    loop {
        if interactive {
            print!("puremp> ");
            io::stdout().flush().map_err(|e| e.to_string())?;
        }
        let Some(line) = lines.next() else {
            break;
        };
        let line = line.map_err(|e| e.to_string())?;
        match session.input(line.trim()) {
            Ok(true) => break,
            Ok(false) => {}
            Err(msg) => println!("error: {msg}"),
        }
    }
    if interactive {
        println!();
    }
    Ok(())
}

fn radix(text: &str) -> Result<u32, String> {
    text.parse()
        .ok()
        .filter(|b| (2..=62).contains(b))
        .ok_or_else(|| "expected a radix from 2 through 62".into())
}

fn places(text: &str) -> Result<u32, String> {
    #[cfg(not(feature = "float"))]
    {
        let _ = text;
        Err("approximate mode requires the float feature".into())
    }
    #[cfg(feature = "float")]
    {
        text.parse()
            .ok()
            .filter(|&d| d <= 100_000)
            .ok_or_else(|| "expected 0 through 100000 decimal places".into())
    }
}

// Digit strings have a fixed radix and width, independent of the
// session's rational formatting and approximate precision.
fn pi_digits<'a>(name: &str, args: impl Iterator<Item = &'a str>) -> Result<String, String> {
    #[cfg(not(feature = "float"))]
    {
        let _ = args;
        Err(format!("{name} requires the float feature"))
    }
    #[cfg(feature = "float")]
    {
        use puremp::Float;
        let count = |s: &str| {
            s.parse::<u32>()
                .map_err(|_| format!("{name} expects a nonnegative digit count fitting u32"))
        };
        let mut args = args;
        match (name, args.next(), args.next(), args.next()) {
            ("pi-digits", Some(n), None, None) => Float::pi_digits(count(n)?),
            ("pi-hex", Some(n), None, None) => Float::pi_hex_digits(count(n)?),
            ("pi-hex-block", Some(offset), Some(n), None) => {
                let offset = offset
                    .parse::<u64>()
                    .map_err(|_| "pi-hex-block expects a nonnegative offset fitting u64")?;
                Float::pi_hex_block(offset, count(n)?)
            }
            ("pi-hex-block", ..) => return Err("pi-hex-block needs OFFSET COUNT".into()),
            _ => return Err(format!("{name} needs one digit count")),
        }
        .map_err(|e| format!("{name}: {e}"))
    }
}

impl Session {
    fn format(&self, value: &Rational) -> String {
        if let Some(places) = self.places {
            return value.to_decimal_string(places);
        }
        if value.is_integer() {
            let mut out = String::new();
            value
                .numerator()
                .write_radix(&mut out, self.base)
                .expect("valid radix and string writer");
            out
        } else {
            value.to_string()
        }
    }

    // True asks the reader to leave the session.
    fn input(&mut self, line: &str) -> Result<bool, String> {
        let Some(command) = line.strip_prefix(':') else {
            if let Some(value) = eval_line(line, &mut self.env, self.places)? {
                println!("{}", self.format(&value));
            }
            return Ok(false);
        };
        let command = command.trim();
        let (name, arg) = command
            .split_once(char::is_whitespace)
            .map_or((command, ""), |(n, a)| (n, a.trim()));
        match name {
            "quit" | "exit" | "q" if arg.is_empty() => return Ok(true),
            "help" | "h" if arg.is_empty() => print_help(),
            "functions" => functions::list(arg),
            "vars" if arg.is_empty() => {
                if self.env.is_empty() {
                    println!("(no variables bound)");
                }
                for (key, value) in &self.env {
                    println!("{key} = {}", self.format(value));
                }
            }
            "clear" if arg.is_empty() => self.env.clear(),
            "base" => self.base = radix(arg)?,
            "pi-digits" | "pi-hex" | "pi-hex-block" => {
                println!("{}", pi_digits(name, arg.split_whitespace())?);
            }
            "approx" => self.places = Some(places(if arg.is_empty() { "20" } else { arg })?),
            "exact" if arg.is_empty() => self.places = None,
            "cf" => {
                let x = expression(arg, &self.env, self.places)?;
                let terms = x
                    .continued_fraction()
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>();
                println!("[{}]", terms.join(", "));
            }
            "factor" => {
                let n = eval::as_int(&expression(arg, &self.env, self.places)?, ":factor")?;
                if n.is_zero() {
                    return Err("zero has no prime factorization".into());
                }
                let mut terms = Vec::new();
                if n.is_negative() {
                    terms.push(String::from("-1"));
                }
                if n == Int::ONE {
                    terms.push(String::from("1"));
                }
                for (prime, e) in n.factor_exponents() {
                    terms.push(if e == 1 {
                        prime.to_string()
                    } else {
                        format!("{prime}^{e}")
                    });
                }
                println!("{}", terms.join(" * "));
            }
            _ => return Err(format!("unknown command `:{command}` (try :help)")),
        }
        Ok(false)
    }
}

fn print_help() {
    println!("puremp [--base RADIX] [-e EXPR]");
    println!("  -e, --eval EXPR       evaluate once and exit");
    println!("  --functions           list all function signatures");
    println!("  :functions [prefix]   list matching functions in the calculator");
    println!("  -h, --help            show this help");
    println!("  -V, --version         show the version");
    println!("  Read expressions and assignments from stdin when -e is omitted.");
    println!("  Operators             + - * / % **, parentheses, unary + and -");
    println!("  Literals              42  1.5  2e-6  0xFF  0b101  0o77");
    println!("  Rational              abs sign floor ceil trunc round frac recip num den");
    println!("                        min max approx cf sqrt");
    #[cfg(feature = "poly")]
    {
        println!("  Polynomials           real_root_count count_real_roots_in has_all_roots_in");
        println!("                        count_real_roots_at_most count_real_roots_greater_than");
        println!("                        tarski_query real_root_sign");
    }
    #[cfg(all(feature = "poly", feature = "float"))]
    println!("                        real_root (approximate mode)");
    println!("  Integer               gcd lcm isqrt iroot fact binom fib lucas");
    println!("  Number theory         isprime nextprime prevprime phi mu tau sigma lambda");
    println!("  Exact sums            power_sum bernoulli euler_number");
    println!("                        bernoulli_polynomial euler_polynomial");
    println!("  Special values        gamma zeta hurwitz_zeta dirichlet_eta dirichlet_beta");
    #[cfg(feature = "lfunctions")]
    {
        println!("  Arithmetic sums       mertens euler_phi_summatory divisor_count_summatory");
        println!(
            "                        divisor_sigma_summatory squarefree_count power_free_count"
        );
        println!("  Characters            character_count character_orthogonality quadratic_l");
        println!("  Periodic series       periodic_l periodic_l_derivative periodic_l_residue");
        println!("  Euler factors         euler_coefficient euler_power_sum euler_is_pure");
        println!("  Modular forms         ramanujan_tau j_coefficient eisenstein_coefficient");
        println!("                        partitions sums_of_squares cusp_hecke_trace");
        println!("                        cusp_eigenvalue cusp_eigenform_coefficient");
    }
    println!("  Modular               mod modinv modpow sqrtmod crt order primitive_root");
    println!("                        jacobi kronecker");
    #[cfg(feature = "float")]
    {
        println!("  --pi-digits N         truncate pi after N decimal places");
        println!("  --pi-hex N            truncate pi after N hexadecimal places");
        println!("  --pi-hex-block OFFSET COUNT");
        println!(
            "                        print COUNT hex digits from fractional offset OFFSET (zero-based)"
        );
        println!("  :pi-digits N, :pi-hex N, :pi-hex-block OFFSET COUNT");
        println!("                        same digit commands in the calculator");
        println!("  Exact constants       best_pi(max_den), best_<constant>(max_den)");
        println!("                        verify_machin(a0, n1, a1, ...)");
        println!("  --approx PLACES       enable decimal output and real functions");
        println!("  :approx [places]      enable approximate mode (default 20 decimal places)");
        println!(
            "  Real constants        pi() tau() sqrt_pi() inv_pi() pi_machin() pi_chudnovsky()"
        );
        println!("                        e() ln2() euler_gamma() catalan() golden_ratio()");
        println!("                        apery() glaisher() khinchin()");
        println!("  Real functions        sqrt hypot exp exp2 exp10");
        println!(
            "                        pow powi pow_ratio rootn expm1 expm1mx exp2m1 exp10m1 exprel"
        );
        println!("                        ln log2 log10 log1p log2p1 log10p1 log1pmx");
        println!("                        sin cos tan asin acos atan atan2 sinc cosm1 (radians)");
        println!("                        sinpi cospi sincpi cospi_m1 (half turns)");
        println!("                        sinh cosh tanh asinh acosh atanh");
        println!("                        si ci cin shi chi ei e1 fresnel_c fresnel_s");
        println!("                        coshm1 sinhc tanhc asinhc");
        println!("                        sigmoid softplus log_sigmoid logit");
        println!("                        silu silu_derivative gelu gelu_derivative");
        println!("                        sigmoid_derivative binary_cross_entropy_with_logits");
    }
    println!("  :exact                return to exact rational output");
    println!("  :base <n>             set the integer output radix (2..=62)");
    println!("  :factor <expr>        factor an integer");
    println!("  :cf <expr>            print continued fraction terms");
    println!("  name = <expr>         bind a variable");
    println!("  :vars / :clear        list or remove all bindings");
    println!("  :help / :quit         show help or exit");
}
