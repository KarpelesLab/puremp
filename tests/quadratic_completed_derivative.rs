//! Independent Hurwitz sums with mpmath 1.4.1 at 130 decimal digits.
//! Endpoint expansions use 260 digits and vertical displacements of 2^−170.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Rational, Ring,
    RoundingMode::{self, *},
    lfunctions::QuadraticZeta,
};

const P: u64 = 121;
const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];
fn f(x: f64) -> Float {
    Float::from_f64(x, 64, Nearest)
}
fn exact(x: &str, mode: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), P, mode)
}
fn opposite(mode: RoundingMode) -> RoundingMode {
    match mode {
        TowardNegative => TowardPositive,
        TowardPositive => TowardNegative,
        _ => mode,
    }
}

#[test]
fn slopes_and_reflection() {
    for (d, x, y, completed, xi) in [
        (
            -4,
            -2.0,
            0.0,
            (
                "0.05321793448550129161407815828677680339072500557093888539061562767857429985275",
                "0",
            ),
            (
                "-0.21598897878086933934518370061199771194188319964358924438823797800860153975",
                "0",
            ),
        ),
        (
            5,
            -2.0,
            0.0,
            (
                "0.1009239946555558398118180708288931143743376032201711976664754413177436953393",
                "0",
            ),
            (
                "-0.4247353934267724902334480810189147589852708835705106025695166132419741209142",
                "0",
            ),
        ),
        (
            8,
            0.5,
            2.0,
            (
                "0.0",
                "-0.3453022364734902655726184123752530116873836469266669241761276215559819875276",
            ),
            (
                "0.0",
                "0.2878031586097909989403143119516086135082225569477662002635212660387875452285",
            ),
        ),
        (
            -7,
            -2.25,
            1.5,
            (
                "-0.03535763475693140499081752527491854496564997757643901475846060801364981799536",
                "0.1498708900118562133093244266156808904883154038520933478536017644497112907542",
            ),
            (
                "-0.06277985252657202008951936518977999760874091883224254831654188638099113646357",
                "0.9329802035300654295400802929835934900790876672854125439396648595125962172438",
            ),
        ),
        (
            5,
            1.0,
            0.0009765625,
            (
                "1009175.308353450029327998967285078460234147621586999829044742487107242076606",
                "-0.001870511435063953563930618386487683863802658154857888464470013967037316362282",
            ),
            (
                "0.04878244373023880522891897201922572931652708379559748667536200753751986703138",
                "0.00009975591921150996702888633943193132536336574181154613339805897693831328416493",
            ),
        ),
    ] {
        let field = QuadraticZeta::new(d).unwrap();
        let s = Complex::new(f(x), f(y));
        let t = Complex::new(f(1. - x), f(-y));
        for m in MODES {
            let value = |(x, y)| Complex::new(exact(x, m), exact(y, m));
            let a = value(completed);
            let b = value(xi);
            assert_eq!(
                field.checked_completed_zeta_derivative(&s, P, m),
                Ok(a.clone())
            );
            assert_eq!(field.checked_xi_derivative(&s, P, m), Ok(b.clone()));
            assert_eq!(
                field.checked_completed_zeta_derivative(&t, P, opposite(m)),
                Ok(a.neg())
            );
            assert_eq!(field.checked_xi_derivative(&t, P, opposite(m)), Ok(b.neg()));
        }
    }
}

#[test]
fn endpoint_and_diagonal_expansions() {
    for (d, v0, v2, twice_v3, slope, second) in [
        (
            -4,
            "0.5",
            "0.5023054356590586464610539233410198824920309714309935637240364048769364389542",
            "-0.9952589007606531152710553797194077943006703127637451819905509171698445631647",
            "0.02521992473197849956134731870650095169655974250990376201860632667002136494598",
            "0.05274528512301564558374856075402178588515045645080108776124905821697916884612",
        ),
        (
            5,
            "0.9624236501192068949955178268487368462703686687713210393220363376803277352164",
            "0.96700880683137256043050473355696667719276940245656681605034401307976540918",
            "-1.915407380308507860874965138829650718736720585840563707775766432331917745232",
            "0.04878245704131403922010090064886247770173821168522448332343391460792290279376",
            "0.1021500707947937438751887080059547863258771570556947433751755046152834795511",
        ),
    ] {
        let field = QuadraticZeta::new(d).unwrap();
        let t = f(1.).checked_ldexp(-12000).unwrap();
        let s = Complex::new(f(1.), t.clone());
        let diagonal = Complex::new(t.clone(), t.clone());
        let center = Complex::new(f(0.5), f(0.));
        let zero = Complex::new(f(0.), f(0.));
        let one = Complex::new(f(1.), f(0.));
        for m in MODES {
            let mut residue = exact(v0, m);
            let mut lead = exact(v0, opposite(m)).neg().checked_ldexp(-1).unwrap();
            if d == -4 {
                // v₀ = 1/2 exactly. v₂ > 0 moves the vertical real
                // part up, while 2v₃ < 0 moves the diagonal imaginary
                // part down after reflection.
                if matches!(m, TowardPositive | AwayFromZero) {
                    residue = residue.next_up();
                }
                if matches!(m, TowardNegative | AwayFromZero) {
                    lead = lead.next_down();
                }
            }
            let v = field.checked_completed_zeta_derivative(&s, P, m).unwrap();
            assert_eq!(v.re.checked_ldexp(-24000).unwrap(), residue);
            assert_eq!(v.im.checked_ldexp(12000).unwrap(), exact(twice_v3, m));
            let v = field
                .checked_completed_zeta_derivative(&diagonal, P, m)
                .unwrap();
            assert_eq!(v.re, exact(v2, opposite(m)).neg());
            assert_eq!(v.im.checked_ldexp(-24000).unwrap(), lead);
            let v = field.checked_xi_derivative(&s, P, m).unwrap();
            assert_eq!(v.re, exact(slope, m));
            assert_eq!(v.im.checked_ldexp(12000).unwrap(), exact(second, m));
            let v = field.checked_xi_derivative(&diagonal, P, m).unwrap();
            assert_eq!(v.re, exact(slope, opposite(m)).neg());
            assert_eq!(v.im.checked_ldexp(12000).unwrap(), exact(second, m));
            assert_eq!(
                field.checked_xi_derivative(&one, P, m).unwrap().re,
                exact(slope, m)
            );
            assert_eq!(
                field.checked_xi_derivative(&zero, P, m).unwrap().re,
                exact(slope, opposite(m)).neg()
            );
            assert!(
                field
                    .checked_xi_derivative(&center, P, m)
                    .unwrap()
                    .is_zero()
            );
            assert!(
                field
                    .checked_completed_zeta_derivative(&center, P, m)
                    .unwrap()
                    .is_zero()
            );
        }
        for x in [zero, one] {
            assert_eq!(
                field.checked_completed_zeta_derivative(&x, P, Nearest),
                Err(Error::Domain)
            );
            assert_eq!(
                field.checked_xi_derivative(&x, 0, Nearest),
                Err(Error::Domain)
            );
        }
        assert_eq!(
            field.checked_xi_derivative(&Complex::new(f(257.), f(0.)), P, Nearest),
            Err(Error::ResourceLimit)
        );
    }
}
