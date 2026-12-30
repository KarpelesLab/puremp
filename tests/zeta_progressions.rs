//! Independent mpmath 1.4.1 references at 120 decimal digits.
#![cfg(all(feature = "complex", feature = "float"))]
use puremp::{
    Complex, Float, Rational,
    RoundingMode::{self, *},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

fn reference(x: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn long_vertical_shift() {
    let s = Complex::new(f(0.5), f(1000.));
    let p = 197;
    let r = reference(
        "0.356334367194396055074402476711029641875046210906552513734105516142251030554705076405984512207051374",
        p,
        Nearest,
    );
    let i = reference(
        "0.931997831232993665115060432737056074160354801664568016234414120084691846672834553772196834960239005",
        p,
        Nearest,
    );
    assert_eq!(s.checked_zeta(p, Nearest), Ok(Complex::new(r, i)));
}

#[cfg(feature = "lfunctions")]
#[test]
fn character_with_many_residues() {
    let c = puremp::lfunctions::DirichletCharacter::quadratic(101).unwrap();
    let s = Complex::new(f(0.5), f(3.));
    for (p, m) in [(59, TowardNegative), (257, TowardPositive)] {
        // Each component of this L-value is below 0.003 after summing 100 classes.
        let r = reference(
            "-0.002549589183577204709790188177887203081759827542367131890409688076789236152270523353407493240721444774861653872",
            p,
            m,
        );
        let i = reference(
            "0.002555333562928115992170606350035355213462453790363519316915275459081463329656289824075054896566985821302666648",
            p,
            m,
        );
        assert_eq!(c.checked_complex_l(&s, p, m), Ok(Complex::new(r, i)));
        for (x, value) in [
            (
                0.5,
                "0.5442777346413983489028909256172314263303202955735583496960029449409909692406088542526959907269164681922265505",
            ),
            (
                1.,
                "0.5966686680175191435023615918405905865049514689168923192723588322081567503156756528942708507168384110690576303",
            ),
            (
                2.,
                "0.7389776047649024265111900815384898997740044855387006400921073712119318385299107853646697690884639130320748169",
            ),
        ] {
            assert_eq!(c.checked_l(&f(x), p, m), Ok(reference(value, p, m)));
        }
    }
}

#[test]
fn values_and_slopes_at_the_height_limit() {
    let s = Complex::new(f(0.5), f(1024.));
    let third = "1/3".parse::<Rational>().unwrap();
    for (p, mode) in [(113, TowardNegative), (257, TowardPositive)] {
        let pair =
            |x: &str, y: &str| Ok(Complex::new(reference(x, p, mode), reference(y, p, mode)));
        assert_eq!(
            s.checked_zeta_derivative(p, mode),
            pair(
                "-21.43461293945792372325271348393688994606347201730053889636106306868712804248810430248811630476597",
                "2.224096676678820627625835258974443267651677396053423901878966893142055707892662709826231843558023"
            )
        );
        assert_eq!(
            s.checked_hurwitz_zeta_rational(&third, p, mode),
            pair(
                "3.736399516488776708752216534261160893393848753755447370265030201739289203503237498753157952259804",
                "1.151645107952087171325379032907794936146567023461912092184682522314130057856189765792350067300575"
            )
        );
        assert_eq!(
            s.checked_hurwitz_zeta_derivative_rational(&third, p, mode),
            pair(
                "0.9488899833888318661930647752925268493515635039298746754340643681554431710456287273716303428406718",
                "0.9681232754003264516782107035585107394879899356579973367344955097358105909645786779727570389286538"
            )
        );
        #[cfg(feature = "lfunctions")]
        {
            let chi = puremp::lfunctions::DirichletCharacter::quadratic(5).unwrap();
            assert_eq!(
                chi.checked_complex_l(&s, p, mode),
                pair(
                    "-0.1672766863764370919692860608057959473949779079882007084273125199278106297063455531113250518712158",
                    "0.2726316598020321379764157934365181512396277662460598883977137663164881000610685210469726958145123"
                )
            );
            assert_eq!(
                chi.checked_complex_l_derivative(&s, p, mode),
                pair(
                    "2.757448047090783438147543692849739341370220226059439684309331955651130528023705866228799484936867",
                    "0.4341563831479462744603015667461790787251352682338091893043220933835425146627473482583016720502126"
                )
            );
        }
    }
}

#[test]
fn hurwitz_derivative_with_a_nondyadic_base() {
    let offset = "41/131".parse().unwrap();
    for (x, re, im) in [
        (
            0.,
            "29.920098002031689094130781495741985921928442729989616309091214075799144695729407179",
            "-36.589120833723490865139582371783923672545898682402071172641880348298655604582897314",
        ),
        (
            0.25,
            "6.7191701220579762764457647305392066062757429670103719259298994381661385843313604124",
            "-12.466662353579124126004484130681542143303129334667882133651067526041915484052675823",
        ),
        (
            0.5,
            "0.75533921203866843144177638639104671386475799995242199672512353398714996855832046226",
            "-6.2009652568550260346821978963778954934989424418942236039048955378721265509927265781",
        ),
        (
            1.,
            "-1.398879677172747613469264215966543818769901808912438389385289958047775662942621312",
            "-4.7310967973392358557232450069427916729512157044629692054698142172537518552763580438",
        ),
    ] {
        let s = Complex::new(f(x), f(-1024.));
        for (p, mode) in [(79, TowardNegative), (183, TowardPositive)] {
            let expected = Complex::new(reference(re, p, mode), reference(im, p, mode));
            assert_eq!(
                s.checked_hurwitz_zeta_derivative_rational(&offset, p, mode),
                Ok(expected)
            );
        }
    }
}

#[test]
fn regularized_improper_shifts_at_large_heights() {
    for (x, y, a, value, slope) in [
        (
            0.5,
            -64.,
            "7/6",
            (
                "-2.1697398300879243217703956224248168841238184383237197093653345306927274760946108504856",
                "-1.9481109785152373750308784367439838667317263378643990377516863790930953548803253909769",
            ),
            (
                "3.3276739197445278756332553463492855713246792756185979041999093722095543456835800395398",
                "1.8458704983783401877703247923580965479256637447110188363142731507073038206542653495334",
            ),
        ),
        (
            0.25,
            1023.75,
            "8",
            (
                "8.149208234852278272048932068580155618581878931712975329059810810203599908944627352886",
                "10.339752607943517040261158076569677083704700487738982936634069731055010383600432282374",
            ),
            (
                "-30.050590180189272852847815076968154811146696099120780910802332528028946194745483487243",
                "-41.071102464342185840755732244328793513926914149459377334651343586320483598966393665206",
            ),
        ),
    ] {
        let s = Complex::new(f(x), f(y));
        let offset = a.parse().unwrap();
        for (p, mode) in [(73, TowardNegative), (157, TowardPositive)] {
            let expected =
                |(re, im)| Ok(Complex::new(reference(re, p, mode), reference(im, p, mode)));
            assert_eq!(
                s.checked_hurwitz_zeta_regularized_rational(&offset, p, mode),
                expected(value)
            );
            assert_eq!(
                s.checked_hurwitz_zeta_regularized_derivative_rational(&offset, p, mode),
                expected(slope)
            );
        }
    }
}
