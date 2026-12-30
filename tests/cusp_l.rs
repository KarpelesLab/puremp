//! References from direct integration with mpmath 1.4.1 at 96 decimal
//! digits. With y = exp(t), integrate eta(i*y)^24 * exp(s*t) on [-5,5]
//! by Gauss-Legendre quadrature. For E4 or E6 use Jacobi theta constants.
//! The quadrature uses neither reflection nor incomplete gamma values.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error, Float, Int, Rational,
    RoundingMode::{self, *},
    lfunctions::{LevelOneCuspForm, ModularFormBasis, QExpansion},
};

const MODES: [(u64, RoundingMode); 5] = [
    (8, TowardZero),
    (39, AwayFromZero),
    (61, TowardNegative),
    (109, TowardPositive),
    (171, Nearest),
];

fn reference(text: &str, p: u64, mode: RoundingMode) -> Float {
    Float::from_rational(&text.parse::<Rational>().unwrap(), p, mode)
}

#[test]
fn discriminant_values_and_reflection() {
    let delta = LevelOneCuspForm::discriminant();
    assert_eq!(delta.weight(), 12);
    assert_eq!(delta.root_number(), 1);
    let ordinary = [
        "0.03744128126851554173877031584118087052304985858289441122206705596671646204216622565768",
        "0.1463745420912659894130009132749962159070673841906212010455978545771230507764537970475",
        "0.3152415658809930842869379384159594562505197980730696570682675612846143382122013943234",
        "0.501617647510902215168742991995286352268053510703830893382767353317606585416745440553",
        "0.6667091884340036438261302216710026137585103367243406113766289588901902897341202018627",
        "0.7921228386460305693559448904867358381519107942789053118415402936580026289754959141254",
        "0.8773541253886609164532184375607212211208914997481138630638221764484643147977873777239",
        "0.930707030298126094202932748710858646123879737307749673511930226210505433982137836426",
        "0.96212645969442586326631684174106229493512500847118759517653308656650090144880861135",
        "0.9798090882512205158576210090513787718042034052766065684141392818873371467402592714437",
        "0.9894329131003375995553678338176071951029961338552962762131122311922495996691235113152",
    ];
    let completed = [
        "0.005958964989578237853835564415810977324650617764375799140686972050076125225496911979755",
        "0.003707710464948065294503213872950114362391823326823677758160596232040451701657745442168",
        "0.00254175605419664343024714506871937366131702276245906000383623313987814971038170751729",
        "0.001931099200493784007553757225494851230412407982720665499041977204187735261280075751129",
        "0.001633986034840699348016021829891025925132371775866538573894721304207381956673954832544",
        "0.001544879360395027206043005780395880984329926386176532399233581763350188209024060600903",
    ];
    for (p, mode) in MODES {
        let values = delta.checked_critical_values(p, mode).unwrap();
        let full = delta.checked_completed_critical_values(p, mode).unwrap();
        assert_eq!(values.len(), 11);
        assert_eq!(full.len(), 11);
        for s in 1..=11 {
            assert_eq!(values[s - 1], reference(ordinary[s - 1], p, mode));
            assert_eq!(
                full[s - 1],
                reference(completed[s.min(12 - s) - 1], p, mode)
            );
            assert_eq!(full[s - 1], full[11 - s]);
        }
        assert_eq!(values[5], delta.checked_l(6, p, mode).unwrap());
        assert_eq!(full[10], delta.checked_completed_l(11, p, mode).unwrap());
    }
}

#[test]
fn other_weights_and_forced_zero() {
    for (weight, j, s, l, completed) in [
        (
            18,
            1,
            1,
            "-3.531648305498275279712153452533590698267793997314324813426182323956197739383460128336",
            "-0.5620792850821665955922702279362810807878504291756737316272319170273777950067114702911",
        ),
        (
            18,
            1,
            8,
            "-0.882886075198155063144990862559388663559005207875589217148546191281958235781693375378",
            "-0.001831876775870191761728449282080292356762798305705605337526709849078855942903418903649",
        ),
        (
            18,
            1,
            10,
            "0.4840964607464567576980081341378948207539273494669822535137714717344182819972705562589",
            "0.001831876775870191761728449282080292356762798305705605337526709849078855942903418903649",
        ),
        (
            18,
            1,
            17,
            "0.9959459006372951149496162103003107497713778335046674740676706435077194670427094808238",
            "0.5620792850821665955922702279362810807878504291756737316272319170273777950067114702911",
        ),
        (
            16,
            1,
            5,
            "2.678347744771847210117702340669464013950499122577150763838792450833101453800724549115",
            "0.006564155537864602877543295761358603340956264862527172945012911819632640334909703414861",
        ),
        (
            24,
            2,
            7,
            "0.002214122128170126721957628926444618117208751386791580663333448507279608164929796799152",
            "0.000004123585371253688013155344418319745202581262453731034078045699767690558953995100147471",
        ),
        (
            24,
            2,
            12,
            "0.0001880608718959693530903651753749027568436052313577130511878421940396035926947605822879",
            "0.000001982876852637264638124758543818171835497596149224440719133965946162969655677984036817",
        ),
    ] {
        let basis = ModularFormBasis::new(weight, j).unwrap();
        let form = basis.cusp_form(&basis.forms()[j]).unwrap();
        let sign = if weight == 18 { -1 } else { 1 };
        assert_eq!(form.root_number(), sign);
        let p = 142;
        assert_eq!(
            form.checked_l(s, p, Nearest).unwrap(),
            reference(l, p, Nearest)
        );
        let v = form.checked_completed_l(s, p, Nearest).unwrap();
        assert_eq!(v, reference(completed, p, Nearest));
        let reflected = form.checked_completed_l(weight - s, p, Nearest).unwrap();
        assert_eq!(reflected, if sign > 0 { v } else { v.neg() });
    }
    let basis = ModularFormBasis::new(18, 10).unwrap();
    let form = basis.cusp_form(&basis.forms()[1]).unwrap();
    for (p, mode) in MODES {
        let central = form.checked_l(9, p, mode).unwrap();
        assert!(central.is_zero() && !central.is_sign_negative());
        let values = form.checked_completed_critical_values(p, mode).unwrap();
        assert!(values[8].is_zero() && !values[8].is_sign_negative());
        assert!(values[0].is_sign_negative());
        assert!(!values[16].is_sign_negative());
    }
}

#[test]
fn exact_basis_reconstruction_and_scaling() {
    let delta = LevelOneCuspForm::discriminant();
    let basis = ModularFormBasis::new(12, 10).unwrap();
    let leading = QExpansion::new(1, vec![Rational::ONE]).unwrap();
    let recovered = basis.cusp_form(&leading).unwrap();
    assert_eq!(delta, recovered);
    assert_eq!(
        recovered.q_expansion(100).unwrap(),
        QExpansion::discriminant(100).unwrap()
    );
    let scale = Rational::new(-Int::ONE, Int::ONE.mul_2k(4096));
    let scaled = basis.cusp_form(&leading.scale(&scale).unwrap()).unwrap();
    let v = delta.checked_l(3, 96, TowardPositive).unwrap();
    assert_eq!(
        scaled.checked_l(3, 96, TowardNegative).unwrap(),
        v.neg().ldexp(-4096)
    );

    let basis = ModularFormBasis::new(24, 20).unwrap();
    let f = basis
        .compose(&[
            Rational::ZERO,
            "2/3".parse().unwrap(),
            "-11/7".parse().unwrap(),
        ])
        .unwrap();
    let form = basis.cusp_form(&f.truncate(2).unwrap()).unwrap();
    assert_eq!(form.q_expansion(20).unwrap(), f);
    assert_eq!(
        form.q_expansion(0).unwrap().coefficients(),
        [Rational::ZERO]
    );
    let direct = form.checked_critical_values(83, Nearest).unwrap();
    assert_eq!(direct[6], form.checked_l(7, 83, Nearest).unwrap());
    let zero = basis.cusp_form(&f.sub(&f).unwrap()).unwrap();
    assert!(
        zero.checked_critical_values(32, TowardNegative)
            .unwrap()
            .iter()
            .all(Float::is_zero)
    );
}

#[test]
fn rejects_invalid_weight_non_cusp_terms_and_insufficient_precision() {
    let one = QExpansion::new(0, vec![Rational::ONE]).unwrap();
    let zero = QExpansion::new(0, vec![Rational::ZERO]).unwrap();
    for k in [0, 1, 3, 5] {
        assert_eq!(
            ModularFormBasis::new(k, 0).unwrap().cusp_form(&zero),
            Err(Error::Domain)
        );
    }
    let basis = ModularFormBasis::new(12, 20).unwrap();
    assert_eq!(basis.cusp_form(&one), Err(Error::Domain));
    assert_eq!(
        basis.cusp_form(&QExpansion::eisenstein(12, 20).unwrap()),
        Err(Error::Domain)
    );
    let incorrect = QExpansion::new(1, vec![Rational::ONE, Rational::ZERO]).unwrap();
    assert_eq!(basis.cusp_form(&incorrect), Err(Error::Domain));
    let huge = QExpansion::new(1, vec![Rational::from(Int::ONE.mul_2k(65536))]).unwrap();
    let huge = basis.cusp_form(&huge).unwrap();
    assert_eq!(huge.checked_l(6, 32, Nearest), Err(Error::ResourceLimit));
    let delta = LevelOneCuspForm::discriminant();
    for s in [0, 12, 13, u32::MAX] {
        assert_eq!(delta.checked_l(s, 53, Nearest), Err(Error::Domain));
        assert_eq!(
            delta.checked_completed_l(s, 53, Nearest),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        delta.checked_critical_values(0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        delta.checked_completed_critical_values(u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(delta.q_expansion(8193), Err(Error::ResourceLimit));
}

#[test]
fn cancellation_in_a_rational_combination() {
    // Independent direct quadrature at 130 decimal digits. The first
    // 42 significant digits of Λ(E₄³ Δ,12) / Λ(Δ²,12) are used as a
    // rational coefficient, forcing the initial enclosure to refine.
    let ratio: Rational = "11196.7554864080576826158114479791510376771"
        .parse()
        .unwrap();
    let basis = ModularFormBasis::new(24, 2).unwrap();
    let combination = basis
        .compose(&[Rational::ZERO, Rational::ONE, -ratio])
        .unwrap();
    let f = basis.cusp_form(&combination).unwrap();
    let expected = concat!(
        "-0.0000000000000000000000000000000000000000000",
        "340328966430460848292289744038015919692890594587796768114846035818425327091125554970863"
    );
    for (p, mode) in MODES {
        let value = f.checked_completed_l(12, p, mode).unwrap();
        assert_eq!(value, reference(expected, p, mode));
    }
}

#[test]
fn isolated_basis_vectors_match_full_expansions_at_every_precision() {
    for k in [12, 18, 24, 26, 36, 40, 54, 68, 82, 124, 256, 512] {
        let basis = ModularFormBasis::new(k, 70).unwrap();
        let last = basis.dimension() - 1;
        for j in [1, last.div_ceil(2), last] {
            let vector = &basis.forms()[j];
            let form = basis
                .cusp_form(&vector.truncate(last as i32).unwrap())
                .unwrap();
            for n in [j - 1, j, 69, 70] {
                assert_eq!(
                    form.q_expansion(n).unwrap(),
                    vector.truncate(n as i32).unwrap(),
                    "k={k} j={j} n={n}"
                );
            }
            let c: Rational = "-3/11".parse().unwrap();
            let scaled = basis.cusp_form(&vector.scale(&c).unwrap()).unwrap();
            assert_eq!(scaled.q_expansion(70).unwrap(), vector.scale(&c).unwrap());
        }
    }
}
