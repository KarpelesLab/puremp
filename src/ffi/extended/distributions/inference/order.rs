//! Order queries use existing row-major matrix handles as sample vectors.
use super::*;
use crate::{
    Matrix,
    stats::{Empirical, KendallCounts, QuantileMethod, TieMethod},
};

handle!(
    PurempEmpirical,
    Empirical,
    puremp_empirical_free,
    "Sorted, immutable copy of a nonempty sample."
);
handle!(
    PurempKendall,
    KendallCounts,
    puremp_kendall_free,
    "Exact counts for rank association."
);

fn rule(method: c_int) -> Option<QuantileMethod> {
    Some(match method {
        0 => QuantileMethod::Linear,
        1 => QuantileMethod::Lower,
        2 => QuantileMethod::Higher,
        3 => QuantileMethod::Nearest,
        4 => QuantileMethod::Midpoint,
        5 => QuantileMethod::InvertedCdf,
        _ => return None,
    })
}

fn mode(rounding: c_int) -> Option<RoundingMode> {
    (0..=4)
        .contains(&rounding)
        .then(|| rounding_from_c(rounding))
}

operation! {
    /// Quantiles of all observations in row-major order, with the shape of the probability matrix.
    fn puremp_fmatrix_quantiles(a:PurempFMatrix, qs:PurempFMatrix; method:c_int, precision:u64, rounding:c_int)->PurempFMatrix {
        let data = stats::checked_quantiles(a.as_slice(), qs.as_slice(), rule(method)?, precision, mode(rounding)?).ok()?;
        Matrix::try_new(qs.rows(),qs.cols(),data)
    }
}
operation! {
    /// One-based ranks across the entire matrix, retaining the original shape.
    fn puremp_fmatrix_rank_data(a:PurempFMatrix; method:c_int, precision:u64)->PurempFMatrix {
        let ties = match method {
            0 => TieMethod::Average,
            1 => TieMethod::Minimum,
            2 => TieMethod::Maximum,
            3 => TieMethod::Dense,
            4 => TieMethod::Ordinal,
            _ => return None,
        };
        Matrix::try_new(a.rows(), a.cols(), stats::rank_data(a.as_slice(),ties,precision).ok()?)
    }
}
operation! {
    /// Spearman correlation of two equal-length samples.
    fn puremp_fmatrix_spearman_correlation(a:PurempFMatrix, b:PurempFMatrix; precision:u64)->PurempFloat {
        stats::spearman_correlation(a.as_slice(), b.as_slice(), precision).ok()
    }
}
operation! {
    /// Classify each unordered pair, including ties in both columns.
    fn puremp_fmatrix_kendall_counts(a:PurempFMatrix, b:PurempFMatrix)->PurempKendall {
        stats::kendall_counts(a.as_slice(), b.as_slice()).ok()
    }
}
macro_rules! pair_count {
    ($name:ident, $count:ident) => {
        operation! {
            #[doc=concat!("Number of pairs via [`KendallCounts::",stringify!($count),"`].")]
            fn $name(a:PurempKendall)->PurempInt { Some(Int::from_u128(a.$count())) }
        }
    };
}
pair_count!(puremp_kendall_concordant, concordant);
pair_count!(puremp_kendall_discordant, discordant);
pair_count!(puremp_kendall_tied_x, tied_x);
pair_count!(puremp_kendall_tied_y, tied_y);
pair_count!(puremp_kendall_tied_both, tied_both);

macro_rules! query {
    ($name:ident, $type:ident, $method:ident) => {
        operation! {
            #[doc=concat!("Evaluate ",stringify!($method)," to nearest even.")]
            fn $name(a:$type; precision:u64)->PurempFloat { a.$method(precision).ok() }
        }
    };
}
query!(puremp_kendall_tau_a, PurempKendall, tau_a);
query!(puremp_kendall_tau_b, PurempKendall, tau_b);
query!(puremp_kendall_gamma, PurempKendall, gamma);

operation! {
    /// Copies and sorts all entries of the matrix.
    fn puremp_empirical_new(a:PurempFMatrix)->PurempEmpirical { Empirical::new(a.as_slice()).ok() }
}
operation! {
    /// Observations in ascending order as a new column.
    fn puremp_empirical_values(a:PurempEmpirical)->PurempFMatrix {
        Matrix::try_new(a.as_slice().len(),1,a.as_slice().to_vec())
    }
}
operation! {
    /// Sample quantiles with a given rank rule. Preserves the shape of the probabilities.
    fn puremp_empirical_quantiles(a:PurempEmpirical,qs:PurempFMatrix; method:c_int,precision:u64,rounding:c_int)->PurempFMatrix {
        let data = a.checked_quantiles_with(qs.as_slice(),rule(method)?,precision,mode(rounding)?).ok()?;
        Matrix::try_new(qs.rows(),qs.cols(),data)
    }
}
operation! {
    /// Minimum, first quartile, median, third quartile and maximum as a column.
    fn puremp_empirical_five_number_summary(a:PurempEmpirical; precision:u64)->PurempFMatrix {
        Matrix::try_new(5,1,a.five_number_summary(precision).ok()?.into())
    }
}
operation! {
    /// Removes count observations from each end.
    fn puremp_empirical_trimmed_mean(a:PurempEmpirical; count:usize,precision:u64)->PurempFloat {
        a.trimmed_mean(count,precision).ok()
    }
}
query!(puremp_empirical_median, PurempEmpirical, median);
query!(
    puremp_empirical_interquartile_range,
    PurempEmpirical,
    interquartile_range
);
query!(
    puremp_empirical_median_absolute_deviation,
    PurempEmpirical,
    median_absolute_deviation
);
macro_rules! empirical {
    ($name:ident, $method:ident) => {
        operation! {
            #[doc=concat!("Correctly rounded [`Empirical::",stringify!($method),"`].")]
            fn $name(a:PurempEmpirical,x:PurempFloat;precision:u64,rounding:c_int)->PurempFloat {
                a.$method(x,precision,mode(rounding)?).ok()
            }
        }
    };
}
empirical!(puremp_empirical_cdf, checked_cdf);
empirical!(puremp_empirical_sf, checked_sf);
empirical!(puremp_empirical_pmf, checked_pmf);
empirical!(puremp_empirical_quantile, checked_quantile);
empirical!(puremp_empirical_isf, checked_isf);
