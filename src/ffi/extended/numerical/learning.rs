//! Row-wise losses and normalization, scalar derivatives and attention.
use super::*;
use crate::AttentionMask;

macro_rules! value_slope {
    ($name:ident, $method:ident $(, $arg:ident)?) => {
        operation! {
            #[doc = concat!("One row holding both outputs of [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat $(,$arg: PurempFloat)?; p:u64, rounding:c_int) -> PurempFMatrix {
                let (x, y) = a.$method($($arg,)? p, checked_mode(p, rounding)?).ok()?;
                M::try_new(1, 2, alloc::vec![x, y])
            }
        }
    }
}
value_slope!(
    puremp_float_silu_and_derivative,
    checked_silu_and_derivative
);
value_slope!(
    puremp_float_gelu_and_derivative,
    checked_gelu_and_derivative
);
value_slope!(
    puremp_float_binary_cross_entropy_with_logits_and_gradient,
    checked_binary_cross_entropy_with_logits_and_gradient,
    target
);

// Build the result atomically. A failed row discards all preceding rows.
fn rows(
    x: &M,
    y: Option<&M>,
    width: usize,
    mut append: impl FnMut(usize, &[Float], &[Float], &mut Vec<Float>) -> Option<()>,
) -> Option<M> {
    let n = x.cols();
    if n == 0 || y.is_some_and(|v| v.rows() != x.rows() || v.cols() != n) {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(x.rows().checked_mul(width)?).ok()?;
    for (i, a) in x.as_slice().chunks_exact(n).enumerate() {
        let b = y.map_or(&[][..], |v| &v.as_slice()[i * n..(i + 1) * n]);
        append(i, a, b, &mut out)?;
    }
    M::try_new(x.rows(), width, out)
}

macro_rules! vectors {
    ($name:ident, $method:ident $(, direction = $y:ident)? $(, epsilon = $e:ident)?) => {
        operation! {
            #[doc = concat!("Applies [`Float::", stringify!($method), "`] to each row.")]
            fn $name(x: PurempFMatrix $(,$y: PurempFMatrix)? $(,$e: PurempFloat)?;
                p:u64, rounding:c_int) -> PurempFMatrix {
                let m = checked_mode(p, rounding)?;
                rows(x, vectors!(@matrix $($y)?), x.cols(), |_, a, _b, out| {
                    out.extend(Float::$method(a, $(vectors!(@dir $y, _b),)? $($e,)? p, m).ok()?);
                    Some(())
                })
            }
        }
    };
    (@matrix) => { None };
    (@matrix $v:ident) => { Some($v) };
    (@dir $ignore:ident, $b:ident) => { $b };
}

vectors!(puremp_fmatrix_sparsemax, checked_sparsemax);
vectors!(
    puremp_fmatrix_sparsemax_jvp,
    checked_sparsemax_jvp,
    direction = v
);
vectors!(
    puremp_fmatrix_sparsemax_directional_derivative,
    checked_sparsemax_directional_derivative,
    direction = v
);
vectors!(puremp_fmatrix_entmax15, checked_entmax15);
vectors!(
    puremp_fmatrix_entmax15_jvp,
    checked_entmax15_jvp,
    direction = v
);
vectors!(puremp_fmatrix_softmax, checked_softmax);
vectors!(puremp_fmatrix_log_softmax, checked_log_softmax);
vectors!(
    puremp_fmatrix_softmax_jvp,
    checked_softmax_jvp,
    direction = v
);
vectors!(
    puremp_fmatrix_log_softmax_jvp,
    checked_log_softmax_jvp,
    direction = v
);
vectors!(
    puremp_fmatrix_log_softmax_vjp,
    checked_log_softmax_vjp,
    direction = v
);
vectors!(puremp_fmatrix_l2_normalize, checked_l2_normalize);
vectors!(
    puremp_fmatrix_l2_normalize_jvp,
    checked_l2_normalize_jvp,
    direction = v
);
vectors!(
    puremp_fmatrix_layer_norm,
    checked_layer_norm,
    epsilon = epsilon
);
vectors!(
    puremp_fmatrix_layer_norm_jvp,
    checked_layer_norm_jvp,
    direction = v,
    epsilon = epsilon
);
vectors!(puremp_fmatrix_rms_norm, checked_rms_norm, epsilon = epsilon);
vectors!(
    puremp_fmatrix_rms_norm_jvp,
    checked_rms_norm_jvp,
    direction = v,
    epsilon = epsilon
);

operation! {
    /// A column of entropies in nats, one per row of logits.
    fn puremp_fmatrix_softmax_entropy(x:PurempFMatrix; p:u64, rounding:c_int) -> PurempFMatrix {
        let m = checked_mode(p, rounding)?;
        rows(x, None, 1, |_, a, _, out| {
            out.push(Float::checked_softmax_entropy(a, p, m).ok()?);
            Some(())
        })
    }
}
operation! {
    /// Entropy followed by its gradient with respect to each logit.
    fn puremp_fmatrix_softmax_entropy_with_gradient(x:PurempFMatrix; p:u64, rounding:c_int) -> PurempFMatrix {
        let m = checked_mode(p, rounding)?;
        rows(x, None, x.cols().checked_add(1)?, |_, a, _, out| {
            let (h, g) = Float::checked_softmax_entropy_with_gradient(a, p, m).ok()?;
            out.push(h);
            out.extend(g);
            Some(())
        })
    }
}

macro_rules! divergence {
    ($name:ident, $grad:ident, $value:ident, $both:ident) => {
        operation!{
            #[doc=concat!("One column of [`Float::",stringify!($value),"`] values.")]
            fn $name(x:PurempFMatrix,y:PurempFMatrix;p:u64,rounding:c_int)->PurempFMatrix{
                let m=checked_mode(p,rounding)?;
                rows(x,Some(y),1,|_,a,b,out|{
                    out.push(Float::$value(a,b,p,m).ok()?);
                    Some(())
                })
            }
        }
        operation!{
            #[doc=concat!("Rows of [`Float::",stringify!($both),"`], each holding a loss, dx, then dy.")]
            fn $grad(x:PurempFMatrix,y:PurempFMatrix;p:u64,rounding:c_int)->PurempFMatrix{
                let m=checked_mode(p,rounding)?;
                let width=x.cols().checked_mul(2)?.checked_add(1)?;
                rows(x,Some(y),width,|_,a,b,out|{
                    let (loss,dx,dy)=Float::$both(a,b,p,m).ok()?;
                    out.push(loss);
                    out.extend(dx);
                    out.extend(dy);
                    Some(())
                })
            }
        }
    };
}
divergence!(
    puremp_fmatrix_softmax_kl_divergence,
    puremp_fmatrix_softmax_kl_divergence_with_gradients,
    checked_softmax_kl_divergence,
    checked_softmax_kl_divergence_with_gradients
);
divergence!(
    puremp_fmatrix_softmax_jensen_shannon_divergence,
    puremp_fmatrix_softmax_jensen_shannon_divergence_with_gradients,
    checked_softmax_jensen_shannon_divergence,
    checked_softmax_jensen_shannon_divergence_with_gradients
);
divergence!(
    puremp_fmatrix_softmax_squared_hellinger_distance,
    puremp_fmatrix_softmax_squared_hellinger_distance_with_gradients,
    checked_softmax_squared_hellinger_distance,
    checked_softmax_squared_hellinger_distance_with_gradients
);
divergence!(
    puremp_fmatrix_softmax_bhattacharyya_distance,
    puremp_fmatrix_softmax_bhattacharyya_distance_with_gradients,
    checked_softmax_bhattacharyya_distance,
    checked_softmax_bhattacharyya_distance_with_gradients
);
divergence!(
    puremp_fmatrix_softmax_bhattacharyya_coefficient,
    puremp_fmatrix_softmax_bhattacharyya_coefficient_with_gradients,
    checked_softmax_bhattacharyya_coefficient,
    checked_softmax_bhattacharyya_coefficient_with_gradients
);
divergence!(
    puremp_fmatrix_softmax_triangular_discrimination,
    puremp_fmatrix_softmax_triangular_discrimination_with_gradients,
    checked_softmax_triangular_discrimination,
    checked_softmax_triangular_discrimination_with_gradients
);
divergence!(
    puremp_fmatrix_softmax_total_variation_distance,
    puremp_fmatrix_softmax_total_variation_distance_with_gradients,
    checked_softmax_total_variation_distance,
    checked_softmax_total_variation_distance_with_gradients
);

operation! {
    /// A column of cosine similarities, one per pair of rows.
    fn puremp_fmatrix_cosine_similarity(x:PurempFMatrix, y:PurempFMatrix; p:u64, rounding:c_int) -> PurempFMatrix {
        let m = checked_mode(p, rounding)?;
        rows(x, Some(y), 1, |_, a, b, out| {
            out.push(Float::checked_cosine_similarity(a, b, p, m).ok()?);
            Some(())
        })
    }
}
operation! {
    /// Each row holds the cosine similarity and both gradient vectors in input order.
    fn puremp_fmatrix_cosine_similarity_with_gradients(x:PurempFMatrix, y:PurempFMatrix; p:u64, rounding:c_int) -> PurempFMatrix {
        let m = checked_mode(p, rounding)?;
        let width = x.cols().checked_mul(2)?.checked_add(1)?;
        rows(x, Some(y), width, |_, a, b, out| {
            let (c, dx, dy) = Float::checked_cosine_similarity_with_gradients(a, b, p, m).ok()?;
            out.push(c);
            out.extend(dx);
            out.extend(dy);
            Some(())
        })
    }
}

operation! {
    /// One loss per row for nonnegative weights normalized by their row sum.
    fn puremp_fmatrix_softmax_weighted_cross_entropy(x:PurempFMatrix, weights:PurempFMatrix; p:u64, rounding:c_int) -> PurempFMatrix {
        let m=checked_mode(p,rounding)?;
        rows(x,Some(weights),1,|_,a,b,out|{
            out.push(Float::checked_softmax_weighted_cross_entropy(a,b,p,m).ok()?);
            Some(())
        })
    }
}
operation! {
    /// Soft-label losses in the first column followed by the logit gradients.
    fn puremp_fmatrix_softmax_weighted_cross_entropy_with_gradient(x:PurempFMatrix, weights:PurempFMatrix; p:u64, rounding:c_int) -> PurempFMatrix {
        let m=checked_mode(p,rounding)?;
        rows(x,Some(weights),x.cols().checked_add(1)?,|_,a,b,out|{
            let(loss,g)=Float::checked_softmax_weighted_cross_entropy_with_gradient(a,b,p,m).ok()?;
            out.push(loss);
            out.extend(g);
            Some(())
        })
    }
}

macro_rules! categorical {
    ($value:ident, $pair:ident, $method:ident, $both:ident) => {
        categorical!(@op $value, $method, $both, false);
        categorical!(@op $pair, $method, $both, true);
    };
    (@op $name:ident, $method:ident, $both:ident, $gradient:literal) => {
        /// One target index per row. The first result column holds losses
        /// and the remaining columns hold derivatives when requested.
        ///
        /// # Safety
        /// The matrix is null or live. A non-null targets pointer must
        /// refer to count initialized indices for the duration of the call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            x: *const PurempFMatrix,
            targets: *const usize,
            count: usize,
            p: u64,
            rounding: c_int,
        ) -> *mut PurempFMatrix {
            catch_pointer(|| {
                let x = &unsafe { x.as_ref() }?.0;
                let m = checked_mode(p, rounding)?;
                if count != x.rows() {
                    return None;
                }
                let labels = if count == 0 {
                    &[][..]
                } else {
                    // SAFETY: The caller supplies count readable indices.
                    unsafe { borrow_nonempty(targets, count) }?
                };
                let width = if $gradient {
                    x.cols().checked_add(1)?
                } else {
                    1
                };
                let result = rows(x, None, width, |i, a, _, out| {
                    if $gradient {
                        let (loss, grad) =
                            Float::$both(a, labels[i], p, m)
                                .ok()?;
                        out.push(loss);
                        out.extend(grad);
                    } else {
                        out.push(Float::$method(a, labels[i], p, m).ok()?);
                    }
                    Some(())
                })?;
                Some(Box::into_raw(Box::new(PurempFMatrix(result))))
            })
        }
    };
}
categorical!(
    puremp_fmatrix_softmax_cross_entropy,
    puremp_fmatrix_softmax_cross_entropy_with_gradient,
    checked_softmax_cross_entropy,
    checked_softmax_cross_entropy_with_gradient
);
categorical!(
    puremp_fmatrix_sparsemax_loss,
    puremp_fmatrix_sparsemax_loss_with_gradient,
    checked_sparsemax_loss,
    checked_sparsemax_loss_with_gradient
);
categorical!(
    puremp_fmatrix_entmax15_loss,
    puremp_fmatrix_entmax15_loss_with_gradient,
    checked_entmax15_loss,
    checked_entmax15_loss_with_gradient
);

// Safety: a non-null pointer references count readable bytes. Convert to
// owned Booleans before distributing any work across threads.
unsafe fn with_mask<T>(
    q: &M,
    key_count: usize,
    data: *const u8,
    count: usize,
    offset: usize,
    f: impl FnOnce(AttentionMask<'_>) -> Option<T>,
) -> Option<T> {
    if data.is_null() {
        if count != 0 {
            return None;
        }
        return f(if offset == usize::MAX {
            AttentionMask::Full
        } else {
            AttentionMask::Causal { offset }
        });
    }
    if offset != usize::MAX || count != q.rows().checked_mul(key_count)? {
        return None;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(count).ok()?;
    if count != 0 {
        for &b in unsafe { borrow_nonempty(data, count) }? {
            if b > 1 {
                return None;
            }
            v.push(b != 0);
        }
    }
    f(AttentionMask::Explicit(&Matrix::try_new(
        q.rows(),
        key_count,
        v,
    )?))
}

/// Attention probabilities with zero in masked positions.
///
/// # Safety
/// Handles must be live or null. A non-null mask must have count
/// readable bytes, one per query/key pair, in row-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_attention_weights(
    queries: *const PurempFMatrix,
    keys: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        let q = &unsafe { queries.as_ref() }?.0;
        let k = &unsafe { keys.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| q.checked_attention_weights(k, mask, p, m).ok();
        let result = unsafe { with_mask(q, k.rows(), mask, count, causal_offset, f) }?;
        Some(Box::into_raw(Box::new(PurempFMatrix(result))))
    })
}

/// Scaled dot-product attention. The output is rounded once per entry.
///
/// # Safety
/// Handles must be live or null. A non-null mask must have count
/// readable bytes, one per query/key pair, in row-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_scaled_dot_product_attention(
    queries: *const PurempFMatrix,
    keys: *const PurempFMatrix,
    values: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
    threads: usize,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        let q = &unsafe { queries.as_ref() }?.0;
        let k = &unsafe { keys.as_ref() }?.0;
        let v = &unsafe { values.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| {
            if threads == 1 || (!cfg!(feature = "parallel") && threads == 0) {
                return q
                    .checked_scaled_dot_product_attention(k, v, mask, p, m)
                    .ok();
            }
            #[cfg(feature = "parallel")]
            {
                crate::parallel::with_threads(threads, || {
                    q.checked_scaled_dot_product_attention_parallel(k, v, mask, p, m)
                        .ok()
                })
            }
            #[cfg(not(feature = "parallel"))]
            {
                None
            }
        };
        let result = unsafe { with_mask(q, k.rows(), mask, count, causal_offset, f) }?;
        Some(Box::into_raw(Box::new(PurempFMatrix(result))))
    })
}

/// Directional derivative with the mask held fixed.
///
/// # Safety
/// Handles must be live or null. A non-null mask addresses count
/// readable bytes in row-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_scaled_dot_product_attention_jvp(
    queries: *const PurempFMatrix,
    keys: *const PurempFMatrix,
    values: *const PurempFMatrix,
    dq: *const PurempFMatrix,
    dk: *const PurempFMatrix,
    dv: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        let q = &unsafe { queries.as_ref() }?.0;
        let k = &unsafe { keys.as_ref() }?.0;
        let v = &unsafe { values.as_ref() }?.0;
        let dq = &unsafe { dq.as_ref() }?.0;
        let dk = &unsafe { dk.as_ref() }?.0;
        let dv = &unsafe { dv.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| {
            q.checked_scaled_dot_product_attention_jvp(k, v, (dq, dk, dv), mask, p, m)
                .ok()
        };
        let result = unsafe { with_mask(q, k.rows(), mask, count, causal_offset, f) }?;
        Some(Box::into_raw(Box::new(PurempFMatrix(result))))
    })
}

/// Return the query gradient and write the key and value gradients.
/// Failure returns null and leaves both output locations untouched.
///
/// # Safety
/// Handles must be live or null. A non-null mask addresses count
/// readable bytes. Non-null output pointers must be writable and
/// disjoint from each other and from all borrowed inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_scaled_dot_product_attention_vjp(
    queries: *const PurempFMatrix,
    keys: *const PurempFMatrix,
    values: *const PurempFMatrix,
    upstream: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
    dk: *mut *mut PurempFMatrix,
    dv: *mut *mut PurempFMatrix,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        if dk.is_null() || dv.is_null() || dk == dv {
            return None;
        }
        let q = &unsafe { queries.as_ref() }?.0;
        let k = &unsafe { keys.as_ref() }?.0;
        let v = &unsafe { values.as_ref() }?.0;
        let g = &unsafe { upstream.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| {
            q.checked_scaled_dot_product_attention_vjp(k, v, g, mask, p, m)
                .ok()
        };
        let gradients = unsafe { with_mask(q, k.rows(), mask, count, causal_offset, f) }?;
        Some(unsafe { publish_gradients(gradients, dk, dv) })
    })
}

// Safety: dk and dv are distinct writable output locations.
// Complete all allocations before publishing any handle.
unsafe fn publish_gradients(
    (a, b, c): (M, M, M),
    dk: *mut *mut PurempFMatrix,
    dv: *mut *mut PurempFMatrix,
) -> *mut PurempFMatrix {
    let (a, b, c) = (
        Box::new(PurempFMatrix(a)),
        Box::new(PurempFMatrix(b)),
        Box::new(PurempFMatrix(c)),
    );
    unsafe {
        dk.write(Box::into_raw(b));
        dv.write(Box::into_raw(c));
    }
    Box::into_raw(a)
}

/// Aligned keys and values for repeated queries.
pub struct PurempAttentionPlan(crate::AttentionPlan);
aggregate::release!(puremp_attention_plan_free, PurempAttentionPlan);

operation! {
    /// Copy finite keys and values into an immutable attention plan.
    fn puremp_attention_plan_new(k:PurempFMatrix,v:PurempFMatrix)->PurempAttentionPlan{
        crate::AttentionPlan::new(k,v).ok()
    }
}
operation! {
    /// Copy the original prefix and append another chunk.
    fn puremp_attention_plan_extended(plan:PurempAttentionPlan,k:PurempFMatrix,v:PurempFMatrix)->PurempAttentionPlan{
        plan.extended(k,v).ok()
    }
}
operation! {
    /// Copy a nonempty contiguous range to a new zero-based plan.
    fn puremp_attention_plan_slice(plan:PurempAttentionPlan;start:usize,count:usize)->PurempAttentionPlan{
        plan.slice(start,count).ok()
    }
}
operation! {
    /// Attend to the last width keys up to the current query position.
    fn puremp_attention_plan_apply_window(plan:PurempAttentionPlan,q:PurempFMatrix;
        offset:usize,width:usize,p:u64,rounding:c_int)->PurempFMatrix{
        plan.apply_window(q,offset,width,p,checked_mode(p,rounding)?).ok()
    }
}

macro_rules! scheduled {
    ($threads:expr, $plan:ident, $serial:ident, $parallel:ident, $($arg:expr),+) => {{
        if $threads == 1 || (!cfg!(feature = "parallel") && $threads == 0) {
            $plan.$serial($($arg),+).ok()
        } else {
            #[cfg(feature = "parallel")]
            { crate::parallel::with_threads($threads, || $plan.$parallel($($arg),+).ok()) }
            #[cfg(not(feature = "parallel"))]
            { None }
        }
    }};
}

macro_rules! window {
    ($name:ident, $serial:ident, $parallel:ident) => {
        operation! {
            #[doc=concat!("Causal window via [`crate::AttentionPlan::",stringify!($serial),"`] with a thread limit.")]
            fn $name(plan:PurempAttentionPlan,q:PurempFMatrix;
                offset:usize,width:usize,p:u64,rounding:c_int,threads:usize)->PurempFMatrix{
                let m = checked_mode(p, rounding)?;
                scheduled!(threads,plan,$serial,$parallel,q,offset,width,p,m)
            }
        }
    };
}
window!(
    puremp_attention_plan_apply_window_parallel,
    apply_window,
    apply_window_parallel
);
window!(
    puremp_attention_plan_weights_window,
    weights_window,
    weights_window_parallel
);

/// Query-by-key probabilities with an optional explicit or causal mask.
///
/// # Safety
/// Handles must be live or null. A non-null mask must have count readable
/// bytes, one per query/key pair, in row-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_attention_plan_weights(
    plan: *const PurempAttentionPlan,
    queries: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        let plan = &unsafe { plan.as_ref() }?.0;
        let q = &unsafe { queries.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| plan.weights(q, mask, p, m).ok();
        let result = unsafe { with_mask(q, plan.key_count(), mask, count, causal_offset, f) }?;
        Some(Box::into_raw(Box::new(PurempFMatrix(result))))
    })
}

macro_rules! masked_plan {
    ($name:ident, $serial:ident, $parallel:ident) => {
        #[doc=concat!("Evaluate [`crate::AttentionPlan::",stringify!($serial),"`] with a thread limit.")]
        ///
        /// # Safety
        /// Handles must be live or null. A non-null mask must have count readable
        /// bytes, one per query/key pair, in row-major order.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            plan:*const PurempAttentionPlan, queries:*const PurempFMatrix,
            mask:*const u8, count:usize, causal_offset:usize, p:u64,rounding:c_int,threads:usize
        )-> *mut PurempFMatrix {
            catch_pointer(||{
                let plan=&unsafe {plan.as_ref()}?.0;
                let q=&unsafe {queries.as_ref()}?.0;
                let m=checked_mode(p,rounding)?;
                let f=|mask:AttentionMask<'_>|scheduled!(threads,plan,$serial,$parallel,q,mask,p,m);
                let result=unsafe {with_mask(q,plan.key_count(),mask,count,causal_offset,f)}?;
                Some(Box::into_raw(Box::new(PurempFMatrix(result))))
            })
        }
    };
}

masked_plan!(puremp_attention_plan_apply, apply, apply_parallel);
masked_plan!(
    puremp_attention_plan_weights_parallel,
    weights,
    weights_parallel
);

operation! {
    /// Directional derivative for a sliding window, with full-size directions.
    fn puremp_attention_plan_jvp_window(plan:PurempAttentionPlan,q:PurempFMatrix,
        dq:PurempFMatrix,dk:PurempFMatrix,dv:PurempFMatrix;
        offset:usize,width:usize,p:u64,rounding:c_int,threads:usize)->PurempFMatrix{
        let m=checked_mode(p,rounding)?;
        scheduled!(threads,plan,jvp_window,jvp_window_parallel,q,(dq,dk,dv),offset,width,p,m)
    }
}

/// Cached directional derivative for full, causal or explicit attention.
///
/// # Safety
/// All handles must be live or null. A non-null mask must have count readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_attention_plan_jvp(
    plan: *const PurempAttentionPlan,
    queries: *const PurempFMatrix,
    dq: *const PurempFMatrix,
    dk: *const PurempFMatrix,
    dv: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
    threads: usize,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        let plan = &unsafe { plan.as_ref() }?.0;
        let q = &unsafe { queries.as_ref() }?.0;
        let direction = (
            &unsafe { dq.as_ref() }?.0,
            &unsafe { dk.as_ref() }?.0,
            &unsafe { dv.as_ref() }?.0,
        );
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| {
            scheduled!(threads, plan, jvp, jvp_parallel, q, direction, mask, p, m)
        };
        let result = unsafe { with_mask(q, plan.key_count(), mask, count, causal_offset, f) }?;
        Some(Box::into_raw(Box::new(PurempFMatrix(result))))
    })
}

/// Cached reverse mode. Returns dQ and writes dK and dV on success.
///
/// # Safety
/// Handles must be live or null. A non-null mask must have count readable
/// bytes. Non-null outputs must be writable and disjoint from each other
/// and from the input handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_attention_plan_vjp(
    plan: *const PurempAttentionPlan,
    queries: *const PurempFMatrix,
    upstream: *const PurempFMatrix,
    mask: *const u8,
    count: usize,
    causal_offset: usize,
    p: u64,
    rounding: c_int,
    threads: usize,
    dk: *mut *mut PurempFMatrix,
    dv: *mut *mut PurempFMatrix,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        if dk.is_null() || dv.is_null() || dk == dv {
            return None;
        }
        let plan = &unsafe { plan.as_ref() }?.0;
        let q = &unsafe { queries.as_ref() }?.0;
        let g = &unsafe { upstream.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let f = |mask: AttentionMask<'_>| {
            scheduled!(threads, plan, vjp, vjp_parallel, q, g, mask, p, m)
        };
        let gradients = unsafe { with_mask(q, plan.key_count(), mask, count, causal_offset, f) }?;
        Some(unsafe { publish_gradients(gradients, dk, dv) })
    })
}

/// Window reverse mode. Returns dQ and writes full-size dK and dV on success.
///
/// # Safety
/// Handles must be live or null. Non-null outputs must be writable and
/// disjoint from each other and from the input handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_attention_plan_vjp_window(
    plan: *const PurempAttentionPlan,
    queries: *const PurempFMatrix,
    upstream: *const PurempFMatrix,
    offset: usize,
    width: usize,
    p: u64,
    rounding: c_int,
    threads: usize,
    dk: *mut *mut PurempFMatrix,
    dv: *mut *mut PurempFMatrix,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        if dk.is_null() || dv.is_null() || dk == dv {
            return None;
        }
        let plan = &unsafe { plan.as_ref() }?.0;
        let q = &unsafe { queries.as_ref() }?.0;
        let g = &unsafe { upstream.as_ref() }?.0;
        let m = checked_mode(p, rounding)?;
        let gradients = scheduled!(
            threads,
            plan,
            vjp_window,
            vjp_window_parallel,
            q,
            g,
            offset,
            width,
            p,
            m
        )?;
        Some(unsafe { publish_gradients(gradients, dk, dv) })
    })
}
