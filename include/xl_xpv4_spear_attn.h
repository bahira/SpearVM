/* Opt-in SpearVM bridge: XPv4 exact Top-K retrieval + online LSE2 attention.
 * Zero modification to include/spur.h ABI.
 * Pass spur_k_lse2 as lse2_fn when linking libspur, or NULL to use exact C99 log-sum-exp.
 */
#ifndef XL_XPV4_SPEAR_ATTN_H
#define XL_XPV4_SPEAR_ATTN_H

#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include "xl_v04_bucket_xpv4.h"

typedef double (*xl_spear_lse2_fn)(double a, double b);

static inline double xl_spear_lse2_default(double a, double b) {
    double hi = (a >= b) ? a : b;
    double lo = (a >= b) ? b : a;
    if (lo <= -1.0e29) return hi;
    return hi + log1p(exp(lo - hi));
}

typedef struct {
    double               lse;
    xl_xpv4_topk_stats_t stats;
} xl_xpv4_spear_attn_res_t;

/* Exact sparse attention denominator (log-sum-exp) over XPv4 Top-K retrieved keys.
 * Returns lse = log(sum_{i=0}^{count-1} exp(score_i)) computed via spur_k_lse2 (if non-NULL).
 */
static inline xl_xpv4_spear_attn_res_t xl_xpv4_spear_topk_lse(
    const xl_xpv4_soa_index_t  *idx,
    const xl_xpv4_query_prep_t *qp,
    xl_xpv4_cand_t             *out_topk,
    size_t                      K,
    xl_spear_lse2_fn            lse2_fn
) {
    xl_xpv4_spear_attn_res_t res;
    xl_spear_lse2_fn fn = (lse2_fn != NULL) ? lse2_fn : xl_spear_lse2_default;
    res.stats = xl_xpv4_soa_topk(idx, qp, out_topk, K);
    if (res.stats.count == 0) {
        res.lse = -1.0e30;
        return res;
    }
    double acc = (double)out_topk[0].score;
    for (size_t i = 1; i < res.stats.count; ++i) {
        acc = fn(acc, (double)out_topk[i].score);
    }
    res.lse = acc;
    return res;
}

#endif /* XL_XPV4_SPEAR_ATTN_H */
