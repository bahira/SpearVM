#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include "../include/xl_v04_bucket_xpv4.h"

int main(void) {
    static int8_t k_pos[XL_XPV4_D];
    static int16_t q_pos[XL_XPV4_D];
    static int8_t k_neg[XL_XPV4_D];
    static int16_t q_neg[XL_XPV4_D];
    for (int d = 0; d < XL_XPV4_D; ++d) {
        k_pos[d] = INT8_MIN; q_pos[d] = INT16_MIN;
        k_neg[d] = INT8_MIN; q_neg[d] = INT16_MAX;
    }
    int64_t r_pos = xl_bucket_dot_i8_i16_exact(k_pos, q_pos);
    int64_t r_neg = xl_bucket_dot_i8_i16_exact(k_neg, q_neg);
    int64_t e_pos = (int64_t)XL_XPV4_D * (-128LL) * (-32768LL);
    int64_t e_neg = (int64_t)XL_XPV4_D * (-128LL) * (32767LL);
    if (r_pos != e_pos || r_neg != e_neg) {
        fprintf(stderr, "FAIL D=%d dot mismatch\n", XL_XPV4_D);
        return 1;
    }
    if (!xl_freivalds_verify_dot(k_pos, q_pos, r_pos) || !xl_freivalds_verify_dot(k_neg, q_neg, r_neg)) {
        fprintf(stderr, "FAIL D=%d Freivalds mismatch\n", XL_XPV4_D);
        return 1;
    }
    printf("PASS D=%d boundary: max_pos=%lld max_neg=%lld\n",
           XL_XPV4_D, (long long)r_pos, (long long)r_neg);
    return 0;
}
