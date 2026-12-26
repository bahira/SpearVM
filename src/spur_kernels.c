/* SpearVM Kernels — 4 noyaux transcendantals vectorisés AVX2 + OpenMP.
   Chaque kernel traite un tableau élément-par-élément en SIMD.
   Compile : gcc -O3 -march=native -mavx2 -mfma -fopenmp -shared -o spur_kernels.dll spur_kernels.c -lm */
#include <math.h>
#include <string.h>
#include <immintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>

/* ================= AVX-512 runtime dispatch ================================
   Compile avec -mavx2 (binaire portable), active AVX-512 a l'execution
   si le CPU le supporte. Env vars :
     SPUR_FORCE_AVX2=1   -> tout en AVX2
     SPUR_FORCE_AVX512=1 -> tout en AVX-512
   Policy mesuree : erf/tanh (division-bound) gagnent ~20% en AVX-512,
   gelu (FMA-chain) reste en AVX2 (downclock). */
#if defined(__x86_64__) || defined(_M_X64)
#define SPIR_HAS_TARGET_ATTR 1
#endif

static int spur_cpu_avx512(void){
    static int cached = -1;
    if (cached < 0)
        cached = (__builtin_cpu_supports("avx2")
               && __builtin_cpu_supports("fma")
               && __builtin_cpu_supports("avx512f")) ? 1 : 0;
    return cached;
}

#define SPUR_VEX_AUTO 0
#define SPUR_VEX_AVX2 1
#define SPUR_VEX_512  2

static int spur_vex_override(void){
    static int cached = -1;
    if (cached < 0){
        const char* f2=getenv("SPUR_FORCE_AVX2");
        const char* f512=getenv("SPUR_FORCE_AVX512");
        cached = (f2 && f2[0]=='1')   ? SPUR_VEX_AVX2
               : (f512 && f512[0]=='1') ? SPUR_VEX_512
               : SPUR_VEX_AUTO;
    }
    return cached;
}

static int spur_use_avx512(int prefers_512){
    switch (spur_vex_override()){
        case SPUR_VEX_AVX2: return 0;
        case SPUR_VEX_512:  return 1;
        default:            return prefers_512 && spur_cpu_avx512();
    }
}

/* Below this size the OpenMP fork/join (tens to ~100 us) costs more than the
   work itself: measured in examples/bench_audit.py (flat ns/elt at small n). */
#define SPUR_OMP_MIN 262144

#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static void spur_batch_gelu_avx512(const double* x,double* out,long long n){
    long long vec=n&~7LL;
    __m512d c306=_mm512_set1_pd(0.306923);
    __m512d c501=_mm512_set1_pd(0.501);
    __m512d cm=_mm512_set1_pd(1.002);
    __m512d z=_mm512_setzero_pd();
    __m512d ck=_mm512_set1_pd(0.997729);
    __m512d cb=_mm512_set1_pd(-0.004004);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=8){
        __m512d vx=_mm512_loadu_pd(x+i);
        __m512d u=_mm512_fmadd_pd(c306,vx,c501);
        u=_mm512_max_pd(u,z); u=_mm512_min_pd(u,cm);
        __m512d r=_mm512_mul_pd(vx,u);
        _mm512_storeu_pd(out+i,_mm512_add_pd(_mm512_mul_pd(r,ck),cb));
    }
    for(long long i=vec;i<n;i++)
        out[i]=0.997729*(x[i]*fmin(1.002,fmax(0.0,0.306923*x[i]+0.501)))-0.004004;
}

#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static void spur_rat_avx512(const double* x,double* out,long long n,
                            double lo,double hi,double cn,
                            double c3,double b0,double b2){
    long long vec=n&~7LL;
    __m512d vlo=_mm512_set1_pd(lo),vhi=_mm512_set1_pd(hi);
    __m512d vcn=_mm512_set1_pd(cn),vc3=_mm512_set1_pd(c3);
    __m512d vb0=_mm512_set1_pd(b0),vb2=_mm512_set1_pd(b2);
    __m512d one=_mm512_set1_pd(1.0);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=8){
        __m512d vx=_mm512_loadu_pd(x+i);
        __m512d y=_mm512_max_pd(vlo,_mm512_min_pd(vhi,vx));
        __m512d t=_mm512_mul_pd(y,y);
        __m512d num=_mm512_mul_pd(y,_mm512_add_pd(one,_mm512_mul_pd(vc3,t)));
        __m512d den=_mm512_add_pd(vb0,_mm512_mul_pd(vb2,t));
        _mm512_storeu_pd(out+i,_mm512_mul_pd(vcn,_mm512_div_pd(num,den)));
    }
    for(long long i=vec;i<n;i++){
        double y=fmax(lo,fmin(hi,x[i]));
        out[i]=cn*((y+c3*y*y*y)/(b0+b2*y*y));
    }
}

#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static void spur_batch_gelu_f32_avx512(const float* x,float* out,long long n){
    long long vec=n&~15LL;
    __m512 c306=_mm512_set1_ps(0.306923f),c501=_mm512_set1_ps(0.501f);
    __m512 cm=_mm512_set1_ps(1.002f),z=_mm512_setzero_ps();
    __m512 ck=_mm512_set1_ps(0.997729f),cb=_mm512_set1_ps(-0.004004f);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=16){
        __m512 vx=_mm512_loadu_ps(x+i);
        __m512 u=_mm512_fmadd_ps(c306,vx,c501);
        u=_mm512_max_ps(u,z); u=_mm512_min_ps(u,cm);
        __m512 r=_mm512_mul_ps(vx,u);
        _mm512_storeu_ps(out+i,_mm512_add_ps(_mm512_mul_ps(r,ck),cb));
    }
    for(long long i=vec;i<n;i++){
        float u=0.306923f*x[i]+0.501f;
        u=fminf(fmaxf(u,0.0f),1.002f);
        out[i]=0.997729f*(x[i]*u)-0.004004f;
    }
}

/* ================= GELU ================= */
void spur_batch_gelu(const double* x,double* out,long long n){
    if(__builtin_expect(spur_use_avx512(0),0)){
        spur_batch_gelu_avx512(x,out,n); return;
    }
    long long vec=n&~3LL;
    __m256d c306=_mm256_set1_pd(0.306923);
    __m256d c501=_mm256_set1_pd(0.501);
    __m256d cm=_mm256_set1_pd(1.002);
    __m256d z=_mm256_setzero_pd();
    __m256d ck=_mm256_set1_pd(0.997729);
    __m256d cb=_mm256_set1_pd(-0.004004);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=4){
        __m256d vx=_mm256_loadu_pd(x+i);
        __m256d u=_mm256_fmadd_pd(c306,vx,c501);
        u=_mm256_max_pd(u,z); u=_mm256_min_pd(u,cm);
        __m256d r=_mm256_mul_pd(vx,u);
        _mm256_storeu_pd(out+i,_mm256_add_pd(_mm256_mul_pd(r,ck),cb));
    }
    for(long long i=vec;i<n;i++)
        out[i]=0.997729*(x[i]*fmin(1.002,fmax(0.0,0.306923*x[i]+0.501)))-0.004004;
}

/* ================= GELU v2 quintique (smoothstep certifie) ===============
   t = clip(0.200055340257*x + 0.5, 0, 1)
   GELU(x) = x*t^3*(6t^2 - 15t + 10) - 0.01104961
   Linf 0.0174 sur [-3.5,3.5] ; MSE 1.35e-4 sur [-4,4] ; queue bornee sur R. */
#define SPV2_GELUQ_A    0.200055340257
#define SPV2_GELUQ_OFF  0.01104961

double spur_k_gelu_quintic(double x){
    double t = SPV2_GELUQ_A*x + 0.5;
    if(t < 0.0) return -SPV2_GELUQ_OFF;
    if(t > 1.0) return x - SPV2_GELUQ_OFF;
    double t2 = t*t;
    return fma(x, t2*t*(6.0*t2 - 15.0*t + 10.0), -SPV2_GELUQ_OFF);
}

#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static void spur_batch_gelu_quintic_avx512(const double* x,double* out,long long n){
    long long vec=n&~7LL;
    __m512d a=_mm512_set1_pd(SPV2_GELUQ_A), half=_mm512_set1_pd(0.5);
    __m512d off=_mm512_set1_pd(SPV2_GELUQ_OFF), one=_mm512_set1_pd(1.0);
    __m512d c6=_mm512_set1_pd(6.0),c15=_mm512_set1_pd(15.0),c10=_mm512_set1_pd(10.0);
    __m512d z=_mm512_setzero_pd();
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=8){
        __m512d vx=_mm512_loadu_pd(x+i);
        __m512d t=_mm512_add_pd(_mm512_mul_pd(a,vx),half);
        __mmask8 lo=_mm512_cmp_pd_mask(t,z,_CMP_LT_OQ);
        __mmask8 hi=_mm512_cmp_pd_mask(t,one,_CMP_GT_OQ);
        t=_mm512_min_pd(_mm512_max_pd(t,z),one);
        __m512d t2=_mm512_mul_pd(t,t);
        __m512d s=_mm512_mul_pd(_mm512_mul_pd(t2,t),
            _mm512_fmadd_pd(c6,t2,_mm512_sub_pd(c10,_mm512_mul_pd(c15,t))));
        __m512d r=_mm512_sub_pd(_mm512_mul_pd(vx,s),off);
        __m512d tail=_mm512_sub_pd(vx,off), sato=_mm512_sub_pd(z,off);
        r=_mm512_mask_blend_pd(hi,r,tail);
        r=_mm512_mask_blend_pd(lo,r,sato);
        _mm512_storeu_pd(out+i,r);
    }
    for(long long i=vec;i<n;i++) out[i]=spur_k_gelu_quintic(x[i]);
}

void spur_batch_gelu_quintic(const double* x,double* out,long long n){
    if(__builtin_expect(spur_use_avx512(0),0)){
        spur_batch_gelu_quintic_avx512(x,out,n); return;
    }
    long long vec=n&~3LL;
    __m256d a=_mm256_set1_pd(SPV2_GELUQ_A), half=_mm256_set1_pd(0.5);
    __m256d off=_mm256_set1_pd(SPV2_GELUQ_OFF), one=_mm256_set1_pd(1.0);
    __m256d c6=_mm256_set1_pd(6.0),c15=_mm256_set1_pd(15.0),c10=_mm256_set1_pd(10.0);
    __m256d z=_mm256_setzero_pd();
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=4){
        __m256d vx=_mm256_loadu_pd(x+i);
        __m256d t=_mm256_add_pd(_mm256_mul_pd(a,vx),half);
        __m256d lo=_mm256_cmp_pd(t,z,_CMP_LT_OQ);
        __m256d hi=_mm256_cmp_pd(t,one,_CMP_GT_OQ);
        t=_mm256_min_pd(_mm256_max_pd(t,z),one);
        __m256d t2=_mm256_mul_pd(t,t);
        __m256d s=_mm256_mul_pd(_mm256_mul_pd(t2,t),
            _mm256_fmadd_pd(c6,t2,_mm256_sub_pd(c10,_mm256_mul_pd(c15,t))));
        __m256d r=_mm256_sub_pd(_mm256_mul_pd(vx,s),off);
        __m256d tail=_mm256_sub_pd(vx,off), sato=_mm256_sub_pd(z,off);
        r=_mm256_blendv_pd(r,tail,hi);
        r=_mm256_blendv_pd(r,sato,lo);
        _mm256_storeu_pd(out+i,r);
    }
    for(long long i=vec;i<n;i++) out[i]=spur_k_gelu_quintic(x[i]);
}

/* ================= GELU haute precision via erf_v2 =======================
   GELU = 0.5*x*(1+erf(x/sqrt2)). Reutilise le rationnel erf_v2 certifie
   (max_err 2.3e-5 sur [-6,6]) : precision mesuree linff 2.05e-5, MSE 8.3e-11
   sur grille 400k pts — ~850x plus precis que le smoothstep v2. 100% ALU.
   Clamp erf a 3.5 -> sature (GELU~x) pour x>~4.95, correct asymptotiquement. */
static const double SPV2_ERF_N[5]={1.12841751266903279e+00,1.83482771948230095e-01,
    5.73373674730976793e-02,2.48430060206610405e-03,3.72785350475749968e-06};
static const double SPV2_ERF_D[6]={1.0,4.96471589671860558e-01,1.14910282096263028e-01,
    1.61717422205343367e-02,1.86656477609649336e-04,-1.74401807407079551e-07};

double spur_k_gelu_erf(double x){
    double u=x*0.7071067811865476, cut=3.5;
    if(u>cut) return x;
    if(u<-cut) return 0.0;
    double y=u*u, pn=0.0, dn=0.0;
    for(int i=4;i>=0;i--) pn=fma(pn,y,SPV2_ERF_N[i]);
    for(int i=5;i>=0;i--) dn=fma(dn,y,SPV2_ERF_D[i]);
    double h=u*(pn/dn);
    return 0.5*x*(1.0+h);
}

void spur_batch_gelu_erf(const double* x,double* out,long long n){
    long long vec=n&~3LL;
    __m256d inv=_mm256_set1_pd(0.7071067811865476);
    __m256d chi=_mm256_set1_pd(3.5),clo=_mm256_set1_pd(-3.5);
    __m256d one=_mm256_set1_pd(1.0),zero=_mm256_setzero_pd(),half=_mm256_set1_pd(0.5);
    #pragma omp parallel for schedule(static) if(n>SPUR_OMP_MIN)
    for(long long i=0;i<vec;i+=4){
        __m256d vx=_mm256_loadu_pd(x+i);
        __m256d u=_mm256_mul_pd(vx,inv);
        __m256d gt=_mm256_cmp_pd(u,chi,_CMP_GT_OQ);
        __m256d lt=_mm256_cmp_pd(u,clo,_CMP_LT_OQ);
        __m256d y=_mm256_mul_pd(u,u);
        __m256d pn=_mm256_setzero_pd(),dn=_mm256_setzero_pd();
        for(int k=4;k>=0;k--) pn=_mm256_fmadd_pd(pn,y,_mm256_set1_pd(SPV2_ERF_N[k]));
        for(int k=5;k>=0;k--) dn=_mm256_fmadd_pd(dn,y,_mm256_set1_pd(SPV2_ERF_D[k]));
        __m256d h=_mm256_mul_pd(u,_mm256_div_pd(pn,dn));
        h=_mm256_blendv_pd(h,one,gt); h=_mm256_blendv_pd(h,_mm256_sub_pd(zero,one),lt);
        __m256d g=_mm256_mul_pd(_mm256_mul_pd(half,vx),_mm256_add_pd(one,h));
        _mm256_storeu_pd(out+i,g);
    }
    for(long long i=vec;i<n;i++) out[i]=spur_k_gelu_erf(x[i]);
}

/* ================= ERF ================= */
void spur_batch_erf(const double* x,double* out,long long n){
    if(__builtin_expect(spur_use_avx512(1),0)){
        spur_rat_avx512(x,out,n,-2.0,2.0,1.106774,0.034298,0.995,0.378089);
        return;
    }
    long long vec=n&~3LL;
    __m256d hi=_mm256_set1_pd(2.0),lo=_mm256_set1_pd(-2.0);
    __m256d cn=_mm256_set1_pd(1.106774),b0=_mm256_set1_pd(0.995);
    __m256d c3=_mm256_set1_pd(0.034298),b2=_mm256_set1_pd(0.378089);
    __m256d one=_mm256_set1_pd(1.0);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=4){
        __m256d vx=_mm256_loadu_pd(x+i);
        __m256d y=_mm256_max_pd(lo,_mm256_min_pd(hi,vx));
        __m256d t=_mm256_mul_pd(y,y);
        /* num = y + c3*y^3 = y*(1 + c3*y^2) — PAS y + c3*y^2 ! */
        __m256d num=_mm256_mul_pd(y,_mm256_add_pd(one,_mm256_mul_pd(c3,t)));
        __m256d den=_mm256_add_pd(b0,_mm256_mul_pd(b2,t));
        _mm256_storeu_pd(out+i,_mm256_mul_pd(cn,_mm256_div_pd(num,den)));
    }
    for(long long i=vec;i<n;i++){
        double xx=fmax(-2.0,fmin(2.0,x[i]));
        out[i]=1.106774*((xx+0.034298*xx*xx*xx)/(0.995+0.378089*xx*xx));
    }
}

/* ================= TANH ================= */
void spur_batch_tanh(const double* x,double* out,long long n){
    if(__builtin_expect(spur_use_avx512(1),0)){
        spur_rat_avx512(x,out,n,-3.0,3.0,0.900021,0.053639,0.90122,0.343141);
        return;
    }
    long long vec=n&~3LL;
    __m256d hi=_mm256_set1_pd(3.0),lo=_mm256_set1_pd(-3.0);
    __m256d cn=_mm256_set1_pd(0.900021),b0=_mm256_set1_pd(0.90122);
    __m256d c3=_mm256_set1_pd(0.053639),b2=_mm256_set1_pd(0.343141);
    __m256d one=_mm256_set1_pd(1.0);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=4){
        __m256d vx=_mm256_loadu_pd(x+i);
        __m256d y=_mm256_max_pd(lo,_mm256_min_pd(hi,vx));
        __m256d t=_mm256_mul_pd(y,y);
        /* num = y + c3*y^3 = y*(1 + c3*y^2) — PAS y + c3*y^2 ! */
        __m256d num=_mm256_mul_pd(y,_mm256_add_pd(one,_mm256_mul_pd(c3,t)));
        __m256d den=_mm256_add_pd(b0,_mm256_mul_pd(b2,t));
        _mm256_storeu_pd(out+i,_mm256_mul_pd(cn,_mm256_div_pd(num,den)));
    }
    for(long long i=vec;i<n;i++){
        double xx=fmax(-3.0,fmin(3.0,x[i]));
        out[i]=0.900021*((xx+0.053639*xx*xx*xx)/(0.90122+0.343141*xx*xx));
    }
}

/* ================= CHAMPIONS v3 (2026-12-23) =================
 * fast_tanh_lock_c4: f64 Linf(R)=6.71e-4, f(+-4)=+-1 exact -> SiLU/Sigmoid/gauss bornes sur R.
 * fast_tanh_free_c4: f64 Linf(R)=4.19e-4 (gauss), SiLU diverge hors clamp (garder LOCK pour activations).
 * fast_gelu_deg5_exact_tail: f64 Linf(R)=7.9e-3, queues GELU(+inf)=x / GELU(-inf)=0 exactes, bias=0.
 * Coefficients verifies float32 AVX2 (CHAMPIONS.md v3). */
static inline double fast_tanh_lock_c4(double x){
    double y=x<-4.0?-4.0:(x>4.0?4.0:x), y2=y*y;
    return (y*(0.997785089857+0.077401669379*y2))/(1.0+y2*(0.405481709821+0.005691952510*y2));
}
static inline double fast_tanh_free_c4(double x){
    double y=x<-4.0?-4.0:(x>4.0?4.0:x), y2=y*y;
    return (y*(0.998287988724+0.079415299605*y2))/(1.0+y2*(0.408552951967+0.006026139658*y2));
}
static inline double fast_gelu_deg5_exact_tail(double x){
    double t=0.1809423727*x+0.5000047449; t=t<0.0?0.0:(t>1.0?1.0:t);
    return x*t*(0.3209690769+t*(-3.8141810896+t*(22.0466862069+t*(-29.2556374973+11.7021633031*t))));
}
/* sigmoid/silu bornes via LOCK: sigmoid=0.5+0.5*fast_tanh_lock_c4(x/2); silu=x*sigmoid(x). */

/* ================= LSE2 (hard-max) ================= */
void spur_batch_lse2(const double* a,const double* b,double* out,long long n){
    long long vec=n&~3LL;
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=4){
        __m256d va=_mm256_loadu_pd(a+i);
        __m256d vb=_mm256_loadu_pd(b+i);
        _mm256_storeu_pd(out+i,_mm256_max_pd(va,vb));
    }
    for(long long i=vec;i<n;i++)out[i]=fmax(a[i],b[i]);
}

/* ================= MATMUL (C = A . B^T, convention BLAS NT) ================
   C[i,j] = sum_k A[i,k]*B[j,k]  — C m x n, A m x k, B n x k (row-major).
   - blocage registres 4 lignes : chaque ligne de B sert 4 rangs de A,
     4 chaines FMA independantes ;
   - TUILLAGE CACHE (KC x NC) : les tuiles de B restent en L2 au lieu de
     re-streamer tout B depuis la RAM a chaque bloc de lignes de A.
   Valide err<=1e-15 vs numpy sur toutes tailles (tests/test_train.py).     */
static inline double hs256(__m256d v){
    __m128d lo=_mm256_castpd256_pd128(v),hi=_mm256_extractf128_pd(v,1);
    lo=_mm_add_pd(lo,hi);
    return _mm_cvtsd_f64(_mm_add_sd(lo,_mm_unpackhi_pd(lo,lo)));
}
/* gelu_s : formule evoluee SPEAR (superspear ledger "gelu", MSE 5.3e-4,
   x6.57 vs GELU-tanh) -- https://github.com/bahira/superspear
   Contrat datasheet : err <= 0.079 sur [-2,2], sature proprement au-dela
   (err bornee ~0.002*|x|, verifie globalement jusqu'a +/-100). */
static inline double gelu_s(double x){
    return spur_k_gelu_erf(x);   /* GELU exacte (erf_v2) */
}

/* Check CPU : evite SIGILL si le CPU ne supporte pas AVX2+FMA.
   Les bindings Python appellent spur_cpu_ok() avant tout binding.        */
int spur_cpu_ok(void){
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}


static inline float hsum8(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v),hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi);
    __m128 s=_mm_movehdup_ps(lo);
    __m128 s2=_mm_add_ps(lo,s);
    __m128 shuf=_mm_add_ps(s2,_mm_movehl_ps(s2,s2));
    return _mm_cvtss_f32(shuf);
}
static inline float gelu_f32_scalar(float x){
    return (float)spur_k_gelu_erf((double)x);   /* GELU exacte (erf_v2) */
}

#define MM_KC 256   /* profondeur tuile : bande A de 4*KC*8 = 8 Ko          */
#define MM_NC 256   /* largeur tuile  : tuile B de NC*KC*8  = 512 Ko (L2)   */

/* AVX-512 GEMM NT f64 : micro-noyau 8 lignes x 16 colonnes (16 accumulateurs ZMM).
   B packe par panneaux de 16 colonnes ([q][16]) ; A entrelace par bloc de 8 lignes.
   Retourne 0 si malloc echoue (repli AVX2). */
#define NRD 16
#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static int spur_matmul_nt_avx512(const double* A,const double* B,double* C,
                                 long long m,long long k,long long n){
    double* Bp=(double*)malloc(sizeof(double)*(size_t)(MM_NC+NRD)*MM_KC);
    if(!Bp) return 0;
    memset(C,0,(size_t)m*n*sizeof(double));
    for(long long kb=0;kb<k;kb+=MM_KC){
        const long long ke=(kb+MM_KC<k)?kb+MM_KC:k;
        const long long kc=ke-kb;
        for(long long jb=0;jb<n;jb+=MM_NC){
            const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
            const long long npan=(je-jb+NRD-1)/NRD;
            #pragma omp parallel for schedule(static)
            for(long long p=0;p<npan;p++){
                const long long j0=jb+NRD*p;
                const long long valid=(je-j0<NRD)?je-j0:NRD;
                double* dst=Bp+(size_t)p*kc*NRD;
                for(long long qi=0;qi<kc;qi++)
                    for(long long jj=0;jj<NRD;jj++)
                        dst[qi*NRD+jj]=(jj<valid)?B[(size_t)(j0+jj)*k+kb+qi]:0.0;
            }
            #pragma omp parallel for schedule(static)
            for(long long i0=0;i0<m/8;i0++){
                const double* ar=A+(size_t)i0*8*k+kb;
                double* cr=C+(size_t)i0*8*n;
                double abuf[8*MM_KC] __attribute__((aligned(64)));
                for(long long qi=0;qi<kc;qi++)
                    for(int r=0;r<8;r++) abuf[qi*8+r]=ar[r*k+qi];
                for(long long p=0;p<npan;p++){
                    const long long j0=jb+NRD*p;
                    const long long valid=(je-j0<NRD)?je-j0:NRD;
                    const __mmask8 m0=(__mmask8)((valid>=8)?0xFF:((1u<<valid)-1));
                    const __mmask8 m1=(__mmask8)((valid<=8)?0:((valid>=16)?0xFF:((1u<<(valid-8))-1)));
                    const double* bp=Bp+(size_t)p*kc*NRD;
                    __m512d lo[8],hi[8];
                    for(int r=0;r<8;r++){ lo[r]=_mm512_setzero_pd(); hi[r]=_mm512_setzero_pd(); }
                    for(long long qi=0;qi<kc;qi++){
                        const __m512d b0=_mm512_loadu_pd(bp+qi*NRD);
                        const __m512d b1=_mm512_loadu_pd(bp+qi*NRD+8);
                        const double* ap=abuf+qi*8;
                        for(int r=0;r<8;r++){
                            const __m512d a=_mm512_set1_pd(ap[r]);
                            lo[r]=_mm512_fmadd_pd(a,b0,lo[r]);
                            hi[r]=_mm512_fmadd_pd(a,b1,hi[r]);
                        }
                    }
                    for(int r=0;r<8;r++){
                        double* ptr=cr+(size_t)r*n+j0;
                        _mm512_mask_storeu_pd(ptr,m0,_mm512_add_pd(_mm512_maskz_loadu_pd(m0,ptr),lo[r]));
                        _mm512_mask_storeu_pd(ptr+8,m1,_mm512_add_pd(_mm512_maskz_loadu_pd(m1,ptr+8),hi[r]));
                    }
                }
            }
            #pragma omp parallel for schedule(static)
            for(long long i=(m/8)*8;i<m;i++){
                const double* ar=A+(size_t)i*k+kb;
                double* cr=C+(size_t)i*n;
                for(long long p=0;p<npan;p++){
                    const long long j0=jb+NRD*p;
                    const long long valid=(je-j0<NRD)?je-j0:NRD;
                    const __mmask8 m0=(__mmask8)((valid>=8)?0xFF:((1u<<valid)-1));
                    const __mmask8 m1=(__mmask8)((valid<=8)?0:((valid>=16)?0xFF:((1u<<(valid-8))-1)));
                    const double* bp=Bp+(size_t)p*kc*NRD;
                    __m512d l=_mm512_setzero_pd(),h=_mm512_setzero_pd();
                    for(long long qi=0;qi<kc;qi++){
                        const __m512d a=_mm512_set1_pd(ar[qi]);
                        l=_mm512_fmadd_pd(a,_mm512_loadu_pd(bp+qi*NRD),l);
                        h=_mm512_fmadd_pd(a,_mm512_loadu_pd(bp+qi*NRD+8),h);
                    }
                    double* ptr=cr+j0;
                    _mm512_mask_storeu_pd(ptr,m0,_mm512_add_pd(_mm512_maskz_loadu_pd(m0,ptr),l));
                    _mm512_mask_storeu_pd(ptr+8,m1,_mm512_add_pd(_mm512_maskz_loadu_pd(m1,ptr+8),h));
                }
            }
        }
    }
    free(Bp);
    return 1;
}

void spur_matmul_nt(const double* A,const double* B,double* C,
                    long long m,long long k,long long n){
    if(__builtin_expect(spur_use_avx512(1),0)){
        if(spur_matmul_nt_avx512(A,B,C,m,k,n)) return;
    }
    memset(C,0,(size_t)m*n*sizeof(double));
    for(long long kb=0;kb<k;kb+=MM_KC){
        const long long ke=(kb+MM_KC<k)?kb+MM_KC:k;
        for(long long jb=0;jb<n;jb+=MM_NC){
            const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
            /* sweep complet des lignes de A sur la tuile B courante */
            #pragma omp parallel for schedule(static)
            for(long long i0=0;i0<m/4;i0++){
                const double* ar=A+(size_t)i0*4*k;
                double* cr=C+(size_t)i0*4*n;
                for(long long j=jb;j<je;j++){
                    const double* br=B+(size_t)j*k;
                    __m256d v0=_mm256_setzero_pd(),v1=_mm256_setzero_pd();
                    __m256d v2=_mm256_setzero_pd(),v3=_mm256_setzero_pd();
                    long long q=kb;
                    for(;q+3<ke;q+=4){
                        __m256d bv=_mm256_loadu_pd(br+q);
                        v0=_mm256_fmadd_pd(_mm256_loadu_pd(ar+q),bv,v0);
                        v1=_mm256_fmadd_pd(_mm256_loadu_pd(ar+k+q),bv,v1);
                        v2=_mm256_fmadd_pd(_mm256_loadu_pd(ar+2*k+q),bv,v2);
                        v3=_mm256_fmadd_pd(_mm256_loadu_pd(ar+3*k+q),bv,v3);
                    }
                    double d0=0,d1=0,d2=0,d3=0;
                    for(;q<ke;q++){
                        double b=br[q];
                        d0+=ar[q]*b; d1+=ar[k+q]*b;
                        d2+=ar[2*k+q]*b; d3+=ar[3*k+q]*b;
                    }
                    cr[j]      +=hs256(v0)+d0;
                    cr[n+j]    +=hs256(v1)+d1;
                    cr[2*n+j]  +=hs256(v2)+d2;
                    cr[3*n+j]  +=hs256(v3)+d3;
                }
            }
            /* queue : lignes restantes m%4 (accumulation identique) */
            #pragma omp parallel for schedule(static)
            for(long long i=(m/4)*4;i<m;i++){
                const double* xr=A+(size_t)i*k;
                double* tr=C+(size_t)i*n;
                for(long long j=jb;j<je;j++){
                    const double* wr=B+(size_t)j*k;
                    __m256d acc=_mm256_setzero_pd();
                    long long q=kb;
                    for(;q+3<ke;q+=4)
                        acc=_mm256_fmadd_pd(_mm256_loadu_pd(xr+q),
                                            _mm256_loadu_pd(wr+q),acc);
                    double s=hs256(acc);
                    for(;q<ke;q++) s+=xr[q]*wr[q];
                    tr[j]+=s;
                }
            }
        }
    }
}

/* Variante fusionnee : C = gelu(A . B^T). La gelu est non-lineaire :
   k ne peut PAS etre coupe -> blocage colonnes seul (tuile B de NC x k
   reste chaude pendant le sweep des lignes de A).                          */
/* GEMM NT f64 fusionne gelu(A.B^T + bias), AVX-512, micro-noyau 8x16.
   k non tuile (gelu non lineaire). Retourne 0 si malloc echoue (repli AVX2). */
#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static int spur_matmul_nt_gelu_avx512(const double* A,const double* B,
                                      const double* bias,double* C,
                                      long long m,long long k,long long n){
    double* Bp=(double*)malloc(sizeof(double)*(size_t)(MM_NC+NRD)*(size_t)k);
    if(!Bp) return 0;
    for(long long jb=0;jb<n;jb+=MM_NC){
        const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
        const long long npan=(je-jb+NRD-1)/NRD;
        #pragma omp parallel for schedule(static)
        for(long long p=0;p<npan;p++){
            const long long j0=jb+NRD*p;
            const long long valid=(je-j0<NRD)?je-j0:NRD;
            double* dst=Bp+(size_t)p*k*NRD;
            for(long long q=0;q<k;q++)
                for(long long jj=0;jj<NRD;jj++)
                    dst[q*NRD+jj]=(jj<valid)?B[(size_t)(j0+jj)*k+q]:0.0;
        }
        #define SPUR_EPID(ACC,PTR,MK,J0)                                             \
            do{                                                                      \
                __m512d xb=_mm512_add_pd(ACC,                                        \
                    (bias)?_mm512_maskz_loadu_pd(MK,bias+(J0)):_mm512_setzero_pd()); \
                __m512d uu=_mm512_mul_pd(xb,_mm512_set1_pd(0.7071067811865476)); \
                __m512d u=_mm512_min_pd(_mm512_max_pd(uu,_mm512_set1_pd(-3.5)),  \
                    _mm512_set1_pd(3.5));                                        \
                __m512d y=_mm512_mul_pd(u,u);                                        \
                __m512d pn=_mm512_set1_pd(SPV2_ERF_N[4]);                            \
                for(int kk=3;kk>=0;kk--)                                             \
                    pn=_mm512_fmadd_pd(pn,y,_mm512_set1_pd(SPV2_ERF_N[kk]));         \
                __m512d dn=_mm512_set1_pd(SPV2_ERF_D[5]);                            \
                for(int kk=4;kk>=0;kk--)                                             \
                    dn=_mm512_fmadd_pd(dn,y,_mm512_set1_pd(SPV2_ERF_D[kk]));         \
                __m512d h=_mm512_mul_pd(u,_mm512_div_pd(pn,dn));                     \
                h=_mm512_mask_blend_pd(_mm512_cmp_pd_mask(uu,_mm512_set1_pd(3.5),_CMP_GT_OQ),h,_mm512_set1_pd(1.0)); \
                h=_mm512_mask_blend_pd(_mm512_cmp_pd_mask(uu,_mm512_set1_pd(-3.5),_CMP_LT_OQ),h,_mm512_set1_pd(-1.0)); \
                __m512d g=_mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5),xb),       \
                    _mm512_add_pd(_mm512_set1_pd(1.0),h));                           \
                _mm512_mask_storeu_pd((PTR),(MK),g);                                 \
            }while(0)
        #pragma omp parallel for schedule(static)
        for(long long i0=0;i0<m/8;i0++){
            const double* ar=A+(size_t)i0*8*k;
            double* cr=C+(size_t)i0*8*n;
            for(long long p=0;p<npan;p++){
                const long long j0=jb+NRD*p;
                const long long valid=(je-j0<NRD)?je-j0:NRD;
                const __mmask8 m0=(__mmask8)((valid>=8)?0xFF:((1u<<valid)-1));
                const __mmask8 m1=(__mmask8)((valid<=8)?0:((valid>=16)?0xFF:((1u<<(valid-8))-1)));
                const double* bp=Bp+(size_t)p*k*NRD;
                __m512d lo[8],hi[8];
                for(int r=0;r<8;r++){ lo[r]=_mm512_setzero_pd(); hi[r]=_mm512_setzero_pd(); }
                for(long long q=0;q<k;q++){
                    const __m512d b0=_mm512_loadu_pd(bp+q*NRD);
                    const __m512d b1=_mm512_loadu_pd(bp+q*NRD+8);
                    for(int r=0;r<8;r++){
                        const __m512d a=_mm512_set1_pd(ar[r*k+q]);
                        lo[r]=_mm512_fmadd_pd(a,b0,lo[r]);
                        hi[r]=_mm512_fmadd_pd(a,b1,hi[r]);
                    }
                }
                for(int r=0;r<8;r++){
                    SPUR_EPID(lo[r],cr+(size_t)r*n+j0,m0,j0);
                    SPUR_EPID(hi[r],cr+(size_t)r*n+j0+8,m1,j0+8);
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for(long long i=(m/8)*8;i<m;i++){
            const double* ar=A+(size_t)i*k;
            double* cr=C+(size_t)i*n;
            for(long long p=0;p<npan;p++){
                const long long j0=jb+NRD*p;
                const long long valid=(je-j0<NRD)?je-j0:NRD;
                const __mmask8 m0=(__mmask8)((valid>=8)?0xFF:((1u<<valid)-1));
                const __mmask8 m1=(__mmask8)((valid<=8)?0:((valid>=16)?0xFF:((1u<<(valid-8))-1)));
                const double* bp=Bp+(size_t)p*k*NRD;
                __m512d l=_mm512_setzero_pd(),h=_mm512_setzero_pd();
                for(long long q=0;q<k;q++){
                    const __m512d a=_mm512_set1_pd(ar[q]);
                    l=_mm512_fmadd_pd(a,_mm512_loadu_pd(bp+q*NRD),l);
                    h=_mm512_fmadd_pd(a,_mm512_loadu_pd(bp+q*NRD+8),h);
                }
                SPUR_EPID(l,cr+j0,m0,j0);
                SPUR_EPID(h,cr+j0+8,m1,j0+8);
            }
        }
        #undef SPUR_EPID
    }
    free(Bp);
    return 1;
}

void spur_matmul_nt_gelu(const double* A,const double* B,
                         const double* bias,double* C,
                         long long m,long long k,long long n){
    if(__builtin_expect(spur_use_avx512(1),0)){
        if(spur_matmul_nt_gelu_avx512(A,B,bias,C,m,k,n)) return;
    }
    /* bias : NULL = sans biais, sinon tableau de n (ajoute AVANT gelu)   */
    for(long long jb=0;jb<n;jb+=MM_NC){
        const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
        #pragma omp parallel for schedule(static)
        for(long long i0=0;i0<m/4;i0++){
            const double* ar=A+(size_t)i0*4*k;
            double* cr=C+(size_t)i0*4*n;
            for(long long j=jb;j<je;j++){
                const double* br=B+(size_t)j*k;
                __m256d v0=_mm256_setzero_pd(),v1=_mm256_setzero_pd();
                __m256d v2=_mm256_setzero_pd(),v3=_mm256_setzero_pd();
                long long q=0;
                for(;q+3<k;q+=4){
                    __m256d bv=_mm256_loadu_pd(br+q);
                    v0=_mm256_fmadd_pd(_mm256_loadu_pd(ar+q),bv,v0);
                    v1=_mm256_fmadd_pd(_mm256_loadu_pd(ar+k+q),bv,v1);
                    v2=_mm256_fmadd_pd(_mm256_loadu_pd(ar+2*k+q),bv,v2);
                    v3=_mm256_fmadd_pd(_mm256_loadu_pd(ar+3*k+q),bv,v3);
                }
                double d0=0,d1=0,d2=0,d3=0;
                for(;q<k;q++){
                    double b=br[q];
                    d0+=ar[q]*b; d1+=ar[k+q]*b;
                    d2+=ar[2*k+q]*b; d3+=ar[3*k+q]*b;
                }
                cr[j]=gelu_s(hs256(v0)+d0+(bias?bias[j]:0.0));
                cr[n+j]=gelu_s(hs256(v1)+d1+(bias?bias[j]:0.0));
                cr[2*n+j]=gelu_s(hs256(v2)+d2+(bias?bias[j]:0.0));
                cr[3*n+j]=gelu_s(hs256(v3)+d3+(bias?bias[j]:0.0));
            }
        }
        #pragma omp parallel for schedule(static)
        for(long long i=(m/4)*4;i<m;i++){
            const double* xr=A+(size_t)i*k;
            double* tr=C+(size_t)i*n;
            for(long long j=jb;j<je;j++){
                const double* wr=B+(size_t)j*k;
                __m256d acc=_mm256_setzero_pd();
                long long q=0;
                for(;q+3<k;q+=4)
                    acc=_mm256_fmadd_pd(_mm256_loadu_pd(xr+q),
                                        _mm256_loadu_pd(wr+q),acc);
                double s=hs256(acc);
                for(;q<k;q++) s+=xr[q]*wr[q];
                tr[j]=gelu_s(s+(bias?bias[j]:0.0));
            }
        }
    }
}
/* ================= GELU BACKWARD (training) ================================
   dX = dY * gelu'(x) pour r(x)=ck*(x*clamp(c306*x+c5,0,cm))+cb :
   interieur : ck*(u + c306*x) ; u<=0 : ~0 ; u>=cm : ck*cm.               */
/* Derivee EXACTE de la GELU erf_v2 (meme rationnel que spur_k_gelu_erf) :
   g(x)=0.5*x*(1+h(u)), u=x/sqrt2, h(u)=u*P(y)/D(y), y=u^2 ; clamp |u|<=3.5.
   g'(x)=0.5*(1+h) + 0.5*x/sqrt2 * h'(u),  h'(u)=P/D + 2y*(P'D-PD')/D^2. */
static inline double gelu_erf_grad_d(double x){
    const double c=0.7071067811865476;
    double u=x*c;
    if(u>3.5) return 1.0;
    if(u<-3.5) return 0.0;
    double y=u*u;
    double P=SPV2_ERF_N[4], dP=0.0;
    for(int i=3;i>=0;i--){ dP=dP*y+P; P=P*y+SPV2_ERF_N[i]; }
    double D=SPV2_ERF_D[5], dD=0.0;
    for(int i=4;i>=0;i--){ dD=dD*y+D; D=D*y+SPV2_ERF_D[i]; }
    double r=P/D;
    double hp=r+2.0*y*(dP*D-P*dD)/(D*D);
    double h=u*r;
    return 0.5*(1.0+h)+0.5*x*c*hp;
}

/* Same derivative, 4 AVX2 lanes: vector Horner plus Horner derivative,
   clamp |u|<=3.5, saturation identical to the scalar version
   (u>3.5 -> 1, u<-3.5 -> 0). */
static inline __m256d gelu_erf_grad_v(__m256d vx){
    const __m256d c   = _mm256_set1_pd(0.7071067811865476);
    const __m256d half= _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d lim = _mm256_set1_pd(3.5);
    const __m256d zero= _mm256_setzero_pd();
    __m256d u = _mm256_mul_pd(vx,c);
    __m256d uc= _mm256_min_pd(lim,_mm256_max_pd(_mm256_sub_pd(zero,lim),u));
    __m256d y = _mm256_mul_pd(uc,uc);
    __m256d P = _mm256_set1_pd(SPV2_ERF_N[4]), dP = zero;
    for(int i=3;i>=0;i--){
        __m256d ndP = _mm256_fmadd_pd(dP,y,P);
        P = _mm256_fmadd_pd(P,y,_mm256_set1_pd(SPV2_ERF_N[i]));
        dP = ndP;
    }
    __m256d D = _mm256_set1_pd(SPV2_ERF_D[5]), dD = zero;
    for(int i=4;i>=0;i--){
        __m256d ndD = _mm256_fmadd_pd(dD,y,D);
        D = _mm256_fmadd_pd(D,y,_mm256_set1_pd(SPV2_ERF_D[i]));
        dD = ndD;
    }
    __m256d r  = _mm256_div_pd(P,D);
    __m256d hp = _mm256_add_pd(r,
        _mm256_div_pd(_mm256_mul_pd(_mm256_add_pd(y,y),
            _mm256_sub_pd(_mm256_mul_pd(dP,D),_mm256_mul_pd(P,dD))),
            _mm256_mul_pd(D,D)));
    __m256d h  = _mm256_mul_pd(uc,r);
    __m256d g  = _mm256_add_pd(_mm256_mul_pd(half,_mm256_add_pd(one,h)),
                              _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(half,vx),c),hp));
    g = _mm256_blendv_pd(g, one, _mm256_cmp_pd(u,lim,_CMP_GT_OQ));
    g = _mm256_blendv_pd(g, zero,_mm256_cmp_pd(u,_mm256_sub_pd(zero,lim),_CMP_LT_OQ));
    return g;
}

void spur_batch_gelu_backward(const double* dY,const double* x,double* dX,
                              long long n){
    long long vec=n&~3LL;
    #pragma omp parallel for schedule(static) if(n>SPUR_OMP_MIN)
    for(long long i=0;i<vec;i+=4)
        _mm256_storeu_pd(dX+i,_mm256_mul_pd(_mm256_loadu_pd(dY+i),
                                           gelu_erf_grad_v(_mm256_loadu_pd(x+i))));
    for(long long i=vec;i<n;i++) dX[i]=dY[i]*gelu_erf_grad_d(x[i]);
}

/* ================= BACKWARD erf / tanh / sigmoid ==========================
   Derivees exactes des approximations rationnelles certifiees :
   r(x) = cn*(x+c3*x^3)/(b0+b2*x^2)  =>
   r'(x) = cn*[(1+3c3x^2)(b0+b2x^2) - (x+c3x^3)*2b2x] / (b0+b2x^2)^2
   clamp [lo,hi] : derivee nulle hors bornes.                              */
static void rat_backward(const double* dY,const double* x,double* out,
                         long long n,
                         double cn,double c3,double b0,double b2,
                         double lo,double hi){
    long long vec=n&~3LL;
    __m256d vcn=_mm256_set1_pd(cn),vc3=_mm256_set1_pd(c3);
    __m256d vb0=_mm256_set1_pd(b0),vb2=_mm256_set1_pd(b2);
    __m256d vlo=_mm256_set1_pd(lo),vhi=_mm256_set1_pd(hi);
    __m256d two=_mm256_set1_pd(2.0),three=_mm256_set1_pd(3.0);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=4){
        __m256d vx=_mm256_loadu_pd(x+i);
        __m256d vd=_mm256_loadu_pd(dY+i);
        __m256d y=_mm256_max_pd(vlo,_mm256_min_pd(vhi,vx));
        /* dans la zone clampee : derivee nulle */
        __m256d inside=_mm256_and_pd(
            _mm256_cmp_pd(vx,vlo,_CMP_GT_OQ),
            _mm256_cmp_pd(vx,vhi,_CMP_LT_OQ));
        __m256d x2=_mm256_mul_pd(y,y);
        __m256d den=_mm256_add_pd(vb0,_mm256_mul_pd(vb2,x2));
        __m256d num=_mm256_add_pd(y,_mm256_mul_pd(vc3,
                    _mm256_mul_pd(y,x2)));
        __m256d np_=_mm256_add_pd(_mm256_set1_pd(1.0),
                          _mm256_mul_pd(three,_mm256_mul_pd(vc3,x2)));
        __m256d dp=_mm256_mul_pd(two,_mm256_mul_pd(vb2,y));
        __m256d g=_mm256_div_pd(
            _mm256_sub_pd(_mm256_mul_pd(np_,den),_mm256_mul_pd(num,dp)),
            _mm256_mul_pd(den,den));
        /* masque : AND (pas MUL ! les bits du masque sont 0/all-ones) */
        g=_mm256_and_pd(g,inside);
        _mm256_storeu_pd(out+i,_mm256_mul_pd(vcn,
            _mm256_mul_pd(vd,g)));
    }
    for(long long i=vec;i<n;i++){
        double xi=x[i];
        if(xi<=lo||xi>=hi){ out[i]=0.0; continue; }
        double xc=xi<lo?lo:(xi>hi?hi:xi);
        double x2=xc*xc;
        double num=xc+c3*xc*x2;
        double den=b0+b2*x2;
        double np_=1.0+3.0*c3*x2;
        double dp=2.0*b2*xc;
        double g=(np_*den-num*dp)/(den*den);
        out[i]=dY[i]*cn*g;
    }
}

void spur_batch_erf_backward(const double* dY,const double* x,double* out,
                             long long n){
    rat_backward(dY,x,out,n,1.106774,0.034298,0.995,0.378089,-2.0,2.0);
}
void spur_batch_tanh_backward(const double* dY,const double* x,double* out,
                              long long n){
    rat_backward(dY,x,out,n,0.900021,0.053639,0.90122,0.343141,-3.0,3.0);
}
/* sigmoid = 0.5 + 0.5*tanh_a(x/2) => s' = 0.25*tanh_a'(x/2) */
void spur_batch_sigmoid_backward(const double* dY,const double* x,
                                 double* out,long long n){
    /* implementation directe via tanh_backward sur x/2 */
    {
        double* xs=(double*)malloc((size_t)n*sizeof(double));
        double* g =(double*)malloc((size_t)n*sizeof(double));
        if(!xs||!g){ free(xs); free(g);
            for(long long i=0;i<n;i++) out[i]=0.0; return; }
        for(long long i=0;i<n;i++) xs[i]=0.5*x[i];
        spur_batch_tanh_backward(dY,xs,g,n);
        for(long long i=0;i<n;i++) out[i]=0.25*g[i];
        free(xs); free(g);
    }
}

/* ================= FLOAT32 — 8 lanes/vector, ~x2 debit ==================== */
void spur_batch_gelu_f32(const float* x,float* out,long long n){
    if(__builtin_expect(spur_use_avx512(0),0)){
        spur_batch_gelu_f32_avx512(x,out,n); return;
    }
    long long vec=n&~7LL;
    __m256 c306=_mm256_set1_ps(0.306923f),c501=_mm256_set1_ps(0.501f);
    __m256 cm=_mm256_set1_ps(1.002f),z=_mm256_setzero_ps();
    __m256 ck=_mm256_set1_ps(0.997729f),cb=_mm256_set1_ps(-0.004004f);
    #pragma omp parallel for schedule(static)
    for(long long i=0;i<vec;i+=8){
        __m256 vx=_mm256_loadu_ps(x+i);
        __m256 u=_mm256_fmadd_ps(c306,vx,c501);
        u=_mm256_max_ps(u,z); u=_mm256_min_ps(u,cm);
        __m256 r=_mm256_mul_ps(vx,u);
        _mm256_storeu_ps(out+i,_mm256_add_ps(_mm256_mul_ps(r,ck),cb));
    }
    for(long long i=vec;i<n;i++){
        float u=0.306923f*x[i]+0.501f;
        u=fminf(fmaxf(u,0.0f),1.002f);
        out[i]=0.997729f*(x[i]*u)-0.004004f;
    }
}

/* ===== Poids pre-packes (inference) =====
   Layout : panneaux de 32 colonnes de B, chacun [q][32] sur tout k (zero-padde).
   Un seul packing sert a tous les blocs kb/jb (les bornes jb sont multiples de 32). */
#define NR32 32
int spur_avx512_active(void){ return spur_use_avx512(1) ? 1 : 0; }
/* Hardware capability, independent of SPUR_FORCE_AVX512 (tests that force the
   AVX-512 path must skip on CPUs that cannot execute it). */
int spur_cpu_has_avx512(void){ return spur_cpu_avx512(); }

float* spur_pack_nt_f32(const float* B,long long n,long long k){
    long long npan=(n+NR32-1)/NR32;
    float* buf=(float*)malloc(sizeof(float)*(size_t)npan*(size_t)k*NR32);
    if(!buf) return NULL;
    #pragma omp parallel for schedule(static)
    for(long long p=0;p<npan;p++){
        const long long j0=p*NR32;
        const long long valid=(n-j0<NR32)?n-j0:NR32;
        float* dst=buf+(size_t)p*k*NR32;
        for(long long q=0;q<k;q++)
            for(long long jj=0;jj<NR32;jj++)
                dst[q*NR32+jj]=(jj<valid)?B[(size_t)(j0+jj)*k+q]:0.0f;
    }
    return buf;
}
void spur_free_packed(void* p){ free(p); }

/* micro-noyau 8x32 f32 sur B pre-packe ; C doit etre initialise (zero ou accumule) */
#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static void mm32_core(const float* A,const float* Bpk,float* C,
                      long long m,long long k,long long n){
    for(long long kb=0;kb<k;kb+=MM_KC){
        const long long ke=(kb+MM_KC<k)?kb+MM_KC:k;
        const long long kc=ke-kb;
        for(long long jb=0;jb<n;jb+=MM_NC){
            const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
            const long long p0=jb/NR32;
            const long long npan=(je-jb+NR32-1)/NR32;
            #pragma omp parallel for schedule(static)
            for(long long i0=0;i0<m/8;i0++){
                const float* ar=A+(size_t)i0*8*k+kb;
                float* cr=C+(size_t)i0*8*n;
                float abuf[8*MM_KC] __attribute__((aligned(64)));
                for(long long qi=0;qi<kc;qi++)
                    for(int r=0;r<8;r++) abuf[qi*8+r]=ar[r*k+qi];
                for(long long p=p0;p<p0+npan;p++){
                    const long long j0=p*NR32;
                    const long long valid=(n-j0<NR32)?n-j0:NR32;
                    const __mmask16 m0=(__mmask16)((valid>=16)?0xFFFF:((1u<<valid)-1));
                    const __mmask16 m1=(__mmask16)((valid<=16)?0:((valid>=32)?0xFFFF:((1u<<(valid-16))-1)));
                    const float* bp=Bpk+(size_t)p*k*NR32+(size_t)kb*NR32;
                    __m512 lo[8],hi[8];
                    for(int r=0;r<8;r++){ lo[r]=_mm512_setzero_ps(); hi[r]=_mm512_setzero_ps(); }
                    for(long long qi=0;qi<kc;qi++){
                        const __m512 b0=_mm512_loadu_ps(bp+qi*NR32);
                        const __m512 b1=_mm512_loadu_ps(bp+qi*NR32+16);
                        const float* ap=abuf+qi*8;
                        for(int r=0;r<8;r++){
                            const __m512 a=_mm512_set1_ps(ap[r]);
                            lo[r]=_mm512_fmadd_ps(a,b0,lo[r]);
                            hi[r]=_mm512_fmadd_ps(a,b1,hi[r]);
                        }
                    }
                    for(int r=0;r<8;r++){
                        float* ptr=cr+(size_t)r*n+j0;
                        _mm512_mask_storeu_ps(ptr,m0,_mm512_add_ps(_mm512_maskz_loadu_ps(m0,ptr),lo[r]));
                        _mm512_mask_storeu_ps(ptr+16,m1,_mm512_add_ps(_mm512_maskz_loadu_ps(m1,ptr+16),hi[r]));
                    }
                }
            }
            #pragma omp parallel for schedule(static)
            for(long long i=(m/8)*8;i<m;i++){
                const float* ar=A+(size_t)i*k+kb;
                float* cr=C+(size_t)i*n;
                for(long long p=p0;p<p0+npan;p++){
                    const long long j0=p*NR32;
                    const long long valid=(n-j0<NR32)?n-j0:NR32;
                    const __mmask16 m0=(__mmask16)((valid>=16)?0xFFFF:((1u<<valid)-1));
                    const __mmask16 m1=(__mmask16)((valid<=16)?0:((valid>=32)?0xFFFF:((1u<<(valid-16))-1)));
                    const float* bp=Bpk+(size_t)p*k*NR32+(size_t)kb*NR32;
                    __m512 l=_mm512_setzero_ps(),h=_mm512_setzero_ps();
                    for(long long qi=0;qi<kc;qi++){
                        const __m512 a=_mm512_set1_ps(ar[qi]);
                        l=_mm512_fmadd_ps(a,_mm512_loadu_ps(bp+qi*NR32),l);
                        h=_mm512_fmadd_ps(a,_mm512_loadu_ps(bp+qi*NR32+16),h);
                    }
                    float* ptr=cr+j0;
                    _mm512_mask_storeu_ps(ptr,m0,_mm512_add_ps(_mm512_maskz_loadu_ps(m0,ptr),l));
                    _mm512_mask_storeu_ps(ptr+16,m1,_mm512_add_ps(_mm512_maskz_loadu_ps(m1,ptr+16),h));
                }
            }
        }
    }
}

/* C = A . B^T avec B pre-packe (AVX-512 requis : verifier spur_avx512_active) */
void spur_matmul_nt_f32_packed(const float* A,const float* Bpk,float* C,
                               long long m,long long k,long long n){
    memset(C,0,(size_t)m*n*sizeof(float));
    mm32_core(A,Bpk,C,m,k,n);
}

/* gelu(A . B^T + bias) avec B pre-packe (k non tuile). */
#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512vl")))
#endif
static void gelu32_core(const float* A,const float* Bpk,const float* bias,float* C,
                        long long m,long long k,long long n){
    /* epilogue : GELU exacte = 0.5*x*(1+erf(x/sqrt2)), erf = rationnel erf_v2 (cf. spur_k_gelu_erf).
       u clampe a +-3.5 : erf(3.5)=1-7e-7, donc saturation identique au scalaire. */
    #define SPUR_EPI(ACC,PTR,MK,J0)                                              \
        do{                                                                      \
            __m512 xb=_mm512_add_ps(ACC,                                         \
                (bias)?_mm512_maskz_loadu_ps(MK,bias+(J0)):_mm512_setzero_ps()); \
            __m512 uu=_mm512_mul_ps(xb,_mm512_set1_ps(0.7071067811865476f)); \
            __m512 u=_mm512_min_ps(_mm512_max_ps(uu,_mm512_set1_ps(-3.5f)),  \
                _mm512_set1_ps(3.5f));                                           \
            __m512 y=_mm512_mul_ps(u,u);                                         \
            __m512 pn=_mm512_set1_ps((float)SPV2_ERF_N[4]);                      \
            for(int kk=3;kk>=0;kk--)                                             \
                pn=_mm512_fmadd_ps(pn,y,_mm512_set1_ps((float)SPV2_ERF_N[kk])); \
            __m512 dn=_mm512_set1_ps((float)SPV2_ERF_D[5]);                      \
            for(int kk=4;kk>=0;kk--)                                             \
                dn=_mm512_fmadd_ps(dn,y,_mm512_set1_ps((float)SPV2_ERF_D[kk])); \
            __m512 h=_mm512_mul_ps(u,_mm512_div_ps(pn,dn));                      \
            h=_mm512_mask_blend_ps(_mm512_cmp_ps_mask(uu,_mm512_set1_ps(3.5f),_CMP_GT_OQ),h,_mm512_set1_ps(1.0f)); \
            h=_mm512_mask_blend_ps(_mm512_cmp_ps_mask(uu,_mm512_set1_ps(-3.5f),_CMP_LT_OQ),h,_mm512_set1_ps(-1.0f)); \
            __m512 g=_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f),xb),       \
                _mm512_add_ps(_mm512_set1_ps(1.0f),h));                          \
            _mm512_mask_storeu_ps((PTR),(MK),g);                                 \
        }while(0)
    for(long long jb=0;jb<n;jb+=MM_NC){
        const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
        const long long p0=jb/NR32;
        const long long npan=(je-jb+NR32-1)/NR32;
        #pragma omp parallel for schedule(static)
        for(long long i0=0;i0<m/8;i0++){
            const float* ar=A+(size_t)i0*8*k;
            float* cr=C+(size_t)i0*8*n;
            for(long long p=p0;p<p0+npan;p++){
                const long long j0=p*NR32;
                const long long valid=(n-j0<NR32)?n-j0:NR32;
                const __mmask16 m0=(__mmask16)((valid>=16)?0xFFFF:((1u<<valid)-1));
                const __mmask16 m1=(__mmask16)((valid<=16)?0:((valid>=32)?0xFFFF:((1u<<(valid-16))-1)));
                const float* bp=Bpk+(size_t)p*k*NR32;
                __m512 lo[8],hi[8];
                for(int r=0;r<8;r++){ lo[r]=_mm512_setzero_ps(); hi[r]=_mm512_setzero_ps(); }
                for(long long q=0;q<k;q++){
                    const __m512 b0=_mm512_loadu_ps(bp+q*NR32);
                    const __m512 b1=_mm512_loadu_ps(bp+q*NR32+16);
                    for(int r=0;r<8;r++){
                        const __m512 a=_mm512_set1_ps(ar[r*k+q]);
                        lo[r]=_mm512_fmadd_ps(a,b0,lo[r]);
                        hi[r]=_mm512_fmadd_ps(a,b1,hi[r]);
                    }
                }
                for(int r=0;r<8;r++){
                    SPUR_EPI(lo[r],cr+(size_t)r*n+j0,m0,j0);
                    SPUR_EPI(hi[r],cr+(size_t)r*n+j0+16,m1,j0+16);
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for(long long i=(m/8)*8;i<m;i++){
            const float* ar=A+(size_t)i*k;
            float* cr=C+(size_t)i*n;
            for(long long p=p0;p<p0+npan;p++){
                const long long j0=p*NR32;
                const long long valid=(n-j0<NR32)?n-j0:NR32;
                const __mmask16 m0=(__mmask16)((valid>=16)?0xFFFF:((1u<<valid)-1));
                const __mmask16 m1=(__mmask16)((valid<=16)?0:((valid>=32)?0xFFFF:((1u<<(valid-16))-1)));
                const float* bp=Bpk+(size_t)p*k*NR32;
                __m512 l=_mm512_setzero_ps(),h=_mm512_setzero_ps();
                for(long long q=0;q<k;q++){
                    const __m512 a=_mm512_set1_ps(ar[q]);
                    l=_mm512_fmadd_ps(a,_mm512_loadu_ps(bp+q*NR32),l);
                    h=_mm512_fmadd_ps(a,_mm512_loadu_ps(bp+q*NR32+16),h);
                }
                SPUR_EPI(l,cr+j0,m0,j0);
                SPUR_EPI(h,cr+j0+16,m1,j0+16);
            }
        }
    }
    #undef SPUR_EPI
}

void spur_matmul_nt_gelu_f32_packed(const float* A,const float* Bpk,const float* bias,
                                    float* C,long long m,long long k,long long n){
    gelu32_core(A,Bpk,bias,C,m,k,n);
}

/* wrappers non pre-packes : pack puis noyau (appeles par les dispatchers) */
static int spur_matmul_nt_f32_avx512(const float* A,const float* B,float* C,
                                     long long m,long long k,long long n){
    float* Bpk=spur_pack_nt_f32(B,n,k);
    if(!Bpk) return 0;
    memset(C,0,(size_t)m*n*sizeof(float));
    mm32_core(A,Bpk,C,m,k,n);
    free(Bpk);
    return 1;
}
static int spur_matmul_nt_gelu_f32_avx512(const float* A,const float* B,
                                          const float* bias,float* C,
                                          long long m,long long k,long long n){
    float* Bpk=spur_pack_nt_f32(B,n,k);
    if(!Bpk) return 0;
    gelu32_core(A,Bpk,bias,C,m,k,n);
    free(Bpk);
    return 1;
}

void spur_matmul_nt_f32(const float* A,const float* B,float* C,
                        long long m,long long k,long long n){
    if(__builtin_expect(spur_use_avx512(1),0)){
        if(spur_matmul_nt_f32_avx512(A,B,C,m,k,n)) return;
    }
    memset(C,0,(size_t)m*n*sizeof(float));
    for(long long kb=0;kb<k;kb+=MM_KC){
        const long long ke=(kb+MM_KC<k)?kb+MM_KC:k;
        for(long long jb=0;jb<n;jb+=MM_NC){
            const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
            #pragma omp parallel for schedule(static)
            for(long long i0=0;i0<m/8;i0++){   /* 8 lignes f32 par bloc */
                const float* ar=A+(size_t)i0*8*k;
                float* cr=C+(size_t)i0*8*n;
                for(long long j=jb;j<je;j++){
                    const float* br=B+(size_t)j*k;
                    __m256 v0=_mm256_setzero_ps(),v1=_mm256_setzero_ps();
                    __m256 v2=_mm256_setzero_ps(),v3=_mm256_setzero_ps();
                    __m256 v4=_mm256_setzero_ps(),v5=_mm256_setzero_ps();
                    __m256 v6=_mm256_setzero_ps(),v7=_mm256_setzero_ps();
                    long long q=kb;
                    for(;q+7<ke;q+=8){
                        __m256 av0=_mm256_loadu_ps(ar+q);
                        __m256 av1=_mm256_loadu_ps(ar+k+q);
                        __m256 av2=_mm256_loadu_ps(ar+2*k+q);
                        __m256 av3=_mm256_loadu_ps(ar+3*k+q);
                        __m256 av4=_mm256_loadu_ps(ar+4*k+q);
                        __m256 av5=_mm256_loadu_ps(ar+5*k+q);
                        __m256 av6=_mm256_loadu_ps(ar+6*k+q);
                        __m256 av7=_mm256_loadu_ps(ar+7*k+q);
                        __m256 bv=_mm256_loadu_ps(br+q);
                        v0=_mm256_fmadd_ps(av0,bv,v0);
                        v1=_mm256_fmadd_ps(av1,bv,v1);
                        v2=_mm256_fmadd_ps(av2,bv,v2);
                        v3=_mm256_fmadd_ps(av3,bv,v3);
                        v4=_mm256_fmadd_ps(av4,bv,v4);
                        v5=_mm256_fmadd_ps(av5,bv,v5);
                        v6=_mm256_fmadd_ps(av6,bv,v6);
                        v7=_mm256_fmadd_ps(av7,bv,v7);
                    }
                    /* reste k (ke-q < 8) : scalaire, sinon ces termes sont perdus */
                    float t0=0,t1=0,t2=0,t3=0,t4=0,t5=0,t6=0,t7=0;
                    for(;q<ke;q++){
                        const float bq=br[q];
                        t0+=ar[q]*bq;      t1+=ar[k+q]*bq;
                        t2+=ar[2*k+q]*bq;  t3+=ar[3*k+q]*bq;
                        t4+=ar[4*k+q]*bq;  t5+=ar[5*k+q]*bq;
                        t6+=ar[6*k+q]*bq;  t7+=ar[7*k+q]*bq;
                    }
                    cr[j]     +=t0; cr[n+j]    +=t1;
                    cr[2*n+j] +=t2; cr[3*n+j]  +=t3;
                    cr[4*n+j] +=t4; cr[5*n+j]  +=t5;
                    cr[6*n+j] +=t6; cr[7*n+j]  +=t7;
                    /* reduction horizontale f32 */
                    cr[j]     +=hsum8(v0); cr[n+j]    +=hsum8(v1);
                    cr[2*n+j] +=hsum8(v2); cr[3*n+j]  +=hsum8(v3);
                    cr[4*n+j] +=hsum8(v4); cr[5*n+j]  +=hsum8(v5);
                    cr[6*n+j] +=hsum8(v6); cr[7*n+j]  +=hsum8(v7);
                }
            }
            #pragma omp parallel for schedule(static)
            for(long long i=(m/8)*8;i<m;i++){
                const float* xr=A+(size_t)i*k;
                float* tr=C+(size_t)i*n;
                for(long long j=jb;j<je;j++){
                    const float* wr=B+(size_t)j*k;
                    __m256 acc=_mm256_setzero_ps();
                    long long q=kb;
                    for(;q+7<ke;q+=8)
                        acc=_mm256_fmadd_ps(_mm256_loadu_ps(xr+q),
                                            _mm256_loadu_ps(wr+q),acc);
                    float s=hsum8(acc);
                    for(;q<ke;q++) s+=xr[q]*wr[q];
                    tr[j]+=s;
                }
            }
        }
    }
}

void spur_matmul_nt_gelu_f32(const float* A,const float* B,
                             const float* bias,float* C,
                             long long m,long long k,long long n){
    if(__builtin_expect(spur_use_avx512(1),0)){
        if(spur_matmul_nt_gelu_f32_avx512(A,B,bias,C,m,k,n)) return;
    }
    for(long long jb=0;jb<n;jb+=MM_NC){
        const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
        #pragma omp parallel for schedule(static)
        for(long long i0=0;i0<m/8;i0++){
            const float* ar=A+(size_t)i0*8*k;
            float* cr=C+(size_t)i0*8*n;
            for(long long j=jb;j<je;j++){
                const float* br=B+(size_t)j*k;
                __m256 acc=_mm256_setzero_ps();
                long long q=0;
                for(;q+7<k;q+=8)
                    acc=_mm256_fmadd_ps(_mm256_loadu_ps(ar+q),
                                        _mm256_loadu_ps(br+q),acc);
                float s=hsum8(acc);
                for(;q<k;q++) s+=ar[q]*br[q];
                cr[j]=gelu_f32_scalar(s+(bias?bias[j]:0.0f));
                /* lignes 1..7 du bloc : memes offsets que spur_matmul_nt_f32 */
                for(long long r2=1;r2<8;r2++){
                    __m256 vr=_mm256_setzero_ps();
                    const float* arr=ar+(size_t)r2*k;
                    for(q=0;q+7<k;q+=8)
                        vr=_mm256_fmadd_ps(_mm256_loadu_ps(arr+q),
                                           _mm256_loadu_ps(br+q),vr);
                    float sr=hsum8(vr);
                    for(;q<k;q++) sr+=arr[q]*br[q];
                    cr[(size_t)r2*n+j]=gelu_f32_scalar(sr+(bias?bias[j]:0.0f));
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for(long long i=(m/8)*8;i<m;i++){
            const float* xr=A+(size_t)i*k;
            float* tr=C+(size_t)i*n;
            for(long long j=jb;j<je;j++){
                const float* wr=B+(size_t)j*k;
                __m256 acc=_mm256_setzero_ps();
                long long q=0;
                for(;q+7<k;q+=8)
                    acc=_mm256_fmadd_ps(_mm256_loadu_ps(xr+q),
                                        _mm256_loadu_ps(wr+q),acc);
                float s=hsum8(acc);
                for(;q<k;q++) s+=xr[q]*wr[q];
                tr[j]=gelu_f32_scalar(s+(bias?bias[j]:0.0f));
            }
        }
    }
}

/* Same derivative in native f32 (previously: per-element f64 conversion). */
static inline __m256 gelu_erf_grad_v_ps(__m256 vx){
    const __m256 c   = _mm256_set1_ps(0.7071067811865476f);
    const __m256 half= _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 lim = _mm256_set1_ps(3.5f);
    const __m256 zero= _mm256_setzero_ps();
    __m256 u = _mm256_mul_ps(vx,c);
    __m256 uc= _mm256_min_ps(lim,_mm256_max_ps(_mm256_sub_ps(zero,lim),u));
    __m256 y = _mm256_mul_ps(uc,uc);
    __m256 P = _mm256_set1_ps((float)SPV2_ERF_N[4]), dP = zero;
    for(int i=3;i>=0;i--){
        __m256 ndP = _mm256_fmadd_ps(dP,y,P);
        P = _mm256_fmadd_ps(P,y,_mm256_set1_ps((float)SPV2_ERF_N[i]));
        dP = ndP;
    }
    __m256 D = _mm256_set1_ps((float)SPV2_ERF_D[5]), dD = zero;
    for(int i=4;i>=0;i--){
        __m256 ndD = _mm256_fmadd_ps(dD,y,D);
        D = _mm256_fmadd_ps(D,y,_mm256_set1_ps((float)SPV2_ERF_D[i]));
        dD = ndD;
    }
    __m256 r  = _mm256_div_ps(P,D);
    __m256 hp = _mm256_add_ps(r,
        _mm256_div_ps(_mm256_mul_ps(_mm256_add_ps(y,y),
            _mm256_sub_ps(_mm256_mul_ps(dP,D),_mm256_mul_ps(P,dD))),
            _mm256_mul_ps(D,D)));
    __m256 h  = _mm256_mul_ps(uc,r);
    __m256 g  = _mm256_add_ps(_mm256_mul_ps(half,_mm256_add_ps(one,h)),
                             _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(half,vx),c),hp));
    g = _mm256_blendv_ps(g, one, _mm256_cmp_ps(u,lim,_CMP_GT_OQ));
    g = _mm256_blendv_ps(g, zero,_mm256_cmp_ps(u,_mm256_sub_ps(zero,lim),_CMP_LT_OQ));
    return g;
}

void spur_batch_gelu_backward_f32(const float* dY,const float* x,float* dX,
                                  long long n){
    long long vec=n&~7LL;
    #pragma omp parallel for schedule(static) if(n>SPUR_OMP_MIN)
    for(long long i=0;i<vec;i+=8)
        _mm256_storeu_ps(dX+i,_mm256_mul_ps(_mm256_loadu_ps(dY+i),
                                           gelu_erf_grad_v_ps(_mm256_loadu_ps(x+i))));
    for(long long i=vec;i<n;i++)
        dX[i]=(float)((double)dY[i]*gelu_erf_grad_d((double)x[i]));
}

/* ================= TRANSFORMER PRIMITIVES =================================
   softmax, layernorm, adam and a training GEMM+GELU that keeps the
   pre-activation. The f32 paths are AVX2+FMA vectorized; the f64 paths are
   scalar (used by gradchecks, never the hot path).                           */

/* exp(x) for softmax. Range split x = n*ln2 + r, |r| <= ln2/2, Cephes
   polynomial for exp(r), then 2^n by exponent bits. Max relative error
   ~1e-7 on [-87.3, 88.7]; outside, exp underflows to 0 / overflows to inf,
   which softmax never observes (inputs are max-shifted to <= 0). */
static inline __m256 exp256_ps(__m256 x){
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi=_mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo=_mm256_set1_ps(-2.12194440e-4f);
    x=_mm256_min_ps(_mm256_set1_ps(88.7f),_mm256_max_ps(_mm256_set1_ps(-87.3f),x));
    const __m256 n=_mm256_round_ps(_mm256_mul_ps(x,log2e),
                                  _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    __m256 r=_mm256_sub_ps(x,_mm256_mul_ps(n,ln2_hi));
    r=_mm256_sub_ps(r,_mm256_mul_ps(n,ln2_lo));
    const __m256 z=_mm256_mul_ps(r,r);
    __m256 p=_mm256_set1_ps(1.9875691500e-4f);
    p=_mm256_fmadd_ps(p,r,_mm256_set1_ps(1.3981999507e-3f));
    p=_mm256_fmadd_ps(p,r,_mm256_set1_ps(8.3334519073e-3f));
    p=_mm256_fmadd_ps(p,r,_mm256_set1_ps(4.1665795894e-2f));
    p=_mm256_fmadd_ps(p,r,_mm256_set1_ps(1.6666665459e-1f));
    p=_mm256_fmadd_ps(p,r,_mm256_set1_ps(5.0000001201e-1f));
    p=_mm256_fmadd_ps(p,z,r);
    p=_mm256_add_ps(p,_mm256_set1_ps(1.0f));      /* 1 + r + r^2*P(r) */
    const __m256i e=_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(n),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(p,_mm256_castsi256_ps(e));
}

static inline float hmax8(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v),hi=_mm256_extractf128_ps(v,1);
    lo=_mm_max_ps(lo,hi);
    lo=_mm_max_ps(lo,_mm_movehdup_ps(lo));
    lo=_mm_max_ps(lo,_mm_movehl_ps(lo,lo));
    return _mm_cvtss_f32(lo);
}

/* Row-wise softmax, in place. Numerically stable (max subtracted). */
void spur_softmax_f32(float* x,long long rows,long long cols){
    long long vec=cols&~7LL;
    #pragma omp parallel for schedule(static) if(rows*cols>SPUR_OMP_MIN)
    for(long long r=0;r<rows;r++){
        float* row=x+r*cols;
        __m256 mx=_mm256_set1_ps(-INFINITY);
        for(long long j=0;j<vec;j+=8) mx=_mm256_max_ps(mx,_mm256_loadu_ps(row+j));
        float m=hmax8(mx);
        for(long long j=vec;j<cols;j++) m=fmaxf(m,row[j]);
        const __m256 vm=_mm256_set1_ps(m);
        __m256 sum=_mm256_setzero_ps();
        for(long long j=0;j<vec;j+=8){
            const __m256 e=exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(row+j),vm));
            _mm256_storeu_ps(row+j,e);
            sum=_mm256_add_ps(sum,e);
        }
        float s=hsum8(sum);
        for(long long j=vec;j<cols;j++){ row[j]=expf(row[j]-m); s+=row[j]; }
        const __m256 vi=_mm256_set1_ps(1.0f/s);
        for(long long j=0;j<vec;j+=8)
            _mm256_storeu_ps(row+j,_mm256_mul_ps(_mm256_loadu_ps(row+j),vi));
        for(long long j=vec;j<cols;j++) row[j]/=s;
    }
}

void spur_softmax_f64(double* x,long long rows,long long cols){
    #pragma omp parallel for schedule(static) if(rows*cols>SPUR_OMP_MIN)
    for(long long r=0;r<rows;r++){
        double* row=x+r*cols;
        double m=row[0];
        for(long long j=1;j<cols;j++) m=fmax(m,row[j]);
        double s=0.0;
        for(long long j=0;j<cols;j++){ row[j]=exp(row[j]-m); s+=row[j]; }
        for(long long j=0;j<cols;j++) row[j]/=s;
    }
}

/* Row-wise layernorm: out = (x-mean)/sqrt(var+eps) * g + b  (g,b optional). */
void spur_layernorm_f32(const float* x,const float* g,const float* b,float* out,
                        long long rows,long long cols,float eps){
    const long long vec=cols&~7LL;
    #pragma omp parallel for schedule(static) if(rows*cols>SPUR_OMP_MIN)
    for(long long r=0;r<rows;r++){
        const float* xr=x+r*cols;
        float* orow=out+r*cols;
        __m256 s=_mm256_setzero_ps(),sq=_mm256_setzero_ps();
        for(long long j=0;j<vec;j+=8){
            const __m256 v=_mm256_loadu_ps(xr+j);
            s=_mm256_add_ps(s,v);
            sq=_mm256_fmadd_ps(v,v,sq);
        }
        float sum=hsum8(s),sumsq=hsum8(sq);
        for(long long j=vec;j<cols;j++){ sum+=xr[j]; sumsq+=xr[j]*xr[j]; }
        const float mean=sum/cols;
        float var=sumsq/cols-mean*mean;
        if(var<0.0f) var=0.0f;
        const float inv=1.0f/sqrtf(var+eps);
        const __m256 vm=_mm256_set1_ps(mean),vv=_mm256_set1_ps(inv);
        for(long long j=0;j<vec;j+=8){
            __m256 y=_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr+j),vm),vv);
            if(g) y=_mm256_mul_ps(y,_mm256_loadu_ps(g+j));
            if(b) y=_mm256_add_ps(y,_mm256_loadu_ps(b+j));
            _mm256_storeu_ps(orow+j,y);
        }
        for(long long j=vec;j<cols;j++){
            float y=(xr[j]-mean)*inv;
            if(g) y*=g[j];
            if(b) y+=b[j];
            orow[j]=y;
        }
    }
}

void spur_layernorm_f64(const double* x,const double* g,const double* b,
                        double* out,long long rows,long long cols,double eps){
    #pragma omp parallel for schedule(static) if(rows*cols>SPUR_OMP_MIN)
    for(long long r=0;r<rows;r++){
        const double* xr=x+r*cols;
        double* orow=out+r*cols;
        double sum=0.0,sumsq=0.0;
        for(long long j=0;j<cols;j++){ sum+=xr[j]; sumsq+=xr[j]*xr[j]; }
        const double mean=sum/cols;
        const double inv=1.0/sqrt(sumsq/cols-mean*mean+eps);
        for(long long j=0;j<cols;j++){
            double y=(xr[j]-mean)*inv;
            if(g) y*=g[j];
            if(b) y+=b[j];
            orow[j]=y;
        }
    }
}

/* Adam update on flat buffers (same math as spur_math.nn.Adam):
   m <- b1*m+(1-b1)*g ; v <- b2*v+(1-b2)*g^2 ;
   p <- p - step_size*m/(sqrt(v)+eps2)   with bias corrections folded into
   step_size = lr*sqrt(1-b2^t)/(1-b1^t) and eps2 = eps*sqrt(1-b2^t). */
void spur_adam_f32(float* p,const float* g,float* m,float* v,long long n,
                   float step_size,float b1,float b2,float eps2){
    const __m256 vb1=_mm256_set1_ps(b1),vb2=_mm256_set1_ps(b2);
    const __m256 o1=_mm256_set1_ps(1.0f-b1),o2=_mm256_set1_ps(1.0f-b2);
    const __m256 vs=_mm256_set1_ps(step_size),ve=_mm256_set1_ps(eps2);
    const long long vec=n&~7LL;
    #pragma omp parallel for schedule(static) if(n>SPUR_OMP_MIN)
    for(long long i=0;i<vec;i+=8){
        const __m256 gg=_mm256_loadu_ps(g+i);
        const __m256 mm=_mm256_fmadd_ps(vb1,_mm256_loadu_ps(m+i),_mm256_mul_ps(o1,gg));
        _mm256_storeu_ps(m+i,mm);
        const __m256 vv=_mm256_fmadd_ps(vb2,_mm256_loadu_ps(v+i),
                                       _mm256_mul_ps(o2,_mm256_mul_ps(gg,gg)));
        _mm256_storeu_ps(v+i,vv);
        const __m256 upd=_mm256_div_ps(_mm256_mul_ps(vs,mm),
                                      _mm256_add_ps(_mm256_sqrt_ps(vv),ve));
        _mm256_storeu_ps(p+i,_mm256_sub_ps(_mm256_loadu_ps(p+i),upd));
    }
    for(long long i=vec;i<n;i++){
        m[i]=b1*m[i]+(1.0f-b1)*g[i];
        v[i]=b2*v[i]+(1.0f-b2)*g[i]*g[i];
        p[i]-=step_size*m[i]/(sqrtf(v[i])+eps2);
    }
}

/* AVX2 path of spur_matmul_nt_gelu_f32 plus the pre-activation stored in Pre
   (same layout as C): the backward pass needs it, and recomputing it would
   cost a full GEMM. GELU here is gelu_f32_scalar, exactly the function
   spur_batch_gelu_backward differentiates. */
void spur_matmul_nt_gelu_f32_train(const float* A,const float* B,
                                   const float* bias,float* C,float* Pre,
                                   long long m,long long k,long long n){
    for(long long jb=0;jb<n;jb+=MM_NC){
        const long long je=(jb+MM_NC<n)?jb+MM_NC:n;
        #pragma omp parallel for schedule(static)
        for(long long i0=0;i0<m/8;i0++){
            const float* ar=A+(size_t)i0*8*k;
            float* cr=C+(size_t)i0*8*n;
            float* pr=Pre+(size_t)i0*8*n;
            for(long long j=jb;j<je;j++){
                const float* br=B+(size_t)j*k;
                __m256 ac[8];
                for(int r=0;r<8;r++) ac[r]=_mm256_setzero_ps();
                long long q=0;
                for(;q+7<k;q+=8){
                    const __m256 bv=_mm256_loadu_ps(br+q);
                    for(int r=0;r<8;r++)
                        ac[r]=_mm256_fmadd_ps(_mm256_loadu_ps(ar+r*k+q),bv,ac[r]);
                }
                float tl[8]={0,0,0,0,0,0,0,0};
                for(;q<k;q++){
                    const float bq=br[q];
                    for(int r=0;r<8;r++) tl[r]+=ar[r*k+q]*bq;
                }
                const float bj=bias?bias[j]:0.0f;
                for(int r=0;r<8;r++){
                    const float s=hsum8(ac[r])+tl[r]+bj;
                    pr[(size_t)r*n+j]=s;
                    cr[(size_t)r*n+j]=gelu_f32_scalar(s);
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for(long long i=(m/8)*8;i<m;i++){
            const float* xr=A+(size_t)i*k;
            float* tr=C+(size_t)i*n;
            float* pr=Pre+(size_t)i*n;
            for(long long j=jb;j<je;j++){
                const float* wr=B+(size_t)j*k;
                __m256 acc=_mm256_setzero_ps();
                long long q=0;
                for(;q+7<k;q+=8)
                    acc=_mm256_fmadd_ps(_mm256_loadu_ps(xr+q),
                                        _mm256_loadu_ps(wr+q),acc);
                float s=hsum8(acc);
                for(;q<k;q++) s+=xr[q]*wr[q];
                s+=bias?bias[j]:0.0f;
                pr[j]=s;
                tr[j]=gelu_f32_scalar(s);
            }
        }
    }
}

/* ================= Linear attention O(N) (prefix-scan kernel) =============
   Per head, rows q,k,v (hd each) laid out (B,T,H,hd) contiguous:
     S_i = sum_{j<=i} k_j v_j^T,  z_i = sum_{j<=i} k_j
     O_i = (S_i . q_i) / (q_i . z_i + eps)
   normalize=1 L2-normalizes q and k per row first (cosine form). One pass,
   O(T hd^2) per head, no T x T matrix. hd <= 64 (state on the stack). */
void spur_linear_attn_f32(const float* q,const float* k,const float* v,
                          float* out,long long B,long long T,long long H,
                          long long hd,float eps,int normalize){
    if(hd>64) return;
    const long long stride_t=H*hd, stride_b=T*stride_t;
    #pragma omp parallel for schedule(static) if(B*H>1)
    for(long long bh=0;bh<B*H;bh++){
        const long long b=bh/H, h=bh%H;
        const float* qb=q+b*stride_b+h*hd;
        const float* kb=k+b*stride_b+h*hd;
        const float* vb=v+b*stride_b+h*hd;
        float* ob=out+b*stride_b+h*hd;
        float S[64*64], z[64], qn[64], kn[64];
        for(long long i=0;i<hd*hd;i++) S[i]=0.0f;
        for(long long i=0;i<hd;i++) z[i]=0.0f;
        for(long long t=0;t<T;t++){
            const float* qt=qb+t*stride_t;
            const float* kt=kb+t*stride_t;
            const float* vt=vb+t*stride_t;
            float* ot=ob+t*stride_t;
            if(normalize){
                float sq=0.0f, sk=0.0f;
                for(long long i=0;i<hd;i++){ sq+=qt[i]*qt[i]; sk+=kt[i]*kt[i]; }
                sq=1.0f/(sqrtf(sq)+1e-12f); sk=1.0f/(sqrtf(sk)+1e-12f);
                for(long long i=0;i<hd;i++){ qn[i]=qt[i]*sq; kn[i]=kt[i]*sk; }
            } else {
                for(long long i=0;i<hd;i++){ qn[i]=qt[i]; kn[i]=kt[i]; }
            }
            for(long long j=0;j<hd;j++){
                const float kj=kn[j];
                z[j]+=kj;
                float* Sj=S+j*hd;
                for(long long c=0;c<hd;c++) Sj[c]+=kj*vt[c];
            }
            float den=eps;
            for(long long j=0;j<hd;j++) den+=qn[j]*z[j];
            const float inv=1.0f/den;
            for(long long c=0;c<hd;c++){
                float acc=0.0f;
                for(long long j=0;j<hd;j++) acc+=S[j*hd+c]*qn[j];
                ot[c]=acc*inv;
            }
        }
    }
}

/* ===================== fused causal attention ============================
   out = softmax(scale . q k^T + mask) v, in one pass, no T x T allocation
   beyond a per-thread score row. q: (B,T,H,dh), k/v: (B,T_all,Hkv,dh) with
   Hkv a divisor of H (GQA/MQA: q head h reads kv head h/(H/Hkv)). Query row
   t sits at absolute position t_past+t, cache column j at start+j; a key is
   visible when abs_k <= abs_q and abs_k > abs_q - window (window=0: no lower
   bound). probs, when not NULL, receives the (B,H,T,T_all) softmax rows.
   dh <= 64. */
void spur_attn_f32(const float* q,const float* k,const float* v,float* out,
                   float* probs,long long B,long long T,long long T_all,
                   long long H,long long Hkv,long long dh,float scale,
                   long long t_past,long long start,long long window){
    if(dh>64||H<=0||Hkv<=0||H%Hkv!=0||T_all<=0) return;
    const long long group=H/Hkv, sq=H*dh, sk=Hkv*dh;
    #pragma omp parallel for schedule(static) if(B*H>1)
    for(long long bh=0;bh<B*H;bh++){
        const long long b=bh/H, h=bh%H, hk=h/group;
        const float* qb=q+b*T*sq+h*dh;
        const float* kb=k+b*T_all*sk+hk*dh;
        const float* vb=v+b*T_all*sk+hk*dh;
        float* ob=out+b*T*sq+h*dh;
        float* sb=(probs!=NULL)?probs+(b*H+h)*T*T_all:NULL;
        float* s=malloc(sizeof(float)*T_all);
        if(!s) continue;
        for(long long t=0;t<T;t++){
            const float* qr=qb+t*sq;
            const long long row=t_past+t;
            float mx=-INFINITY;
            for(long long j=0;j<T_all;j++){
                const long long absj=start+j;
                if(absj>row||(window>0&&absj<=row-window)){ s[j]=-INFINITY; continue; }
                const float* kr=kb+j*sk;
                __m256 acc=_mm256_setzero_ps();
                long long c=0;
                for(;c+8<=dh;c+=8)
                    acc=_mm256_fmadd_ps(_mm256_loadu_ps(qr+c),_mm256_loadu_ps(kr+c),acc);
                float d=hsum8(acc);
                for(;c<dh;c++) d+=qr[c]*kr[c];
                d*=scale;
                s[j]=d;
                if(d>mx) mx=d;
            }
            float* orow=ob+t*sq;
            if(!(mx>-INFINITY)){          /* every key masked: no context */
                for(long long c=0;c<dh;c++) orow[c]=0.0f;
                if(sb) memset(sb+t*T_all,0,sizeof(float)*T_all);
                continue;
            }
            float sum=0.0f;
            for(long long j=0;j<T_all;j++){ s[j]=expf(s[j]-mx); sum+=s[j]; }
            const float inv=1.0f/sum;
            for(long long j=0;j<T_all;j++) s[j]*=inv;
            if(sb) memcpy(sb+t*T_all,s,sizeof(float)*T_all);
            for(long long c=0;c<dh;c++) orow[c]=0.0f;
            for(long long j=0;j<T_all;j++){
                const float p=s[j];
                if(p==0.0f) continue;
                const float* vr=vb+j*sk;
                for(long long c=0;c<dh;c++) orow[c]+=p*vr[c];
            }
        }
        free(s);
    }
}

/* ============================ top-k =====================================
   Top-k by value, descending, deterministic: equal values keep the smaller
   index (same order as np.argsort(-x, kind="stable")[:k]). Min-heap of the
   k best, O(n log k), no T x T or full sort. NaN is skipped; if fewer than
   k finite values exist the tail is padded with (-INFINITY, -1). */
static void _topk_sift(float* hv,long long* hi,long long i,long long k){
    for(;;){
        const long long l=2*i+1, r=l+1;
        long long w=i;
        if(l<k&&(hv[l]<hv[w]||(hv[l]==hv[w]&&hi[l]>hi[w]))) w=l;
        if(r<k&&(hv[r]<hv[w]||(hv[r]==hv[w]&&hi[r]>hi[w]))) w=r;
        if(w==i) break;
        const float tv=hv[i]; hv[i]=hv[w]; hv[w]=tv;
        const long long ti=hi[i]; hi[i]=hi[w]; hi[w]=ti;
        i=w;
    }
}

void spur_topk_f32(const float* x,long long n,long long k,float* vals,long long* idx){
    if(k<=0||n<=0) return;
    if(k>n) k=n;
    if(k<=16){                    /* small k: sorted insertion beats heap+malloc */
        float sv[16]; long long si[16];
        long long m=0;
        for(long long i=0;i<n;i++){
            const float v=x[i];
            if(v!=v) continue;
            if(m==k&&!(v>sv[k-1]||(v==sv[k-1]&&i<si[k-1]))) continue;
            long long j=m<k?m:k-1;
            if(m<k) m++;
            while(j>0&&(sv[j-1]<v||(sv[j-1]==v&&si[j-1]>i))){
                sv[j]=sv[j-1]; si[j]=si[j-1]; j--;
            }
            sv[j]=v; si[j]=i;
        }
        while(m<k){ sv[m]=-INFINITY; si[m]=-1; m++; }
        memcpy(vals,sv,sizeof(float)*k);
        memcpy(idx,si,sizeof(long long)*k);
        return;
    }
    float* hv=malloc(sizeof(float)*k);
    long long* hi=malloc(sizeof(long long)*k);
    if(!hv||!hi){ free(hv); free(hi); return; }
    long long m=0;
    for(long long i=0;i<n;i++){
        const float v=x[i];
        if(v!=v) continue;
        if(m<k){
            hv[m]=v; hi[m]=i;
            long long c=m++;
            while(c>0){                        /* sift up (root = worst kept) */
                const long long p=(c-1)/2;
                if(!(hv[c]<hv[p]||(hv[c]==hv[p]&&hi[c]>hi[p]))) break;
                const float tv=hv[c]; hv[c]=hv[p]; hv[p]=tv;
                const long long ti=hi[c]; hi[c]=hi[p]; hi[p]=ti;
                c=p;
            }
        } else if(v>hv[0]||(v==hv[0]&&i<hi[0])){
            hv[0]=v; hi[0]=i;
            _topk_sift(hv,hi,0,k);
        }
    }
    while(m<k){ hv[m]=-INFINITY; hi[m]=-1; m++; }
    for(long long i=1;i<k;i++){                /* sort the k kept, descending */
        const float v=hv[i]; const long long id=hi[i];
        long long j=i-1;
        while(j>=0&&(hv[j]<v||(hv[j]==v&&hi[j]>id))){ hv[j+1]=hv[j]; hi[j+1]=hi[j]; j--; }
        hv[j+1]=v; hi[j+1]=id;
    }
    memcpy(vals,hv,sizeof(float)*k);
    memcpy(idx,hi,sizeof(long long)*k);
    free(hv); free(hi);
}

/* ============== BF16 activations x F32 weights GEMV =====================
   y[i] = sum_j W[i*n+j] * bf16_to_f32(x[j]), x in bfloat16 (u16 bit
   patterns), W float32 row-major m x n. bf16 -> f32 is an exact widening
   (the low 16 mantissa bits are zero), so this is the f32 GEMV up to the
   FMA order - and the one bf16 path that needs no avx512_bf16: load 8 u16,
   zero-extend to u32, shift left 16, reinterpret as f32. */
void spur_gemv_bf16a_f32w(const unsigned short* x,const float* W,float* y,
                         long long m,long long n){
    #pragma omp parallel for schedule(static) if(m>8)
    for(long long i=0;i<m;i++){
        const float* wr=W+i*n;
        __m256 acc=_mm256_setzero_ps();
        long long j=0;
        for(;j+8<=n;j+=8){
            __m128i x16=_mm_loadu_si128((const __m128i*)(const void*)(x+j));
            __m256 xf=_mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(x16),16));
            acc=_mm256_fmadd_ps(_mm256_loadu_ps(wr+j),xf,acc);
        }
        float s=hsum8(acc);
        for(;j<n;j++){                    /* tail: the scalar widening */
            unsigned int bits=((unsigned int)x[j])<<16;
            float xf; memcpy(&xf,&bits,4);
            s+=wr[j]*xf;
        }
        y[i]=s;
    }
}

/* ================= Exact f32 sum (Kulisch accumulator) ==================
   Every f32 is an integer multiple of 2^-149, so it is summed into int64
   buckets holding mantissas in units of 2^(b-149): bucket b = e-1 for a
   normal (e>=1), bucket 0 for subnormals. The double is then built by
   adding the buckets in exactly representable chunks while a two-sum
   residual grid tracks the rounding error exactly (invariant:
   sum of buckets == total + residual). Folding the residual once more
   leaves a second residual: when it is zero, the double IS the exact sum
   (a proof, not an estimate). Unlike xeno's fold (e < 255 silently
   skipped), NaN/Inf are explicit and win over the finite part.
   Return: 0 exact, 1 inexact (not proven / bucket overflow), 2 non-finite. */
#define KSUM_B 254
#define KSUM_EB 2130         /* residual grid: double buckets, unit 2^-149 */
#define KSUM_EOFF 1000       /* index = exponent_field - 926 + KSUM_EOFF */

static int _ksum_err_add(long long* eb,double err){
    unsigned long long bits; memcpy(&bits,&err,8);
    const int te=(int)((bits>>52)&0x7FF);
    unsigned long long tm=bits&((1ULL<<52)-1);
    if(te==2047) return 0;                  /* inf/nan error: not exact */
    if(te==0&&tm==0) return 1;
    if(te==0) return 0;                     /* subnormal double: cannot place */
    tm|=1ULL<<52;
    const int b=te-926+KSUM_EOFF;
    if(b<0||b>=KSUM_EB) return 0;
    const long long v=(bits>>63)?-(long long)tm:(long long)tm;
    long long nv;
    if(__builtin_add_overflow(eb[b],v,&nv)) return 0;
    eb[b]=nv;
    return 1;
}

/* Fold grid g into *total with exact chunks; rounding errors go to res. */
static int _ksum_fold(const long long* g,int nb,int base,double* total,
                      long long* res){
    int ok=1;
    for(int b=0;b<nb;b++){
        long long v=g[b];
        while(v){
            long long chunk=v%(1LL<<52);          /* |chunk| < 2^52: exact */
            if(chunk==0) chunk=(v>0?1LL<<52:-(1LL<<52));  /* multiple of 2^52 */
            v-=chunk;
            const double a=ldexp((double)chunk,(long long)b+base);
            const double s=*total+a;
            const double bb=s-*total;
            const double err=(*total-(s-bb))+(a-bb);   /* Knuth two-sum */
            if(!_ksum_err_add(res,err)) ok=0;
            *total=s;
        }
    }
    return ok;
}

int spur_kulisch_sum_f32(const float* x,long long n,double* out){
    long long bk[KSUM_B];
    for(int i=0;i<KSUM_B;i++) bk[i]=0;
    int nan_seen=0, pos_inf=0, neg_inf=0, overflow=0;
    for(long long i=0;i<n;i++){
        unsigned int bits; memcpy(&bits,&x[i],4);
        const int e=(int)((bits>>23)&0xFF);
        const long long m=(long long)(bits&0x7FFFFF);
        const int neg=(int)(bits>>31);
        if(e==255){ if(m) nan_seen=1; else if(neg) neg_inf=1; else pos_inf=1; continue; }
        long long v=e?m|0x800000:m;             /* 24-bit significand */
        const int b=e?e-1:0;
        if(neg) v=-v;
        long long nv;
        if(__builtin_add_overflow(bk[b],v,&nv)) overflow=1; else bk[b]=nv;
    }
    double total=0.0;
    int ok=!overflow;
    long long* eb1=calloc(KSUM_EB,sizeof(long long));
    long long* eb2=ok?calloc(KSUM_EB,sizeof(long long)):NULL;
    if(!eb1||!eb2) ok=0;
    if(ok){
        ok=_ksum_fold(bk,KSUM_B,-149,&total,eb1)&&ok;
        ok=_ksum_fold(eb1,KSUM_EB,-149-KSUM_EOFF,&total,eb2)&&ok;
        for(int b=0;b<KSUM_EB&&ok;b++) if(eb2[b]) ok=0;   /* not proven */
    }
    int exact=ok&&!nan_seen&&!pos_inf&&!neg_inf;
    free(eb1); free(eb2);
    if(nan_seen||(pos_inf&&neg_inf)) total=NAN;
    else if(pos_inf) total=INFINITY;
    else if(neg_inf) total=-INFINITY;
    *out=total;
    return (nan_seen||pos_inf||neg_inf)?2:(exact?0:1);
}

/* ================= BF16 conversions (AVX2, no avx512_bf16) ===============
   bf16 is the top 16 bits of f32: widening is exact, narrowing rounds to
   nearest even - the same rule as xeno_py.bf16.f32_to_bf16
   ((u + 0x7FFF + ((u >> 16) & 1)) >> 16). */
void spur_bf16_to_f32(const unsigned short* x,float* out,long long n){
    long long i=0;
    for(;i+8<=n;i+=8){
        __m128i v=_mm_loadu_si128((const __m128i*)(const void*)(x+i));
        _mm256_storeu_ps(out+i,_mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(v),16)));
    }
    for(;i<n;i++){ unsigned int b=((unsigned int)x[i])<<16; memcpy(&out[i],&b,4); }
}

void spur_f32_to_bf16(const float* x,unsigned short* out,long long n){
    long long i=0;
    const __m256i one=_mm256_set1_epi32(1), half=_mm256_set1_epi32(0x7FFF);
    for(;i+8<=n;i+=8){
        __m256i u=_mm256_castps_si256(_mm256_loadu_ps(x+i));
        __m256i lsb=_mm256_and_si256(_mm256_srli_epi32(u,16),one);
        __m256i r=_mm256_add_epi32(u,_mm256_add_epi32(half,lsb));
        r=_mm256_srli_epi32(r,16);
        __m128i p=_mm_packus_epi32(_mm256_castsi256_si128(r),
                                  _mm256_extracti128_si256(r,1));
        _mm_storeu_si128((__m128i*)(void*)(out+i),p);
    }
    for(;i<n;i++){
        unsigned int u; memcpy(&u,&x[i],4);
        out[i]=(unsigned short)((u+0x7FFFu+((u>>16)&1u))>>16);
    }
}

/* ============ BF16-activation GEMV backward (f32 grads) ==================
   Forward: y = W bf16(x), W m x n, x bf16 (u16). Given dy:
     dx = W^T dy          (n)
     dW += dy (x) bf16(x)^T  (m x n, accumulated: the caller zeroes it)
   The activation gradient is exact f32; storing dx as bf16 is the caller's
   rounding choice (spur_f32_to_bf16). */
void spur_gemv_bf16a_f32w_backward(const float* dy,const unsigned short* x,
                                  const float* W,float* dx,float* dW,
                                  long long m,long long n){
    for(long long j=0;j<n;j++) dx[j]=0.0f;
    for(long long i=0;i<m;i++){
        const float g=dy[i];
        const float* wr=W+i*n;
        float* dr=dW+i*n;
        __m256 vg=_mm256_set1_ps(g);
        long long j=0;
        for(;j+8<=n;j+=8){
            __m128i x16=_mm_loadu_si128((const __m128i*)(const void*)(x+j));
            __m256 xf=_mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(x16),16));
            _mm256_storeu_ps(dr+j,_mm256_fmadd_ps(vg,xf,_mm256_loadu_ps(dr+j)));
            _mm256_storeu_ps(dx+j,_mm256_fmadd_ps(vg,_mm256_loadu_ps(wr+j),
                                                _mm256_loadu_ps(dx+j)));
        }
        for(;j<n;j++){
            unsigned int bits=((unsigned int)x[j])<<16; float xf; memcpy(&xf,&bits,4);
            dr[j]+=g*xf;
            dx[j]+=g*wr[j];
        }
    }
}

/* ============= exact integer dot: int16 x int8 -> int64 =================
   sum_k a[k]*b[k]. AVX-512 VNNI (_mm512_dpwssd_epi32) accumulates 32
   int16 x int16 products per step into 16 int32 lanes; b is int8 widened
   to int16 so every product is exact. Each lane sums 2 products per step:
   with |a| <= 32767 and |b| <= 127 a lane stays below 2^31 for n <= 8192,
   so longer inputs (and CPUs without VNNI) use the scalar int64 path -
   the result is always exact int64. */
int spur_cpu_vnni(void){
#if defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
#else
    return 0;
#endif
}

#ifdef SPIR_HAS_TARGET_ATTR
__attribute__((target("avx512f,avx512bw,avx512vnni")))
#endif
static long long _dot_i16_i8_vnni(const short* a,const signed char* b,long long n){
    __m512i acc=_mm512_setzero_si512();
    long long i=0;
    for(;i+32<=n;i+=32){
        __m512i va=_mm512_loadu_si512((const void*)(a+i));
        __m256i vb=_mm256_loadu_si256((const __m256i*)(const void*)(b+i));
        acc=_mm512_dpwssd_epi32(acc,va,_mm512_cvtepi8_epi16(vb));
    }
    int lanes[16];
    _mm512_storeu_si512((void*)lanes,acc);
    long long s=0;
    for(int l=0;l<16;l++) s+=lanes[l];
    for(;i<n;i++) s+=(long long)a[i]*(long long)b[i];
    return s;
}

long long spur_dot_i16_i8(const short* a,const signed char* b,long long n){
    if(n<=8192&&spur_cpu_vnni()) return _dot_i16_i8_vnni(a,b,n);
    long long s=0;
    for(long long i=0;i<n;i++) s+=(long long)a[i]*(long long)b[i];
    return s;
}

/* ============= M9: SPUR-KAN (LUT-KAN / Cubic-KAN) vs TEX-KAN baseline =======
   Portable AVX2+FMA gather implementations (scalar fallback when !__AVX2__). */
void spur_kan_lut_f32(
    const float* x,
    const float* lut,
    int n_bins,
    float x_lo,
    float x_hi,
    float* out,
    long long n
){
    if(!x || !lut || !out || n <= 0 || n_bins < 2 || x_hi <= x_lo) return;
    const float scale = (float)(n_bins - 1) / (x_hi - x_lo);
    const float max_u = (float)(n_bins - 2);
    long long i = 0;
#ifdef __AVX2__
    const __m256 v_lo = _mm256_set1_ps(x_lo);
    const __m256 v_sc = _mm256_set1_ps(scale);
    const __m256 v_z  = _mm256_setzero_ps();
    const __m256 v_mx = _mm256_set1_ps(max_u);
    const __m256i v_one = _mm256_set1_epi32(1);
    for(; i + 8 <= n; i += 8){
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 u  = _mm256_mul_ps(_mm256_sub_ps(vx, v_lo), v_sc);
        u = _mm256_min_ps(_mm256_max_ps(u, v_z), v_mx);
        __m256 uf = _mm256_floor_ps(u);
        __m256 t  = _mm256_sub_ps(u, uf);
        __m256i idx0 = _mm256_cvttps_epi32(uf);
        __m256i idx1 = _mm256_add_epi32(idx0, v_one);
        __m256 y0 = _mm256_i32gather_ps(lut, idx0, 4);
        __m256 y1 = _mm256_i32gather_ps(lut, idx1, 4);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(t, _mm256_sub_ps(y1, y0), y0));
    }
#endif
    for(; i < n; i++){
        float u = (x[i] - x_lo) * scale;
        if(u < 0.0f) u = 0.0f;
        if(u > max_u) u = max_u;
        int idx = (int)u;
        float t = u - (float)idx;
        out[i] = lut[idx] + t * (lut[idx + 1] - lut[idx]);
    }
}

void spur_kan_cubic_f32(
    const float* x,
    const float* c0,
    const float* c1,
    const float* c2,
    const float* c3,
    int n_seg,
    float x_lo,
    float x_hi,
    float* out,
    long long n
){
    if(!x || !c0 || !c1 || !c2 || !c3 || !out || n <= 0 || n_seg < 1 || x_hi <= x_lo) return;
    const float scale = (float)n_seg / (x_hi - x_lo);
    const float max_u = (float)n_seg;
    const int max_idx = n_seg - 1;
    long long i = 0;
#ifdef __AVX2__
    const __m256 v_lo = _mm256_set1_ps(x_lo);
    const __m256 v_sc = _mm256_set1_ps(scale);
    const __m256 v_z  = _mm256_setzero_ps();
    const __m256 v_mx = _mm256_set1_ps(max_u);
    const __m256i v_mi = _mm256_set1_epi32(max_idx);
    for(; i + 8 <= n; i += 8){
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 u  = _mm256_mul_ps(_mm256_sub_ps(vx, v_lo), v_sc);
        u = _mm256_min_ps(_mm256_max_ps(u, v_z), v_mx);
        __m256i idx = _mm256_min_epi32(_mm256_cvttps_epi32(u), v_mi);
        __m256 t = _mm256_sub_ps(u, _mm256_cvtepi32_ps(idx));
        __m256 a0 = _mm256_i32gather_ps(c0, idx, 4);
        __m256 a1 = _mm256_i32gather_ps(c1, idx, 4);
        __m256 a2 = _mm256_i32gather_ps(c2, idx, 4);
        __m256 a3 = _mm256_i32gather_ps(c3, idx, 4);
        __m256 r = _mm256_fmadd_ps(a3, t, a2);
        r = _mm256_fmadd_ps(r, t, a1);
        r = _mm256_fmadd_ps(r, t, a0);
        _mm256_storeu_ps(out + i, r);
    }
#endif
    for(; i < n; i++){
        float u = (x[i] - x_lo) * scale;
        if(u < 0.0f) u = 0.0f;
        if(u > max_u) u = max_u;
        int idx = (int)u;
        if(idx > max_idx) idx = max_idx;
        float t = u - (float)idx;
        out[i] = ((c3[idx] * t + c2[idx]) * t + c1[idx]) * t + c0[idx];
    }
}

void spur_kan_tex3d_ref_f32(
    const float* qx,
    const float* qy,
    const float* qz,
    const float* vol,
    int dim,
    float* out,
    long long n
){
    if(!qx || !qy || !qz || !vol || !out || n <= 0 || dim < 2) return;
    const float max_c = (float)(dim - 1) - 1e-6f;
    const int d2 = dim * dim;
    for(long long i = 0; i < n; i++){
        float fx = qx[i] * (float)(dim - 1);
        float fy = qy[i] * (float)(dim - 1);
        float fz = qz[i] * (float)(dim - 1);
        if(fx < 0.0f) fx = 0.0f; else if(fx > max_c) fx = max_c;
        if(fy < 0.0f) fy = 0.0f; else if(fy > max_c) fy = max_c;
        if(fz < 0.0f) fz = 0.0f; else if(fz > max_c) fz = max_c;
        int x0 = (int)fx, y0 = (int)fy, z0 = (int)fz;
        float tx = fx - (float)x0, ty = fy - (float)y0, tz = fz - (float)z0;
        const float* base = vol + z0 * d2 + y0 * dim + x0;
        float c00 = base[0]          + tx * (base[1]          - base[0]);
        float c10 = base[dim]        + tx * (base[dim + 1]    - base[dim]);
        float c01 = base[d2]         + tx * (base[d2 + 1]     - base[d2]);
        float c11 = base[d2 + dim]   + tx * (base[d2 + dim + 1] - base[d2 + dim]);
        float c0 = c00 + ty * (c10 - c00);
        float c1 = c01 + ty * (c11 - c01);
        out[i] = c0 + tz * (c1 - c0);
    }
}
