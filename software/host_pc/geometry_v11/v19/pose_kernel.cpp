// One synchronous Differential.step call, no global buffers.
#include <algorithm>
#include <cmath>
#include <limits>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef _WIN32
#define TRIAL extern "C" __declspec(dllexport)
#else
#define TRIAL extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int limit = 8192;
constexpr int pose[5] = {0,1,3,4,5};
constexpr int metric[4] = {2,6,7,8};

// Both APIs require a finite prior, full-rank observed pose and a stable
// regularized solution. The metric API also requires all nine independent
// directions before applying the prior. Never use the preview as a box.
template<int N>
bool factor(const double (&a)[N][N], double (&l)[N][N]) {
    double scale = 0;
    for (int i=0; i<N; ++i) scale = std::max(scale,a[i][i]);
    if (!(scale>0 && std::isfinite(scale))) return false;
    for (int i=0; i<N; ++i) {
        for (int j=0; j<=i; ++j) {
            double v = a[i][j];
            for (int k=0; k<j; ++k) v -= l[i][k]*l[j][k];
            if (i==j) {
                if (!(v>1.e-12*scale && std::isfinite(v))) return false;
                l[i][j] = std::sqrt(v);
            } else {
                l[i][j] = v/l[j][j];
            }
        }
    }
    return true;
}

template<int N>
bool solve(double (&a)[N][N], const double (&rhs)[N], const double (&reg)[N][N],
           double (&x)[N], bool check_observations) {
    double l[N][N];
    if (check_observations && !factor(a,l)) return false;
    for (int i=0; i<N; ++i)
        for (int j=0; j<=i; ++j)
            a[i][j] += reg[i][j];
    if (!factor(a,l)) return false;
    for (int i=0; i<N; ++i) {
        double v = -rhs[i];
        for (int j=0; j<i; ++j) v -= l[i][j]*x[j];
        x[i] = v/l[i][i];
    }
    for (int i=N-1; i>=0; --i) {
        double v = x[i];
        for (int j=i+1; j<N; ++j) v -= l[j][i]*x[j];
        x[i] = v/l[i][i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

#ifdef __AVX2__
using Vec = __m256d;
inline double total(Vec value) {
    const __m128d half = _mm_add_pd(_mm256_castpd256_pd128(value),_mm256_extractf128_pd(value,1));
    return _mm_cvtsd_f64(_mm_add_sd(half,_mm_unpackhi_pd(half,half)));
}
#endif

// Every iteration uses the original residual on the right hand side. Only
// the robust weights depend on the preceding solution of this same exposure.
template<int N>
bool fit(int n, const double* const (&jac)[N], const double* e, const double* weight,
         const double* soft, const double (&reg)[N][N], double (&x)[N],
         bool require_observed=true) {
    for (int iteration=0; iteration<3; ++iteration) {
        double a[N][N]={}, rhs[N]={};
        int i=0;
#ifdef __AVX2__
        Vec gram[N][N]={}, cross[N]={};
        const Vec one=_mm256_set1_pd(1.);
        Vec valid=_mm256_cmp_pd(one,one,_CMP_EQ_OQ);
        for (; i+4<=n; i+=4) {
            Vec rows[N];
            const Vec base=_mm256_loadu_pd(e+i);
            Vec r=base;
            for (int k=0; k<N; ++k) {
                rows[k]=_mm256_loadu_pd(jac[k]+i);
                if (iteration) r=_mm256_add_pd(r,_mm256_mul_pd(rows[k],_mm256_set1_pd(x[k])));
            }
            const Vec q=_mm256_div_pd(r,_mm256_loadu_pd(soft+i));
            const Vec h=_mm256_sqrt_pd(_mm256_add_pd(one,_mm256_mul_pd(q,q)));
            valid=_mm256_and_pd(valid,_mm256_cmp_pd(h,_mm256_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ));
            const Vec w=_mm256_div_pd(_mm256_loadu_pd(weight+i),h);
            for (int k=0; k<N; ++k) {
                const Vec weighted=_mm256_mul_pd(w,rows[k]);
                cross[k]=_mm256_add_pd(cross[k],_mm256_mul_pd(weighted,base));
                for (int j=0; j<=k; ++j)
                    gram[k][j]=_mm256_add_pd(gram[k][j],_mm256_mul_pd(weighted,rows[j]));
            }
        }
        if (_mm256_movemask_pd(valid)!=15) return false;
        for (int k=0; k<N; ++k) {
            rhs[k]=total(cross[k]);
            for (int j=0; j<=k; ++j) a[k][j]=total(gram[k][j]);
        }
#endif
        for (; i<n; ++i) {
            double r=e[i];
            if (iteration)
                for (int k=0; k<N; ++k) r+=jac[k][i]*x[k];
            const double q=r/soft[i], h=std::sqrt(1.+q*q);
            if (!std::isfinite(h)) return false;
            const double w=weight[i]/h;
            for (int k=0; k<N; ++k) {
                const double weighted=w*jac[k][i];
                rhs[k]+=weighted*e[i];
                for (int j=0; j<=k; ++j) a[k][j]+=weighted*jac[j][i];
            }
        }
        if (!solve(a,rhs,reg,x,require_observed && iteration==0)) return false;
    }
    return true;
}
}

// jac is nine consecutive columns of n doubles. The Python caller checks
// shape, dtype and alignment before handing over any pointer.
template<bool metric_output>
static int trial(int n, const double* jac, const double* e, const double* weight,
                     const double* calibration, const double* soft, const double* regularizer,
                     double* out) noexcept {
    if (n<9 || n>limit || !jac || !e || !weight || !calibration || !soft || !regularizer || !out)
        return 1;
    double prior[9][9], orientation[5][5], tmp[9][9];
    const double* all[9];
    const double* rotation[5];
    for (int k=0;k<9;++k) {
        all[k]=jac+k*n;
        for (int j=0;j<9;++j) {
            const double value=regularizer[9*k+j];
            if (!std::isfinite(value) || value!=regularizer[9*j+k]) return 2;
            prior[k][j]=value;
        }
    }
    if (!factor(prior,tmp)) return 2;
    for (int k=0;k<5;++k) {
        rotation[k]=all[pose[k]];
        for (int j=0;j<5;++j) orientation[k][j]=prior[pose[k]][pose[j]];
    }
    double residual[limit];
    int support=0;
    for (int i=0;i<n;++i) {
        if (!std::isfinite(e[i]) || !std::isfinite(calibration[i]) ||
            !std::isfinite(weight[i]) || weight[i]<0 ||
            !std::isfinite(soft[i]) || !(soft[i]>0)) return 3;
        support+=weight[i]>0;
        residual[i]=e[i]-calibration[i];
    }
    if (support<9) return 4;
    double x[9]={}, p[5]={};
    // An open fold can lack one extent. Follow the reference solver's
    // regularized initial estimate on the preview entry point only.
    if (!fit(n,all,residual,weight,soft,prior,x,metric_output)) return 5;
    for (int i=0;i<n;++i) {
        double v=e[i];
        for (int id:metric) v+=all[id][i]*x[id];
        residual[i]=v;
    }
    if (!fit(n,rotation,residual,weight,soft,orientation,p)) return 6;
    for (int k=0;k<5;++k) x[pose[k]]=p[k];
    std::copy_n(x,9,out);
    return 0;
}

TRIAL int pose_trial(int n, const double* jac, const double* e, const double* weight,
                     const double* calibration, const double* soft, const double* regularizer,
                     double* out) noexcept {
    return trial<true>(n,jac,e,weight,calibration,soft,regularizer,out);
}

TRIAL int open_face_trial(int n, const double* jac, const double* e, const double* weight,
                          const double* calibration, const double* soft, const double* regularizer,
                          double* out) noexcept {
    return trial<false>(n,jac,e,weight,calibration,soft,regularizer,out);
}
