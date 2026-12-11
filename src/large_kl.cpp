// Signed Pfaffian by paired, row-pivoted Schur elimination, overwriting the upper triangle.
#include <algorithm>
#include <cmath>

extern "C" int small_pfaffian(int n, double *a, double *logabs) {
    int sign=1;
    *logabs=0;
    for(int i=0; i<n; i+=2) {
        int j=i+1;
        for(int k=j+1; k<n; k++)
            if(std::abs(a[i*n+k])>std::abs(a[i*n+j])) j=k;
        if(j!=i+1) {
            for(int k=i;k<i+1;k++) std::swap(a[k*n+j],a[k*n+i+1]);
            for(int k=i+2;k<j;k++) {
                std::swap(a[(i+1)*n+k],a[k*n+j]);
                a[(i+1)*n+k]*=-1.; a[k*n+j]*=-1.;
            }
            a[(i+1)*n+j]*=-1.;
            for(int k=j+1;k<n;k++) std::swap(a[(i+1)*n+k],a[j*n+k]);
            sign=-sign;
        }
        const double p=a[i*n+i+1];
        if(!p) return 0;
        *logabs+=std::log(std::abs(p));
        if(p<0) sign=-sign;
        for(int k=i+2;k<n;k++) {
            const double x=a[i*n+k]/p, y=a[(i+1)*n+k]/p;
            for(int l=k+1;l<n;l++)
                a[k*n+l]+=y*a[i*n+l]-x*a[(i+1)*n+l];
        }
    }
    return sign;
}

#include <cstdint>
#include <vector>

// Evaluate the posterior core keep probabilities for one whole physical field.
// Panel endpoints are ordered (u1,v1,u2,v2,...) in the clean inverse panel.
extern "C" int panel_field(int n, int patch, int core, double w, const double *green,
                           const double *inv_delta, const int *indices, const uint8_t *rep,
                           const int *queries, double *keep) {
    const int stride=2*patch;
    static thread_local std::vector<int> ends;
    static thread_local std::vector<double> matrix;
    for(int e=0;e<n;e++) {
        const int *row=indices+(size_t)queries[e]*patch;
        ends.clear();
        for(int k=0;k<patch;k++) if(k!=core && rep[row[k]]) {
            ends.push_back(2*k);
            ends.push_back(2*k+1);
        }
        // The same marked representative with its core set to zero or one.
        double log_no=0, log_yes=0;
        int sign_no=1, sign_yes=1;
        const int saved=ends.size();
        ends.push_back(2*core);
        ends.push_back(2*core+1);
        for(int h=0;h<2;h++) {
            const int m=saved+2*h;
            matrix.resize(m*m);
            for(int j=0;j<m;j++) {
                const double *g=green+size_t(ends[j])*stride;
                for(int k=j+1;k<m;k++) matrix[j*m+k]=g[ends[k]];
                if(!(j%2)) matrix[j*m+j+1]-=inv_delta[ends[j]/2];
            }
            int sign=small_pfaffian(m,matrix.data(),h?&log_yes:&log_no);
            if(h) sign_yes=sign;
            else sign_no=sign;
        }
        // Delta mass for adding physical bit core, including inverse-J block.
        if(sign_no*sign_yes*(inv_delta[core]>0?-1:1)<=0) return 1;
        const double log_ratio=std::log(w/std::abs(inv_delta[core]))+log_yes-log_no;
        const double ratio=std::exp(rep[row[core]] ? -log_ratio : log_ratio);
        keep[e]=1./(1.+ratio);
    }
    return 0;
}

struct PanelAxis {
    int patch;
    int core;
    const double *green;
    const double *inv_delta;
    const int *rows;
};
struct FieldPlan {
    double w;
    PanelAxis axes[2];
};

extern "C" double field_keep(const void *vp, int edge, const uint8_t *rep) {
    const FieldPlan *plan=static_cast<const FieldPlan*>(vp);
    const PanelAxis &axis=plan->axes[edge%2];
    int cell=edge/2;
    double keep=0;
    if(panel_field(1,axis.patch,axis.core,plan->w,axis.green,axis.inv_delta,axis.rows,rep,&cell,&keep))
        return std::nan("");
    return keep;
}
