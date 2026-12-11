// Two edge weights from one elimination. Reserve both endpoints of the selected
// bond until the final 2x2 Schur complement; the remaining pivot is affine in w.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int paired_pf(int L,const double* w,int tx,int core,double* signed_logs) {
    const int n=4*L*L;
    auto vertex=[L](int y,int x,int d) {
        const int row=y==0 ? 0 : std::min(2*y-1,2*(L-y));
        return 4*(row*L+x)+d;
    };
    const int y0=core/(2*L), x0=core/2%L, d0=core%2;
    int a=vertex(y0,x0,d0?2:1);
    int b=d0?vertex((y0+1)%L,x0,0):vertex(y0,(x0+1)%L,3);
    int left=std::min(a,b),right=std::max(a,b);
    auto index=[left,right,n](int i){
        if(i==left) return n-2;
        if(i==right) return n-1;
        return i-(i>left)-(i>right);
    };
    int sign=(left+right+1)%2 ? -1:1;
    std::vector<double> mat(size_t(n)*n);
    std::vector<int> last(n,0);
    auto add=[&](int i,int j,double val) {
        i=index(i);j=index(j);
        if(i>j){std::swap(i,j);val=-val;}
        mat[size_t(i)*n+j]+=val;
        if(j<n-2) last[i]=std::max(last[i],j);
    };
    double core_sign=0;
    for(int y=0;y<L;y++) for(int x=0;x<L;x++) {
        const int e=2*(y*L+x);
        for(int d=0;d<4;d++) for(int f=d+1;f<4;f++) add(vertex(y,x,d),vertex(y,x,f),1.);
        const double sx=(tx && x==L-1)?-1.:1.;
        const double sy=(y==L-1)?1.:-1.; // spin structure (tx,1)
        if(e!=core) add(vertex(y,x,1),vertex(y,(x+1)%L,3),sx*w[e]);
        else core_sign=(a<b?sx:-sx);
        if(e+1!=core) add(vertex(y,x,2),vertex((y+1)%L,x,0),sy*w[e+1]);
        else core_sign=(a<b?sy:-sy);
    }
    std::vector<int> live(n+1), neighbors(n);
    std::vector<double> vi(n),vj(n);
    for(int i=0;i<n;i++) live[i]=i+1;
    double total_log=0;
    for(int i=0;i<n-2;i=live[i]){
        double* ri=&mat[size_t(i)*n];
        int j=live[i], before=i, parity=0,pivot_parity=0;
        for(int prev=i,k=live[i];k<=last[i];prev=k,k=live[k],parity^=1) {
            if(std::abs(ri[k])>std::abs(ri[j])){j=k;before=prev;pivot_parity=parity;}
        }
        if(j>=n-2 || std::abs(ri[j])<1e-12) return 1; // unrestricted-pivot fallback
        double p=ri[j]; total_log+=std::log(std::abs(p));
        if((p<0)!=bool(pivot_parity)) sign=-sign;
        live[before]=live[j];
        double* rj=&mat[size_t(j)*n];
        int count=0;
        auto collect=[&](int k){
            const double v=k<j ? -mat[size_t(k)*n+j] : rj[k];
            if(ri[k]!=0. || v!=0.) {neighbors[count]=k;vi[count]=ri[k];vj[count]=v;count++;}
        };
        const int limit=std::max(last[i],last[j]);
        for(int k=live[i];k<=limit;k=live[k]) collect(k);
        int newlast=count ? neighbors[count-1]:0;
        collect(n-2);collect(n-1);
        for(int u=0;u<count;u++){
            int k=neighbors[u];double* rk=&mat[size_t(k)*n];
            double alpha=vi[u]/p,beta=vj[u]/p;
            last[k]=std::max(last[k],newlast);
            for(int v=u+1;v<count;v++) rk[neighbors[v]]+=beta*vi[v]-alpha*vj[v];
        }
    }
    const double intercept=mat[size_t(n-2)*n+n-1];
    for(int i=0;i<2;i++){
        const double p=intercept+core_sign*(i ? 1/w[core]:w[core]);
        signed_logs[2*i]=p==0?0:(p<0?-sign:sign);
        signed_logs[2*i+1]=total_log+std::log(std::abs(p));
    }
    return 0;
}
