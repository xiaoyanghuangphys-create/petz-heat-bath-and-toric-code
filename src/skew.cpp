// Signed Pfaffian by paired elimination on a skew matrix, in a folded row order.
// Build with c++ -O3 -std=c++11 -shared -fPIC src/skew.cpp -o <library>
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int torus_pf(int L, const double* weights, int tx, int ty, double* logabs) {
    int n = 4*L*L;
    std::vector<double> mat(size_t(n)*n, 0);
    auto leg = [L](int y,int x,int d) {
        // Moving one lattice row changes the folded index by at most two.
        int row = y == 0 ? 0 : std::min(2*y-1, 2*(L-y));
        return 4*(L*row+x)+d;
    };
    auto put = [&](int i,int j,double v) {mat[size_t(i)*n+j]+=v; mat[size_t(j)*n+i]-=v;};
    for(int y=0;y<L;y++) for(int x=0;x<L;x++) {
        int e=2*(L*y+x);
        for(int a=0;a<4;a++) for(int b=a+1;b<4;b++) put(leg(y,x,a),leg(y,x,b),1);
        put(leg(y,x,1),leg(y,(x+1)%L,3),(x==L-1 && tx ? -1 : 1)*weights[e]);
        put(leg(y,x,2),leg((y+1)%L,x,0),(y==L-1 && ty ? 1 : -1)*weights[e+1]);
    }
    std::vector<int> live(n+1), neighbors(n);
    for(int i=0;i<=n;i++) live[i]=i+1;
    std::vector<double> col_i(n),col_j(n);
    int sign=1;
    double logpf=0;
    for(int i=0;i<n;i=live[i]){
        const double* ri=&mat[size_t(i)*n];
        int j=live[i], before=i, pivot_parity=0, parity=0;
        for(int prev=i,k=live[i];k<n;prev=k,k=live[k],parity^=1) {
            if (std::abs(ri[k])>std::abs(ri[j])) {j=k;before=prev;pivot_parity=parity;}
        }
        double p=ri[j];
        if(p==0) {*logabs=-INFINITY;return 0;}
        logpf+=std::log(std::abs(p));
        if ((p<0) != bool(pivot_parity)) sign=-sign;
        live[before]=live[j];
        const double* rj=&mat[size_t(j)*n];
        int count=0;
        for(int k=live[i];k<n;k=live[k]) if(ri[k]!=0 || rj[k]!=0){
            neighbors[count]=k;col_i[count]=ri[k];col_j[count]=rj[k];count++;
        }
        for(int a=0;a<count;a++){
            int k=neighbors[a];
            double* rk=&mat[size_t(k)*n];
            double alpha=col_i[a]/p,beta=col_j[a]/p;
            for(int b=a+1;b<count;b++){
                int l=neighbors[b];
                rk[l]+=beta*col_i[b]-alpha*col_j[b];
                mat[size_t(l)*n+k]=-rk[l];
            }
        }
    }
    *logabs=logpf;
    return sign;
}
