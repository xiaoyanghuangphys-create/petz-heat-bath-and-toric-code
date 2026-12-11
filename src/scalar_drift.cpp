#include "buffer_oracle.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

extern "C" int torus_pf(int,const double*,int,int,double*);
extern "C" int precise_probability(int,int,double,const uint8_t*,double*);

static double loglabel(int L,double p,const uint8_t* bits,bool species_z) {
    const int n=2*L*L;
    std::vector<double> weight(n);
    int flips=0;
    for(int y=0;y<L;y++) for(int x=0;x<L;x++) for(int d=0;d<2;d++) {
        const int k=2*(L*y+x)+d;
        const int phys=species_z?k: (d ? 2*(L*((y+1)%L)+x) : 2*(L*y+(x+1)%L)+1);
        weight[k]=bits[phys]?(1-p)/p:p/(1-p);
        flips+=bits[phys];
    }
    double a,b;
    int sa=torus_pf(L,weight.data(),0,1,&a);
    int sb=torus_pf(L,weight.data(),1,1,&b);
    double scale=std::max(a,b);
    double x=sa*std::exp(a-scale), z=sb*std::exp(b-scale);
    if(std::isfinite(scale) && x+z>1.e-9*(std::abs(x)+std::abs(z))) {
        return flips*std::log(p)+(n-flips)*std::log1p(-p)+scale+std::log((x+z)/2);
    }
    double value;
    return precise_probability(L,species_z,p,bits,&value)==0?value:NAN;
}

static double weightsum(int L, double p, const std::vector<uint8_t>& phys){
    return loglabel(L,p,phys.data(),false)+loglabel(L,p,phys.data()+2*L*L,true);
}

static double walk(const BufferPlan* x,const BufferPlan* z, int N, double t,
                   std::vector<uint8_t>& phys,std::mt19937_64& rng){
    std::uniform_real_distribution<double> U;
    std::uniform_int_distribution<int> edge(0,N-1);
    std::poisson_distribution<int> count(N*t);
    const int m=count(rng);
    double sum=0;
    for(int j=0;j<m;j++) {
        const int e=edge(rng);
        const double xstay=x->keep(e,phys.data());
        if(U(rng)>xstay) {
            sum+=std::log(xstay/(1.-xstay));
            phys[e]^=1;
        }
        const double zstay=z->keep(e,phys.data()+N);
        if(U(rng)>zstay) {
            sum+=std::log(zstay/(1.-zstay));
            phys[N+e]^=1;
        }
    }
    return sum;
}

extern "C" int drift_logs(const BufferPlan* x,const BufferPlan* z,int L,double p,double t,
                          int k,uint64_t seed,double* logs){
    std::mt19937_64 rng(seed);
    const bool planted=(rng()&1)!=0;
    const int N=2*L*L;
    std::vector<uint8_t> endpoint(2*N);
    std::bernoulli_distribution fault(p);
    for(auto& b:endpoint)b=fault(rng);
    double initial=0.,forward=0.;
    if(planted){
        initial=weightsum(L,p,endpoint);
        forward=walk(x,z,N,t,endpoint,rng);
    }
    const double end=weightsum(L,p,endpoint);
    if(!std::isfinite(end)) return -1;
    for(int j=0;j<k;j++){
        if(j==0 && planted)logs[j]=initial-end-forward;
        else {
            std::vector<uint8_t> path=endpoint;
            const double ratio=walk(x,z,N,t,path,rng);
            logs[j]=weightsum(L,p,path)-end+ratio;
        }
        if(!std::isfinite(logs[j])) return -1;
    }
    return 0;
}
