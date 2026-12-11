// Transport a two-dimensional Y_0 orbit through ordinary buffered Petz events.
// Backward proposal: choose one endpoint for the whole history, then use its heat baths.
// Forward planting: follow the sampled diagonal endpoint of the true state.
#include "buffer_oracle.h"
#include <cmath>
#include <random>
#include <vector>

extern "C" void trace_walk(const BufferPlan* bx,const BufferPlan* bz,int n,int count,
                           double t,uint64_t seed,int forward,double anchor_probability,uint8_t* xs,uint8_t* zs,
                           double* stats){
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.,1.);
    std::uniform_int_distribution<int> edge(0,n-1);
    std::poisson_distribution<int> jumps(n*t);
    // Core parity change in the canonical coordinates of each buffered patch.
    std::vector<uint64_t> hx(n),hz(n);
    std::vector<uint8_t> core(n,0);
    core[0]=1;
    for(int e=0;e<n;e++){hx[e]=bx->key(e,core.data());hz[e]=bz->key(e,core.data());}
    for(int b=0;b<count;b++){
        uint8_t* x=xs+size_t(b)*n;uint8_t* z=zs+size_t(b)*n;
        double g=0,h=0,log_reverse_ratio=0;int phase=1;
        const bool second=!forward && uniform(rng)>anchor_probability;
        const int num=jumps(rng);
        for(int j=0;j<num;j++){
            const int e=edge(rng);
            const uint64_t kx=bx->key(e,x),kz=bz->key(e,z);
            double ax=bx->keep_key(e,kx),az=bz->keep_key(e,kz);
            double cx=hx[e]?bx->keep_key(e,kx^hx[e]):ax;
            double cz=hz[e]?bz->keep_key(e,kz^hz[e]):az;
            const bool xx=uniform(rng)>(second?cx:ax);
            const bool zz=uniform(rng)>(second?cz:az);
            const double start0=ax*az,start1=cx*cz;
            const double dest0=(xx?1-ax:ax)*(zz?1-az:az);
            const double dest1=(xx?1-cx:cx)*(zz?1-cz:cz);
            const double rev0=forward?start0:dest0,rev1=forward?start1:dest1;
            g+=std::log((forward?dest0:start0)/rev0);
            h+=std::log((forward?dest1:start1)/rev1);
            log_reverse_ratio+=std::log(rev1/rev0);
            if(e==0 && (xx!=zz)) phase=-phase;
            x[e]^=xx; z[e]^=zz;
        }
        stats[b*4]=g;stats[b*4+1]=h;stats[b*4+2]=phase;stats[b*4+3]=log_reverse_ratio;
    }
}

// A single-endpoint path for the diagonal component of the rotated state.
extern "C" void diagonal_walk(const BufferPlan* bx,const BufferPlan* bz,int n,int count,double t,
                              uint64_t seed,uint8_t* xs,uint8_t* zs,double* work){
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.,1.);
    std::uniform_int_distribution<int> edge(0,n-1);
    std::poisson_distribution<int> jumps(n*t);
    for(int i=0;i<count;i++){
        uint8_t* x=xs+size_t(i)*n;uint8_t* z=zs+size_t(i)*n;
        double ratio=0;
        int num=jumps(rng);
        for(int j=0;j<num;j++){
            int e=edge(rng);
            double a=bx->keep(e,x),b=bz->keep(e,z);
            if(u(rng)>a){x[e]^=1;ratio+=std::log(a/(1-a));}
            if(u(rng)>b){z[e]^=1;ratio+=std::log(b/(1-b));}
        }
        work[i]=ratio;
    }
}
