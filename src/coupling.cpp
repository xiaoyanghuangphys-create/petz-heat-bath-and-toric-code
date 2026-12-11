// Shared-clock coupling of two exactly diagonal buffered evolutions.
// Input states differ only in their X-error distribution. Z histories coincide.
#include "buffer_oracle.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

static double uniform01(std::mt19937_64& rng) {
    return double(rng() >> 11) * 0x1p-53;
}

static void pack(const std::vector<uint8_t>& bits, uint8_t* bytes) {
    std::memset(bytes, 0, (bits.size()+7)/8);
    for (size_t e=0; e<bits.size(); ++e)
        bytes[e/8] |= bits[e] << (e%8);
}

struct CoupledSpecies {
    const BufferPlan& plan;
    std::vector<uint8_t> ref, forced;
    std::vector<uint64_t> delta;
    bool alive;

    CoupledSpecies(const BufferPlan& p,const uint8_t* init,int N,int e,
                   const uint64_t* cols,int words,bool distinct)
        : plan(p),ref(init,init+N),forced(ref),delta(words,0),alive(distinct) {
        if (alive) {
            forced[e]^=1;
            std::copy_n(cols+e*words,words,delta.begin());
        }
    }

    void revise(int e,const uint64_t* col,double uniform) {
        const uint8_t a=ref[e];
        const double pa=plan.keep(e,ref.data());
        ref[e]=uniform<(a ? pa : 1-pa);
        if (!alive) return;
        // Both labels on the same erasure orbit can draw an identical output.
        if (std::equal(delta.begin(),delta.end(),col)) {
            alive=false;
            return;
        }
        // Couple the two physical replacement bits with a common uniform.
        const uint8_t b=forced[e];
        const double pb=plan.keep(e,forced.data());
        forced[e]=uniform<(b ? pb : 1-pb);
        if ((ref[e]^a)!=(forced[e]^b))
            for (size_t j=0;j<delta.size();++j) delta[j]^=col[j];
    }
};

extern "C" void coupled_paths(
    const BufferPlan* x_plan, const BufferPlan* z_plan, int n, int N,
    const uint8_t* initial_x, const uint8_t* initial_z, const uint8_t* initial_diff,
    int core, const uint64_t* label_cols, int words, const uint64_t* seeds,
    const double* times, int nt, uint8_t* x_ref, uint8_t* x_flip, uint8_t* z_ref,
    uint8_t* survival) {
    const size_t bytes=(N+7)/8;
    std::uniform_int_distribution<int> choose_edge(0,N-1);
    for (int i=0; i<n; ++i) {
        std::mt19937_64 rng(seeds[i]);
        CoupledSpecies x(*x_plan,initial_x+size_t(i)*N,N,core,label_cols,words,initial_diff[i]);
        std::vector<uint8_t> z(initial_z+size_t(i)*N,initial_z+size_t(i+1)*N);
        for (int j=0; j<nt; ++j) {
            const double dt=times[j]-(j ? times[j-1] : 0.);
            const int count=dt>0 ? std::poisson_distribution<int>(dt*N)(rng) : 0;
            for (int k=0; k<count; ++k) {
                const int e=choose_edge(rng);
                x.revise(e,label_cols+e*words,uniform01(rng));
                const double kz=z_plan->keep(e,z.data());
                z[e] ^= uniform01(rng) >= kz;
            }
            const size_t out=size_t(i)*nt+j;
            survival[out]=x.alive;
            pack(x.ref,x_ref+out*bytes);
            pack(x.alive ? x.forced : x.ref,x_flip+out*bytes);
            pack(z,z_ref+out*bytes);
        }
    }
}

extern "C" void coupled_y(
    const BufferPlan* xp,const BufferPlan* zp,int n,int N,
    const uint8_t* initial_x,const uint8_t* initial_z,const uint8_t* diff,
    int core,const uint64_t* xcols,const uint64_t* zcols,int words,
    const uint64_t* seeds,const double* times,int nt,uint8_t* out) {
    std::uniform_int_distribution<int> choose_edge(0,N-1);
    for (int i=0;i<n;++i) {
        std::mt19937_64 rng(seeds[i]);
        CoupledSpecies x(*xp,initial_x+size_t(i)*N,N,core,xcols,words,diff[i]);
        CoupledSpecies z(*zp,initial_z+size_t(i)*N,N,core,zcols,words,diff[i]);
        for (int j=0;j<nt;++j) {
            const double dt=times[j]-(j?times[j-1]:0.);
            const int count=dt>0 ? std::poisson_distribution<int>(dt*N)(rng) : 0;
            for (int k=0;k<count && (x.alive||z.alive);++k) {
                const int e=choose_edge(rng);
                if (x.alive) x.revise(e,xcols+e*words,uniform01(rng));
                if (z.alive) z.revise(e,zcols+e*words,uniform01(rng));
            }
            out[size_t(i)*nt+j]=uint8_t(x.alive)+2*uint8_t(z.alive);
        }
    }
}
