// Marked, rate-one buffered edge updates. Only the two species of a target input evolve.
#include "buffer_oracle.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using Keep = double (*)(const void*, int, const uint8_t*);

extern "C" double short_patch_keep(const void* plan, int edge, const uint8_t* rep) {
    return static_cast<const BufferPlan*>(plan)->keep(edge, rep);
}

static int run_walk(Keep keep, const void* xp, const void* zp, int L,
                                   const double* times, int nt, uint64_t seed, uint8_t* initial,
                                   uint8_t* snapshots, double* log_forward_reverse,
                                   const uint8_t* affected, int core, double* prefix_loss,
                                   const void* target_x=nullptr, const void* target_z=nullptr,
                                   int prefix_mode=0) {
    const int n=2*L*L;
    std::vector<uint8_t> state(initial,initial+2*n);
    // Stabilizers act trivially on the full raw label, including both observed
    // parities. Shorten each representative so sparse conditional queries stay cheap.
    using Quad = std::array<int,4>;
    std::vector<Quad> loops[2];
    std::vector<std::vector<int>> incident[2];
    auto bond=[L](int x,int y,int d){return 2*((y+L)%L*L+(x+L)%L)+d;};
    for(int sp=0;sp<2;sp++) {
        incident[sp].resize(n);
        for(int y=0;y<L;y++) for(int x=0;x<L;x++) {
            Quad loop=sp ? Quad{bond(x,y,0),bond(x,y,1),bond(x,y+1,0),bond(x+1,y,1)}
                         : Quad{bond(x,y,0),bond(x,y,1),bond(x-1,y,0),bond(x,y-1,1)};
            for(int f:loop) incident[sp][f].push_back(y*L+x);
            loops[sp].push_back(loop);
        }
    }
    std::vector<int> stack;
    auto simplify=[&](int sp,int e,uint8_t* bits) {
        stack=incident[sp][e];
        while(!stack.empty()) {
            const Quad& loop=loops[sp][stack.back()];stack.pop_back();
            int weight=0;
            for(int f:loop) weight+=bits[f];
            if(weight>=3) for(int f:loop) {
                bits[f]^=1;
                if(bits[f]) stack.insert(stack.end(),incident[sp][f].begin(),incident[sp][f].end());
            }
        }
    };
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> edge(0,n-1);
    std::uniform_real_distribution<double> u;
    double logratio=0;
    double prefix_log_weight=0;
    bool hit_core=false;
    for (int j=0;j<nt;j++) {
        const double dt=times[j]-(j?times[j-1]:0.);
        const int count=dt>0 ? std::poisson_distribution<int>(n*dt)(rng) : 0;
        for (int i=0;i<count;i++) {
            const int e=edge(rng);
            if (e==core) {
                hit_core=true;
                if (prefix_mode==2) prefix_log_weight=0.;
            }
            for (int sp=0;sp<2;sp++) {
                uint8_t* rep=state.data()+sp*n;
                const double stay=keep(sp?zp:xp,e,rep);
                if (!(stay>0 && stay<1)) return 1;
                const bool flipped=u(rng)>stay;
                if(target_x) {
                    // For a reverse proposal at radius R, the target forward
                    // probability of returning to the current state is its r-keep.
                    const double target_stay=keep(sp?target_z:target_x,e,rep);
                    if(!(target_stay>0 && target_stay<1)) return 1;
                    logratio+=std::log(stay/target_stay);
                }
                const bool reverse_suffix=prefix_mode==2 && hit_core && e!=core;
                if (prefix_loss && affected[e] && (reverse_suffix || (prefix_mode!=2 && !hit_core))) {
                    // Before the first core clock, translate both species by Y_core.
                    // The marked transition at the core itself has equal output weights.
                    rep[core]^=1;
                    const double shifted=keep(sp?zp:xp,e,rep);
                    rep[core]^=1;
                    if (!(shifted>0 && shifted<1)) return 1;
                    prefix_log_weight += flipped && !reverse_suffix ? std::log1p(-shifted)-std::log1p(-stay)
                                                 : std::log(shifted)-std::log(stay);
                }
                if (flipped) {
                    rep[e]^=1;
                    if(rep[e]) simplify(sp,e,rep);
                    // The reverse flip returns to the original member of the same orbit.
                    logratio+=std::log1p(-stay)-std::log(stay);
                }
            }
        }
        std::copy(state.begin(),state.end(),snapshots+size_t(j)*2*n);
        log_forward_reverse[j]=logratio;
        if (prefix_loss) {
            if (prefix_mode)
                prefix_loss[j]=hit_core ? prefix_log_weight : -INFINITY;
            else
                prefix_loss[j]=(hit_core && prefix_log_weight<0) ? -std::expm1(prefix_log_weight) : 0.;
        }
    }
    return 0;
}

extern "C" int ll_stationary_walk(Keep keep, const void* xp, const void* zp, int L,
                                  const double* times, int nt, uint64_t seed, uint8_t* initial,
                                  uint8_t* snapshots, double* log_forward_reverse) {
    return run_walk(keep,xp,zp,L,times,nt,seed,initial,snapshots,log_forward_reverse,
                    nullptr,-1,nullptr);
}

extern "C" int ll_stationary_prefix(Keep keep, const void* xp, const void* zp, int L,
                                   const double* times, int nt, uint64_t seed, uint8_t* initial,
                                   uint8_t* snapshots, double* log_forward_reverse,
                                   const uint8_t* affected, int core, double* prefix_loss) {
    return run_walk(keep,xp,zp,L,times,nt,seed,initial,snapshots,log_forward_reverse,
                    affected,core,prefix_loss);
}

extern "C" int ll_stationary_logprefix(Keep keep, const void* xp, const void* zp, int L,
                                   const double* times, int nt, uint64_t seed, uint8_t* initial,
                                   uint8_t* snapshots, double* log_forward_reverse,
                                   const uint8_t* affected, int core, double* logprefix, int reverse) {
    return run_walk(keep,xp,zp,L,times,nt,seed,initial,snapshots,log_forward_reverse,
                    affected,core,logprefix,nullptr,nullptr,reverse ? 2 : 1);
}

// Return log(proposal history density / target history density in reverse order).
extern "C" int ll_stationary_proposal(Keep keep, const void* xp, const void* zp,
        const void* target_x, const void* target_z, int L, const double* times, int nt,
        uint64_t seed, uint8_t* initial, uint8_t* snapshots, double* logratio) {
    return run_walk(keep,xp,zp,L,times,nt,seed,initial,snapshots,logratio,
                    nullptr,-1,nullptr,target_x,target_z);
}
