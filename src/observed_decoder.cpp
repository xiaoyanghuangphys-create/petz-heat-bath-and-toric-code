// A fixed nearest-pair measurement function of the check signs and raw logical
// parity. Pair lengths and parity serve as scalar features of a binary witness.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

extern "C" void decode_features(int L, int samples, int cut,
        const uint8_t* syndrome, const uint8_t* logical, double* out) {
    const int sites=L*L;
    // Each unordered pair appears only once. Within each distance take a
    // fixed lexicographic order. The shift of origin puts the parity cut at x=0.
    struct Pair {int first,second,length,cross;};
    std::vector<std::vector<Pair>> by_length(L+1);
    for (int a=0;a<sites;a++) for (int b=a+1;b<sites;b++) {
        int x1=(a%L+L-cut)%L, x2=(b%L+L-cut)%L;
        int delta=x2-x1;
        int cross=std::abs(delta)>L/2;
        int dy=std::abs(a/L-b/L);
        int length=std::min(std::abs(delta),L-std::abs(delta))+std::min(dy,L-dy);
        by_length[length].push_back({a,b,length,cross});
    }
    std::vector<uint8_t> active(sites);
    for (int i=0;i<samples;i++) {
        std::copy(syndrome+i*sites,syndrome+(i+1)*sites,active.begin());
        int remain=0, cost=0, longest=0, long_pairs=0, parity=logical[i];
        for(uint8_t f:active) remain+=f;
        for (const auto& pairs : by_length) {
            if(!remain) break;
            for(const Pair& d:pairs) if (active[d.first] && active[d.second]) {
                active[d.first]=active[d.second]=0;
                remain-=2;
                cost+=d.length;
                longest=d.length;
                long_pairs+=(d.length>=3);
                parity^=d.cross;
                if(!remain) break;
            }
        }
        out[4*i]=cost;
        out[4*i+1]=longest;
        out[4*i+2]=long_pairs;
        out[4*i+3]=parity;
    }
}

#include "buffer_oracle.h"

// A local-conditional score summed over physical edges. For an exact reference
// conditional this is the single-species population derivative divided by q(s).
// Here the reference is itself buffered. This aggregate is used only to define
// thresholds of binary tests and does not enter the simulated generator.
extern "C" void compare_patches(const BufferPlan* bath, const BufferPlan* reference,
        int N, int n, const uint8_t* states, double* out) {
    for(int i=0;i<n;i++) {
        const uint8_t* s=states+size_t(i)*N;
        double score=0, magnitude=0;
        for(int e=0;e<N;e++){
            const double v=bath->keep(e,s)/reference->keep(e,s)-1.;
            score+=v;
            magnitude+=std::abs(v);
        }
        out[2*i]=score;
        out[2*i+1]=magnitude;
    }
}
