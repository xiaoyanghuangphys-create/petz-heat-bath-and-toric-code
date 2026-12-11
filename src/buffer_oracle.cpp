#include "buffer_oracle.h"
extern "C" {
void buffered_lookup(const BufferPlan* plan, int n, int edges, const int32_t* chosen,
                     const uint8_t* reps, double* out) {
    for (int i=0;i<n;i++) out[i]=plan->keep(chosen[i],reps+size_t(i)*edges);
}

// Convolve the independent edge probabilities on a full-rank binary space.
void convolve_bernoulli(double* table, uint64_t size, const uint64_t* shifts,
                       int count, double p) {
    table[0]=1;
    for(int i=0;i<count;i++) {
        uint64_t h=shifts[i];
        if(!h) continue;
        uint64_t bit=h & -h;
        for(uint64_t block=0;block<size;block+=2*bit)
            for(uint64_t j=block;j<block+bit;j++){
                uint64_t k=j^h;
                const double x=table[j], y=table[k];
                table[j]=(1-p)*x+p*y;
                table[k]=(1-p)*y+p*x;
            }
    }
}
}
