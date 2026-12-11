#ifndef TORIC_BUFFER_ORACLE_H
#define TORIC_BUFFER_ORACLE_H
#include <cstdint>
#include <cstddef>

// Memory and arrays are owned by the Python BufferOracle passed to the native kernel.
struct BufferAxis {
    int columns, shared, private_a;
    uint64_t flip;
    const int32_t* indices;     // [cell][column] physical edge indices
    const uint64_t* shifts;     // translated patch coordinates of each edge
    const double* a;            // direct stays, or first compatible-sum table
    const double* b;            // second compatible-sum table (split mode only)

    double mass(uint64_t key) const {
        const int n=1<<shared;
        const uint64_t inner=key & (n-1);
        const uint64_t arow=(key>>shared) & ((uint64_t(1)<<private_a)-1);
        const uint64_t brow=key>>(shared+private_a);
        const double* x=a+arow*n;
        const double* y=b+brow*n;
        double sum=0;
        for (int j=0;j<n;j++) sum+=x[j]*y[j^inner];
        return sum;
    }
};

struct BufferPlan {
    BufferAxis axis[2];
    uint64_t key(int edge, const uint8_t* physical) const {
        const BufferAxis& ax=axis[edge&1];
        const int32_t* ix=ax.indices+size_t(edge/2)*ax.columns;
        uint64_t result=0;
        for(int j=0;j<ax.columns;j++) {
            result ^= (uint64_t(0)-uint64_t(physical[ix[j]])) & ax.shifts[j];
        }
        return result;
    }
    double keep_key(int edge,uint64_t s) const {
        const BufferAxis& ax=axis[edge&1];
        if(ax.shared<0) return ax.a[s];
        const double q=ax.mass(s), other=ax.mass(s^ax.flip);
        return q/(q+other);
    }
    double keep(int edge,const uint8_t* physical) const {return keep_key(edge,key(edge,physical));}
};
#endif
