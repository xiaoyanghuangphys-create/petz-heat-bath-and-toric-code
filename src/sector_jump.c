/* Each species conditional is stored in a row-contiguous [Nedge,n] table.
 * The four source amplitudes differ by XOR of the two independent shifts. */
#include <stddef.h>
#include <string.h>

void sector_jump(int n, int nedge, const int *sx, const int *sz,
                 const int *char_x, const int *char_z,
                 const double *fx, const double *fz,
                 const double *v, double *out)
{
    memset(out, 0, (size_t)n*n*sizeof(double));
    for (int e = 0; e < nedge; ++e) {
        const double *f = fx + (size_t)e*n;
        for (int z = 0; z < n; ++z) {
            const size_t row = (size_t)z*n;
            const double *a = v + row, *b = v + (size_t)(z ^ sz[e])*n;
            double g = fz[(size_t)e*n + z] / nedge;
            for (int x = 0; x < n; ++x) {
                int xx = x ^ sx[e];
                double pair = a[x] + char_x[e] * a[xx]
                    + char_z[e] * (b[x] + char_x[e] * b[xx]);
                out[row + x] += g * f[x] * pair;
            }
        }
    }
}
