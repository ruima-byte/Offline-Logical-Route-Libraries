/* Library-gap query: inverted index (column -> library ids, CSR), overlap accumulation, min.
   lg = min_z [ wz[z] - 2 * sum_{c in sup(e) ∩ z} w[c] ];  returns lg, writes argmin to *arg. */
#include <stdint.h>
double lg_query(const int32_t *sup, int nsup, const int32_t *ptr, const int32_t *idx, const double *w,
                const double *wz, int nz, double *ov, int32_t *touched, double wzmin, int32_t wzarg, int32_t *arg) {
    int nt = 0;
    for (int a = 0; a < nsup; a++) {
        int c = sup[a]; double wc = w[c];
        for (int p = ptr[c]; p < ptr[c + 1]; p++) {
            int z = idx[p];
            if (ov[z] == 0.0) touched[nt++] = z;
            ov[z] += wc;
        }
    }
    double best = wzmin; int32_t ba = wzarg;
    for (int t = 0; t < nt; t++) {
        int z = touched[t]; double d = wz[z] - 2.0 * ov[z];
        if (d < best) { best = d; ba = z; }
        ov[z] = 0.0;
    }
    *arg = ba; return best;
}

#include <time.h>
/* Batch timing inside C: supports concatenated (sptr offsets); per-shot ns written to tns. */
void lg_batch(const int32_t *sall, const int32_t *sptr, int nshots, const int32_t *ptr, const int32_t *idx, const double *w,
              const double *wz, int nz, double *ov, int32_t *touched, double wzmin, int32_t wzarg, double *out, int32_t *args, int64_t *tns) {
    struct timespec t0, t1;
    for (int k = 0; k < nshots; k++) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        out[k] = lg_query(sall + sptr[k], sptr[k + 1] - sptr[k], ptr, idx, w, wz, nz, ov, touched, wzmin, wzarg, args + k);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        tns[k] = (t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec);
    }
}
