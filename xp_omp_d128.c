/* XPv4 D=128 on the XENO-OMP sparse-pursuit lifting.
   Overcomplete dictionary Phi_t in R^128 (N=2^20 atoms), signal y. At each of
   8 OMP steps: select argmax_t |<r,Phi_t>|, add to the support, solve the least
   squares on the support, update the residual.
   |<r,Phi>| = max(<r,Phi>, <-r,Phi>), so a block is pruned with
       UB_abs(B) = max( UB(+r,B), UB(-r,B) )
       UB(Q,B)   = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
   both provably >= max_t <Q,Phi_t>. Checked against a brute-force FP32 OMP. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)
#define STEPS 8

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *Phi;   /* N*D */
static float *Y;     /* D */

typedef struct { float L[D], U[D]; float mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float atom_dot(uint32_t t, const float *r) { return dot128(r, Phi + (size_t)t * D); }

static float ub_for(const float *Qv, float Qn, const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float qd = Qv[d]; box += (qd >= 0) ? qd * b->U[d] : qd * b->L[d]; m += qd * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return box < ball ? box : ball;
}

static uint32_t argmax_xpv4(const float *r, float dp, float dc, uint64_t *ck) {
    float neg[D], rn = 0; for (int d = 0; d < D; d++) { neg[d] = -r[d]; rn += r[d] * r[d]; }
    float Rn = sqrtf(rn);
    typedef struct { float s; uint32_t p; } Cand;
    Cand top[8]; for (int k = 0; k < 8; k++) { top[k].s = -1e30f; top[k].p = 0; }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        float ub = fmaxf(ub_for(r, Rn, &pages[p]), ub_for(neg, Rn, &pages[p]));
        if (ub > top[7].s) { int pos = 7; while (pos > 0 && ub > top[pos - 1].s) { top[pos] = top[pos - 1]; pos--; } top[pos].s = ub; top[pos].p = p; }
    }
    float m_best = -1e30f; uint32_t arg = 0;
    for (int k = 0; k < 8; k++) { uint32_t p = top[k].p; for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; float v = fabsf(atom_dot(t, r)); if (v > m_best) { m_best = v; arg = t; } } }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        float ub = fmaxf(ub_for(r, Rn, &pages[p]), ub_for(neg, Rn, &pages[p]));
        if (ub < m_best - dp) continue;
        for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
            uint32_t g = p * (PAGE / CHUNK) + c; const Block *cb = &chunks[g];
            float cub = fmaxf(ub_for(r, Rn, cb), ub_for(neg, Rn, cb));
            if (cub < m_best - dc) continue;
            for (uint32_t i = 0; i < CHUNK; i++) {
                uint32_t t = g * CHUNK + i; if (i == 0) (*ck)++;
                float v = fabsf(atom_dot(t, r));
                if (v > m_best) { m_best = v; arg = t; }
            }
        }
    }
    return arg;
}

static uint32_t argmax_brute(const float *r) {
    float best = -1e30f; uint32_t arg = 0;
    for (uint32_t t = 0; t < N_TOK; t++) { float v = fabsf(atom_dot(t, r)); if (v > best) { best = v; arg = t; } }
    return arg;
}

/* solve the s x s system G a = bb (G symmetric positive definite) */
static void solve(int s, float G[8][8], float *bb, float *a) {
    float M[8][9];
    for (int i = 0; i < s; i++) { for (int j = 0; j < s; j++) M[i][j] = G[i][j]; M[i][s] = bb[i]; }
    for (int col = 0; col < s; col++) {
        int piv = col; for (int i = col + 1; i < s; i++) if (fabsf(M[i][col]) > fabsf(M[piv][col])) piv = i;
        if (piv != col) for (int j = 0; j <= s; j++) { float tmp = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = tmp; }
        float pv = M[col][col];
        if (fabsf(pv) < 1e-20f) pv = (pv < 0 ? -1e-20f : 1e-20f);
        for (int i = col + 1; i < s; i++) {
            float f = M[i][col] / pv;
            for (int j = col; j <= s; j++) M[i][j] -= f * M[col][j];
        }
    }
    for (int i = s - 1; i >= 0; i--) {
        float acc = M[i][s];
        for (int j = i + 1; j < s; j++) acc -= M[i][j] * a[j];
        a[i] = acc / M[i][i];
    }
}

static void omp_step_update(const uint32_t *supp, int s, float *r) {
    float G[8][8], bb[8], a[8];
    for (int i = 0; i < s; i++) {
        bb[i] = dot128(Phi + (size_t)supp[i] * D, Y);
        for (int j = 0; j < s; j++) G[i][j] = dot128(Phi + (size_t)supp[i] * D, Phi + (size_t)supp[j] * D);
    }
    solve(s, G, bb, a);
    for (int d = 0; d < D; d++) r[d] = Y[d];
    for (int i = 0; i < s; i++) { const float *at = Phi + (size_t)supp[i] * D; for (int d = 0; d < D; d++) r[d] -= a[i] * at[d]; }
}

int main(void) {
    double sigma = 0.1;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    float dp = 5.0f, dc = 2.0f;
    if (getenv("DP")) dp = (float)atof(getenv("DP"));
    if (getenv("DC")) dc = (float)atof(getenv("DC"));

    Phi = malloc((size_t)N_TOK * D * sizeof(float));
    Y = malloc((size_t)D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    if (!Phi || !Y || !pages || !chunks) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    float proto[D];
    for (uint32_t p = 0; p < N_PAGES; p++) {
        for (int d = 0; d < D; d++) proto[d] = nrand();
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i;
            for (int d = 0; d < D; d++) Phi[(size_t)t * D + d] = proto[d] + (float)sigma * nrand();
        }
    }
    /* signal: 8 well-separated atoms with random coefficients */
    memset(Y, 0, (size_t)D * sizeof(float));
    uint32_t true_supp[STEPS];
    for (int j = 0; j < STEPS; j++) {
        true_supp[j] = (uint32_t)((j + 1) * 111111 + 777);
        float c = 1.0f + urand() * 2.0f;
        const float *at = Phi + (size_t)true_supp[j] * D;
        for (int d = 0; d < D; d++) Y[d] += c * at[d];
    }

    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        Block *b = &chunks[g]; uint32_t first = g * CHUNK;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = Phi + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= CHUNK;
        float r2 = 0;
        for (uint32_t i = 0; i < CHUNK; i++) { const float *k = Phi + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    for (uint32_t p = 0; p < N_PAGES; p++) {
        Block *b = &pages[p]; uint32_t first = p * PAGE;
        for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = Phi + (size_t)(first + i) * D; for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; } }
        for (int d = 0; d < D; d++) b->mu[d] /= PAGE;
        float r2 = 0;
        for (uint32_t i = 0; i < PAGE; i++) { const float *k = Phi + (size_t)(first + i) * D; float r = 0; for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; } if (r > r2) r2 = r; }
        b->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    double dtb = now_ms() - tb;

    float r_bf[D], r_xp[D]; memcpy(r_bf, Y, sizeof(r_bf)); memcpy(r_xp, Y, sizeof(r_xp));
    uint32_t supp_bf[STEPS], supp_xp[STEPS];
    uint64_t ck = 0; int match = 0;
    double t0 = now_ms();
    for (int step = 0; step < STEPS; step++) {
        supp_bf[step] = argmax_brute(r_bf);
        omp_step_update(supp_bf, step + 1, r_bf);
    }
    double dtbf = now_ms() - t0;
    t0 = now_ms();
    for (int step = 0; step < STEPS; step++) {
        supp_xp[step] = argmax_xpv4(r_xp, dp, dc, &ck);
        omp_step_update(supp_xp, step + 1, r_xp);
        if (supp_xp[step] == supp_bf[step]) match++;
    }
    double dtxp = now_ms() - t0;

    printf("Build+index: %.1f ms (D=%d, N=%u, sigma=%.3f, %d-sparse)\n", dtb, D, N_TOK, sigma, STEPS);
    printf("Brute force OMP: %.1f ms  support:", dtbf);
    for (int j = 0; j < STEPS; j++) printf(" %u", supp_bf[j]);
    printf("\nXPv4 OMP: %.1f ms | support:", dtxp);
    for (int j = 0; j < STEPS; j++) printf(" %u", supp_xp[j]);
    printf("\nSupport match: %d/%d | chunks opened %llu/%d (%.3f%%) | residual final ||r||=%.6f\n",
           match, STEPS, (unsigned long long)ck, N_CHUNKS, 100.0 * (double)ck / N_CHUNKS,
           sqrt((double)dot128(r_xp, r_xp)));
    int true_hits = 0; for (int j = 0; j < STEPS; j++) for (int l = 0; l < STEPS; l++) if (supp_bf[j] == true_supp[l]) true_hits++;
    printf("Brute-force support vs planted atoms: %d/%d\n", true_hits, STEPS);
    return (match == STEPS) ? 0 : 1;
}
