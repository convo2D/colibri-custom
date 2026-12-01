/* Gemma 4 inference engine in pure C (Dense + MoE, CPU-only).
 *
 * Supports:
 *   - Gemma 4 Dense and Gemma 4 MoE (num_local_experts / num_experts > 0)
 *   - Native BF16 / F16 / F32 and int4-gs64 (quant.h matmul_i4_grouped)
 *   - MoE expert disk streaming via ColiExpertStoreOps (expert_store.h)
 *     with batched unique-expert reads per layer and LRU cache
 *   - Gemma RMSNorm (1.0f + w[i]), sqrt(hidden) embed scaling, GeGLU
 *   - Per-head QK-norm, half-split RoPE (local/global), GQA/MQA
 *   - Hybrid sliding-window ring + global attention, logit softcapping
 *   - KV prefix reuse (kv_prefix.h) and routing telemetry (route_trace.h)
 *   - CLI (--model, --prompt, --greedy, --dump-logits), CHAT=1, SERVE=1
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli_args.h"
#include "compat.h"
#include "st.h"
#include "quant.h"
#include "omp_tune.h"
#include "expert_store.h"
#include "route_trace.h"
#include "kv_prefix.h"
#include "serve_codec.h"
#include "tok.h"

#define GEMMA4_SQRT_2_OVER_PI 0.7978845608028654f
#define GEMMA4_COEF 0.044715f
#define GEMMA4_MAX_TOPK 64
#define GEMMA4_MAX_SLOTS 8

/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, n_heads, n_kv_heads, n_global_kv_heads;
    int head_dim, global_head_dim;
    int inter, moe_inter, vocab, max_t;
    int sliding_window, sliding_pattern;
    int n_experts, top_k, norm_topk_prob;
    int tied_head, bos_id;
    int attention_k_eq_v, gemma4_exact;
    float theta, local_theta, eps;
    float global_partial_rotary, local_partial_rotary;
    float query_pre_attn_scalar;
    float attn_softcap, final_softcap;
    float embed_scale;
    int stop_ids[64], n_stop;
    int *layer_is_global;
} Cfg;

/* ---------- utilities ---------- */
static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

#if defined(__APPLE__)
static double rss_gb(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss / (1024.0 * 1024.0 * 1024.0);
}
#else
static double rss_gb(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss / (1024.0 * 1024.0);
}
#endif

static float *falloc(int64_t n) {
    float *p = (float *)calloc((size_t)(n > 0 ? n : 1), sizeof(float));
    if (!p) {
        fprintf(stderr, "OOM in falloc (%lld floats)\n", (long long)n);
        exit(1);
    }
    return p;
}

static void *xcalloc(size_t count, size_t sz) {
    void *p = calloc(count ? count : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "OOM in xcalloc (%zu x %zu)\n", count, sz);
        exit(1);
    }
    return p;
}

static float g_temp = 0.7f;
static float g_nuc  = 0.95f;
#include "sample.h"

/* ---------- weight representation ---------- */
typedef enum {
    W_F32 = 0,
    W_BF16 = 1,
    W_F16 = 2,
    W_I4_GS64 = 3
} WType;

typedef struct {
    WType type;
    int rows;      /* O */
    int cols;      /* I */
    void *data;    /* float* | uint16_t* | uint8_t* */
    float *scales; /* [O, ceil(I/64)] for W_I4_GS64 */
} Weight;

/* ---------- per-layer weights ---------- */
typedef struct {
    float *in_ln, *post_attn_ln, *pre_ffw_ln, *post_ffw_ln;
    float *post_ffw_ln_1, *pre_ffw_ln_2, *post_ffw_ln_2;
    float *q_norm, *k_norm;
    float *router_scale, *per_expert_scale;
    float layer_scalar;
    Weight q_proj, k_proj, v_proj, o_proj;
    Weight gate_proj, up_proj, down_proj;
    Weight router;
    int is_global;
    int head_dim;
    int n_kv_heads;
    int has_v_proj;
    int has_dense_mlp;
} Layer;

/* ---------- per-conversation KV slot ---------- */
typedef struct {
    float **K, **V;
    kv_prefix prefix;
} KVSlot;

/* ---------- model state ---------- */
typedef struct {
    Cfg c;
    shards S;
    Weight embed, lm_head;
    float *final_norm;
    Layer *L;
    ColiExpertStore *expert_store;
    KVSlot *slots;
    int n_slots;
    int expert_cap;
    int expert_drop;
} Model;

/* ---------- math kernels ---------- */
static inline float gelu_tanh(float x) {
    float c = GEMMA4_SQRT_2_OVER_PI * (x + GEMMA4_COEF * x * x * x);
    return 0.5f * x * (1.0f + tanhf(c));
}

static void rmsnorm_gemma(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    #pragma omp simd reduction(+:ss)
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        #pragma omp simd
        for (int i = 0; i < n; i++) out[i] = x[i] * scale * (1.0f + w[i]);
    } else {
        #pragma omp simd
        for (int i = 0; i < n; i++) out[i] = x[i] * scale;
    }
}

static void rmsnorm_exact(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    #pragma omp simd reduction(+:ss)
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    if (w) {
        #pragma omp simd
        for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
    } else {
        #pragma omp simd
        for (int i = 0; i < n; i++) out[i] = x[i] * scale;
    }
}

static inline void apply_rmsnorm(float *out, const float *x, const float *w, int n, float eps, int direct_weight) {
    if (direct_weight) rmsnorm_exact(out, x, w, n, eps);
    else rmsnorm_gemma(out, x, w, n, eps);
}

/* HF half-split RoPE: pairs (i, i + head_dim/2), with optional proportional partial_rotary_factor */
static void apply_rope_half(float *vec, int pos, int head_dim, float theta, float partial_rotary_factor) {
    int half = head_dim / 2;
    int rope_angles = half;
    if (partial_rotary_factor > 0.0f && partial_rotary_factor < 1.0f) {
        rope_angles = (int)(partial_rotary_factor * (float)half);
    }
    for (int i = 0; i < rope_angles; i++) {
        float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
        float val = (float)pos * freq;
        float cos_val = cosf(val);
        float sin_val = sinf(val);
        float v0 = vec[i];
        float v1 = vec[i + half];
        vec[i]        = v0 * cos_val - v1 * sin_val;
        vec[i + half] = v0 * sin_val + v1 * cos_val;
    }
}

static void matmul_f32(float *y, const float *x, const float *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.0f;
            #pragma omp simd reduction(+:acc)
            for (int i = 0; i < I; i++) acc += xs[i] * w[i];
            y[(int64_t)s * O + o] = acc;
        }
    }
}

static void matmul_bf16(float *y, const float *x, const uint16_t *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.0f;
            #pragma omp simd reduction(+:acc)
            for (int i = 0; i < I; i++) acc += xs[i] * bf16_to_f32(w[i]);
            y[(int64_t)s * O + o] = acc;
        }
    }
}

static void matmul_f16(float *y, const float *x, const uint16_t *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.0f;
            #pragma omp simd reduction(+:acc)
            for (int i = 0; i < I; i++) acc += xs[i] * f16_to_f32(w[i]);
            y[(int64_t)s * O + o] = acc;
        }
    }
}

static void w_matmul(float *y, const float *x, const Weight *W, int S) {
    switch (W->type) {
    case W_F32:
        matmul_f32(y, x, (const float *)W->data, S, W->cols, W->rows);
        break;
    case W_BF16:
        matmul_bf16(y, x, (const uint16_t *)W->data, S, W->cols, W->rows);
        break;
    case W_F16:
        matmul_f16(y, x, (const uint16_t *)W->data, S, W->cols, W->rows);
        break;
    case W_I4_GS64:
        matmul_i4_grouped(y, x, (const uint8_t *)W->data, W->scales, S, W->cols, W->rows, 64);
        break;
    }
}

static void cv_matmul(float *y, const float *x, const ColiTensorView *V, int S) {
    int O = (int)V->rows;
    int I = (int)V->columns;
    if (V->format == COLI_TENSOR_INT4_BLOCK) {
        int gs = V->block_columns ? (int)V->block_columns : 64;
        matmul_i4_grouped(y, x, (const uint8_t *)V->data, (const float *)V->scales, S, I, O, gs);
    } else {
        matmul_f32(y, x, (const float *)V->data, S, I, O);
    }
}

static void w_embed_lookup(float *out, const Weight *E, int token_id, float scale) {
    int H = E->cols;
    if (token_id < 0 || token_id >= E->rows) token_id = 0;
    if (E->type == W_F32) {
        const float *row = (const float *)E->data + (int64_t)token_id * H;
        #pragma omp simd
        for (int i = 0; i < H; i++) out[i] = row[i] * scale;
    } else if (E->type == W_BF16) {
        const uint16_t *row = (const uint16_t *)E->data + (int64_t)token_id * H;
        #pragma omp simd
        for (int i = 0; i < H; i++) out[i] = bf16_to_f32(row[i]) * scale;
    } else if (E->type == W_F16) {
        const uint16_t *row = (const uint16_t *)E->data + (int64_t)token_id * H;
        #pragma omp simd
        for (int i = 0; i < H; i++) out[i] = f16_to_f32(row[i]) * scale;
    } else if (E->type == W_I4_GS64) {
        int rb = (H + 1) / 2;
        int ng = (H + 63) / 64;
        const uint8_t *row = (const uint8_t *)E->data + (int64_t)token_id * rb;
        const float *scl = E->scales + (int64_t)token_id * ng;
        for (int i = 0; i < H; i++) {
            uint8_t byte = row[i >> 1];
            int q = (i & 1) ? (int)(byte >> 4) : (int)(byte & 0xF);
            out[i] = (float)(q - 8) * scl[i / 64] * scale;
        }
    }
}

/* ---------- tensor loaders ---------- */
static void load_weight(shards *S, const char *name, Weight *W, int rows, int cols) {
    char sname[512];
    snprintf(sname, sizeof(sname), "%s.scales", name);
    st_tensor *t = st_find(S, name);
    if (!t) st_die_missing(S, name);
    W->rows = rows;
    W->cols = cols;
    W->scales = NULL;

    if (t->dtype == 3 && st_has(S, sname)) {
        W->type = W_I4_GS64;
        W->data = xcalloc((size_t)t->nbytes, 1);
        st_read_raw_cap(S, name, W->data, t->nbytes, 0);
        int64_t s_elems = st_numel(S, sname);
        W->scales = falloc(s_elems);
        st_read_f32_cap(S, sname, W->scales, s_elems, 0);
    } else if (t->dtype == 0) {
        W->type = W_BF16;
        W->data = xcalloc((size_t)t->numel, sizeof(uint16_t));
        st_read_raw_cap(S, name, W->data, t->nbytes, 0);
    } else if (t->dtype == 1) {
        W->type = W_F16;
        W->data = xcalloc((size_t)t->numel, sizeof(uint16_t));
        st_read_raw_cap(S, name, W->data, t->nbytes, 0);
    } else {
        W->type = W_F32;
        W->data = falloc(t->numel);
        st_read_f32_cap(S, name, (float *)W->data, t->numel, 0);
    }
}

static void quantize_weight_i4_gs64(Weight *W) {
    if (!W || W->type == W_I4_GS64 || W->cols < 64) return;
    int O = W->rows, I = W->cols;
    int rb = (I + 1) / 2;
    int ng = (I + 63) / 64;
    uint8_t *q4 = (uint8_t *)xcalloc((size_t)O * rb, 1);
    float *scl = falloc((int64_t)O * ng);

    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        uint8_t *dst = q4 + (int64_t)o * rb;
        float *sdst = scl + (int64_t)o * ng;
        for (int g = 0; g < ng; g++) {
            int base = g * 64;
            int glen = (base + 64 <= I) ? 64 : (I - base);
            float vals[64];
            float max_abs = 0.0f;
            for (int j = 0; j < glen; j++) {
                int idx = base + j;
                int64_t off = (int64_t)o * I + idx;
                float v = 0.0f;
                if (W->type == W_BF16) v = bf16_to_f32(((const uint16_t *)W->data)[off]);
                else if (W->type == W_F16) v = f16_to_f32(((const uint16_t *)W->data)[off]);
                else v = ((const float *)W->data)[off];
                vals[j] = v;
                float av = fabsf(v);
                if (av > max_abs) max_abs = av;
            }
            float sc = max_abs > 0.0f ? (max_abs / 7.0f) : 1e-8f;
            float inv = 1.0f / sc;
            sdst[g] = sc;
            for (int j = 0; j < glen; j++) {
                int idx = base + j;
                int q = (int)roundf(vals[j] * inv) + 8;
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                if (idx & 1) dst[idx >> 1] |= (uint8_t)(q << 4);
                else         dst[idx >> 1] |= (uint8_t)(q & 0xF);
            }
        }
    }
    free(W->data);
    W->type = W_I4_GS64;
    W->data = q4;
    W->scales = scl;
}

static void load_weight_q(shards *S, const char *name, Weight *W, int rows, int cols, int quant_bits) {
    load_weight(S, name, W, rows, cols);
    if (quant_bits == 4) quantize_weight_i4_gs64(W);
}

static void free_weight(Weight *W) {
    free(W->data);
    free(W->scales);
    memset(W, 0, sizeof(*W));
}

/* ---------- ExpertStore (ColiExpertStoreOps) ---------- */
typedef struct {
    int layer;
    int expert;
    int leases;
    uint64_t last_use;
    int is_i4;
    void *g_data, *u_data, *d_data;
    float *g_scale, *u_scale, *d_scale;
    size_t g_bytes, u_bytes, d_bytes;
    size_t gs_bytes, us_bytes, ds_bytes;
    void *scratch;
    size_t scratch_bytes;
} G4ExpertSlot;

typedef struct {
    shards *S;
    int n_layers;
    int n_experts;
    int hidden;
    int moe_inter;
    int drop_pages;
    int cap_slots;
    uint64_t clock;
    int active_leases;
    G4ExpertSlot *slots;
    ColiExpertStoreStats stats;
    pthread_mutex_t mutex;
} G4ExpertStoreState;

static void g4_decode_to_f32(const st_tensor *t, const void *raw, float *dst) {
    int64_t n = t->numel;
    if (t->dtype == 0) {
        const uint16_t *src = (const uint16_t *)raw;
        for (int64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(src[i]);
    } else if (t->dtype == 1) {
        const uint16_t *src = (const uint16_t *)raw;
        for (int64_t i = 0; i < n; i++) dst[i] = f16_to_f32(src[i]);
    } else {
        memcpy(dst, raw, (size_t)n * sizeof(float));
    }
}

static int g4_load_proj(G4ExpertStoreState *st, int layer, int expert, const char *proj,
                        int rows, int cols, int *is_i4, void **data_out, size_t *data_bytes,
                        float **scale_out, size_t *scale_bytes, void **scratch, size_t *scratch_bytes) {
    char wname[256], sname[512];
    snprintf(wname, sizeof(wname), "model.layers.%d.mlp.experts.%d.%s.weight", layer, expert, proj);
    snprintf(sname, sizeof(sname), "%s.scales", wname);
    st_tensor *t = st_find(st->S, wname);
    if (!t) return -1;

    if (t->dtype == 3 && st_has(st->S, sname)) {
        *is_i4 = 1;
        size_t nb = (size_t)t->nbytes;
        *data_out = realloc(*data_out, nb);
        if (!*data_out) return -1;
        st_read_raw_cap(st->S, wname, *data_out, t->nbytes, st->drop_pages);
        *data_bytes = nb;

        int64_t se = st_numel(st->S, sname);
        size_t sb = (size_t)se * sizeof(float);
        *scale_out = (float *)realloc(*scale_out, sb);
        if (!*scale_out) return -1;
        st_read_f32_cap(st->S, sname, *scale_out, se, st->drop_pages);
        *scale_bytes = sb;
        st->stats.bytes_read += (uint64_t)t->nbytes + (uint64_t)st_nbytes(st->S, sname);
    } else {
        *is_i4 = 0;
        size_t fb = (size_t)rows * (size_t)cols * sizeof(float);
        *data_out = realloc(*data_out, fb);
        if (!*data_out) return -1;
        if (t->dtype == 2) {
            st_read_f32_cap(st->S, wname, (float *)*data_out, t->numel, st->drop_pages);
        } else {
            if ((size_t)t->nbytes > *scratch_bytes) {
                *scratch = realloc(*scratch, (size_t)t->nbytes);
                if (!*scratch) return -1;
                *scratch_bytes = (size_t)t->nbytes;
            }
            st_read_raw_cap(st->S, wname, *scratch, t->nbytes, st->drop_pages);
            g4_decode_to_f32(t, *scratch, (float *)*data_out);
        }
        *data_bytes = fb;
        free(*scale_out);
        *scale_out = NULL;
        *scale_bytes = 0;
        st->stats.bytes_read += (uint64_t)t->nbytes;
    }
    return 0;
}

static void g4_fill_tensor_view(ColiTensorView *v, int is_i4, const void *data, size_t dbytes,
                                const float *scales, size_t sbytes, int64_t rows, int64_t cols) {
    memset(v, 0, sizeof(*v));
    v->format = is_i4 ? COLI_TENSOR_INT4_BLOCK : COLI_TENSOR_F32;
    v->scale_format = is_i4 ? COLI_SCALE_F32 : COLI_SCALE_NONE;
    v->data = data;
    v->scales = scales;
    v->data_bytes = dbytes;
    v->scale_bytes = sbytes;
    v->rows = rows;
    v->columns = cols;
    v->block_rows = 1;
    v->block_columns = is_i4 ? 64 : 0;
}

static int g4_expert_lookup(ColiExpertStore *store, ColiExpertKey key, ColiExpertView *view) {
    if (!store || !store->state || !view) return -1;
    G4ExpertStoreState *st = (G4ExpertStoreState *)store->state;
    pthread_mutex_lock(&st->mutex);
    st->stats.requests++;

    int found = -1;
    int victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < st->cap_slots; i++) {
        G4ExpertSlot *sl = &st->slots[i];
        if (sl->layer == key.layer && sl->expert == key.expert) {
            found = i;
            break;
        }
        if (sl->leases == 0) {
            if (sl->layer < 0) {
                victim = i;
                oldest = 0;
            } else if (sl->last_use < oldest) {
                oldest = sl->last_use;
                victim = i;
            }
        }
    }

    if (found >= 0) {
        st->stats.hits++;
    } else {
        if (victim < 0) {
            pthread_mutex_unlock(&st->mutex);
            return -1;
        }
        st->stats.misses++;
        G4ExpertSlot *sl = &st->slots[victim];
        int i4_g = 0, i4_u = 0, i4_d = 0;
        if (g4_load_proj(st, key.layer, key.expert, "gate_proj", st->moe_inter, st->hidden,
                         &i4_g, &sl->g_data, &sl->g_bytes, &sl->g_scale, &sl->gs_bytes,
                         &sl->scratch, &sl->scratch_bytes) != 0 ||
            g4_load_proj(st, key.layer, key.expert, "up_proj", st->moe_inter, st->hidden,
                         &i4_u, &sl->u_data, &sl->u_bytes, &sl->u_scale, &sl->us_bytes,
                         &sl->scratch, &sl->scratch_bytes) != 0 ||
            g4_load_proj(st, key.layer, key.expert, "down_proj", st->hidden, st->moe_inter,
                         &i4_d, &sl->d_data, &sl->d_bytes, &sl->d_scale, &sl->ds_bytes,
                         &sl->scratch, &sl->scratch_bytes) != 0) {
            sl->layer = -1;
            sl->expert = -1;
            pthread_mutex_unlock(&st->mutex);
            return -1;
        }
        sl->is_i4 = i4_g;
        sl->layer = key.layer;
        sl->expert = key.expert;
        found = victim;
    }

    G4ExpertSlot *sl = &st->slots[found];
    sl->leases++;
    sl->last_use = ++st->clock;
    st->active_leases++;

    uint64_t res = 0;
    for (int i = 0; i < st->cap_slots; i++) {
        res += st->slots[i].g_bytes + st->slots[i].u_bytes + st->slots[i].d_bytes +
               st->slots[i].gs_bytes + st->slots[i].us_bytes + st->slots[i].ds_bytes;
    }
    st->stats.resident_bytes = res;

    memset(view, 0, sizeof(*view));
    view->key = key;
    view->lease = sl;
    g4_fill_tensor_view(&view->gate, sl->is_i4, sl->g_data, sl->g_bytes, sl->g_scale, sl->gs_bytes, st->moe_inter, st->hidden);
    g4_fill_tensor_view(&view->up,   sl->is_i4, sl->u_data, sl->u_bytes, sl->u_scale, sl->us_bytes, st->moe_inter, st->hidden);
    g4_fill_tensor_view(&view->down, sl->is_i4, sl->d_data, sl->d_bytes, sl->d_scale, sl->ds_bytes, st->hidden, st->moe_inter);
    pthread_mutex_unlock(&st->mutex);
    return 0;
}

static void g4_expert_release(ColiExpertStore *store, ColiExpertView *view) {
    if (!store || !store->state || !view || !view->lease) return;
    G4ExpertStoreState *st = (G4ExpertStoreState *)store->state;
    G4ExpertSlot *sl = (G4ExpertSlot *)view->lease;
    pthread_mutex_lock(&st->mutex);
    if (sl->leases > 0) sl->leases--;
    if (st->active_leases > 0) st->active_leases--;
    pthread_mutex_unlock(&st->mutex);
}

static int g4_expert_prefetch(ColiExpertStore *store, const ColiExpertKey *keys, size_t count) {
    if (!store || !store->state || !keys) return 0;
    G4ExpertStoreState *st = (G4ExpertStoreState *)store->state;
    int accepted = 0;
    for (size_t i = 0; i < count; i++) {
        static const char *projs[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int p = 0; p < 3; p++) {
            char wname[256];
            snprintf(wname, sizeof(wname), "model.layers.%d.mlp.experts.%d.%s.weight",
                     keys[i].layer, keys[i].expert, projs[p]);
            st_prefetch(st->S, wname);
        }
        accepted++;
    }
    pthread_mutex_lock(&st->mutex);
    st->stats.prefetched += (uint64_t)accepted;
    pthread_mutex_unlock(&st->mutex);
    return accepted;
}

static void g4_expert_stats(const ColiExpertStore *store, ColiExpertStoreStats *out) {
    if (!store || !store->state || !out) return;
    G4ExpertStoreState *st = (G4ExpertStoreState *)store->state;
    pthread_mutex_lock(&st->mutex);
    *out = st->stats;
    pthread_mutex_unlock(&st->mutex);
}

static void g4_expert_destroy(ColiExpertStore *store) {
    if (!store) return;
    G4ExpertStoreState *st = (G4ExpertStoreState *)store->state;
    if (st) {
        for (int i = 0; i < st->cap_slots; i++) {
            free(st->slots[i].g_data);
            free(st->slots[i].u_data);
            free(st->slots[i].d_data);
            free(st->slots[i].g_scale);
            free(st->slots[i].u_scale);
            free(st->slots[i].d_scale);
            free(st->slots[i].scratch);
        }
        free(st->slots);
        pthread_mutex_destroy(&st->mutex);
        free(st);
    }
    free(store);
}

static ColiExpertStore *gemma4_expert_store_open(shards *S, int n_layers, int n_experts,
                                                 int hidden, int moe_inter,
                                                 int cap_slots, int drop_pages) {
    static const ColiExpertStoreOps ops = {
        g4_expert_lookup, g4_expert_release, g4_expert_prefetch, g4_expert_stats, g4_expert_destroy
    };
    if (cap_slots < 4) cap_slots = 4;
    ColiExpertStore *store = (ColiExpertStore *)xcalloc(1, sizeof(*store));
    G4ExpertStoreState *st = (G4ExpertStoreState *)xcalloc(1, sizeof(*st));
    st->S = S;
    st->n_layers = n_layers;
    st->n_experts = n_experts;
    st->hidden = hidden;
    st->moe_inter = moe_inter;
    st->drop_pages = drop_pages;
    st->cap_slots = cap_slots;
    st->slots = (G4ExpertSlot *)xcalloc((size_t)cap_slots, sizeof(G4ExpertSlot));
    for (int i = 0; i < cap_slots; i++) {
        st->slots[i].layer = -1;
        st->slots[i].expert = -1;
    }
    pthread_mutex_init(&st->mutex, NULL);
    size_t est_per_expert = (size_t)moe_inter * (size_t)hidden * 3 / 2 +
                            (size_t)moe_inter * (size_t)((hidden + 63) / 64) * sizeof(float) * 2 +
                            (size_t)hidden * (size_t)((moe_inter + 63) / 64) * sizeof(float);
    st->stats.capacity_bytes = (uint64_t)cap_slots * (uint64_t)est_per_expert;
    store->ops = &ops;
    store->state = st;
    return store;
}

/* ---------- JSON helpers ---------- */
static int j_int2(jval *a, jval *b, const char *key, int def) {
    jval *v = a ? json_get(a, key) : NULL;
    if ((!v || v->t != J_NUM) && b) v = json_get(b, key);
    return (v && v->t == J_NUM) ? (int)v->num : def;
}

static float j_float2(jval *a, jval *b, const char *key, float def) {
    jval *v = a ? json_get(a, key) : NULL;
    if ((!v || v->t != J_NUM) && b) v = json_get(b, key);
    return (v && v->t == J_NUM) ? (float)v->num : def;
}

static int j_bool2(jval *a, jval *b, const char *key, int def) {
    jval *v = a ? json_get(a, key) : NULL;
    if ((!v || (v->t != J_BOOL && v->t != J_NUM)) && b) v = json_get(b, key);
    if (!v) return def;
    if (v->t == J_BOOL) return v->boolean ? 1 : 0;
    if (v->t == J_NUM) return v->num != 0.0 ? 1 : 0;
    return def;
}

static void add_stop_id(Cfg *c, int id) {
    if (id < 0 || c->n_stop >= 64) return;
    for (int i = 0; i < c->n_stop; i++) {
        if (c->stop_ids[i] == id) return;
    }
    c->stop_ids[c->n_stop++] = id;
}

/* ---------- checkpoint loader ---------- */
static void load_gemma4_model(Model *m, const char *model_dir, int n_slots, int expert_cap, int expert_drop) {
    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    FILE *f = fopen(cfg_path, "rb");
    if (!f) { perror(cfg_path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0 || n > (256L << 20)) {
        fprintf(stderr, "%s: invalid config size\n", cfg_path);
        exit(1);
    }
    char *buf = (char *)xcalloc((size_t)n + 1, 1);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "%s: short read\n", cfg_path);
        exit(1);
    }
    fclose(f);

    char *arena = NULL;
    jval *root = json_parse(buf, &arena);
    jval *tc = json_get(root, "text_config");
    jval *src = tc ? tc : root;

    Cfg *c = &m->c;
    jval *mt = json_get(src, "model_type");
    if (!mt || mt->t != J_STR) mt = json_get(root, "model_type");
    int is_gemma4_type = (mt && mt->t == J_STR &&
                          (strcmp(mt->str, "gemma4") == 0 || strcmp(mt->str, "gemma4_text") == 0));

    c->hidden = j_int2(src, root, "hidden_size", 1152);
    c->n_layers = j_int2(src, root, "num_hidden_layers", 26);
    c->n_heads = j_int2(src, root, "num_attention_heads", 4);
    c->n_kv_heads = j_int2(src, root, "num_key_value_heads", c->n_heads);
    c->n_global_kv_heads = j_int2(src, root, "num_global_key_value_heads", c->n_kv_heads);
    c->attention_k_eq_v = j_bool2(src, root, "attention_k_eq_v", 0);
    c->head_dim = j_int2(src, root, "head_dim", 256);
    c->global_head_dim = j_int2(src, root, "global_head_dim", c->head_dim);
    c->inter = j_int2(src, root, "intermediate_size", 6912);
    c->vocab = j_int2(src, root, "vocab_size", 262144);
    c->sliding_window = j_int2(src, root, "sliding_window", 512);
    c->sliding_pattern = j_int2(src, root, "sliding_window_pattern", 6);
    c->theta = j_float2(src, root, "rope_theta", 1000000.0f);
    c->local_theta = j_float2(src, root, "rope_local_base_freq", c->theta);
    c->global_partial_rotary = 1.0f;
    c->local_partial_rotary = 1.0f;

    jval *rp = json_get(src, "rope_parameters");
    if (!rp || rp->t != J_OBJ) rp = json_get(root, "rope_parameters");
    if (rp && rp->t == J_OBJ) {
        jval *fa = json_get(rp, "full_attention");
        if (fa && fa->t == J_OBJ) {
            c->theta = j_float2(fa, NULL, "rope_theta", c->theta);
            jval *rt = json_get(fa, "rope_type");
            if (rt && rt->t == J_STR && strcmp(rt->str, "proportional") == 0) {
                c->global_partial_rotary = j_float2(fa, NULL, "partial_rotary_factor", 1.0f);
            }
        }
        jval *sa = json_get(rp, "sliding_attention");
        if (sa && sa->t == J_OBJ) {
            c->local_theta = j_float2(sa, NULL, "rope_theta", c->local_theta);
            jval *rt = json_get(sa, "rope_type");
            if (rt && rt->t == J_STR && strcmp(rt->str, "proportional") == 0) {
                c->local_partial_rotary = j_float2(sa, NULL, "partial_rotary_factor", 1.0f);
            }
        }
    }

    c->eps = j_float2(src, root, "rms_norm_eps", 1e-6f);
    jval *qpas_v = json_get(src, "query_pre_attn_scalar");
    if (!qpas_v || qpas_v->t != J_NUM) qpas_v = json_get(root, "query_pre_attn_scalar");
    if (qpas_v && qpas_v->t == J_NUM && qpas_v->num > 0.0) {
        c->query_pre_attn_scalar = 1.0f / sqrtf((float)qpas_v->num);
    } else {
        c->query_pre_attn_scalar = 1.0f;
    }
    c->attn_softcap = j_float2(src, root, "attn_logit_softcapping", 0.0f);
    c->final_softcap = j_float2(src, root, "final_logit_softcapping", 0.0f);
    c->embed_scale = sqrtf((float)c->hidden);
    c->bos_id = j_int2(src, root, "bos_token_id", 2);

    int enable_moe = j_bool2(src, root, "enable_moe_block", 1);
    c->n_experts = j_int2(src, root, "num_local_experts", 0);
    if (c->n_experts == 0) c->n_experts = j_int2(src, root, "num_experts", 0);
    if (c->n_experts == 0) c->n_experts = j_int2(src, root, "n_routed_experts", 0);
    if (!enable_moe) c->n_experts = 0;
    c->top_k = j_int2(src, root, "num_experts_per_tok", 0);
    if (c->top_k == 0) c->top_k = j_int2(src, root, "top_k_experts", 0);
    if (c->top_k > GEMMA4_MAX_TOPK) c->top_k = GEMMA4_MAX_TOPK;
    c->moe_inter = j_int2(src, root, "moe_intermediate_size", c->inter);
    c->norm_topk_prob = j_bool2(src, root, "norm_topk_prob", 1);

    jval *eos = json_get(src, "eos_token_id");
    if (!eos) eos = json_get(root, "eos_token_id");
    if (eos && eos->t == J_NUM) {
        add_stop_id(c, (int)eos->num);
    } else if (eos && eos->t == J_ARR) {
        for (int i = 0; i < eos->len; i++) {
            if (eos->kids[i] && eos->kids[i]->t == J_NUM) add_stop_id(c, (int)eos->kids[i]->num);
        }
    } else {
        add_stop_id(c, 1);
    }

    c->layer_is_global = (int *)xcalloc((size_t)c->n_layers, sizeof(int));
    jval *ltypes = json_get(src, "layer_types");
    if (!ltypes) ltypes = json_get(root, "layer_types");
    for (int l = 0; l < c->n_layers; l++) {
        if (ltypes && ltypes->t == J_ARR && l < ltypes->len && ltypes->kids[l] && ltypes->kids[l]->t == J_STR) {
            const char *lt = ltypes->kids[l]->str;
            c->layer_is_global[l] = (strcmp(lt, "full_attention") == 0 ||
                                     strcmp(lt, "global") == 0 ||
                                     strcmp(lt, "global_attention") == 0);
        } else if (c->sliding_pattern > 0) {
            c->layer_is_global[l] = ((l + 1) % c->sliding_pattern == 0);
        } else {
            c->layer_is_global[l] = 1;
        }
    }

    const char *maxt_env = getenv("GEMMA4_MAXT");
    if (!maxt_env) maxt_env = getenv("CTX");
    c->max_t = maxt_env ? atoi(maxt_env) : 8192;
    if (c->max_t < 1) c->max_t = 8192;
    if (c->max_t > 200000) c->max_t = 200000;
    if (c->max_t < c->sliding_window) c->max_t = c->sliding_window;

    json_free(root);
    free(buf);
    free(arena);

    st_init(&m->S, model_dir);

    int quant_bits = 0;
    const char *qb_env = getenv("GEMMA4_BITS");
    if (qb_env && *qb_env) {
        quant_bits = atoi(qb_env);
    } else {
        int64_t dense_bytes = 0;
        for (int i = 0; i < m->S.n; i++) {
            const char *nm = m->S.t[i].name;
            if (nm && !strstr(nm, ".experts.") && !strstr(nm, "embed_tokens")) {
                dense_bytes += m->S.t[i].nbytes;
            }
        }
        if (dense_bytes > 512LL * 1024 * 1024) quant_bits = 4;
    }

    c->gemma4_exact = is_gemma4_type &&
        (st_has(&m->S, "model.layers.0.layer_scalar") ||
         st_has(&m->S, "model.layers.0.router.scale") ||
         st_has(&m->S, "model.layers.0.pre_feedforward_layernorm_2.weight"));

    load_weight(&m->S, "model.embed_tokens.weight", &m->embed, c->vocab, c->hidden);
    m->final_norm = falloc(c->hidden);
    st_read_f32(&m->S, "model.norm.weight", m->final_norm, 0);

    if (st_has(&m->S, "lm_head.weight")) {
        load_weight(&m->S, "lm_head.weight", &m->lm_head, c->vocab, c->hidden);
        c->tied_head = 0;
    } else {
        m->lm_head = m->embed;
        c->tied_head = 1;
    }

    m->L = (Layer *)xcalloc((size_t)c->n_layers, sizeof(Layer));
    for (int l = 0; l < c->n_layers; l++) {
        Layer *L = &m->L[l];
        L->is_global = c->layer_is_global[l];
        L->head_dim = L->is_global ? c->global_head_dim : c->head_dim;
        L->n_kv_heads = L->is_global ? c->n_global_kv_heads : c->n_kv_heads;
        L->has_v_proj = !(c->attention_k_eq_v && L->is_global);
        L->layer_scalar = 1.0f;
        int q_dim = c->n_heads * L->head_dim;
        int kv_dim = L->n_kv_heads * L->head_dim;
        char key[256];

        #define LOAD_LN(suffix, ptr, count) \
            snprintf(key, sizeof(key), "model.layers.%d." suffix, l); \
            ptr = falloc(count); \
            st_read_f32(&m->S, key, ptr, 0);

        #define LOAD_LN_OPT(suffix, ptr, count) \
            snprintf(key, sizeof(key), "model.layers.%d." suffix, l); \
            if (st_has(&m->S, key)) { \
                ptr = falloc(count); \
                st_read_f32(&m->S, key, ptr, 0); \
            }

        LOAD_LN("input_layernorm.weight", L->in_ln, c->hidden);
        LOAD_LN("post_attention_layernorm.weight", L->post_attn_ln, c->hidden);
        LOAD_LN("pre_feedforward_layernorm.weight", L->pre_ffw_ln, c->hidden);
        LOAD_LN("post_feedforward_layernorm.weight", L->post_ffw_ln, c->hidden);
        LOAD_LN("self_attn.q_norm.weight", L->q_norm, L->head_dim);
        LOAD_LN("self_attn.k_norm.weight", L->k_norm, L->head_dim);
        if (c->gemma4_exact) {
            LOAD_LN_OPT("post_feedforward_layernorm_1.weight", L->post_ffw_ln_1, c->hidden);
            LOAD_LN_OPT("pre_feedforward_layernorm_2.weight", L->pre_ffw_ln_2, c->hidden);
            LOAD_LN_OPT("post_feedforward_layernorm_2.weight", L->post_ffw_ln_2, c->hidden);
            snprintf(key, sizeof(key), "model.layers.%d.layer_scalar", l);
            if (st_has(&m->S, key)) {
                st_read_f32(&m->S, key, &L->layer_scalar, 0);
            }
        }
        #undef LOAD_LN_OPT
        #undef LOAD_LN

        snprintf(key, sizeof(key), "model.layers.%d.self_attn.q_proj.weight", l);
        load_weight_q(&m->S, key, &L->q_proj, q_dim, c->hidden, quant_bits);
        snprintf(key, sizeof(key), "model.layers.%d.self_attn.k_proj.weight", l);
        load_weight_q(&m->S, key, &L->k_proj, kv_dim, c->hidden, quant_bits);
        if (L->has_v_proj) {
            snprintf(key, sizeof(key), "model.layers.%d.self_attn.v_proj.weight", l);
            load_weight_q(&m->S, key, &L->v_proj, kv_dim, c->hidden, quant_bits);
        }
        snprintf(key, sizeof(key), "model.layers.%d.self_attn.o_proj.weight", l);
        load_weight_q(&m->S, key, &L->o_proj, c->hidden, q_dim, quant_bits);

        if (c->n_experts > 0) {
            snprintf(key, sizeof(key), "model.layers.%d.router.proj.weight", l);
            if (!st_has(&m->S, key)) {
                snprintf(key, sizeof(key), "model.layers.%d.mlp.router.proj.weight", l);
            }
            if (!st_has(&m->S, key)) {
                snprintf(key, sizeof(key), "model.layers.%d.mlp.gate.weight", l);
            }
            load_weight(&m->S, key, &L->router, c->n_experts, c->hidden);
            if (c->gemma4_exact) {
                snprintf(key, sizeof(key), "model.layers.%d.router.scale", l);
                if (st_has(&m->S, key)) {
                    L->router_scale = falloc(c->hidden);
                    st_read_f32(&m->S, key, L->router_scale, 0);
                }
                snprintf(key, sizeof(key), "model.layers.%d.router.per_expert_scale", l);
                if (st_has(&m->S, key)) {
                    L->per_expert_scale = falloc(c->n_experts);
                    st_read_f32(&m->S, key, L->per_expert_scale, 0);
                }
            }
        }
        if (c->n_experts == 0 || c->gemma4_exact) {
            snprintf(key, sizeof(key), "model.layers.%d.mlp.gate_proj.weight", l);
            if (c->inter > 0 && (c->n_experts == 0 || st_has(&m->S, key))) {
                L->has_dense_mlp = 1;
                load_weight_q(&m->S, key, &L->gate_proj, c->inter, c->hidden, quant_bits);
                snprintf(key, sizeof(key), "model.layers.%d.mlp.up_proj.weight", l);
                load_weight_q(&m->S, key, &L->up_proj, c->inter, c->hidden, quant_bits);
                snprintf(key, sizeof(key), "model.layers.%d.mlp.down_proj.weight", l);
                load_weight_q(&m->S, key, &L->down_proj, c->hidden, c->inter, quant_bits);
            }
        }
    }

    if (c->n_experts > 0) {
        int total_cap = expert_cap * c->n_layers;
        if (total_cap < 8) total_cap = 8;
        if (c->n_experts >= 64 && total_cap > 240) total_cap = 240;
        m->expert_store = gemma4_expert_store_open(&m->S, c->n_layers, c->n_experts,
                                                   c->hidden, c->moe_inter,
                                                   total_cap, expert_drop);
        rt_init("gemma4", c->n_layers, c->n_experts);
        rt_drop_row(c->n_layers);
    }

    m->n_slots = n_slots > 0 ? n_slots : 1;
    m->slots = (KVSlot *)xcalloc((size_t)m->n_slots, sizeof(KVSlot));
    for (int s = 0; s < m->n_slots; s++) {
        m->slots[s].K = (float **)xcalloc((size_t)c->n_layers, sizeof(float *));
        m->slots[s].V = (float **)xcalloc((size_t)c->n_layers, sizeof(float *));
        for (int l = 0; l < c->n_layers; l++) {
            int slots = m->L[l].is_global ? c->max_t : c->sliding_window;
            int kv_dim = m->L[l].n_kv_heads * m->L[l].head_dim;
            m->slots[s].K[l] = falloc((int64_t)slots * kv_dim);
            m->slots[s].V[l] = falloc((int64_t)slots * kv_dim);
        }
        kv_prefix_alloc(&m->slots[s].prefix, c->max_t);
    }
}

/* ---------- forward pass (batch S >= 1) ---------- */
typedef struct {
    int expert;
    float weight;
} ExpertPick;

static void gemma4_forward_batch(Model *m, int slot_idx, const int *tokens, int S, int pos0, float *logits) {
    const Cfg *c = &m->c;
    KVSlot *kv = &m->slots[slot_idx];
    int H = c->hidden;
    int max_hd = c->global_head_dim > c->head_dim ? c->global_head_dim : c->head_dim;
    int max_q_dim = c->n_heads * max_hd;
    int max_kvh = c->n_global_kv_heads > c->n_kv_heads ? c->n_global_kv_heads : c->n_kv_heads;
    int max_kv_dim = max_kvh * max_hd;
    int ffn_dim = c->inter > c->moe_inter ? c->inter : c->moe_inter;
    if (ffn_dim < 1) ffn_dim = 1;

    float *x        = falloc((int64_t)S * H);
    float *xb       = falloc((int64_t)S * H);
    float *q        = falloc((int64_t)S * max_q_dim);
    float *k        = falloc((int64_t)S * max_kv_dim);
    float *v        = falloc((int64_t)S * max_kv_dim);
    float *attn_out = falloc((int64_t)S * max_q_dim);
    float *gate     = falloc((int64_t)S * ffn_dim);
    float *up       = falloc((int64_t)S * ffn_dim);
    float *mlp_act  = falloc((int64_t)S * ffn_dim);
    float *down     = falloc((int64_t)S * H);
    float *h1       = (c->gemma4_exact && c->n_experts > 0) ? falloc((int64_t)S * H) : NULL;
    float *e_out    = (c->n_experts > 0) ? falloc(H) : NULL;

    float *r_logits = (c->n_experts > 0) ? falloc((int64_t)S * c->n_experts) : NULL;
    int *sel_ids    = (c->n_experts > 0) ? (int *)xcalloc((size_t)S * c->top_k, sizeof(int)) : NULL;
    float *sel_w    = (c->n_experts > 0) ? falloc((int64_t)S * c->top_k) : NULL;
    int *uniq_e     = (c->n_experts > 0) ? (int *)xcalloc((size_t)S * c->top_k, sizeof(int)) : NULL;
    ColiExpertKey *pkeys = (c->n_experts > 0) ? (ColiExpertKey *)xcalloc((size_t)S * c->top_k, sizeof(ColiExpertKey)) : NULL;

    for (int s = 0; s < S; s++) {
        w_embed_lookup(x + (int64_t)s * H, &m->embed, tokens[s], c->embed_scale);
    }

    for (int l = 0; l < c->n_layers; l++) {
        Layer *L = &m->L[l];
        int hd = L->head_dim;
        int kv_heads = L->n_kv_heads;
        int q_dim = c->n_heads * hd;
        int kv_dim = kv_heads * hd;
        int kv_group = c->n_heads / kv_heads;
        if (kv_group < 1) kv_group = 1;
        float rope_theta = L->is_global ? c->theta : c->local_theta;
        float partial_rotary = L->is_global ? c->global_partial_rotary : c->local_partial_rotary;

        for (int s = 0; s < S; s++) {
            apply_rmsnorm(xb + (int64_t)s * H, x + (int64_t)s * H, L->in_ln, H, c->eps, c->gemma4_exact);
        }

        w_matmul(q, xb, &L->q_proj, S);
        w_matmul(k, xb, &L->k_proj, S);
        if (L->has_v_proj) {
            w_matmul(v, xb, &L->v_proj, S);
        } else {
            memcpy(v, k, (size_t)S * kv_dim * sizeof(float));
        }

        for (int s = 0; s < S; s++) {
            int pos = pos0 + s;
            float *qs = q + (int64_t)s * q_dim;
            float *ks = k + (int64_t)s * kv_dim;
            float *vs = v + (int64_t)s * kv_dim;

            for (int h = 0; h < c->n_heads; h++) {
                float *qh = qs + h * hd;
                apply_rmsnorm(qh, qh, L->q_norm, hd, c->eps, c->gemma4_exact);
                apply_rope_half(qh, pos, hd, rope_theta, partial_rotary);
            }
            for (int h = 0; h < kv_heads; h++) {
                float *kh = ks + h * hd;
                apply_rmsnorm(kh, kh, L->k_norm, hd, c->eps, c->gemma4_exact);
                apply_rope_half(kh, pos, hd, rope_theta, partial_rotary);
                if (c->gemma4_exact) {
                    float *vh = vs + h * hd;
                    rmsnorm_exact(vh, vh, NULL, hd, c->eps);
                }
            }

            int kv_slot = L->is_global ? pos : (pos % c->sliding_window);
            int64_t kv_off = (int64_t)kv_slot * kv_dim;
            memcpy(kv->K[l] + kv_off, ks, (size_t)kv_dim * sizeof(float));
            memcpy(kv->V[l] + kv_off, vs, (size_t)kv_dim * sizeof(float));

            int start_pos = L->is_global ? 0 : (pos >= c->sliding_window ? pos - c->sliding_window + 1 : 0);
            int ctx_len = pos - start_pos + 1;
            float *ao = attn_out + (int64_t)s * q_dim;
            memset(ao, 0, (size_t)q_dim * sizeof(float));

            #pragma omp parallel for schedule(static)
            for (int h = 0; h < c->n_heads; h++) {
                int kvh = h / kv_group;
                const float *qh = qs + h * hd;
                float *scores = (float *)malloc((size_t)ctx_len * sizeof(float));
                float max_s = -1e30f;

                for (int t = 0; t < ctx_len; t++) {
                    int p = start_pos + t;
                    int sl = L->is_global ? p : (p % c->sliding_window);
                    const float *k_vec = kv->K[l] + (int64_t)sl * kv_dim + (int64_t)kvh * hd;
                    float dot = 0.0f;
                    #pragma omp simd reduction(+:dot)
                    for (int d = 0; d < hd; d++) dot += qh[d] * k_vec[d];
                    dot *= c->query_pre_attn_scalar;
                    if (c->attn_softcap > 0.0f) {
                        dot = c->attn_softcap * tanhf(dot / c->attn_softcap);
                    }
                    scores[t] = dot;
                    if (dot > max_s) max_s = dot;
                }

                double sum_exp = 0.0;
                for (int t = 0; t < ctx_len; t++) {
                    scores[t] = expf(scores[t] - max_s);
                    sum_exp += scores[t];
                }
                float inv_sum = (float)(1.0 / (sum_exp > 1e-12 ? sum_exp : 1e-12));

                float *h_out = ao + h * hd;
                for (int t = 0; t < ctx_len; t++) {
                    float w = scores[t] * inv_sum;
                    int p = start_pos + t;
                    int sl = L->is_global ? p : (p % c->sliding_window);
                    const float *v_vec = kv->V[l] + (int64_t)sl * kv_dim + (int64_t)kvh * hd;
                    #pragma omp simd
                    for (int d = 0; d < hd; d++) h_out[d] += w * v_vec[d];
                }
                free(scores);
            }
        }

        w_matmul(xb, attn_out, &L->o_proj, S);
        for (int s = 0; s < S; s++) {
            float *xbs = xb + (int64_t)s * H;
            float *xs = x + (int64_t)s * H;
            apply_rmsnorm(xbs, xbs, L->post_attn_ln, H, c->eps, c->gemma4_exact);
            #pragma omp simd
            for (int i = 0; i < H; i++) xs[i] += xbs[i];
        }

        if (L->has_dense_mlp) {
            for (int s = 0; s < S; s++) {
                apply_rmsnorm(xb + (int64_t)s * H, x + (int64_t)s * H, L->pre_ffw_ln, H, c->eps, c->gemma4_exact);
            }
            w_matmul(gate, xb, &L->gate_proj, S);
            w_matmul(up, xb, &L->up_proj, S);
            int64_t n_act = (int64_t)S * c->inter;
            #pragma omp simd
            for (int64_t i = 0; i < n_act; i++) mlp_act[i] = gelu_tanh(gate[i]) * up[i];
            float *dense_out = (c->n_experts > 0) ? h1 : down;
            w_matmul(dense_out, mlp_act, &L->down_proj, S);
            if (c->gemma4_exact && L->post_ffw_ln_1) {
                for (int s = 0; s < S; s++) {
                    float *hs = dense_out + (int64_t)s * H;
                    rmsnorm_exact(hs, hs, L->post_ffw_ln_1, H, c->eps);
                }
            }
        } else if (h1) {
            memset(h1, 0, (size_t)S * H * sizeof(float));
        }

        if (c->n_experts > 0) {
            int E = c->n_experts;
            int K = c->top_k;
            if (c->gemma4_exact) {
                float inv_sqrt_h = 1.0f / sqrtf((float)H);
                for (int s = 0; s < S; s++) {
                    float *xbs = xb + (int64_t)s * H;
                    const float *xs = x + (int64_t)s * H;
                    rmsnorm_exact(xbs, xs, NULL, H, c->eps);
                    if (L->router_scale) {
                        #pragma omp simd
                        for (int i = 0; i < H; i++) xbs[i] *= L->router_scale[i] * inv_sqrt_h;
                    } else {
                        #pragma omp simd
                        for (int i = 0; i < H; i++) xbs[i] *= inv_sqrt_h;
                    }
                }
            } else {
                for (int s = 0; s < S; s++) {
                    rmsnorm_gemma(xb + (int64_t)s * H, x + (int64_t)s * H, L->pre_ffw_ln, H, c->eps);
                }
            }

            w_matmul(r_logits, xb, &L->router, S);
            memset(down, 0, (size_t)S * H * sizeof(float));

            if (c->gemma4_exact) {
                const float *ln2 = L->pre_ffw_ln_2 ? L->pre_ffw_ln_2 : L->pre_ffw_ln;
                for (int s = 0; s < S; s++) {
                    rmsnorm_exact(xb + (int64_t)s * H, x + (int64_t)s * H, ln2, H, c->eps);
                }
            }

            int n_uniq = 0;
            for (int s = 0; s < S; s++) {
                float *rl = r_logits + (int64_t)s * E;
                float rmax = rl[0];
                for (int e = 1; e < E; e++) if (rl[e] > rmax) rmax = rl[e];
                double rsum = 0.0;
                for (int e = 0; e < E; e++) {
                    rl[e] = expf(rl[e] - rmax);
                    rsum += rl[e];
                }
                float inv = (float)(1.0 / (rsum > 1e-12 ? rsum : 1e-12));
                for (int e = 0; e < E; e++) rl[e] *= inv;

                ExpertPick picks[GEMMA4_MAX_TOPK];
                for (int k_i = 0; k_i < K; k_i++) {
                    int best_e = -1;
                    float best_w = -1.0f;
                    for (int e = 0; e < E; e++) {
                        int used = 0;
                        for (int j = 0; j < k_i; j++) if (picks[j].expert == e) { used = 1; break; }
                        if (!used && rl[e] > best_w) { best_w = rl[e]; best_e = e; }
                    }
                    picks[k_i].expert = rt_router_pick(best_e, k_i, E, l);
                    picks[k_i].weight = (best_e >= 0) ? best_w : (1.0f / (float)K);
                }
                if (c->norm_topk_prob) {
                    float wsum = 0.0f;
                    for (int k_i = 0; k_i < K; k_i++) wsum += picks[k_i].weight;
                    float winv = wsum > 1e-12f ? (1.0f / wsum) : 1.0f;
                    for (int k_i = 0; k_i < K; k_i++) picks[k_i].weight *= winv;
                }
                if (L->per_expert_scale) {
                    for (int k_i = 0; k_i < K; k_i++) {
                        int e = picks[k_i].expert;
                        if (e >= 0 && e < E) picks[k_i].weight *= L->per_expert_scale[e];
                    }
                }

                for (int k_i = 0; k_i < K; k_i++) {
                    int e = picks[k_i].expert;
                    sel_ids[(int64_t)s * K + k_i] = e;
                    sel_w[(int64_t)s * K + k_i] = picks[k_i].weight;
                    int seen = 0;
                    for (int u = 0; u < n_uniq; u++) if (uniq_e[u] == e) { seen = 1; break; }
                    if (!seen) {
                        pkeys[n_uniq].layer = l;
                        pkeys[n_uniq].expert = e;
                        uniq_e[n_uniq++] = e;
                    }
                }
                rt_trace(l, s, sel_ids + (int64_t)s * K, sel_w + (int64_t)s * K, K);
                rt_count(l, sel_ids + (int64_t)s * K, K);
            }

            if (m->expert_store->ops->prefetch) {
                m->expert_store->ops->prefetch(m->expert_store, pkeys, (size_t)n_uniq);
            }

            for (int u = 0; u < n_uniq; u++) {
                int e = uniq_e[u];
                ColiExpertKey key = { .layer = l, .expert = e };
                ColiExpertView ev;
                if (coli_expert_lookup(m->expert_store, key, &ev) != 0) {
                    fprintf(stderr, "Failed to load expert (%d, %d)\n", l, e);
                    exit(1);
                }
                for (int s = 0; s < S; s++) {
                    float rw = 0.0f;
                    int hit = 0;
                    for (int k_i = 0; k_i < K; k_i++) {
                        if (sel_ids[(int64_t)s * K + k_i] == e) {
                            rw += sel_w[(int64_t)s * K + k_i];
                            hit = 1;
                        }
                    }
                    if (!hit) continue;
                    const float *xbs = xb + (int64_t)s * H;
                    cv_matmul(gate, xbs, &ev.gate, 1);
                    cv_matmul(up, xbs, &ev.up, 1);
                    #pragma omp simd
                    for (int i = 0; i < c->moe_inter; i++) mlp_act[i] = gelu_tanh(gate[i]) * up[i];
                    cv_matmul(e_out, mlp_act, &ev.down, 1);
                    float *ds = down + (int64_t)s * H;
                    #pragma omp simd
                    for (int i = 0; i < H; i++) ds[i] += rw * e_out[i];
                }
                coli_expert_release(m->expert_store, &ev);
            }
            rt_trace_end();

            if (c->gemma4_exact && L->post_ffw_ln_2) {
                for (int s = 0; s < S; s++) {
                    float *ds = down + (int64_t)s * H;
                    rmsnorm_exact(ds, ds, L->post_ffw_ln_2, H, c->eps);
                }
            }
            if (L->has_dense_mlp && h1) {
                int64_t tot = (int64_t)S * H;
                #pragma omp simd
                for (int64_t i = 0; i < tot; i++) down[i] += h1[i];
            }
        }

        for (int s = 0; s < S; s++) {
            float *ds = down + (int64_t)s * H;
            float *xs = x + (int64_t)s * H;
            apply_rmsnorm(ds, ds, L->post_ffw_ln, H, c->eps, c->gemma4_exact);
            if (c->gemma4_exact) {
                float ls = L->layer_scalar;
                #pragma omp simd
                for (int i = 0; i < H; i++) xs[i] = (xs[i] + ds[i]) * ls;
            } else {
                #pragma omp simd
                for (int i = 0; i < H; i++) xs[i] += ds[i];
            }
        }
    }

    /* Final norm + LM head on last token */
    apply_rmsnorm(xb, x + (int64_t)(S - 1) * H, m->final_norm, H, c->eps, c->gemma4_exact);
    w_matmul(logits, xb, &m->lm_head, 1);
    if (c->final_softcap > 0.0f) {
        #pragma omp simd
        for (int i = 0; i < c->vocab; i++) {
            logits[i] = c->final_softcap * tanhf(logits[i] / c->final_softcap);
        }
    }

    free(pkeys); free(uniq_e); free(sel_w); free(sel_ids); free(r_logits);
    free(e_out); free(h1); free(down); free(mlp_act); free(up); free(gate);
    free(attn_out); free(v); free(k); free(q); free(xb); free(x);
}

static void free_gemma4_model(Model *m) {
    if (!m) return;
    if (m->expert_store && m->expert_store->ops && m->expert_store->ops->destroy) {
        m->expert_store->ops->destroy(m->expert_store);
        m->expert_store = NULL;
    }
    if (m->slots) {
        for (int s = 0; s < m->n_slots; s++) {
            for (int l = 0; l < m->c.n_layers; l++) {
                free(m->slots[s].K[l]);
                free(m->slots[s].V[l]);
            }
            free(m->slots[s].K);
            free(m->slots[s].V);
            kv_prefix_free(&m->slots[s].prefix);
        }
        free(m->slots);
    }
    if (m->L) {
        for (int l = 0; l < m->c.n_layers; l++) {
            Layer *L = &m->L[l];
            free(L->in_ln); free(L->post_attn_ln); free(L->pre_ffw_ln); free(L->post_ffw_ln);
            free(L->post_ffw_ln_1); free(L->pre_ffw_ln_2); free(L->post_ffw_ln_2);
            free(L->q_norm); free(L->k_norm);
            free(L->router_scale); free(L->per_expert_scale);
            free_weight(&L->q_proj); free_weight(&L->k_proj);
            free_weight(&L->v_proj); free_weight(&L->o_proj);
            free_weight(&L->gate_proj); free_weight(&L->up_proj); free_weight(&L->down_proj);
            free_weight(&L->router);
        }
        free(m->L);
    }
    free(m->final_norm);
    if (!m->c.tied_head) free_weight(&m->lm_head);
    free_weight(&m->embed);
    free(m->c.layer_is_global);
    st_destroy(&m->S);
    rt_destroy();
}

/* ---------- SERVE=1 wire protocol ---------- */
typedef struct {
    char id[COLI_SERVE_ID_CAP];
    int slot;
    int max_tok;
    float temp, top_p;
    char *payload;
    int plen;
} G4ServeReq;

#define G4_SRV_QMAX 16
static G4ServeReq g_sq[G4_SRV_QMAX];
static int g_sqn = 0;

static const ColiServeWireProfile g4_wire = {
    .max_header_bytes = 4096,
    .max_payload_bytes = 1u << 22,
    .max_extension_bytes = 65536,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 1,
    .allow_extension_bytes = 1,
    .allow_prefix_hint = 1,
};

static int serve_read_cmd(FILE *in, FILE *out, const char *cur_id) {
    ColiServeCommand cmd;
    ColiServeReadResult res = coli_serve_read_command(in, &g4_wire, &cmd);
    if (res == COLI_SERVE_READ_EOF || res == COLI_SERVE_READ_BAD_FRAME) return -1;
    if (res == COLI_SERVE_READ_NOMEM) {
        coli_serve_write_error(out, cmd.id, "out of memory");
        coli_serve_command_dispose(&cmd);
        return -1;
    }
    if (res == COLI_SERVE_READ_BAD_REQUEST) {
        if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT || cmd.kind == COLI_SERVE_COMMAND_IMAGE) {
            coli_serve_write_error(out, cmd.id, "bad request header");
        }
        coli_serve_command_dispose(&cmd);
        return 0;
    }
    if (res != COLI_SERVE_READ_OK) {
        coli_serve_command_dispose(&cmd);
        return 0;
    }
    if (cmd.kind == COLI_SERVE_COMMAND_CANCEL || cmd.kind == COLI_SERVE_COMMAND_STOP) {
        int hit = cur_id && !strcmp(cmd.id, cur_id);
        coli_serve_command_dispose(&cmd);
        return hit ? 1 : 0;
    }
    if (cmd.kind == COLI_SERVE_COMMAND_IMAGE) {
        coli_serve_write_error(out, cmd.id, "image input not supported");
        coli_serve_command_dispose(&cmd);
        return 0;
    }
    if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
        if (g_sqn < G4_SRV_QMAX) {
            G4ServeReq *q = &g_sq[g_sqn++];
            snprintf(q->id, sizeof(q->id), "%s", cmd.id);
            q->slot = cmd.slot;
            q->max_tok = cmd.max_tokens;
            q->temp = cmd.temperature;
            q->top_p = cmd.top_p;
            q->payload = (char *)coli_serve_command_take_payload(&cmd);
            q->plen = (int)cmd.payload_bytes;
        } else {
            coli_serve_write_error(out, cmd.id, "queue full");
        }
    }
    coli_serve_command_dispose(&cmd);
    return 0;
}

static int serve_one(Model *m, Tok *T, G4ServeReq *q, float *logits) {
    Cfg *c = &m->c;
    if (q->slot < 0 || q->slot >= m->n_slots) {
        coli_serve_write_error(stdout, q->id, "invalid cache slot");
        return 0;
    }
    int cap = q->plen + 32;
    int *ids = (int *)xcalloc((size_t)cap, sizeof(int));
    int np = tok_encode(T, q->payload, q->plen, ids, cap);
    if (np <= 0) {
        coli_serve_write_error(stdout, q->id, "empty prompt");
        free(ids);
        return 0;
    }
    if (np >= c->max_t) {
        char msg[128];
        snprintf(msg, sizeof(msg), "prompt exceeds max_t (%d >= %d)", np, c->max_t);
        coli_serve_write_error(stdout, q->id, msg);
        free(ids);
        return 0;
    }
    int max_tok = q->max_tok;
    if (np + max_tok > c->max_t) {
        max_tok = c->max_t - np;
    }

    KVSlot *kv = &m->slots[q->slot];
    int pos0 = kv_prefix_reuse(&kv->prefix, ids, np);
    if (pos0 == 0) kv_prefix_clear(&kv->prefix);

    coli_serve_write_accept(stdout, q->id, np);

    g_temp = q->temp;
    g_nuc = q->top_p;
    double t0 = now_s();

    ColiExpertStoreStats st0 = {0}, st1 = {0};
    if (m->expert_store && m->expert_store->ops->stats) {
        m->expert_store->ops->stats(m->expert_store, &st0);
    }

    gemma4_forward_batch(m, q->slot, ids + pos0, np - pos0, pos0, logits);
    kv_prefix_record(&kv->prefix, ids + pos0, pos0, np - pos0);

    int hist_len = np;
    int gen = 0, limited = 1, cancelled = 0, input_eof = 0;
    char piece[512];

    for (int s = 0; s < max_tok && !cancelled; s++) {
        int nt = pick_tok(logits, c->vocab, -1);
        if (is_stop(nt)) { limited = 0; break; }
        int nb = tok_decode(T, &nt, 1, piece, (int)sizeof(piece) - 1);
        if (nb > 0) coli_serve_write_data(stdout, q->id, piece, (size_t)nb);
        gen++;

        while (!input_eof && coli_stdin_readable()) {
            int r = serve_read_cmd(stdin, stdout, q->id);
            if (r < 0) { input_eof = 1; break; }
            if (r > 0) { cancelled = 1; limited = 0; }
        }
        if (cancelled || s == max_tok - 1 || hist_len >= c->max_t) break;

        gemma4_forward_batch(m, q->slot, &nt, 1, hist_len, logits);
        kv_prefix_record(&kv->prefix, &nt, hist_len, 1);
        hist_len++;
    }

    double dt = now_s() - t0;
    double hit_pct = 0.0;
    if (m->expert_store && m->expert_store->ops->stats) {
        m->expert_store->ops->stats(m->expert_store, &st1);
        uint64_t req = st1.requests - st0.requests;
        uint64_t hits = st1.hits - st0.hits;
        if (req > 0) hit_pct = 100.0 * (double)hits / (double)req;
    }

    ColiServeDone done = {
        .completion_tokens = gen,
        .tokens_per_second = dt > 0.0 ? (double)gen / dt : 0.0,
        .cache_hit_percent = hit_pct,
        .rss_gb = rss_gb(),
        .prompt_tokens = np,
        .length_limited = limited,
    };
    coli_serve_write_done(stdout, q->id, &done);
    free(ids);
    return input_eof ? -1 : 0;
}

static void serve_loop(Model *m, Tok *T, float *logits) {
    coli_serve_stdio_init();
    int eot_id = tok_id_of(T, "<end_of_turn>");
    if (eot_id < 0) eot_id = tok_id_of(T, "<turn|>");
    int eos_id = tok_id_of(T, "<eos>");
    if (eos_id >= 0) add_stop_id(&m->c, eos_id);
    if (eot_id >= 0) add_stop_id(&m->c, eot_id);
    stops_arm_tok(&m->c, m->c.n_stop > 0 ? m->c.stop_ids[0] : eos_id, NULL);
    /* Gemma 4 has no tool-call parser; retain <end_of_turn>/<turn|> in SERVE_BATCH=1 so turns stop cleanly. */
    if (eot_id >= 0 && !is_stop(eot_id) && g_nstop < 64) g_stop[g_nstop++] = eot_id;
    coli_serve_write_ready(stdout, rss_gb());

    for (;;) {
        while (!g_sqn) {
            if (serve_read_cmd(stdin, stdout, NULL) < 0) return;
        }
        G4ServeReq q = g_sq[0];
        memmove(g_sq, g_sq + 1, (size_t)(--g_sqn) * sizeof(G4ServeReq));
        int fatal = serve_one(m, T, &q, logits);
        free(q.payload);
        if (fatal < 0) return;
    }
}

/* ---------- main entrypoint ---------- */
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    const char *model_dir = NULL;
    const char *prompt_arg = NULL;
    const char *dump_logits_path = NULL;
    const char *dump_tokens_path = NULL;
    int max_tokens = 256;
    int greedy_set = 0;
    int expert_cap = 16;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_arg = argv[++i];
        else if (strcmp(argv[i], "--greedy") == 0 && i + 1 < argc) {
            max_tokens = coli_arg_int(argv[++i], "greedy");
            greedy_set = 1;
        } else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-tokens") == 0 && i + 1 < argc) {
            dump_tokens_path = argv[++i];
        } else if (coli_parse_int(argv[i], &expert_cap)) {
            /* positional cap argument from gateway / launcher */
        } else if (!model_dir && argv[i][0] != '-') {
            model_dir = argv[i];
        }
    }

    if (!model_dir) model_dir = getenv("SNAP");
    if (!model_dir) model_dir = getenv("MODEL_DIR");
    if (!model_dir) {
        fprintf(stderr, "Usage: %s --model <dir> [--prompt <text>] [--greedy <n>] [--dump-logits <path>]\n", argv[0]);
        return 1;
    }

    coli_omp_tune_threads("gemma4");

    int is_serve = (getenv("SERVE") && getenv("SERVE")[0] == '1');
    int is_chat = (getenv("CHAT") && atoi(getenv("CHAT")) == 1);
    int n_slots = 1;
    if (is_serve && getenv("KV_SLOTS")) {
        n_slots = atoi(getenv("KV_SLOTS"));
        if (n_slots < 1) n_slots = 1;
        if (n_slots > GEMMA4_MAX_SLOTS) n_slots = GEMMA4_MAX_SLOTS;
    }
    int expert_drop = getenv("EXPERT_DROP") ? atoi(getenv("EXPERT_DROP")) : 0;

    static Model m;
    memset(&m, 0, sizeof(m));
    load_gemma4_model(&m, model_dir, n_slots, expert_cap, expert_drop);

    float *logits = falloc(m.c.vocab);

    Tok tok;
    memset(&tok, 0, sizeof(tok));
    char tok_path[1024];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
    tok_load(&tok, tok_path);

    if (is_serve) {
        serve_loop(&m, &tok, logits);
        const char *up = getenv("COLI_USAGE");
        if (up && *up && m.c.n_experts > 0) rt_save(up, 0);
        free(logits);
        tok_free(&tok);
        free_gemma4_model(&m);
        return 0;
    }

    /* Arm stop tokens for CHAT / CLI (only eos_token_id and <end_of_turn>/<turn|>, never <bos>/<pad>/<unk>) */
    int eos_id = tok_id_of(&tok, "<eos>");
    int eot_id = tok_id_of(&tok, "<end_of_turn>");
    if (eot_id < 0) eot_id = tok_id_of(&tok, "<turn|>");
    if (eos_id >= 0) add_stop_id(&m.c, eos_id);
    if (eot_id >= 0) add_stop_id(&m.c, eot_id);
    stops_arm_tok(&m.c, m.c.n_stop > 0 ? m.c.stop_ids[0] : eos_id, NULL);

    if (getenv("COLI_TEMP")) g_temp = (float)atof(getenv("COLI_TEMP"));
    else if (getenv("TEMP") && *getenv("TEMP")) {
        char *tend = NULL;
        double tv = strtod(getenv("TEMP"), &tend);
        if (tend != getenv("TEMP") && *tend == '\0') g_temp = (float)tv;
    }
    if (getenv("NUCLEUS")) g_nuc = (float)atof(getenv("NUCLEUS"));
    if (greedy_set) g_temp = 0.0f;

    if (is_chat) {
        fprintf(stderr, "Colibri Gemma 4 Interactive Engine (RAM: %.2f GB, Max Context: %d, Experts: %d)\n",
                rss_gb(), m.c.max_t, m.c.n_experts);
        char line[4096];
        int pos = 0;

        while (1) {
            printf("\n> ");
            if (!fgets(line, sizeof(line), stdin)) break;
            line[strcspn(line, "\r\n")] = 0;
            if (strcmp(line, ":q") == 0 || strcmp(line, "exit") == 0) break;
            if (strcmp(line, ":reset") == 0) {
                pos = 0;
                kv_prefix_clear(&m.slots[0].prefix);
                printf("Context reset.\n");
                continue;
            }

            char formatted[8192];
            int use_g4_turn = (tok_id_of(&tok, "<|turn>") >= 0);
            snprintf(formatted, sizeof(formatted),
                     use_g4_turn ? "<|turn>user\n%s<turn|>\n<|turn>model\n"
                                 : "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n",
                     line);

            int prompt_tokens[4096];
            int n_tokens = tok_encode(&tok, formatted, (int)strlen(formatted), prompt_tokens, 4096);
            if (n_tokens <= 0 || pos + n_tokens >= m.c.max_t) {
                fprintf(stderr, "Context limit reached.\n");
                break;
            }

            gemma4_forward_batch(&m, 0, prompt_tokens, n_tokens, pos, logits);
            pos += n_tokens;

            int cur_tok = pick_tok(logits, m.c.vocab, -1);
            int gen_count = 0;
            while (gen_count < max_tokens && pos < m.c.max_t) {
                if (is_stop(cur_tok)) break;
                char piece[512];
                int plen = tok_decode(&tok, &cur_tok, 1, piece, (int)sizeof(piece));
                if (plen > 0) fwrite(piece, 1, (size_t)plen, stdout);

                gemma4_forward_batch(&m, 0, &cur_tok, 1, pos++, logits);
                cur_tok = pick_tok(logits, m.c.vocab, -1);
                gen_count++;
            }
            printf("\n");
        }
    } else if (prompt_arg) {
        int cap = (int)strlen(prompt_arg) + 64;
        int *prompt_tokens = (int *)xcalloc((size_t)cap, sizeof(int));
        int n_tokens = tok_encode(&tok, prompt_arg, (int)strlen(prompt_arg), prompt_tokens, cap);
        if (n_tokens == 0 && strcmp(prompt_arg, "<bos>") == 0) {
            prompt_tokens[0] = m.c.bos_id;
            n_tokens = 1;
        } else if (m.c.bos_id >= 0 && n_tokens > 0 && prompt_tokens[0] != m.c.bos_id && n_tokens + 1 < cap) {
            memmove(prompt_tokens + 1, prompt_tokens, (size_t)n_tokens * sizeof(int));
            prompt_tokens[0] = m.c.bos_id;
            n_tokens++;
        }
        if (n_tokens <= 0) {
            fprintf(stderr, "Empty prompt tokens\n");
            free(prompt_tokens);
            free(logits);
            tok_free(&tok);
            free_gemma4_model(&m);
            return 1;
        }

        double t_pre0 = now_s();
        gemma4_forward_batch(&m, 0, prompt_tokens, n_tokens, 0, logits);
        double t_prefill = now_s() - t_pre0;

        if (dump_logits_path) {
            FILE *df = fopen(dump_logits_path, "wb");
            if (!df) {
                perror(dump_logits_path);
                free(prompt_tokens);
                free(logits);
                tok_free(&tok);
                free_gemma4_model(&m);
                return 1;
            }
            fwrite(logits, sizeof(float), (size_t)m.c.vocab, df);
            fclose(df);
        }

        int pos = n_tokens;
        int gen_count = 0;
        int *gen_ids = dump_tokens_path ? (int *)xcalloc((size_t)(max_tokens > 0 ? max_tokens : 1), sizeof(int)) : NULL;
        double t_dec0 = now_s();
        int cur_tok = greedy_set ? argmax_v(logits, m.c.vocab) : pick_tok(logits, m.c.vocab, -1);
        while (gen_count < max_tokens && pos < m.c.max_t) {
            if (!dump_tokens_path && is_stop(cur_tok)) break;
            if (gen_ids) gen_ids[gen_count] = cur_tok;
            char piece[512];
            int plen = tok_decode(&tok, &cur_tok, 1, piece, (int)sizeof(piece));
            if (plen > 0) fwrite(piece, 1, (size_t)plen, stdout);
            gen_count++;
            if (gen_count >= max_tokens || pos >= m.c.max_t) break;

            gemma4_forward_batch(&m, 0, &cur_tok, 1, pos++, logits);
            cur_tok = greedy_set ? argmax_v(logits, m.c.vocab) : pick_tok(logits, m.c.vocab, -1);
        }
        double t_decode = now_s() - t_dec0;
        printf("\n");
        if (greedy_set) {
            fprintf(stderr, "[perf] prefill %d tok in %.2fs | decode %d tok in %.2fs (%.2f tok/s) | RSS %.2f GB\n",
                    n_tokens, t_prefill, gen_count, t_decode,
                    t_decode > 0.0 ? (double)gen_count / t_decode : 0.0, rss_gb());
        }
        if (dump_tokens_path) {
            FILE *tf = fopen(dump_tokens_path, "w");
            if (!tf) {
                perror(dump_tokens_path);
                free(gen_ids);
                free(prompt_tokens);
                free(logits);
                tok_free(&tok);
                free_gemma4_model(&m);
                return 1;
            }
            fputc('[', tf);
            for (int i = 0; i < gen_count; i++) {
                if (i > 0) fputs(", ", tf);
                fprintf(tf, "%d", gen_ids[i]);
            }
            fputs("]\n", tf);
            fclose(tf);
        }
        free(gen_ids);
        free(prompt_tokens);
    }

    const char *up = getenv("COLI_USAGE");
    if (up && *up && m.c.n_experts > 0) rt_save(up, 0);

    free(logits);
    tok_free(&tok);
    free_gemma4_model(&m);
    return 0;
}
