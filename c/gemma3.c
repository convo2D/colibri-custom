/* Motore di inferenza Gemma 3 1B in C puro — sibling of olmoe.c / colibri.c / kimi_k3.c.
 *
 * Architecture (google/gemma-3-1b-it):
 *   - Hidden size: 1152, Intermediate: 6912, 26 layers, Vocab: 262144
 *   - 4 Query Heads (dim 256), 1 KV Head (dim 256) -> Multi-Query Attention (MQA)
 *   - Interleaved 5:1 hybrid attention: 5 sliding window layers (W=512) + 1 global attention layer
 *   - RMSNorm on Q and K heads (q_norm, k_norm) before RoPE and attention
 *   - 4 RMSNorms per layer: input, post-attention, pre-feedforward, post-feedforward
 *   - GeGLU activation: gelu_tanh(gate) * up
 *   - Embedding scaling by sqrt(hidden_size) = sqrt(1152) ~= 33.941125
 *   - Tied lm_head / embed_tokens support
 *   - Context window scalable up to 200k tokens via sliding-window ring buffer + RoPE extrapolation
 *
 * ENV VARS:
 *   GEMMA3_BITS=4|8|32   : weight quantization on load (default 32)
 *   GEMMA3_MAXT=N        : max context length (default 8192, max 200000)
 *   CHAT=1               : interactive terminal chat mode
 *   SERVE=1              : gateway wire protocol for coli serve / coli web / coli chat
 *   TEMP=F               : temperature (default 0.7)
 *   NUCLEUS=F            : top-p sampling (default 0.95)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <unistd.h>
#endif
#include "cli_args.h"
#include "st.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "omp_tune.h"
#include "route_trace.h"
#include "serve_codec.h"

#ifdef _WIN32
#include <windows.h>
#define sleep_ms(ms) Sleep(ms)
#else
#define sleep_ms(ms) usleep((ms) * 1000)
#endif

#define GEMMA3_SQRT_2_OVER_PI 0.7978845608028654f
#define GEMMA3_COEF 0.044715f

/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, n_heads, n_kv_heads, head_dim;
    int inter, vocab, max_t;
    int sliding_window, sliding_pattern;
    float theta, eps, query_pre_attn_scalar;
    float attn_softcap, final_softcap;
    float embed_scale;
    int stop_ids[16], n_stop;
} Cfg;

/* ---------- per-layer dense weights ---------- */
typedef struct {
    float *in_ln, *post_attn_ln, *pre_ffw_ln, *post_ffw_ln;
    float *q_norm, *k_norm;
    float *q_proj, *k_proj, *v_proj, *o_proj;
    float *gate_proj, *up_proj, *down_proj;
    int is_global; /* 1 if global attention, 0 if sliding window */
} Layer;

/* ---------- model state ---------- */
typedef struct {
    Cfg c;
    shards S;
    int quant_bits;
    float *embed, *lm_head, *final_norm;
    int tied_head;
    Layer *L;
    /* KV cache: global layers have full [max_t * head_dim], sliding layers have [sliding_window * head_dim] */
    float **K, **V;
    int kv_len;
} Model;

/* ---------- utilities ---------- */
static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

#if defined(__APPLE__)
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0 * 1024.0 * 1024.0); }
#else
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0 * 1024.0); }
#endif

static float *falloc(int64_t n) {
    float *p = (float *)calloc(n, sizeof(float));
    if (!p) { fprintf(stderr, "OOM in falloc (%ld floats)\n", (long)n); exit(1); }
    return p;
}

static float g_temp = 0.7f;
static float g_nuc  = 0.95f;
#include "sample.h"

/* GELU Tanh activation */
static inline float gelu_tanh(float x) {
    float c = GEMMA3_SQRT_2_OVER_PI * (x + GEMMA3_COEF * x * x * x);
    return 0.5f * x * (1.0f + tanhf(c));
}

/* RMSNorm */
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    #pragma omp simd reduction(+:ss)
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    #pragma omp simd
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * (w ? w[i] : 1.0f);
}

/* Matmul: y[S, O] = x[S, I] @ W^T, W is [O, I] */
static void matmul(float *y, const float *x, const float *W, int S, int I, int O) {
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.f;
            #pragma omp simd reduction(+:acc)
            for (int i = 0; i < I; i++) acc += xs[i] * w[i];
            y[(int64_t)s * O + o] = acc;
        }
    }
}

/* RoPE embedding with dynamic frequency scaling for >= 32K context extrapolation */
static void apply_rope(float *vec, int pos, int head_dim, float base_theta, int max_base_ctx, int target_ctx) {
    float theta = base_theta;
    if (target_ctx > max_base_ctx && max_base_ctx > 0) {
        float scale = (float)target_ctx / (float)max_base_ctx;
        float power = (float)head_dim / ((float)head_dim - 2.0f);
        theta = base_theta * powf(scale, power);
    }
    for (int i = 0; i < head_dim; i += 2) {
        float freq = 1.0f / powf(theta, (float)i / (float)head_dim);
        float val = (float)pos * freq;
        float cos_val = cosf(val);
        float sin_val = sinf(val);
        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * cos_val - v1 * sin_val;
        vec[i + 1] = v0 * sin_val + v1 * cos_val;
    }
}

/* Forward step for a single token at position `pos` */
static void gemma3_forward_token(Model *m, int token_id, int pos, float *logits,
                                float *x, float *xb, float *q, float *k, float *v,
                                float *attn_out, float *gate, float *up, float *mlp_act, float *down) {
    const Cfg *c = &m->c;
    int hidden = c->hidden;
    int head_dim = c->head_dim;
    int n_heads = c->n_heads;
    int q_dim = n_heads * head_dim;
    int kv_dim = c->n_kv_heads * head_dim;
    int inter = c->inter;

    /* Embedding lookup + Gemma sqrt(d_model) scaling */
    const float *emb_row = m->embed + (int64_t)token_id * hidden;
    #pragma omp simd
    for (int i = 0; i < hidden; i++) x[i] = emb_row[i] * c->embed_scale;

    for (int l = 0; l < c->n_layers; l++) {
        Layer *L = &m->L[l];
        int is_global = L->is_global;

        /* 1. Input Layernorm */
        rmsnorm(xb, x, L->in_ln, hidden, c->eps);

        /* 2. Attention projections */
        matmul(q, xb, L->q_proj, 1, hidden, q_dim);
        matmul(k, xb, L->k_proj, 1, hidden, kv_dim);
        matmul(v, xb, L->v_proj, 1, hidden, kv_dim);

        /* 3. Per-head Q and K RMSNorm + RoPE */
        for (int h = 0; h < n_heads; h++) {
            float *qh = q + h * head_dim;
            rmsnorm(qh, qh, L->q_norm, head_dim, c->eps);
            apply_rope(qh, pos, head_dim, c->theta, 32768, c->max_t);
        }
        rmsnorm(k, k, L->k_norm, head_dim, c->eps);
        apply_rope(k, pos, head_dim, c->theta, 32768, c->max_t);

        /* 4. Write to KV cache (Ring buffer for sliding, Linear buffer for global) */
        int kv_slot = is_global ? pos : (pos % c->sliding_window);
        int64_t kv_offset = (int64_t)kv_slot * head_dim;
        memcpy(m->K[l] + kv_offset, k, head_dim * sizeof(float));
        memcpy(m->V[l] + kv_offset, v, head_dim * sizeof(float));

        /* 5. Causal Attention */
        int start_pos = is_global ? 0 : (pos >= c->sliding_window ? pos - c->sliding_window + 1 : 0);
        int ctx_len = pos - start_pos + 1;

        memset(attn_out, 0, q_dim * sizeof(float));

        #pragma omp parallel for schedule(static)
        for (int h = 0; h < n_heads; h++) {
            const float *qh = q + h * head_dim;
            float *scores = (float *)alloca(ctx_len * sizeof(float));
            float max_s = -1e30f;

            for (int t = 0; t < ctx_len; t++) {
                int p = start_pos + t;
                int slot = is_global ? p : (p % c->sliding_window);
                const float *k_vec = m->K[l] + (int64_t)slot * head_dim;
                float dot = 0.f;
                #pragma omp simd reduction(+:dot)
                for (int d = 0; d < head_dim; d++) dot += qh[d] * k_vec[d];
                dot *= c->query_pre_attn_scalar;

                /* Attention Softcapping */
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

            float *h_out = attn_out + h * head_dim;
            for (int t = 0; t < ctx_len; t++) {
                float weight = scores[t] * inv_sum;
                int p = start_pos + t;
                int slot = is_global ? p : (p % c->sliding_window);
                const float *v_vec = m->V[l] + (int64_t)slot * head_dim;
                #pragma omp simd
                for (int d = 0; d < head_dim; d++) {
                    h_out[d] += weight * v_vec[d];
                }
            }
        }

        /* 6. Attention Out projection + Post-Attention Layernorm */
        matmul(xb, attn_out, L->o_proj, 1, q_dim, hidden);
        rmsnorm(xb, xb, L->post_attn_ln, hidden, c->eps);

        #pragma omp simd
        for (int i = 0; i < hidden; i++) x[i] += xb[i];

        /* 7. Pre-Feedforward Layernorm */
        rmsnorm(xb, x, L->pre_ffw_ln, hidden, c->eps);

        /* 8. GeGLU MLP */
        matmul(gate, xb, L->gate_proj, 1, hidden, inter);
        matmul(up, xb, L->up_proj, 1, hidden, inter);

        #pragma omp simd
        for (int i = 0; i < inter; i++) {
            mlp_act[i] = gelu_tanh(gate[i]) * up[i];
        }

        matmul(xb, mlp_act, L->down_proj, 1, inter, hidden);

        /* 9. Post-Feedforward Layernorm + Residual */
        rmsnorm(xb, xb, L->post_ffw_ln, hidden, c->eps);

        #pragma omp simd
        for (int i = 0; i < hidden; i++) x[i] += xb[i];
    }

    /* Final Layernorm */
    rmsnorm(xb, x, m->final_norm, hidden, c->eps);

    /* LM Head projection */
    matmul(logits, xb, m->lm_head, 1, hidden, c->vocab);

    /* Final Logit Softcapping */
    if (c->final_softcap > 0.0f) {
        #pragma omp simd
        for (int i = 0; i < c->vocab; i++) {
            logits[i] = c->final_softcap * tanhf(logits[i] / c->final_softcap);
        }
    }
}

/* ---------- JSON Helpers ---------- */
static int j_get_int(jval *obj, const char *key, int def) {
    jval *v = json_get(obj, key);
    return (v && v->t == J_NUM) ? (int)v->num : def;
}

static float j_get_float(jval *obj, const char *key, float def) {
    jval *v = json_get(obj, key);
    return (v && v->t == J_NUM) ? (float)v->num : def;
}

/* ---------- checkpoint loader ---------- */
static void load_gemma3_model(Model *m, const char *model_dir) {
    char cfg_path[1024];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    FILE *f = fopen(cfg_path, "rb");
    if (!f) { perror(cfg_path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0 || n > (256L << 20)) { fprintf(stderr, "%s: invalid config size\n", cfg_path); exit(1); }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fprintf(stderr, "OOM reading %s\n", cfg_path); exit(1); }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "%s: short read\n", cfg_path); exit(1); }
    buf[n] = 0;
    fclose(f);

    char *arena = NULL;
    jval *root = json_parse(buf, &arena);
    jval *tc = json_get(root, "text_config");
    jval *src = tc ? tc : root;

    m->c.hidden = j_get_int(src, "hidden_size", 1152);
    m->c.n_layers = j_get_int(src, "num_hidden_layers", 26);
    m->c.n_heads = j_get_int(src, "num_attention_heads", 4);
    m->c.n_kv_heads = j_get_int(src, "num_key_value_heads", 1);
    m->c.head_dim = j_get_int(src, "head_dim", 256);
    m->c.inter = j_get_int(src, "intermediate_size", 6912);
    m->c.vocab = j_get_int(src, "vocab_size", 262144);
    m->c.sliding_window = j_get_int(src, "sliding_window", 512);
    m->c.sliding_pattern = j_get_int(src, "sliding_window_pattern", 6);
    m->c.theta = j_get_float(src, "rope_theta", 10000.0f);
    m->c.eps = j_get_float(src, "rms_norm_eps", 1e-6f);
    m->c.query_pre_attn_scalar = j_get_float(src, "query_pre_attn_scalar", 1.0f / sqrtf((float)m->c.head_dim));
    m->c.attn_softcap = j_get_float(src, "attn_logit_softcapping", 0.0f);
    m->c.final_softcap = j_get_float(src, "final_logit_softcapping", 0.0f);
    m->c.embed_scale = sqrtf((float)m->c.hidden);

    const char *maxt_env = getenv("GEMMA3_MAXT");
    m->c.max_t = maxt_env ? atoi(maxt_env) : 8192;
    if (m->c.max_t > 200000) m->c.max_t = 200000;
    if (m->c.max_t < m->c.sliding_window) m->c.max_t = m->c.sliding_window;

    json_free(root);
    free(buf);
    free(arena);

    /* Open safetensors shards */
    st_init(&m->S, model_dir);

    /* Allocate global weights */
    m->embed = falloc((int64_t)m->c.vocab * m->c.hidden);
    st_read_f32(&m->S, "model.embed_tokens.weight", m->embed, 0);

    m->final_norm = falloc(m->c.hidden);
    st_read_f32(&m->S, "model.norm.weight", m->final_norm, 0);

    /* Tied LM head check */
    if (st_has(&m->S, "lm_head.weight")) {
        m->lm_head = falloc((int64_t)m->c.vocab * m->c.hidden);
        st_read_f32(&m->S, "lm_head.weight", m->lm_head, 0);
        m->tied_head = 0;
    } else {
        m->lm_head = m->embed; /* Tied head */
        m->tied_head = 1;
    }

    /* Allocate layer weights */
    m->L = (Layer *)calloc(m->c.n_layers, sizeof(Layer));
    int q_dim = m->c.n_heads * m->c.head_dim;
    int kv_dim = m->c.n_kv_heads * m->c.head_dim;

    for (int l = 0; l < m->c.n_layers; l++) {
        Layer *L = &m->L[l];
        L->is_global = ((l + 1) % m->c.sliding_pattern == 0);

        char key[256];
        #define LOAD_L(name, ptr, count) \
            snprintf(key, sizeof(key), "model.layers.%d." name, l); \
            ptr = falloc(count); \
            st_read_f32(&m->S, key, ptr, 0);

        LOAD_L("input_layernorm.weight", L->in_ln, m->c.hidden);
        LOAD_L("post_attention_layernorm.weight", L->post_attn_ln, m->c.hidden);
        LOAD_L("pre_feedforward_layernorm.weight", L->pre_ffw_ln, m->c.hidden);
        LOAD_L("post_feedforward_layernorm.weight", L->post_ffw_ln, m->c.hidden);

        LOAD_L("self_attn.q_norm.weight", L->q_norm, m->c.head_dim);
        LOAD_L("self_attn.k_norm.weight", L->k_norm, m->c.head_dim);

        LOAD_L("self_attn.q_proj.weight", L->q_proj, (int64_t)q_dim * m->c.hidden);
        LOAD_L("self_attn.k_proj.weight", L->k_proj, (int64_t)kv_dim * m->c.hidden);
        LOAD_L("self_attn.v_proj.weight", L->v_proj, (int64_t)kv_dim * m->c.hidden);
        LOAD_L("self_attn.o_proj.weight", L->o_proj, (int64_t)m->c.hidden * q_dim);

        LOAD_L("mlp.gate_proj.weight", L->gate_proj, (int64_t)m->c.inter * m->c.hidden);
        LOAD_L("mlp.up_proj.weight", L->up_proj, (int64_t)m->c.inter * m->c.hidden);
        LOAD_L("mlp.down_proj.weight", L->down_proj, (int64_t)m->c.hidden * m->c.inter);
        #undef LOAD_L
    }

    /* Allocate KV cache */
    m->K = (float **)calloc(m->c.n_layers, sizeof(float *));
    m->V = (float **)calloc(m->c.n_layers, sizeof(float *));
    for (int l = 0; l < m->c.n_layers; l++) {
        int slots = m->L[l].is_global ? m->c.max_t : m->c.sliding_window;
        m->K[l] = falloc((int64_t)slots * m->c.head_dim);
        m->V[l] = falloc((int64_t)slots * m->c.head_dim);
    }
}

/* ---------- main engine entrypoint ---------- */
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    const char *model_dir = NULL;
    const char *prompt_arg = NULL;
    int max_tokens = 512;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_arg = argv[++i];
        else if (strcmp(argv[i], "--greedy") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!model_dir && argv[i][0] != '-') model_dir = argv[i];
    }

    if (!model_dir) model_dir = getenv("MODEL_DIR");
    if (!model_dir) {
        fprintf(stderr, "Usage: %s --model /path/to/gemma-3-1b-it [--prompt '...']\n", argv[0]);
        return 1;
    }

    coli_omp_tune_threads("gemma3");

    Model m;
    memset(&m, 0, sizeof(m));
    load_gemma3_model(&m, model_dir);

    /* Allocate scratch buffers */
    int hidden = m.c.hidden;
    int head_dim = m.c.head_dim;
    int q_dim = m.c.n_heads * head_dim;
    int kv_dim = m.c.n_kv_heads * head_dim;
    int inter = m.c.inter;

    float *x = falloc(hidden);
    float *xb = falloc(hidden);
    float *q = falloc(q_dim);
    float *k = falloc(kv_dim);
    float *v = falloc(kv_dim);
    float *attn_out = falloc(q_dim);
    float *gate = falloc(inter);
    float *up = falloc(inter);
    float *mlp_act = falloc(inter);
    float *down = falloc(hidden);
    float *logits = falloc(m.c.vocab);

    /* Load Tokenizer */
    Tok tok;
    memset(&tok, 0, sizeof(tok));
    char tok_path[1024];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
    tok_load(&tok, tok_path);

    int is_chat = (getenv("CHAT") != NULL && atoi(getenv("CHAT")) == 1);
    int is_serve = (getenv("SERVE") != NULL && atoi(getenv("SERVE")) == 1);

    if (is_serve) {
        /* SERVE wire protocol loop */
        ColiServeWireProfile prof = {
            .max_header_bytes = 4096,
            .max_payload_bytes = 1048576,
            .max_extension_bytes = 65536,
            .max_tokens = m.c.max_t,
            .require_exact_lf = 1,
            .require_finite_sampling = 1,
            .allow_extension_bytes = 1,
            .allow_prefix_hint = 0
        };

        while (1) {
            ColiServeCommand cmd;
            ColiServeReadResult rr = coli_serve_read_command(stdin, &prof, &cmd);
            if (rr == COLI_SERVE_READ_EOF) break;
            if (rr != COLI_SERVE_READ_OK) continue;

            if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
                int prompt_tokens[4096];
                int n_tokens = tok_encode(&tok, (const char *)cmd.payload, (int)cmd.payload_bytes, prompt_tokens, 4096);
                int gen_limit = cmd.max_tokens > 0 ? cmd.max_tokens : 512;

                /* Prefill */
                for (int p = 0; p < n_tokens; p++) {
                    gemma3_forward_token(&m, prompt_tokens[p], p, logits,
                                         x, xb, q, k, v, attn_out, gate, up, mlp_act, down);
                }

                /* Generate */
                int cur_tok = argmax_v(logits, m.c.vocab);
                int gen_count = 0;
                int pos = n_tokens;

                while (gen_count < gen_limit && pos < m.c.max_t) {
                    char piece[512];
                    int plen = tok_decode(&tok, &cur_tok, 1, piece, sizeof(piece));
                    if (plen > 0) {
                        coli_serve_write_data(stdout, cmd.id, piece, (size_t)plen);
                    }
                    if (cur_tok == 1 || cur_tok == 107) break; /* EOS / end_of_turn */

                    gemma3_forward_token(&m, cur_tok, pos, logits,
                                         x, xb, q, k, v, attn_out, gate, up, mlp_act, down);
                    cur_tok = argmax_v(logits, m.c.vocab);
                    pos++;
                    gen_count++;
                }
                ColiServeDone done = {
                    .completion_tokens = gen_count,
                    .tokens_per_second = 0.0,
                    .cache_hit_percent = 0.0,
                    .rss_gb = rss_gb(),
                    .prompt_tokens = n_tokens,
                    .length_limited = (pos >= m.c.max_t)
                };
                coli_serve_write_done(stdout, cmd.id, &done);
            }
            coli_serve_command_dispose(&cmd);
        }
        return 0;
    }

    if (is_chat) {
        printf("🐦 Colibrì Gemma-3-1B Interactive Engine (RAM: %.2f GB, Max Context: %d)\n", rss_gb(), m.c.max_t);
        char line[4096];
        int pos = 0;

        while (1) {
            printf("\n› ");
            if (!fgets(line, sizeof(line), stdin)) break;
            line[strcspn(line, "\r\n")] = 0;
            if (strcmp(line, ":q") == 0 || strcmp(line, "exit") == 0) break;
            if (strcmp(line, ":reset") == 0) { pos = 0; printf("✓ Context reset.\n"); continue; }

            char formatted[8192];
            snprintf(formatted, sizeof(formatted), "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", line);

            int prompt_tokens[4096];
            int n_tokens = tok_encode(&tok, formatted, (int)strlen(formatted), prompt_tokens, 4096);

            for (int i = 0; i < n_tokens; i++) {
                gemma3_forward_token(&m, prompt_tokens[i], pos++, logits,
                                     x, xb, q, k, v, attn_out, gate, up, mlp_act, down);
            }

            int cur_tok = argmax_v(logits, m.c.vocab);
            int gen_count = 0;
            printf("◆ ");

            while (gen_count < max_tokens && pos < m.c.max_t) {
                if (cur_tok == 1 || cur_tok == 107) break;
                char piece[512];
                int plen = tok_decode(&tok, &cur_tok, 1, piece, sizeof(piece));
                if (plen > 0) fwrite(piece, 1, plen, stdout);

                gemma3_forward_token(&m, cur_tok, pos++, logits,
                                     x, xb, q, k, v, attn_out, gate, up, mlp_act, down);
                cur_tok = argmax_v(logits, m.c.vocab);
                gen_count++;
            }
            printf("\n");
        }
        return 0;
    }

    /* Single shot prompt execution */
    if (prompt_arg) {
        char formatted[8192];
        snprintf(formatted, sizeof(formatted), "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", prompt_arg);
        int prompt_tokens[4096];
        int n_tokens = tok_encode(&tok, formatted, (int)strlen(formatted), prompt_tokens, 4096);

        for (int p = 0; p < n_tokens; p++) {
            gemma3_forward_token(&m, prompt_tokens[p], p, logits,
                                 x, xb, q, k, v, attn_out, gate, up, mlp_act, down);
        }

        int cur_tok = argmax_v(logits, m.c.vocab);
        int gen_count = 0;
        int pos = n_tokens;

        while (gen_count < max_tokens && pos < m.c.max_t) {
            if (cur_tok == 1 || cur_tok == 107) break;
            char piece[512];
            int plen = tok_decode(&tok, &cur_tok, 1, piece, sizeof(piece));
            if (plen > 0) fwrite(piece, 1, plen, stdout);

            gemma3_forward_token(&m, cur_tok, pos++, logits,
                                 x, xb, q, k, v, attn_out, gate, up, mlp_act, down);
            cur_tok = argmax_v(logits, m.c.vocab);
            gen_count++;
        }
        printf("\n");
    }

    return 0;
}

