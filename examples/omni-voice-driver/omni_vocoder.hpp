// omni_vocoder.hpp — Phase-7 Code2Wav vocoder, reusable (PRIVATE FORK; not for upstream).
//
// Extracted verbatim from examples/omni-vocoder-probe (Phase-4 validated: golden waveform cos 0.9995 /
// STFT-mag 0.9997; Phase-5 step-3 CUDA sched; step-5 chunked_decode). Standalone ggml graph (NOT an
// llama-decode arch — upsamples 1920x). Shared by the probe (gate) and the voice server (in-process).
//
//   OmniVocoder voc;
//   voc.load("vocoder-f16.gguf", backends, backend_cpu);   // weights on backends[0]
//   std::vector<float> pcm = voc.decode(codes_cbmajor, T, chunk_size, left_ctx);  // [16,T] -> 24 kHz mono

#pragma once

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace omni_voc {

struct vocoder_hparams {
    int   hidden = 1024, n_layers = 8, n_heads = 16, head_dim = 64;
    int   n_quant = 16, codebook_size = 2048, decoder_dim = 1536;
    float rms_eps = 1e-5f, ln_eps = 1e-6f, rope_theta = 1000000.0f;
    int   sliding_window = 72;
    int   up_ratios[2] = {2, 2};
    int   up_rates[4]  = {8, 5, 4, 3};
    int   res_dil[3]   = {1, 3, 9};
    int   total_up() const { return up_rates[0]*up_rates[1]*up_rates[2]*up_rates[3]*up_ratios[0]*up_ratios[1]; }
};

struct vocoder_model {
    struct ggml_context * ctx = nullptr;
    ggml_backend_t        backend = nullptr;
    ggml_backend_buffer_t buffer  = nullptr;
    std::map<std::string, struct ggml_tensor *> tensors;
    vocoder_hparams hp;
    struct ggml_tensor * get(const std::string & n) const {
        auto it = tensors.find(n);
        if (it == tensors.end()) { fprintf(stderr, "vocoder: MISSING tensor '%s'\n", n.c_str()); exit(1); }
        return it->second;
    }
};

struct gb { struct ggml_context * ctx; const vocoder_model * m; };

inline struct ggml_tensor * rms_norm(gb & g, struct ggml_tensor * x, struct ggml_tensor * w) {
    return ggml_mul(g.ctx, ggml_rms_norm(g.ctx, x, g.m->hp.rms_eps), w);
}

// SnakeBeta: x + (1/exp(beta)) * sin(exp(alpha)*x)^2
inline struct ggml_tensor * snake(gb & g, struct ggml_tensor * x, struct ggml_tensor * alpha, struct ggml_tensor * beta) {
    const int64_t C = x->ne[1];
    struct ggml_tensor * a  = ggml_reshape_3d(g.ctx, ggml_exp(g.ctx, alpha), 1, C, 1);
    struct ggml_tensor * ib = ggml_reshape_3d(g.ctx, ggml_exp(g.ctx, ggml_scale(g.ctx, beta, -1.0f)), 1, C, 1);
    struct ggml_tensor * s2 = ggml_sqr(g.ctx, ggml_sin(g.ctx, ggml_mul(g.ctx, x, a)));
    return ggml_add(g.ctx, x, ggml_mul(g.ctx, s2, ib));
}

inline struct ggml_tensor * causal_conv(gb & g, struct ggml_tensor * x, struct ggml_tensor * w, struct ggml_tensor * b, int dilation) {
    const int64_t K = w->ne[0], OC = w->ne[2];
    x = ggml_pad_ext(g.ctx, x, (int)((K-1)*dilation), 0, 0, 0, 0, 0, 0, 0);
    x = ggml_conv_1d(g.ctx, w, x, 1, 0, dilation);
    if (b) x = ggml_add(g.ctx, x, ggml_reshape_3d(g.ctx, b, 1, OC, 1));
    return x;
}

inline struct ggml_tensor * causal_dwconv(gb & g, struct ggml_tensor * x, struct ggml_tensor * w, struct ggml_tensor * b) {
    const int64_t K = w->ne[0], C = x->ne[1];
    x = ggml_pad_ext(g.ctx, x, (int)(K-1), 0, 0, 0, 0, 0, 0, 0);
    x = ggml_conv_1d_dw(g.ctx, w, x, 1, 0, 1);
    if (b) x = ggml_add(g.ctx, x, ggml_reshape_3d(g.ctx, b, 1, C, 1));
    return x;
}

inline struct ggml_tensor * trans_conv(gb & g, struct ggml_tensor * x, struct ggml_tensor * w, struct ggml_tensor * b, int stride) {
    const int64_t K = w->ne[0], OC = w->ne[1], IC = x->ne[1];
    struct ggml_tensor * x2d = ggml_reshape_2d(g.ctx, x, x->ne[0], IC);
    struct ggml_tensor * y   = ggml_conv_transpose_1d(g.ctx, w, x2d, stride, 0, 1);
    const int pad = (int)(K - stride);
    if (pad > 0) {
        y = ggml_reshape_3d(g.ctx, y, y->ne[0], OC, 1);
        const int64_t out_seq = y->ne[0] - 2*pad;
        y = ggml_cont(g.ctx, ggml_view_3d(g.ctx, y, out_seq, OC, 1, y->nb[1], y->nb[2], (size_t)pad*y->nb[0]));
    } else {
        y = ggml_reshape_3d(g.ctx, y, y->ne[0], OC, 1);
    }
    if (b) y = ggml_add(g.ctx, y, ggml_reshape_3d(g.ctx, b, 1, OC, 1));
    return y;
}

inline struct ggml_tensor * pre_tfm_layer(gb & g, struct ggml_tensor * x, int il, struct ggml_tensor * pos, struct ggml_tensor * mask) {
    const auto & hp = g.m->hp;
    const int hd = hp.head_dim, nh = hp.n_heads;
    const int64_t T = x->ne[1];
    char p[64];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.pre_tfm.blk.%d.%s", il, s); return g.m->get(p); };

    struct ggml_tensor * res = x;
    struct ggml_tensor * cur = rms_norm(g, x, W("attn_norm.weight"));
    struct ggml_tensor * Q = ggml_reshape_3d(g.ctx, ggml_mul_mat(g.ctx, W("attn_q.weight"), cur), hd, nh, T);
    struct ggml_tensor * K = ggml_reshape_3d(g.ctx, ggml_mul_mat(g.ctx, W("attn_k.weight"), cur), hd, nh, T);
    struct ggml_tensor * V = ggml_reshape_3d(g.ctx, ggml_mul_mat(g.ctx, W("attn_v.weight"), cur), hd, nh, T);
    Q = ggml_rope_ext(g.ctx, Q, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    K = ggml_rope_ext(g.ctx, K, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    Q = ggml_permute(g.ctx, Q, 0, 2, 1, 3);
    K = ggml_permute(g.ctx, K, 0, 2, 1, 3);
    V = ggml_permute(g.ctx, V, 0, 2, 1, 3);
    struct ggml_tensor * KQ = ggml_mul_mat(g.ctx, K, Q);
    KQ = ggml_soft_max_ext(g.ctx, KQ, mask, 1.0f/sqrtf((float)hd), 0.0f);
    V = ggml_cont(g.ctx, ggml_transpose(g.ctx, V));
    struct ggml_tensor * KQV = ggml_mul_mat(g.ctx, V, KQ);
    KQV = ggml_permute(g.ctx, KQV, 0, 2, 1, 3);
    cur = ggml_cont_2d(g.ctx, KQV, hd*nh, T);
    cur = ggml_mul_mat(g.ctx, W("attn_o.weight"), cur);
    cur = ggml_mul(g.ctx, cur, W("attn_scale"));
    x   = ggml_add(g.ctx, res, cur);

    res = x;
    cur = rms_norm(g, x, W("ffn_norm.weight"));
    struct ggml_tensor * gate = ggml_silu(g.ctx, ggml_mul_mat(g.ctx, W("ffn_gate.weight"), cur));
    struct ggml_tensor * up   = ggml_mul_mat(g.ctx, W("ffn_up.weight"), cur);
    cur = ggml_mul_mat(g.ctx, W("ffn_down.weight"), ggml_mul(g.ctx, gate, up));
    cur = ggml_mul(g.ctx, cur, W("ffn_scale"));
    return ggml_add(g.ctx, res, cur);
}

inline struct ggml_tensor * convnext(gb & g, struct ggml_tensor * x, int idx) {
    char p[64];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.upsample.%d.%s", idx, s); return g.m->get(p); };
    const int64_t C = x->ne[1];
    struct ggml_tensor * res = x;
    x = causal_dwconv(g, x, W("dwconv.weight"), W("dwconv.bias"));
    x = ggml_cont(g.ctx, ggml_permute(g.ctx, x, 1, 0, 2, 3));
    x = ggml_norm(g.ctx, x, g.m->hp.ln_eps);
    x = ggml_add(g.ctx, ggml_mul(g.ctx, x, W("norm.weight")), W("norm.bias"));
    x = ggml_add(g.ctx, ggml_mul_mat(g.ctx, W("pwconv1.weight"), x), W("pwconv1.bias"));
    x = ggml_gelu_erf(g.ctx, x);
    x = ggml_add(g.ctx, ggml_mul_mat(g.ctx, W("pwconv2.weight"), x), W("pwconv2.bias"));
    x = ggml_cont(g.ctx, ggml_permute(g.ctx, x, 1, 0, 2, 3));
    x = ggml_mul(g.ctx, x, ggml_reshape_3d(g.ctx, W("gamma"), 1, C, 1));
    return ggml_add(g.ctx, res, x);
}

inline struct ggml_tensor * res_unit(gb & g, struct ggml_tensor * x, int dec, int ri, int dilation) {
    char p[80];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.dec.%d.res.%d.%s", dec, ri, s); return g.m->get(p); };
    struct ggml_tensor * res = x;
    x = snake(g, x, W("act1.alpha"), W("act1.beta"));
    x = causal_conv(g, x, W("conv1.weight"), W("conv1.bias"), dilation);
    x = snake(g, x, W("act2.alpha"), W("act2.beta"));
    x = causal_conv(g, x, W("conv2.weight"), W("conv2.bias"), 1);
    return ggml_add(g.ctx, res, x);
}

inline struct ggml_tensor * decoder_block(gb & g, struct ggml_tensor * x, int dec, int rate) {
    char p[64];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.dec.%d.%s", dec, s); return g.m->get(p); };
    x = snake(g, x, W("snake.alpha"), W("snake.beta"));
    x = trans_conv(g, x, W("conv_t.weight"), W("conv_t.bias"), rate);
    for (int i = 0; i < 3; ++i) x = res_unit(g, x, dec, i + 2, g.m->hp.res_dil[i]);
    return x;
}

class OmniVocoder {
public:
    vocoder_model model;
    std::vector<ggml_backend_t> backends;
    ggml_backend_t backend_cpu = nullptr;
    bool reported = false;

    bool load(const std::string & path, const std::vector<ggml_backend_t> & be, ggml_backend_t cpu) {
        backends = be; backend_cpu = cpu;
        model.backend = backends[0];
        struct ggml_context * meta = nullptr;
        struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &meta };
        struct gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
        if (!gctx) { fprintf(stderr, "vocoder: open %s failed\n", path.c_str()); return false; }
        const int64_t n = gguf_get_n_tensors(gctx);
        struct ggml_init_params ip = { ggml_tensor_overhead()*(n+1), nullptr, true };
        model.ctx = ggml_init(ip);
        for (int64_t i = 0; i < n; ++i) {
            const char * nm = gguf_get_tensor_name(gctx, i);
            struct ggml_tensor * t = ggml_dup_tensor(model.ctx, ggml_get_tensor(meta, nm));
            ggml_set_name(t, nm); model.tensors[nm] = t;
        }
        model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, model.backend);
        if (!model.buffer) { fprintf(stderr, "vocoder: alloc buffer failed\n"); return false; }
        ggml_backend_buffer_set_usage(model.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        FILE * f = fopen(path.c_str(), "rb");
        const size_t data_off = gguf_get_data_offset(gctx);
        std::vector<uint8_t> buf;
        for (int64_t i = 0; i < n; ++i) {
            const char * nm = gguf_get_tensor_name(gctx, i);
            struct ggml_tensor * t = model.tensors[nm];
            const size_t off = data_off + gguf_get_tensor_offset(gctx, i), nb = ggml_nbytes(t);
            buf.resize(nb);
#ifdef _WIN32
            if (_fseeki64(f, (long long)off, SEEK_SET) != 0 || fread(buf.data(),1,nb,f) != nb)
#else
            if (fseeko(f, (off_t)off, SEEK_SET) != 0 || fread(buf.data(),1,nb,f) != nb)
#endif
            { fprintf(stderr, "vocoder: short read '%s'\n", nm); fclose(f); return false; }
            ggml_backend_tensor_set(t, buf.data(), 0, nb);
        }
        fclose(f);
        fprintf(stderr, "vocoder: loaded %lld tensors from %s\n", (long long)n, path.c_str());
        gguf_free(gctx); ggml_free(meta);
        return true;
    }

    // Decode a contiguous run of Tloc frames (cb-major codes[q*Tloc + t]) -> wav samples.
    std::vector<float> decode_frames(const int64_t * codes_cb, int Tloc) {
        const auto & hp = model.hp;
        const size_t mem = ggml_tensor_overhead()*8192 + ggml_graph_overhead_custom(8192, false);
        std::vector<uint8_t> gbuf(mem);
        struct ggml_init_params gip = { gbuf.size(), gbuf.data(), true };
        struct ggml_context * ctx = ggml_init(gip);
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8192, false);
        gb g{ ctx, &model };

        struct ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)hp.n_quant*Tloc); ggml_set_input(idx);
        struct ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Tloc);                     ggml_set_input(pos);
        struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Tloc, Tloc);               ggml_set_input(mask);

        struct ggml_tensor * emb_all = ggml_get_rows(ctx, model.get("vocoder.code_embd.weight"), idx);
        emb_all = ggml_reshape_3d(ctx, emb_all, hp.hidden, Tloc, hp.n_quant);
        struct ggml_tensor * cur = ggml_cont(ctx, ggml_view_2d(ctx, emb_all, hp.hidden, Tloc, emb_all->nb[1], 0));
        for (int q = 1; q < hp.n_quant; ++q)
            cur = ggml_add(ctx, cur, ggml_view_2d(ctx, emb_all, hp.hidden, Tloc, emb_all->nb[1], (size_t)q*emb_all->nb[2]));
        cur = ggml_scale(ctx, cur, 1.0f/(float)hp.n_quant);
        for (int il = 0; il < hp.n_layers; ++il) cur = pre_tfm_layer(g, cur, il, pos, mask);
        cur = rms_norm(g, cur, model.get("vocoder.pre_tfm.norm.weight"));
        cur = ggml_cont(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3));
        cur = ggml_reshape_3d(ctx, cur, Tloc, hp.hidden, 1);
        for (int u = 0; u < 2; ++u) {
            char p[64];
            snprintf(p, sizeof(p), "vocoder.upsample.%d.conv.weight", u); struct ggml_tensor * cw = model.get(p);
            snprintf(p, sizeof(p), "vocoder.upsample.%d.conv.bias", u);
            cur = trans_conv(g, cur, cw, model.get(p), hp.up_ratios[u]);
            cur = convnext(g, cur, u);
        }
        cur = causal_conv(g, cur, model.get("vocoder.dec.0.conv.weight"), model.get("vocoder.dec.0.conv.bias"), 1);
        for (int i = 0; i < 4; ++i) cur = decoder_block(g, cur, i + 1, hp.up_rates[i]);
        cur = snake(g, cur, model.get("vocoder.dec.5.snake.alpha"), model.get("vocoder.dec.5.snake.beta"));
        cur = causal_conv(g, cur, model.get("vocoder.dec.6.conv.weight"), model.get("vocoder.dec.6.conv.bias"), 1);
        cur = ggml_clamp(ctx, cur, -1.0f, 1.0f);
        struct ggml_tensor * audio = ggml_reshape_1d(ctx, cur, cur->ne[0]);
        ggml_set_output(audio);
        ggml_build_forward_expand(gf, audio);

        ggml_backend_sched_t sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 8192, false, true);
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) { fprintf(stderr, "vocoder: sched alloc failed\n"); exit(1); }

        std::vector<int32_t> idx_h((size_t)hp.n_quant*Tloc);
        for (int q = 0; q < hp.n_quant; ++q)
            for (int t = 0; t < Tloc; ++t)
                idx_h[(size_t)q*Tloc+t] = (int32_t)codes_cb[(size_t)q*Tloc+t] + q*hp.codebook_size;
        ggml_backend_tensor_set(idx, idx_h.data(), 0, ggml_nbytes(idx));
        std::vector<int32_t> pos_h(Tloc); for (int t = 0; t < Tloc; ++t) pos_h[t] = t;
        ggml_backend_tensor_set(pos, pos_h.data(), 0, ggml_nbytes(pos));
        std::vector<float> mask_h((size_t)Tloc*Tloc);
        for (int q = 0; q < Tloc; ++q) for (int kv = 0; kv < Tloc; ++kv)
            mask_h[(size_t)q*Tloc+kv] = (kv <= q && kv > q - hp.sliding_window) ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(mask, mask_h.data(), 0, ggml_nbytes(mask));

        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "vocoder: compute failed\n"); exit(1); }
        ggml_backend_sched_synchronize(sched);
        if (!reported) {
            int ng = 0, nc = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
                (ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(gf, i)) == backend_cpu ? nc : ng)++;
            fprintf(stderr, "vocoder: %d GPU / %d CPU-fallback nodes, %d splits\n", ng, nc, ggml_backend_sched_get_n_splits(sched));
            reported = true;
        }
        std::vector<float> wav((size_t)audio->ne[0]);
        ggml_backend_tensor_get(audio, wav.data(), 0, wav.size()*sizeof(float));
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        return wav;
    }

    // Whole-clip (chunk_size<=0 or T<=chunk_size) or HF chunked_decode (streaming approximation).
    std::vector<float> decode(const int64_t * codes_cb, int T, int chunk_size, int left_ctx) {
        const auto & hp = model.hp;
        if (chunk_size <= 0 || T <= chunk_size) return decode_frames(codes_cb, T);
        const int total_up = hp.total_up();
        std::vector<float> out;
        for (int start = 0; start < T; ) {
            const int end  = std::min(start + chunk_size, T);
            const int ctxs = (start - left_ctx > 0) ? left_ctx : start;
            const int s0 = start - ctxs, Tloc = end - s0;
            std::vector<int64_t> sub((size_t)hp.n_quant*Tloc);
            for (int q = 0; q < hp.n_quant; ++q)
                for (int t = 0; t < Tloc; ++t)
                    sub[(size_t)q*Tloc+t] = codes_cb[(size_t)q*T + s0 + t];
            std::vector<float> w = decode_frames(sub.data(), Tloc);
            const size_t drop = (size_t)ctxs*total_up;
            if (drop < w.size()) out.insert(out.end(), w.begin()+drop, w.end());
            start = end;
        }
        return out;
    }

    void free_model() {
        if (model.buffer) ggml_backend_buffer_free(model.buffer);
        if (model.ctx) ggml_free(model.ctx);
        model.buffer = nullptr; model.ctx = nullptr;
    }
};

} // namespace omni_voc
