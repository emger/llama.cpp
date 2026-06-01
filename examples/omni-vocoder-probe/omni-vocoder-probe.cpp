// omni-vocoder-probe — Phase-4 validation tool (PRIVATE FORK; not for upstream).
//
// Standalone ggml compute graph for the Qwen3-Omni Code2Wav vocoder (gguf arch `vocoder`):
// feeds the [16,84] acoustic code grid in, produces a 24 kHz waveform out. This is NOT an LLM
// arch in the llama decode loop (it upsamples 1920x: 84 frames -> 160725 samples), so it is wired
// directly against ggml/gguf like an mmproj/clip graph, not via llama_decode.
//
// Architecture (from HF Qwen3OmniMoeCode2Wav, modeling_qwen3_omni_moe.py L3283+; conv/snake ggml
// idioms cross-checked against predict-woo/qwen3-tts.cpp, reimplemented not copied):
//   code_embedding(codes + k*2048).mean(1)          # 16 codebooks summed, /16  -> [1024, T]
//     -> 8x pre_tfm transformer layer               # MHA(no QK-norm) + SwiGLU + LayerScale,
//                                                    #   RoPE NEOX theta 1e6, sliding window 72
//     -> pre_tfm.norm (RMSNorm)
//     -> permute to [T, 1024]                        # channels-as-rows for conv
//     -> 2x upsample block: ConvTranspose1d(x2) + ConvNeXt block
//     -> dec.0 CausalConv(1024->1536, k7)
//     -> 4x decoder block: SnakeBeta -> ConvTranspose1d(rate, causal-crop) -> 3x AMP res unit
//                                                    #   rates 8,5,4,3 ; res dilations 1,3,9
//     -> dec.5 SnakeBeta -> dec.6 CausalConv(->1, k7) -> clamp(-1,1)  -> PCM
//
// SnakeBeta := x + (1/exp(beta)) * sin(exp(alpha) * x)^2     # alpha/beta stored as raw logs
// Causal conv := left-pad (eff_kernel - 1) zeros, no right pad (stride 1).
// CausalTransConv := ConvTranspose1d then crop (kernel-stride) from BOTH ends.
//
// Run:
//   set OMNI_CODES_FILE=...\reference\speech-codes.bin   (int64, [1,16,84], layout cb*T + f)
//   set OMNI_N_FRAMES=84
//   set OMNI_OUT=...\vocoder-audio.bin                    (raw f32 PCM written here)
//   set OMNI_TAPS=latent,pre_tfm_out,upsample_out,dec0    (optional: dump named intermediates)
//   llama-omni-vocoder-probe.exe  ...\models\vocoder-f16.gguf
//
// Phase-5 step-3: compute runs on a ggml_backend_sched over [CUDA, CPU] so any op lacking a CUDA
// kernel (e.g. conv_transpose_1d / sin / exp) auto-falls-back to CPU. Toggle / pin via:
//   OMNI_BACKEND=cuda|cpu  (default cuda; cpu reproduces the validated bit-stable reference)
//   OMNI_GPU=<n>           (which GPU device; default 0. For the device split set
//                           CUDA_DEVICE_ORDER=PCI_BUS_ID and OMNI_GPU=1 to pin GPU-B / 5060 Ti)

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

// ----- config: Qwen3OmniMoeCode2WavConfig defaults (configuration_qwen3_omni_moe.py L500) -----
struct vocoder_hparams {
    int   hidden         = 1024;
    int   n_layers       = 8;
    int   n_heads        = 16;
    int   head_dim       = 64;     // hidden / n_heads
    int   n_quant        = 16;
    int   codebook_size  = 2048;
    int   decoder_dim    = 1536;
    float rms_eps        = 1e-5f;
    float ln_eps         = 1e-6f;  // ConvNeXt LayerNorm
    float rope_theta     = 1000000.0f;
    int   sliding_window = 72;
    int   up_ratios[2]   = {2, 2};       // upsampling_ratios (ConvNeXt transpose-conv)
    int   up_rates[4]    = {8, 5, 4, 3}; // upsample_rates (BigVGAN decoder)
    int   res_dil[3]     = {1, 3, 9};    // AMP residual-unit dilations
};

struct vocoder_model {
    struct ggml_context *      ctx     = nullptr;
    ggml_backend_t             backend = nullptr;
    ggml_backend_buffer_t      buffer  = nullptr;
    std::map<std::string, struct ggml_tensor *> tensors;
    vocoder_hparams hp;

    struct ggml_tensor * get(const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "vocoder: MISSING tensor '%s'\n", name.c_str());
            exit(1);
        }
        return it->second;
    }
    bool has(const std::string & name) const { return tensors.count(name) > 0; }
};

// --------------------------------- gguf -> ggml loader ---------------------------------
static bool vocoder_load(const std::string & path, vocoder_model & model) {
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &meta_ctx };
    struct gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx) { fprintf(stderr, "vocoder: failed to open gguf %s\n", path.c_str()); return false; }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);

    struct ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (n_tensors + 1),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    model.ctx = ggml_init(ip);

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        struct ggml_tensor * meta = ggml_get_tensor(meta_ctx, name);
        struct ggml_tensor * t    = ggml_dup_tensor(model.ctx, meta);
        ggml_set_name(t, name);
        model.tensors[name] = t;
    }

    model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, model.backend);
    if (!model.buffer) { fprintf(stderr, "vocoder: failed to alloc tensor buffer\n"); return false; }

    // stream the tensor data in from the file at its gguf data offset
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "vocoder: cannot reopen %s\n", path.c_str()); return false; }
    const size_t data_off = gguf_get_data_offset(gctx);
    std::vector<uint8_t> buf;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        struct ggml_tensor * t = model.tensors[name];
        const size_t off = data_off + gguf_get_tensor_offset(gctx, i);
        const size_t nb  = ggml_nbytes(t);
        buf.resize(nb);
        if (fseek(f, (long) off, SEEK_SET) != 0 || fread(buf.data(), 1, nb, f) != nb) {
            fprintf(stderr, "vocoder: short read for '%s'\n", name); fclose(f); return false;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, nb);
    }
    fclose(f);

    fprintf(stderr, "vocoder: loaded %lld tensors from %s\n", (long long) n_tensors, path.c_str());
    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

// --------------------------------- graph building blocks ---------------------------------
struct gb { // graph-building context bundle
    struct ggml_context * ctx;
    const vocoder_model * m;
};

static struct ggml_tensor * rms_norm(gb & g, struct ggml_tensor * x, struct ggml_tensor * w) {
    x = ggml_rms_norm(g.ctx, x, g.m->hp.rms_eps);
    return ggml_mul(g.ctx, x, w);
}

// SnakeBeta: x + (1/exp(beta)) * sin(exp(alpha)*x)^2 ; alpha/beta are per-channel (== x->ne[1]).
static struct ggml_tensor * snake(gb & g, struct ggml_tensor * x,
                                  struct ggml_tensor * alpha, struct ggml_tensor * beta) {
    const int64_t C = x->ne[1];
    struct ggml_tensor * a   = ggml_reshape_3d(g.ctx, ggml_exp(g.ctx, alpha), 1, C, 1);
    struct ggml_tensor * ib  = ggml_reshape_3d(g.ctx, ggml_exp(g.ctx, ggml_scale(g.ctx, beta, -1.0f)), 1, C, 1);
    struct ggml_tensor * ax  = ggml_mul(g.ctx, x, a);               // broadcast over width (ne0)
    struct ggml_tensor * s2  = ggml_sqr(g.ctx, ggml_sin(g.ctx, ax));
    return ggml_add(g.ctx, x, ggml_mul(g.ctx, s2, ib));
}

// Causal Conv1d (stride 1): left-pad (eff_kernel-1), no right pad. x: [width, IC, 1], w: [K, IC, OC].
static struct ggml_tensor * causal_conv(gb & g, struct ggml_tensor * x,
                                        struct ggml_tensor * w, struct ggml_tensor * b, int dilation) {
    const int64_t K   = w->ne[0];
    const int64_t OC  = w->ne[2];
    const int     pad = (int) ((K - 1) * dilation);   // eff_kernel - stride, stride = 1
    x = ggml_pad_ext(g.ctx, x, pad, 0, 0, 0, 0, 0, 0, 0);
    x = ggml_conv_1d(g.ctx, w, x, /*s0=*/1, /*p0=*/0, /*d0=*/dilation);
    if (b) x = ggml_add(g.ctx, x, ggml_reshape_3d(g.ctx, b, 1, OC, 1));
    return x;
}

// Depthwise causal Conv1d (stride 1, kernel 7). w: [K, 1, C].
static struct ggml_tensor * causal_dwconv(gb & g, struct ggml_tensor * x,
                                          struct ggml_tensor * w, struct ggml_tensor * b) {
    const int64_t K   = w->ne[0];
    const int64_t C   = x->ne[1];
    const int     pad = (int) (K - 1);
    x = ggml_pad_ext(g.ctx, x, pad, 0, 0, 0, 0, 0, 0, 0);
    x = ggml_conv_1d_dw(g.ctx, w, x, /*s0=*/1, /*p0=*/0, /*d0=*/1);
    if (b) x = ggml_add(g.ctx, x, ggml_reshape_3d(g.ctx, b, 1, C, 1));
    return x;
}

// ConvTranspose1d + causal crop (kernel-stride from both ends). x: [width, IC, 1], w: [K, OC, IC].
static struct ggml_tensor * trans_conv(gb & g, struct ggml_tensor * x,
                                       struct ggml_tensor * w, struct ggml_tensor * b, int stride) {
    const int64_t K   = w->ne[0];
    const int64_t OC  = w->ne[1];
    const int64_t IC  = x->ne[1];
    struct ggml_tensor * x2d = ggml_reshape_2d(g.ctx, x, x->ne[0], IC);     // conv_transpose needs 2D
    struct ggml_tensor * y   = ggml_conv_transpose_1d(g.ctx, w, x2d, stride, 0, 1); // [out, OC, 1, 1]
    const int pad = (int) (K - stride);
    if (pad > 0) {
        y = ggml_reshape_3d(g.ctx, y, y->ne[0], OC, 1);
        const int64_t out_seq = y->ne[0] - 2 * pad;
        y = ggml_view_3d(g.ctx, y, out_seq, OC, 1, y->nb[1], y->nb[2], (size_t) pad * y->nb[0]);
        y = ggml_cont(g.ctx, y);
    } else {
        y = ggml_reshape_3d(g.ctx, y, y->ne[0], OC, 1);
    }
    if (b) y = ggml_add(g.ctx, y, ggml_reshape_3d(g.ctx, b, 1, OC, 1));
    return y;
}

// one pre-transformer layer: pre-norm MHA (no QK-norm) + SwiGLU, each with a LayerScale residual.
static struct ggml_tensor * pre_tfm_layer(gb & g, struct ggml_tensor * x, int il,
                                          struct ggml_tensor * pos, struct ggml_tensor * mask) {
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

    Q = ggml_permute(g.ctx, Q, 0, 2, 1, 3);    // [hd, T, nh]
    K = ggml_permute(g.ctx, K, 0, 2, 1, 3);
    V = ggml_permute(g.ctx, V, 0, 2, 1, 3);

    struct ggml_tensor * KQ = ggml_mul_mat(g.ctx, K, Q);                       // [n_kv, n_q, nh]
    KQ = ggml_soft_max_ext(g.ctx, KQ, mask, 1.0f / sqrtf((float) hd), 0.0f);   // sliding-window causal

    V = ggml_cont(g.ctx, ggml_transpose(g.ctx, V));                           // [n_kv, hd, nh]
    struct ggml_tensor * KQV = ggml_mul_mat(g.ctx, V, KQ);                     // [hd, n_q, nh]
    KQV = ggml_permute(g.ctx, KQV, 0, 2, 1, 3);                               // [hd, nh, n_q]
    cur = ggml_cont_2d(g.ctx, KQV, hd * nh, T);

    cur = ggml_mul_mat(g.ctx, W("attn_o.weight"), cur);
    cur = ggml_mul(g.ctx, cur, W("attn_scale"));                              // LayerScale
    x   = ggml_add(g.ctx, res, cur);

    res = x;
    cur = rms_norm(g, x, W("ffn_norm.weight"));
    struct ggml_tensor * gate = ggml_silu(g.ctx, ggml_mul_mat(g.ctx, W("ffn_gate.weight"), cur));
    struct ggml_tensor * up   = ggml_mul_mat(g.ctx, W("ffn_up.weight"), cur);
    cur = ggml_mul_mat(g.ctx, W("ffn_down.weight"), ggml_mul(g.ctx, gate, up));
    cur = ggml_mul(g.ctx, cur, W("ffn_scale"));                               // LayerScale
    return ggml_add(g.ctx, res, cur);
}

// ConvNeXt block (upsample stage tail): dwconv -> LN -> pwconv1 -> GELU -> pwconv2 -> gamma + residual.
static struct ggml_tensor * convnext(gb & g, struct ggml_tensor * x, int idx) {
    char p[64];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.upsample.%d.%s", idx, s); return g.m->get(p); };
    const int64_t C = x->ne[1];

    struct ggml_tensor * res = x;
    x = causal_dwconv(g, x, W("dwconv.weight"), W("dwconv.bias"));
    x = ggml_cont(g.ctx, ggml_permute(g.ctx, x, 1, 0, 2, 3));                 // [C, T, 1] for LN over C
    x = ggml_norm(g.ctx, x, g.m->hp.ln_eps);
    x = ggml_add(g.ctx, ggml_mul(g.ctx, x, W("norm.weight")), W("norm.bias"));
    x = ggml_add(g.ctx, ggml_mul_mat(g.ctx, W("pwconv1.weight"), x), W("pwconv1.bias"));
    x = ggml_gelu_erf(g.ctx, x);
    x = ggml_add(g.ctx, ggml_mul_mat(g.ctx, W("pwconv2.weight"), x), W("pwconv2.bias"));
    x = ggml_cont(g.ctx, ggml_permute(g.ctx, x, 1, 0, 2, 3));                 // back to [T, C, 1]
    x = ggml_mul(g.ctx, x, ggml_reshape_3d(g.ctx, W("gamma"), 1, C, 1));
    return ggml_add(g.ctx, res, x);
}

// AMP residual unit: snake -> conv1(k7,dil) -> snake -> conv2(k1) + residual.
static struct ggml_tensor * res_unit(gb & g, struct ggml_tensor * x, int dec, int ri, int dilation) {
    char p[80];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.dec.%d.res.%d.%s", dec, ri, s); return g.m->get(p); };
    struct ggml_tensor * res = x;
    x = snake(g, x, W("act1.alpha"), W("act1.beta"));
    x = causal_conv(g, x, W("conv1.weight"), W("conv1.bias"), dilation);
    x = snake(g, x, W("act2.alpha"), W("act2.beta"));
    x = causal_conv(g, x, W("conv2.weight"), W("conv2.bias"), 1);
    return ggml_add(g.ctx, res, x);
}

// BigVGAN decoder block: snake -> trans_conv(rate) -> 3x res_unit(dil 1,3,9).
static struct ggml_tensor * decoder_block(gb & g, struct ggml_tensor * x, int dec, int rate) {
    char p[64];
    auto W = [&](const char * s) { snprintf(p, sizeof(p), "vocoder.dec.%d.%s", dec, s); return g.m->get(p); };
    x = snake(g, x, W("snake.alpha"), W("snake.beta"));
    x = trans_conv(g, x, W("conv_t.weight"), W("conv_t.bias"), rate);
    for (int i = 0; i < 3; ++i) x = res_unit(g, x, dec, i + 2, g.m->hp.res_dil[i]); // res indices 2,3,4
    return x;
}

static const char * envs_v(const char * k, const char * d) { const char * v = std::getenv(k); return v ? v : d; }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <vocoder.gguf>\n", argv[0]); return 1; }
    const std::string model_path = argv[1];
    const char * codes_file = std::getenv("OMNI_CODES_FILE");
    const char * out_file   = std::getenv("OMNI_OUT");
    const char * n_frames_s = std::getenv("OMNI_N_FRAMES");
    const char * taps_csv   = std::getenv("OMNI_TAPS");
    if (!codes_file || !out_file || !n_frames_s) {
        fprintf(stderr, "set OMNI_CODES_FILE, OMNI_OUT, OMNI_N_FRAMES (OMNI_TAPS optional)\n");
        return 1;
    }
    const int T = atoi(n_frames_s);

    // ---- backends: [CUDA, CPU] under a scheduler (CPU-fallback for ops without a CUDA kernel) ----
    ggml_backend_load_all();
    const char * be_env  = std::getenv("OMNI_BACKEND");
    const bool   want_gpu = !be_env || std::strcmp(be_env, "cpu") != 0;
    const int    gpu_idx  = std::getenv("OMNI_GPU") ? atoi(std::getenv("OMNI_GPU")) : 0;

    ggml_backend_t backend_gpu = nullptr;
    if (want_gpu) {
        int seen = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                if (seen++ == gpu_idx) {
                    backend_gpu = ggml_backend_dev_init(d, nullptr);
                    fprintf(stderr, "vocoder: GPU backend = %s (%s)\n",
                            ggml_backend_dev_name(d), ggml_backend_dev_description(d));
                    break;
                }
            }
        }
        if (!backend_gpu) fprintf(stderr, "vocoder: no GPU device #%d found, CPU only\n", gpu_idx);
    }
    ggml_backend_t backend_cpu = ggml_backend_cpu_init();
    if (!backend_cpu) { fprintf(stderr, "vocoder: cpu backend init failed\n"); return 1; }

    std::vector<ggml_backend_t> backends;          // low index = high priority
    if (backend_gpu) backends.push_back(backend_gpu);
    backends.push_back(backend_cpu);

    vocoder_model model;
    model.backend = backends[0];                   // weights resident on the primary backend
    if (!vocoder_load(model_path, model)) return 1;
    ggml_backend_buffer_set_usage(model.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto & hp = model.hp;

    // ---- read golden codes: int64 [1, 16, T], flat layout cb*T + f ----
    std::vector<int64_t> raw((size_t) hp.n_quant * T);
    {
        FILE * f = fopen(codes_file, "rb");
        if (!f) { fprintf(stderr, "vocoder: cannot open %s\n", codes_file); return 1; }
        if (fread(raw.data(), sizeof(int64_t), raw.size(), f) != raw.size()) {
            fprintf(stderr, "vocoder: %s wrong size (need %zu i64)\n", codes_file, raw.size()); return 1;
        }
        fclose(f);
    }

    // chunked_decode params (HF Qwen3OmniMoeCode2Wav.chunked_decode, chunk_size=300, left_context=25).
    // NOTE: this is a streaming APPROXIMATION, not bit-identical to whole-clip — pre_tfm sliding_window
    // is 72 > left_context 25, so chunked frames see less attention context. <= chunk_size = single
    // chunk with zero left context = exact whole-clip.
    const int chunk_size = atoi(envs_v("OMNI_CHUNK", "0"));        // 0 = whole-clip
    const int left_ctx   = atoi(envs_v("OMNI_LEFT_CTX", "25"));
    const int total_up   = hp.up_rates[0] * hp.up_rates[1] * hp.up_rates[2] * hp.up_rates[3]
                         * hp.up_ratios[0] * hp.up_ratios[1];     // 1920

    bool reported = false;
    // Decode a contiguous run of Tloc frames (cb-major codes_cb[q*Tloc + t]) -> wav samples.
    auto decode_frames = [&](const int64_t * codes_cb, int Tloc, bool do_taps) -> std::vector<float> {
        const size_t mem = ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false);
        std::vector<uint8_t> gbuf(mem);
        struct ggml_init_params gip = { gbuf.size(), gbuf.data(), /*no_alloc=*/ true };
        struct ggml_context * ctx = ggml_init(gip);
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8192, false);
        gb g{ ctx, &model };

        std::map<std::string, struct ggml_tensor *> taps;
        auto tap = [&](const char * name, struct ggml_tensor * t) {
            ggml_set_name(t, name);
            if (do_taps && taps_csv && strstr(taps_csv, name)) { ggml_set_output(t); taps[name] = t; }
        };

        struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) hp.n_quant * Tloc);
        ggml_set_name(idx, "code_idx"); ggml_set_input(idx);
        struct ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Tloc);
        ggml_set_name(pos, "pos"); ggml_set_input(pos);
        struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Tloc, Tloc);
        ggml_set_name(mask, "mask"); ggml_set_input(mask);

        struct ggml_tensor * emb_all = ggml_get_rows(ctx, model.get("vocoder.code_embd.weight"), idx);
        emb_all = ggml_reshape_3d(ctx, emb_all, hp.hidden, Tloc, hp.n_quant);
        struct ggml_tensor * cur = ggml_cont(ctx, ggml_view_2d(ctx, emb_all, hp.hidden, Tloc, emb_all->nb[1], 0));
        for (int q = 1; q < hp.n_quant; ++q)
            cur = ggml_add(ctx, cur, ggml_view_2d(ctx, emb_all, hp.hidden, Tloc, emb_all->nb[1], (size_t) q * emb_all->nb[2]));
        cur = ggml_scale(ctx, cur, 1.0f / (float) hp.n_quant);
        tap("latent", cur);

        for (int il = 0; il < hp.n_layers; ++il) cur = pre_tfm_layer(g, cur, il, pos, mask);
        cur = rms_norm(g, cur, model.get("vocoder.pre_tfm.norm.weight"));
        tap("pre_tfm_out", cur);

        cur = ggml_cont(ctx, ggml_permute(ctx, cur, 1, 0, 2, 3));
        cur = ggml_reshape_3d(ctx, cur, Tloc, hp.hidden, 1);

        for (int u = 0; u < 2; ++u) {
            char p[64];
            snprintf(p, sizeof(p), "vocoder.upsample.%d.conv.weight", u);
            struct ggml_tensor * cw = model.get(p);
            snprintf(p, sizeof(p), "vocoder.upsample.%d.conv.bias", u);
            cur = trans_conv(g, cur, cw, model.get(p), hp.up_ratios[u]);
            cur = convnext(g, cur, u);
        }
        tap("upsample_out", cur);

        cur = causal_conv(g, cur, model.get("vocoder.dec.0.conv.weight"), model.get("vocoder.dec.0.conv.bias"), 1);
        tap("dec0", cur);
        for (int i = 0; i < 4; ++i) cur = decoder_block(g, cur, i + 1, hp.up_rates[i]);
        cur = snake(g, cur, model.get("vocoder.dec.5.snake.alpha"), model.get("vocoder.dec.5.snake.beta"));
        cur = causal_conv(g, cur, model.get("vocoder.dec.6.conv.weight"), model.get("vocoder.dec.6.conv.bias"), 1);
        cur = ggml_clamp(ctx, cur, -1.0f, 1.0f);
        struct ggml_tensor * audio = ggml_reshape_1d(ctx, cur, cur->ne[0]);
        ggml_set_name(audio, "audio"); ggml_set_output(audio);
        ggml_build_forward_expand(gf, audio);

        ggml_backend_sched_t sched = ggml_backend_sched_new(
            backends.data(), nullptr, (int) backends.size(), 8192, false, true);
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) { fprintf(stderr, "vocoder: sched alloc failed\n"); exit(1); }

        std::vector<int32_t> idx_h((size_t) hp.n_quant * Tloc);
        for (int q = 0; q < hp.n_quant; ++q)
            for (int t = 0; t < Tloc; ++t)
                idx_h[(size_t) q * Tloc + t] = (int32_t) codes_cb[(size_t) q * Tloc + t] + q * hp.codebook_size;
        ggml_backend_tensor_set(idx, idx_h.data(), 0, ggml_nbytes(idx));

        std::vector<int32_t> pos_h(Tloc);
        for (int t = 0; t < Tloc; ++t) pos_h[t] = t;
        ggml_backend_tensor_set(pos, pos_h.data(), 0, ggml_nbytes(pos));

        std::vector<float> mask_h((size_t) Tloc * Tloc);
        for (int q = 0; q < Tloc; ++q)
            for (int kv = 0; kv < Tloc; ++kv)
                mask_h[(size_t) q * Tloc + kv] = (kv <= q && kv > q - hp.sliding_window) ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(mask, mask_h.data(), 0, ggml_nbytes(mask));

        const int64_t t0 = ggml_time_us();
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "vocoder: compute failed\n"); exit(1); }
        ggml_backend_sched_synchronize(sched);
        const double compute_ms = (ggml_time_us() - t0) / 1000.0;

        if (!reported) {   // op placement (once)
            int n_gpu = 0, n_cpu = 0; std::map<std::string, int> cpu_ops;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                struct ggml_tensor * node = ggml_graph_node(gf, i);
                if (ggml_backend_sched_get_tensor_backend(sched, node) == backend_cpu) { n_cpu++; cpu_ops[ggml_op_name(node->op)]++; }
                else n_gpu++;
            }
            fprintf(stderr, "vocoder: compute %.1f ms (%d frames) | %d splits | nodes: %d GPU / %d CPU-fallback\n",
                    compute_ms, Tloc, ggml_backend_sched_get_n_splits(sched), n_gpu, n_cpu);
            for (auto & kv : cpu_ops) fprintf(stderr, "vocoder:   CPU-fallback op %-18s x%d\n", kv.first.c_str(), kv.second);
            reported = true;
        }

        std::vector<float> wav((size_t) audio->ne[0]);
        ggml_backend_tensor_get(audio, wav.data(), 0, wav.size() * sizeof(float));

        if (do_taps && !taps.empty()) {
            std::string dir = out_file; size_t slash = dir.find_last_of("/\\");
            dir = (slash == std::string::npos) ? std::string(".") : dir.substr(0, slash);
            for (auto & kv : taps) {
                std::vector<float> tb((size_t) ggml_nelements(kv.second));
                ggml_backend_tensor_get(kv.second, tb.data(), 0, tb.size() * sizeof(float));
                FILE * f = fopen((dir + "/tap_" + kv.first + ".bin").c_str(), "wb");
                fwrite(tb.data(), sizeof(float), tb.size(), f); fclose(f);
            }
        }
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        return wav;
    };

    // ---- decode (whole-clip or chunked) ----
    std::vector<float> audio_all;
    if (chunk_size <= 0 || T <= chunk_size) {
        audio_all = decode_frames(raw.data(), T, /*do_taps=*/true);
    } else {
        // HF chunked_decode: each chunk re-runs the full forward on codes[start-ctx : end],
        // drops the first ctx*total_up warm-up samples, concatenates.
        int n_chunks = 0;
        for (int start = 0; start < T; ) {
            const int end  = std::min(start + chunk_size, T);
            const int ctxs = (start - left_ctx > 0) ? left_ctx : start;
            const int s0 = start - ctxs, Tloc = end - s0;
            std::vector<int64_t> sub((size_t) hp.n_quant * Tloc);
            for (int q = 0; q < hp.n_quant; ++q)
                for (int t = 0; t < Tloc; ++t)
                    sub[(size_t) q * Tloc + t] = raw[(size_t) q * T + s0 + t];
            std::vector<float> w = decode_frames(sub.data(), Tloc, /*do_taps=*/false);
            const size_t drop = (size_t) ctxs * total_up;
            if (drop < w.size()) audio_all.insert(audio_all.end(), w.begin() + drop, w.end());
            start = end; ++n_chunks;
        }
        fprintf(stderr, "vocoder: chunked_decode(%d, %d) over %d chunks -> %zu samples\n",
                chunk_size, left_ctx, n_chunks, audio_all.size());
    }

    {
        FILE * f = fopen(out_file, "wb");
        fwrite(audio_all.data(), sizeof(float), audio_all.size(), f);
        fclose(f);
        fprintf(stderr, "vocoder: wrote %zu samples -> %s\n", audio_all.size(), out_file);
    }

    ggml_backend_buffer_free(model.buffer);
    ggml_free(model.ctx);
    for (ggml_backend_t b : backends) ggml_backend_free(b);
    return 0;
}
