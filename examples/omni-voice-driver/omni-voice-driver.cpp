// omni-voice-driver — Phase-5 live Thinker->Talker->MTP per-frame driver (PRIVATE FORK; not for upstream).
//
// Drives the validated Qwen3-Omni audio-out trunks end to end to produce the [16, n_frames] acoustic
// code grid (codebook-0 from the Talker + 15 residual codebooks from the MTP per frame). The vocoder
// (Phase 4, examples/omni-vocoder-probe) turns that grid into a waveform; this tool stops at the grid
// (+ optional per-frame logit dumps) so the loop mechanics can be gated against the golden fixtures.
//
// STANDALONE design (matches the Phase-3/4 precedent): two llama_contexts on the already-validated
// `qwen3omni-talker` / `qwen3omni-mtp` core GGUFs, plus raw-loaded codebook tables (the 15 MTP
// lm_head/codec_embd + the Talker codec embedding) read straight from the original DeepMentor GGUFs.
// No --keep-* GGUF, no new arch tensors. result_norm is captured via the proven cb_eval hook (one
// shared buffer; the two contexts decode sequentially). cb0 is sampled from the Talker codec head;
// all 15 lm_head[k] are applied by the driver over the MTP result_norm (uniform, k=0..14).
//
// Per-frame loop (HF prepare_inputs_for_generation + CodePredictor.forward, modeling_qwen3_omni_moe.py):
//   talker decode -> logits(codec head) -> cb0 ; past_hidden = talker result_norm (POST-final-norm,
//                                                  pinned vs mtp-prefill-embd[0]: cos 0.9999976)
//   mtp rollout (fresh KV/frame): prefill [past_hidden, talker_embd(cb0)] -> lm_head[0] -> cb1 ;
//     14 gen steps: codec_embd[k-1](prev) -> lm_head[k] -> cb_{k+1}
//   frame = [cb0, cb1..cb15]
//   next talker input = talker_embd(cb0) + Σ_{k=1..15} codec_embd[k-1](cb_k)
//                     + (trailing_text_hidden[t] if t<26 else tts_pad)        # gen_step == frame index t
//   (the feedback recipe is validated to cos 1.0 in tools/omni_verify_feedback.py)
//
// Modes:
//   OMNI_MODE=tf    (teacher-forced): build feedback from the GOLDEN speech-codes; dump per-frame
//                   talker logits -> gate vs talker-gen-all-logits[84,3072] (sampling-independent).
//   OMNI_MODE=free  (default): sample/argmax our own codes; produce the grid for the vocoder.
//
// Env:
//   -m <qwen3omni-talker-f16.gguf>  -ngl -c                (common_params; talker trunk)
//   OMNI_MTP_GGUF   qwen3omni-mtp-f16.gguf                  (mtp trunk, 2nd context)
//   OMNI_MTP_RAW    mtp-f16.gguf       (raw codec_embd.0..14 + lm_head.0..14, f16)
//   OMNI_TALKER_RAW talker-f16.gguf    (raw talker.token_embd + talker.tts_pad_embed)
//   OMNI_PREFILL    talker-prefill-embd.bin   [182,1024] f32  (assembled conditioning; golden for now)
//   OMNI_TRAILING   talker-trailing-text-hidden.bin [26,1024] f32
//   OMNI_SPEECH_CODES reference/speech-codes.bin [1,16,84] i64 (teacher-force feedback + frame-0 gate)
//   OMNI_N_PREFILL  182    OMNI_MAX_FRAMES 84    OMNI_GREEDY 1 (argmax; default for gates)
//   OMNI_OUT_DIR    dir for grid.bin (i32 [16,n]) + talker-gen-logits.bin (f32 [n,3072])

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "omni_cond.hpp"
#include "omni_vocoder.hpp"
#include "httplib.h"

#include <algorithm>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// 64-bit file seek: tensor offsets in the 6.37 GB talker GGUF exceed 2^31, so a 32-bit
// (long) fseek truncates on MSVC and reads the wrong region (silently zeros for late tensors).
#ifdef _WIN32
  #define seek64(f, off) _fseeki64((f), (long long) (off), SEEK_SET)
#else
  #define seek64(f, off) fseeko((f), (off_t) (off), SEEK_SET)
#endif

// ---------------- result_norm capture (cb_eval) ----------------
struct rn_capture {
    std::vector<float> buf;   // last column of result_norm (n_embd)
    int  n_embd = 0;
    bool got    = false;
};
static rn_capture g_rn;

// During live-Thinker decodes, accumulate word-embeds (inp_embd, hidden_states[0]) across decode
// calls (prompt prefill = n_prompt cols, then 1 col per generated token), row-major [n_tok, 2048].
struct embd_capture {
    std::vector<float> word;
    int  n_embd = 0;
    bool active = false;
};
static embd_capture g_emb;

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return true;
    // word embeddings (hidden_states[0]). For the token-input path this is the get_rows result,
    // named "embd" (NOT "inp_embd", which since PR #18550 is only the embeddings-input leaf).
    if (g_emb.active && std::strcmp(t->name, "embd") == 0) {
        const int64_t ne0 = t->ne[0];   // n_embd (thinker = 2048)
        const int64_t ne1 = t->ne[1];   // tokens this decode
        const size_t base = g_emb.word.size();
        g_emb.word.resize(base + (size_t) ne0 * ne1);
        ggml_backend_tensor_get(t, g_emb.word.data() + base, 0, (size_t) ne0 * ne1 * sizeof(float));
        g_emb.n_embd = (int) ne0;
        return true;
    }
    if (std::strcmp(t->name, "result_norm") != 0) return true;
    const int64_t ne0 = t->ne[0];        // n_embd
    const int64_t ne1 = t->ne[1];        // n_output tokens
    g_rn.buf.resize(ne0);
    g_rn.n_embd = (int) ne0;
    // last column = last output token
    const size_t off = (size_t) (ne1 - 1) * t->nb[1];
    ggml_backend_tensor_get(t, g_rn.buf.data(), off, (size_t) ne0 * sizeof(float));
    g_rn.got = true;
    return true;
}

// nth GPU backend device (after ggml_backend_load_all), for per-context device pinning.
static ggml_backend_dev_t nth_gpu_device(int n) {
    int seen = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            if (seen++ == n) return d;
        }
    }
    return nullptr;
}

// ---------------- raw gguf tensor loader (f16/f32 -> f32) ----------------
// dims/type come from the meta ggml_context (no_alloc), exactly like omni-vocoder-probe.
struct raw_gguf {
    std::string path;
    struct gguf_context * gctx = nullptr;
    struct ggml_context * meta = nullptr;
    FILE * f = nullptr;
    size_t data_off = 0;

    bool open(const std::string & p) {
        path = p;
        struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &meta };
        gctx = gguf_init_from_file(p.c_str(), gp);
        if (!gctx) { fprintf(stderr, "driver: cannot open gguf %s\n", p.c_str()); return false; }
        data_off = gguf_get_data_offset(gctx);
        f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "driver: cannot reopen %s\n", p.c_str()); return false; }
        return true;
    }
    // load tensor `name` as f32; reports ggml dims ne0 (contiguous) / ne1 (rows).
    bool load(const std::string & name, std::vector<float> & out, int64_t & ne0, int64_t & ne1) {
        struct ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (!t) { fprintf(stderr, "driver: tensor '%s' not in %s\n", name.c_str(), path.c_str()); return false; }
        const int64_t idx = gguf_find_tensor(gctx, name.c_str());
        const enum ggml_type tp = t->type;
        const size_t off = data_off + gguf_get_tensor_offset(gctx, idx);
        ne0 = t->ne[0]; ne1 = t->ne[1];
        const int64_t n = ggml_nelements(t);
        out.resize(n);
        if (tp == GGML_TYPE_F32) {
            if (seek64(f, off) != 0 || fread(out.data(), sizeof(float), n, f) != (size_t) n) {
                fprintf(stderr, "driver: short read f32 '%s'\n", name.c_str()); return false;
            }
        } else if (tp == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(n);
            if (seek64(f, off) != 0 || fread(tmp.data(), sizeof(ggml_fp16_t), n, f) != (size_t) n) {
                fprintf(stderr, "driver: short read f16 '%s'\n", name.c_str()); return false;
            }
            ggml_fp16_to_fp32_row(tmp.data(), out.data(), n);
        } else {
            fprintf(stderr, "driver: tensor '%s' unsupported type %d\n", name.c_str(), (int) tp); return false;
        }
        return true;
    }
    void close() { if (f) fclose(f); if (gctx) gguf_free(gctx); if (meta) ggml_free(meta);
                   f = nullptr; gctx = nullptr; meta = nullptr; }
};

static bool read_f32(const std::string & p, size_t n, std::vector<float> & out) {
    FILE * f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "driver: open %s\n", p.c_str()); return false; }
    out.resize(n); size_t g = fread(out.data(), sizeof(float), n, f); fclose(f);
    if (g != n) { fprintf(stderr, "driver: %s has %zu f32 want %zu\n", p.c_str(), g, n); return false; }
    return true;
}

// table[row] -> dst (n_embd floats); table is [n_embd, vocab] row-major (vocab rows of n_embd).
static const float * row_ptr(const std::vector<float> & table, int n_embd, int row) {
    return table.data() + (size_t) row * n_embd;
}
// logits[v] = Σ_d head[v,d] * x[d]  ; head is [n_embd, vocab] row-major (vocab rows of n_embd).
static void head_matmul(const std::vector<float> & head, int n_embd, int vocab,
                        const float * x, std::vector<float> & logits) {
    logits.assign(vocab, 0.0f);
    for (int v = 0; v < vocab; ++v) {
        const float * w = head.data() + (size_t) v * n_embd;
        float acc = 0.0f;
        for (int d = 0; d < n_embd; ++d) acc += w[d] * x[d];
        logits[v] = acc;
    }
}
static int argmax(const std::vector<float> & v) {
    int b = 0; float bv = v[0];
    for (int i = 1; i < (int) v.size(); ++i) if (v[i] > bv) { bv = v[i]; b = i; }
    return b;
}

// temperature + top-k + top-p (nucleus) + optional repetition-penalty sampler over a logits vector.
// Matches the reference talker (temp 0.9 / top_k 50 / top_p 1.0 / rep_pen 1.05) and MTP (top_k 50 /
// top_p 0.8). `recent` (may be null) holds recently emitted tokens for the repetition penalty.
static int sample_logits(std::vector<float> logits, std::mt19937 & rng,
                         float temp, int top_k, float top_p,
                         const std::vector<int> * recent, float rep_pen) {
    const int n = (int) logits.size();
    if (recent && rep_pen != 1.0f)
        for (int tok : *recent)
            if (tok >= 0 && tok < n)
                logits[tok] = (logits[tok] > 0.0f) ? logits[tok] / rep_pen : logits[tok] * rep_pen;
    if (temp > 0.0f && temp != 1.0f)
        for (float & x : logits) x /= temp;

    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    int k = (top_k > 0 && top_k < n) ? top_k : n;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(k);

    const float mx = logits[idx[0]];
    std::vector<float> pr(k);
    double sum = 0;
    for (int i = 0; i < k; ++i) { pr[i] = std::exp(logits[idx[i]] - mx); sum += pr[i]; }
    for (float & p : pr) p /= (float) sum;

    if (top_p < 1.0f) {                       // nucleus: keep smallest desc-prefix with cumprob >= top_p
        double cum = 0; int cut = k;
        for (int i = 0; i < k; ++i) { cum += pr[i]; if (cum >= top_p) { cut = i + 1; break; } }
        idx.resize(cut); pr.resize(cut);
        double s2 = 0; for (float p : pr) s2 += p;
        for (float & p : pr) p /= (float) s2;
    }
    std::discrete_distribution<int> dist(pr.begin(), pr.end());
    return idx[dist(rng)];
}

static const char * envs(const char * k, const char * d = nullptr) { const char * v = std::getenv(k); return v ? v : d; }

// pack float PCM [-1,1] into a 24 kHz mono 16-bit WAV byte string.
static std::string make_wav(const std::vector<float> & pcm, int sr = 24000) {
    auto u32 = [](uint32_t v) { return std::string((char *) &v, 4); };
    auto u16 = [](uint16_t v) { return std::string((char *) &v, 2); };
    std::string data;
    data.reserve(pcm.size() * 2);
    for (float x : pcm) {
        if (x > 1.f) x = 1.f; if (x < -1.f) x = -1.f;
        int16_t s = (int16_t) lrintf(x * 32767.0f);
        data.append((char *) &s, 2);
    }
    std::string h = "RIFF" + u32(36 + (uint32_t) data.size()) + "WAVE" + "fmt " + u32(16) +
                    u16(1) + u16(1) + u32(sr) + u32(sr * 2) + u16(2) + u16(16) +
                    "data" + u32((uint32_t) data.size());
    return h + data;
}

// Run the live Thinker on a text prompt: build a ChatML turn, greedily generate to <|im_end|>,
// capturing per-token word-embeds (inp_embd = hidden_states[0]) into g_emb.word. Fills ids_out
// (prompt ++ generated content tokens), n_prompt, n_gen.
static bool run_thinker(llama_model * tmodel, llama_context * tctx,
                        const std::string & system_txt, const std::string & prompt_txt,
                        std::vector<int32_t> & ids_out, int & n_prompt, int & n_gen, int max_gen) {
    const llama_vocab * vocab = llama_model_get_vocab(tmodel);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int IM_END  = 151645;

    const std::string text = "<|im_start|>system\n"  + system_txt + "<|im_end|>\n"
                             "<|im_start|>user\n"    + prompt_txt + "<|im_end|>\n"
                             "<|im_start|>assistant\n";
    std::vector<llama_token> ptoks = common_tokenize(tctx, text, /*add_special=*/false, /*parse_special=*/true);
    n_prompt = (int) ptoks.size();

    g_emb.word.clear();
    g_emb.active = true;   // capture inp_embd during the thinker decodes below

    llama_batch tb = llama_batch_init(n_prompt, 0, 1);
    tb.n_tokens = n_prompt;
    for (int i = 0; i < n_prompt; ++i) {
        tb.token[i] = ptoks[i]; tb.pos[i] = i; tb.n_seq_id[i] = 1; tb.seq_id[i][0] = 0;
        tb.logits[i] = (i == n_prompt - 1);
    }
    if (llama_decode(tctx, tb) != 0) { LOG_ERR("thinker: prefill decode failed\n"); llama_batch_free(tb); return false; }
    llama_batch_free(tb);

    auto argmax_logits = [&](const float * lg) { int b = 0; float bv = lg[0];
        for (int v = 1; v < n_vocab; ++v) if (lg[v] > bv) { bv = lg[v]; b = v; } return b; };

    ids_out.assign(ptoks.begin(), ptoks.end());
    int next = argmax_logits(llama_get_logits_ith(tctx, n_prompt - 1));
    std::string reply;
    n_gen = 0;
    for (int g = 0; g < max_gen; ++g) {
        if (next == IM_END || llama_vocab_is_eog(vocab, next)) break;
        ids_out.push_back(next);
        reply += common_token_to_piece(tctx, next, /*special=*/false);
        ++n_gen;
        llama_batch gb = llama_batch_init(1, 0, 1);
        gb.n_tokens = 1; gb.token[0] = next; gb.pos[0] = n_prompt + g;
        gb.n_seq_id[0] = 1; gb.seq_id[0][0] = 0; gb.logits[0] = true;
        if (llama_decode(tctx, gb) != 0) { LOG_ERR("thinker: gen decode failed\n"); llama_batch_free(gb); return false; }
        llama_batch_free(gb);
        next = argmax_logits(llama_get_logits_ith(tctx, 0));
    }
    g_emb.active = false;
    LOG_INF("thinker: prompt=%d gen=%d tok | reply: %s\n", n_prompt, n_gen, reply.c_str());

    const int rows = g_emb.n_embd ? (int) (g_emb.word.size() / g_emb.n_embd) : 0;
    if (g_emb.n_embd != omni_cond::THINKER_HIDDEN || rows != n_prompt + n_gen) {
        LOG_ERR("thinker: word-embd capture mismatch (n_embd=%d rows=%d want %d)\n",
                g_emb.n_embd, rows, n_prompt + n_gen);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    const char * mtp_gguf  = envs("OMNI_MTP_GGUF");
    const char * mtp_raw   = envs("OMNI_MTP_RAW");
    const char * talk_raw  = envs("OMNI_TALKER_RAW");
    const char * prefill_f = envs("OMNI_PREFILL");
    const char * trail_f   = envs("OMNI_TRAILING");
    const char * codes_f   = envs("OMNI_SPEECH_CODES");
    const char * geninp_f  = envs("OMNI_GEN_INPUT");   // golden talker-gen-input-embeds (replay mode)
    const char * out_dir   = envs("OMNI_OUT_DIR", ".");
    const char * mode      = envs("OMNI_MODE", "free");
    // live text->audio: a 3rd context runs the Thinker on a text prompt and assembles conditioning
    // in C++ (omni_cond.hpp) instead of reading the golden talker-prefill-embd.
    const char * thinker_gguf = envs("OMNI_THINKER_GGUF");
    const char * prompt_txt   = envs("OMNI_PROMPT");
    const char * system_txt   = envs("OMNI_SYSTEM", "You are a helpful assistant.");
    const bool   live         = thinker_gguf && prompt_txt;
    const int    gpu_thinker  = atoi(envs("OMNI_GPU_THINKER", "0"));   // GPU-A (5070 Ti) under PCI_BUS_ID
    const int    gpu_talker   = atoi(envs("OMNI_GPU_TALKER",  "1"));   // GPU-B (5060 Ti)
    const char * serve_port_s = envs("OMNI_SERVE");                    // set => HTTP server (POST /tts)
    const bool   serve        = serve_port_s != nullptr;
    const char * vocoder_gguf = envs("OMNI_VOCODER_GGUF");             // needed for in-process audio
    const int    chunk_size   = atoi(envs("OMNI_CHUNK", "0"));         // 0 = whole-clip vocode
    const int    left_ctx     = atoi(envs("OMNI_LEFT_CTX", "25"));
    int        n_prefill   = atoi(envs("OMNI_N_PREFILL", "182"));      // set live after assembly
    const int  max_frames  = atoi(envs("OMNI_MAX_FRAMES", (live || serve) ? "1500" : "84"));
    const bool greedy      = atoi(envs("OMNI_GREEDY", live ? "0" : "1")) != 0;  // live samples by default
    const unsigned seed    = (unsigned) atoi(envs("OMNI_SEED", "1234"));
    const bool tf          = std::strcmp(mode, "tf") == 0;
    const bool replay      = std::strcmp(mode, "replay") == 0;  // feed golden gen-input-embeds incrementally
    if (!mtp_gguf || !mtp_raw || !talk_raw || (!prefill_f && !live && !serve)) {
        fprintf(stderr, "set OMNI_MTP_GGUF, OMNI_MTP_RAW, OMNI_TALKER_RAW, and either OMNI_PREFILL "
                        "or (OMNI_THINKER_GGUF + OMNI_PROMPT for live text->audio) (-m = talker trunk)\n");
        return 1;
    }
    if (live && (tf || replay)) { fprintf(stderr, "driver: live mode is free-sampling only (no tf/replay)\n"); return 1; }
    if (serve && (!thinker_gguf || !vocoder_gguf)) {
        fprintf(stderr, "driver: OMNI_SERVE needs OMNI_THINKER_GGUF + OMNI_VOCODER_GGUF\n"); return 1;
    }

    // ---- talker (codec) constants ----
    const int N_EMBD   = 1024;
    const int N_QUANT  = 16;
    const int TALK_VOCAB = 3072;
    const int MTP_VOCAB  = 2048;
    const int CODEC_EOS  = 2150;
    int       trail_len  = 26;            // golden default; set to n_gen in live mode

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.cb_eval           = cb_eval;
    params.cb_eval_user_data = nullptr;
    params.warmup            = false;
    // talker ctx must hold prefill + all frames; in live mode the prefill length is not known until
    // after assembly, so reserve generously (prompt-derived prefill is small, ~tens of positions).
    const int ctx_need = (live || serve) ? (max_frames + 2048) : (n_prefill + max_frames + 8);
    if (params.n_ctx < (uint32_t) ctx_need) params.n_ctx = ctx_need;

    // ---- per-context device pinning (stage-split, NOT tensor-parallel) ----
    // Pin via main_gpu + tensor_split (100% on one card) rather than params.devices — the latter
    // segfaults this fork's fit step when set to a single explicit device.
    ggml_backend_load_all();
    ggml_backend_dev_t dev_talker  = nth_gpu_device(gpu_talker);
    ggml_backend_dev_t dev_thinker = nth_gpu_device(gpu_thinker);
    auto pin_to_gpu = [](common_params & p, int gpu) {
        p.main_gpu = gpu;
        std::fill(p.tensor_split, p.tensor_split + 128, 0.0f);
        p.tensor_split[gpu] = 1.0f;        // all layers on this GPU
    };
    pin_to_gpu(params, gpu_talker);        // talker + (copied) mtp -> GPU-B
    if (dev_talker) fprintf(stderr, "driver: Talker+MTP -> %s (cuda%d)\n",
                            ggml_backend_dev_description(dev_talker), gpu_talker);

    llama_backend_init();
    llama_numa_init(params.numa);

    // ---- talker context ----
    auto talk_init = common_init_from_params(params);
    llama_model * talk_model = talk_init->model();
    llama_context * talk_ctx = talk_init->context();
    if (!talk_model || !talk_ctx) { LOG_ERR("driver: talker init failed\n"); return 1; }
    if (llama_model_n_embd(talk_model) != N_EMBD) { LOG_ERR("driver: talker n_embd != %d\n", N_EMBD); return 1; }

    // ---- mtp context (2nd model) ----
    common_params mparams = params;
    mparams.model.path = mtp_gguf;
    auto mtp_init = common_init_from_params(mparams);
    llama_model * mtp_model = mtp_init->model();
    llama_context * mtp_ctx = mtp_init->context();
    if (!mtp_model || !mtp_ctx) { LOG_ERR("driver: mtp init failed\n"); return 1; }

    // ---- Thinker context (GPU-A) + conditioning tensors (for live one-shot and/or serve) ----
    std::vector<float> live_prefill, live_trailing;
    common_init_result_ptr think_init;
    llama_model * tmodel = nullptr; llama_context * tctx = nullptr;
    omni_cond::cond_tensors cond;
    if (live || serve) {
        common_params tparams = params;
        tparams.model.path = thinker_gguf;
        pin_to_gpu(tparams, gpu_thinker);
        if (dev_thinker) fprintf(stderr, "driver: Thinker -> %s (cuda%d)\n",
                                 ggml_backend_dev_description(dev_thinker), gpu_thinker);
        tparams.n_ctx = 4096;             // prompt + generated reply
        think_init = common_init_from_params(tparams);
        tmodel = think_init->model();
        tctx   = think_init->context();
        if (!tmodel || !tctx) { LOG_ERR("driver: thinker init failed\n"); return 1; }
        if (!omni_cond::load_cond_tensors(talk_raw, cond)) { LOG_ERR("driver: load_cond_tensors failed\n"); return 1; }
        cond.speaker = omni_cond::SPK_ETHAN;
    }
    if (live) {   // one-shot: generate the reply + assemble conditioning now
        std::vector<int32_t> ids; int n_prompt = 0, n_gen = 0;
        if (!run_thinker(tmodel, tctx, system_txt, prompt_txt, ids, n_prompt, n_gen, 512)) return 1;
        if (n_gen < 1) { LOG_ERR("driver: thinker produced no tokens\n"); return 1; }
        std::vector<float> empty_hidden;   // text-only: no multimodal positions
        int U = 0;
        if (!omni_cond::assemble(cond, ids, n_prompt, n_gen, g_emb.word, empty_hidden,
                                 live_prefill, live_trailing, U)) { LOG_ERR("driver: assemble failed\n"); return 1; }
        n_prefill = U + 9;
        trail_len = n_gen;
        LOG_INF("driver: live conditioning assembled (n_prefill=%d, trailing=%d)\n", n_prefill, trail_len);
        if (params.n_ctx < (uint32_t) (n_prefill + max_frames + 8)) {
            LOG_ERR("driver: talker n_ctx %d too small for prefill %d + %d frames; raise -c\n",
                    (int) params.n_ctx, n_prefill, max_frames); return 1;
        }
    }

    // ---- raw codebook tables ----
    raw_gguf gt, gm;
    if (!gt.open(talk_raw) || !gm.open(mtp_raw)) return 1;
    std::vector<float> talker_embd, tts_pad;
    int64_t a0, a1;
    if (!gt.load("talker.token_embd.weight", talker_embd, a0, a1)) return 1;  // [1024,3072]
    if (!gt.load("talker.tts_pad_embed",     tts_pad,     a0, a1)) return 1;  // [1024]
    std::vector<std::vector<float>> codec_embd(15), lm_head(15);
    for (int k = 0; k < 15; ++k) {
        if (!gm.load("code_predictor.codec_embd." + std::to_string(k) + ".weight", codec_embd[k], a0, a1)) return 1;
        if (!gm.load("code_predictor.lm_head."    + std::to_string(k) + ".weight", lm_head[k],    a0, a1)) return 1;
    }
    LOG_INF("driver: raw tables loaded (talker_embd %d rows, codec_embd/lm_head x15)\n", TALK_VOCAB);

    // ---- conditioning: live (assembled) or golden fixtures ----
    std::vector<float> prefill, trailing, tts_pad_v = tts_pad;
    if (live) {
        prefill  = std::move(live_prefill);     // [n_prefill, 1024] from omni_cond::assemble
        trailing = std::move(live_trailing);    // [trail_len, 1024]
    } else if (!serve) {                        // serve assembles per-request (no golden prefill)
        if (!read_f32(prefill_f, (size_t) n_prefill * N_EMBD, prefill)) return 1;
        if (trail_f) { if (!read_f32(trail_f, (size_t) trail_len * N_EMBD, trailing)) return 1; }
    }
    std::vector<int64_t> gcodes;
    if (codes_f) {
        gcodes.resize((size_t) N_QUANT * max_frames);
        FILE * f = fopen(codes_f, "rb");
        if (!f || fread(gcodes.data(), sizeof(int64_t), gcodes.size(), f) != gcodes.size()) {
            LOG_ERR("driver: speech-codes read failed\n"); return 1;
        }
        fclose(f);
    }
    if (tf && (gcodes.empty() || trailing.empty())) { LOG_ERR("driver: tf mode needs OMNI_SPEECH_CODES + OMNI_TRAILING\n"); return 1; }

    // ---- batch helpers (embd input) ----
    // Talker: 4D M-RoPE positions (dim-major pos[d*n+i]); MTP: 1D positions.
    auto make_batch = [&](int n_max, bool four_d) {
        llama_batch b = llama_batch_init(n_max, N_EMBD, 1);
        if (four_d) { free(b.pos); b.pos = (llama_pos *) malloc(sizeof(llama_pos) * 4 * n_max); }
        return b;
    };
    llama_batch talk_b = make_batch((live || serve) ? 1024 : n_prefill, /*four_d=*/true);
    llama_batch mtp_b  = make_batch(2,         /*four_d=*/false);

    // ---- sampling (free/live only; tf+replay stay greedy/argmax for the golden gates) ----
    const bool do_sample = !greedy && !tf;
    std::mt19937 rng(seed);
    std::vector<int> talker_hist;            // recent cb0 ids for the talker repetition penalty
    if (do_sample) LOG_INF("driver: sampling talker(temp0.9/k50/p1.0/rep1.05) mtp(k50/p0.8) seed=%u\n", seed);

    // decode helper: returns logits ptr at the last output token; result_norm captured in g_rn.
    auto talker_decode = [&](const float * embd, int n, int base_pos) -> const float * {
        talk_b.n_tokens = n;
        std::memcpy(talk_b.embd, embd, (size_t) n * N_EMBD * sizeof(float));
        for (int i = 0; i < n; ++i) {
            const int p = base_pos + i;
            talk_b.pos[0 * n + i] = p; talk_b.pos[1 * n + i] = p;
            talk_b.pos[2 * n + i] = p; talk_b.pos[3 * n + i] = 0;
            talk_b.n_seq_id[i] = 1; talk_b.seq_id[i][0] = 0;
            talk_b.logits[i] = (i == n - 1);
        }
        g_rn.got = false;
        if (llama_decode(talk_ctx, talk_b) != 0) { LOG_ERR("driver: talker decode failed\n"); exit(1); }
        return llama_get_logits_ith(talk_ctx, n - 1);
    };
    auto mtp_decode = [&](const float * embd, int n, int base_pos, bool want_last) {
        mtp_b.n_tokens = n;
        std::memcpy(mtp_b.embd, embd, (size_t) n * N_EMBD * sizeof(float));
        for (int i = 0; i < n; ++i) {
            mtp_b.pos[i] = base_pos + i;
            mtp_b.n_seq_id[i] = 1; mtp_b.seq_id[i][0] = 0;
            mtp_b.logits[i] = want_last ? (i == n - 1) : true;
        }
        g_rn.got = false;
        if (llama_decode(mtp_ctx, mtp_b) != 0) { LOG_ERR("driver: mtp decode failed\n"); exit(1); }
    };

    // MTP rollout: given past_hidden + cb0, produce cb1..cb15 (argmax). Fresh KV each frame.
    auto mtp_rollout = [&](const float * past_hidden, int cb0, int * residuals) {
        llama_memory_clear(llama_get_memory(mtp_ctx), true);
        std::vector<float> in(2 * N_EMBD);
        std::memcpy(in.data(),          past_hidden,                          N_EMBD * sizeof(float));
        std::memcpy(in.data() + N_EMBD, row_ptr(talker_embd, N_EMBD, cb0),    N_EMBD * sizeof(float));
        mtp_decode(in.data(), 2, 0, /*want_last=*/true);   // prefill -> result_norm at pos 1
        std::vector<float> logits;
        head_matmul(lm_head[0], N_EMBD, MTP_VOCAB, g_rn.buf.data(), logits);
        residuals[0] = do_sample ? sample_logits(logits, rng, 1.0f, 50, 0.8f, nullptr, 1.0f) : argmax(logits);
        for (int k = 1; k < 15; ++k) {
            const float * e = row_ptr(codec_embd[k - 1], N_EMBD, residuals[k - 1]);
            mtp_decode(e, 1, 1 + k, /*want_last=*/true);    // pos 2..15 -> result_norm
            head_matmul(lm_head[k], N_EMBD, MTP_VOCAB, g_rn.buf.data(), logits);
            residuals[k] = do_sample ? sample_logits(logits, rng, 1.0f, 50, 0.8f, nullptr, 1.0f) : argmax(logits);
        }
    };

    // build next-talker-input feedback embd from a frame's 16 codes + frame index t.
    auto build_feedback = [&](const int * codes16, int t, float * dst) {
        for (int d = 0; d < N_EMBD; ++d) dst[d] = row_ptr(talker_embd, N_EMBD, codes16[0])[d];
        for (int k = 1; k < N_QUANT; ++k) {
            const float * e = row_ptr(codec_embd[k - 1], N_EMBD, codes16[k]);
            for (int d = 0; d < N_EMBD; ++d) dst[d] += e[d];
        }
        const float * txt = (t < trail_len && !trailing.empty()) ? &trailing[(size_t) t * N_EMBD] : tts_pad_v.data();
        for (int d = 0; d < N_EMBD; ++d) dst[d] += txt[d];
    };

    // ---- in-process vocoder (live one-shot wav + serve) ----
    omni_voc::OmniVocoder voc;
    ggml_backend_t voc_gpu = nullptr, voc_cpu = nullptr;
    bool voc_ready = false;
    if ((live || serve) && vocoder_gguf) {
        voc_gpu = dev_talker ? ggml_backend_dev_init(dev_talker, nullptr) : nullptr;   // GPU-B
        voc_cpu = ggml_backend_cpu_init();
        std::vector<ggml_backend_t> vbe;
        if (voc_gpu) vbe.push_back(voc_gpu);
        vbe.push_back(voc_cpu);
        if (!voc.load(vocoder_gguf, vbe, voc_cpu)) return 1;
        voc_ready = true;
    }

    // ---- per-request synthesis (serve): prompt text -> 24 kHz mono wav ----
    auto synth_one = [&](const std::string & prompt) -> std::vector<float> {
        llama_memory_clear(llama_get_memory(tctx), true);
        std::vector<int32_t> ids; int np = 0, ng = 0;
        if (!run_thinker(tmodel, tctx, system_txt, prompt, ids, np, ng, 512) || ng < 1) return {};
        std::vector<float> pf, tr, eh; int U = 0;
        if (!omni_cond::assemble(cond, ids, np, ng, g_emb.word, eh, pf, tr, U)) return {};
        const int n_pref = U + 9;
        trailing = tr; trail_len = ng;                       // build_feedback reads these
        llama_memory_clear(llama_get_memory(talk_ctx), true);
        llama_memory_clear(llama_get_memory(mtp_ctx), true);
        const float * tl = talker_decode(pf.data(), n_pref, 0);
        std::vector<float> ph = g_rn.buf, tlg(tl, tl + TALK_VOCAB);
        std::vector<int> grid, hist;
        for (int t = 0; t < max_frames; ++t) {
            int cb0 = do_sample ? sample_logits(tlg, rng, 0.9f, 50, 1.0f, &hist, 1.05f) : argmax(tlg);
            if (cb0 == CODEC_EOS) break;
            hist.push_back(cb0); if (hist.size() > 64) hist.erase(hist.begin());
            int frame[16]; frame[0] = cb0;
            mtp_rollout(ph.data(), cb0, frame + 1);
            for (int k = 0; k < 16; ++k) grid.push_back(frame[k]);
            std::vector<float> fb(N_EMBD); build_feedback(frame, t, fb.data());
            const float * nl = talker_decode(fb.data(), 1, n_pref + t);
            ph = g_rn.buf; tlg.assign(nl, nl + TALK_VOCAB);
        }
        const int Tg = (int) grid.size() / 16;
        if (Tg == 0 || !voc_ready) return {};
        std::vector<int64_t> codes((size_t) 16 * Tg);
        for (int f = 0; f < Tg; ++f) for (int c = 0; c < 16; ++c) codes[(size_t) c * Tg + f] = grid[f * 16 + c];
        LOG_INF("serve: %d frames (%.1fs)\n", Tg, Tg / 12.5);
        return voc.decode(codes.data(), Tg, chunk_size, left_ctx);
    };

    // ---- serve mode: HTTP, POST /tts (body = prompt text or {"prompt":...}) -> audio/wav ----
    if (serve) {
        const int port = atoi(serve_port_s);
        const std::string host = envs("OMNI_HOST", "127.0.0.1");
        std::mutex mtx;                                       // models are shared single-stream
        httplib::Server svr;
        svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("ok\n", "text/plain"); });
        svr.Post("/tts", [&](const httplib::Request & req, httplib::Response & res) {
            std::lock_guard<std::mutex> lk(mtx);
            std::string prompt = req.body;
            const auto p = prompt.find("\"prompt\"");        // crude {"prompt":"..."} extraction
            if (p != std::string::npos) {
                const auto a = prompt.find('"', prompt.find(':', p));
                const auto b = (a == std::string::npos) ? std::string::npos : prompt.find('"', a + 1);
                if (a != std::string::npos && b != std::string::npos) prompt = prompt.substr(a + 1, b - a - 1);
            }
            if (prompt.empty()) { res.status = 400; res.set_content("empty prompt\n", "text/plain"); return; }
            std::vector<float> wav = synth_one(prompt);
            if (wav.empty()) { res.status = 500; res.set_content("synthesis failed\n", "text/plain"); return; }
            res.set_content(make_wav(wav, 24000), "audio/wav");
        });
        LOG_INF("driver: serving on %s:%d (POST /tts -> audio/wav; GET /health)\n", host.c_str(), port);
        svr.listen(host, port);
        if (voc_gpu) ggml_backend_free(voc_gpu);
        if (voc_cpu) ggml_backend_free(voc_cpu);
        llama_batch_free(talk_b); llama_batch_free(mtp_b); gt.close(); gm.close(); llama_backend_free();
        return 0;
    }

    // ---- prefill ----
    const float * tlogits = talker_decode(prefill.data(), n_prefill, 0);
    if (!g_rn.got) { LOG_ERR("driver: result_norm not captured on prefill\n"); return 1; }
    std::vector<float> past_hidden = g_rn.buf;   // frame-0 past_hidden
    std::vector<float> tlog(tlogits, tlogits + TALK_VOCAB);

    // ---- replay mode: feed golden gen-input-embeds incrementally (isolates decode path from feedback) ----
    if (replay) {
        if (!geninp_f) { LOG_ERR("driver: replay needs OMNI_GEN_INPUT\n"); return 1; }
        std::vector<float> gi;
        if (!read_f32(geninp_f, (size_t) max_frames * N_EMBD, gi)) return 1;
        std::vector<float> rlog;
        for (int t = 0; t < max_frames; ++t) {
            const float * nl = talker_decode(&gi[(size_t) t * N_EMBD], 1, n_prefill + t);
            rlog.insert(rlog.end(), nl, nl + TALK_VOCAB);
        }
        FILE * f = fopen((std::string(out_dir) + "/replay-logits.bin").c_str(), "wb");
        fwrite(rlog.data(), sizeof(float), rlog.size(), f); fclose(f);
        LOG_INF("driver: wrote replay-logits.bin [%d,3072] (incremental-KV decode of golden gen-input)\n", max_frames);
        llama_batch_free(talk_b); llama_batch_free(mtp_b); gt.close(); gm.close(); llama_backend_free();
        return 0;
    }

    // ---- per-frame loop ----
    std::vector<int>   grid;                       // [16 * n_frames] (frame-major: 16 per frame)
    std::vector<float> gen_logits;                 // [n_frames * 3072] talker logits per frame (tf gate)
    std::vector<float> fb_dump;                    // [n_frames * 1024] built feedback embeds (tf diag)
    int n_frames = 0;
    for (int t = 0; t < max_frames; ++t) {
        int cb0 = do_sample ? sample_logits(tlog, rng, 0.9f, 50, 1.0f, &talker_hist, 1.05f) : argmax(tlog);
        if (!tf && cb0 == CODEC_EOS) { LOG_INF("driver: codec_eos at frame %d\n", t); break; }
        talker_hist.push_back(cb0);
        if (talker_hist.size() > 64) talker_hist.erase(talker_hist.begin());

        int frame[16];
        frame[0] = cb0;
        mtp_rollout(past_hidden.data(), cb0, frame + 1);     // cb1..cb15
        for (int k = 0; k < 16; ++k) grid.push_back(frame[k]);
        n_frames++;

        // feedback: teacher-forced uses golden codes, free uses ours
        int fb[16];
        if (tf) for (int k = 0; k < 16; ++k) fb[k] = (int) gcodes[(size_t) k * max_frames + t];
        else    for (int k = 0; k < 16; ++k) fb[k] = frame[k];

        std::vector<float> feedback(N_EMBD);
        build_feedback(fb, t, feedback.data());
        if (tf) fb_dump.insert(fb_dump.end(), feedback.begin(), feedback.end());
        const float * nl = talker_decode(feedback.data(), 1, n_prefill + t);  // -> frame t+1 cb0 logits
        past_hidden = g_rn.buf;
        tlog.assign(nl, nl + TALK_VOCAB);
        if (tf) gen_logits.insert(gen_logits.end(), nl, nl + TALK_VOCAB);
    }
    LOG_INF("driver: produced %d frames\n", n_frames);

    // ---- dump ----
    std::string dir = out_dir;
    {
        std::vector<int32_t> g32(grid.begin(), grid.end());
        FILE * f = fopen((dir + "/grid.bin").c_str(), "wb");
        fwrite(g32.data(), sizeof(int32_t), g32.size(), f); fclose(f);
        LOG_INF("driver: wrote grid.bin [16,%d] (i32, frame-major)\n", n_frames);
    }
    if (tf && !gen_logits.empty()) {
        FILE * f = fopen((dir + "/talker-gen-logits.bin").c_str(), "wb");
        fwrite(gen_logits.data(), sizeof(float), gen_logits.size(), f); fclose(f);
        LOG_INF("driver: wrote talker-gen-logits.bin [%d,3072] (f32)\n", n_frames);
        FILE * f2 = fopen((dir + "/feedback.bin").c_str(), "wb");
        fwrite(fb_dump.data(), sizeof(float), fb_dump.size(), f2); fclose(f2);
        LOG_INF("driver: wrote feedback.bin [%d,1024] (f32)\n", n_frames);
    }
    // frame-0 past_hidden sanity vs mtp-prefill-embd[0] is checked by the python compare tool.

    // ---- in-process vocode (live/free one-shot, if a vocoder was loaded) -> out.wav ----
    if (voc_ready && n_frames > 0) {
        std::vector<int64_t> codes((size_t) 16 * n_frames);
        for (int f = 0; f < n_frames; ++f)
            for (int c = 0; c < 16; ++c) codes[(size_t) c * n_frames + f] = grid[(size_t) f * 16 + c];
        std::vector<float> wav = voc.decode(codes.data(), n_frames, chunk_size, left_ctx);
        std::string w = make_wav(wav, 24000);
        FILE * f = fopen((dir + "/out.wav").c_str(), "wb");
        fwrite(w.data(), 1, w.size(), f); fclose(f);
        LOG_INF("driver: wrote out.wav (%zu samples, %.1fs @ 24kHz)\n", wav.size(), wav.size() / 24000.0);
    }
    if (voc_gpu) ggml_backend_free(voc_gpu);
    if (voc_cpu) ggml_backend_free(voc_cpu);

    llama_batch_free(talk_b);
    llama_batch_free(mtp_b);
    gt.close(); gm.close();
    llama_backend_free();
    return 0;
}
