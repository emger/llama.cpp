// omni_cond.hpp — Phase-5 step-4 conditioning assembly (PRIVATE FORK; not for upstream).
//
// C++ port of tools/omni_assemble_cond.py (validated cos 1.0 vs the golden fixtures). Builds the
// Talker prefill-embeds + per-frame trailing-text-hidden that HF
// Qwen3OmniMoeForConditionalGeneration.generate() feeds into talker.generate(inputs_embeds=...).
//
// Two-stream, switched per token by a multimodal mask:
//   text positions       -> text_proj(word_embed)        [word_embed = thinker hidden_states[0]]
//   audio/img/video pos   -> hidden_proj(l_out-23 hidden) [thinker hidden_states[24]]
// For a TEXT-ONLY prompt there are no multimodal positions, so only text_proj is exercised and the
// `hidden` argument is unused (may be empty).
//
// Assistant layout (HF _get_talker_assistant_parts), with ah[k] = text_proj(word[asst_start+k]):
//   prefill[U+0..2] = ah[0..2]                                  (im_start, assistant, '\n')
//   prefill[U+3]    = tts_pad + e(nothink)
//   prefill[U+4]    = tts_pad + e(think_bos)
//   prefill[U+5]    = tts_pad + e(think_eos)
//   prefill[U+6]    = tts_pad + e(speaker)
//   prefill[U+7]    = tts_bos + e(codec_pad)
//   prefill[U+8]    = ah[3] (= text_proj(word[first generated token])) + e(codec_bos)
//   trailing[i]     = text_proj(word[gen token i+1])  for i in 0..m-2 ; trailing[m-1] = tts_eos
// where e(x) = talker codec embedding row x, and m = number of generated content tokens.

#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace omni_cond {

// chatml / role ids (Qwen3-Omni)
enum {
    IM_START = 151644, ROLE_SYSTEM = 8948, ROLE_USER = 872, ROLE_ASSISTANT = 77091,
    TOK_AUDIO = 151675, TOK_IMAGE = 151655, TOK_VIDEO = 151656,
    CODEC_NOTHINK = 2155, CODEC_THINK_BOS = 2156, CODEC_THINK_EOS = 2157,
    CODEC_PAD = 2148, CODEC_BOS = 2149,
    SPK_CHELSIE = 2301, SPK_ETHAN = 2302, SPK_AIDEN = 2303,
    THINKER_HIDDEN = 2048, TALKER_EMBD = 1024, TALKER_VOCAB = 3072,
};

struct cond_tensors {
    // text_proj / hidden_proj ResizeMLPs: 2048 -> silu -> 2048 -> 1024. weights row-major [out, in].
    std::vector<float> tp_w1, tp_b1, tp_w2, tp_b2;
    std::vector<float> hp_w1, hp_b1, hp_w2, hp_b2;
    std::vector<float> tts_bos, tts_eos, tts_pad;   // [1024]
    std::vector<float> codec_embd;                  // talker token_embd, [TALKER_VOCAB * 1024], row-major
    int speaker = SPK_ETHAN;
};

// y[o] = b[o] + sum_i W[o*in + i] * x[i]   (W row-major [out, in]; b may be null)
inline void matvec(int out_dim, int in_dim, const float * W, const float * b,
                   const float * x, float * y) {
    for (int o = 0; o < out_dim; ++o) {
        const float * w = W + (size_t) o * in_dim;
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < in_dim; ++i) acc += w[i] * x[i];
        y[o] = acc;
    }
}

// fc2(silu(fc1(x))): x[2048] -> y[1024]
inline void resize_mlp(const std::vector<float> & w1, const std::vector<float> & b1,
                       const std::vector<float> & w2, const std::vector<float> & b2,
                       const float * x, float * y) {
    float h[THINKER_HIDDEN];
    matvec(THINKER_HIDDEN, THINKER_HIDDEN, w1.data(), b1.data(), x, h);
    for (int i = 0; i < THINKER_HIDDEN; ++i) h[i] = h[i] / (1.0f + std::exp(-h[i]));  // silu
    matvec(TALKER_EMBD, THINKER_HIDDEN, w2.data(), b2.data(), h, y);
}

inline void text_proj(const cond_tensors & c, const float * x, float * y) {
    resize_mlp(c.tp_w1, c.tp_b1, c.tp_w2, c.tp_b2, x, y);
}
inline void hidden_proj(const cond_tensors & c, const float * x, float * y) {
    resize_mlp(c.hp_w1, c.hp_b1, c.hp_w2, c.hp_b2, x, y);
}

inline const float * codec_row(const cond_tensors & c, int row) {
    return c.codec_embd.data() + (size_t) row * TALKER_EMBD;
}

// --------------------------------- raw gguf f16/f32 -> f32 loader ---------------------------------
struct cond_raw_gguf {
    struct gguf_context * gctx = nullptr;
    struct ggml_context * meta = nullptr;
    FILE * f = nullptr;
    size_t data_off = 0;
    std::string path;

    bool open(const std::string & p) {
        path = p;
        struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &meta };
        gctx = gguf_init_from_file(p.c_str(), gp);
        if (!gctx) { fprintf(stderr, "omni_cond: cannot open gguf %s\n", p.c_str()); return false; }
        data_off = gguf_get_data_offset(gctx);
        f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "omni_cond: cannot reopen %s\n", p.c_str()); return false; }
        return true;
    }
    bool load(const std::string & name, std::vector<float> & out) {
        struct ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (!t) { fprintf(stderr, "omni_cond: tensor '%s' not in %s\n", name.c_str(), path.c_str()); return false; }
        const int64_t idx = gguf_find_tensor(gctx, name.c_str());
        const size_t off = data_off + gguf_get_tensor_offset(gctx, idx);
        const int64_t n = ggml_nelements(t);
        out.resize(n);
#ifdef _WIN32
        const int seek_rc = _fseeki64(f, (long long) off, SEEK_SET);
#else
        const int seek_rc = fseeko(f, (off_t) off, SEEK_SET);
#endif
        if (t->type == GGML_TYPE_F32) {
            if (seek_rc != 0 || fread(out.data(), sizeof(float), n, f) != (size_t) n) {
                fprintf(stderr, "omni_cond: short read f32 '%s'\n", name.c_str()); return false;
            }
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(n);
            if (seek_rc != 0 || fread(tmp.data(), sizeof(ggml_fp16_t), n, f) != (size_t) n) {
                fprintf(stderr, "omni_cond: short read f16 '%s'\n", name.c_str()); return false;
            }
            ggml_fp16_to_fp32_row(tmp.data(), out.data(), n);
        } else {
            fprintf(stderr, "omni_cond: '%s' unsupported type %d\n", name.c_str(), (int) t->type); return false;
        }
        return true;
    }
    void close() { if (f) fclose(f); if (gctx) gguf_free(gctx); if (meta) ggml_free(meta);
                   f = nullptr; gctx = nullptr; meta = nullptr; }
};

// Load the 12 conditioning tensors from the original DeepMentor talker-f16.gguf (talker.* prefix).
inline bool load_cond_tensors(const std::string & talker_raw, cond_tensors & c) {
    cond_raw_gguf g;
    if (!g.open(talker_raw)) return false;
    bool ok = true;
    ok &= g.load("talker.text_proj.fc1.weight",   c.tp_w1);
    ok &= g.load("talker.text_proj.fc1.bias",     c.tp_b1);
    ok &= g.load("talker.text_proj.fc2.weight",   c.tp_w2);
    ok &= g.load("talker.text_proj.fc2.bias",     c.tp_b2);
    ok &= g.load("talker.hidden_proj.fc1.weight", c.hp_w1);
    ok &= g.load("talker.hidden_proj.fc1.bias",   c.hp_b1);
    ok &= g.load("talker.hidden_proj.fc2.weight", c.hp_w2);
    ok &= g.load("talker.hidden_proj.fc2.bias",   c.hp_b2);
    ok &= g.load("talker.tts_bos_embed",          c.tts_bos);
    ok &= g.load("talker.tts_eos_embed",          c.tts_eos);
    ok &= g.load("talker.tts_pad_embed",          c.tts_pad);
    ok &= g.load("talker.token_embd.weight",      c.codec_embd);
    g.close();
    return ok;
}

// Assemble prefill + trailing.
//   ids       : [n_prompt + n_gen] token ids (prompt then generated)
//   word      : [(n_prompt + n_gen) * 2048] thinker word embeds (hidden_states[0]), row-major
//   hidden    : [n_prompt * 2048] thinker l_out-23 (hidden_states[24]); may be empty if no mm positions
//   n_prompt  : prompt length
//   n_gen     : number of generated content tokens (exclude the terminating im_end)
//   -> prefill: [(U + 9) * 1024],  trailing: [n_gen * 1024]   (U = #user-segment positions)
inline bool assemble(const cond_tensors & c,
                     const std::vector<int32_t> & ids, int n_prompt, int n_gen,
                     const std::vector<float> & word, const std::vector<float> & hidden,
                     std::vector<float> & prefill, std::vector<float> & trailing,
                     int & U_out) {
    auto is_mm = [](int id) { return id == TOK_AUDIO || id == TOK_IMAGE || id == TOK_VIDEO; };

    // ---- chatml segments over the prompt ----
    std::vector<int> im_starts;
    for (int i = 0; i < n_prompt; ++i) if (ids[i] == IM_START) im_starts.push_back(i);
    if (im_starts.empty()) { fprintf(stderr, "omni_cond: no <|im_start|> in prompt\n"); return false; }

    int asst_start = -1;
    std::vector<float> user_part;   // [U * 1024]
    int U = 0;
    for (size_t k = 0; k < im_starts.size(); ++k) {
        const int s = im_starts[k];
        const int e = (k + 1 < im_starts.size()) ? im_starts[k + 1] : n_prompt;
        const int role = ids[s + 1];
        if (role == ROLE_SYSTEM) continue;
        if (role == ROLE_ASSISTANT) { asst_start = s; continue; }  // runs into generated tokens
        if (role == ROLE_USER) {
            for (int p = s; p < e; ++p) {
                float y[TALKER_EMBD];
                if (is_mm(ids[p])) {
                    if ((int) hidden.size() < (p + 1) * THINKER_HIDDEN) {
                        fprintf(stderr, "omni_cond: mm position %d but no l_out-23 hidden provided\n", p);
                        return false;
                    }
                    hidden_proj(c, &hidden[(size_t) p * THINKER_HIDDEN], y);
                } else {
                    text_proj(c, &word[(size_t) p * THINKER_HIDDEN], y);
                }
                user_part.insert(user_part.end(), y, y + TALKER_EMBD);
                ++U;
            }
        }
    }
    if (asst_start < 0) { fprintf(stderr, "omni_cond: no assistant segment\n"); return false; }

    // ---- assistant prefill (9 positions) ----
    prefill.assign((size_t) (U + 9) * TALKER_EMBD, 0.0f);
    std::memcpy(prefill.data(), user_part.data(), user_part.size() * sizeof(float));
    float * ap = prefill.data() + (size_t) U * TALKER_EMBD;

    // ah[0..2] from prompt's assistant prefix tokens; ah[3] from first generated token (index n_prompt)
    for (int k = 0; k < 3; ++k) text_proj(c, &word[(size_t) (asst_start + k) * THINKER_HIDDEN], ap + (size_t) k * TALKER_EMBD);

    auto add_pad_plus = [&](int pos, const float * pad, int codec_id) {
        const float * e = codec_row(c, codec_id);
        for (int d = 0; d < TALKER_EMBD; ++d) ap[(size_t) pos * TALKER_EMBD + d] = pad[d] + e[d];
    };
    add_pad_plus(3, c.tts_pad.data(), CODEC_NOTHINK);
    add_pad_plus(4, c.tts_pad.data(), CODEC_THINK_BOS);
    add_pad_plus(5, c.tts_pad.data(), CODEC_THINK_EOS);
    add_pad_plus(6, c.tts_pad.data(), c.speaker);
    add_pad_plus(7, c.tts_bos.data(), CODEC_PAD);
    // pos 8 = text_proj(word[first gen]) + e(codec_bos)
    {
        float ah3[TALKER_EMBD];
        text_proj(c, &word[(size_t) n_prompt * THINKER_HIDDEN], ah3);
        const float * e = codec_row(c, CODEC_BOS);
        for (int d = 0; d < TALKER_EMBD; ++d) ap[(size_t) 8 * TALKER_EMBD + d] = ah3[d] + e[d];
    }

    // ---- trailing (n_gen positions): gen tokens 1..n_gen-1 then tts_eos ----
    trailing.assign((size_t) n_gen * TALKER_EMBD, 0.0f);
    for (int i = 0; i + 1 < n_gen; ++i)
        text_proj(c, &word[(size_t) (n_prompt + i + 1) * THINKER_HIDDEN], &trailing[(size_t) i * TALKER_EMBD]);
    std::memcpy(&trailing[(size_t) (n_gen - 1) * TALKER_EMBD], c.tts_eos.data(), TALKER_EMBD * sizeof(float));

    U_out = U;
    return true;
}

} // namespace omni_cond
