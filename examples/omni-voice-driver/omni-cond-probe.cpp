// omni-cond-probe — Phase-5 step-4 conditioning-assembly gate (PRIVATE FORK; not for upstream).
//
// Validates the C++ port in omni_cond.hpp against the golden jfk fixtures, the same comparison
// tools/omni_assemble_cond.py makes in Python (which scored cos 1.0). Reproduces:
//   talker-prefill-embd.bin        [182, 1024]
//   talker-trailing-text-hidden.bin[ 26, 1024]
// using prompt word-embeds (thinker-input-embd.bin), l_out-23 (thinker-hidden.bin), prompt ids
// (thinker-token-ids.bin), and the 26 greedy generated tokens (argmax thinker-logits.bin) whose
// word-embeds are dequantized from thinker-q8_0.gguf token_embd (Q8_0). If this matches, the live
// driver can trust assemble() with thinker-tapped word-embeds instead of the golden prefill.
//
// Env:
//   OMNI_TALKER_RAW  talker-f16.gguf      (the 12 conditioning tensors)
//   OMNI_THINKER_GGUF thinker-q8_0.gguf   (token_embd for the 26 generated word-embeds)
//   OMNI_REF_DIR     reference/           (the fixtures)

#include "omni_cond.hpp"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace omni_cond;

static const char * envs(const char * k) { const char * v = std::getenv(k); return v ? v : nullptr; }

static bool read_f32(const std::string & p, size_t n, std::vector<float> & out) {
    FILE * f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "open %s\n", p.c_str()); return false; }
    out.resize(n); size_t g = fread(out.data(), sizeof(float), n, f); fclose(f);
    if (g != n) { fprintf(stderr, "%s: got %zu want %zu f32\n", p.c_str(), g, n); return false; }
    return true;
}
static bool read_i32(const std::string & p, std::vector<int32_t> & out) {
    FILE * f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "open %s\n", p.c_str()); return false; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    out.resize(sz / 4); size_t g = fread(out.data(), 4, out.size(), f); fclose(f);
    return g == out.size();
}

static double cosine(const float * a, const float * b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) { dot += (double) a[i] * b[i]; na += (double) a[i] * a[i]; nb += (double) b[i] * b[i]; }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-20);
}

int main() {
    const char * talker_raw  = envs("OMNI_TALKER_RAW");
    const char * thinker_gguf = envs("OMNI_THINKER_GGUF");
    const char * ref_dir     = envs("OMNI_REF_DIR");
    if (!talker_raw || !thinker_gguf || !ref_dir) {
        fprintf(stderr, "set OMNI_TALKER_RAW, OMNI_THINKER_GGUF, OMNI_REF_DIR\n"); return 1;
    }
    const std::string ref = ref_dir;

    // ---- conditioning tensors ----
    cond_tensors c;
    if (!load_cond_tensors(talker_raw, c)) return 1;
    c.speaker = SPK_ETHAN;

    // ---- fixtures ----
    std::vector<int32_t> prompt_ids;
    if (!read_i32(ref + "/thinker-token-ids.bin", prompt_ids)) return 1;
    const int n_prompt = (int) prompt_ids.size();
    std::vector<float> word_prompt, hidden;
    if (!read_f32(ref + "/thinker-input-embd.bin", (size_t) n_prompt * 2048, word_prompt)) return 1;
    if (!read_f32(ref + "/thinker-hidden.bin",     (size_t) n_prompt * 2048, hidden)) return 1;
    std::vector<float> gold_prefill, gold_trail;
    if (!read_f32(ref + "/talker-prefill-embd.bin",         (size_t) 182 * 1024, gold_prefill)) return 1;
    if (!read_f32(ref + "/talker-trailing-text-hidden.bin", (size_t)  26 * 1024, gold_trail)) return 1;

    // ---- greedy generated ids (argmax thinker-logits[27,152064]) ----
    std::vector<float> logits;
    if (!read_f32(ref + "/thinker-logits.bin", (size_t) 27 * 152064, logits)) return 1;
    const int n_gen = 26;                       // fixture uses 26 content tokens (matches gold_trail rows)
    std::vector<int32_t> gen_ids(n_gen);
    for (int t = 0; t < n_gen; ++t) {
        const float * row = &logits[(size_t) t * 152064];
        int best = 0; float bv = row[0];
        for (int v = 1; v < 152064; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
        gen_ids[t] = best;
    }

    // ---- dequant the 26 generated word-embeds from thinker-q8_0 token_embd ----
    std::vector<float> word(((size_t) n_prompt + n_gen) * 2048);
    std::memcpy(word.data(), word_prompt.data(), word_prompt.size() * sizeof(float));
    {
        struct ggml_context * meta = nullptr;
        struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ &meta };
        struct gguf_context * gctx = gguf_init_from_file(thinker_gguf, gp);
        if (!gctx) { fprintf(stderr, "open %s\n", thinker_gguf); return 1; }
        struct ggml_tensor * t = ggml_get_tensor(meta, "token_embd.weight");
        if (!t) { fprintf(stderr, "no token_embd.weight in %s\n", thinker_gguf); return 1; }
        const int64_t idx = gguf_find_tensor(gctx, "token_embd.weight");
        const size_t base = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, idx);
        const size_t row_bytes = ggml_row_size(t->type, 2048);   // Q8_0 row size
        const ggml_type_traits * tr = ggml_get_type_traits(t->type);
        FILE * f = fopen(thinker_gguf, "rb");
        std::vector<uint8_t> rb(row_bytes);
        for (int g = 0; g < n_gen; ++g) {
            const size_t off = base + (size_t) gen_ids[g] * row_bytes;
#ifdef _WIN32
            _fseeki64(f, (long long) off, SEEK_SET);
#else
            fseeko(f, (off_t) off, SEEK_SET);
#endif
            if (fread(rb.data(), 1, row_bytes, f) != row_bytes) { fprintf(stderr, "short read gen embd\n"); return 1; }
            tr->to_float(rb.data(), &word[((size_t) n_prompt + g) * 2048], 2048);
        }
        fclose(f);
        gguf_free(gctx); ggml_free(meta);
    }

    // ---- ids = prompt ++ gen ----
    std::vector<int32_t> ids = prompt_ids;
    ids.insert(ids.end(), gen_ids.begin(), gen_ids.end());

    // ---- assemble ----
    std::vector<float> prefill, trailing; int U = 0;
    if (!assemble(c, ids, n_prompt, n_gen, word, hidden, prefill, trailing, U)) return 1;
    printf("* assembled: U=%d  prefill[%d,1024]  trailing[%d,1024]\n", U, U + 9, n_gen);

    const int N = U + 9;
    if (N != 182) printf("  !! prefill rows %d != 182 (prompt structure differs from fixture)\n", N);

    // ---- gates ----
    double pc_min = 1e9, pc_sum = 0; int pc_worst = -1;
    for (int i = 0; i < N && i < 182; ++i) {
        double pc = cosine(&prefill[(size_t) i * 1024], &gold_prefill[(size_t) i * 1024], 1024);
        pc_sum += pc; if (pc < pc_min) { pc_min = pc; pc_worst = i; }
    }
    double prefill_cos = cosine(prefill.data(), gold_prefill.data(), (size_t) std::min(N,182) * 1024);
    printf("\n=== PREFILL [%d,1024] vs golden ===\n", std::min(N,182));
    printf("  overall cos %.6f   per-pos min %.6f (pos%d)  mean %.6f\n",
           prefill_cos, pc_min, pc_worst, pc_sum / std::min(N,182));
    for (int k = 3; k <= 8; ++k) {
        const char * lbl[] = {"nothink","think_bos","think_eos","speaker","codec_bos/tts_bos","gen0+codec_bos"};
        printf("    assistant pos%d (%s): cos %.6f\n", k, lbl[k-3],
               cosine(&prefill[(size_t)(U+k)*1024], &gold_prefill[(size_t)(U+k)*1024], 1024));
    }

    double tc_min = 1e9, tc_sum = 0;
    for (int i = 0; i < n_gen; ++i) {
        double tc = cosine(&trailing[(size_t) i * 1024], &gold_trail[(size_t) i * 1024], 1024);
        tc_sum += tc; if (tc < tc_min) tc_min = tc;
    }
    double trail_cos = cosine(trailing.data(), gold_trail.data(), (size_t) n_gen * 1024);
    printf("\n=== TRAILING [%d,1024] vs golden ===\n", n_gen);
    printf("  overall cos %.6f   per-pos min %.6f  mean %.6f  (pos25 tts_eos: %.6f)\n",
           trail_cos, tc_min, tc_sum / n_gen,
           cosine(&trailing[(size_t)25*1024], &gold_trail[(size_t)25*1024], 1024));

    const bool pass = prefill_cos > 0.99 && trail_cos > 0.99 && (N == 182);
    printf("\nVERDICT: %s (prefill cos %.6f, trailing cos %.6f)\n", pass ? "PASS" : "FAIL", prefill_cos, trail_cos);
    return pass ? 0 : 1;
}
