// omni-talker-probe — Phase-2 validation tool (PRIVATE FORK; not for upstream).
//
// Feeds a precomputed [n_pos, n_embd=1024] f32 embedding matrix straight into the Qwen3-Omni
// Talker (arch qwen3omni-talker; bypassing the codec-token embedding table) and dumps selected
// graph tensors to raw-f32 .bin via the eval callback. Mirrors omni-hidden-probe but adds the
// 4D M-RoPE position buffer the Talker needs (the model uses LLAMA_ROPE_TYPE_IMROPE).
//
// Purpose: validate the Talker forward graph against the golden trace —
//   feed reference/talker-prefill-embd.bin [182,1024]   -> compare result_output last col vs talker-prefill-logits.bin [3072]
//   feed reference/talker-gen-input-embeds.bin [84,1024] -> compare result_output vs talker-gen-all-logits.bin [84,3072]
//
// Env config (model flags -m/-ngl/-c go through common_params_parse as usual):
//   OMNI_EMBD_FILE  input embeddings, raw f32, row-major [n_pos, n_embd]
//   OMNI_N_EMBD     embedding dim (must equal model n_embd), e.g. 1024
//   OMNI_N_POS      number of positions/rows
//   OMNI_OUT_DIR    directory for <tensor-name>.bin dumps
//   OMNI_DUMP       comma-separated ggml tensor names to dump (default "result_output")
//   OMNI_POS_FILE   optional: int32 positions, [4 * n_pos], dim-major (pos[d*n_pos + i]).
//                   If unset, uses sequential text-style positions: dims 0..2 = i, dim 3 = 0.
//   OMNI_LOGITS_LAST  optional: "1" => request logits only at the last position (prefill check)

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct probe_cb_data {
    std::string           out_dir;
    std::set<std::string> want;
    std::set<std::string> done;
    std::vector<uint8_t>  scratch;
};

static std::vector<std::string> split_csv(const char * s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char * p = s; *p; ++p) {
        if (*p == ',') { if (!cur.empty()) { out.push_back(cur); cur.clear(); } }
        else cur += *p;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static bool probe_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (probe_cb_data *) user_data;
    if (ask) {
        return true;
    }
    const std::string name = t->name;
    if (d->want.find(name) == d->want.end() || d->done.count(name)) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(t);
    const uint8_t * src;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        src = (const uint8_t *) t->data;
    } else {
        d->scratch.resize(nbytes);
        ggml_backend_tensor_get(t, d->scratch.data(), 0, nbytes);
        src = d->scratch.data();
    }
    const std::string path = d->out_dir + "/" + name + ".bin";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { LOG_ERR("probe: cannot open %s for writing\n", path.c_str()); return true; }
    fwrite(src, 1, nbytes, f);
    fclose(f);
    d->done.insert(name);
    LOG_INF("probe: dumped %-16s type=%-6s ne=[%lld, %lld, %lld, %lld] -> %s (%zu bytes)\n",
            name.c_str(), ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
            path.c_str(), nbytes);
    return true;
}

static bool read_f32_file(const std::string & path, size_t count, std::vector<float> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { LOG_ERR("probe: cannot open %s\n", path.c_str()); return false; }
    out.resize(count);
    const size_t got = fread(out.data(), sizeof(float), count, f);
    fclose(f);
    if (got != count) { LOG_ERR("probe: %s has %zu floats, expected %zu\n", path.c_str(), got, count); return false; }
    return true;
}

static bool read_i32_file(const std::string & path, size_t count, std::vector<int32_t> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { LOG_ERR("probe: cannot open %s\n", path.c_str()); return false; }
    out.resize(count);
    const size_t got = fread(out.data(), sizeof(int32_t), count, f);
    fclose(f);
    if (got != count) { LOG_ERR("probe: %s has %zu ints, expected %zu\n", path.c_str(), got, count); return false; }
    return true;
}

int main(int argc, char ** argv) {
    const char * embd_file = std::getenv("OMNI_EMBD_FILE");
    const char * out_dir   = std::getenv("OMNI_OUT_DIR");
    const char * dump_csv  = std::getenv("OMNI_DUMP");
    const char * n_embd_s  = std::getenv("OMNI_N_EMBD");
    const char * n_pos_s   = std::getenv("OMNI_N_POS");
    const char * pos_file  = std::getenv("OMNI_POS_FILE");
    const char * lastonly  = std::getenv("OMNI_LOGITS_LAST");
    if (!embd_file || !out_dir || !n_embd_s || !n_pos_s) {
        fprintf(stderr, "set OMNI_EMBD_FILE, OMNI_OUT_DIR, OMNI_N_EMBD, OMNI_N_POS (OMNI_DUMP optional)\n");
        return 1;
    }
    const int n_embd_in = atoi(n_embd_s);
    const int n_pos     = atoi(n_pos_s);

    probe_cb_data cb_data;
    cb_data.out_dir = out_dir;
    for (auto & n : split_csv(dump_csv ? dump_csv : "result_output")) cb_data.want.insert(n);

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.cb_eval           = probe_cb_eval;
    params.cb_eval_user_data = &cb_data;
    params.warmup            = false;
    if (params.n_ctx < (uint32_t) n_pos) params.n_ctx = n_pos;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) { LOG_ERR("probe: failed to init model/ctx\n"); return 1; }

    const int n_embd = llama_model_n_embd(model);
    if (n_embd != n_embd_in) {
        LOG_ERR("probe: model n_embd=%d but OMNI_N_EMBD=%d\n", n_embd, n_embd_in);
        return 1;
    }

    std::vector<float> embd;
    if (!read_f32_file(embd_file, (size_t) n_pos * n_embd, embd)) return 1;
    LOG_INF("probe: loaded %d x %d embeddings from %s\n", n_pos, n_embd, embd_file);

    // 4D M-RoPE positions, dim-major: pos[d*n_pos + i]. Either from a fixture or sequential.
    const int n_pos_per = 4;
    std::vector<int32_t> pos4(n_pos_per * n_pos);
    if (pos_file) {
        if (!read_i32_file(pos_file, (size_t) n_pos_per * n_pos, pos4)) return 1;
        LOG_INF("probe: loaded 4x%d M-RoPE positions from %s\n", n_pos, pos_file);
    } else {
        for (int i = 0; i < n_pos; ++i) {
            pos4[0 * n_pos + i] = i;
            pos4[1 * n_pos + i] = i;
            pos4[2 * n_pos + i] = i;
            pos4[3 * n_pos + i] = 0;
        }
        LOG_INF("probe: using sequential text-style 4D positions (dims 0..2 = i, dim 3 = 0)\n");
    }

    // Build an embeddings batch. Reallocate pos to hold 4*n_pos (llama_batch_init gives only n_pos).
    llama_batch batch = llama_batch_init(n_pos, n_embd, 1);
    batch.n_tokens = n_pos;
    memcpy(batch.embd, embd.data(), (size_t) n_pos * n_embd * sizeof(float));
    free(batch.pos);
    batch.pos = (llama_pos *) malloc(sizeof(llama_pos) * n_pos_per * n_pos);
    for (int j = 0; j < n_pos_per; ++j) {
        for (int i = 0; i < n_pos; ++i) {
            batch.pos[j * n_pos + i] = pos4[j * n_pos + i];
        }
    }
    const bool last_only = lastonly && lastonly[0] == '1';
    for (int i = 0; i < n_pos; ++i) {
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = last_only ? (i == n_pos - 1) : true;
    }

    if (llama_decode(ctx, batch) != 0) {
        LOG_ERR("probe: llama_decode failed\n");
        return 1;
    }

    for (const auto & n : cb_data.want) {
        if (!cb_data.done.count(n)) LOG_ERR("probe: WARNING never dumped '%s'\n", n.c_str());
    }

    llama_batch_free(batch);
    llama_backend_free();
    return 0;
}
