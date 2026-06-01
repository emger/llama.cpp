// omni-hidden-probe — Phase-1 verification tool (PRIVATE FORK; not for upstream).
//
// Feeds a precomputed [n_pos, n_embd] f32 embedding matrix straight into the Thinker
// (bypassing the token-embedding table and the audio encoder) and dumps selected
// intermediate graph tensors to raw-f32 .bin files via the eval callback.
//
// Purpose: decide which Thinker hidden state the Qwen3-Omni Talker consumes
// (`talker.accept_hidden_layer = 24`) by comparing the dumped per-layer outputs
// against reference/thinker-hidden.bin [176, 2048].
//
// Config is read from env vars so we don't fight common_params_parse for custom flags:
//   OMNI_EMBD_FILE  path to input embeddings, raw f32, row-major [n_pos, n_embd]
//   OMNI_N_EMBD     embedding dim (must equal the model's n_embd), e.g. 2048
//   OMNI_N_POS      number of positions/rows, e.g. 176
//   OMNI_OUT_DIR    directory to write <tensor-name>.bin dumps
//   OMNI_DUMP       comma-separated ggml tensor names to dump,
//                   e.g. "l_out-22,l_out-23,l_out-24,l_out-47,result_norm"
//
// Standard model flags (-m, -ngl, -c, ...) go through common_params_parse as usual.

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
    std::set<std::string> want;     // tensor names to dump
    std::set<std::string> done;     // already dumped (dump first occurrence only)
    std::vector<uint8_t>  scratch;  // backend->host copy buffer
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

// Called per graph node during compute. ask=true -> "are you interested?"; we say yes.
// ask=false -> the follow-up where we can read the data.
static bool probe_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (probe_cb_data *) user_data;
    if (ask) {
        return true; // we filter on the data pass
    }

    const std::string name = t->name;
    if (d->want.find(name) == d->want.end() || d->done.count(name)) {
        return true; // not wanted (or already dumped); let the graph continue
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
    if (!f) {
        LOG_ERR("probe: cannot open %s for writing\n", path.c_str());
        return true;
    }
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
    if (got != count) {
        LOG_ERR("probe: %s has %zu floats, expected %zu\n", path.c_str(), got, count);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    const char * embd_file = std::getenv("OMNI_EMBD_FILE");
    const char * out_dir   = std::getenv("OMNI_OUT_DIR");
    const char * dump_csv  = std::getenv("OMNI_DUMP");
    const char * n_embd_s  = std::getenv("OMNI_N_EMBD");
    const char * n_pos_s   = std::getenv("OMNI_N_POS");
    if (!embd_file || !out_dir || !dump_csv || !n_embd_s || !n_pos_s) {
        fprintf(stderr, "set OMNI_EMBD_FILE, OMNI_OUT_DIR, OMNI_DUMP, OMNI_N_EMBD, OMNI_N_POS\n");
        return 1;
    }
    const int n_embd_in = atoi(n_embd_s);
    const int n_pos     = atoi(n_pos_s);

    probe_cb_data cb_data;
    cb_data.out_dir = out_dir;
    for (auto & n : split_csv(dump_csv)) cb_data.want.insert(n);

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    params.cb_eval           = probe_cb_eval;
    params.cb_eval_user_data  = &cb_data;
    params.warmup             = false;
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

    // Build an embeddings batch: feed precomputed vectors, ask for outputs at ALL
    // positions so the final-layer tensors (l_out-<last>, result_norm) also cover the
    // full sequence — letting the comparison test both the mid-layer and final-layer
    // hypotheses. Intermediate l_out-* are full-sequence regardless.
    llama_batch batch = llama_batch_init(n_pos, n_embd, 1);
    batch.n_tokens = n_pos;
    memcpy(batch.embd, embd.data(), (size_t) n_pos * n_embd * sizeof(float));
    for (int i = 0; i < n_pos; ++i) {
        batch.pos[i]        = i;
        batch.n_seq_id[i]   = 1;
        batch.seq_id[i][0]  = 0;
        batch.logits[i]     = true;
    }

    if (llama_decode(ctx, batch) != 0) {
        LOG_ERR("probe: llama_decode failed\n");
        return 1;
    }

    // Report which requested tensors were never seen (e.g. name typo / fused away).
    for (const auto & n : cb_data.want) {
        if (!cb_data.done.count(n)) LOG_ERR("probe: WARNING never dumped '%s'\n", n.c_str());
    }

    llama_batch_free(batch);
    llama_backend_free();
    return 0;
}
