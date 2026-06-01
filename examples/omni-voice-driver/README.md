# Qwen3-Omni native voice-out for llama.cpp

This branch adds **native end-to-end speech generation for Qwen3-Omni-30B-A3B-Instruct**
to llama.cpp — the Thinker → Talker → MTP → Code2Wav path that, off-the-shelf, only runs in
vLLM-Omni / HF transformers (≈4-bit floor, two cards). Here it runs from sub-4-bit GGUFs on a
single-model-per-card layout (the Talker stack fits one ~16 GB card; the Thinker the other).

It is **scoped to this use case**, not a general TTS framework, and it is **not upstreamed**
(see [ggml-org/llama.cpp#21956](https://github.com/ggml-org/llama.cpp/issues/21956) for the
tracking discussion). Every stage was validated tensor-by-tensor against the DeepMentor golden
trace (talker prefill cos 1.0, 84-frame gen cos 0.99996, MTP 15/15 exact, vocoder STFT-mag cos
0.9997).

## What's here

**Two new arches** (`src/llama-arch.*`, `src/llama-model.cpp`, `src/models/`):

- `qwen3omni-talker` — 20-layer MoE: qwen3vl attention (per-head QK-norm + interleaved M-RoPE /
  `IMROPE`) + qwen2moe FFN (128 experts / 6 active + sigmoid-gated shared expert) + codec head
  (vocab 3072). Emits codebook-0.
- `qwen3omni-mtp` — 5-layer dense Qwen3 trunk (GQA 16/8, 1D NEOX rope) that predicts the 15
  residual codebooks. Per-step head/embedding selection is done by the driver, not the graph.

**The Code2Wav vocoder** is a standalone ggml graph (it upsamples 1920×, so it can't be a fixed-
token decode arch) — see `examples/omni-vocoder-probe/` and `omni_vocoder.hpp`.

**Examples:**

| dir | what |
|---|---|
| `omni-hidden-probe` / `omni-talker-probe` / `omni-mtp-probe` / `omni-vocoder-probe` | per-stage golden-trace validation harnesses |
| `omni-voice-driver` | the end-to-end driver: text → speech, two-GPU device split, optional HTTP endpoint |

## Models

Per-component GGUFs from **[DeepMentor/qwen3-omni-30B-a3b-instruct-gguf](https://huggingface.co/DeepMentor/qwen3-omni-30B-a3b-instruct-gguf)**
(`talker`, `mtp`, `vocoder`, `thinker`) plus its `reference/` golden trace.

> **Note:** the DeepMentor talker/mtp GGUFs use bare, un-prefixed metadata and `talker.`/
> `code_predictor.`-prefixed tensor names. The arches above expect standard `qwen3omni-talker.*`
> / `qwen3omni-mtp.*` metadata + tensor names, so the GGUFs must be **re-keyed first** (rename
> tensors, add `rope.dimension_sections=[24,20,20,0]` for the talker, `tokenizer.ggml.model=none`).
> The Python prep/conditioning tooling that does this (and the voice-clone training pipeline)
> lives in the companion project, not this branch.

## Build

```sh
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release --target \
  llama-omni-voice-driver llama-omni-vocoder-probe
```

## Run

The vocoder probe (codes → wav), useful on its own:

```sh
OMNI_CODES_FILE=speech-codes.bin OMNI_N_FRAMES=84 OMNI_OUT=out.f32 \
  ./build/bin/llama-omni-vocoder-probe vocoder-f16.gguf
```

The driver in server mode — loads all three models once and serves `POST /tts`:

```sh
OMNI_SERVE=8080 OMNI_THINKER_GGUF=thinker-Q3_K_S.gguf \
OMNI_GPU_THINKER=0 OMNI_GPU_TALKER=1 \
  ./build/bin/llama-omni-voice-driver qwen3omni-talker-f16.gguf qwen3omni-mtp-f16.gguf vocoder-f16.gguf

curl -s localhost:8080/tts -d 'Hello, this is Qwen-Omni speaking.' -o hello.wav
```

The full env-var surface (`OMNI_MODE` tf/replay/free, `OMNI_PROMPT`, `OMNI_SYSTEM`, `OMNI_SEED`,
`OMNI_CHUNK`/`OMNI_LEFT_CTX` for streamed decode, sampling params, device pinning) is documented
in the header comment of `omni-voice-driver.cpp`. CUDA orders devices fastest-first; set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` and check the logged device names — don't assume the index mapping.

## Credits / licensing

Reimplemented from the HF `modeling_qwen3_omni_moe.py` source and validated against the DeepMentor
trace. `predict-woo/qwen3-tts.cpp` (Qwen3-TTS sibling) was read as a conv/snake **blueprint only**;
it is unlicensed, so no code was copied. This branch is MIT, same as llama.cpp.
