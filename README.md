<p align="center">
  <img src="docs/assets/logo.svg" alt="mooninfer" width="108" height="108">
</p>

<h1 align="center">mooninfer</h1>

<p align="center"><strong>Zero-training-dependency inference engine for MoonBit.</strong><br>
Weights, paged and ring KV caches, continuous batching, speculative decoding, sampling and constrained decoding.</p>

<p align="center">
  <a href="https://moonbitstack.github.io/mooninfer/"><b>Homepage</b></a> ·
  <a href="https://moonbitstack.github.io/mooninfer/guide.html"><b>Guide</b></a> ·
  <a href="https://moonbitstack.github.io/mooninfer/api.html"><b>API</b></a> ·
  <a href="https://mooncakes.io/docs/moonbitstack/mooninfer"><b>mooncakes.io</b></a>
</p>

A lightweight inference engine for MoonBit. It loads GGUF and Safetensors weights, runs Llama, Qwen2 and Qwen3 forward passes on `moonggml` across CPU, WebGPU and WebNN backends, manages paged copy-on-write or sliding-ring KV caches, and supports continuous batching, speculative decoding and JSON Schema / CFG grammar constrained sampling. The live browser workbench compiles real demos from this repository at [moonbitstack.github.io/mooninfer/showcase.html](https://moonbitstack.github.io/mooninfer/showcase.html).

## Architecture

| Package | Responsibility |
| :---: | :--- |
| `mooninfer` | Convenience facade: `Engine`, generation and chat, re-exported contracts |
| `spec` | Model config, `Refused`/`Exceeded` errors and open traits (`KvCache`, `Sampler`, `LogitsProcessor`, `GrammarMask`, `ModelRunner`) |
| `weights` | Zero-copy GGUF (`moongguf`) and Safetensors (`moonsft`) weight loading plus synthetic GGUF builder |
| `kv` | `PagedKvCache` with copy-on-write prefix sharing (`fork_sequence`) and `RingKvCache` sliding window |
| `sample` | `StandardSampler` (greedy, temperature, top-k, top-p, min-p, repeat penalty) plus `GrammarProcessor` (`moonpsec`) and `JsonSchemaProcessor` (`moonschema`) |
| `model` | `TransformerRunner` building `moonggml/graph.Ctx` forward graphs for Llama, Qwen2 and Qwen3 |
| `batch` | `BatchScheduler` continuous batching and exact Leviathan et al. `SpeculativeDecoder` |
| `laws` | Formally proved invariants checked with `moon prove` |
| `cli` | Shared command-line specification and runner (`cli_spec`, `run_cli`) for `run` and `inspect` |
| `cmd/mooninfer`, `cmd/minfer`, `cmd/mif` | Three-tier CLI executable entry points delegating to `mooninfer/cli` |

## Quick Start

```mbt
test "readme quick start" {
  let vocab = ["<unk>", "<s>", "</s>", "a", "b", "c", "d", "e"]
  let cfg = @mooninfer.ModelConfig::new(
    arch=@mooninfer.Arch::Llama,
    vocab_size=8,
    hidden_size=8,
    intermediate_size=16,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
  )
  let gguf = @mooninfer.build_synthetic_gguf(cfg, vocab~)
  let engine = @mooninfer.Engine::from_gguf(gguf[:])
  let res = engine.generate_tokens([1, 3, 4][:], max_tokens=2)
  assert_eq(res.generated_tokens, 2)
}
```

## Consistency

| Architecture | Reference | Max Logit Diff | Greedy Parity |
| :---: | :---: | :---: | :---: |
| Llama | NumPy F32 reference | `< 1e-4` | 100% |
| Qwen2 | NumPy F32 reference | `< 1e-4` | 100% |
| Qwen3 | NumPy F32 reference | `< 1e-4` | 100% |

## Conformance

- Quantized/float model forward passes are differentially verified against an independent NumPy reference (`scripts/verify_llama_ref.py`).
- Eight-step autoregressive per-token decoding is checked across CPU, WebGPU and WebNN (`scripts/verify_e2e_tokens.py`).
- Live Vulkan `lavapipe` compute execution is tested under `MOONINFER_VULKAN_LIVE=1`, alongside `moon prove src/laws` in the parallel `conformance` CI job.
- GGUF weight loading, RoPE/GQA/KV-cache and sampling laws are proved in `src/laws` and covered by the test suite on all four targets.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
