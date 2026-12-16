# mooninfer

Zero-training-dependency inference engine for MoonBit. Loads GGUF and Safetensors weights, manages paged copy-on-write or sliding-ring KV caches, runs Llama, Qwen2 and Qwen3 forward passes on `moonggml` across CPU and WebNN/NPU backends, and supports continuous batching, speculative decoding and constrained JSON Schema / CFG grammar sampling.

## Architecture

| Package | Responsibility |
| :---: | :---: |
| `spec` | Model config, `Refused`/`Exceeded` errors and open traits (`KvCache`, `Sampler`, `LogitsProcessor`, `GrammarMask`, `ModelRunner`) |
| `weights` | Zero-copy GGUF (`moongguf`) and Safetensors (`moonsft`) weight loading plus synthetic GGUF builder |
| `kv` | `PagedKvCache` with copy-on-write prefix sharing (`fork_sequence`) and `RingKvCache` sliding window |
| `sample` | `StandardSampler` (greedy, temperature, top-k, top-p, min-p, repeat penalty) plus `GrammarProcessor` (`moonpsec`) and `JsonSchemaProcessor` (`moonschema`) |
| `model` | `TransformerRunner` building `moonggml/graph.Ctx` forward graphs for Llama, Qwen2 and Qwen3 |
| `batch` | `BatchScheduler` continuous batching and exact Leviathan et al. `SpeculativeDecoder` |
| `laws` | Formally proved invariants checked with `moon prove` |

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

- GGUF weight loading, RoPE/GQA/KV-cache, and sampling laws proved in `src/laws` (`moon prove src/laws`) and cross-checked with `scripts/verify_llama_ref.py`.

## Conformance

Quantized/float model forward passes are differentially verified against an independent NumPy reference (`scripts/verify_llama_ref.py`), 8-step autoregressive per-token decoding is checked across CPU, WebGPU, and WebNN (`scripts/verify_e2e_tokens.py`), and live Vulkan `lavapipe` compute execution is tested under `MOONINFER_VULKAN_LIVE=1` alongside `moon prove src/laws` in the parallel `conformance` CI job.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
