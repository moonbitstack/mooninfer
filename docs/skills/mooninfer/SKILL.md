---
name: mooninfer
description: Zero-training-dependency LLM inference in MoonBit using GGUF/Safetensors weights, paged KV cache, speculative decoding and constrained sampling.
---

# mooninfer

Use `moonbitstack/mooninfer` for local and browser inference without training dependencies.

## Key Entry Points

- `Engine::from_gguf(bytes, backend?)` and `Engine::from_safetensors(bytes, config, backend?)` load weights and construct a `PagedKvCache`.
- `Engine::generate_tokens` / `Engine::generate` / `Engine::chat` run autoregressive decoding with streaming `on_token` callbacks and `GenerateRequest::resolve` option merging.
- Implement `spec.KvCache`, `spec.Sampler`, `spec.LogitsProcessor`, `spec.GrammarMask`, or `spec.ModelRunner` for custom extensions.

## CLI

`moonbitstack/mooninfer/cli` exposes `cli_spec(bin_name~)` and `run_cli(argv, bin_name~)` backing the three executable entry points `mooninfer`, `minfer`, and `mif` (`src/cmd/{mooninfer,minfer,mif}`):

- `run` — generate tokens (`--model`, `--prompt`, `--backend cpu|wgpu|wnpu`, `--max-tokens`, `--temp`, `--seed`)
- `inspect` — print model architecture and tensor dimensions

## Constrained Decoding

```mbt
test "skill constrained schema" {
  let vocab = ["{", "\"ok\"", ":", "true", "}"]
  let raw =
    #|{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}
  let schema = @moonschema.Schema::new(@moonjson.loads(raw[:], flavor=@moonjson.strict))
  let proc = @mooninfer.JsonSchemaProcessor::new(schema, vocab)
  let logits = Array::make(5, Float::from_int(1))
  @mooninfer.LogitsProcessor::process(proc, logits, [][:])
  assert_true(logits[0] > 0.0)
}
```
