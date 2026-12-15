---
name: mooninfer
description: Zero-training-dependency LLM inference in MoonBit using GGUF/Safetensors weights, paged KV cache, speculative decoding and constrained sampling.
---

# mooninfer

Use `moonbitstack/mooninfer` for local and browser inference without training dependencies.

## Key Entry Points

- `Engine::from_gguf(bytes, backend?)` and `Engine::from_safetensors(bytes, config, backend?)` load weights and construct a `PagedKvCache`.
- `Engine::generate_tokens` / `Engine::generate` / `Engine::chat` run autoregressive decoding with streaming `on_token` callbacks.
- Implement `spec.KvCache`, `spec.Sampler`, `spec.LogitsProcessor`, `spec.GrammarMask`, or `spec.ModelRunner` for custom extensions.

## Constrained Decoding

```mbt
test "skill constrained schema" {
  let vocab = ["{", "\"ok\"", ":", "true", "}"]
  let raw =
    #|{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}
  let schema = @moonschema.Schema::new(@moonjson.loads(raw[:], @moonjson.strict))
  let proc = @mooninfer.JsonSchemaProcessor::new(schema, vocab)
  let logits = Array::make(5, Float::from_int(1))
  @mooninfer.LogitsProcessor::process(proc, logits, [][:])
  assert_true(logits[0] > 0.0)
}
```
