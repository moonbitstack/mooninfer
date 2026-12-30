///|
fn main {
  try {
    let vocab = [
      "<unk>", "<s>", "</s>", "{", "\"ok\"", ":", "true", "false", "}", "a", "b",
      "c", "d", "e", "f", "g",
    ]
    let cfg = @mooninfer.ModelConfig::new(
      arch=@spec.Llama,
      vocab_size=16,
      hidden_size=8,
      intermediate_size=16,
      num_layers=1,
      num_heads=2,
      num_kv_heads=1,
      head_dim=4,
      max_seq_len=64,
    )
    let gguf = @weights.build_synthetic_gguf(cfg, vocab~)
    let cpu_engine = @mooninfer.Engine::from_gguf(gguf[:], backend=@spec.Cpu)
    let wnpu_engine = @mooninfer.Engine::from_gguf(gguf[:], backend=@spec.Wnpu)

    let r_cpu = cpu_engine.generate_tokens([1, 9, 10][:], max_tokens=4)
    let r_wnpu = wnpu_engine.generate_tokens([1, 9, 10][:], max_tokens=4)
    if r_cpu.tokens != r_wnpu.tokens {
      abort("cpu vs wnpu mismatch")
    }

    let schema_json =
      #|{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}
    let schema = @moonschema.Schema::new(
      @moonjson.loads(schema_json[:], flavor=@moonjson.strict),
    )
    let jp = @mooninfer.JsonSchemaProcessor::new(schema, vocab)
    let logits = Array::make(16, Float::from_int(0))
    logits[3] = 10.0 // "{"
    @mooninfer.LogitsProcessor::process(jp, logits, [1][:])
    let t0 = @sample.argmax(logits[:])
    @mooninfer.GrammarMask::advance(jp, t0, vocab[t0][:])
    println(
      "01-tiny-llama OK: cpu==wnpu (\{r_cpu.generated_tokens} tokens), first constrained=\{vocab[t0]}",
    )
  } catch {
    err => abort("example failed: \{err}")
  }
}
