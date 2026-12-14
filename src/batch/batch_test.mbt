///|
test "continuous batching and speculative decoding" {
  let cfg = @spec.ModelConfig::new(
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
  let gguf = @weights.build_synthetic_gguf(cfg, seed=42UL)
  let w = @weights.load_gguf(gguf[:])
  let runner = @model.TransformerRunner::new(w)
  let kv = @kv.PagedKvCache::new(num_layers=1, kv_dim=4, num_blocks=16)
  let sampler = @sample.StandardSampler::new(@sample.SamplingParams::greedy())
  let sched = @batch.BatchScheduler::new(max_batch_tokens=8, eos_token=2)
  sched.enqueue(seq_id=10, prompt_tokens=[1, 9], max_tokens=2)
  sched.enqueue(seq_id=20, prompt_tokens=[1, 4, 5], max_tokens=2)

  let step1 = sched.step(runner, kv, sampler)
  assert_eq(step1.length(), 2)
  let _step2 = sched.step(runner, kv, sampler)
  assert_eq(sched.finished_count(), 2)
  assert_eq(kv.used_blocks(), 0)

  // Speculative decoding with identical draft & target must accept all gamma + 1 tokens
  let spec_dec = @batch.SpeculativeDecoder::new(gamma=3)
  let d_kv = @kv.PagedKvCache::new(num_layers=1, kv_dim=4, num_blocks=8)
  let t_kv = @kv.PagedKvCache::new(num_layers=1, kv_dim=4, num_blocks=8)
  let (toks, accepted) = spec_dec.step(
    runner,
    d_kv,
    runner,
    t_kv,
    1,
    1,
    0,
    temperature=0.0,
  )
  assert_eq(accepted, 3)
  assert_eq(toks.length(), 4)
}
