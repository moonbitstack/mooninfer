///|
test "sampler greedy and seeded top-p" {
  let greedy = @sample.StandardSampler::new(@sample.SamplingParams::greedy())
  let logits : Array[Float] = [0.1, 2.5, 0.3, -1.0]
  assert_eq(@spec.Sampler::sample(greedy, logits, [0][:]), 1)

  let p = @sample.SamplingParams::new(
    temperature=0.8,
    top_k=2,
    top_p=0.9,
    min_p=0.05,
    repeat_penalty=1.2,
    seed=123UL,
  )
  let s1 = @sample.StandardSampler::new(p)
  let s2 = @sample.StandardSampler::new(p)
  let l1 : Array[Float] = [1.0, 2.0, 1.8, 0.2]
  let l2 : Array[Float] = [1.0, 2.0, 1.8, 0.2]
  let t1 = @spec.Sampler::sample(s1, l1, [1][:])
  let t2 = @spec.Sampler::sample(s2, l2, [1][:])
  assert_eq(t1, t2)
}

///|
test "json schema constrained decoding" {
  let vocab = ["{", "\"ok\"", ":", "true", "false", "}", "bad"]
  let schema_json =
    #|{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}
  let schema = @moonschema.Schema::new(
    @moonjson.loads(schema_json[:], flavor=@moonjson.strict),
  )
  let jp = @sample.JsonSchemaProcessor::new(schema, vocab)

  let logits = Array::make(vocab.length(), Float::from_int(1))
  logits[6] = 100.0 // "bad" must be masked out!
  @spec.LogitsProcessor::process(jp, logits, [][:])
  assert_true(logits[6] < -1.0e20)
  assert_true(logits[0] > 0.0) // "{" allowed

  for tid in [0, 1, 2, 3, 5] {
    let l = Array::make(vocab.length(), Float::from_int(1))
    @spec.LogitsProcessor::process(jp, l, [][:])
    assert_true(l[tid] > 0.0)
    @spec.GrammarMask::advance(jp, tid, vocab[tid][:])
  }
  assert_true(@spec.GrammarMask::is_complete(jp))
  assert_eq(jp.prefix(), "{\"ok\":true}")
}
