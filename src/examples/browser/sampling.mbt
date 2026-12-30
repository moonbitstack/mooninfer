///|
fn sampling_demo_json(
  temperature_in : Double,
  top_k_in : Int32,
  top_p_in : Double,
  min_p_in : Double,
  repeat_penalty_in : Double,
) -> Json raise @spec.Refused {
  let temperature = clamp_double(temperature_in, 0.0, 2.0)
  let top_k = clamp_i32(top_k_in, 1, 16)
  let top_p = clamp_double(top_p_in, 0.05, 1.0)
  let min_p = clamp_double(min_p_in, 0.0, 0.5)
  let repeat_penalty = clamp_double(repeat_penalty_in, 1.0, 2.0)
  let cfg = mini_config()
  let vocab = base_vocab()
  let gguf = @weights.build_synthetic_gguf(cfg, vocab~, seed=42UL)
  let weights = @weights.load_gguf(gguf[:])
  let runner = @model.TransformerRunner::new(weights)
  let kv = @kv.PagedKvCache::new(
    num_layers=cfg.num_layers,
    kv_dim=cfg.kv_dim(),
    block_size=16,
    num_blocks=8,
    max_seq_len=cfg.max_seq_len,
  )
  let prompt : Array[Int32] = [1, 9, 10]
  let logits = @spec.ModelRunner::forward(runner, 1, prompt[:], 0, kv)
  let raw_argmax = @sample.argmax(logits[:])

  let temp_f = Float::from_double(temperature)
  let raw_probs : Array[Float] = if temperature <= 0.0 {
    let one_hot : Array[Float] = Array::make(logits.length(), 0.0)
    one_hot[raw_argmax] = 1.0F
    one_hot
  } else {
    let probs = logits.copy()
    @sample.softmax_inplace(probs, temp_f)
    probs
  }

  let n_samples = 1024
  let counts = Array::make(vocab.length(), 0)
  let history : Array[Int32] = [1, 9, 10]
  let mut seed = 1UL
  for _i = 0; _i < n_samples; _i = _i + 1 {
    let params = @sample.SamplingParams::new(
      temperature=temp_f,
      top_k~,
      top_p=Float::from_double(top_p),
      min_p=Float::from_double(min_p),
      repeat_penalty=Float::from_double(repeat_penalty),
      seed~,
    )
    let sampler = @sample.StandardSampler::new(params)
    let work = logits.copy()
    let tok = @spec.Sampler::sample(sampler, work, history[:])
    if tok >= 0 && tok < counts.length() {
      counts[tok] = counts[tok] + 1
    }
    seed = seed + 1UL
  }
  let mut distinct = 0
  let count_json : Array[Json] = []
  for count in counts {
    if count > 0 {
      distinct = distinct + 1
    }
    count_json.push(Json::number(count.to_double()))
  }
  json_obj([
    ("ok", Json::boolean(true)),
    ("samples", Json::number(n_samples.to_double())),
    ("history", json_ints(history)),
    ("vocab", json_strings(vocab)),
    (
      "params",
      json_obj([
        ("temperature", json_num(temperature)),
        ("topK", Json::number(top_k.to_double())),
        ("topP", json_num(top_p)),
        ("minP", json_num(min_p)),
        ("repeatPenalty", json_num(repeat_penalty)),
      ]),
    ),
    ("logits", json_floats(logits)),
    ("rawProbs", json_floats(raw_probs)),
    ("argmax", Json::number(raw_argmax.to_double())),
    ("counts", Json::array(count_json)),
    ("distinctSampled", Json::number(distinct.to_double())),
  ])
}

///|
#export_name("demo_sampling")
pub fn demo_sampling(
  temperature : Double,
  top_k : Int32,
  top_p : Double,
  min_p : Double,
  repeat_penalty : Double,
) -> String {
  let result = sampling_demo_json(
    temperature, top_k, top_p, min_p, repeat_penalty,
  ) catch {
    err => error_json(err)
  }
  result.stringify()
}
