///|
fn arrival_plan(step : Int32) -> Array[(Int32, Array[Int32])] {
  match step {
    0 => [(10, [1, 3, 4]), (11, [1, 5, 6, 7, 8])]
    1 => [(12, [1, 9, 10])]
    2 => [(13, [1, 11])]
    3 => [(14, [1, 12, 13, 14])]
    _ => []
  }
}

///|
fn stop_label(reason : @spec.StopReason?) -> String {
  match reason {
    Some(@spec.Eos) => "eos"
    Some(@spec.MaxTokens) => "max_tokens"
    Some(@spec.StopSequence) => "stop_sequence"
    Some(@spec.GrammarEnd) => "grammar_end"
    None => "pending"
  }
}

///|
fn seq_tables_json(kv : @kv.PagedKvCache, ids : Array[Int32]) -> Json {
  let rows : Array[Json] = []
  for sid in ids {
    let blocks = kv.block_table(sid)
    if blocks.length() > 0 {
      let length = @spec.KvCache::seq_len(kv, sid)
      rows.push(
        json_obj([
          ("seq", Json::number(sid.to_double())),
          ("len", Json::number(length.to_double())),
          ("blocks", json_ints(blocks)),
        ]),
      )
    }
  }
  Json::array(rows)
}

///|
fn batch_demo_json(
  max_batch_tokens_in : Int32,
  max_tokens_in : Int32,
) -> Json raise @spec.Refused {
  let max_batch = clamp_i32(max_batch_tokens_in, 4, 16)
  let max_tokens = clamp_i32(max_tokens_in, 1, 6)
  let cfg = mini_config()
  let vocab = base_vocab()
  let gguf = @weights.build_synthetic_gguf(cfg, vocab~, seed=42UL)
  let weights = @weights.load_gguf(gguf[:])
  let runner = @model.TransformerRunner::new(weights)
  let block_size = 4
  let num_blocks = 12
  let kv = @kv.PagedKvCache::new(
    num_layers=cfg.num_layers,
    kv_dim=cfg.kv_dim(),
    block_size~,
    num_blocks~,
    max_seq_len=cfg.max_seq_len,
  )
  let sampler = @sample.StandardSampler::new(@sample.SamplingParams::greedy())
  let sched = @batch.BatchScheduler::new(
    max_batch_tokens=max_batch,
    eos_token=cfg.eos_token,
  )
  let steps_json : Array[Json] = []
  let all_ids : Array[Int32] = [10, 11, 12, 13, 14]
  let mut peak_used = 0
  let mut total_emitted = 0
  let mut step = 0
  let mut running = true
  while running && step < 64 {
    let arrivals_json : Array[Json] = []
    for arrival in arrival_plan(step) {
      let sid = arrival.0
      let prompt = arrival.1
      sched.enqueue(seq_id=sid, prompt_tokens=prompt, max_tokens~)
      let prompt_pieces : Array[String] = []
      for tok in prompt {
        prompt_pieces.push(piece_at(vocab, tok))
      }
      arrivals_json.push(
        json_obj([
          ("seq", Json::number(sid.to_double())),
          ("prompt", json_ints(prompt)),
          ("pieces", json_strings(prompt_pieces)),
        ]),
      )
    }
    let emitted = sched.step(runner, kv, sampler)
    let emitted_json : Array[Json] = []
    for item in emitted {
      total_emitted = total_emitted + 1
      emitted_json.push(
        json_obj([
          ("seq", Json::number(item.0.to_double())),
          ("token", Json::number(item.1.to_double())),
          ("piece", Json::string(piece_at(vocab, item.1))),
        ]),
      )
    }
    let used = kv.used_blocks()
    if used > peak_used {
      peak_used = used
    }
    steps_json.push(
      json_obj([
        ("step", Json::number(step.to_double())),
        ("arrivals", Json::array(arrivals_json)),
        ("emitted", Json::array(emitted_json)),
        ("waiting", Json::number(sched.waiting_count().to_double())),
        ("active", Json::number(sched.active_count().to_double())),
        ("finished", Json::number(sched.finished_count().to_double())),
        ("usedBlocks", Json::number(used.to_double())),
        ("freeBlocks", Json::number(kv.free_blocks().to_double())),
        ("tables", seq_tables_json(kv, all_ids)),
      ]),
    )
    step = step + 1
    if step > 3 && sched.waiting_count() == 0 && sched.active_count() == 0 {
      running = false
    }
  }
  let results_json : Array[Json] = []
  for sid in all_ids {
    match sched.result(sid) {
      Some(entry) => {
        let tokens = entry.tokens()
        let pieces : Array[String] = []
        for tok in tokens {
          pieces.push(piece_at(vocab, tok))
        }
        results_json.push(
          json_obj([
            ("seq", Json::number(sid.to_double())),
            ("tokens", json_ints(tokens)),
            ("pieces", json_strings(pieces)),
            ("generated", Json::number(entry.tokens().length().to_double())),
            ("stop", Json::string(stop_label(entry.stop_reason()))),
          ]),
        )
      }
      None => ()
    }
  }
  json_obj([
    ("ok", Json::boolean(true)),
    (
      "config",
      json_obj([
        ("maxBatchTokens", Json::number(max_batch.to_double())),
        ("maxTokens", Json::number(max_tokens.to_double())),
        ("blockSize", Json::number(block_size.to_double())),
        ("numBlocks", Json::number(num_blocks.to_double())),
        ("kvDim", Json::number(cfg.kv_dim().to_double())),
      ]),
    ),
    ("vocab", json_strings(vocab)),
    ("arrivalSteps", json_ints([0, 1, 2, 3])),
    ("steps", Json::array(steps_json)),
    ("results", Json::array(results_json)),
    ("peakUsedBlocks", Json::number(peak_used.to_double())),
    ("totalEmitted", Json::number(total_emitted.to_double())),
  ])
}

///|
#export_name("demo_batch")
pub fn demo_batch(max_batch_tokens : Int32, max_tokens : Int32) -> String {
  let result = batch_demo_json(max_batch_tokens, max_tokens) catch {
    err => error_json(err)
  }
  result.stringify()
}
