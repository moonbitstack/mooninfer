///|
fn schema_vocab() -> Array[String] {
  [
    "{", "}", "\"ok\"", ":", "true", "false", "\"ok\":", "true}", "false}", "bad",
    "ok", "]", "#", "@", "!", "?",
  ]
}

///|
fn schema_text() -> String {
  let raw =
    #|{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}
  raw
}

///|
fn doc_valid(schema : @moonschema.Schema, text : String) -> Bool {
  let doc : @json.Json? = Some(
    @moonjson.loads(text[:], flavor=@moonjson.strict),
  ) catch {
    _ => None
  }
  match doc {
    Some(value) => schema.valid(value)
    None => false
  }
}

///|
fn schema_demo_json(max_steps_in : Int32) -> Json raise @spec.Refused {
  let max_steps = clamp_i32(max_steps_in, 4, 20)
  let vocab = schema_vocab()
  let cfg = mini_config()
  let gguf = @weights.build_synthetic_gguf(cfg, vocab~, seed=42UL)
  let weights = @weights.load_gguf(gguf[:])
  let runner = @model.TransformerRunner::new(weights)
  let schema_json = @moonjson.loads(schema_text()[:], flavor=@moonjson.strict) catch {
    _ => raise @spec.InvalidConfig("schema parse failed")
  }
  let schema = @moonschema.Schema::new(schema_json) catch {
    _ => raise @spec.InvalidConfig("schema build failed")
  }
  let processor = @sample.JsonSchemaProcessor::new(schema, vocab)
  let prompt : Array[Int32] = [1, 4, 9]
  let kv = @kv.PagedKvCache::new(
    num_layers=cfg.num_layers,
    kv_dim=cfg.kv_dim(),
    block_size=16,
    num_blocks=8,
    max_seq_len=cfg.max_seq_len,
  )

  let mut raw_logits = @spec.ModelRunner::forward(runner, 1, prompt[:], 0, kv)
  let history : Array[Int32] = prompt.copy()
  let steps : Array[Json] = []
  let mut step = 0
  let mut done = false
  while step < max_steps && !done {
    let raw_argmax = @sample.argmax(raw_logits[:])
    let logits = raw_logits.copy()
    @spec.LogitsProcessor::process(processor, logits, history[:])
    let probs = logits.copy()
    @sample.softmax_inplace(probs, 1.0F)
    let chosen = @sample.argmax(logits[:])
    let piece = piece_at(vocab, chosen)
    let allowed_ids : Array[Int32] = []
    let allowed_json : Array[Json] = []
    for i = 0; i < vocab.length(); i = i + 1 {
      if logits[i] > -1.0e20 {
        allowed_ids.push(i)
        allowed_json.push(
          json_obj([
            ("token", Json::number(i.to_double())),
            ("piece", Json::string(vocab[i])),
            ("probability", json_num(probs[i].to_double())),
          ]),
        )
      }
    }
    let prefix_before = processor.prefix()
    @spec.GrammarMask::advance(processor, chosen, piece[:])
    let prefix_after = processor.prefix()
    let complete = @spec.GrammarMask::is_complete(processor)
    steps.push(
      json_obj([
        ("step", Json::number(step.to_double())),
        ("rawArgmax", Json::number(raw_argmax.to_double())),
        ("rawPiece", Json::string(piece_at(vocab, raw_argmax))),
        ("chosen", Json::number(chosen.to_double())),
        ("chosenPiece", Json::string(piece)),
        ("allowedIds", json_ints(allowed_ids)),
        ("allowed", Json::array(allowed_json)),
        ("prefixBefore", Json::string(prefix_before)),
        ("prefixAfter", Json::string(prefix_after)),
        ("complete", Json::boolean(complete)),
      ]),
    )
    history.push(chosen)
    step = step + 1
    if complete {
      done = true
    } else if step < max_steps {
      raw_logits = @spec.ModelRunner::forward(
        runner,
        1,
        [chosen][:],
        prompt.length() + step - 1,
        kv,
      )
    }
  }

  let final_text = processor.prefix()
  let final_valid = doc_valid(schema, final_text)
  let final_complete = @spec.GrammarMask::is_complete(processor)

  let raw_kv = @kv.PagedKvCache::new(
    num_layers=cfg.num_layers,
    kv_dim=cfg.kv_dim(),
    block_size=16,
    num_blocks=8,
    max_seq_len=cfg.max_seq_len,
  )
  let mut raw_next = @spec.ModelRunner::forward(runner, 2, prompt[:], 0, raw_kv)
  let raw_tokens : Array[Int32] = []
  let raw_pieces : Array[String] = []
  let raw_text = StringBuilder()
  for i = 0; i < max_steps; i = i + 1 {
    let tok = @sample.argmax(raw_next[:])
    raw_tokens.push(tok)
    let piece = piece_at(vocab, tok)
    raw_pieces.push(piece)
    raw_text.write_string(piece)
    if i + 1 < max_steps {
      raw_next = @spec.ModelRunner::forward(
        runner,
        2,
        [tok][:],
        prompt.length() + i,
        raw_kv,
      )
    }
  }
  let raw_text_string = raw_text.to_string()
  let raw_valid = doc_valid(schema, raw_text_string)

  json_obj([
    ("ok", Json::boolean(true)),
    ("schema", Json::string(schema_text())),
    ("vocab", json_strings(vocab)),
    ("maxSteps", Json::number(max_steps.to_double())),
    (
      "prompt",
      json_obj([
        ("ids", json_ints(prompt)),
        ("pieces", json_strings(prompt.map(fn(id) { piece_at(vocab, id) }))),
      ]),
    ),
    ("steps", Json::array(steps)),
    (
      "final",
      json_obj([
        ("text", Json::string(final_text)),
        ("valid", Json::boolean(final_valid)),
        ("complete", Json::boolean(final_complete)),
      ]),
    ),
    (
      "unconstrained",
      json_obj([
        ("tokens", json_ints(raw_tokens)),
        ("pieces", json_strings(raw_pieces)),
        ("text", Json::string(raw_text_string)),
        ("valid", Json::boolean(raw_valid)),
      ]),
    ),
  ])
}

///|
#export_name("demo_schema")
pub fn demo_schema(max_steps : Int32) -> String {
  let result = schema_demo_json(max_steps) catch { err => error_json(err) }
  result.stringify()
}
