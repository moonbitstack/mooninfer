///|
fn json_obj(pairs : Array[(String, Json)]) -> Json {
  let map : Map[String, Json] = Map([])
  for item in pairs {
    map[item.0] = item.1
  }
  Json::object(map)
}

///|
fn json_ints(values : Array[Int32]) -> Json {
  let out : Array[Json] = []
  for value in values {
    out.push(Json::number(value.to_double()))
  }
  Json::array(out)
}

///|
fn json_strings(values : Array[String]) -> Json {
  let out : Array[Json] = []
  for value in values {
    out.push(Json::string(value))
  }
  Json::array(out)
}

///|
fn json_floats(values : Array[Float]) -> Json {
  let out : Array[Json] = []
  for value in values {
    out.push(Json::number(value.to_double()))
  }
  Json::array(out)
}

///|
fn round_n(value : Double, scale : Double) -> Double {
  (value * scale).round() / scale
}

///|
fn json_num(value : Double) -> Json {
  Json::number(round_n(value, 1000000.0))
}

///|
fn clamp_i32(value : Int32, low : Int32, high : Int32) -> Int32 {
  if value < low {
    low
  } else if value > high {
    high
  } else {
    value
  }
}

///|
fn clamp_double(value : Double, low : Double, high : Double) -> Double {
  if value < low {
    low
  } else if value > high {
    high
  } else {
    value
  }
}

///|
fn error_json(err : Error) -> Json {
  json_obj([("ok", Json::boolean(false)), ("error", Json::string("\{err}"))])
}

///|
fn base_vocab() -> Array[String] {
  [
    "<unk>", "<s>", "</s>", "the", "of", "and", "to", "in", "a", "is", "that", "for",
    "it", "with", "as", "on",
  ]
}

///|
fn piece_at(vocab : Array[String], id : Int32) -> String {
  if id >= 0 && id < vocab.length() {
    vocab[id]
  } else {
    "[\{id}]"
  }
}

///|
fn mini_config() -> @spec.ModelConfig raise @spec.Refused {
  @spec.ModelConfig::new(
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
}
