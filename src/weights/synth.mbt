///|
fn lcg_next(state : Ref[UInt64]) -> Float {
  state.val = state.val * 6364136223846793005UL + 1442695040888963407UL
  let bits = ((state.val >> 33) & 0x7FFFFFUL).to_int()
  let unit = Float::from_int(bits) / Float::from_int(0x7FFFFF)
  (unit - 0.5) * 0.25
}

///|
fn f32_bytes(vals : Array[Float]) -> Bytes {
  let buf = FixedArray::make(vals.length() * 4, b'\x00')
  for i = 0; i < vals.length(); i = i + 1 {
    @tensor.write_f32_at(buf, i, vals[i])
  }
  Bytes::from_array(buf)
}

///|
fn ones_bytes(n : Int32) -> Bytes {
  let vals = Array::make(n, Float::from_int(1))
  f32_bytes(vals)
}

///|
fn rand_bytes(n : Int32, state : Ref[UInt64]) -> Bytes {
  let vals : Array[Float] = []
  for i = 0; i < n; i = i + 1 {
    vals.push(lcg_next(state))
  }
  f32_bytes(vals)
}

///|
fn add_f32_tensor(
  file : @moongguf.File,
  name : String,
  dims : Array[UInt64],
  payload : Bytes,
) -> Unit raise @spec.Refused {
  let gt = @moongguf.Tensor::new(name~, kind=@moongguf.F32, dims~)
  file.add(gt, payload[:]) catch {
    err => raise @spec.InvalidConfig("gguf add \{name}: \{err}")
  }
}

///|
/// Build a deterministic synthetic F32 GGUF file in memory for testing & reference parity checks.
pub fn build_synthetic_gguf(
  config : @spec.ModelConfig,
  vocab~ : Array[String] = [],
  seed~ : UInt64 = 42UL,
) -> Bytes raise @spec.Refused {
  let file = @moongguf.File::new()
  let p = config.arch.prefix()
  let set_meta = fn(k : String, v : @moongguf.Value) raise @spec.Refused {
    file.set(k, v) catch {
      err => raise @spec.InvalidConfig("gguf set \{k}: \{err}")
    }
  }
  set_meta("general.architecture", @moongguf.Value::text(p))
  set_meta(
    "\{p}.embedding_length",
    @moongguf.Value::UInt32(config.hidden_size.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.attention.head_count",
    @moongguf.Value::UInt32(config.num_heads.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.attention.head_count_kv",
    @moongguf.Value::UInt32(config.num_kv_heads.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.attention.key_length",
    @moongguf.Value::UInt32(config.head_dim.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.feed_forward_length",
    @moongguf.Value::UInt32(config.intermediate_size.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.block_count",
    @moongguf.Value::UInt32(config.num_layers.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.context_length",
    @moongguf.Value::UInt32(config.max_seq_len.reinterpret_as_uint()),
  )
  set_meta(
    "\{p}.attention.layer_norm_rms_epsilon",
    @moongguf.Value::Float32(config.rms_norm_eps),
  )
  set_meta(
    "\{p}.rope.freq_base",
    @moongguf.Value::Float32(config.rope.freq_base),
  )
  set_meta(
    "\{p}.rope.dimension_count",
    @moongguf.Value::UInt32(config.rope.n_dims.reinterpret_as_uint()),
  )
  set_meta("\{p}.attention.qkv_bias", @moongguf.Value::Bool(config.qkv_bias))
  set_meta("\{p}.attention.qk_norm", @moongguf.Value::Bool(config.qk_norm))
  set_meta(
    "tokenizer.ggml.bos_token_id",
    @moongguf.Value::UInt32(config.bos_token.reinterpret_as_uint()),
  )
  set_meta(
    "tokenizer.ggml.eos_token_id",
    @moongguf.Value::UInt32(config.eos_token.reinterpret_as_uint()),
  )
  if vocab.length() > 0 {
    let items : Array[@moongguf.Value] = []
    for tok in vocab {
      items.push(@moongguf.Value::text(tok))
    }
    set_meta(
      "tokenizer.ggml.tokens",
      @moongguf.Value::items(@moongguf.String, items),
    )
  }

  let st : Ref[UInt64] = { val: seed, }
  let h = config.hidden_size.to_int64().reinterpret_as_uint64()
  let v = config.vocab_size.to_int64().reinterpret_as_uint64()
  let ff = config.intermediate_size.to_int64().reinterpret_as_uint64()
  let q_dim = config.q_dim().to_int64().reinterpret_as_uint64()
  let kv_dim = config.kv_dim().to_int64().reinterpret_as_uint64()
  let hd = config.head_dim.to_int64().reinterpret_as_uint64()

  add_f32_tensor(
    file,
    "token_embd.weight",
    [h, v],
    rand_bytes(config.hidden_size * config.vocab_size, st),
  )
  for l = 0; l < config.num_layers; l = l + 1 {
    add_f32_tensor(
      file,
      "blk.\{l}.attn_norm.weight",
      [h],
      ones_bytes(config.hidden_size),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.attn_q.weight",
      [h, q_dim],
      rand_bytes(config.hidden_size * config.q_dim(), st),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.attn_k.weight",
      [h, kv_dim],
      rand_bytes(config.hidden_size * config.kv_dim(), st),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.attn_v.weight",
      [h, kv_dim],
      rand_bytes(config.hidden_size * config.kv_dim(), st),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.attn_output.weight",
      [q_dim, h],
      rand_bytes(config.q_dim() * config.hidden_size, st),
    )
    if config.qkv_bias {
      add_f32_tensor(
        file,
        "blk.\{l}.attn_q.bias",
        [q_dim],
        rand_bytes(config.q_dim(), st),
      )
      add_f32_tensor(
        file,
        "blk.\{l}.attn_k.bias",
        [kv_dim],
        rand_bytes(config.kv_dim(), st),
      )
      add_f32_tensor(
        file,
        "blk.\{l}.attn_v.bias",
        [kv_dim],
        rand_bytes(config.kv_dim(), st),
      )
    }
    if config.qk_norm {
      add_f32_tensor(
        file,
        "blk.\{l}.attn_q_norm.weight",
        [hd],
        ones_bytes(config.head_dim),
      )
      add_f32_tensor(
        file,
        "blk.\{l}.attn_k_norm.weight",
        [hd],
        ones_bytes(config.head_dim),
      )
    }
    add_f32_tensor(
      file,
      "blk.\{l}.ffn_norm.weight",
      [h],
      ones_bytes(config.hidden_size),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.ffn_gate.weight",
      [h, ff],
      rand_bytes(config.hidden_size * config.intermediate_size, st),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.ffn_up.weight",
      [h, ff],
      rand_bytes(config.hidden_size * config.intermediate_size, st),
    )
    add_f32_tensor(
      file,
      "blk.\{l}.ffn_down.weight",
      [ff, h],
      rand_bytes(config.intermediate_size * config.hidden_size, st),
    )
  }
  add_f32_tensor(
    file,
    "output_norm.weight",
    [h],
    ones_bytes(config.hidden_size),
  )
  if !config.tie_word_embeddings {
    add_f32_tensor(
      file,
      "output.weight",
      [h, v],
      rand_bytes(config.hidden_size * config.vocab_size, st),
    )
  }
  file.encode() catch {
    err => raise @spec.InvalidConfig("gguf encode failed: \{err}")
  }
}
