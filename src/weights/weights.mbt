///|
/// Loaded model weights: validated config, canonical GGUF-named tensors, vocabulary and optional chat template.
pub struct Weights {
  config : @spec.ModelConfig
  tensors : Map[String, @tensor.Tensor]
  vocab : Array[String]
  chat_template : String?
}

///|
/// Return the model configuration inferred when the weights were loaded.
pub fn Weights::config(self : Weights) -> @spec.ModelConfig {
  self.config
}

///|
/// Return the vocabulary strings read from GGUF metadata, or an empty array when absent.
pub fn Weights::vocab(self : Weights) -> Array[String] {
  self.vocab
}

///|
/// Return the raw chat template metadata string, if the file carried one.
pub fn Weights::chat_template(self : Weights) -> String? {
  self.chat_template
}

///|
/// Look up an optional tensor by canonical GGUF name.
pub fn Weights::get(self : Weights, name : String) -> @tensor.Tensor? {
  self.tensors.get(name)
}

///|
/// Return a tensor by canonical GGUF name or raise `MissingWeight`.
pub fn Weights::require(
  self : Weights,
  name : String,
) -> @tensor.Tensor raise @spec.Refused {
  match self.tensors.get(name) {
    Some(t) => t
    None => raise @spec.MissingWeight("missing tensor: \{name}")
  }
}

///|
/// List all stored tensor names.
pub fn Weights::tensor_names(self : Weights) -> Array[String] {
  let out : Array[String] = []
  for k, _ in self.tensors {
    out.push(k)
  }
  out
}

///|
fn parse_arch(raw : String) -> @spec.Arch {
  match raw {
    "llama" => @spec.Llama
    "qwen2" => @spec.Qwen2
    "qwen3" => @spec.Qwen3
    other => @spec.Custom(other)
  }
}

///|
fn meta_i32(meta : @moongguf.Meta, key : String, default_val : Int32) -> Int32 {
  match meta.uint(key) {
    Some(v) => v.to_int()
    None =>
      match meta.int(key) {
        Some(v) => v.to_int()
        None => default_val
      }
  }
}

///|
fn meta_f32(meta : @moongguf.Meta, key : String, default_val : Float) -> Float {
  match meta.float(key) {
    Some(v) => Float::from_double(v)
    None => default_val
  }
}

///|
fn meta_bool(meta : @moongguf.Meta, key : String, default_val : Bool) -> Bool {
  match meta.flag(key) {
    Some(v) => v
    None => default_val
  }
}

///|
/// Load model hyperparameters, canonical tensor views and optional vocabulary from a GGUF buffer.
pub fn load_gguf(data : BytesView) -> Weights raise @spec.Refused {
  let file = @moongguf.File::parse(data) catch {
    err => raise @spec.InvalidConfig("gguf parse failed: \{err}")
  }
  let meta = file.meta()
  let arch_str = match meta.text("general.architecture") {
    Some(a) => a
    None => "llama"
  }
  let arch = parse_arch(arch_str)
  let p = arch.prefix()
  let vocab : Array[String] = []
  match meta.items("tokenizer.ggml.tokens") {
    Some(items) =>
      for item in items {
        match item.as_text() {
          Some(tok) => vocab.push(tok)
          None => vocab.push("")
        }
      }
    None => ()
  }
  let tensors : Map[String, @tensor.Tensor] = Map([])
  for gt in file.tensors() {
    let dtype = match @tensor.Dtype::from_gguf(gt.kind()) {
      Some(d) => d
      None =>
        raise @spec.UnsupportedArch(
          "unsupported gguf tensor dtype \{gt.kind().name()} for \{gt.name()}",
        )
    }
    let raw = match file.data(gt.name()) {
      Some(v) => v.to_owned()
      None => raise @spec.MissingWeight("missing payload for \{gt.name()}")
    }
    let ne : Array[Int32] = []
    for d in gt.dims() {
      ne.push(d.to_int())
    }
    let tensor = @tensor.Tensor::of_bytes(
      dtype~,
      ne~,
      bytes=raw,
      name=gt.name(),
    ) catch {
      err => raise @spec.ShapeMismatch("invalid tensor \{gt.name()}: \{err}")
    }
    tensors[gt.name()] = tensor
  }
  let inferred_vocab = if vocab.length() > 0 {
    vocab.length()
  } else {
    match tensors.get("token_embd.weight") {
      Some(emb) => if emb.ndim() >= 2 { emb.dim(1) } else { 32 }
      None => 32
    }
  }
  let hidden_size = meta_i32(meta, "\{p}.embedding_length", 16)
  let num_heads = meta_i32(meta, "\{p}.attention.head_count", 2)
  let num_kv_heads = meta_i32(meta, "\{p}.attention.head_count_kv", num_heads)
  let head_dim = meta_i32(
    meta,
    "\{p}.attention.key_length",
    hidden_size / num_heads,
  )
  let intermediate_size = meta_i32(
    meta,
    "\{p}.feed_forward_length",
    hidden_size * 2,
  )
  let num_layers = meta_i32(meta, "\{p}.block_count", 1)
  let max_seq_len = meta_i32(meta, "\{p}.context_length", 256)
  let rms_norm_eps = meta_f32(
    meta,
    "\{p}.attention.layer_norm_rms_epsilon",
    1.0e-5,
  )
  let freq_base = meta_f32(meta, "\{p}.rope.freq_base", 10000.0)
  let n_dims = meta_i32(meta, "\{p}.rope.dimension_count", head_dim)
  let neox = match arch {
    Qwen2 | Qwen3 => true
    _ => false
  }
  let rope = @spec.RopeSpec::new(n_dims~, freq_base~, neox~)
  let qkv_bias = meta_bool(
    meta,
    "\{p}.attention.qkv_bias",
    tensors.contains("blk.0.attn_q.bias") || arch == @spec.Qwen2,
  )
  let qk_norm = meta_bool(
    meta,
    "\{p}.attention.qk_norm",
    tensors.contains("blk.0.attn_q_norm.weight") || arch == @spec.Qwen3,
  )
  let tie = !tensors.contains("output.weight")
  let bos_token = meta_i32(meta, "tokenizer.ggml.bos_token_id", 1)
  let eos_token = meta_i32(meta, "tokenizer.ggml.eos_token_id", 2)
  let config = @spec.ModelConfig::new(
    arch~,
    vocab_size=inferred_vocab,
    hidden_size~,
    intermediate_size~,
    num_layers~,
    num_heads~,
    num_kv_heads~,
    head_dim~,
    max_seq_len~,
    rms_norm_eps~,
    tie_word_embeddings=tie,
    qkv_bias~,
    qk_norm~,
    bos_token~,
    eos_token~,
    rope~,
  )
  {
    config,
    tensors,
    vocab,
    chat_template: meta.text("tokenizer.chat_template"),
  }
}

///|
fn canonical_hf_name(name : String) -> String {
  match name {
    "model.embed_tokens.weight" => "token_embd.weight"
    "model.norm.weight" => "output_norm.weight"
    "lm_head.weight" => "output.weight"
    _ =>
      if name.has_prefix("model.layers.") {
        let rest = name[13:].to_owned()
        match rest.find(".") {
          Some(dot) => {
            let idx = rest[:dot].to_owned()
            let sub = rest[dot + 1:].to_owned()
            let mapped = match sub {
              "input_layernorm.weight" => "attn_norm.weight"
              "post_attention_layernorm.weight" => "ffn_norm.weight"
              "self_attn.q_proj.weight" => "attn_q.weight"
              "self_attn.q_proj.bias" => "attn_q.bias"
              "self_attn.k_proj.weight" => "attn_k.weight"
              "self_attn.k_proj.bias" => "attn_k.bias"
              "self_attn.v_proj.weight" => "attn_v.weight"
              "self_attn.v_proj.bias" => "attn_v.bias"
              "self_attn.o_proj.weight" => "attn_output.weight"
              "self_attn.q_norm.weight" => "attn_q_norm.weight"
              "self_attn.k_norm.weight" => "attn_k_norm.weight"
              "mlp.gate_proj.weight" => "ffn_gate.weight"
              "mlp.up_proj.weight" => "ffn_up.weight"
              "mlp.down_proj.weight" => "ffn_down.weight"
              _ => sub
            }
            "blk.\{idx}.\{mapped}"
          }
          None => name
        }
      } else {
        name
      }
  }
}

///|
fn sft_to_ggml_dtype(dt : @moonsft.DType) -> @tensor.Dtype raise @spec.Refused {
  match dt {
    F32 => @tensor.F32
    F16 => @tensor.F16
    Bf16 => @tensor.BF16
    I32 => @tensor.I32
    _ => raise @spec.UnsupportedArch("unsupported safetensors dtype")
  }
}

///|
/// Load weights from a Safetensors buffer using an explicit model configuration.
/// Note: Safetensors row-major `[rows, cols]` is mapped to ggml `[cols, rows]` for 2D matrices.
pub fn load_safetensors(
  data : BytesView,
  config : @spec.ModelConfig,
  vocab~ : Array[String] = [],
) -> Weights raise @spec.Refused {
  let sft = @moonsft.SafeTensors::deserialize(data) catch {
    err => raise @spec.InvalidConfig("safetensors parse failed: \{err}")
  }
  let tensors : Map[String, @tensor.Tensor] = Map([])
  for name, view in sft.tensors {
    let cname = canonical_hf_name(name)
    let dtype = sft_to_ggml_dtype(view.dtype)
    let ne : Array[Int32] = []
    if view.shape.length() == 2 {
      ne.push(view.shape[1])
      ne.push(view.shape[0])
    } else {
      for d in view.shape {
        ne.push(d)
      }
    }
    let tensor = @tensor.Tensor::of_bytes(
      dtype~,
      ne~,
      bytes=view.data.to_owned(),
      name=cname,
    ) catch {
      err =>
        raise @spec.ShapeMismatch("invalid safetensors tensor \{cname}: \{err}")
    }
    tensors[cname] = tensor
  }
  { config, tensors, vocab, chat_template: None, }
}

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
