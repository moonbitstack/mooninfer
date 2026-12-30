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
    "mixtral" => @spec.Moe
    "deepseek2" => @spec.Mla
    "mamba" => @spec.Ssm
    "clip" => @spec.Vlm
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
fn infer_config_from_meta(
  meta : @moongguf.Meta,
  tensors : Map[String, @tensor.Tensor],
  vocab : Array[String],
) -> @spec.ModelConfig raise @spec.Refused {
  let arch_str = match meta.text("general.architecture") {
    Some(a) => a
    None => "llama"
  }
  let arch = parse_arch(arch_str)
  let p = arch.prefix()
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
  @spec.ModelConfig::new(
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
}

///|
/// Load model hyperparameters, canonical tensor views and optional vocabulary from a GGUF buffer.
pub fn load_gguf(data : BytesView) -> Weights raise @spec.Refused {
  let file = @moongguf.File::parse(data) catch {
    err => raise @spec.InvalidConfig("gguf parse failed: \{err}")
  }
  let meta = file.meta()
  let vocab_meta = @moongguf.VocabMeta::from_meta(meta)
  let vocab = vocab_meta.tokens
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
  let config = infer_config_from_meta(meta, tensors, vocab)
  { config, tensors, vocab, chat_template: vocab_meta.chat_template, }
}
