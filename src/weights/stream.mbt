///|
/// Construct `Weights` directly from resident `@tensor.Tensor` storage without copying bytes.
/// Ideal for zero-conversion handoff after training or quantization.
pub fn Weights::from_storage(
  config : @spec.ModelConfig,
  tensors : Map[String, @tensor.Tensor],
  vocab~ : Array[String] = [],
  chat_template? : String,
) -> Weights {
  { config, tensors, vocab, chat_template, }
}

///|
/// Load weights from a 64-bit multi-shard `@moongguf.PagedShardReader` tensor by tensor.
pub fn Weights::open_gguf_paged(
  reader : @moongguf.PagedShardReader,
) -> Weights raise @spec.Refused {
  let meta = reader.meta()
  let vocab_meta = @moongguf.VocabMeta::from_meta(meta)
  let vocab = vocab_meta.tokens
  let tensors : Map[String, @tensor.Tensor] = Map([])
  for gt in reader.tensors() {
    let dtype = match @tensor.Dtype::from_gguf(gt.kind()) {
      Some(d) => d
      None =>
        raise @spec.UnsupportedArch(
          "unsupported gguf tensor dtype \{gt.kind().name()} for \{gt.name()}",
        )
    }
    let raw = reader.read_tensor(gt.name()) catch {
      err =>
        raise @spec.MissingWeight("paged read failed for \{gt.name()}: \{err}")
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

///|
/// Load weights from a 64-bit multi-shard `@moonsft.ShardReader` tensor by tensor.
pub fn Weights::open_sft_sharded(
  reader : @moonsft.ShardReader,
  config : @spec.ModelConfig,
  vocab~ : Array[String] = [],
) -> Weights raise @spec.Refused {
  let tensors : Map[String, @tensor.Tensor] = Map([])
  for name in reader.tensor_names() {
    let tmeta = match
      (reader.at(name) catch {
        err => raise @spec.InvalidConfig("sharded sft meta \{name}: \{err}")
      }) {
      Some(m) => m
      None => raise @spec.MissingWeight("missing sft tensor meta: \{name}")
    }
    let raw = reader.read_tensor(name) catch {
      err =>
        raise @spec.MissingWeight("sharded sft read failed for \{name}: \{err}")
    }
    let cname = canonical_hf_name(name)
    let dtype = sft_to_ggml_dtype(tmeta.dtype)
    let ne : Array[Int32] = []
    if tmeta.shape.length() == 2 {
      ne.push(tmeta.shape[1])
      ne.push(tmeta.shape[0])
    } else {
      for d in tmeta.shape {
        ne.push(d)
      }
    }
    let tensor = @tensor.Tensor::of_bytes(dtype~, ne~, bytes=raw, name=cname) catch {
      err => raise @spec.ShapeMismatch("invalid sft tensor \{cname}: \{err}")
    }
    tensors[cname] = tensor
  }
  { config, tensors, vocab, chat_template: None, }
}
