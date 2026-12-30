///|
/// Modality payload fed to a `MediaEncoder` prior to LLM projection.
#derive(Eq, @debug.Debug)
pub(all) enum MediaInput {
  Image(width~ : Int32, height~ : Int32, data~ : Array[Float])
  Audio(sample_rate~ : Int32, channels~ : Int32, frames~ : Array[Float])
}

///|
/// Open seam for vision/audio encoders producing projected embedding vectors.
pub(open) trait MediaEncoder {
  fn encode_media(Self, MediaInput) -> Array[Array[Float]] raise @spec.Refused
}

///|
/// Linear MLP projection adapter mapping encoder patch embeddings into LLM hidden space.
pub struct LinearProjector {
  in_dim : Int32
  out_dim : Int32
  weight : Array[Float]
}

///|
/// Create a `LinearProjector` with row-major weight matrix `[out_dim, in_dim]`.
pub fn LinearProjector::new(
  in_dim~ : Int32,
  out_dim~ : Int32,
  weight~ : Array[Float],
) -> LinearProjector raise @spec.Refused {
  if in_dim <= 0 || out_dim <= 0 || weight.length() != in_dim * out_dim {
    raise @spec.ShapeMismatch("projector weight shape mismatch")
  }
  { in_dim, out_dim, weight: weight.copy(), }
}

///|
/// Project a sequence of media feature vectors into LLM hidden dimension.
pub fn LinearProjector::project(
  self : LinearProjector,
  features : Array[Array[Float]],
) -> Array[Array[Float]] raise @spec.Refused {
  let out : Array[Array[Float]] = []
  for row in features {
    if row.length() != self.in_dim {
      raise @spec.ShapeMismatch("media feature dim mismatch")
    }
    let vec = Array::make(self.out_dim, 0.0F)
    for o = 0; o < self.out_dim; o = o + 1 {
      let mut acc = 0.0
      let base = o * self.in_dim
      for i = 0; i < self.in_dim; i = i + 1 {
        acc = acc + self.weight[base + i].to_double() * row[i].to_double()
      }
      vec[o] = Float::from_double(acc)
    }
    out.push(vec)
  }
  out
}

///|
/// Splice projected media embeddings into a token hidden-state sequence at `pad_pos`,
/// preserving total sequence length `before + media.len + after` when replacing
/// `pad_count` placeholder slots.
pub fn splice_media_embeddings(
  text_hidden : Array[Array[Float]],
  pad_pos : Int32,
  pad_count : Int32,
  media_embeds : Array[Array[Float]],
) -> Array[Array[Float]] raise @spec.Refused {
  let total = text_hidden.length()
  if pad_pos < 0 || pad_count < 0 || pad_pos + pad_count > total {
    raise @spec.InvalidRequest("media pad span out of bounds")
  }
  if pad_count != media_embeds.length() {
    raise @spec.ShapeMismatch(
      "media embedding count must match placeholder span",
    )
  }
  let out : Array[Array[Float]] = []
  for i = 0; i < pad_pos; i = i + 1 {
    out.push(text_hidden[i])
  }
  for m in media_embeds {
    out.push(m)
  }
  for i = pad_pos + pad_count; i < total; i = i + 1 {
    out.push(text_hidden[i])
  }
  out
}

///|
/// Multimodal projector coordinator pairing optional vision and audio encoders.
pub struct MultimodalProjector {
  vision : &MediaEncoder?
  audio : &MediaEncoder?
}

///|
/// Create a `MultimodalProjector` with optional vision and audio encoders.
pub fn MultimodalProjector::new(
  vision? : &MediaEncoder,
  audio? : &MediaEncoder,
) -> MultimodalProjector {
  { vision, audio, }
}

///|
/// Encode a `MediaInput` via the matching encoder slot.
pub fn MultimodalProjector::encode(
  self : MultimodalProjector,
  input : MediaInput,
) -> Array[Array[Float]] raise @spec.Refused {
  match input {
    Image(_, ..) =>
      match self.vision {
        Some(enc) => MediaEncoder::encode_media(enc, input)
        None => raise @spec.UnsupportedArch("no vision encoder configured")
      }
    Audio(_, ..) =>
      match self.audio {
        Some(enc) => MediaEncoder::encode_media(enc, input)
        None => raise @spec.UnsupportedArch("no audio encoder configured")
      }
  }
}
