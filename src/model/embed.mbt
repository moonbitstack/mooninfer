// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Open model architecture builder seam (`ArchBuilder`), bidirectional embedding
// pooling (`Cls`/`Mean`/`Last` + L2 normalize), and cross-encoder rerank score.

///|
/// Open seam allowing custom model architectures to plug into `mooninfer`.
pub(open) trait ArchBuilder {
  fn arch_name(Self) -> String
  fn build(Self, @weights.Weights) -> &@spec.ModelRunner raise @spec.Refused
}

///|
/// Token pooling mode for bidirectional sentence embeddings.
#derive(Eq, @debug.Debug)
pub(all) enum PoolingMode {
  Cls
  Mean
  Last
}

///|
/// Pools hidden states `[seq_len][hidden_dim]` according to `mode` and
/// optionally L2-normalizes the resulting embedding vector.
pub fn embed_pool(
  hidden : Array[Array[Float]],
  mode~ : PoolingMode = Mean,
  normalize~ : Bool = true,
) -> Array[Float] raise @spec.Refused {
  if hidden.is_empty() || hidden[0].is_empty() {
    raise @spec.InvalidRequest("embed_pool requires non-empty hidden states")
  }
  let dim = hidden[0].length()
  let out : Array[Float] = match mode {
    Cls => hidden[0].copy()
    Last => hidden[hidden.length() - 1].copy()
    Mean => {
      let acc = Array::make(dim, 0.0)
      for row in hidden {
        for j in 0..<dim {
          acc[j] = acc[j] + row[j].to_double()
        }
      }
      let inv = 1.0 / hidden.length().to_double()
      Array::makei(dim, fn(j) { Float::from_double(acc[j] * inv) })
    }
  }
  if normalize {
    let mut sq = 0.0
    for v in out {
      sq = sq + v.to_double() * v.to_double()
    }
    let norm = sq.sqrt()
    if norm > 1.0e-12 {
      let inv = 1.0 / norm
      for j in 0..<dim {
        out[j] = Float::from_double(out[j].to_double() * inv)
      }
    }
  }
  out
}

///|
/// Computes cosine similarity score between two embedding vectors for reranking.
pub fn rerank_score(
  query : Array[Float],
  doc : Array[Float],
) -> Float raise @spec.Refused {
  if query.length() != doc.length() || query.is_empty() {
    raise @spec.InvalidRequest("rerank_score vector length mismatch")
  }
  let mut dot = 0.0
  let mut nq = 0.0
  let mut nd = 0.0
  for i in 0..<query.length() {
    let q = query[i].to_double()
    let d = doc[i].to_double()
    dot = dot + q * d
    nq = nq + q * q
    nd = nd + d * d
  }
  let denom = (nq * nd).sqrt()
  if denom < 1.0e-12 {
    0.0F
  } else {
    Float::from_double(dot / denom)
  }
}
