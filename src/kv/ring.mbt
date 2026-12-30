///|
/// Fixed-window sliding ring KV cache for bounded-memory streaming inference.
pub struct RingKvCache {
  num_layers : Int32
  kv_dim : Int32
  window_size : Int32
  seqs : Map[Int32, RingSeq]
}

///|
/// Per-sequence ring storage: total tokens seen plus per-layer key and value windows.
pub struct RingSeq {
  mut total_seen : Int32
  k : Array[Array[Float]]
  v : Array[Array[Float]]
}

///|
/// Create a sliding ring cache with `window_size` recent token slots per layer.
pub fn RingKvCache::new(
  num_layers~ : Int32,
  kv_dim~ : Int32,
  window_size~ : Int32 = 256,
) -> RingKvCache raise @spec.Refused {
  if num_layers <= 0 || kv_dim <= 0 || window_size <= 0 {
    raise @spec.InvalidConfig("ring kv dimensions must be positive")
  }
  { num_layers, kv_dim, window_size, seqs: Map([]), }
}

///|
fn RingKvCache::get_or_create(self : RingKvCache, seq_id : Int32) -> RingSeq {
  match self.seqs.get(seq_id) {
    Some(s) => s
    None => {
      let k : Array[Array[Float]] = []
      let v : Array[Array[Float]] = []
      let cap = self.window_size * self.kv_dim
      for _l = 0; _l < self.num_layers; _l = _l + 1 {
        k.push(Array::make(cap, Float::from_int(0)))
        v.push(Array::make(cap, Float::from_int(0)))
      }
      let s : RingSeq = { total_seen: 0, k, v, }
      self.seqs[seq_id] = s
      s
    }
  }
}

///|
pub impl @spec.KvCache for RingKvCache with fn num_layers(self) {
  self.num_layers
}

///|
pub impl @spec.KvCache for RingKvCache with fn max_seq_len(self) {
  self.window_size
}

///|
pub impl @spec.KvCache for RingKvCache with fn seq_len(self, seq_id) {
  match self.seqs.get(seq_id) {
    Some(s) =>
      if s.total_seen < self.window_size {
        s.total_seen
      } else {
        self.window_size
      }
    None => 0
  }
}

///|
pub impl @spec.KvCache for RingKvCache with fn append(self, seq_id, layer, k, v) {
  if layer < 0 || layer >= self.num_layers {
    raise @spec.InvalidRequest("layer \{layer} out of range")
  }
  let n_tokens = k.length() / self.kv_dim
  if k.length() != n_tokens * self.kv_dim || v.length() != k.length() {
    raise @spec.ShapeMismatch("ring kv slice mismatch")
  }
  let seq = self.get_or_create(seq_id)
  for t = 0; t < n_tokens; t = t + 1 {
    let slot = (seq.total_seen + t) % self.window_size
    let dst_off = slot * self.kv_dim
    let src_off = t * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      seq.k[layer][dst_off + d] = k[src_off + d]
      seq.v[layer][dst_off + d] = v[src_off + d]
    }
  }
  if layer == self.num_layers - 1 {
    seq.total_seen = seq.total_seen + n_tokens
  }
}

///|
pub impl @spec.KvCache for RingKvCache with fn read_k(self, seq_id, layer, len) {
  let seq = match self.seqs.get(seq_id) {
    Some(s) => s
    None => return []
  }
  let valid = if seq.total_seen < self.window_size {
    seq.total_seen
  } else {
    self.window_size
  }
  let n = if len < valid { len } else { valid }
  let start = if seq.total_seen <= self.window_size {
    0
  } else {
    seq.total_seen % self.window_size
  }
  let out = Array::make(n * self.kv_dim, Float::from_int(0))
  for i = 0; i < n; i = i + 1 {
    let slot = (start + i) % self.window_size
    let src_off = slot * self.kv_dim
    let dst_off = i * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      out[dst_off + d] = seq.k[layer][src_off + d]
    }
  }
  out
}

///|
pub impl @spec.KvCache for RingKvCache with fn read_v(self, seq_id, layer, len) {
  let seq = match self.seqs.get(seq_id) {
    Some(s) => s
    None => return []
  }
  let valid = if seq.total_seen < self.window_size {
    seq.total_seen
  } else {
    self.window_size
  }
  let n = if len < valid { len } else { valid }
  let start = if seq.total_seen <= self.window_size {
    0
  } else {
    seq.total_seen % self.window_size
  }
  let out = Array::make(n * self.kv_dim, Float::from_int(0))
  for i = 0; i < n; i = i + 1 {
    let slot = (start + i) % self.window_size
    let src_off = slot * self.kv_dim
    let dst_off = i * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      out[dst_off + d] = seq.v[layer][src_off + d]
    }
  }
  out
}

///|
pub impl @spec.KvCache for RingKvCache with fn free_sequence(self, seq_id) {
  self.seqs.remove(seq_id)
}

///|
pub impl @spec.KvCache for RingKvCache with fn clear(self) {
  self.seqs.clear()
}
