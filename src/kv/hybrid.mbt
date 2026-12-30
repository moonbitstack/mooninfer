// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Symmetric int8 quantized KV cache and hybrid attention + SSM recurrence
// state cache (`HybridKv`), backed by `@moonggml/tensor.HostStorage` and
// implementing `@spec.KvCache`.

///|
/// Per-sequence, per-layer quantized KV slab storing `slot_bytes = 4 + kv_dim`
/// bytes per token (`f32` little-endian scale + `kv_dim` signed `int8` lanes).
struct QuantBuf {
  mut storage : @tensor.HostStorage
  mut cap_tokens : Int32
  mut len : Int32
}

///|
fn QuantBuf::new(slot_bytes : Int32, init_cap : Int32) -> QuantBuf {
  let cap = if init_cap > 0 { init_cap } else { 1 }
  {
    storage: @tensor.HostStorage::new(byte_len=cap * slot_bytes),
    cap_tokens: cap,
    len: 0,
  }
}

///|
fn QuantBuf::ensure(
  self : QuantBuf,
  slot_bytes : Int32,
  need_tokens : Int32,
) -> Unit {
  if need_tokens <= self.cap_tokens {
    return
  }
  let mut next_cap = self.cap_tokens * 2
  while next_cap < need_tokens {
    next_cap = next_cap * 2
  }
  let grown = @tensor.HostStorage::new(byte_len=next_cap * slot_bytes)
  let old_img = self.storage.image()
  let new_img = grown.image()
  let copy_bytes = self.len * slot_bytes
  for i = 0; i < copy_bytes; i = i + 1 {
    new_img[i] = old_img[i]
  }
  self.storage = grown
  self.cap_tokens = next_cap
}

///|
fn write_quant_slot(
  buf : QuantBuf,
  pos : Int32,
  kv_dim : Int32,
  src : ArrayView[Float],
  src_off : Int32,
) -> Unit {
  let slot_bytes = 4 + kv_dim
  let img = buf.storage.image()
  let mut amax = 0.0F
  for d = 0; d < kv_dim; d = d + 1 {
    let a = src[src_off + d].abs()
    if a > amax {
      amax = a
    }
  }
  let scale = if amax == 0.0F { 1.0F } else { amax / 127.0F }
  let inv = 1.0F / scale
  let byte_off = pos * slot_bytes
  // `write_f32_at` takes an element index (4-byte aligned); slot_bytes may not
  // be a multiple of 4, so pack scale bytes directly at `byte_off`.
  let bits = scale.reinterpret_as_int()
  @tensor.write_u8(img, byte_off, bits & 0xFF)
  @tensor.write_u8(img, byte_off + 1, (bits >> 8) & 0xFF)
  @tensor.write_u8(img, byte_off + 2, (bits >> 16) & 0xFF)
  @tensor.write_u8(img, byte_off + 3, (bits >> 24) & 0xFF)
  for d = 0; d < kv_dim; d = d + 1 {
    let mut q = (src[src_off + d] * inv).round().to_int()
    if q < -127 {
      q = -127
    } else if q > 127 {
      q = 127
    }
    @tensor.write_u8(img, byte_off + 4 + d, q)
  }
}

///|
fn read_quant_slot(
  buf : QuantBuf,
  pos : Int32,
  kv_dim : Int32,
  dst : Array[Float],
  dst_off : Int32,
) -> Unit {
  let slot_bytes = 4 + kv_dim
  let img = buf.storage.image()
  let byte_off = pos * slot_bytes
  let b0 = @tensor.read_u8(img, byte_off)
  let b1 = @tensor.read_u8(img, byte_off + 1)
  let b2 = @tensor.read_u8(img, byte_off + 2)
  let b3 = @tensor.read_u8(img, byte_off + 3)
  let bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
  let scale = Float::reinterpret_from_int(bits)
  for d = 0; d < kv_dim; d = d + 1 {
    let q = @tensor.read_i8(img, byte_off + 4 + d)
    dst[dst_off + d] = Float::from_int(q) * scale
  }
}

///|
/// Hybrid cache combining symmetric int8 quantized attention K/V sequences with
/// fixed-size SSM/Mamba recurrence state slots, backed by `@moonggml/tensor.HostStorage`.
pub struct HybridKv {
  num_layers : Int32
  kv_dim : Int32
  state_dim : Int32
  max_seq_len : Int32
  slot_bytes : Int32
  k_bufs : Map[Int32, Array[QuantBuf]]
  v_bufs : Map[Int32, Array[QuantBuf]]
  lens : Map[Int32, Int32]
  states : Map[Int32, @tensor.HostStorage]
}

///|
/// Creates a `HybridKv` cache with attention width `kv_dim`, SSM slot size
/// `state_dim`, optional layer count `num_layers` and maximum sequence length.
pub fn HybridKv::new(
  kv_dim~ : Int32,
  state_dim~ : Int32 = 0,
  num_layers~ : Int32 = 1,
  max_seq_len~ : Int32 = 2048,
) -> HybridKv raise @spec.Refused {
  if kv_dim <= 0 || state_dim < 0 || num_layers <= 0 || max_seq_len <= 0 {
    raise @spec.InvalidConfig("HybridKv dimensions invalid")
  }
  {
    num_layers,
    kv_dim,
    state_dim,
    max_seq_len,
    slot_bytes: 4 + kv_dim,
    k_bufs: Map([]),
    v_bufs: Map([]),
    lens: Map([]),
    states: Map([]),
  }
}

///|
fn HybridKv::get_or_init_layers(
  self : HybridKv,
  seq_id : Int32,
) -> (Array[QuantBuf], Array[QuantBuf]) {
  match (self.k_bufs.get(seq_id), self.v_bufs.get(seq_id)) {
    (Some(kl), Some(vl)) => (kl, vl)
    _ => {
      let init_cap = if self.max_seq_len < 16 { self.max_seq_len } else { 16 }
      let kl : Array[QuantBuf] = []
      let vl : Array[QuantBuf] = []
      for _l = 0; _l < self.num_layers; _l = _l + 1 {
        kl.push(QuantBuf::new(self.slot_bytes, init_cap))
        vl.push(QuantBuf::new(self.slot_bytes, init_cap))
      }
      self.k_bufs[seq_id] = kl
      self.v_bufs[seq_id] = vl
      (kl, vl)
    }
  }
}

///|
/// Appends one quantized `(k, v)` token vector to layer 0 of `seq_id`.
pub fn HybridKv::append_kv(
  self : HybridKv,
  seq_id : Int32,
  k : Array[Float],
  v : Array[Float],
) -> Unit raise @spec.Refused {
  if k.length() != self.kv_dim || v.length() != self.kv_dim {
    raise @spec.InvalidRequest("HybridKv vector width mismatch")
  }
  @spec.KvCache::append(self, seq_id, 0, k[:], v[:])
  if self.num_layers > 1 {
    self.lens[seq_id] = self.lens.get(seq_id).unwrap_or(0) + 1
  }
}

///|
/// Reads back dequantized `(k, v)` for position `pos` on layer 0 of `seq_id`.
pub fn HybridKv::read_kv(
  self : HybridKv,
  seq_id : Int32,
  pos : Int32,
) -> (Array[Float], Array[Float])? {
  match (self.k_bufs.get(seq_id), self.v_bufs.get(seq_id)) {
    (Some(kl), Some(vl)) =>
      if pos >= 0 && pos < kl[0].len {
        let k_out = Array::make(self.kv_dim, 0.0F)
        let v_out = Array::make(self.kv_dim, 0.0F)
        read_quant_slot(kl[0], pos, self.kv_dim, k_out, 0)
        read_quant_slot(vl[0], pos, self.kv_dim, v_out, 0)
        Some((k_out, v_out))
      } else {
        None
      }
    _ => None
  }
}

///|
/// Stores the fixed-size SSM recurrence state for `seq_id` in `@tensor.HostStorage`.
pub fn HybridKv::set_state(
  self : HybridKv,
  seq_id : Int32,
  state : Array[Float],
) -> Unit raise @spec.Refused {
  if state.length() != self.state_dim {
    raise @spec.InvalidRequest("HybridKv state length mismatch")
  }
  let storage = match self.states.get(seq_id) {
    Some(s) => s
    None => {
      let s = @tensor.HostStorage::new(byte_len=self.state_dim * 4)
      self.states[seq_id] = s
      s
    }
  }
  let img = storage.image()
  for i = 0; i < self.state_dim; i = i + 1 {
    @tensor.write_f32_at(img, i, state[i])
  }
}

///|
/// Retrieves the SSM recurrence state for `seq_id`, if present.
pub fn HybridKv::get_state(self : HybridKv, seq_id : Int32) -> Array[Float]? {
  match self.states.get(seq_id) {
    Some(s) => {
      let img = s.image()
      let out = Array::make(self.state_dim, 0.0F)
      for i = 0; i < self.state_dim; i = i + 1 {
        out[i] = @tensor.read_f32_at(img, i)
      }
      Some(out)
    }
    None => None
  }
}

///|
/// Truncates `seq_id` to `new_len` tokens across all layers (used for rollback/replay).
pub fn HybridKv::truncate(
  self : HybridKv,
  seq_id : Int32,
  new_len : Int32,
) -> Unit {
  let clamped = if new_len < 0 { 0 } else { new_len }
  match (self.k_bufs.get(seq_id), self.v_bufs.get(seq_id)) {
    (Some(kl), Some(vl)) =>
      for l = 0; l < self.num_layers; l = l + 1 {
        if kl[l].len > clamped {
          kl[l].len = clamped
        }
        if vl[l].len > clamped {
          vl[l].len = clamped
        }
      }
    _ => ()
  }
  match self.lens.get(seq_id) {
    Some(cur) => if cur > clamped { self.lens[seq_id] = clamped }
    None => ()
  }
}

///|
/// Number of quantized KV tokens cached for `seq_id`.
pub fn HybridKv::seq_len(self : HybridKv, seq_id : Int32) -> Int32 {
  self.lens.get(seq_id).unwrap_or(0)
}

///|
/// Frees all KV buffers and SSM state owned by `seq_id`.
pub fn HybridKv::free(self : HybridKv, seq_id : Int32) -> Unit {
  self.k_bufs.remove(seq_id)
  self.v_bufs.remove(seq_id)
  self.lens.remove(seq_id)
  self.states.remove(seq_id)
}

///|
pub impl @spec.KvCache for HybridKv with fn num_layers(self) {
  self.num_layers
}

///|
pub impl @spec.KvCache for HybridKv with fn max_seq_len(self) {
  self.max_seq_len
}

///|
pub impl @spec.KvCache for HybridKv with fn seq_len(self, seq_id) {
  self.seq_len(seq_id)
}

///|
pub impl @spec.KvCache for HybridKv with fn append(self, seq_id, layer, k, v) {
  if layer < 0 || layer >= self.num_layers {
    raise @spec.InvalidRequest("layer \{layer} out of range")
  }
  let n_tokens = k.length() / self.kv_dim
  if k.length() != n_tokens * self.kv_dim || v.length() != k.length() {
    raise @spec.ShapeMismatch("hybrid kv slice length mismatch with kv_dim")
  }
  let cur_len = self.lens.get(seq_id).unwrap_or(0)
  if cur_len + n_tokens > self.max_seq_len {
    raise @spec.InvalidRequest("sequence \{seq_id} exceeds max_seq_len")
  }
  let (kl, vl) = self.get_or_init_layers(seq_id)
  let kb = kl[layer]
  let vb = vl[layer]
  kb.ensure(self.slot_bytes, kb.len + n_tokens)
  vb.ensure(self.slot_bytes, vb.len + n_tokens)
  for t = 0; t < n_tokens; t = t + 1 {
    let src_off = t * self.kv_dim
    write_quant_slot(kb, kb.len + t, self.kv_dim, k, src_off)
    write_quant_slot(vb, vb.len + t, self.kv_dim, v, src_off)
  }
  kb.len = kb.len + n_tokens
  vb.len = vb.len + n_tokens
  if layer == self.num_layers - 1 {
    self.lens[seq_id] = cur_len + n_tokens
  }
}

///|
pub impl @spec.KvCache for HybridKv with fn read_k(self, seq_id, layer, len) {
  let kl = match self.k_bufs.get(seq_id) {
    Some(arr) => arr
    None => return []
  }
  if layer < 0 || layer >= self.num_layers {
    raise @spec.InvalidRequest("layer \{layer} out of range")
  }
  let kb = kl[layer]
  if len < 0 || len > kb.len {
    raise @spec.InvalidRequest("hybrid kv read beyond cached length")
  }
  let out = Array::make(len * self.kv_dim, 0.0F)
  for pos = 0; pos < len; pos = pos + 1 {
    read_quant_slot(kb, pos, self.kv_dim, out, pos * self.kv_dim)
  }
  out
}

///|
pub impl @spec.KvCache for HybridKv with fn read_v(self, seq_id, layer, len) {
  let vl = match self.v_bufs.get(seq_id) {
    Some(arr) => arr
    None => return []
  }
  if layer < 0 || layer >= self.num_layers {
    raise @spec.InvalidRequest("layer \{layer} out of range")
  }
  let vb = vl[layer]
  if len < 0 || len > vb.len {
    raise @spec.InvalidRequest("hybrid kv read beyond cached length")
  }
  let out = Array::make(len * self.kv_dim, 0.0F)
  for pos = 0; pos < len; pos = pos + 1 {
    read_quant_slot(vb, pos, self.kv_dim, out, pos * self.kv_dim)
  }
  out
}

///|
pub impl @spec.KvCache for HybridKv with fn free_sequence(self, seq_id) {
  self.free(seq_id)
}

///|
pub impl @spec.KvCache for HybridKv with fn clear(self) {
  self.k_bufs.clear()
  self.v_bufs.clear()
  self.lens.clear()
  self.states.clear()
}
