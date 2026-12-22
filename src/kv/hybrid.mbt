// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Quantized int8 KV cache (`QuantKv`) for ~4x memory reduction and hybrid
// attention + SSM recurrence state cache (`HybridKv`).

///|
/// Symmetric int8 quantized KV entry storing one token's K/V vector and scale.
struct QuantVec {
  scale : Float
  data : Array[Int32]
}

///|
fn quantize_vec(src : Array[Float]) -> QuantVec {
  let mut amax = 0.0F
  for v in src {
    let a = v.abs()
    if a > amax {
      amax = a
    }
  }
  let scale = if amax == 0.0F { 1.0F } else { amax / 127.0F }
  let inv = 1.0F / scale
  let data = Array::makei(src.length(), fn(i) {
    let q = (src[i] * inv).round().to_int()
    if q < -127 {
      -127
    } else if q > 127 {
      127
    } else {
      q
    }
  })
  { scale, data, }
}

///|
fn dequantize_vec(qv : QuantVec) -> Array[Float] {
  Array::makei(qv.data.length(), fn(i) {
    Float::from_int(qv.data[i]) * qv.scale
  })
}

///|
/// Hybrid cache combining symmetric int8 quantized attention K/V sequences with
/// fixed-size SSM/Mamba recurrence state slots.
pub struct HybridKv {
  kv_dim : Int32
  state_dim : Int32
  keys : Map[Int32, Array[QuantVec]]
  vals : Map[Int32, Array[QuantVec]]
  states : Map[Int32, Array[Float]]
}

///|
/// Creates a `HybridKv` cache with attention width `kv_dim` and SSM slot size `state_dim`.
pub fn HybridKv::new(
  kv_dim~ : Int32,
  state_dim~ : Int32 = 0,
) -> HybridKv raise @spec.Refused {
  if kv_dim <= 0 || state_dim < 0 {
    raise @spec.InvalidConfig("HybridKv dimensions invalid")
  }
  { kv_dim, state_dim, keys: Map([]), vals: Map([]), states: Map([]), }
}

///|
/// Appends one quantized `(k, v)` token vector to `seq_id`.
pub fn HybridKv::append_kv(
  self : HybridKv,
  seq_id : Int32,
  k : Array[Float],
  v : Array[Float],
) -> Unit raise @spec.Refused {
  if k.length() != self.kv_dim || v.length() != self.kv_dim {
    raise @spec.InvalidRequest("HybridKv vector width mismatch")
  }
  let kl = match self.keys.get(seq_id) {
    Some(arr) => arr
    None => {
      let arr : Array[QuantVec] = []
      self.keys[seq_id] = arr
      arr
    }
  }
  let vl = match self.vals.get(seq_id) {
    Some(arr) => arr
    None => {
      let arr : Array[QuantVec] = []
      self.vals[seq_id] = arr
      arr
    }
  }
  kl.push(quantize_vec(k))
  vl.push(quantize_vec(v))
}

///|
/// Reads back dequantized `(k, v)` for position `pos` of `seq_id`.
pub fn HybridKv::read_kv(
  self : HybridKv,
  seq_id : Int32,
  pos : Int32,
) -> (Array[Float], Array[Float])? {
  match (self.keys.get(seq_id), self.vals.get(seq_id)) {
    (Some(kl), Some(vl)) =>
      if pos >= 0 && pos < kl.length() {
        Some((dequantize_vec(kl[pos]), dequantize_vec(vl[pos])))
      } else {
        None
      }
    _ => None
  }
}

///|
/// Stores the fixed-size SSM recurrence state for `seq_id`.
pub fn HybridKv::set_state(
  self : HybridKv,
  seq_id : Int32,
  state : Array[Float],
) -> Unit raise @spec.Refused {
  if state.length() != self.state_dim {
    raise @spec.InvalidRequest("HybridKv state length mismatch")
  }
  self.states[seq_id] = state.copy()
}

///|
/// Retrieves the SSM recurrence state for `seq_id`, if present.
pub fn HybridKv::get_state(self : HybridKv, seq_id : Int32) -> Array[Float]? {
  match self.states.get(seq_id) {
    Some(s) => Some(s.copy())
    None => None
  }
}

///|
/// Number of quantized KV tokens cached for `seq_id`.
pub fn HybridKv::seq_len(self : HybridKv, seq_id : Int32) -> Int32 {
  match self.keys.get(seq_id) {
    Some(kl) => kl.length()
    None => 0
  }
}

///|
/// Frees all KV vectors and SSM state owned by `seq_id`.
pub fn HybridKv::free(self : HybridKv, seq_id : Int32) -> Unit {
  self.keys.remove(seq_id)
  self.vals.remove(seq_id)
  self.states.remove(seq_id)
}
