// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-tenant LoRA adapter and hot-swap pool (`LoraAdapter`, `LoraPool`).

///|
/// Low-rank adaptation `(A, B, alpha)` for one linear projection:
/// `delta(x) = (scale * alpha / rank) * B @ (A @ x)`.
pub struct LoraAdapter {
  id : String
  rank : Int32
  in_dim : Int32
  out_dim : Int32
  alpha : Float
  a_data : Array[Float]
  b_data : Array[Float]
}

///|
/// Constructs a validated `LoraAdapter`.
pub fn LoraAdapter::new(
  id~ : String,
  rank~ : Int32,
  in_dim~ : Int32,
  out_dim~ : Int32,
  alpha~ : Float,
  a_data~ : Array[Float],
  b_data~ : Array[Float],
) -> LoraAdapter raise @spec.Refused {
  if rank < 1 || in_dim < 1 || out_dim < 1 {
    raise @spec.InvalidConfig("LoRA dimensions must be positive")
  }
  if a_data.length() != rank * in_dim {
    raise @spec.InvalidConfig("LoRA A size mismatch")
  }
  if b_data.length() != out_dim * rank {
    raise @spec.InvalidConfig("LoRA B size mismatch")
  }
  {
    id,
    rank,
    in_dim,
    out_dim,
    alpha,
    a_data: a_data.copy(),
    b_data: b_data.copy(),
  }
}

///|
/// Applies the low-rank delta on top of `base_out` scaled by `scale`.
pub fn LoraAdapter::apply(
  self : LoraAdapter,
  x : Array[Float],
  base_out : Array[Float],
  scale~ : Float = 1.0F,
) -> Array[Float] raise @spec.Refused {
  if x.length() != self.in_dim || base_out.length() != self.out_dim {
    raise @spec.InvalidRequest("LoRA vector length mismatch")
  }
  if scale == 0.0F {
    return base_out.copy()
  }
  let factor = (scale * self.alpha / Float::from_int(self.rank)).to_double()
  let h = Array::make(self.rank, 0.0)
  for r in 0..<self.rank {
    let mut acc = 0.0
    for j in 0..<self.in_dim {
      acc = acc +
        self.a_data[r * self.in_dim + j].to_double() * x[j].to_double()
    }
    h[r] = acc
  }
  let out = base_out.copy()
  for i in 0..<self.out_dim {
    let mut acc = 0.0
    for r in 0..<self.rank {
      acc = acc + self.b_data[i * self.rank + r].to_double() * h[r]
    }
    out[i] = Float::from_double(out[i].to_double() + factor * acc)
  }
  out
}

///|
/// Registry supporting multi-tenant hot-switching of LoRA adapters by ID.
pub struct LoraPool {
  adapters : Map[String, LoraAdapter]
}

///|
/// Creates an empty `LoraPool`.
pub fn LoraPool::new() -> LoraPool {
  { adapters: Map([]), }
}

///|
/// Registers or replaces an adapter in the pool.
pub fn LoraPool::register(self : LoraPool, adapter : LoraAdapter) -> Unit {
  self.adapters[adapter.id] = adapter
}

///|
/// Looks up an adapter by ID.
pub fn LoraPool::get(self : LoraPool, id : String) -> LoraAdapter? {
  self.adapters.get(id)
}

///|
/// Removes an adapter by ID, returning `true` if it was present.
pub fn LoraPool::remove(self : LoraPool, id : String) -> Bool {
  if self.adapters.contains(id) {
    self.adapters.remove(id)
    true
  } else {
    false
  }
}

///|
/// Number of loaded LoRA adapters.
pub fn LoraPool::count(self : LoraPool) -> Int32 {
  self.adapters.length()
}
