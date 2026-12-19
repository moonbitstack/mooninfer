///|
/// Paged KV cache with physical block pool and copy-on-write prefix sharing (`fork_sequence`).
pub struct PagedKvCache {
  num_layers : Int32
  kv_dim : Int32
  block_size : Int32
  num_blocks : Int32
  max_seq_len : Int32
  // Physical storage: block_id -> layer -> flat Float array of length block_size * kv_dim
  k_pool : Array[Array[Array[Float]]]
  v_pool : Array[Array[Array[Float]]]
  ref_counts : Array[Int32]
  free_list : Array[Int32]
  seq_tables : Map[Int32, Array[Int32]]
  seq_lens : Map[Int32, Int32]
}

///|
/// Allocate `num_blocks` physical blocks of `block_size * kv_dim` slots per layer with an empty free list.
pub fn PagedKvCache::new(
  num_layers~ : Int32,
  kv_dim~ : Int32,
  block_size~ : Int32 = 16,
  num_blocks~ : Int32 = 64,
  max_seq_len~ : Int32 = 2048,
) -> PagedKvCache raise @spec.Refused {
  if num_layers <= 0 || kv_dim <= 0 || block_size <= 0 || num_blocks <= 0 {
    raise @spec.InvalidConfig("paged kv dimensions must be positive")
  }
  let slot_len = block_size * kv_dim
  let k_pool : Array[Array[Array[Float]]] = []
  let v_pool : Array[Array[Array[Float]]] = []
  let free_list : Array[Int32] = []
  for b = 0; b < num_blocks; b = b + 1 {
    let kl : Array[Array[Float]] = []
    let vl : Array[Array[Float]] = []
    for _l = 0; _l < num_layers; _l = _l + 1 {
      kl.push(Array::make(slot_len, Float::from_int(0)))
      vl.push(Array::make(slot_len, Float::from_int(0)))
    }
    k_pool.push(kl)
    v_pool.push(vl)
    free_list.push(num_blocks - 1 - b)
  }
  {
    num_layers,
    kv_dim,
    block_size,
    num_blocks,
    max_seq_len,
    k_pool,
    v_pool,
    ref_counts: Array::make(num_blocks, 0),
    free_list,
    seq_tables: Map([]),
    seq_lens: Map([]),
  }
}

///|
/// Number of physical blocks not currently in the free list.
pub fn PagedKvCache::used_blocks(self : PagedKvCache) -> Int32 {
  self.num_blocks - self.free_list.length()
}

///|
/// Number of physical blocks available for allocation.
pub fn PagedKvCache::free_blocks(self : PagedKvCache) -> Int32 {
  self.free_list.length()
}

///|
/// Return the logical-to-physical block table of a sequence (empty when unknown).
pub fn PagedKvCache::block_table(
  self : PagedKvCache,
  seq_id : Int32,
) -> Array[Int32] {
  match self.seq_tables.get(seq_id) {
    Some(t) => t.copy()
    None => []
  }
}

///|
fn PagedKvCache::alloc_block(self : PagedKvCache) -> Int32 raise @spec.Refused {
  match self.free_list.pop() {
    Some(bid) => {
      self.ref_counts[bid] = 1
      bid
    }
    None => raise @spec.InvalidRequest("paged kv cache out of physical blocks")
  }
}

///|
fn PagedKvCache::release_block(self : PagedKvCache, bid : Int32) -> Unit {
  if bid >= 0 && bid < self.num_blocks && self.ref_counts[bid] > 0 {
    self.ref_counts[bid] = self.ref_counts[bid] - 1
    if self.ref_counts[bid] == 0 {
      self.free_list.push(bid)
    }
  }
}

///|
/// Share existing prefix blocks between `src_seq` and `dst_seq` via copy-on-write.
pub fn PagedKvCache::fork_sequence(
  self : PagedKvCache,
  src_seq : Int32,
  dst_seq : Int32,
) -> Unit raise @spec.Refused {
  if src_seq == dst_seq {
    return
  }
  @spec.KvCache::free_sequence(self, dst_seq)
  let src_tbl = match self.seq_tables.get(src_seq) {
    Some(t) => t
    None => raise @spec.InvalidRequest("unknown source sequence \{src_seq}")
  }
  let cloned : Array[Int32] = []
  for bid in src_tbl {
    self.ref_counts[bid] = self.ref_counts[bid] + 1
    cloned.push(bid)
  }
  self.seq_tables[dst_seq] = cloned
  self.seq_lens[dst_seq] = self.seq_lens.get(src_seq).unwrap_or(0)
}

///|
fn PagedKvCache::ensure_writable_block(
  self : PagedKvCache,
  seq_id : Int32,
  logical_blk : Int32,
) -> Int32 raise @spec.Refused {
  let tbl = match self.seq_tables.get(seq_id) {
    Some(t) => t
    None => {
      let created : Array[Int32] = []
      self.seq_tables[seq_id] = created
      created
    }
  }
  while tbl.length() <= logical_blk {
    tbl.push(self.alloc_block())
  }
  let bid = tbl[logical_blk]
  if self.ref_counts[bid] > 1 {
    let fresh = self.alloc_block()
    for l = 0; l < self.num_layers; l = l + 1 {
      let src_k = self.k_pool[bid][l]
      let dst_k = self.k_pool[fresh][l]
      let src_v = self.v_pool[bid][l]
      let dst_v = self.v_pool[fresh][l]
      for i = 0; i < src_k.length(); i = i + 1 {
        dst_k[i] = src_k[i]
        dst_v[i] = src_v[i]
      }
    }
    self.release_block(bid)
    tbl[logical_blk] = fresh
    fresh
  } else {
    bid
  }
}

///|
pub impl @spec.KvCache for PagedKvCache with fn num_layers(self) {
  self.num_layers
}

///|
pub impl @spec.KvCache for PagedKvCache with fn max_seq_len(self) {
  self.max_seq_len
}

///|
pub impl @spec.KvCache for PagedKvCache with fn seq_len(self, seq_id) {
  self.seq_lens.get(seq_id).unwrap_or(0)
}

///|
pub impl @spec.KvCache for PagedKvCache with fn append(
  self,
  seq_id,
  layer,
  k,
  v,
) {
  if layer < 0 || layer >= self.num_layers {
    raise @spec.InvalidRequest("layer \{layer} out of range")
  }
  let n_tokens = k.length() / self.kv_dim
  if k.length() != n_tokens * self.kv_dim || v.length() != k.length() {
    raise @spec.ShapeMismatch("kv slice length mismatch with kv_dim")
  }
  let cur_len = self.seq_lens.get(seq_id).unwrap_or(0)
  if cur_len + n_tokens > self.max_seq_len {
    raise @spec.InvalidRequest("sequence \{seq_id} exceeds max_seq_len")
  }
  for t = 0; t < n_tokens; t = t + 1 {
    let pos = cur_len + t
    let logical_blk = pos / self.block_size
    let slot = pos % self.block_size
    let bid = self.ensure_writable_block(seq_id, logical_blk)
    let dst_off = slot * self.kv_dim
    let src_off = t * self.kv_dim
    let kp = self.k_pool[bid][layer]
    let vp = self.v_pool[bid][layer]
    for d = 0; d < self.kv_dim; d = d + 1 {
      kp[dst_off + d] = k[src_off + d]
      vp[dst_off + d] = v[src_off + d]
    }
  }
  if layer == self.num_layers - 1 {
    self.seq_lens[seq_id] = cur_len + n_tokens
  }
}

///|
pub impl @spec.KvCache for PagedKvCache with fn read_k(self, seq_id, layer, len) {
  let tbl = match self.seq_tables.get(seq_id) {
    Some(t) => t
    None => return []
  }
  let out = Array::make(len * self.kv_dim, Float::from_int(0))
  for pos = 0; pos < len; pos = pos + 1 {
    let logical_blk = pos / self.block_size
    let slot = pos % self.block_size
    if logical_blk >= tbl.length() {
      raise @spec.InvalidRequest("kv read beyond allocated blocks")
    }
    let bid = tbl[logical_blk]
    let kp = self.k_pool[bid][layer]
    let src_off = slot * self.kv_dim
    let dst_off = pos * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      out[dst_off + d] = kp[src_off + d]
    }
  }
  out
}

///|
pub impl @spec.KvCache for PagedKvCache with fn read_v(self, seq_id, layer, len) {
  let tbl = match self.seq_tables.get(seq_id) {
    Some(t) => t
    None => return []
  }
  let out = Array::make(len * self.kv_dim, Float::from_int(0))
  for pos = 0; pos < len; pos = pos + 1 {
    let logical_blk = pos / self.block_size
    let slot = pos % self.block_size
    if logical_blk >= tbl.length() {
      raise @spec.InvalidRequest("kv read beyond allocated blocks")
    }
    let bid = tbl[logical_blk]
    let vp = self.v_pool[bid][layer]
    let src_off = slot * self.kv_dim
    let dst_off = pos * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      out[dst_off + d] = vp[src_off + d]
    }
  }
  out
}

///|
pub impl @spec.KvCache for PagedKvCache with fn free_sequence(self, seq_id) {
  match self.seq_tables.get(seq_id) {
    Some(tbl) => {
      for bid in tbl {
        self.release_block(bid)
      }
      self.seq_tables.remove(seq_id)
    }
    None => ()
  }
  self.seq_lens.remove(seq_id)
}

///|
pub impl @spec.KvCache for PagedKvCache with fn clear(self) {
  self.seq_tables.clear()
  self.seq_lens.clear()
  self.free_list.clear()
  for b = 0; b < self.num_blocks; b = b + 1 {
    self.ref_counts[b] = 0
    self.free_list.push(self.num_blocks - 1 - b)
  }
}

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
