///|
/// Paged KV cache with `@moonggml/tensor` storage-backed physical block pool
/// and copy-on-write prefix sharing (`fork_sequence`).
pub struct PagedKvCache {
  num_layers : Int32
  kv_dim : Int32
  block_size : Int32
  num_blocks : Int32
  max_seq_len : Int32
  block_stride : Int32
  k_pool : &@tensor.Storage
  v_pool : &@tensor.Storage
  ref_counts : Array[Int32]
  free_list : Array[Int32]
  seq_tables : Map[Int32, Array[Int32]]
  seq_lens : Map[Int32, Int32]
}

///|
fn pool_image(
  storage : &@tensor.Storage,
) -> FixedArray[Byte] raise @spec.Refused {
  match storage.host_image() {
    Some(img) => img
    None => raise @spec.InvalidConfig("paged kv storage is not host-accessible")
  }
}

///|
/// Allocate `num_blocks` physical blocks of `block_size * kv_dim` slots per layer
/// backed by host-accessible `@moonggml/tensor.Storage`.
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
  let block_stride = num_layers * block_size * kv_dim
  let total_elems = num_blocks.to_int64() * block_stride.to_int64()
  let total_bytes = total_elems * 4L
  if total_bytes <= 0L || total_bytes > 2147483647L {
    raise @spec.InvalidConfig("paged kv pool size exceeds 2 GiB host limit")
  }
  let byte_len = total_bytes.to_int()
  let k_pool : &@tensor.Storage = @tensor.HostStorage::new(byte_len~)
  let v_pool : &@tensor.Storage = @tensor.HostStorage::new(byte_len~)
  let free_list : Array[Int32] = []
  for b = 0; b < num_blocks; b = b + 1 {
    free_list.push(num_blocks - 1 - b)
  }
  {
    num_layers,
    kv_dim,
    block_size,
    num_blocks,
    max_seq_len,
    block_stride,
    k_pool,
    v_pool,
    ref_counts: Array::make(num_blocks, 0),
    free_list,
    seq_tables: Map([]),
    seq_lens: Map([]),
  }
}

///|
/// Return the underlying key pool `@moonggml/tensor.Storage`.
pub fn PagedKvCache::k_storage(self : PagedKvCache) -> &@tensor.Storage {
  self.k_pool
}

///|
/// Return the underlying value pool `@moonggml/tensor.Storage`.
pub fn PagedKvCache::v_storage(self : PagedKvCache) -> &@tensor.Storage {
  self.v_pool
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
fn PagedKvCache::slot_base(
  self : PagedKvCache,
  bid : Int32,
  layer : Int32,
  slot : Int32,
) -> Int32 {
  bid * self.block_stride + (layer * self.block_size + slot) * self.kv_dim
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
    let k_img = pool_image(self.k_pool)
    let v_img = pool_image(self.v_pool)
    let block_bytes = self.block_stride * 4
    let src_off = bid * block_bytes
    let dst_off = fresh * block_bytes
    for i = 0; i < block_bytes; i = i + 1 {
      k_img[dst_off + i] = k_img[src_off + i]
      v_img[dst_off + i] = v_img[src_off + i]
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
  let k_img = pool_image(self.k_pool)
  let v_img = pool_image(self.v_pool)
  for t = 0; t < n_tokens; t = t + 1 {
    let pos = cur_len + t
    let logical_blk = pos / self.block_size
    let slot = pos % self.block_size
    let bid = self.ensure_writable_block(seq_id, logical_blk)
    let dst_off = self.slot_base(bid, layer, slot)
    let src_off = t * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      @tensor.write_f32_at(k_img, dst_off + d, k[src_off + d])
      @tensor.write_f32_at(v_img, dst_off + d, v[src_off + d])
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
  let k_img = pool_image(self.k_pool)
  let out = Array::make(len * self.kv_dim, Float::from_int(0))
  for pos = 0; pos < len; pos = pos + 1 {
    let logical_blk = pos / self.block_size
    let slot = pos % self.block_size
    if logical_blk >= tbl.length() {
      raise @spec.InvalidRequest("kv read beyond allocated blocks")
    }
    let bid = tbl[logical_blk]
    let src_off = self.slot_base(bid, layer, slot)
    let dst_off = pos * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      out[dst_off + d] = @tensor.read_f32_at(k_img, src_off + d)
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
  let v_img = pool_image(self.v_pool)
  let out = Array::make(len * self.kv_dim, Float::from_int(0))
  for pos = 0; pos < len; pos = pos + 1 {
    let logical_blk = pos / self.block_size
    let slot = pos % self.block_size
    if logical_blk >= tbl.length() {
      raise @spec.InvalidRequest("kv read beyond allocated blocks")
    }
    let bid = tbl[logical_blk]
    let src_off = self.slot_base(bid, layer, slot)
    let dst_off = pos * self.kv_dim
    for d = 0; d < self.kv_dim; d = d + 1 {
      out[dst_off + d] = @tensor.read_f32_at(v_img, src_off + d)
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
