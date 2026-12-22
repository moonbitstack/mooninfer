///|
/// Required physical block count for `seq_len` tokens with `block_size` slots per block.
pub fn paged_kv_blocks_bound(
  seq_len : Int32,
  block_size : Int32,
) -> Int32 where {
  proof_require: seq_len >= 0 && block_size > 0,
  proof_ensure: result => result >= 0 && result * block_size >= seq_len,
} {
  if seq_len == 0 {
    0
  } else {
    (seq_len + block_size - 1) / block_size
  }
}

///|
/// Conservation of physical blocks in the paged KV pool.
pub fn kv_block_accounting(
  used : Int32,
  free_cnt : Int32,
  total : Int32,
) -> Bool where {
  proof_require: used >= 0 && free_cnt >= 0 && used + free_cnt == total,
  proof_ensure: result => result && used <= total && free_cnt <= total,
} {
  used + free_cnt == total
}

///|
/// Speculative decoding emits between 1 and `gamma + 1` tokens when `accepted <= gamma`.
pub fn speculative_accept_bound(
  accepted : Int32,
  gamma : Int32,
) -> Bool where {
  proof_require: gamma >= 1 && accepted >= 0 && accepted <= gamma,
  proof_ensure: result => {
    result && accepted + 1 >= 1 && accepted + 1 <= gamma + 1
  },
} {
  accepted >= 0 && accepted <= gamma
}

///|
/// Continuous batching step never exceeds the configured token budget.
pub fn batch_token_budget(
  scheduled : Int32,
  budget : Int32,
) -> Bool where {
  proof_require: budget > 0 && scheduled >= 0 && scheduled <= budget,
  proof_ensure: result => result && budget - scheduled >= 0,
} {
  scheduled <= budget
}

///|
/// Grouped-query attention maps any query head index into a valid KV head index.
pub fn gqa_group_index_bound(
  head : Int32,
  num_heads : Int32,
  num_kv_heads : Int32,
) -> Int32 where {
  proof_require: num_heads > 0 &&
  num_kv_heads > 0 &&
  num_heads % num_kv_heads == 0 &&
  head >= 0 &&
  head < num_heads,
  proof_ensure: result => result >= 0 && result < num_kv_heads,
} {
  let group_size = num_heads / num_kv_heads
  head / group_size
}

///|
/// RadixKv reference count stays non-negative and only zero-ref nodes are evictable.
pub fn radix_evictable_only_unpinned(
  ref_count : Int32,
) -> Bool where {
  proof_require: ref_count >= 0,
  proof_ensure: result => result == (ref_count == 0),
} {
  ref_count == 0
}

///|
/// Chunked prefill cursor advances monotonically and preserves `consumed + remaining == total`.
pub fn chunked_prefill_conserved(
  cursor : Int32,
  chunk_len : Int32,
  total : Int32,
) -> Int32 where {
  proof_require: total >= 0 &&
  total <= 1048576 &&
  cursor >= 0 &&
  cursor <= total &&
  chunk_len >= 0 &&
  chunk_len <= total - cursor,
  proof_ensure: next => {
    next >= cursor && next <= total && next + (total - next) == total
  },
} {
  cursor + chunk_len
}
