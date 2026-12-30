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

///|
/// PDA stack transition keeps stack depth non-negative on push (+1) or guarded pop (-1).
pub fn pda_stack_depth_nonneg(
  depth : Int32,
  push : Bool,
) -> Int32 where {
  proof_require: depth >= 0 && depth < 1048576,
  proof_ensure: next => next >= 0 && next <= depth + 1,
} {
  if push {
    depth + 1
  } else if depth > 0 {
    depth - 1
  } else {
    0
  }
}

///|
/// `UInt64` bitset word count covers every token id strictly below `vocab_size`.
pub fn token_bitset_mask_bound(
  vocab_size : Int32,
) -> Int32 where {
  proof_require: vocab_size >= 0 && vocab_size <= 1048576,
  proof_ensure: words => words >= 0 && words * 64 >= vocab_size,
} {
  if vocab_size == 0 {
    0
  } else {
    (vocab_size + 63) / 64
  }
}

///|
/// Tree causal attention mask enforces strict no-future-leakage ordering.
pub fn draft_tree_causal_no_future(
  ancestor_idx : Int32,
  node_idx : Int32,
) -> Bool where {
  proof_require: ancestor_idx >= 0 && node_idx >= 0 && ancestor_idx <= node_idx,
  proof_ensure: ok => ok && node_idx - ancestor_idx >= 0,
} {
  ancestor_idx <= node_idx
}

///|
/// Preempting a sequence moves `reclaimed` blocks from used to free without changing total pool size.
pub fn preempt_reclaim_conserved(
  used : Int32,
  free_cnt : Int32,
  reclaimed : Int32,
  total : Int32,
) -> Bool where {
  proof_require: used >= 0 &&
  free_cnt >= 0 &&
  reclaimed >= 0 &&
  reclaimed <= used &&
  used + free_cnt == total,
  proof_ensure: ok => {
    ok && used - reclaimed >= 0 && free_cnt + reclaimed <= total
  },
} {
  used - reclaimed + (free_cnt + reclaimed) == total
}

///|
/// Multimodal placeholder splicing preserves exact sequence length when `media_len == pad_count`.
pub fn multimodal_splice_length_conserved(
  total : Int32,
  pad_pos : Int32,
  pad_count : Int32,
  media_len : Int32,
) -> Int32 where {
  proof_require: total >= 0 &&
  pad_pos >= 0 &&
  pad_count >= 0 &&
  pad_pos <= total - pad_count &&
  media_len == pad_count,
  proof_ensure: next => next == total,
} {
  let after = total - (pad_pos + pad_count)
  pad_pos + media_len + after
}

///|
/// Top-K MoE expert routing keeps inactive expert count non-negative.
pub fn moe_topk_route_bound(
  expert_count : Int32,
  active_k : Int32,
) -> Int32 where {
  proof_require: expert_count > 0 && active_k > 0 && active_k <= expert_count,
  proof_ensure: inactive => inactive >= 0 && inactive + active_k == expert_count,
} {
  expert_count - active_k
}
