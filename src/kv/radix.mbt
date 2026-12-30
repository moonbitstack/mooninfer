// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Prefix-sharing radix tree KV cache (`RadixKv`) for cross-request prompt
// reuse with reference counting and zero-ref eviction safety.

///|
struct RadixNode {
  mut ref_count : Int32
  kv_block : Int32
  children : Map[Int32, RadixNode]
}

///|
/// Radix-tree prefix cache tracking shared prompt prefixes and reference counts.
pub struct RadixKv {
  root : RadixNode
  mut hits : Int64
  mut misses : Int64
  mut cached_nodes : Int32
}

///|
/// Creates an empty `RadixKv` prefix cache.
pub fn RadixKv::new() -> RadixKv {
  {
    root: { ref_count: 1, kv_block: -1, children: Map([]), },
    hits: 0L,
    misses: 0L,
    cached_nodes: 0,
  }
}

///|
/// Matches the longest cached prefix of `tokens`, returning `(matched_len, block_ids)`
/// and incrementing hit/miss counters.
pub fn RadixKv::match_prefix(
  self : RadixKv,
  tokens : Array[Int32],
) -> (Int32, Array[Int32]) {
  let mut cur = self.root
  let blocks : Array[Int32] = []
  let mut matched = 0
  for tok in tokens {
    match cur.children.get(tok) {
      Some(next) => {
        blocks.push(next.kv_block)
        cur = next
        matched = matched + 1
      }
      None => break
    }
  }
  self.hits = self.hits + matched.to_int64()
  self.misses = self.misses + (tokens.length() - matched).to_int64()
  (matched, blocks)
}

///|
/// Inserts `tokens` with associated `block_ids` into the radix tree, incrementing
/// node reference counts along the prefix when `pin=true`.
pub fn RadixKv::insert(
  self : RadixKv,
  tokens : Array[Int32],
  block_ids : Array[Int32],
  pin~ : Bool = false,
) -> Int32 {
  let mut cur = self.root
  let mut added = 0
  for i, tok in tokens {
    let bid = if i < block_ids.length() { block_ids[i] } else { -1 }
    match cur.children.get(tok) {
      Some(existing) => {
        if pin {
          existing.ref_count = existing.ref_count + 1
        }
        cur = existing
      }
      None => {
        let node : RadixNode = {
          ref_count: if pin {
            1
          } else {
            0
          },
          kv_block: bid,
          children: Map([]),
        }
        cur.children[tok] = node
        cur = node
        self.cached_nodes = self.cached_nodes + 1
        added = added + 1
      }
    }
  }
  added
}

///|
/// Releases one pin along the prefix `tokens` (never drops `ref_count` below 0).
pub fn RadixKv::release(self : RadixKv, tokens : Array[Int32]) -> Unit {
  let mut cur = self.root
  for tok in tokens {
    match cur.children.get(tok) {
      Some(next) => {
        if next.ref_count > 0 {
          next.ref_count = next.ref_count - 1
        }
        cur = next
      }
      None => break
    }
  }
}

///|
/// Evicts unpinned leaf nodes (`ref_count == 0`) with zero children, returning
/// the number of evicted nodes.
pub fn RadixKv::evict_unpinned(
  self : RadixKv,
  max_evict~ : Int32 = 64,
) -> Int32 {
  let mut evicted = 0
  fn sweep(node : RadixNode, budget : Int32) -> Int32 {
    let mut done = 0
    let drop_keys : Array[Int32] = []
    for entry in node.children {
      let (k, child) = entry
      if done >= budget {
        break
      }
      done = done + sweep(child, budget - done)
      if child.ref_count == 0 && child.children.is_empty() && done < budget {
        drop_keys.push(k)
        done = done + 1
      }
    }
    for k in drop_keys {
      node.children.remove(k)
    }
    done
  }
  evicted = sweep(self.root, max_evict)
  self.cached_nodes = self.cached_nodes - evicted
  evicted
}

///|
/// Total cached prefix token nodes currently retained.
pub fn RadixKv::cached_count(self : RadixKv) -> Int32 {
  self.cached_nodes
}

///|
/// Cumulative token hits served from the radix prefix cache.
pub fn RadixKv::hit_tokens(self : RadixKv) -> Int64 {
  self.hits
}

///|
/// Cumulative token misses requiring prefill computation.
pub fn RadixKv::miss_tokens(self : RadixKv) -> Int64 {
  self.misses
}
