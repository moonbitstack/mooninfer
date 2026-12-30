///|
test "paged kv cow fork and free" {
  let kv = @kv.PagedKvCache::new(
    num_layers=2,
    kv_dim=4,
    block_size=2,
    num_blocks=8,
    max_seq_len=16,
  )
  assert_eq(kv.free_blocks(), 8)
  let k0 : Array[Float] = [1.0, 2.0, 3.0, 4.0]
  let v0 : Array[Float] = [5.0, 6.0, 7.0, 8.0]
  @spec.KvCache::append(kv, 1, 0, k0[:], v0[:])
  @spec.KvCache::append(kv, 1, 1, k0[:], v0[:])
  assert_eq(@spec.KvCache::seq_len(kv, 1), 1)
  assert_eq(kv.used_blocks(), 1)

  // Fork seq 1 -> seq 2 shares physical block
  kv.fork_sequence(1, 2)
  assert_eq(kv.used_blocks(), 1)
  assert_eq(@spec.KvCache::seq_len(kv, 2), 1)

  // Appending to seq 2 triggers CoW copy on block 0
  let k1 : Array[Float] = [9.0, 10.0, 11.0, 12.0]
  let v1 : Array[Float] = [13.0, 14.0, 15.0, 16.0]
  @spec.KvCache::append(kv, 2, 0, k1[:], v1[:])
  @spec.KvCache::append(kv, 2, 1, k1[:], v1[:])
  assert_eq(kv.used_blocks(), 2)
  assert_eq(@spec.KvCache::seq_len(kv, 1), 1)
  assert_eq(@spec.KvCache::seq_len(kv, 2), 2)

  let s1_k = @spec.KvCache::read_k(kv, 1, 0, 1)
  let s2_k = @spec.KvCache::read_k(kv, 2, 0, 2)
  assert_eq(s1_k[0], Float::from_int(1))
  assert_eq(s2_k[4], Float::from_int(9))

  @spec.KvCache::free_sequence(kv, 1)
  assert_eq(kv.used_blocks(), 1)
  @spec.KvCache::free_sequence(kv, 2)
  assert_eq(kv.used_blocks(), 0)
  assert_eq(kv.free_blocks(), 8)
}

///|
test "ring kv sliding window" {
  let kv = @kv.RingKvCache::new(num_layers=1, kv_dim=2, window_size=2)
  @spec.KvCache::append(kv, 1, 0, [1.0F, 1.0F][:], [2.0F, 2.0F][:])
  @spec.KvCache::append(kv, 1, 0, [3.0F, 3.0F][:], [4.0F, 4.0F][:])
  @spec.KvCache::append(kv, 1, 0, [5.0F, 5.0F][:], [6.0F, 6.0F][:])
  assert_eq(@spec.KvCache::seq_len(kv, 1), 2)
  let k = @spec.KvCache::read_k(kv, 1, 0, 2)
  assert_eq(k[0], Float::from_int(3))
  assert_eq(k[2], Float::from_int(5))
}

///|
test "paged kv storage byte length matches pool geometry" {
  let kv = @kv.PagedKvCache::new(
    num_layers=2,
    kv_dim=4,
    block_size=2,
    num_blocks=4,
  )
  // 4 blocks * 2 layers * 2 slots * 4 floats * 4 bytes = 256 bytes
  assert_eq(kv.k_storage().byte_len(), 256)
  assert_eq(kv.v_storage().byte_len(), 256)
}

///|
test "radix kv implements KvCache with prefix sharing" {
  let paged = @kv.PagedKvCache::new(
    num_layers=2,
    kv_dim=2,
    block_size=2,
    num_blocks=8,
    max_seq_len=16,
  )
  let radix = @kv.RadixKv::with_paged(paged)
  let cache : &@spec.KvCache = radix
  assert_eq(cache.num_layers(), 2)
  assert_eq(cache.max_seq_len(), 16)

  let k0 : Array[Float] = [1.0, 2.0, 3.0, 4.0]
  let v0 : Array[Float] = [5.0, 6.0, 7.0, 8.0]
  cache.append(1, 0, k0[:], v0[:])
  cache.append(1, 1, k0[:], v0[:])
  assert_eq(cache.seq_len(1), 2)
  let _ = radix.insert([10, 20], paged.block_table(1), pin=true)

  // Second request shares prefix via CoW fork without copying physical blocks.
  let matched = radix.share_prefix(1, 2, [10, 20, 30])
  assert_eq(matched, 2)
  assert_eq(cache.seq_len(2), 2)
  assert_eq(paged.used_blocks(), 1)
  assert_eq(cache.read_k(2, 0, 2), k0)

  // Standalone append beyond prefix triggers CoW and preserves seq 1.
  cache.append(2, 0, [9.0F, 10.0F][:], [11.0F, 12.0F][:])
  cache.append(2, 1, [9.0F, 10.0F][:], [11.0F, 12.0F][:])
  assert_eq(cache.seq_len(1), 2)
  assert_eq(cache.seq_len(2), 3)
  assert_eq(paged.used_blocks(), 2)
  cache.clear()
  assert_eq(radix.cached_count(), 0)
  assert_eq(paged.used_blocks(), 0)
}

///|
test "hybrid kv storage implements KvCache with rollback replay" {
  let hk = @kv.HybridKv::new(
    kv_dim=2,
    state_dim=2,
    num_layers=2,
    max_seq_len=32,
  )
  let cache : &@spec.KvCache = hk
  assert_eq(cache.num_layers(), 2)
  assert_eq(cache.max_seq_len(), 32)

  // Prefill 2 tokens across 2 layers and checkpoint SSM state.
  let pre_k : Array[Float] = [1.0, -2.0, 0.5, 1.5]
  let pre_v : Array[Float] = [-1.0, 0.25, 2.0, -0.5]
  cache.append(1, 0, pre_k[:], pre_v[:])
  cache.append(1, 1, pre_k[:], pre_v[:])
  hk.set_state(1, [3.0F, 4.0F])
  assert_eq(cache.seq_len(1), 2)

  // Decode 3 tokens.
  let dec_k : Array[Float] = [0.25, -0.75, 1.25, 2.25, -1.5, 0.5]
  let dec_v : Array[Float] = [0.5, 1.0, -0.5, 1.5, 2.0, -1.0]
  cache.append(1, 0, dec_k[:], dec_v[:])
  cache.append(1, 1, dec_k[:], dec_v[:])
  assert_eq(cache.seq_len(1), 5)
  let snap_k = cache.read_k(1, 0, 5)
  let snap_v = cache.read_v(1, 1, 5)

  // Roll back 3 steps, restore state, and replay the same 3 decode tokens.
  hk.truncate(1, 2)
  assert_eq(cache.seq_len(1), 2)
  cache.append(1, 0, dec_k[:], dec_v[:])
  cache.append(1, 1, dec_k[:], dec_v[:])
  assert_eq(cache.read_k(1, 0, 5), snap_k)
  assert_eq(cache.read_v(1, 1, 5), snap_v)
  assert_eq(hk.get_state(1).unwrap(), [3.0F, 4.0F])
  cache.clear()
  assert_eq(cache.seq_len(1), 0)
}
