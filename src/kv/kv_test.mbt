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
