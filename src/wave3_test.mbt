// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave3: RadixKv, ChunkedPrefill, NgramDraft, LoraPool, HybridKv, embed/rerank, filters" {
  // RadixKv prefix reuse & unpinned eviction safety
  let radix = @mooninfer.RadixKv::new()
  let _ = radix.insert([1, 2, 3, 4], [10, 11, 12, 13], pin=true)
  let _ = radix.insert([1, 2, 5], [10, 11, 14], pin=false)
  let (matched, blocks) = radix.match_prefix([1, 2, 3, 99])
  assert_eq(matched, 3)
  assert_eq(blocks, [10, 11, 12])
  // Pinned prefix cannot be evicted; unpinned leaf 5 can.
  assert_eq(radix.evict_unpinned(), 1)
  assert_eq(radix.cached_count(), 4)
  radix.release([1, 2, 3, 4])
  assert_eq(radix.evict_unpinned(), 4)
  assert_eq(radix.cached_count(), 0)

  // ChunkedPrefill cursor conservation
  let cp = @mooninfer.ChunkedPrefill::new(
    seq_id=7,
    prompt=[10, 20, 30, 40, 50],
    chunk_size=2,
  )
  let c0 = cp.next_chunk(budget=10).unwrap()
  assert_eq(c0.tokens, [10, 20])
  assert_false(c0.is_final)
  let c1 = cp.next_chunk(budget=2).unwrap()
  assert_eq(c1.tokens, [30, 40])
  let c2 = cp.next_chunk(budget=5).unwrap()
  assert_eq(c2.tokens, [50])
  assert_true(c2.is_final)
  assert_eq(cp.consumed(), 5)
  assert_eq(cp.remaining(), 0)
  assert_true(cp.is_done())

  // NgramDraft suffix lookup
  let draft : &@mooninfer.DraftSource = @mooninfer.NgramDraft::new(n=2)
  assert_eq(draft.propose([1, 2, 3, 4, 1, 2], 2), [3, 4])

  // LoraPool & LoraAdapter
  let pool = @mooninfer.LoraPool::new()
  let adapter = @mooninfer.LoraAdapter::new(
    id="tenant_a",
    rank=1,
    in_dim=2,
    out_dim=2,
    alpha=2.0F,
    a_data=[1.0F, 0.0F],
    b_data=[3.0F, 4.0F],
  )
  pool.register(adapter)
  assert_eq(pool.count(), 1)
  let a = pool.get("tenant_a").unwrap()
  assert_eq(a.apply([2.0F, 5.0F], [10.0F, 20.0F], scale=0.0F), [10.0F, 20.0F])
  assert_eq(a.apply([2.0F, 5.0F], [10.0F, 20.0F], scale=1.0F), [22.0F, 36.0F])

  // HybridKv quantized KV + SSM state
  let hk = @mooninfer.HybridKv::new(kv_dim=2, state_dim=2)
  hk.append_kv(1, [1.0F, -1.0F], [0.5F, -0.25F])
  hk.set_state(1, [3.0F, 4.0F])
  let (k_out, v_out) = hk.read_kv(1, 0).unwrap()
  assert_true((k_out[0] - 1.0F).abs() < 0.02F)
  assert_true((v_out[1] + 0.25F).abs() < 0.02F)
  assert_eq(hk.get_state(1).unwrap(), [3.0F, 4.0F])
  hk.free(1)
  assert_eq(hk.seq_len(1), 0)

  // embed_pool & rerank_score
  let emb = @mooninfer.embed_pool(
    [[3.0F, 0.0F], [3.0F, 4.0F]],
    mode=@mooninfer.PoolingMode::Mean,
  )
  let norm_sq = emb[0] * emb[0] + emb[1] * emb[1]
  assert_true((norm_sq - 1.0F).abs() < 1.0e-5F)
  assert_true((@mooninfer.rerank_score(emb, emb) - 1.0F).abs() < 1.0e-5F)

  // Advanced logits processors and MirostatV2
  let empty_hist : Array[Int32] = []
  let l1 = [10.0F, 0.0F, 0.0F]
  @mooninfer.LogitsProcessor::process(
    @mooninfer.MinPProcessor::new(0.1F),
    l1,
    empty_hist[:],
  )
  assert_true(l1[1] < -1.0e20F)
  let l2 = [0.0F, 0.0F, 0.0F]
  let hist2 : Array[Int32] = [1, 2, 0, 1, 2]
  @mooninfer.LogitsProcessor::process(
    @mooninfer.DryPenaltyProcessor::new(multiplier=2.0F, allowed_len=2),
    l2,
    hist2[:],
  )
  assert_eq(l2[0], -2.0F)
  let l3 = [5.0F, 4.0F, -10.0F]
  @mooninfer.LogitsProcessor::process(
    @mooninfer.XtcProcessor::new(0.1F),
    l3,
    empty_hist[:],
  )
  assert_true(l3[0] < -1.0e20F)
  let cfg_out = @mooninfer.CfgMixer::new(scale=2.0F).combine([3.0F], [1.0F])
  assert_eq(cfg_out, [5.0F])
  let miro = @mooninfer.MirostatV2::new(tau=1.0F, eta=0.5F)
  let _ = miro.step([10.0F, 0.0F])
  assert_true(miro.mu() > 2.0F)
}
