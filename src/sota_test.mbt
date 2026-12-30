///|
test "WaveA1: EngineConfig, StreamFramer, from_storage, MoE, SSM, VLM, PDA, DraftTree, top_logprobs" {
  // EngineConfig resolve
  let ec = @mooninfer.EngineConfig::resolve(
    config=@mooninfer.EngineConfig::new(block_size=8, num_blocks=32),
    num_blocks=64,
  )
  assert_eq(ec.block_size, 8)
  assert_eq(ec.num_blocks, 64)

  // StreamFramer <think>...</think> across chunk boundaries
  let framer = @mooninfer.StreamFramer::new()
  let c1 = framer.push("hel<thi", step=0)
  assert_eq(c1.content_delta, "hel")
  assert_eq(c1.reasoning_delta, "")
  let c2 = framer.push("nk>why</th", step=1)
  assert_eq(c2.content_delta, "")
  assert_eq(c2.reasoning_delta, "why")
  let c3 = framer.push("ink>ok", step=2)
  assert_eq(c3.content_delta, "ok")
  assert_eq(c3.reasoning_delta, "")
  let cf = framer.flush(finish_reason=@spec.Eos, step=3)
  assert_eq(cf.finish_reason, Some(@spec.Eos))

  // Weights::from_storage zero-conversion handoff
  let cfg = @spec.ModelConfig::new(
    arch=@spec.Llama,
    vocab_size=8,
    hidden_size=4,
    intermediate_size=8,
    num_layers=1,
    num_heads=2,
    head_dim=2,
  )
  let ws = @mooninfer.Weights::from_storage(cfg, Map([]))
  assert_eq(ws.config().vocab_size, 8)
  assert_eq(ws.tensor_names().length(), 0)

  // ArchRegistry open registration
  let reg = @mooninfer.ArchRegistry::new()
  assert_eq(reg.names().length(), 0)

  // MoE top-K routing
  let routed = @model.top_k_route([0.1F, 2.0F, 0.5F, 1.0F][:], 2)
  assert_eq(routed.length(), 2)
  assert_eq(routed[0].0, 1)
  assert_eq(routed[1].0, 3)
  let wsum = routed[0].1 + routed[1].1
  assert_true((wsum - 1.0F).abs() < 1.0e-5F)

  // SSM recurrence step
  let next_s = @model.ssm_step(
    [1.0F, 2.0F],
    [0.5F, 0.5F][:],
    [1.0F, -1.0F][:],
    2.0F,
  )
  assert_eq(next_s, [2.5F, -1.0F])

  // VLM linear projector & placeholder splicing
  let proj = @mooninfer.LinearProjector::new(in_dim=2, out_dim=2, weight=[
    1.0F, 0.0F, 0.0F, 2.0F,
  ])
  let p_out = proj.project([[3.0F, 4.0F]])
  assert_eq(p_out, [[3.0F, 8.0F]])
  let spliced = @mooninfer.splice_media_embeddings(
    [[0.0F, 0.0F], [9.0F, 9.0F], [1.0F, 1.0F]],
    1,
    1,
    p_out,
  )
  assert_eq(spliced.length(), 3)
  assert_eq(spliced[1], [3.0F, 8.0F])

  // top_logprobs descending order
  let lp = @mooninfer.top_logprobs([0.0F, 3.0F, 1.0F][:], 3)
  assert_eq(lp.length(), 3)
  assert_eq(lp[0].0, 1)
  assert_true(lp[0].1 > lp[1].1 && lp[1].1 > lp[2].1)

  // LogitBiasProcessor
  let bias = @mooninfer.LogitBiasProcessor::new(Map([(1, 5.0F)]))
  let bl = [0.0F, 1.0F]
  let empty_h : Array[Int32] = []
  @spec.LogitsProcessor::process(bias, bl, empty_h[:])
  assert_eq(bl[1], 6.0F)

  // PdaGrammarCompiler & CompiledGrammarMask fork/rollback
  let pda = @mooninfer.PdaGrammarCompiler::new(
    [(0, b"a"), (1, b"b")],
    vocab_size=2,
  )
  let step_fn = fn(st : Int32, b : Byte) -> Int32? {
    if st == 0 && b == b'a' {
      Some(1)
    } else if st == 1 && b == b'b' {
      Some(2)
    } else {
      None
    }
  }
  let gmask = @mooninfer.CompiledGrammarMask::new(pda, step_fn, fn(st) {
    st == 2
  })
  let snap = gmask.fork()
  let ml = [0.0F, 0.0F]
  @spec.GrammarMask::mask_logits(gmask, ml, empty_h[:])
  assert_true(ml[0] >= 0.0F && ml[1] < -1.0e20F)
  @spec.GrammarMask::advance(gmask, 0, "a"[:])
  assert_eq(gmask.state(), 1)
  gmask.rollback(snap)
  assert_eq(gmask.state(), 0)
  assert_true(pda.cached_states() >= 1)

  // DraftTree causal mask & verify_greedy
  let tree = @mooninfer.DraftTree::new(10)
  let c_a = tree.add_child(0, 20)
  let _c_b = tree.add_child(0, 30)
  let c_a1 = tree.add_child(c_a, 40)
  assert_eq(tree.len(), 4)
  assert_true(tree.is_ancestor(0, c_a1))
  assert_false(tree.is_ancestor(2, c_a1))
  let cmask = tree.causal_mask()
  assert_eq(cmask[0], 0.0F)
  assert_true(cmask[c_a1 * 4 + 2] < -1.0e8F)
  let verified = tree.verify_greedy([20, 40, 99, 50][:])
  assert_eq(verified, [20, 40, 50])
}
