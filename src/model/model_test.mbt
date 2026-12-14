///|
fn assert_close_f32(got : Float, want : Float, tol : Double) -> Unit {
  let diff = (got.to_double() - want.to_double()).abs()
  if diff > tol {
    abort("expected \{want}, got \{got} (diff=\{diff} > \{tol})")
  }
}

///|
test "differential parity vs numpy: llama, qwen2, qwen3" {
  // 1. Llama (norm RoPE, no bias, no qk_norm)
  let llama_cfg = @spec.ModelConfig::new(
    arch=@spec.Llama,
    vocab_size=16,
    hidden_size=8,
    intermediate_size=16,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
    max_seq_len=64,
  )
  let llama_bytes = @weights.build_synthetic_gguf(llama_cfg, seed=42UL)
  let llama_w = @weights.load_gguf(llama_bytes[:])
  let llama_cpu = @model.TransformerRunner::from_kind(llama_w, @spec.Cpu)
  let llama_wnpu = @model.TransformerRunner::from_kind(llama_w, @spec.Wnpu)
  let kv_cpu = @kv.PagedKvCache::new(num_layers=1, kv_dim=4)
  let kv_wnpu = @kv.PagedKvCache::new(num_layers=1, kv_dim=4)

  let l_cpu = @spec.ModelRunner::forward(llama_cpu, 1, [1, 9, 10][:], 0, kv_cpu)
  let l_wnpu = @spec.ModelRunner::forward(
    llama_wnpu,
    1,
    [1, 9, 10][:],
    0,
    kv_wnpu,
  )
  let want_llama : Array[Float] = [
    -0.3093507, 0.0354201, 0.0164069, 0.2367148, -0.0214842, 0.1435924,
  ]
  for i = 0; i < 6; i = i + 1 {
    assert_close_f32(l_cpu[i], want_llama[i], 1.0e-4)
    assert_close_f32(l_wnpu[i], want_llama[i], 1.0e-4)
  }

  // 2. Qwen2 (qkv_bias=True, neox RoPE)
  let qwen2_cfg = @spec.ModelConfig::new(
    arch=@spec.Qwen2,
    vocab_size=16,
    hidden_size=8,
    intermediate_size=16,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
    max_seq_len=64,
    qkv_bias=true,
    rope=@spec.RopeSpec::new(n_dims=4, neox=true),
  )
  let q2_bytes = @weights.build_synthetic_gguf(qwen2_cfg, seed=42UL)
  let q2_w = @weights.load_gguf(q2_bytes[:])
  let q2_runner = @model.TransformerRunner::from_kind(q2_w, @spec.Cpu)
  let kv_q2 = @kv.PagedKvCache::new(num_layers=1, kv_dim=4)
  let l_q2 = @spec.ModelRunner::forward(q2_runner, 1, [1, 3, 5][:], 0, kv_q2)
  let want_q2 : Array[Float] = [
    -0.2509513, 0.2809804, -0.1324734, 0.1582944, 0.3638114, 0.1004709,
  ]
  for i = 0; i < 6; i = i + 1 {
    assert_close_f32(l_q2[i], want_q2[i], 1.0e-4)
  }

  // 3. Qwen3 (qk_norm=True, neox RoPE)
  let qwen3_cfg = @spec.ModelConfig::new(
    arch=@spec.Qwen3,
    vocab_size=16,
    hidden_size=8,
    intermediate_size=16,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
    max_seq_len=64,
    qk_norm=true,
    rope=@spec.RopeSpec::new(n_dims=4, neox=true),
  )
  let q3_bytes = @weights.build_synthetic_gguf(qwen3_cfg, seed=42UL)
  let q3_w = @weights.load_gguf(q3_bytes[:])
  let q3_runner = @model.TransformerRunner::from_kind(q3_w, @spec.Cpu)
  let kv_q3 = @kv.PagedKvCache::new(num_layers=1, kv_dim=4)
  let l_q3 = @spec.ModelRunner::forward(q3_runner, 1, [1, 4, 7][:], 0, kv_q3)
  let want_q3 : Array[Float] = [
    0.0265229, 0.0040666, -0.1625012, -0.047759, 0.1349264, 0.1617484,
  ]
  for i = 0; i < 6; i = i + 1 {
    assert_close_f32(l_q3[i], want_q3[i], 1.0e-4)
  }
}

///|
test "safetensors loader roundtrip" {
  let cfg = @spec.ModelConfig::new(
    arch=@spec.Llama,
    vocab_size=4,
    hidden_size=4,
    intermediate_size=4,
    num_layers=1,
    num_heads=1,
    num_kv_heads=1,
    head_dim=4,
    tie_word_embeddings=true,
  )
  let gguf = @weights.build_synthetic_gguf(cfg, seed=7UL)
  let w = @weights.load_gguf(gguf[:])
  let pairs : Array[(String, @moonsft.TensorView)] = []
  let map_hf = fn(gname : String) -> String {
    match gname {
      "token_embd.weight" => "model.embed_tokens.weight"
      "output_norm.weight" => "model.norm.weight"
      "blk.0.attn_norm.weight" => "model.layers.0.input_layernorm.weight"
      "blk.0.ffn_norm.weight" =>
        "model.layers.0.post_attention_layernorm.weight"
      "blk.0.attn_q.weight" => "model.layers.0.self_attn.q_proj.weight"
      "blk.0.attn_k.weight" => "model.layers.0.self_attn.k_proj.weight"
      "blk.0.attn_v.weight" => "model.layers.0.self_attn.v_proj.weight"
      "blk.0.attn_output.weight" => "model.layers.0.self_attn.o_proj.weight"
      "blk.0.ffn_gate.weight" => "model.layers.0.mlp.gate_proj.weight"
      "blk.0.ffn_up.weight" => "model.layers.0.mlp.up_proj.weight"
      "blk.0.ffn_down.weight" => "model.layers.0.mlp.down_proj.weight"
      _ => gname
    }
  }
  for name in w.tensor_names() {
    let t = w.require(name)
    let raw = t.bytes() catch { err => abort("\{err}") }
    let shape = if t.ndim() == 2 { [t.dim(1), t.dim(0)] } else { t.ne() }
    pairs.push((map_hf(name), { dtype: @moonsft.F32, shape, data: raw[:], }))
  }
  let sft_bytes = @moonsft.serialize(pairs)
  let w2 = @weights.load_safetensors(sft_bytes[:], cfg)
  let r1 = @model.TransformerRunner::new(w)
  let r2 = @model.TransformerRunner::new(w2)
  let kv1 = @kv.PagedKvCache::new(num_layers=1, kv_dim=4)
  let kv2 = @kv.PagedKvCache::new(num_layers=1, kv_dim=4)
  let l1 = @spec.ModelRunner::forward(r1, 1, [1, 2][:], 0, kv1)
  let l2 = @spec.ModelRunner::forward(r2, 1, [1, 2][:], 0, kv2)
  for i = 0; i < l1.length(); i = i + 1 {
    assert_close_f32(l1[i], l2[i], 1.0e-6)
  }
}
