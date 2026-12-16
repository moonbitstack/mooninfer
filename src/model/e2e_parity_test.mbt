// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn greedy_argmax(logits : Array[Float]) -> (Int32, Float) {
  let mut best_id = 0
  let mut best_val = logits[0]
  for i = 1; i < logits.length(); i = i + 1 {
    if logits[i] > best_val {
      best_val = logits[i]
      best_id = i
    }
  }
  (best_id, best_val)
}

///|
fn greedy_decode_8(
  runner : @model.TransformerRunner,
  kv : @kv.PagedKvCache,
  prompt : Array[Int32],
) -> (Array[Int32], Array[Float]) raise {
  let tokens : Array[Int32] = []
  let top_logits : Array[Float] = []
  let mut logits = @spec.ModelRunner::forward(runner, 1, prompt[:], 0, kv)
  for step = 0; step < 8; step = step + 1 {
    let (tok, val) = greedy_argmax(logits)
    tokens.push(tok)
    top_logits.push(val)
    if step < 7 {
      logits = @spec.ModelRunner::forward(
        runner,
        1,
        [tok][:],
        prompt.length() + step,
        kv,
      )
    }
  }
  (tokens, top_logits)
}

///|
fn assert_decode_parity(
  load_w : () -> @weights.Weights raise,
  prompt : Array[Int32],
) -> Unit raise {
  let w_cpu = load_w()
  let w_wgpu = load_w()
  let w_wnpu = load_w()
  let r_cpu = @model.TransformerRunner::from_kind(w_cpu, @spec.Cpu)
  let r_wgpu = @model.TransformerRunner::from_kind(w_wgpu, @spec.Wgpu)
  let r_wnpu = @model.TransformerRunner::from_kind(w_wnpu, @spec.Wnpu)
  let cfg = w_cpu.config()
  let kv_dim = cfg.num_kv_heads * cfg.head_dim
  let (t_cpu, l_cpu) = greedy_decode_8(
    r_cpu,
    @kv.PagedKvCache::new(num_layers=cfg.num_layers, kv_dim~),
    prompt,
  )
  let (t_wgpu, l_wgpu) = greedy_decode_8(
    r_wgpu,
    @kv.PagedKvCache::new(num_layers=cfg.num_layers, kv_dim~),
    prompt,
  )
  let (t_wnpu, l_wnpu) = greedy_decode_8(
    r_wnpu,
    @kv.PagedKvCache::new(num_layers=cfg.num_layers, kv_dim~),
    prompt,
  )
  assert_eq(t_wgpu, t_cpu)
  assert_eq(t_wnpu, t_cpu)
  for i = 0; i < l_cpu.length(); i = i + 1 {
    assert_close_f32(l_wgpu[i], l_cpu[i], 1.0e-4)
    assert_close_f32(l_wnpu[i], l_cpu[i], 1.0e-4)
  }
}

///|
test "tri-backend 8-step autoregressive parity: Llama, Qwen2, Qwen3 + GenerateRequest::resolve" {
  let req = @spec.GenerateRequest::resolve(
    prompt="hi",
    max_tokens=8,
    add_bos=false,
  )
  assert_eq(req.prompt, "hi")
  assert_eq(req.max_tokens, 8)
  assert_eq(req.add_bos, false)
  let req_base = @spec.GenerateRequest::resolve(
    config=req,
    max_tokens=99,
    wins=Base,
  )
  assert_eq(req_base.max_tokens, 8)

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
  let llama_gguf = @weights.build_synthetic_gguf(llama_cfg, seed=42UL)
  assert_decode_parity(fn() raise { @weights.load_gguf(llama_gguf[:]) }, [
    1, 9, 10,
  ])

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
  let qwen2_gguf = @weights.build_synthetic_gguf(qwen2_cfg, seed=42UL)
  assert_decode_parity(fn() raise { @weights.load_gguf(qwen2_gguf[:]) }, [
    1, 3, 5,
  ])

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
  let qwen3_gguf = @weights.build_synthetic_gguf(qwen3_cfg, seed=42UL)
  assert_decode_parity(fn() raise { @weights.load_gguf(qwen3_gguf[:]) }, [
    1, 4, 7,
  ])

  // Safetensors round-trip 8-step tri-backend parity
  let llama_w = @weights.load_gguf(llama_gguf[:])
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
  for name in llama_w.tensor_names() {
    let t = llama_w.require(name)
    let raw = t.bytes() catch { err => abort("\{err}") }
    let shape = if t.ndim() == 2 { [t.dim(1), t.dim(0)] } else { t.ne() }
    pairs.push((map_hf(name), { dtype: @moonsft.F32, shape, data: raw[:], }))
  }
  let sft_bytes = @moonsft.serialize(pairs)
  assert_decode_parity(
    fn() raise { @weights.load_safetensors(sft_bytes[:], llama_cfg) },
    [1, 9, 10],
  )
}
