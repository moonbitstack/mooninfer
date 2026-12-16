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
fn run_arch(
  name : String,
  cfg : @spec.ModelConfig,
  prompt : Array[Int32],
) -> Unit raise @spec.Refused {
  let gguf = @weights.build_synthetic_gguf(cfg, seed=42UL)
  let kinds : Array[(String, @spec.BackendKind)] = [
    ("cpu", @spec.Cpu),
    ("wgpu", @spec.Wgpu),
    ("wnpu", @spec.Wnpu),
  ]
  for item in kinds {
    let (bname, kind) = item
    let w = @weights.load_gguf(gguf[:])
    let runner = @model.TransformerRunner::from_kind(w, kind)
    let kv = @kv.PagedKvCache::new(
      num_layers=cfg.num_layers,
      kv_dim=cfg.num_kv_heads * cfg.head_dim,
    )
    let mut logits = @spec.ModelRunner::forward(runner, 1, prompt[:], 0, kv)
    let toks : Array[String] = []
    let mut top0 : Float = 0.0F
    for step = 0; step < 8; step = step + 1 {
      let (tok, val) = greedy_argmax(logits)
      if step == 0 {
        top0 = val
      }
      toks.push("\{tok}")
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
    let joined = toks.join(",")
    println("ARCH=\{name} BACKEND=\{bname} TOKENS=\{joined} TOP0=\{top0}")
  }
}

///|
fn main {
  try {
    run_arch(
      "llama",
      @spec.ModelConfig::new(
        arch=@spec.Llama,
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        max_seq_len=64,
      ),
      [1, 9, 10],
    )
    run_arch(
      "qwen2",
      @spec.ModelConfig::new(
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
      ),
      [1, 3, 5],
    )
    run_arch(
      "qwen3",
      @spec.ModelConfig::new(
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
      ),
      [1, 4, 7],
    )
  } catch {
    err => abort("tri-backend-e2e failed: \{err}")
  }
}
