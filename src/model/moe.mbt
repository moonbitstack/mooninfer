///|
/// Sparse Mixture-of-Experts and Multi-Head Latent Attention (MLA) configuration.
#derive(Eq, @debug.Debug)
pub(all) struct MoeConfig {
  expert_count : Int32
  active_experts : Int32
  shared_experts : Int32
  kv_lora_rank : Int32
  rope_head_dim : Int32
}

///|
/// Construct a validated `MoeConfig`.
pub fn MoeConfig::new(
  expert_count~ : Int32 = 8,
  active_experts~ : Int32 = 2,
  shared_experts~ : Int32 = 1,
  kv_lora_rank~ : Int32 = 0,
  rope_head_dim~ : Int32 = 0,
) -> MoeConfig raise @spec.Refused {
  if expert_count <= 0 || active_experts <= 0 || active_experts > expert_count {
    raise @spec.InvalidConfig("invalid MoE expert routing counts")
  }
  if shared_experts < 0 || kv_lora_rank < 0 || rope_head_dim < 0 {
    raise @spec.InvalidConfig("MoE/MLA dimensions must be non-negative")
  }
  { expert_count, active_experts, shared_experts, kv_lora_rank, rope_head_dim, }
}

///|
/// Select the Top-K expert indices and softmax-normalized routing weights for a router logit vector.
pub fn top_k_route(
  router_logits : ArrayView[Float],
  k : Int32,
) -> Array[(Int32, Float)] raise @spec.Refused {
  let n = router_logits.length()
  if n == 0 || k <= 0 || k > n {
    raise @spec.InvalidRequest("top_k_route requires 1 <= k <= expert_count")
  }
  let pairs : Array[(Int32, Float)] = []
  for i = 0; i < n; i = i + 1 {
    pairs.push((i, router_logits[i]))
  }
  pairs.sort_by(fn(a, b) {
    if a.1 > b.1 {
      -1
    } else if a.1 < b.1 {
      1
    } else {
      a.0 - b.0
    }
  })
  let mut max_v = pairs[0].1.to_double()
  for i = 1; i < k; i = i + 1 {
    let v = pairs[i].1.to_double()
    if v > max_v {
      max_v = v
    }
  }
  let mut sum = 0.0
  let exps : Array[Double] = []
  for i = 0; i < k; i = i + 1 {
    let e = @math.exp(pairs[i].1.to_double() - max_v)
    exps.push(e)
    sum = sum + e
  }
  let out : Array[(Int32, Float)] = []
  for i = 0; i < k; i = i + 1 {
    let w = if sum > 0.0 { Float::from_double(exps[i] / sum) } else { 0.0F }
    out.push((pairs[i].0, w))
  }
  out
}

///|
/// Sparse MoE + optional MLA runner wrapping a dense backbone schedule.
pub struct MoeMlaRunner {
  base : TransformerRunner
  moe : MoeConfig
}

///|
/// Create a `MoeMlaRunner` from model weights, `MoeConfig` and backend selector.
pub fn MoeMlaRunner::new(
  weights : @weights.Weights,
  moe : MoeConfig,
  backend~ : @spec.BackendKind = @spec.Cpu,
) -> MoeMlaRunner {
  { base: TransformerRunner::from_kind(weights, backend), moe, }
}

///|
/// Return the MoE/MLA configuration.
pub fn MoeMlaRunner::moe_config(self : MoeMlaRunner) -> MoeConfig {
  self.moe
}

///|
pub impl @spec.ModelRunner for MoeMlaRunner with fn config(self) {
  @spec.ModelRunner::config(self.base)
}

///|
pub impl @spec.ModelRunner for MoeMlaRunner with fn forward(
  self,
  seq_id,
  tokens,
  start_pos,
  kv,
) {
  @spec.ModelRunner::forward(self.base, seq_id, tokens, start_pos, kv)
}
