///|
/// Hybrid State-Space Model (Mamba-2 / Jamba) layer configuration.
#derive(Eq, @debug.Debug)
pub(all) struct SsmConfig {
  state_size : Int32
  conv_kernel : Int32
  ssm_layers : Array[Int32]
}

///|
/// Construct a validated `SsmConfig`.
pub fn SsmConfig::new(
  state_size~ : Int32 = 16,
  conv_kernel~ : Int32 = 4,
  ssm_layers~ : Array[Int32] = [],
) -> SsmConfig raise @spec.Refused {
  if state_size <= 0 || conv_kernel <= 0 {
    raise @spec.InvalidConfig("SSM state_size and conv_kernel must be positive")
  }
  { state_size, conv_kernel, ssm_layers, }
}

///|
/// Return whether `layer_idx` executes an SSM recurrence block.
pub fn SsmConfig::is_ssm_layer(self : SsmConfig, layer_idx : Int32) -> Bool {
  for l in self.ssm_layers {
    if l == layer_idx {
      return true
    }
  }
  false
}

///|
/// Apply a single scalar-diagonal SSM recurrence step `h_t = a * h_{t-1} + b * x_t`.
pub fn ssm_step(
  state : Array[Float],
  decay : ArrayView[Float],
  input_b : ArrayView[Float],
  x : Float,
) -> Array[Float] raise @spec.Refused {
  let n = state.length()
  if decay.length() != n || input_b.length() != n {
    raise @spec.ShapeMismatch("ssm_step vector length mismatch")
  }
  Array::makei(n, fn(i) { state[i] * decay[i] + input_b[i] * x })
}

///|
/// Hybrid SSM + Attention runner maintaining recurrence config alongside a dense runner.
pub struct SsmHybridRunner {
  base : TransformerRunner
  ssm : SsmConfig
  states : Map[Int32, Array[Float]]
}

///|
/// Create an `SsmHybridRunner` from model weights, `SsmConfig` and backend selector.
pub fn SsmHybridRunner::new(
  weights : @weights.Weights,
  ssm : SsmConfig,
  backend~ : @spec.BackendKind = @spec.Cpu,
) -> SsmHybridRunner {
  {
    base: TransformerRunner::from_kind(weights, backend),
    ssm,
    states: Map([]),
  }
}

///|
/// Return the SSM configuration.
pub fn SsmHybridRunner::ssm_config(self : SsmHybridRunner) -> SsmConfig {
  self.ssm
}

///|
/// Snapshot the current SSM state for `seq_id` (for speculative rollback).
pub fn SsmHybridRunner::snapshot_state(
  self : SsmHybridRunner,
  seq_id : Int32,
) -> Array[Float] {
  match self.states.get(seq_id) {
    Some(s) => s.copy()
    None => Array::make(self.ssm.state_size, 0.0F)
  }
}

///|
/// Restore a previously snapshotted SSM state for `seq_id`.
pub fn SsmHybridRunner::restore_state(
  self : SsmHybridRunner,
  seq_id : Int32,
  state : Array[Float],
) -> Unit {
  self.states[seq_id] = state.copy()
}

///|
pub impl @spec.ModelRunner for SsmHybridRunner with fn config(self) {
  @spec.ModelRunner::config(self.base)
}

///|
pub impl @spec.ModelRunner for SsmHybridRunner with fn forward(
  self,
  seq_id,
  tokens,
  start_pos,
  kv,
) {
  @spec.ModelRunner::forward(self.base, seq_id, tokens, start_pos, kv)
}
