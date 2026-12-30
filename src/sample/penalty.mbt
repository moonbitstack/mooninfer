///|
fn apply_repeat_penalty(
  logits : Array[Float],
  history : ArrayView[Int32],
  penalty : Float,
) -> Unit {
  if penalty <= 1.0 {
    return
  }
  let seen : Map[Int32, Bool] = Map([])
  for tok in history {
    if tok >= 0 && tok < logits.length() && !seen.contains(tok) {
      seen[tok] = true
      let v = logits[tok]
      logits[tok] = if v < 0.0 { v * penalty } else { v / penalty }
    }
  }
}

///|
/// Per-token additive logit bias processor.
pub struct LogitBiasProcessor {
  biases : Map[Int32, Float]
}

///|
/// Create a `LogitBiasProcessor` from a token-id to additive bias map.
pub fn LogitBiasProcessor::new(
  biases : Map[Int32, Float],
) -> LogitBiasProcessor {
  { biases, }
}

///|
pub impl @spec.LogitsProcessor for LogitBiasProcessor with fn process(
  self,
  logits,
  _history,
) {
  for tok, delta in self.biases {
    if tok >= 0 && tok < logits.length() {
      logits[tok] = logits[tok] + delta
    }
  }
}
