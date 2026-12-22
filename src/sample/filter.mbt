// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Advanced LLM logits processors and adaptive samplers: `MinP`, `TypicalP`,
// `XTC`, `DRY` repetition penalty, `CFG`, and `MirostatV2`.

///|
/// Masks tokens whose probability is below `min_p * max_prob`.
pub struct MinPProcessor {
  min_p : Float
}

///|
/// Creates a `MinPProcessor` with threshold `min_p` in `[0, 1]`.
pub fn MinPProcessor::new(min_p : Float) -> MinPProcessor {
  { min_p, }
}

///|
pub impl @spec.LogitsProcessor for MinPProcessor with fn process(
  self,
  logits,
  _history,
) {
  if logits.is_empty() || self.min_p <= 0.0F {
    return
  }
  let probs = logits.copy()
  softmax_inplace(probs, 1.0F)
  let mut max_p = probs[0]
  for p in probs {
    if p > max_p {
      max_p = p
    }
  }
  let thresh = max_p * self.min_p
  let neg_inf = -1.0e30F
  for i in 0..<logits.length() {
    if probs[i] < thresh {
      logits[i] = neg_inf
    }
  }
}

///|
/// Masks tokens whose entropy surprise deviates furthest from the distribution
/// entropy until cumulative kept mass reaches `p`.
pub struct TypicalPProcessor {
  p : Float
}

///|
/// Creates a `TypicalPProcessor` targeting mass `p` in `(0, 1]`.
pub fn TypicalPProcessor::new(p : Float) -> TypicalPProcessor {
  { p, }
}

///|
pub impl @spec.LogitsProcessor for TypicalPProcessor with fn process(
  self,
  logits,
  _history,
) {
  let n = logits.length()
  if n == 0 || self.p >= 1.0F {
    return
  }
  let probs = logits.copy()
  softmax_inplace(probs, 1.0F)
  let mut ent = 0.0
  for i in 0..<n {
    let pi = probs[i].to_double()
    if pi > 1.0e-12 {
      ent = ent - pi * @math.ln(pi)
    }
  }
  let scored : Array[(Int32, Double)] = Array::makei(n, fn(i) {
    let pi = probs[i].to_double()
    let info = if pi > 1.0e-12 { -@math.ln(pi) } else { 1.0e30 }
    (i, (info - ent).abs())
  })
  scored.sort_by(fn(a, b) { a.1.compare(b.1) })
  let mut cum = 0.0
  let keep = Array::make(n, false)
  let target = self.p.to_double()
  for idx, pair in scored {
    if idx == 0 || cum < target {
      keep[pair.0] = true
      cum = cum + probs[pair.0].to_double()
    }
  }
  for i in 0..<n {
    if !keep[i] {
      logits[i] = -1.0e30F
    }
  }
}

///|
/// Exclude-top-choices (`XTC`) processor removing high-probability tokens above
/// `threshold` while always retaining the lowest-probability survivor above it.
pub struct XtcProcessor {
  threshold : Float
}

///|
/// Creates an `XtcProcessor` with probability cutoff `threshold`.
pub fn XtcProcessor::new(threshold : Float) -> XtcProcessor {
  { threshold, }
}

///|
pub impl @spec.LogitsProcessor for XtcProcessor with fn process(
  self,
  logits,
  _history,
) {
  let n = logits.length()
  if n < 2 {
    return
  }
  let probs = logits.copy()
  softmax_inplace(probs, 1.0F)
  let above : Array[(Int32, Float)] = []
  for i in 0..<n {
    if probs[i] >= self.threshold {
      above.push((i, probs[i]))
    }
  }
  if above.length() < 2 {
    return
  }
  above.sort_by(fn(a, b) { a.1.compare(b.1) })
  // Keep the least probable token among candidates above threshold, mask the rest.
  for k in 1..<above.length() {
    logits[above[k].0] = -1.0e30F
  }
}

///|
/// DRY (Don't Repeat Yourself) penalty discouraging exact n-gram suffix repeats.
pub struct DryPenaltyProcessor {
  multiplier : Float
  allowed_len : Int32
}

///|
/// Creates a `DryPenaltyProcessor`.
pub fn DryPenaltyProcessor::new(
  multiplier~ : Float = 0.8F,
  allowed_len~ : Int32 = 2,
) -> DryPenaltyProcessor {
  { multiplier, allowed_len, }
}

///|
pub impl @spec.LogitsProcessor for DryPenaltyProcessor with fn process(
  self,
  logits,
  history,
) {
  let len = history.length()
  if len < self.allowed_len || self.multiplier <= 0.0F {
    return
  }
  let pat_start = len - self.allowed_len
  for pos in 0..<pat_start {
    let mut matched = true
    for j in 0..<self.allowed_len {
      if history[pos + j] != history[pat_start + j] {
        matched = false
        break
      }
    }
    if matched {
      let next_tok = history[pos + self.allowed_len]
      if next_tok >= 0 && next_tok < logits.length() {
        logits[next_tok] = logits[next_tok] - self.multiplier
      }
    }
  }
}

///|
/// Classifier-Free Guidance (`CFG`) mixer: `uncond + scale * (cond - uncond)`.
pub struct CfgMixer {
  scale : Float
}

///|
/// Creates a `CfgMixer` with guidance scale `scale`.
pub fn CfgMixer::new(scale~ : Float = 1.5F) -> CfgMixer {
  { scale, }
}

///|
/// Combines conditional and unconditional logit vectors.
pub fn CfgMixer::combine(
  self : CfgMixer,
  cond : Array[Float],
  uncond : Array[Float],
) -> Array[Float] {
  let s = self.scale.to_double()
  Array::makei(cond.length(), fn(i) {
    let c = cond[i].to_double()
    let u = uncond[i].to_double()
    Float::from_double(u + s * (c - u))
  })
}

///|
/// Mirostat v2 adaptive perplexity controller keeping token surprise near `tau`.
pub struct MirostatV2 {
  tau : Float
  eta : Float
  mut mu : Float
}

///|
/// Creates a `MirostatV2` sampler targeting surprise `tau` with step rate `eta`.
pub fn MirostatV2::new(tau~ : Float = 5.0F, eta~ : Float = 0.1F) -> MirostatV2 {
  { tau, eta, mu: 2.0F * tau, }
}

///|
/// Current adaptive threshold `mu`.
pub fn MirostatV2::mu(self : MirostatV2) -> Float {
  self.mu
}

///|
/// Selects a token whose surprise is within `mu` and updates `mu` from error.
pub fn MirostatV2::step(self : MirostatV2, logits : Array[Float]) -> Int32 {
  let probs = logits.copy()
  softmax_inplace(probs, 1.0F)
  let mut best_i = 0
  let mut best_p = probs[0]
  for i in 1..<probs.length() {
    if probs[i] > best_p {
      best_p = probs[i]
      best_i = i
    }
  }
  let p_safe = if best_p < 1.0e-12F { 1.0e-12F } else { best_p }
  let surprise = Float::from_double(-@math.ln(p_safe.to_double()))
  self.mu = self.mu - self.eta * (surprise - self.tau)
  best_i
}
