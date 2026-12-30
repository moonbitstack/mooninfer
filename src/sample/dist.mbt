///|
/// Seeded sampler implementing `Sampler` with temperature, Top-K, Top-P, Min-P and repeat penalty.
pub struct StandardSampler {
  params : SamplingParams
  rng : @moonrand.StdRng
}

///|
fn seed_bytes(seed : UInt64) -> Bytes {
  let b = FixedArray::make(32, b'\x00')
  for i = 0; i < 8; i = i + 1 {
    b[i] = ((seed >> (i * 8)) & 0xFFUL).to_byte()
  }
  Bytes::from_array(b)
}

///|
/// Create a seeded sampler from `SamplingParams`.
pub fn StandardSampler::new(params : SamplingParams) -> StandardSampler {
  { params, rng: @moonrand.seeded(seed_bytes(params.seed)[:]), }
}

///|
/// Return the index of the largest logit or raise `InvalidRequest` for empty logits.
pub fn argmax(logits : ArrayView[Float]) -> Int32 raise @spec.Refused {
  if logits.length() == 0 {
    raise @spec.InvalidRequest("empty logits")
  }
  let mut best_i = 0
  let mut best_v = logits[0]
  for i = 1; i < logits.length(); i = i + 1 {
    if logits[i] > best_v {
      best_v = logits[i]
      best_i = i
    }
  }
  best_i
}

///|
/// Replace logits with temperature-scaled softmax probabilities in place.
pub fn softmax_inplace(logits : Array[Float], temperature : Float) -> Unit {
  if logits.length() == 0 {
    return
  }
  let inv_t = 1.0 / temperature.to_double()
  let mut max_v = logits[0].to_double() * inv_t
  for i = 1; i < logits.length(); i = i + 1 {
    let v = logits[i].to_double() * inv_t
    if v > max_v {
      max_v = v
    }
  }
  let mut sum = 0.0
  for i = 0; i < logits.length(); i = i + 1 {
    let e = @math.exp(logits[i].to_double() * inv_t - max_v)
    logits[i] = Float::from_double(e)
    sum = sum + e
  }
  if sum > 0.0 {
    for i = 0; i < logits.length(); i = i + 1 {
      logits[i] = Float::from_double(logits[i].to_double() / sum)
    }
  }
}

///|
/// Extract the top-`k` `(token_id, log_prob)` entries sorted descending by log-probability.
pub fn top_logprobs(
  logits : ArrayView[Float],
  k : Int32,
  temperature~ : Float = 1.0,
) -> Array[(Int32, Double)] {
  if logits.length() == 0 || k <= 0 {
    return []
  }
  let probs : Array[Float] = logits.to_owned()
  softmax_inplace(probs, if temperature <= 0.0 { 1.0 } else { temperature })
  let pairs : Array[(Int32, Double)] = []
  for i = 0; i < probs.length(); i = i + 1 {
    let p = probs[i].to_double()
    let lp = if p > 0.0 { @math.ln(p) } else { -1.0e30 }
    pairs.push((i, lp))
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
  let n = if k < pairs.length() { k } else { pairs.length() }
  pairs[:n].to_owned()
}

///|
pub impl @spec.Sampler for StandardSampler with fn sample(self, logits, history) {
  if logits.length() == 0 {
    raise @spec.InvalidRequest("cannot sample from empty logits")
  }
  apply_repeat_penalty(logits, history, self.params.repeat_penalty)
  if self.params.temperature <= 0.0 {
    return argmax(logits[:])
  }
  let probs = logits.copy()
  softmax_inplace(probs, self.params.temperature)

  let cands : Array[(Int32, Float)] = []
  for i = 0; i < probs.length(); i = i + 1 {
    if probs[i] > 0.0 {
      cands.push((i, probs[i]))
    }
  }
  if cands.length() == 0 {
    return argmax(logits[:])
  }
  cands.sort_by(fn(a, b) {
    if a.1 > b.1 {
      -1
    } else if a.1 < b.1 {
      1
    } else {
      a.0 - b.0
    }
  })

  let k_limit = if self.params.top_k > 0 && self.params.top_k < cands.length() {
    self.params.top_k
  } else {
    cands.length()
  }
  let max_p = cands[0].1
  let min_p_cut = max_p * self.params.min_p

  let filtered : Array[(Int32, Float)] = []
  let mut cum : Float = 0.0
  for i = 0; i < k_limit; i = i + 1 {
    let (id, p) = cands[i]
    if p < min_p_cut && filtered.length() > 0 {
      break
    }
    filtered.push((id, p))
    cum = cum + p
    if self.params.top_p < 1.0 && cum >= self.params.top_p {
      break
    }
  }

  let mut total = 0.0
  for item in filtered {
    total = total + item.1.to_double()
  }
  let r = @moonrand.random(self.rng) * total
  let mut acc = 0.0
  for item in filtered {
    acc = acc + item.1.to_double()
    if r <= acc {
      return item.0
    }
  }
  filtered[filtered.length() - 1].0
}
