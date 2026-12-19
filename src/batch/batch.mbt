///|
/// Scheduling state for one queued or running sequence.
pub struct SeqEntry {
  seq_id : Int32
  prompt_tokens : Array[Int32]
  generated : Array[Int32]
  max_tokens : Int32
  eos_token : Int32
  mut prefill_done : Bool
  mut finished : Bool
  mut stop_reason : @spec.StopReason?
}

///|
/// Return a copy of the tokens generated so far.
pub fn SeqEntry::tokens(self : SeqEntry) -> Array[Int32] {
  self.generated.copy()
}

///|
/// Return whether the sequence has reached a stop condition.
pub fn SeqEntry::is_finished(self : SeqEntry) -> Bool {
  self.finished
}

///|
/// Return the stop reason once finished, or `None` while still running.
pub fn SeqEntry::stop_reason(self : SeqEntry) -> @spec.StopReason? {
  self.stop_reason
}

///|
/// Continuous batching scheduler interleaving prefill and decode steps within a token budget.
pub struct BatchScheduler {
  max_batch_tokens : Int32
  eos_token : Int32
  waiting : Array[SeqEntry]
  running : Array[SeqEntry]
  finished : Map[Int32, SeqEntry]
}

///|
/// Create a scheduler with a per-step token budget and EOS token id.
pub fn BatchScheduler::new(
  max_batch_tokens~ : Int32 = 256,
  eos_token~ : Int32 = 2,
) -> BatchScheduler raise @spec.Refused {
  if max_batch_tokens <= 0 {
    raise @spec.InvalidConfig("max_batch_tokens must be positive")
  }
  { max_batch_tokens, eos_token, waiting: [], running: [], finished: Map([]), }
}

///|
/// Queue a sequence with prompt tokens and a maximum generated length.
pub fn BatchScheduler::enqueue(
  self : BatchScheduler,
  seq_id~ : Int32,
  prompt_tokens~ : Array[Int32],
  max_tokens~ : Int32 = 64,
) -> Unit raise @spec.Refused {
  if prompt_tokens.length() == 0 {
    raise @spec.InvalidRequest("prompt_tokens must not be empty")
  }
  if max_tokens <= 0 {
    raise @spec.InvalidRequest("max_tokens must be positive")
  }
  self.waiting.push({
    seq_id,
    prompt_tokens: prompt_tokens.copy(),
    generated: [],
    max_tokens,
    eos_token: self.eos_token,
    prefill_done: false,
    finished: false,
    stop_reason: None,
  })
}

///|
/// Number of queued prompts not yet admitted.
pub fn BatchScheduler::waiting_count(self : BatchScheduler) -> Int32 {
  self.waiting.length()
}

///|
/// Number of running sequences being decoded.
pub fn BatchScheduler::active_count(self : BatchScheduler) -> Int32 {
  self.running.length()
}

///|
/// Number of completed sequences available through `result`.
pub fn BatchScheduler::finished_count(self : BatchScheduler) -> Int32 {
  self.finished.length()
}

///|
/// Return the finished entry for `seq_id`, if it has completed.
pub fn BatchScheduler::result(
  self : BatchScheduler,
  seq_id : Int32,
) -> SeqEntry? {
  self.finished.get(seq_id)
}

///|
/// Advance one continuous-batching iteration and return `(seq_id, token_id)` pairs emitted.
pub fn BatchScheduler::step(
  self : BatchScheduler,
  runner : &@spec.ModelRunner,
  kv : &@spec.KvCache,
  sampler : &@spec.Sampler,
  processors~ : Array[&@spec.LogitsProcessor] = [],
) -> Array[(Int32, Int32)] raise @spec.Refused {
  let emitted : Array[(Int32, Int32)] = []
  let mut budget = self.max_batch_tokens

  // 1. Decode active sequences (1 token each)
  let still_running : Array[SeqEntry] = []
  for entry in self.running {
    if budget <= 0 {
      still_running.push(entry)
      continue
    }
    let last_tok = entry.generated[entry.generated.length() - 1]
    let pos = entry.prompt_tokens.length() + entry.generated.length() - 1
    let logits = @spec.ModelRunner::forward(
      runner,
      entry.seq_id,
      [last_tok][:],
      pos,
      kv,
    )
    let hist : Array[Int32] = []
    for t in entry.prompt_tokens {
      hist.push(t)
    }
    for t in entry.generated {
      hist.push(t)
    }
    for p in processors {
      @spec.LogitsProcessor::process(p, logits, hist[:])
    }
    let next_tok = @spec.Sampler::sample(sampler, logits, hist[:])
    budget = budget - 1
    entry.generated.push(next_tok)
    emitted.push((entry.seq_id, next_tok))
    if next_tok == entry.eos_token {
      entry.finished = true
      entry.stop_reason = Some(@spec.Eos)
      @spec.KvCache::free_sequence(kv, entry.seq_id)
      self.finished[entry.seq_id] = entry
    } else if entry.generated.length() >= entry.max_tokens {
      entry.finished = true
      entry.stop_reason = Some(@spec.MaxTokens)
      @spec.KvCache::free_sequence(kv, entry.seq_id)
      self.finished[entry.seq_id] = entry
    } else {
      still_running.push(entry)
    }
  }
  self.running.clear()
  for e in still_running {
    self.running.push(e)
  }

  // 2. Admit waiting sequences for prefill if budget permits
  let remaining_wait : Array[SeqEntry] = []
  for entry in self.waiting {
    let plen = entry.prompt_tokens.length()
    if plen <= budget {
      let logits = @spec.ModelRunner::forward(
        runner,
        entry.seq_id,
        entry.prompt_tokens[:],
        0,
        kv,
      )
      for p in processors {
        @spec.LogitsProcessor::process(p, logits, entry.prompt_tokens[:])
      }
      let next_tok = @spec.Sampler::sample(
        sampler,
        logits,
        entry.prompt_tokens[:],
      )
      budget = budget - plen
      entry.prefill_done = true
      entry.generated.push(next_tok)
      emitted.push((entry.seq_id, next_tok))
      if next_tok == entry.eos_token {
        entry.finished = true
        entry.stop_reason = Some(@spec.Eos)
        @spec.KvCache::free_sequence(kv, entry.seq_id)
        self.finished[entry.seq_id] = entry
      } else if entry.generated.length() >= entry.max_tokens {
        entry.finished = true
        entry.stop_reason = Some(@spec.MaxTokens)
        @spec.KvCache::free_sequence(kv, entry.seq_id)
        self.finished[entry.seq_id] = entry
      } else {
        self.running.push(entry)
      }
    } else {
      remaining_wait.push(entry)
    }
  }
  self.waiting.clear()
  for w in remaining_wait {
    self.waiting.push(w)
  }
  emitted
}

///|
/// Exact Leviathan et al. speculative decoder with draft/target verification.
pub struct SpeculativeDecoder {
  gamma : Int32
  rng : @moonrand.StdRng
}

///|
fn spec_seed_bytes(seed : UInt64) -> Bytes {
  let b = FixedArray::make(32, b'\x00')
  for i = 0; i < 8; i = i + 1 {
    b[i] = ((seed >> (i * 8)) & 0xFFUL).to_byte()
  }
  Bytes::from_array(b)
}

///|
/// Create a speculative decoder with draft length `gamma` and a seeded PRNG.
pub fn SpeculativeDecoder::new(
  gamma~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> SpeculativeDecoder raise @spec.Refused {
  if gamma <= 0 {
    raise @spec.InvalidConfig("speculative gamma must be positive")
  }
  { gamma, rng: @moonrand.seeded(spec_seed_bytes(seed)[:]), }
}

///|
/// Run one speculative decoding step (up to `gamma + 1` accepted/bonus tokens).
/// Returns `(accepted_tokens, num_draft_accepted)`.
pub fn SpeculativeDecoder::step(
  self : SpeculativeDecoder,
  draft : &@spec.ModelRunner,
  draft_kv : &@spec.KvCache,
  target : &@spec.ModelRunner,
  target_kv : &@spec.KvCache,
  seq_id : Int32,
  last_token : Int32,
  start_pos : Int32,
  temperature~ : Float = 0.0,
) -> (Array[Int32], Int32) raise @spec.Refused {
  let draft_tokens : Array[Int32] = []
  let draft_probs : Array[Array[Float]] = []
  let mut cur_tok = last_token

  for i = 0; i < self.gamma; i = i + 1 {
    let logits = @spec.ModelRunner::forward(
      draft,
      seq_id,
      [cur_tok][:],
      start_pos + i,
      draft_kv,
    )
    let tok = if temperature <= 0.0 {
      @sample.argmax(logits[:])
    } else {
      let probs = logits.copy()
      @sample.softmax_inplace(probs, temperature)
      draft_probs.push(probs.copy())
      let r = @moonrand.random(self.rng)
      let mut acc = 0.0
      let mut picked = probs.length() - 1
      for k = 0; k < probs.length(); k = k + 1 {
        acc = acc + probs[k].to_double()
        if r <= acc {
          picked = k
          break
        }
      }
      picked
    }
    if temperature <= 0.0 {
      let onehot = Array::make(logits.length(), Float::from_int(0))
      onehot[tok] = Float::from_int(1)
      draft_probs.push(onehot)
    }
    draft_tokens.push(tok)
    cur_tok = tok
  }

  let verify_in : Array[Int32] = [last_token]
  for dt in draft_tokens {
    verify_in.push(dt)
  }

  // Verify step-by-step against target logits so each position produces exact distribution
  let accepted : Array[Int32] = []
  let mut n_accept = 0
  for i = 0; i < self.gamma; i = i + 1 {
    let t_logits = @spec.ModelRunner::forward(
      target,
      seq_id,
      [verify_in[i]][:],
      start_pos + i,
      target_kv,
    )
    let dt = draft_tokens[i]
    if temperature <= 0.0 {
      let tt = @sample.argmax(t_logits[:])
      if tt == dt {
        accepted.push(dt)
        n_accept = n_accept + 1
      } else {
        accepted.push(tt)
        return (accepted, n_accept)
      }
    } else {
      let t_probs = t_logits.copy()
      @sample.softmax_inplace(t_probs, temperature)
      let p_t = t_probs[dt].to_double()
      let p_d = draft_probs[i][dt].to_double()
      let ratio = if p_d > 0.0 { p_t / p_d } else { 1.0 }
      let u = @moonrand.random(self.rng)
      if u <= ratio {
        accepted.push(dt)
        n_accept = n_accept + 1
      } else {
        // Residual distribution: max(0, p_target - p_draft)
        let res : Array[Double] = []
        let mut sum = 0.0
        for k = 0; k < t_probs.length(); k = k + 1 {
          let diff = t_probs[k].to_double() - draft_probs[i][k].to_double()
          let v = if diff > 0.0 { diff } else { 0.0 }
          res.push(v)
          sum = sum + v
        }
        let r = @moonrand.random(self.rng) * sum
        let mut acc = 0.0
        let mut picked = res.length() - 1
        for k = 0; k < res.length(); k = k + 1 {
          acc = acc + res[k]
          if r <= acc {
            picked = k
            break
          }
        }
        accepted.push(picked)
        return (accepted, n_accept)
      }
    }
  }

  // All gamma draft tokens accepted: sample 1 bonus token from target
  let bonus_logits = @spec.ModelRunner::forward(
    target,
    seq_id,
    [draft_tokens[self.gamma - 1]][:],
    start_pos + self.gamma,
    target_kv,
  )
  let bonus = if temperature <= 0.0 {
    @sample.argmax(bonus_logits[:])
  } else {
    let probs = bonus_logits.copy()
    @sample.softmax_inplace(probs, temperature)
    let r = @moonrand.random(self.rng)
    let mut acc = 0.0
    let mut picked = probs.length() - 1
    for k = 0; k < probs.length(); k = k + 1 {
      acc = acc + probs[k].to_double()
      if r <= acc {
        picked = k
        break
      }
    }
    picked
  }
  accepted.push(bonus)
  (accepted, n_accept)
}
