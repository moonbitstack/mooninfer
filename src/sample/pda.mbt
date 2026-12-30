///|
/// Pushdown automaton grammar compiler backed by `@moontoken/vocab.MaskCompiler`
/// for adaptive `UInt64` bitset token masking and stack-snapshot rollback.
pub struct PdaGrammarCompiler {
  compiler : @vocab.MaskCompiler
  vocab_size : Int32
  cached_masks : Map[Int32, @vocab.AdaptiveTokenMask]
}

///|
/// Create a `PdaGrammarCompiler` from a vocabulary token-bytes table.
pub fn PdaGrammarCompiler::new(
  entries : Array[(Int32, Bytes)],
  vocab_size~ : Int32,
) -> PdaGrammarCompiler {
  let trie = @vocab.VocabTrie::from_entries(entries, vocab_size~)
  {
    compiler: @vocab.MaskCompiler::new(trie),
    vocab_size,
    cached_masks: Map([]),
  }
}

///|
/// Compile an `AdaptiveTokenMask` for grammar `state` under byte transition `step`.
pub fn PdaGrammarCompiler::compile_state(
  self : PdaGrammarCompiler,
  state : Int32,
  step : (Int32, Byte) -> Int32?,
  dynamic_state? : (Int32) -> Bool,
) -> @vocab.AdaptiveTokenMask {
  let mask = self.compiler.compile_state(state, step, dynamic_state?)
  self.cached_masks[state] = mask
  mask
}

///|
/// Return the number of compiled adaptive grammar states cached.
pub fn PdaGrammarCompiler::cached_states(self : PdaGrammarCompiler) -> Int32 {
  self.compiler.cached_states()
}

///|
/// Compiled adaptive bitset grammar mask supporting branch `fork` and `rollback`
/// for beam search and tree speculative decoding.
pub struct CompiledGrammarMask {
  compiler : PdaGrammarCompiler
  step : (Int32, Byte) -> Int32?
  accept : (Int32) -> Bool
  mut state : Int32
  mut stack : Array[Int32]
}

///|
/// Create a `CompiledGrammarMask` starting at `start_state`.
pub fn CompiledGrammarMask::new(
  compiler : PdaGrammarCompiler,
  step : (Int32, Byte) -> Int32?,
  accept : (Int32) -> Bool,
  start_state~ : Int32 = 0,
) -> CompiledGrammarMask {
  { compiler, step, accept, state: start_state, stack: [], }
}

///|
/// Return the current automaton state id.
pub fn CompiledGrammarMask::state(self : CompiledGrammarMask) -> Int32 {
  self.state
}

///|
/// Return the current PDA stack depth.
pub fn CompiledGrammarMask::stack_depth(self : CompiledGrammarMask) -> Int32 {
  self.stack.length()
}

///|
/// Snapshot the current state and stack for later `rollback`.
pub fn CompiledGrammarMask::fork(
  self : CompiledGrammarMask,
) -> (Int32, Array[Int32]) {
  (self.state, self.stack.copy())
}

///|
/// Restore a previously snapshotted state and stack.
pub fn CompiledGrammarMask::rollback(
  self : CompiledGrammarMask,
  snapshot : (Int32, Array[Int32]),
) -> Unit {
  self.state = snapshot.0
  self.stack = snapshot.1.copy()
}

///|
/// Compute the allowed `TokenBitset` for the current state using the cached adaptive mask.
pub fn CompiledGrammarMask::allowed_bitset(
  self : CompiledGrammarMask,
) -> @vocab.TokenBitset {
  let mask = match self.compiler.cached_masks.get(self.state) {
    Some(m) => m
    None => self.compiler.compile_state(self.state, self.step)
  }
  mask.materialize(fn(_s) { true })
}

///|
pub impl @spec.GrammarMask for CompiledGrammarMask with fn mask_logits(
  self,
  logits,
  _history,
) {
  let bits = self.allowed_bitset()
  let n = if logits.length() < self.compiler.vocab_size {
    logits.length()
  } else {
    self.compiler.vocab_size
  }
  let mut any_valid = false
  for tid = 0; tid < n; tid = tid + 1 {
    if bits[tid] {
      any_valid = true
    } else {
      logits[tid] = -1.0e30
    }
  }
  if !any_valid {
    raise @spec.GrammarRejected("PDA mask rejected all vocabulary tokens")
  }
}

///|
pub impl @spec.GrammarMask for CompiledGrammarMask with fn advance(
  self,
  _token_id,
  piece,
) {
  let mut st = self.state
  for ch in piece {
    let b = ch.to_int().to_byte()
    match (self.step)(st, b) {
      Some(next) => st = next
      None =>
        raise @spec.GrammarRejected("PDA rejected piece byte at state \{st}")
    }
  }
  self.state = st
}

///|
pub impl @spec.GrammarMask for CompiledGrammarMask with fn is_complete(self) {
  (self.accept)(self.state) && self.stack.is_empty()
}

///|
pub impl @spec.LogitsProcessor for CompiledGrammarMask with fn process(
  self,
  logits,
  history,
) {
  @spec.GrammarMask::mask_logits(self, logits, history)
}
