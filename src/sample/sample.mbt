///|
/// Sampling controls: temperature, Top-K, Top-P, Min-P, repeat penalty and PRNG seed.
pub(all) struct SamplingParams {
  temperature : Float
  top_k : Int32
  top_p : Float
  min_p : Float
  repeat_penalty : Float
  seed : UInt64
}

///|
/// Construct sampling parameters with library defaults (temperature 0, Top-K 40, Top-P 0.95).
pub fn SamplingParams::new(
  temperature~ : Float = 0.0,
  top_k~ : Int32 = 40,
  top_p~ : Float = 0.95,
  min_p~ : Float = 0.0,
  repeat_penalty~ : Float = 1.0,
  seed~ : UInt64 = 42UL,
) -> SamplingParams {
  { temperature, top_k, top_p, min_p, repeat_penalty, seed, }
}

///|
/// Return parameters for deterministic greedy argmax decoding.
pub fn SamplingParams::greedy() -> SamplingParams {
  SamplingParams::new(temperature=0.0, top_k=1, top_p=1.0)
}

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

  // Top-k truncation
  let k_limit = if self.params.top_k > 0 && self.params.top_k < cands.length() {
    self.params.top_k
  } else {
    cands.length()
  }

  // Min-p threshold relative to top probability
  let max_p = cands[0].1
  let min_p_cut = max_p * self.params.min_p

  // Top-p nucleus truncation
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

///|
/// Composable chain of `&@spec.LogitsProcessor` instances.
pub struct ProcessorChain {
  processors : Array[&@spec.LogitsProcessor]
}

///|
/// Create a processor chain from an initial list of `LogitsProcessor` references.
pub fn ProcessorChain::new(
  processors : Array[&@spec.LogitsProcessor],
) -> ProcessorChain {
  { processors, }
}

///|
/// Append a processor to the chain.
pub fn ProcessorChain::push(
  self : ProcessorChain,
  processor : &@spec.LogitsProcessor,
) -> Unit {
  self.processors.push(processor)
}

///|
pub impl @spec.LogitsProcessor for ProcessorChain with fn process(
  self,
  logits,
  history,
) {
  for p in self.processors {
    @spec.LogitsProcessor::process(p, logits, history)
  }
}

///|
/// Prefix-preserving CFG grammar processor backed by `moonpsec` incremental `Feeder`.
pub struct GrammarProcessor {
  parser : @moonpsec.Parser[Unit]
  vocab : Array[String]
  mut prefix : String
  mut complete : Bool
}

///|
/// Create a grammar mask processor from a moonpsec parser and vocabulary pieces.
pub fn GrammarProcessor::new(
  parser : @moonpsec.Parser[Unit],
  vocab : Array[String],
) -> GrammarProcessor {
  { parser, vocab, prefix: "", complete: false, }
}

///|
/// Return the generated prefix currently accepted by the parser.
pub fn GrammarProcessor::prefix(self : GrammarProcessor) -> String {
  self.prefix
}

///|
fn prefix_valid(parser : @moonpsec.Parser[Unit], text : String) -> (Bool, Bool) {
  let feeder = @moonpsec.feeder(parser)
  match feeder.feed(text[:]) {
    Ready(_, rest) => (rest.length() == 0, rest.length() == 0)
    Needs(_) => {
      let done = match feeder.finish() {
        Ok(_) => true
        Err(_) => false
      }
      (true, done)
    }
    Failed(_) => (false, false)
  }
}

///|
pub impl @spec.GrammarMask for GrammarProcessor with fn mask_logits(
  self,
  logits,
  _history,
) {
  let n = if logits.length() < self.vocab.length() {
    logits.length()
  } else {
    self.vocab.length()
  }
  let mut any_valid = false
  let allowed = Array::make(n, false)
  for tid = 0; tid < n; tid = tid + 1 {
    let cand = self.prefix + self.vocab[tid]
    let (ok, _) = prefix_valid(self.parser, cand)
    allowed[tid] = ok
    if ok {
      any_valid = true
    }
  }
  if !any_valid {
    raise @spec.GrammarRejected(
      "no vocabulary token extends grammar prefix: \{self.prefix}",
    )
  }
  for tid = 0; tid < n; tid = tid + 1 {
    if !allowed[tid] {
      logits[tid] = -1.0e30
    }
  }
}

///|
pub impl @spec.GrammarMask for GrammarProcessor with fn advance(
  self,
  _token_id,
  piece,
) {
  let next = self.prefix + piece.to_owned()
  let (ok, done) = prefix_valid(self.parser, next)
  if !ok {
    raise @spec.GrammarRejected("token piece rejected by grammar: \{piece}")
  }
  self.prefix = next
  self.complete = done
}

///|
pub impl @spec.GrammarMask for GrammarProcessor with fn is_complete(self) {
  self.complete
}

///|
pub impl @spec.LogitsProcessor for GrammarProcessor with fn process(
  self,
  logits,
  history,
) {
  @spec.GrammarMask::mask_logits(self, logits, history)
}

///|
/// Build a `moonpsec` JSON prefix grammar parser for incremental JSON structural validation.
pub fn json_grammar_parser() -> @moonpsec.Parser[Unit] {
  let ws = @moonpsec.one_of(" \t\r\n"[:]).skip_many()
  let json_ref : Ref[@moonpsec.Parser[Unit]] = { val: @moonpsec.pure(()), }
  let j_lazy : @moonpsec.Parser[Unit] = @moonpsec.pure(()).and_then(fn(_) {
    json_ref.val
  })
  let str_char = @moonpsec.char('\\')
    .then(@moonpsec.any_char)
    .or(@moonpsec.none_of("\"\r\n"[:]))
  let j_str = @moonpsec.char('"')
    .then(str_char.skip_many())
    .then(@moonpsec.char('"'))
    .map(fn(_) { () })
  let j_num = @moonpsec.char('-')
    .optional()
    .then(@moonpsec.digit.skip_many1())
    .then(@moonpsec.char('.').then(@moonpsec.digit.skip_many1()).optional())
    .map(fn(_) { () })
  let j_bool = @moonpsec.string("true"[:])
    .or(@moonpsec.string("false"[:]))
    .map(fn(_) { () })
  let j_null = @moonpsec.string("null"[:]).map(fn(_) { () })
  let j_arr = @moonpsec.char('[')
    .then(ws)
    .then(j_lazy.sep_by(@moonpsec.char(',').then(ws)).map(fn(_) { () }))
    .then(ws)
    .then(@moonpsec.char(']'))
    .map(fn(_) { () })
  let j_kv = j_str.then(ws).then(@moonpsec.char(':')).then(ws).then(j_lazy)
  let j_obj = @moonpsec.char('{')
    .then(ws)
    .then(j_kv.sep_by(@moonpsec.char(',').then(ws)).map(fn(_) { () }))
    .then(ws)
    .then(@moonpsec.char('}'))
    .map(fn(_) { () })
  json_ref.val = ws
    .then(@moonpsec.choice([j_obj, j_arr, j_str, j_num, j_bool, j_null]))
    .then(ws)
  json_ref.val
}

///|
/// Constrained JSON Schema processor backed by `moonpsec` + `moonschema`.
pub struct JsonSchemaProcessor {
  schema : @moonschema.Schema
  grammar : GrammarProcessor
}

///|
/// Create a schema-constrained processor combining the JSON prefix grammar with `moonschema` validation.
pub fn JsonSchemaProcessor::new(
  schema : @moonschema.Schema,
  vocab : Array[String],
) -> JsonSchemaProcessor {
  { schema, grammar: GrammarProcessor::new(json_grammar_parser(), vocab), }
}

///|
/// Return the constrained JSON prefix generated so far.
pub fn JsonSchemaProcessor::prefix(self : JsonSchemaProcessor) -> String {
  self.grammar.prefix()
}

///|
pub impl @spec.GrammarMask for JsonSchemaProcessor with fn mask_logits(
  self,
  logits,
  _history,
) {
  let n = if logits.length() < self.grammar.vocab.length() {
    logits.length()
  } else {
    self.grammar.vocab.length()
  }
  let mut any_valid = false
  let allowed = Array::make(n, false)
  for tid = 0; tid < n; tid = tid + 1 {
    let cand = self.grammar.prefix + self.grammar.vocab[tid]
    let (ok, done) = prefix_valid(self.grammar.parser, cand)
    let schema_ok = if ok && done {
      let parsed : @json.Json? = Some(
        @moonjson.loads(cand[:], @moonjson.strict),
      ) catch {
        _ => None
      }
      match parsed {
        Some(doc) => self.schema.valid(doc)
        None => false
      }
    } else {
      ok
    }
    allowed[tid] = schema_ok
    if schema_ok {
      any_valid = true
    }
  }
  if !any_valid {
    raise @spec.GrammarRejected(
      "no token satisfies JSON Schema for prefix: \{self.grammar.prefix}",
    )
  }
  for tid = 0; tid < n; tid = tid + 1 {
    if !allowed[tid] {
      logits[tid] = -1.0e30
    }
  }
}

///|
pub impl @spec.GrammarMask for JsonSchemaProcessor with fn advance(
  self,
  token_id,
  piece,
) {
  @spec.GrammarMask::advance(self.grammar, token_id, piece)
  if @spec.GrammarMask::is_complete(self.grammar) {
    let parsed : @json.Json? = Some(
      @moonjson.loads(self.grammar.prefix[:], @moonjson.strict),
    ) catch {
      _ => None
    }
    match parsed {
      Some(doc) =>
        if !self.schema.valid(doc) {
          raise @spec.GrammarRejected("completed JSON failed schema validation")
        }
      None => raise @spec.GrammarRejected("completed prefix is not valid JSON")
    }
  }
}

///|
pub impl @spec.GrammarMask for JsonSchemaProcessor with fn is_complete(self) {
  if !@spec.GrammarMask::is_complete(self.grammar) {
    return false
  }
  let parsed : @json.Json? = Some(
    @moonjson.loads(self.grammar.prefix[:], @moonjson.strict),
  ) catch {
    _ => None
  }
  match parsed {
    Some(doc) => self.schema.valid(doc)
    None => false
  }
}

///|
pub impl @spec.LogitsProcessor for JsonSchemaProcessor with fn process(
  self,
  logits,
  history,
) {
  @spec.GrammarMask::mask_logits(self, logits, history)
}
