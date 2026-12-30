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
        @moonjson.loads(cand[:], flavor=@moonjson.strict),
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
      @moonjson.loads(self.grammar.prefix[:], flavor=@moonjson.strict),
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
    @moonjson.loads(self.grammar.prefix[:], flavor=@moonjson.strict),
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

///|
/// Regex-constrained decoder processor powered by `@moonregex.Pattern`.
pub struct RegexProcessor {
  pattern : @moonregex.Pattern
  vocab : Array[String]
  mut prefix : String
  mut complete : Bool
}

///|
/// Create a `RegexProcessor` from a compiled `@moonregex.Pattern` and vocabulary pieces.
pub fn RegexProcessor::new(
  pattern : @moonregex.Pattern,
  vocab : Array[String],
) -> RegexProcessor {
  { pattern, vocab, prefix: "", complete: false, }
}

///|
fn regex_prefix_ok(pat : @moonregex.Pattern, s : String) -> (Bool, Bool) {
  let full = pat.full(s) catch { _ => None }
  match full {
    Some(_) => (true, true)
    None => {
      let pref = pat.prefix(s) catch { _ => None }
      match pref {
        Some(m) => {
          let end_pos = m.end(@moonregex.Whole) catch { _ => -1 }
          (m.partial() || end_pos == s.length(), false)
        }
        None => (false, false)
      }
    }
  }
}

///|
pub impl @spec.GrammarMask for RegexProcessor with fn mask_logits(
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
    let (ok, _) = regex_prefix_ok(self.pattern, self.prefix + self.vocab[tid])
    allowed[tid] = ok
    if ok {
      any_valid = true
    }
  }
  if !any_valid {
    raise @spec.GrammarRejected("no token matches regex prefix: \{self.prefix}")
  }
  for tid = 0; tid < n; tid = tid + 1 {
    if !allowed[tid] {
      logits[tid] = -1.0e30
    }
  }
}

///|
pub impl @spec.GrammarMask for RegexProcessor with fn advance(
  self,
  _token_id,
  piece,
) {
  let next = self.prefix + piece.to_owned()
  let (ok, done) = regex_prefix_ok(self.pattern, next)
  if !ok {
    raise @spec.GrammarRejected("token piece rejected by regex: \{piece}")
  }
  self.prefix = next
  self.complete = done
}

///|
pub impl @spec.GrammarMask for RegexProcessor with fn is_complete(self) {
  self.complete
}

///|
pub impl @spec.LogitsProcessor for RegexProcessor with fn process(
  self,
  logits,
  history,
) {
  @spec.GrammarMask::mask_logits(self, logits, history)
}
