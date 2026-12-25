///|
pub using @spec {
  type Arch,
  type BackendKind,
  type ChatMessage,
  type ChatTemplate,
  type Exceeded,
  type GenerateRequest,
  type GenerateResult,
  type ModelConfig,
  type Refused,
  type RopeSpec,
  type StopReason,
  type TokenDelta,
  trait GrammarMask,
  trait KvCache,
  trait LogitsProcessor,
  trait ModelRunner,
  trait Sampler,
}

///|
pub using @weights {
  type LoraAdapter,
  type LoraPool,
  type Weights,
  build_synthetic_gguf,
  load_gguf,
  load_safetensors,
}

///|
pub using @kv {type HybridKv, type PagedKvCache, type RadixKv, type RingKvCache}

///|
pub using @sample {
  type CfgMixer,
  type DryPenaltyProcessor,
  type GrammarProcessor,
  type JsonSchemaProcessor,
  type MinPProcessor,
  type MirostatV2,
  type ProcessorChain,
  type SamplingParams,
  type StandardSampler,
  type TypicalPProcessor,
  type XtcProcessor,
  argmax,
  json_grammar_parser,
  softmax_inplace,
}

///|
pub using @model {
  trait ArchBuilder,
  type PoolingMode,
  type TransformerRunner,
  embed_pool,
  rerank_score,
}

///|
pub using @batch {
  trait DraftSource,
  type BatchScheduler,
  type ChunkedPrefill,
  type NgramDraft,
  type PrefillChunk,
  type SeqEntry,
  type SpeculativeDecoder,
}

///|
/// Stateful inference facade binding weights, a model runner, a KV cache and optional tokenizer.
pub struct Engine {
  weights : @weights.Weights
  runner : &@spec.ModelRunner
  kv : &@spec.KvCache
  tokenizer : @moontoken.Tokenizer?
  mut next_seq_id : Int32
}

///|
fn utf8_bytes(s : String) -> Bytes {
  let out : Array[Byte] = []
  for ch in s {
    let cp = ch.to_int()
    if cp < 0x80 {
      out.push(cp.to_byte())
    } else if cp < 0x800 {
      out.push((0xC0 | (cp >> 6)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else if cp < 0x10000 {
      out.push((0xE0 | (cp >> 12)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    } else {
      out.push((0xF0 | (cp >> 18)).to_byte())
      out.push((0x80 | ((cp >> 12) & 0x3F)).to_byte())
      out.push((0x80 | ((cp >> 6) & 0x3F)).to_byte())
      out.push((0x80 | (cp & 0x3F)).to_byte())
    }
  }
  Bytes::from_array(out)
}

///|
fn build_piece_tokenizer(vocab : Array[String]) -> @moontoken.Tokenizer? {
  if vocab.length() == 0 {
    return None
  }
  let entries : Array[@piece.Piece] = []
  for i = 0; i < vocab.length(); i = i + 1 {
    entries.push({
      text: utf8_bytes(vocab[i]),
      score: Float::from_int(-i),
      kind: @piece.Normal,
    })
  }
  let pieces = @piece.Pieces::new(items=entries) catch { _ => return None }
  Some(@moontoken.Tokenizer::piece_bpe(pieces~))
}

///|
/// Load a GGUF buffer, build a runner on `backend`, allocate a paged KV cache and construct an engine.
pub fn Engine::from_gguf(
  data : BytesView,
  backend~ : @spec.BackendKind = @spec.Cpu,
  block_size~ : Int32 = 16,
  num_blocks~ : Int32 = 64,
) -> Engine raise @spec.Refused {
  let weights = @weights.load_gguf(data)
  let cfg = weights.config()
  let runner = @model.TransformerRunner::from_kind(weights, backend)
  let kv = @kv.PagedKvCache::new(
    num_layers=cfg.num_layers,
    kv_dim=cfg.kv_dim(),
    block_size~,
    num_blocks~,
    max_seq_len=cfg.max_seq_len,
  )
  {
    weights,
    runner,
    kv,
    tokenizer: build_piece_tokenizer(weights.vocab()),
    next_seq_id: 1,
  }
}

///|
/// Load Safetensors with explicit configuration and vocabulary into an engine.
pub fn Engine::from_safetensors(
  data : BytesView,
  config : @spec.ModelConfig,
  backend~ : @spec.BackendKind = @spec.Cpu,
  vocab~ : Array[String] = [],
  block_size~ : Int32 = 16,
  num_blocks~ : Int32 = 64,
) -> Engine raise @spec.Refused {
  let weights = @weights.load_safetensors(data, config, vocab~)
  let runner = @model.TransformerRunner::from_kind(weights, backend)
  let kv = @kv.PagedKvCache::new(
    num_layers=config.num_layers,
    kv_dim=config.kv_dim(),
    block_size~,
    num_blocks~,
    max_seq_len=config.max_seq_len,
  )
  {
    weights,
    runner,
    kv,
    tokenizer: build_piece_tokenizer(vocab),
    next_seq_id: 1,
  }
}

///|
/// Assemble an engine from already-built weights, runner, KV cache and an optional tokenizer.
pub fn Engine::from_runner(
  weights : @weights.Weights,
  runner : &@spec.ModelRunner,
  kv : &@spec.KvCache,
  tokenizer? : @moontoken.Tokenizer,
) -> Engine {
  { weights, runner, kv, tokenizer, next_seq_id: 1, }
}

///|
/// Return the underlying model configuration.
pub fn Engine::config(self : Engine) -> @spec.ModelConfig {
  self.weights.config()
}

///|
/// Encode text into token ids using the piece tokenizer, optional BOS and vocabulary bounds.
pub fn Engine::encode(
  self : Engine,
  text : StringView,
  add_bos~ : Bool = true,
) -> Array[Int32] {
  let ids : Array[Int32] = []
  let cfg = self.weights.config()
  if add_bos && cfg.bos_token >= 0 && cfg.bos_token < cfg.vocab_size {
    ids.push(cfg.bos_token)
  }
  match self.tokenizer {
    Some(tok) => {
      let encoded = tok.encode(text) catch {
        _ => {
          for ch in text {
            ids.push(ch.to_int() % cfg.vocab_size)
          }
          return ids
        }
      }
      for id in encoded {
        ids.push(if id < cfg.vocab_size { id } else { id % cfg.vocab_size })
      }
    }
    None =>
      for ch in text {
        ids.push(ch.to_int() % cfg.vocab_size)
      }
  }
  ids
}

///|
/// Decode token ids into text using the vocabulary or tokenizer, falling back to bracket ids.
pub fn Engine::decode(self : Engine, tokens : ArrayView[Int32]) -> String {
  let vocab = self.weights.vocab()
  if vocab.length() > 0 {
    let buf = StringBuilder()
    for tid in tokens {
      if tid >= 0 && tid < vocab.length() {
        buf.write_string(vocab[tid])
      }
    }
    return buf.to_string()
  }
  match self.tokenizer {
    Some(tok) => tok.decode(tokens.to_owned()) catch { _ => "" }
    None => {
      let buf = StringBuilder()
      for tid in tokens {
        buf.write_string("[\{tid}]")
      }
      buf.to_string()
    }
  }
}

///|
/// Decode a single token id into its text piece.
pub fn Engine::decode_token(self : Engine, token_id : Int32) -> String {
  self.decode([token_id][:])
}

///|
fn ends_with_any(text : String, stops : Array[String]) -> Bool {
  for s in stops {
    if s.length() > 0 && text.has_suffix(s) {
      return true
    }
  }
  false
}

///|
/// Run autoregressive decoding over prompt tokens with sampling, processors, stop sequences and a token callback.
pub fn Engine::generate_tokens(
  self : Engine,
  prompt_tokens : ArrayView[Int32],
  max_tokens~ : Int32 = 64,
  sampling~ : @sample.SamplingParams = @sample.SamplingParams::greedy(),
  processors~ : Array[&@spec.LogitsProcessor] = [],
  stop_sequences~ : Array[String] = [],
  on_token~ : (@spec.TokenDelta) -> Unit = fn(_) { () },
) -> @spec.GenerateResult raise @spec.Refused {
  if prompt_tokens.length() == 0 {
    raise @spec.InvalidRequest("prompt_tokens must not be empty")
  }
  if max_tokens <= 0 {
    raise @spec.InvalidRequest("max_tokens must be positive")
  }
  let cfg = self.weights.config()
  let seq_id = self.next_seq_id
  self.next_seq_id = self.next_seq_id + 1
  let sampler = @sample.StandardSampler::new(sampling)
  let history : Array[Int32] = prompt_tokens.to_owned()
  let generated : Array[Int32] = []
  let text_buf = StringBuilder()
  let mut stop_reason = @spec.MaxTokens

  let mut logits = @spec.ModelRunner::forward(
    self.runner,
    seq_id,
    prompt_tokens,
    0,
    self.kv,
  )
  for step = 0; step < max_tokens; step = step + 1 {
    for p in processors {
      @spec.LogitsProcessor::process(p, logits, history[:])
    }
    let next_tok = @spec.Sampler::sample(sampler, logits, history[:])
    if next_tok == cfg.eos_token {
      stop_reason = @spec.Eos
      break
    }
    generated.push(next_tok)
    history.push(next_tok)
    let piece = self.decode_token(next_tok)
    text_buf.write_string(piece)
    on_token({ token_id: next_tok, text: piece, step, })
    if ends_with_any(text_buf.to_string(), stop_sequences) {
      stop_reason = @spec.StopSequence
      break
    }
    if step + 1 < max_tokens {
      let pos = prompt_tokens.length() + step
      if pos >= cfg.max_seq_len {
        stop_reason = @spec.MaxTokens
        break
      }
      logits = @spec.ModelRunner::forward(
        self.runner,
        seq_id,
        [next_tok][:],
        pos,
        self.kv,
      )
    }
  }
  @spec.KvCache::free_sequence(self.kv, seq_id)
  {
    text: text_buf.to_string(),
    tokens: generated,
    prompt_tokens: prompt_tokens.length(),
    generated_tokens: generated.length(),
    stop_reason,
  }
}

///|
/// Encode a `GenerateRequest` prompt and generate from it.
pub fn Engine::generate(
  self : Engine,
  request : @spec.GenerateRequest,
  sampling~ : @sample.SamplingParams = @sample.SamplingParams::greedy(),
  processors~ : Array[&@spec.LogitsProcessor] = [],
  on_token~ : (@spec.TokenDelta) -> Unit = fn(_) { () },
) -> @spec.GenerateResult raise @spec.Refused {
  let ids = self.encode(request.prompt[:], add_bos=request.add_bos)
  self.generate_tokens(
    ids[:],
    max_tokens=request.max_tokens,
    sampling~,
    processors~,
    stop_sequences=request.stop_sequences,
    on_token~,
  )
}

///|
fn chat_template_context(
  messages : ArrayView[@spec.ChatMessage],
  add_generation_prompt : Bool,
) -> Json {
  let items : Array[Json] = []
  for m in messages {
    items.push(
      Json::object({
        "role": Json::string(m.role),
        "content": Json::string(m.content),
      }),
    )
  }
  Json::object({
    "messages": Json::array(items),
    "add_generation_prompt": Json::boolean(add_generation_prompt),
  })
}

///|
/// Render a Jinja-subset chat template string via `moonpug` with `messages`
/// and `add_generation_prompt` bindings.
pub fn render_jinja_chat(
  tmpl : StringView,
  messages : ArrayView[@spec.ChatMessage],
  add_generation_prompt~ : Bool = true,
) -> String raise @spec.Refused {
  let ctx = chat_template_context(messages, add_generation_prompt)
  @moonpug.render(tmpl, ctx, format=@moonpug.text) catch {
    e => raise @spec.InvalidRequest("chat template render failed: \{e}")
  }
}

///|
/// Render chat messages into a prompt string using ChatML, Llama3, plain or
/// `moonpug` Jinja-subset custom template formatting.
pub fn render_chat(
  messages : ArrayView[@spec.ChatMessage],
  template~ : @spec.ChatTemplate = @spec.ChatMl,
) -> String {
  let buf = StringBuilder()
  match template {
    ChatMl => {
      for m in messages {
        buf.write_string("<|im_start|>\{m.role}\n\{m.content}<|im_end|>\n")
      }
      buf.write_string("<|im_start|>assistant\n")
    }
    Llama3 => {
      buf.write_string("<|begin_of_text|>")
      for m in messages {
        buf.write_string(
          "<|start_header_id|>\{m.role}<|end_header_id|>\n\n\{m.content}<|eot_id|>",
        )
      }
      buf.write_string("<|start_header_id|>assistant<|end_header_id|>\n\n")
    }
    Plain => {
      for m in messages {
        buf.write_string("\{m.role}: \{m.content}\n")
      }
      buf.write_string("assistant: ")
    }
    Custom(tmpl) =>
      if tmpl.contains("{{") || tmpl.contains("{%") {
        let ctx = chat_template_context(messages, true)
        return @moonpug.render(tmpl, ctx, format=@moonpug.text) catch {
          _ => {
            for m in messages {
              buf.write_string("\{m.role}: \{m.content}\n")
            }
            buf.write_string("assistant: ")
            buf.to_string()
          }
        }
      } else {
        for m in messages {
          buf.write_string("\{m.role}: \{m.content}\n")
        }
        buf.write_string("assistant: ")
      }
  }
  buf.to_string()
}

///|
/// Render chat messages with a template and generate the assistant reply.
pub fn Engine::chat(
  self : Engine,
  messages : ArrayView[@spec.ChatMessage],
  template~ : @spec.ChatTemplate = @spec.ChatMl,
  max_tokens~ : Int32 = 64,
  sampling~ : @sample.SamplingParams = @sample.SamplingParams::greedy(),
) -> @spec.GenerateResult raise @spec.Refused {
  let prompt = render_chat(messages, template~)
  self.generate(@spec.GenerateRequest::new(prompt~, max_tokens~), sampling~)
}
