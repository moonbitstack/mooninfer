///|
/// Errors caused by invalid configuration, missing weights, shape mismatch, unsupported architecture, backend failure, tokenization, grammar or request validation.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  InvalidConfig(String)
  MissingWeight(String)
  ShapeMismatch(String)
  UnsupportedArch(String)
  BackendFailed(String)
  TokenError(String)
  GrammarRejected(String)
  InvalidRequest(String)
}

///|
pub impl Show for Refused with fn output(self, logger) {
  match self {
    InvalidConfig(msg) => logger.write_string("InvalidConfig(\{msg})")
    MissingWeight(msg) => logger.write_string("MissingWeight(\{msg})")
    ShapeMismatch(msg) => logger.write_string("ShapeMismatch(\{msg})")
    UnsupportedArch(msg) => logger.write_string("UnsupportedArch(\{msg})")
    BackendFailed(msg) => logger.write_string("BackendFailed(\{msg})")
    TokenError(msg) => logger.write_string("TokenError(\{msg})")
    GrammarRejected(msg) => logger.write_string("GrammarRejected(\{msg})")
    InvalidRequest(msg) => logger.write_string("InvalidRequest(\{msg})")
  }
}

///|
/// Capacity limits exceeded: context length, paged KV capacity or batch token budget.
#derive(Eq, @debug.Debug)
pub(all) suberror Exceeded {
  ContextLength(limit~ : Int32, got~ : Int32)
  KvCapacity(limit~ : Int32, got~ : Int32)
  BatchBudget(limit~ : Int32, got~ : Int32)
}

///|
pub impl Show for Exceeded with fn output(self, logger) {
  match self {
    ContextLength(limit~, got~) =>
      logger.write_string("ContextLength(limit=\{limit}, got=\{got})")
    KvCapacity(limit~, got~) =>
      logger.write_string("KvCapacity(limit=\{limit}, got=\{got})")
    BatchBudget(limit~, got~) =>
      logger.write_string("BatchBudget(limit=\{limit}, got=\{got})")
  }
}

///|
/// Transformer architecture family understood by the runtime.
#derive(Eq, @debug.Debug)
pub(all) enum Arch {
  Llama
  Qwen2
  Qwen3
  Custom(String)
}

///|
/// Return the GGUF architecture prefix such as `llama`, `qwen2` or `qwen3`.
pub fn Arch::prefix(self : Arch) -> String {
  match self {
    Llama => "llama"
    Qwen2 => "qwen2"
    Qwen3 => "qwen3"
    Custom(name) => name
  }
}

///|
pub impl Show for Arch with fn output(self, logger) {
  logger.write_string(self.prefix())
}

///|
/// Rotary position embedding parameters.
#derive(Eq, @debug.Debug)
pub(all) struct RopeSpec {
  n_dims : Int32
  freq_base : Float
  freq_scale : Float
  neox : Bool
}

///|
/// Build a `RopeSpec` with `n_dims` rotated dimensions and optional frequency base, scale and NeoX pairing.
pub fn RopeSpec::new(
  n_dims~ : Int32,
  freq_base~ : Float = 10000.0,
  freq_scale~ : Float = 1.0,
  neox~ : Bool = false,
) -> RopeSpec {
  { n_dims, freq_base, freq_scale, neox, }
}

///|
/// Complete transformer hyperparameters needed to build weights, caches and forward graphs.
#derive(Eq, @debug.Debug)
pub(all) struct ModelConfig {
  arch : Arch
  vocab_size : Int32
  hidden_size : Int32
  intermediate_size : Int32
  num_layers : Int32
  num_heads : Int32
  num_kv_heads : Int32
  head_dim : Int32
  max_seq_len : Int32
  rms_norm_eps : Float
  tie_word_embeddings : Bool
  qkv_bias : Bool
  qk_norm : Bool
  bos_token : Int32
  eos_token : Int32
  rope : RopeSpec
}

///|
/// Validate dimensions and build a `ModelConfig`; rejects impossible shapes and odd RoPE widths.
pub fn ModelConfig::new(
  arch~ : Arch,
  vocab_size~ : Int32,
  hidden_size~ : Int32,
  intermediate_size~ : Int32,
  num_layers~ : Int32,
  num_heads~ : Int32,
  num_kv_heads~ : Int32 = num_heads,
  head_dim~ : Int32 = hidden_size / num_heads,
  max_seq_len~ : Int32 = 2048,
  rms_norm_eps~ : Float = 1.0e-5,
  tie_word_embeddings~ : Bool = false,
  qkv_bias~ : Bool = false,
  qk_norm~ : Bool = false,
  bos_token~ : Int32 = 1,
  eos_token~ : Int32 = 2,
  rope~ : RopeSpec = RopeSpec::new(n_dims=hidden_size / num_heads),
) -> ModelConfig raise Refused {
  if vocab_size <= 0 ||
    hidden_size <= 0 ||
    intermediate_size <= 0 ||
    num_layers <= 0 ||
    num_heads <= 0 ||
    num_kv_heads <= 0 ||
    head_dim <= 0 ||
    max_seq_len <= 0 {
    raise InvalidConfig("all model dimensions must be positive")
  }
  if num_heads % num_kv_heads != 0 {
    raise InvalidConfig("num_heads must be divisible by num_kv_heads")
  }
  if head_dim % 2 != 0 {
    raise InvalidConfig("head_dim must be even for RoPE")
  }
  {
    arch,
    vocab_size,
    hidden_size,
    intermediate_size,
    num_layers,
    num_heads,
    num_kv_heads,
    head_dim,
    max_seq_len,
    rms_norm_eps,
    tie_word_embeddings,
    qkv_bias,
    qk_norm,
    bos_token,
    eos_token,
    rope,
  }
}

///|
/// Width of one token key or value vector (`num_kv_heads * head_dim`).
pub fn ModelConfig::kv_dim(self : ModelConfig) -> Int32 {
  self.num_kv_heads * self.head_dim
}

///|
/// Width of the per-token query projection (`num_heads * head_dim`).
pub fn ModelConfig::q_dim(self : ModelConfig) -> Int32 {
  self.num_heads * self.head_dim
}

///|
/// Number of query heads sharing one KV head in grouped-query attention.
pub fn ModelConfig::kv_group_size(self : ModelConfig) -> Int32 {
  self.num_heads / self.num_kv_heads
}

///|
/// Execution backend selector passed to weight loading and `Engine::from_gguf`.
#derive(Eq, @debug.Debug)
pub(all) enum BackendKind {
  Cpu
  Wgpu
  Wnpu
  Auto
}

///|
/// Why generation ended.
#derive(Eq, @debug.Debug)
pub(all) enum StopReason {
  Eos
  MaxTokens
  StopSequence
  GrammarEnd
}

///|
/// Prompt and decoding request passed to `Engine::generate`.
#derive(Eq, @debug.Debug)
pub(all) struct GenerateRequest {
  prompt : String
  max_tokens : Int32
  stop_sequences : Array[String]
  add_bos : Bool
}

///|
/// Create a generation request with default maximum tokens, empty stop sequences and BOS enabled.
pub fn GenerateRequest::new(
  prompt~ : String,
  max_tokens~ : Int32 = 64,
  stop_sequences~ : Array[String] = [],
  add_bos~ : Bool = true,
) -> GenerateRequest {
  { prompt, max_tokens, stop_sequences, add_bos, }
}

///|
/// Resolve a base `GenerateRequest` against flat overrides using `@moonknob` precedence.
#callsite(autofill(loc))
pub fn GenerateRequest::resolve(
  config~ : GenerateRequest = GenerateRequest::new(prompt=""),
  prompt? : String,
  max_tokens? : Int32,
  stop_sequences? : Array[String],
  add_bos? : Bool,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[GenerateRequest] = Ignore,
  loc~ : SourceLoc,
) -> GenerateRequest {
  let names : Array[String] = []
  let pick_s = fn(name : String, base_v : String, over : String?) -> String {
    match over {
      Some(v) => {
        names.push(name)
        match wins {
          Extra => v
          Base => base_v
        }
      }
      None => base_v
    }
  }
  let pick_i = fn(name : String, base_v : Int32, over : Int32?) -> Int32 {
    match over {
      Some(v) => {
        names.push(name)
        match wins {
          Extra => v
          Base => base_v
        }
      }
      None => base_v
    }
  }
  let pick_b = fn(name : String, base_v : Bool, over : Bool?) -> Bool {
    match over {
      Some(v) => {
        names.push(name)
        match wins {
          Extra => v
          Base => base_v
        }
      }
      None => base_v
    }
  }
  let pick_arr = fn(
    name : String,
    base_v : Array[String],
    over : Array[String]?,
  ) -> Array[String] {
    match over {
      Some(v) => {
        names.push(name)
        match wins {
          Extra => v
          Base => base_v
        }
      }
      None => base_v
    }
  }
  let merged : GenerateRequest = {
    prompt: pick_s("prompt", config.prompt, prompt),
    max_tokens: pick_i("max_tokens", config.max_tokens, max_tokens),
    stop_sequences: pick_arr(
      "stop_sequences",
      config.stop_sequences,
      stop_sequences,
    ),
    add_bos: pick_b("add_bos", config.add_bos, add_bos),
  }
  clash.settle(
    config,
    merged,
    names,
    "GenerateRequest::resolve: config and arguments",
    loc~,
  )
}

///|
/// One streamed token emitted by a generation callback.
#derive(Eq, @debug.Debug)
pub(all) struct TokenDelta {
  token_id : Int32
  text : String
  step : Int32
}

///|
/// Completed generation output: decoded text, token ids, prompt length, generated count and stop reason.
#derive(Eq, @debug.Debug)
pub(all) struct GenerateResult {
  text : String
  tokens : Array[Int32]
  prompt_tokens : Int32
  generated_tokens : Int32
  stop_reason : StopReason
}

///|
/// A single chat turn with a role and content string.
#derive(Eq, @debug.Debug)
pub(all) struct ChatMessage {
  role : String
  content : String
}

///|
/// Create a chat message from a role and content.
pub fn ChatMessage::new(role~ : String, content~ : String) -> ChatMessage {
  { role, content, }
}

///|
/// Chat prompt formatting family: ChatML, Llama3, plain or a named custom template.
#derive(Eq, @debug.Debug)
pub(all) enum ChatTemplate {
  ChatMl
  Llama3
  Plain
  Custom(String)
}

///|
/// Open KV cache contract for paged, ring, or custom user-defined caches.
pub(open) trait KvCache {
  fn num_layers(Self) -> Int32
  fn max_seq_len(Self) -> Int32
  fn seq_len(Self, Int32) -> Int32
  fn append(Self, Int32, Int32, ArrayView[Float], ArrayView[Float]) -> Unit raise Refused
  fn read_k(Self, Int32, Int32, Int32) -> Array[Float] raise Refused
  fn read_v(Self, Int32, Int32, Int32) -> Array[Float] raise Refused
  fn free_sequence(Self, Int32) -> Unit
  fn clear(Self) -> Unit
}

///|
/// Open logits processor contract (repetition penalty, JSON schema, CFG masks, etc.).
pub(open) trait LogitsProcessor {
  fn process(Self, Array[Float], ArrayView[Int32]) -> Unit raise Refused
}

///|
/// Open incremental grammar mask contract for constrained decoding.
pub(open) trait GrammarMask {
  fn mask_logits(Self, Array[Float], ArrayView[Int32]) -> Unit raise Refused
  fn advance(Self, Int32, StringView) -> Unit raise Refused
  fn is_complete(Self) -> Bool
}

///|
/// Open token sampler contract.
pub(open) trait Sampler {
  fn sample(Self, Array[Float], ArrayView[Int32]) -> Int32 raise Refused
}

///|
/// Open forward model runner contract.
pub(open) trait ModelRunner {
  fn config(Self) -> ModelConfig
  fn forward(Self, Int32, ArrayView[Int32], Int32, &KvCache) -> Array[Float] raise Refused
}

///|
/// Extract an owned `Array[Float]` from a tensor, converting any tensor error into `ShapeMismatch`.
pub fn require_ggml_f32(t : @tensor.Tensor) -> Array[Float] raise Refused {
  t.to_f32() catch {
    err => raise ShapeMismatch("\{err}")
  }
}
