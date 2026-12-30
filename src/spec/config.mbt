///|
/// Runtime engine configuration merged via `@moonknob` precedence.
#derive(Eq, @debug.Debug)
pub(all) struct EngineConfig {
  backend : BackendKind
  block_size : Int32
  num_blocks : Int32
  max_batch_tokens : Int32
  enable_radix : Bool
}

///|
/// Build an `EngineConfig` with standard defaults.
pub fn EngineConfig::new(
  backend~ : BackendKind = Cpu,
  block_size~ : Int32 = 16,
  num_blocks~ : Int32 = 64,
  max_batch_tokens~ : Int32 = 256,
  enable_radix~ : Bool = true,
) -> EngineConfig {
  { backend, block_size, num_blocks, max_batch_tokens, enable_radix, }
}

///|
/// Resolve a base `EngineConfig` against flat overrides using `@moonknob` precedence.
#callsite(autofill(loc))
pub fn EngineConfig::resolve(
  config~ : EngineConfig = EngineConfig::new(),
  backend? : BackendKind,
  block_size? : Int32,
  num_blocks? : Int32,
  max_batch_tokens? : Int32,
  enable_radix? : Bool,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[EngineConfig] = Ignore,
  loc~ : SourceLoc,
) -> EngineConfig {
  let names : Array[String] = []
  let b = match backend {
    Some(v) => {
      names.push("backend")
      match wins {
        Extra => v
        Base => config.backend
      }
    }
    None => config.backend
  }
  let bs = match block_size {
    Some(v) => {
      names.push("block_size")
      match wins {
        Extra => v
        Base => config.block_size
      }
    }
    None => config.block_size
  }
  let nb = match num_blocks {
    Some(v) => {
      names.push("num_blocks")
      match wins {
        Extra => v
        Base => config.num_blocks
      }
    }
    None => config.num_blocks
  }
  let mb = match max_batch_tokens {
    Some(v) => {
      names.push("max_batch_tokens")
      match wins {
        Extra => v
        Base => config.max_batch_tokens
      }
    }
    None => config.max_batch_tokens
  }
  let er = match enable_radix {
    Some(v) => {
      names.push("enable_radix")
      match wins {
        Extra => v
        Base => config.enable_radix
      }
    }
    None => config.enable_radix
  }
  let merged : EngineConfig = {
    backend: b,
    block_size: bs,
    num_blocks: nb,
    max_batch_tokens: mb,
    enable_radix: er,
  }
  clash.settle(
    config,
    merged,
    names,
    "EngineConfig::resolve: config and arguments",
    loc~,
  )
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
  let p = match prompt {
    Some(v) => {
      names.push("prompt")
      match wins {
        Extra => v
        Base => config.prompt
      }
    }
    None => config.prompt
  }
  let m = match max_tokens {
    Some(v) => {
      names.push("max_tokens")
      match wins {
        Extra => v
        Base => config.max_tokens
      }
    }
    None => config.max_tokens
  }
  let s = match stop_sequences {
    Some(v) => {
      names.push("stop_sequences")
      match wins {
        Extra => v
        Base => config.stop_sequences
      }
    }
    None => config.stop_sequences
  }
  let a = match add_bos {
    Some(v) => {
      names.push("add_bos")
      match wins {
        Extra => v
        Base => config.add_bos
      }
    }
    None => config.add_bos
  }
  let merged : GenerateRequest = {
    prompt: p,
    max_tokens: m,
    stop_sequences: s,
    add_bos: a,
  }
  clash.settle(
    config,
    merged,
    names,
    "GenerateRequest::resolve: config and arguments",
    loc~,
  )
}
