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
/// Resolve a base `SamplingParams` against flat overrides using `@moonknob` precedence.
#callsite(autofill(loc))
pub fn SamplingParams::resolve(
  config~ : SamplingParams = SamplingParams::new(),
  temperature? : Float,
  top_k? : Int32,
  top_p? : Float,
  min_p? : Float,
  repeat_penalty? : Float,
  seed? : UInt64,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[SamplingParams] = Ignore,
  loc~ : SourceLoc,
) -> SamplingParams {
  let names : Array[String] = []
  let pick_f = fn(name : String, base_v : Float, over : Float?) -> Float {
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
  let pick_u = fn(name : String, base_v : UInt64, over : UInt64?) -> UInt64 {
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
  let merged : SamplingParams = {
    temperature: pick_f("temperature", config.temperature, temperature),
    top_k: pick_i("top_k", config.top_k, top_k),
    top_p: pick_f("top_p", config.top_p, top_p),
    min_p: pick_f("min_p", config.min_p, min_p),
    repeat_penalty: pick_f(
      "repeat_penalty",
      config.repeat_penalty,
      repeat_penalty,
    ),
    seed: pick_u("seed", config.seed, seed),
  }
  clash.settle(
    config,
    merged,
    names,
    "SamplingParams::resolve: config and arguments",
    loc~,
  )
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
