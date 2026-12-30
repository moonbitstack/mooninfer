///|
/// OpenTelemetry `gen_ai.*` observer implementing `@spec.InferObserver` over `@moontel/meter`.
pub struct GenAiObserver {
  ttft : @meter.Histogram
  tpot : @meter.Histogram
  input_tokens : @meter.Counter
  output_tokens : @meter.Counter
  kv_hits : @meter.Counter
  kv_misses : @meter.Counter
}

///|
/// Build a `GenAiObserver` registered on `provider` with standard `gen_ai.*` metric names.
pub fn GenAiObserver::new(
  provider : @meter.MeterProvider,
  scope_name~ : String = "mooninfer",
) -> GenAiObserver raise @meter.Refused {
  let m = provider.meter(name=scope_name)
  let ttft = m.histogram(
    @semconv.gen_ai_server_time_to_first_token,
    description="Time to first generated token",
    unit="ms",
  )
  let tpot = m.histogram(
    @semconv.gen_ai_server_time_per_output_token,
    description="Time per output token",
    unit="ms",
  )
  let input_tokens = m.counter(
    @semconv.gen_ai_client_inference_operation_input_tokens,
    description="Prompt input tokens processed",
    unit="token",
  )
  let output_tokens = m.counter(
    @semconv.gen_ai_client_inference_operation_output_tokens,
    description="Generated output tokens emitted",
    unit="token",
  )
  let kv_hits = m.counter(
    @semconv.gen_ai_client_inference_usage_cache_read_input_tokens,
    description="KV prefix cache hit tokens",
    unit="token",
  )
  let kv_misses = m.counter(
    "gen_ai.server.kv_cache.miss_tokens",
    description="KV prefix cache miss tokens",
    unit="token",
  )
  { ttft, tpot, input_tokens, output_tokens, kv_hits, kv_misses, }
}

///|
fn model_attrs(model : String) -> @meter.Attributes {
  @meter.Attributes::new(entries=[
    (@semconv.gen_ai_request_model, @trace.Str(model)),
  ])
}

///|
pub impl @spec.InferObserver for GenAiObserver with fn on_ttft(
  self,
  model~,
  ms~,
) {
  self.ttft.record(ms, attributes=model_attrs(model))
}

///|
pub impl @spec.InferObserver for GenAiObserver with fn on_tpot(
  self,
  model~,
  ms~,
) {
  self.tpot.record(ms, attributes=model_attrs(model))
}

///|
pub impl @spec.InferObserver for GenAiObserver with fn on_tokens(
  self,
  model~,
  input_tokens~,
  output_tokens~,
) {
  let attrs = model_attrs(model)
  self.input_tokens.add(input_tokens.to_double(), attributes=attrs)
  self.output_tokens.add(output_tokens.to_double(), attributes=attrs)
}

///|
pub impl @spec.InferObserver for GenAiObserver with fn on_kv_hit(
  self,
  hit_tokens~,
  miss_tokens~,
) {
  if hit_tokens > 0L {
    self.kv_hits.add(hit_tokens.to_double())
  }
  if miss_tokens > 0L {
    self.kv_misses.add(miss_tokens.to_double())
  }
}
