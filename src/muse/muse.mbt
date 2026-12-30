///|
/// In-process zero-HTTP adapter exposing a `mooninfer.Engine` as a `@moonmuse.Provider`.
pub struct LocalProvider {
  engine : @mooninfer.Engine
  model_id : String
}

///|
/// Wrap an existing `Engine` as a `@moonmuse.Provider` with the advertised `model_id`.
pub fn LocalProvider::new(
  engine : @mooninfer.Engine,
  model_id~ : String = "local",
) -> LocalProvider {
  { engine, model_id, }
}

///|
fn to_spec_messages(
  messages : Array[@moonmuse.Message],
) -> Array[@spec.ChatMessage] {
  let out : Array[@spec.ChatMessage] = []
  for m in messages {
    out.push(
      @spec.ChatMessage::new(role=m.role.code(), content=m.text_content()),
    )
  }
  out
}

///|
fn map_finish(reason : @spec.StopReason) -> @moonmuse.Finish {
  match reason {
    Eos => @moonmuse.Finish::Stop
    StopSequence => @moonmuse.Finish::Stop
    GrammarEnd => @moonmuse.Finish::Stop
    MaxTokens => @moonmuse.Finish::Length
  }
}

///|
pub impl @moonmuse.Provider for LocalProvider with fn chat(self, req) {
  let msgs = to_spec_messages(req.messages)
  let max_tokens = req.max_tokens.unwrap_or(64)
  let res = self.engine.chat(msgs[:], max_tokens~) catch {
    err => raise @moonmuse.LlmError::Decode("mooninfer chat failed: \{err}")
  }
  let usage = @moonmuse.Usage::new(res.prompt_tokens, res.generated_tokens)
  @moonmuse.Reply::new(
    @moonmuse.Message::assistant(res.text),
    finish=map_finish(res.stop_reason),
    usage~,
  )
}

///|
pub impl @moonmuse.Provider for LocalProvider with fn stream(self, req, emit) {
  let msgs = to_spec_messages(req.messages)
  let prompt = @spec.render_chat(msgs[:])
  let max_tokens = req.max_tokens.unwrap_or(64)
  let res = self.engine.generate(
    @spec.GenerateRequest::new(prompt~, max_tokens~),
    on_token=fn(d) { emit(@moonmuse.Delta::Text(d.text)) },
  ) catch {
    err => raise @moonmuse.LlmError::Stream("mooninfer stream failed: \{err}")
  }
  let usage = @moonmuse.Usage::new(res.prompt_tokens, res.generated_tokens)
  let reply = @moonmuse.Reply::new(
    @moonmuse.Message::assistant(res.text),
    finish=map_finish(res.stop_reason),
    usage~,
  )
  emit(@moonmuse.Delta::Done(reply))
  reply
}

///|
pub impl @moonmuse.Provider for LocalProvider with fn embed(
  _self,
  _model,
  _inputs,
) {
  raise @moonmuse.LlmError::Unsupported(
    "embedding model not attached to LocalProvider",
  )
}

///|
pub impl @moonmuse.Provider for LocalProvider with fn models(self) {
  let cfg = self.engine.config()
  [
    @moonmuse.ModelInfo::new(self.model_id, context=cfg.max_seq_len, capabilities=[
      @moonmuse.Capability::Chat,
      @moonmuse.Capability::Json,
    ]),
  ]
}
