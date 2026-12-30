///|
/// Incremental tool-call fragment emitted in Sans-I/O streaming frames.
#derive(Eq, @debug.Debug)
pub(all) struct ToolCallDelta {
  index : Int32
  id : String?
  name : String?
  arguments_delta : String
}

///|
/// Sans-I/O streaming completion frame compatible with OpenAI SSE and MCP sampling.
#derive(Eq, @debug.Debug)
pub(all) struct StreamChunk {
  token_id : Int32?
  content_delta : String
  reasoning_delta : String
  tool_call_deltas : Array[ToolCallDelta]
  finish_reason : StopReason?
  step : Int32
}

///|
/// Create an empty `StreamChunk` for the given step index.
pub fn StreamChunk::empty(step~ : Int32 = 0) -> StreamChunk {
  {
    token_id: None,
    content_delta: "",
    reasoning_delta: "",
    tool_call_deltas: [],
    finish_reason: None,
    step,
  }
}

///|
/// Stateful Sans-I/O frame splitter that separates `<think>...</think>` blocks
/// into `reasoning_delta` and ordinary text into `content_delta`.
pub struct StreamFramer {
  mut in_think : Bool
  mut pending : String
}

///|
/// Create a fresh `StreamFramer` in normal content mode.
pub fn StreamFramer::new() -> StreamFramer {
  { in_think: false, pending: "", }
}

///|
fn partial_suffix_len(text : String, tag : String) -> Int32 {
  let max_k = if text.length() < tag.length() - 1 {
    text.length()
  } else {
    tag.length() - 1
  }
  let mut k = max_k
  while k > 0 {
    let suffix = text[text.length() - k:].to_owned()
    if tag.has_prefix(suffix) {
      return k
    }
    k = k - 1
  }
  0
}

///|
/// Feed an incremental decoded text piece and emit zero or more typed `StreamChunk`s.
pub fn StreamFramer::push(
  self : StreamFramer,
  piece : String,
  token_id? : Int32,
  step~ : Int32 = 0,
) -> StreamChunk {
  let buf = self.pending + piece
  self.pending = ""
  let content = StringBuilder()
  let reasoning = StringBuilder()
  let open_tag = "<think>"
  let close_tag = "</think>"
  let mut cursor = 0
  while cursor < buf.length() {
    let rest = buf[cursor:].to_owned()
    let tag = if self.in_think { close_tag } else { open_tag }
    match rest.find(tag) {
      Some(pos) => {
        if pos > 0 {
          let seg = rest[:pos].to_owned()
          if self.in_think {
            reasoning.write_string(seg)
          } else {
            content.write_string(seg)
          }
        }
        self.in_think = !self.in_think
        cursor = cursor + pos + tag.length()
      }
      None => {
        let keep = partial_suffix_len(rest, tag)
        let emit_len = rest.length() - keep
        if emit_len > 0 {
          let seg = rest[:emit_len].to_owned()
          if self.in_think {
            reasoning.write_string(seg)
          } else {
            content.write_string(seg)
          }
        }
        if keep > 0 {
          self.pending = rest[emit_len:].to_owned()
        }
        cursor = buf.length()
      }
    }
  }
  {
    token_id,
    content_delta: content.to_string(),
    reasoning_delta: reasoning.to_string(),
    tool_call_deltas: [],
    finish_reason: None,
    step,
  }
}

///|
/// Flush any buffered partial tag text at end-of-stream.
pub fn StreamFramer::flush(
  self : StreamFramer,
  finish_reason? : StopReason,
  step~ : Int32 = 0,
) -> StreamChunk {
  let rem = self.pending
  self.pending = ""
  {
    token_id: None,
    content_delta: if self.in_think {
      ""
    } else {
      rem
    },
    reasoning_delta: if self.in_think {
      rem
    } else {
      ""
    },
    tool_call_deltas: [],
    finish_reason,
    step,
  }
}
