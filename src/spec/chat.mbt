///|
fn chat_template_context(
  messages : ArrayView[ChatMessage],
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
/// Convert `ChatMessage` items to `@moontoken/chat.ChatMsg` values.
fn to_token_msgs(messages : ArrayView[ChatMessage]) -> Array[@chat.ChatMsg] {
  let out : Array[@chat.ChatMsg] = []
  for m in messages {
    out.push(@chat.ChatMsg::new(m.role, m.content))
  }
  out
}

///|
/// Render a Jinja-subset chat template string via `moonpug` with `messages`
/// and `add_generation_prompt` bindings.
pub fn render_jinja_chat(
  tmpl : StringView,
  messages : ArrayView[ChatMessage],
  add_generation_prompt~ : Bool = true,
) -> String raise Refused {
  let ctx = chat_template_context(messages, add_generation_prompt)
  @moonpug.render(tmpl, ctx, format=@moonpug.text) catch {
    e => raise InvalidRequest("chat template render failed: \{e}")
  }
}

///|
/// Render chat messages with an explicit `@moontoken/chat` options payload
/// supporting `enable_thinking` and tool definitions.
pub fn render_chat_with_options(
  tmpl : StringView,
  messages : ArrayView[ChatMessage],
  options~ : @chat.ChatOptions = @chat.default_options,
) -> String raise Refused {
  @chat.apply_chat_template(tmpl.to_owned(), to_token_msgs(messages), options~) catch {
    _ => raise InvalidRequest("chat template render failed")
  }
}

///|
/// Render chat messages into a prompt string using ChatML, Llama3, plain or
/// Jinja-subset custom template formatting.
pub fn render_chat(
  messages : ArrayView[ChatMessage],
  template~ : ChatTemplate = ChatMl,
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
