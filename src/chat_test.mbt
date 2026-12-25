///|
test "render_jinja_chat and ChatTemplate::Custom render Jinja templates via moonpug" {
  let msgs = [
    @mooninfer.ChatMessage::new(role="system", content="Be brief."),
    @mooninfer.ChatMessage::new(role="user", content="Hi"),
  ]
  let tmpl = "{% for m in messages %}[{{ m.role }}]{{ m.content }}|{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"
  let rendered = @mooninfer.render_jinja_chat(
    tmpl,
    msgs[:],
    add_generation_prompt=true,
  )
  assert_eq(rendered, "[system]Be brief.|[user]Hi|[assistant]")
  let no_prompt = @mooninfer.render_jinja_chat(
    tmpl,
    msgs[:],
    add_generation_prompt=false,
  )
  assert_eq(no_prompt, "[system]Be brief.|[user]Hi|")
  let via_custom = @mooninfer.render_chat(
    msgs[:],
    template=@mooninfer.ChatTemplate::Custom(tmpl),
  )
  assert_eq(via_custom, "[system]Be brief.|[user]Hi|[assistant]")
  // Malformed Jinja syntax must raise InvalidRequest
  let mut failed = false
  let _ = @mooninfer.render_jinja_chat("{% for m in messages %}", msgs[:]) catch {
    @spec.InvalidRequest(_) => {
      failed = true
      ""
    }
    _ => ""
  }
  assert_true(failed)
}
