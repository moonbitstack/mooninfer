///|
test "mooninfer engine end-to-end generation and chat" {
  let vocab = [
    "<unk>", "<s>", "</s>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k",
    "l", "m",
  ]
  let cfg = @spec.ModelConfig::new(
    arch=@spec.Llama,
    vocab_size=16,
    hidden_size=8,
    intermediate_size=16,
    num_layers=1,
    num_heads=2,
    num_kv_heads=1,
    head_dim=4,
    max_seq_len=64,
  )
  let gguf = @weights.build_synthetic_gguf(cfg, vocab~)
  let engine = @mooninfer.Engine::from_gguf(gguf[:], backend=@spec.Cpu)
  let streamed : Array[Int32] = []
  let res = engine.generate_tokens([1, 9, 10][:], max_tokens=4, on_token=fn(d) {
    streamed.push(d.token_id)
  })
  assert_eq(res.tokens[0], 3) // matches NumPy argmax=3
  assert_eq(streamed.length(), res.generated_tokens)

  let chat_res = engine.chat(
    [@spec.ChatMessage::new(role="user", content="hi")][:],
    max_tokens=3,
  )
  assert_true(chat_res.generated_tokens > 0)
}
