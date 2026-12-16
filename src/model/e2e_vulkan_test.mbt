// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn assert_vk_8step(
  cfg : @spec.ModelConfig,
  prompt : Array[Int32],
  device : @moonwgpu.Device,
  adapter_name : String,
) -> Unit raise {
  let gguf = @weights.build_synthetic_gguf(cfg, seed=42UL)
  let r_cpu = @model.TransformerRunner::from_kind(
    @weights.load_gguf(gguf[:]),
    @spec.Cpu,
  )
  let r_kind = @model.TransformerRunner::from_kind(
    @weights.load_gguf(gguf[:]),
    @spec.Wgpu,
  )
  assert_eq(r_kind.backends[0].name(), "wgpu")
  let r_vk = @model.TransformerRunner::from_wgpu_device(
    @weights.load_gguf(gguf[:]),
    device,
    adapter_name~,
  )
  let kv_dim = cfg.num_kv_heads * cfg.head_dim
  let (t_cpu, l_cpu) = greedy_decode_8(
    r_cpu,
    @kv.PagedKvCache::new(num_layers=cfg.num_layers, kv_dim~),
    prompt,
  )
  let (t_kind, l_kind) = greedy_decode_8(
    r_kind,
    @kv.PagedKvCache::new(num_layers=cfg.num_layers, kv_dim~),
    prompt,
  )
  let (t_vk, l_vk) = greedy_decode_8(
    r_vk,
    @kv.PagedKvCache::new(num_layers=cfg.num_layers, kv_dim~),
    prompt,
  )
  assert_eq(t_kind, t_cpu)
  assert_eq(t_vk, t_cpu)
  for i = 0; i < l_cpu.length(); i = i + 1 {
    assert_close_f32(l_kind[i], l_cpu[i], 1.0e-4)
    assert_close_f32(l_vk[i], l_cpu[i], 1.0e-4)
  }
}

///|
test "live Vulkan lavapipe 8-step autoregressive parity: Llama, Qwen2, Qwen3" {
  let live = @env.get_env_var("MOONINFER_VULKAN_LIVE") is Some(_)
  let vk = @vulkan.open()
  if !vk.available() {
    if live {
      abort(
        "MOONINFER_VULKAN_LIVE is set but Vulkan is unavailable: " + vk.reason(),
      )
    }
    return
  }
  let adapter = @moonwgpu.Instance::new(backend=vk).request_adapter()
  let device = adapter.request_device()
  let aname = adapter.info().device

  assert_vk_8step(
    @spec.ModelConfig::new(
      arch=@spec.Llama,
      vocab_size=16,
      hidden_size=8,
      intermediate_size=16,
      num_layers=1,
      num_heads=2,
      num_kv_heads=1,
      head_dim=4,
      max_seq_len=64,
    ),
    [1, 9, 10],
    device,
    aname,
  )
  assert_vk_8step(
    @spec.ModelConfig::new(
      arch=@spec.Qwen2,
      vocab_size=16,
      hidden_size=8,
      intermediate_size=16,
      num_layers=1,
      num_heads=2,
      num_kv_heads=1,
      head_dim=4,
      max_seq_len=64,
      qkv_bias=true,
      rope=@spec.RopeSpec::new(n_dims=4, neox=true),
    ),
    [1, 3, 5],
    device,
    aname,
  )
  assert_vk_8step(
    @spec.ModelConfig::new(
      arch=@spec.Qwen3,
      vocab_size=16,
      hidden_size=8,
      intermediate_size=16,
      num_layers=1,
      num_heads=2,
      num_kv_heads=1,
      head_dim=4,
      max_seq_len=64,
      qk_norm=true,
      rope=@spec.RopeSpec::new(n_dims=4, neox=true),
    ),
    [1, 4, 7],
    device,
    aname,
  )
}
