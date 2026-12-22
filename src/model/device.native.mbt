// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn default_wgpu_backend() -> &@backend.Backend {
  let vk = @vulkan.open()
  if vk.available() {
    let adapter = @moonwgpu.Instance::new(backend=vk).request_adapter()
    let dev = adapter.request_device() catch { _ => return @cpu.Cpu::new() }
    return @ggml_wgpu.Wgpu::new(dev, adapter_name=adapter.info().device)
  }
  @cpu.Cpu::new()
}
