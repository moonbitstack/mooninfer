// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn default_wgpu_backend() -> &@backend.Backend {
  @cpu.Cpu::new()
}
