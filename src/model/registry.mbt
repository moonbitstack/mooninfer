///|
/// Open registry mapping architecture names to user-extensible `ArchBuilder` implementations.
pub struct ArchRegistry {
  builders : Map[String, &ArchBuilder]
}

///|
/// Create an empty `ArchRegistry`.
pub fn ArchRegistry::new() -> ArchRegistry {
  { builders: Map([]), }
}

///|
/// Register a custom `ArchBuilder` under its `arch_name()`.
pub fn ArchRegistry::register(
  self : ArchRegistry,
  builder : &ArchBuilder,
) -> Unit {
  self.builders[ArchBuilder::arch_name(builder)] = builder
}

///|
/// Look up an `ArchBuilder` by architecture prefix.
pub fn ArchRegistry::get(self : ArchRegistry, name : String) -> &ArchBuilder? {
  self.builders.get(name)
}

///|
/// List all registered architecture names.
pub fn ArchRegistry::names(self : ArchRegistry) -> Array[String] {
  let out : Array[String] = []
  for k, _ in self.builders {
    out.push(k)
  }
  out
}

///|
/// Build a `ModelRunner` using the registered builder for `weights.config().arch`,
/// falling back to `TransformerRunner` for built-in dense architectures.
pub fn ArchRegistry::build(
  self : ArchRegistry,
  weights : @weights.Weights,
  backend~ : @spec.BackendKind = @spec.Cpu,
) -> &@spec.ModelRunner raise @spec.Refused {
  let prefix = weights.config().arch.prefix()
  match self.builders.get(prefix) {
    Some(b) => ArchBuilder::build(b, weights)
    None => TransformerRunner::from_kind(weights, backend)
  }
}

///|
fn make_sched(backends : Array[&@backend.Backend]) -> @sched.Sched {
  let effective : Array[&@backend.Backend] = if backends.length() == 0 {
    [@cpu.Cpu::new()]
  } else {
    backends
  }
  @sched.Sched::fresh(backends=effective) catch {
    err => abort("sched init failed: \{err}")
  }
}

///|
fn f32_from_bytes(bytes : Bytes) -> Array[Float] {
  let n = bytes.length() / 4
  let arr : FixedArray[Byte] = FixedArray::make(bytes.length(), b'\x00')
  for i = 0; i < bytes.length(); i = i + 1 {
    arr[i] = bytes[i]
  }
  let out : Array[Float] = []
  for i = 0; i < n; i = i + 1 {
    out.push(@tensor.read_f32_at(arr, i))
  }
  out
}

///|
fn run_graph_read(
  sched : @sched.Sched,
  graph : @graph.Graph,
  target : @tensor.Tensor,
) -> Array[Float] raise @spec.Refused {
  sched.compute(graph~) catch {
    err => raise @spec.BackendFailed("sched compute failed: \{err}")
  }
  let raw = sched.read_back(target) catch {
    err => raise @spec.BackendFailed("sched read_back failed: \{err}")
  }
  f32_from_bytes(raw)
}

///|
fn broadcast_1d_to_2d(
  w : @tensor.Tensor,
  n_tok : Int32,
) -> @tensor.Tensor raise @spec.Refused {
  if n_tok == 1 {
    return w.reshape_view(ne=[w.dim(0), 1]) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
  }
  let vals = w.to_f32() catch { err => raise @spec.ShapeMismatch("\{err}") }
  let d = vals.length()
  let out = Array::make(d * n_tok, Float::from_int(0))
  for t = 0; t < n_tok; t = t + 1 {
    for i = 0; i < d; i = i + 1 {
      out[t * d + i] = vals[i]
    }
  }
  @tensor.Tensor::from_f32(ne=[d, n_tok], data=out) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}

///|
fn ggml_rope_cfg(cfg : @spec.ModelConfig) -> @graph.Rope {
  {
    n_dims: cfg.rope.n_dims,
    mode: if cfg.rope.neox {
      @graph.NeoX
    } else {
      @graph.Norm
    },
    freq_base: cfg.rope.freq_base,
    freq_scale: cfg.rope.freq_scale,
    ext_factor: 0.0F,
    attn_factor: 1.0F,
    beta_fast: 0.0F,
    beta_slow: 0.0F,
    n_ctx_orig: cfg.max_seq_len,
  }
}

///|
fn run_rmsnorm_scaled(
  sched : @sched.Sched,
  x : @tensor.Tensor,
  w : @tensor.Tensor,
  eps : Float,
  n_tok : Int32,
) -> @tensor.Tensor raise @spec.Refused {
  let ctx = @graph.Ctx::new()
  let x_in = ctx.input(x) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let w_2d = broadcast_1d_to_2d(w, n_tok)
  let w_in = ctx.input(w_2d) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let normed = ctx.rms_norm(x_in, eps~) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let scaled = ctx.mul(normed, w_in) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let out = ctx.output(scaled)
  let vals = run_graph_read(sched, ctx.graph(), out)
  @tensor.Tensor::from_f32(ne=x.ne(), data=vals) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}

///|
fn run_linear(
  sched : @sched.Sched,
  w : @tensor.Tensor,
  x : @tensor.Tensor,
  bias : @tensor.Tensor?,
  n_tok : Int32,
) -> @tensor.Tensor raise @spec.Refused {
  let ctx = @graph.Ctx::new()
  let w_in = ctx.input(w) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let x_in = ctx.input(x) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let mut y = ctx.mul_mat(w_in, x_in) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  match bias {
    Some(b) => {
      let b_2d = broadcast_1d_to_2d(b, n_tok)
      let b_in = ctx.input(b_2d) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      y = ctx.add(y, b_in) catch { err => raise @spec.ShapeMismatch("\{err}") }
    }
    None => ()
  }
  let out = ctx.output(y)
  let vals = run_graph_read(sched, ctx.graph(), out)
  @tensor.Tensor::from_f32(ne=[w.dim(1), n_tok], data=vals) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}

///|
fn run_add(
  sched : @sched.Sched,
  a : @tensor.Tensor,
  b : @tensor.Tensor,
) -> @tensor.Tensor raise @spec.Refused {
  let ctx = @graph.Ctx::new()
  let a_in = ctx.input(a) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let b_in = ctx.input(b) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let sum = ctx.add(a_in, b_in) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let out = ctx.output(sum)
  let vals = run_graph_read(sched, ctx.graph(), out)
  @tensor.Tensor::from_f32(ne=a.ne(), data=vals) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}

///|
fn run_swiglu(
  sched : @sched.Sched,
  gate : @tensor.Tensor,
  up : @tensor.Tensor,
) -> @tensor.Tensor raise @spec.Refused {
  let ctx = @graph.Ctx::new()
  let g_in = ctx.input(gate) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let u_in = ctx.input(up) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let act = ctx.swiglu(g_in, u_in) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let out = ctx.output(act)
  let vals = run_graph_read(sched, ctx.graph(), out)
  @tensor.Tensor::from_f32(ne=gate.ne(), data=vals) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
}
