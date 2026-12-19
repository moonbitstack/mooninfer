///|
/// Model runner that builds and executes moonggml forward graphs on a backend schedule.
pub struct TransformerRunner {
  weights : @weights.Weights
  backends : Array[&@backend.Backend]
  sched : @sched.Sched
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
/// Create a runner from weights and backend references, defaulting to the CPU backend.
pub fn TransformerRunner::new(
  weights : @weights.Weights,
  backends~ : Array[&@backend.Backend] = [@cpu.Cpu::new()],
) -> TransformerRunner {
  { weights, backends, sched: make_sched(backends), }
}

///|
/// Create a runner using a provided `moonwgpu.Device` followed by a CPU fallback.
pub fn TransformerRunner::from_wgpu_device(
  weights : @weights.Weights,
  device : @moonwgpu.Device,
  adapter_name~ : String = "wgpu",
) -> TransformerRunner {
  let backends : Array[&@backend.Backend] = [
    @ggml_wgpu.Wgpu::new(device, adapter_name~),
    @cpu.Cpu::new(),
  ]
  { weights, backends, sched: make_sched(backends), }
}

///|
/// Create a runner configured from a `BackendKind` (CPU, Wgpu, Wnpu or Auto).
pub fn TransformerRunner::from_kind(
  weights : @weights.Weights,
  kind : @spec.BackendKind,
) -> TransformerRunner {
  let backends : Array[&@backend.Backend] = match kind {
    Cpu => [@cpu.Cpu::new()]
    Wnpu =>
      [
        @wnpu_backend.WnpuBackend::new(@moonwnpu.Context::reference()),
        @cpu.Cpu::new(),
      ]
    Wgpu => [default_wgpu_backend(), @cpu.Cpu::new()]
    Auto =>
      [
        default_wgpu_backend(),
        @wnpu_backend.WnpuBackend::new(@moonwnpu.Context::reference()),
        @cpu.Cpu::new(),
      ]
  }
  { weights, backends, sched: make_sched(backends), }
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
fn apply_qk_norm_and_rope(
  sched : @sched.Sched,
  x : @tensor.Tensor,
  n_heads : Int32,
  head_dim : Int32,
  n_tok : Int32,
  start_pos : Int32,
  eps : Float,
  qk_w : @tensor.Tensor?,
  rope_cfg : @graph.Rope,
) -> Array[Float] raise @spec.Refused {
  let raw = x.to_f32() catch { err => raise @spec.ShapeMismatch("\{err}") }
  let normed = match qk_w {
    Some(w) => {
      let x_heads = @tensor.Tensor::from_f32(
        ne=[head_dim, n_heads * n_tok],
        data=raw,
      ) catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
      let r = run_rmsnorm_scaled(sched, x_heads, w, eps, n_heads * n_tok)
      r.to_f32() catch {
        err => raise @spec.ShapeMismatch("\{err}")
      }
    }
    None => raw
  }
  let x4 = @tensor.Tensor::from_f32(
    ne=[head_dim, n_heads, n_tok, 1],
    data=normed,
  ) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let pos_arr : Array[Int32] = []
  for t = 0; t < n_tok; t = t + 1 {
    pos_arr.push(start_pos + t)
  }
  let pos_t = @tensor.Tensor::from_i32(ne=[n_tok], data=pos_arr) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let ctx = @graph.Ctx::new()
  let x_in = ctx.input(x4) catch { err => raise @spec.ShapeMismatch("\{err}") }
  let p_in = ctx.input(pos_t) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let roped = ctx.rope(x_in, p_in, rope=rope_cfg) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let out = ctx.output(roped)
  run_graph_read(sched, ctx.graph(), out)
}

///|
fn run_gqa_attention(
  sched : @sched.Sched,
  q_vals : Array[Float],
  k_full : Array[Float],
  v_full : Array[Float],
  cfg : @spec.ModelConfig,
  n_tok : Int32,
  start_pos : Int32,
  total_len : Int32,
) -> @tensor.Tensor raise @spec.Refused {
  let hd = cfg.head_dim
  let nh = cfg.num_heads
  let nkv = cfg.num_kv_heads
  let gs = cfg.kv_group_size()
  let scale = Float::from_double(1.0 / Double::sqrt(hd.to_double()))
  let q_dim = cfg.q_dim()
  let kv_dim = cfg.kv_dim()
  let out_flat = Array::make(q_dim * n_tok, Float::from_int(0))

  // Build causal mask: [total_len, n_tok] where key_pos > start_pos + q_t is -1e9
  let mask_vals = Array::make(total_len * n_tok, Float::from_int(0))
  for qt = 0; qt < n_tok; qt = qt + 1 {
    let q_abs = start_pos + qt
    for kp = 0; kp < total_len; kp = kp + 1 {
      if kp > q_abs {
        mask_vals[qt * total_len + kp] = Float::from_double(-1.0e9)
      }
    }
  }
  let mask_t = @tensor.Tensor::from_f32(ne=[total_len, n_tok], data=mask_vals) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }

  for h = 0; h < nh; h = h + 1 {
    let kvh = h / gs
    let q_h = Array::make(hd * n_tok, Float::from_int(0))
    for t = 0; t < n_tok; t = t + 1 {
      let src_off = (t * nh + h) * hd
      let dst_off = t * hd
      for d = 0; d < hd; d = d + 1 {
        q_h[dst_off + d] = q_vals[src_off + d]
      }
    }
    let k_h = Array::make(hd * total_len, Float::from_int(0))
    // v_h_t stores [total_len, hd] so mul_mat(v_h_t, probs) sums over total_len
    let v_h_t = Array::make(total_len * hd, Float::from_int(0))
    for p = 0; p < total_len; p = p + 1 {
      let src_off = p * kv_dim + kvh * hd
      for d = 0; d < hd; d = d + 1 {
        k_h[p * hd + d] = k_full[src_off + d]
        v_h_t[d * total_len + p] = v_full[src_off + d]
      }
    }

    let q_t = @tensor.Tensor::from_f32(ne=[hd, n_tok], data=q_h) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let k_t = @tensor.Tensor::from_f32(ne=[hd, total_len], data=k_h) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let v_t = @tensor.Tensor::from_f32(ne=[total_len, hd], data=v_h_t) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }

    let ctx = @graph.Ctx::new()
    let q_in = ctx.input(q_t) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let k_in = ctx.input(k_t) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let v_in = ctx.input(v_t) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let m_in = ctx.input(mask_t) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    // scores: [total_len, n_tok]
    let scores = ctx.mul_mat(k_in, q_in) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let probs = ctx.soft_max(scores, mask=m_in, scale~) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    // head_out: [hd, n_tok]
    let head_out = ctx.mul_mat(v_in, probs) catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }
    let out = ctx.output(head_out)
    let head_vals = run_graph_read(sched, ctx.graph(), out)
    for t = 0; t < n_tok; t = t + 1 {
      let dst_off = (t * nh + h) * hd
      let src_off = t * hd
      for d = 0; d < hd; d = d + 1 {
        out_flat[dst_off + d] = head_vals[src_off + d]
      }
    }
  }
  let _ = nkv
  @tensor.Tensor::from_f32(ne=[q_dim, n_tok], data=out_flat) catch {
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

///|
pub impl @spec.ModelRunner for TransformerRunner with fn config(self) {
  self.weights.config()
}

///|
pub impl @spec.ModelRunner for TransformerRunner with fn forward(
  self,
  seq_id,
  tokens,
  start_pos,
  kv,
) {
  let cfg = self.weights.config()
  let n_tok = tokens.length()
  if n_tok <= 0 {
    raise @spec.InvalidRequest("forward requires at least one token")
  }
  if start_pos + n_tok > cfg.max_seq_len {
    raise @spec.InvalidRequest("sequence exceeds max_seq_len")
  }
  let emb_w = self.weights.require("token_embd.weight")
  let ids_t = @tensor.Tensor::from_i32(ne=[n_tok], data=tokens.to_owned()) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let emb_ctx = @graph.Ctx::new()
  let emb_in = emb_ctx.input(emb_w) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let ids_in = emb_ctx.input(ids_t) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let x0_g = emb_ctx.get_rows(emb_in, ids_in) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let x0_out = emb_ctx.output(x0_g)
  let x0_vals = run_graph_read(self.sched, emb_ctx.graph(), x0_out)
  let mut x = @tensor.Tensor::from_f32(
    ne=[cfg.hidden_size, n_tok],
    data=x0_vals,
  ) catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }

  let rope_cfg = ggml_rope_cfg(cfg)
  let total_len = start_pos + n_tok

  for l = 0; l < cfg.num_layers; l = l + 1 {
    let attn_norm_w = self.weights.require("blk.\{l}.attn_norm.weight")
    let normed = run_rmsnorm_scaled(
      self.sched,
      x,
      attn_norm_w,
      cfg.rms_norm_eps,
      n_tok,
    )
    let wq = self.weights.require("blk.\{l}.attn_q.weight")
    let wk = self.weights.require("blk.\{l}.attn_k.weight")
    let wv = self.weights.require("blk.\{l}.attn_v.weight")
    let wo = self.weights.require("blk.\{l}.attn_output.weight")

    let bq = self.weights.get("blk.\{l}.attn_q.bias")
    let bk = self.weights.get("blk.\{l}.attn_k.bias")
    let bv = self.weights.get("blk.\{l}.attn_v.bias")

    let q_proj = run_linear(self.sched, wq, normed, bq, n_tok)
    let k_proj = run_linear(self.sched, wk, normed, bk, n_tok)
    let v_proj = run_linear(self.sched, wv, normed, bv, n_tok)

    let q_norm_w = if cfg.qk_norm {
      self.weights.get("blk.\{l}.attn_q_norm.weight")
    } else {
      None
    }
    let k_norm_w = if cfg.qk_norm {
      self.weights.get("blk.\{l}.attn_k_norm.weight")
    } else {
      None
    }

    let q_roped = apply_qk_norm_and_rope(
      self.sched,
      q_proj,
      cfg.num_heads,
      cfg.head_dim,
      n_tok,
      start_pos,
      cfg.rms_norm_eps,
      q_norm_w,
      rope_cfg,
    )
    let k_roped = apply_qk_norm_and_rope(
      self.sched,
      k_proj,
      cfg.num_kv_heads,
      cfg.head_dim,
      n_tok,
      start_pos,
      cfg.rms_norm_eps,
      k_norm_w,
      rope_cfg,
    )
    let v_vals = v_proj.to_f32() catch {
      err => raise @spec.ShapeMismatch("\{err}")
    }

    @spec.KvCache::append(kv, seq_id, l, k_roped[:], v_vals[:])
    let k_full = @spec.KvCache::read_k(kv, seq_id, l, total_len)
    let v_full = @spec.KvCache::read_v(kv, seq_id, l, total_len)

    let attn = run_gqa_attention(
      self.sched,
      q_roped,
      k_full,
      v_full,
      cfg,
      n_tok,
      start_pos,
      total_len,
    )
    let attn_out = run_linear(self.sched, wo, attn, None, n_tok)
    x = run_add(self.sched, x, attn_out)

    let ffn_norm_w = self.weights.require("blk.\{l}.ffn_norm.weight")
    let ffn_in = run_rmsnorm_scaled(
      self.sched,
      x,
      ffn_norm_w,
      cfg.rms_norm_eps,
      n_tok,
    )
    let w_gate = self.weights.require("blk.\{l}.ffn_gate.weight")
    let w_up = self.weights.require("blk.\{l}.ffn_up.weight")
    let w_down = self.weights.require("blk.\{l}.ffn_down.weight")
    let gate = run_linear(self.sched, w_gate, ffn_in, None, n_tok)
    let up = run_linear(self.sched, w_up, ffn_in, None, n_tok)
    let act = run_swiglu(self.sched, gate, up)
    let down = run_linear(self.sched, w_down, act, None, n_tok)
    x = run_add(self.sched, x, down)
  }

  let out_norm_w = self.weights.require("output_norm.weight")
  let final_x = run_rmsnorm_scaled(
    self.sched,
    x,
    out_norm_w,
    cfg.rms_norm_eps,
    n_tok,
  )
  let lm_head = match self.weights.get("output.weight") {
    Some(w) => w
    None => emb_w
  }
  let all_logits = run_linear(self.sched, lm_head, final_x, None, n_tok)
  let logits_flat = all_logits.to_f32() catch {
    err => raise @spec.ShapeMismatch("\{err}")
  }
  let v = cfg.vocab_size
  let off = (n_tok - 1) * v
  let last : Array[Float] = []
  for i = 0; i < v; i = i + 1 {
    last.push(logits_flat[off + i])
  }
  last
}
