///|
fn canonical_hf_name(name : String) -> String {
  match name {
    "model.embed_tokens.weight" => "token_embd.weight"
    "model.norm.weight" => "output_norm.weight"
    "lm_head.weight" => "output.weight"
    _ =>
      if name.has_prefix("model.layers.") {
        let rest = name[13:].to_owned()
        match rest.find(".") {
          Some(dot) => {
            let idx = rest[:dot].to_owned()
            let sub = rest[dot + 1:].to_owned()
            let mapped = match sub {
              "input_layernorm.weight" => "attn_norm.weight"
              "post_attention_layernorm.weight" => "ffn_norm.weight"
              "self_attn.q_proj.weight" => "attn_q.weight"
              "self_attn.q_proj.bias" => "attn_q.bias"
              "self_attn.k_proj.weight" => "attn_k.weight"
              "self_attn.k_proj.bias" => "attn_k.bias"
              "self_attn.v_proj.weight" => "attn_v.weight"
              "self_attn.v_proj.bias" => "attn_v.bias"
              "self_attn.o_proj.weight" => "attn_output.weight"
              "self_attn.q_norm.weight" => "attn_q_norm.weight"
              "self_attn.k_norm.weight" => "attn_k_norm.weight"
              "mlp.gate_proj.weight" => "ffn_gate.weight"
              "mlp.up_proj.weight" => "ffn_up.weight"
              "mlp.down_proj.weight" => "ffn_down.weight"
              _ => sub
            }
            "blk.\{idx}.\{mapped}"
          }
          None => name
        }
      } else {
        name
      }
  }
}

///|
fn sft_to_ggml_dtype(dt : @moonsft.DType) -> @tensor.Dtype raise @spec.Refused {
  match dt {
    F32 => @tensor.F32
    F16 => @tensor.F16
    Bf16 => @tensor.BF16
    I32 => @tensor.I32
    _ => raise @spec.UnsupportedArch("unsupported safetensors dtype")
  }
}

///|
/// Load weights from a Safetensors buffer using an explicit model configuration.
/// Safetensors row-major `[rows, cols]` is mapped to ggml `[cols, rows]` for 2D matrices.
pub fn load_safetensors(
  data : BytesView,
  config : @spec.ModelConfig,
  vocab~ : Array[String] = [],
) -> Weights raise @spec.Refused {
  let sft = @moonsft.SafeTensors::deserialize(data) catch {
    err => raise @spec.InvalidConfig("safetensors parse failed: \{err}")
  }
  let tensors : Map[String, @tensor.Tensor] = Map([])
  for name, view in sft.tensors {
    let cname = canonical_hf_name(name)
    let dtype = sft_to_ggml_dtype(view.dtype)
    let ne : Array[Int32] = []
    if view.shape.length() == 2 {
      ne.push(view.shape[1])
      ne.push(view.shape[0])
    } else {
      for d in view.shape {
        ne.push(d)
      }
    }
    let tensor = @tensor.Tensor::of_bytes(
      dtype~,
      ne~,
      bytes=view.data.to_owned(),
      name=cname,
    ) catch {
      err =>
        raise @spec.ShapeMismatch("invalid safetensors tensor \{cname}: \{err}")
    }
    tensors[cname] = tensor
  }
  { config, tensors, vocab, chat_template: None, }
}
