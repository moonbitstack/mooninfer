name = "moonbitstack/mooninfer"

version = "0.3.1"

readme = "README.md"

repository = "https://github.com/moonbitstack/mooninfer"

license = "Apache-2.0"

keywords = [
  "inference",
  "inference-engine",
  "llm",
  "kv-cache",
  "paged-attention",
  "radix-cache",
  "sampling",
  "speculative-decoding",
  "constrained-decoding",
  "grammar-mask",
  "pda",
  "eagle",
  "medusa",
  "lora",
  "moe",
  "mla",
  "ssm",
  "mamba",
  "vlm",
  "multimodal",
  "transformer",
  "text-generation",
  "gguf",
  "safetensors",
  "llama",
  "qwen",
  "deepseek",
  "ai",
]

description = "Zero-training-dependency inference engine for MoonBit: GGUF/Safetensors weights, paged/radix KV cache, PDA constrained sampling, tree speculative decoding and multi-backend execution."

import {
  "moonbitstack/moonpug@0.7.0",
  "moonbitstack/mooncli@0.4.0",
  "moonbitstack/moonggml@0.2.0",
  "moonbitstack/moongguf@0.2.0",
  "moonbitstack/moonpsec@0.5.0",
  "moonbitstack/moonrand@0.5.0",
  "moonbitstack/moonschema@0.5.0",
  "moonbitstack/moonsft@0.2.0",
  "moonbitstack/moontoken@0.4.0",
  "moonbitstack/moonwgpu@0.4.0",
  "moonbitstack/moonwnpu@0.2.0",
  "moonbitstack/moonjson@0.8.0",
  "moonbitstack/moonknob@0.5.0",
  "moonbitstack/moononnx@0.2.0",
  "moonbitstack/moonward@0.5.0",
  "moonbitstack/moonregex@0.4.0",
  "moonbitstack/moonmuse@0.5.0",
  "moonbitstack/moontel@0.6.0",
}

source = "src"
