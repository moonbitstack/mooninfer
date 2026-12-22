name = "moonbitstack/mooninfer"

version = "0.2.4"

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
  "lora",
  "transformer",
  "text-generation",
  "gguf",
  "safetensors",
  "llama",
  "qwen",
  "ai",
]

description = "Zero-training-dependency inference engine for MoonBit: GGUF/Safetensors weights, paged KV cache, constrained sampling, speculative decoding and multi-backend execution."

import {
  "moonbitstack/mooncli@0.1.2",
  "moonbitstack/moonggml@0.1.5",
  "moonbitstack/moongguf@0.1.7",
  "moonbitstack/moonpsec@0.3.1",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonschema@0.3.4",
  "moonbitstack/moonsft@0.1.4",
  "moonbitstack/moontoken@0.3.6",
  "moonbitstack/moonwgpu@0.1.7",
  "moonbitstack/moonwnpu@0.1.6",
  "moonbitstack/moonjson@0.5.5",
  "moonbitstack/moonknob@0.3.1",
}

source = "src"
