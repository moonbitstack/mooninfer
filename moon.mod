name = "moonbitstack/mooninfer"

version = "0.2.5"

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
  "moonbitstack/moonpug@0.5.1",
  "moonbitstack/mooncli@0.2.1",
  "moonbitstack/moonggml@0.1.6",
  "moonbitstack/moongguf@0.1.8",
  "moonbitstack/moonpsec@0.4.0",
  "moonbitstack/moonrand@0.3.1",
  "moonbitstack/moonschema@0.4.1",
  "moonbitstack/moonsft@0.1.5",
  "moonbitstack/moontoken@0.3.7",
  "moonbitstack/moonwgpu@0.3.1",
  "moonbitstack/moonwnpu@0.1.7",
  "moonbitstack/moonjson@0.6.1",
  "moonbitstack/moonknob@0.4.0",
}

source = "src"
