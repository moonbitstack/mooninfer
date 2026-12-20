name = "moonbitstack/mooninfer"

version = "0.2.1"

readme = "README.md"

repository = "https://github.com/moonbitstack/mooninfer"

license = "Apache-2.0"

keywords = [
  "inference",
  "inference-engine",
  "llm",
  "kv-cache",
  "sampling",
  "speculative-decoding",
  "constrained-decoding",
  "transformer",
  "text-generation",
  "gguf",
  "safetensors",
  "llama",
  "qwen",
  "ai",
  "moonbit",
]

description = "Zero-training-dependency inference engine for MoonBit: GGUF/Safetensors weights, paged KV cache, constrained sampling, speculative decoding and multi-backend execution."

import {
  "moonbitstack/mooncli@0.1.0",
  "moonbitstack/moonggml@0.1.2",
  "moonbitstack/moongguf@0.1.4",
  "moonbitstack/moonpsec@0.3.1",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonschema@0.3.3",
  "moonbitstack/moonsft@0.1.0",
  "moonbitstack/moontoken@0.3.3",
  "moonbitstack/moonwgpu@0.1.5",
  "moonbitstack/moonwnpu@0.1.2",
  "moonbitstack/moonjson@0.5.4",
  "moonbitstack/moonknob@0.3.1",
}

source = "src"
