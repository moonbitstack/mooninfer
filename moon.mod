name = "moonbitstack/mooninfer"

version = "0.0.2"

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
  "moonbitstack/mooncli@0.0.1",
  "moonbitstack/moonggml@0.1.1",
  "moonbitstack/moongguf@0.1.3",
  "moonbitstack/moonpsec@0.1.0",
  "moonbitstack/moonrand@0.2.2",
  "moonbitstack/moonschema@0.3.2",
  "moonbitstack/moonsft@0.0.2",
  "moonbitstack/moontoken@0.3.2",
  "moonbitstack/moonwnpu@0.0.1",
  "moonbitstack/moonjson@0.5.3",
}

source = "src"
