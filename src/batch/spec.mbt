// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Speculative decoding draft abstraction (`DraftSource`) and zero-overhead
// prompt N-gram suffix matcher (`NgramDraft`).

///|
/// Open seam providing candidate draft tokens for speculative verification.
pub(open) trait DraftSource {
  fn propose(Self, context : Array[Int32], k : Int32) -> Array[Int32]
}

///|
/// Zero-model prompt-lookup draft source matching the longest trailing n-gram
/// of `context` inside prior context tokens and proposing the continuation.
pub struct NgramDraft {
  n : Int32
}

///|
/// Creates an `NgramDraft` matcher using suffix length `n` (clamped `>= 1`).
pub fn NgramDraft::new(n~ : Int32 = 3) -> NgramDraft {
  { n: if n < 1 { 1 } else { n }, }
}

///|
pub impl DraftSource for NgramDraft with fn propose(self, context, k) {
  let len = context.length()
  let n = self.n
  if k <= 0 || len <= n {
    return []
  }
  // Search backwards for the most recent occurrence of the trailing n-gram.
  let pat_start = len - n
  let mut pos = pat_start - 1
  while pos >= 0 {
    let mut matched = true
    for j in 0..<n {
      if context[pos + j] != context[pat_start + j] {
        matched = false
        break
      }
    }
    if matched {
      let out : Array[Int32] = []
      let src_start = pos + n
      let mut i = 0
      while i < k && src_start + i < len {
        out.push(context[src_start + i])
        i = i + 1
      }
      if !out.is_empty() {
        return out
      }
    }
    pos = pos - 1
  }
  []
}
