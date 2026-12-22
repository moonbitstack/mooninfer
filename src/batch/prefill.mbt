// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Chunked prefill cursor splitting long prompts into bounded token slices so
// prefill does not starve concurrent decode latency budgets.

///|
/// One bounded prompt slice `[start, end)` emitted by `ChunkedPrefill`.
pub(all) struct PrefillChunk {
  seq_id : Int32
  start : Int32
  end : Int32
  tokens : Array[Int32]
  is_final : Bool
}

///|
/// Stateful chunked-prefill cursor over a single prompt token sequence.
pub struct ChunkedPrefill {
  seq_id : Int32
  prompt : Array[Int32]
  chunk_size : Int32
  mut cursor : Int32
}

///|
/// Creates a chunked prefill cursor over `prompt` with slice cap `chunk_size`.
pub fn ChunkedPrefill::new(
  seq_id~ : Int32,
  prompt~ : Array[Int32],
  chunk_size~ : Int32 = 256,
) -> ChunkedPrefill raise @spec.Refused {
  if chunk_size <= 0 {
    raise @spec.InvalidConfig("chunk_size must be positive")
  }
  { seq_id, prompt: prompt.copy(), chunk_size, cursor: 0, }
}

///|
/// Returns the next slice capped at `min(chunk_size, budget)`, or `None` when
/// the entire prompt has been consumed.
pub fn ChunkedPrefill::next_chunk(
  self : ChunkedPrefill,
  budget~ : Int32,
) -> PrefillChunk? {
  let total = self.prompt.length()
  if self.cursor >= total || budget <= 0 {
    return None
  }
  let cap = if self.chunk_size < budget { self.chunk_size } else { budget }
  let next_end = if self.cursor + cap < total {
    self.cursor + cap
  } else {
    total
  }
  let slice : Array[Int32] = []
  for i in self.cursor..<next_end {
    slice.push(self.prompt[i])
  }
  let chunk : PrefillChunk = {
    seq_id: self.seq_id,
    start: self.cursor,
    end: next_end,
    tokens: slice,
    is_final: next_end >= total,
  }
  self.cursor = next_end
  Some(chunk)
}

///|
/// Number of prompt tokens already scheduled.
pub fn ChunkedPrefill::consumed(self : ChunkedPrefill) -> Int32 {
  self.cursor
}

///|
/// Number of prompt tokens remaining to schedule.
pub fn ChunkedPrefill::remaining(self : ChunkedPrefill) -> Int32 {
  self.prompt.length() - self.cursor
}

///|
/// Returns whether all prompt tokens have been yielded.
pub fn ChunkedPrefill::is_done(self : ChunkedPrefill) -> Bool {
  self.cursor >= self.prompt.length()
}
