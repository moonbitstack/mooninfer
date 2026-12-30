///|
fn markers(values : Array[Float]) -> Array[Float] {
  // Each stored token carries its integer marker in the first coordinate of
  // its key vector, so a read-back shows exactly which tokens survive.
  let out : Array[Float] = []
  for i = 0; i < values.length(); i = i + 2 {
    out.push(values[i])
  }
  out
}

///|
fn kv_vectors(from : Int32, count : Int32) -> (Array[Float], Array[Float]) {
  let keys : Array[Float] = []
  let vals : Array[Float] = []
  for i = 0; i < count; i = i + 1 {
    let token = from + i
    let marker = Float::from_int(token)
    keys.push(marker)
    keys.push(Float::from_double(token.to_double() + 0.5))
    vals.push(Float::from_double(token.to_double() * 2.0))
    vals.push(marker)
  }
  (keys, vals)
}

///|
fn paged_snapshot(
  kv : @kv.PagedKvCache,
  label : String,
  note : String,
  seq_ids : Array[Int32],
) -> Json raise @spec.Refused {
  let seqs : Array[Json] = []
  for sid in seq_ids {
    let length = @spec.KvCache::seq_len(kv, sid)
    if length > 0 {
      let blocks = kv.block_table(sid)
      let keys = @spec.KvCache::read_k(kv, sid, 0, length)
      let vals = @spec.KvCache::read_v(kv, sid, 0, length)
      seqs.push(
        json_obj([
          ("seq", Json::number(sid.to_double())),
          ("len", Json::number(length.to_double())),
          ("blocks", json_ints(blocks)),
          ("keys", json_floats(markers(keys))),
          ("vals", json_floats(markers(vals))),
        ]),
      )
    }
  }
  json_obj([
    ("label", Json::string(label)),
    ("note", Json::string(note)),
    ("used", Json::number(kv.used_blocks().to_double())),
    ("free", Json::number(kv.free_blocks().to_double())),
    ("seqs", Json::array(seqs)),
  ])
}

///|
fn paged_demo(
  block_size : Int32,
  num_blocks : Int32,
) -> Json raise @spec.Refused {
  let kv = @kv.PagedKvCache::new(
    num_layers=1,
    kv_dim=2,
    block_size~,
    num_blocks~,
    max_seq_len=64,
  )
  let snapshots : Array[Json] = []
  let ids : Array[Int32] = [1, 2]

  // Sequence 1 fills five token slots, then sequence 2 forks its prefix.
  let (k1, v1) = kv_vectors(1, 5)
  @spec.KvCache::append(kv, 1, 0, k1[:], v1[:])
  snapshots.push(paged_snapshot(kv, "fill", "seq 1 appends five tokens", ids))
  kv.fork_sequence(1, 2)
  snapshots.push(
    paged_snapshot(
      kv, "fork", "seq 2 forks seq 1: both tables share the physical blocks", ids,
    ),
  )
  let (k2, v2) = kv_vectors(6, 2)
  @spec.KvCache::append(kv, 2, 0, k2[:], v2[:])
  snapshots.push(
    paged_snapshot(
      kv, "cow", "seq 2 appends: copy-on-write detaches its shared tail block", ids,
    ),
  )
  @spec.KvCache::free_sequence(kv, 1)
  snapshots.push(
    paged_snapshot(
      kv, "release", "seq 1 is released; unshared blocks return to the pool", ids,
    ),
  )
  let (k3, v3) = kv_vectors(8, 4)
  @spec.KvCache::append(kv, 2, 0, k3[:], v3[:])
  snapshots.push(
    paged_snapshot(kv, "expand", "seq 2 grows into a fresh logical block", ids),
  )
  @spec.KvCache::free_sequence(kv, 2)
  snapshots.push(
    paged_snapshot(
      kv, "drain", "seq 2 is released; the pool is empty again", ids,
    ),
  )
  json_obj([
    ("blockSize", Json::number(block_size.to_double())),
    ("numBlocks", Json::number(num_blocks.to_double())),
    ("snapshots", Json::array(snapshots)),
  ])
}

///|
fn ring_demo(window_size : Int32) -> Json raise @spec.Refused {
  let ring = @kv.RingKvCache::new(num_layers=1, kv_dim=2, window_size~)
  let frames : Array[Json] = []
  let total = 14
  for t = 1; t <= total; t = t + 1 {
    let marker = Float::from_int(t)
    let k : Array[Float] = [marker, Float::from_double(t.to_double() + 0.5)]
    let v : Array[Float] = [Float::from_double(t.to_double() * 2.0), marker]
    @spec.KvCache::append(ring, 7, 0, k[:], v[:])
    let length = @spec.KvCache::seq_len(ring, 7)
    let keys = @spec.KvCache::read_k(ring, 7, 0, length)
    let vals = @spec.KvCache::read_v(ring, 7, 0, length)
    frames.push(
      json_obj([
        ("pushed", Json::number(t.to_double())),
        ("len", Json::number(length.to_double())),
        ("keys", json_floats(markers(keys))),
        ("vals", json_floats(markers(vals))),
      ]),
    )
  }
  json_obj([
    ("windowSize", Json::number(window_size.to_double())),
    ("totalPushed", Json::number(total.to_double())),
    ("frames", Json::array(frames)),
  ])
}

///|
fn kv_demo_json(
  block_size_in : Int32,
  num_blocks_in : Int32,
  window_size_in : Int32,
) -> Json raise @spec.Refused {
  let block_size = clamp_i32(block_size_in, 2, 8)
  let num_blocks = clamp_i32(num_blocks_in, 8, 16)
  let window_size = clamp_i32(window_size_in, 2, 8)
  json_obj([
    ("ok", Json::boolean(true)),
    (
      "config",
      json_obj([
        ("blockSize", Json::number(block_size.to_double())),
        ("numBlocks", Json::number(num_blocks.to_double())),
        ("windowSize", Json::number(window_size.to_double())),
      ]),
    ),
    ("paged", paged_demo(block_size, num_blocks)),
    ("ring", ring_demo(window_size)),
  ])
}

///|
#export_name("demo_kv")
pub fn demo_kv(
  block_size : Int32,
  num_blocks : Int32,
  window_size : Int32,
) -> String {
  let result = kv_demo_json(block_size, num_blocks, window_size) catch {
    err => error_json(err)
  }
  result.stringify()
}
