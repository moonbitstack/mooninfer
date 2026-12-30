///|
fn parse_export(text : String) -> Json {
  let doc = @moonjson.loads(text[:], flavor=@moonjson.strict) catch {
    _ => abort("export returned invalid json")
  }
  doc
}

///|
fn field(doc : Json, key : String) -> Json {
  match doc {
    Object(map) =>
      match map.get(key) {
        Some(value) => value
        None => abort("missing field: \{key}")
      }
    _ => abort("expected json object for field: \{key}")
  }
}

///|
fn items(doc : Json) -> Array[Json] {
  match doc {
    Array(values) => values
    _ => abort("expected json array")
  }
}

///|
fn as_num(doc : Json) -> Double {
  match doc {
    Number(value, ..) => value
    _ => abort("expected json number")
  }
}

///|
fn as_bool(doc : Json) -> Bool {
  match doc {
    True => true
    False => false
    _ => abort("expected json boolean")
  }
}

///|
fn as_str(doc : Json) -> String {
  match doc {
    String(value) => value
    _ => abort("expected json string")
  }
}

///|
test "browser batch demo schedules real steps" {
  let parsed = parse_export(demo_batch(6, 3))
  assert_eq(as_bool(field(parsed, "ok")), true)
  let steps = items(field(parsed, "steps"))
  assert_eq(steps.length() > 3, true)
  let results = items(field(parsed, "results"))
  assert_eq(results.length(), 5)
  assert_eq(as_num(field(field(parsed, "config"), "maxBatchTokens")), 6.0)
  let tables = items(field(steps[0], "tables"))
  assert_eq(tables.length() >= 1, true)
  assert_eq(as_num(field(parsed, "totalEmitted")), 15.0)
}

///|
test "browser kv demo forks paged blocks and slides the ring" {
  let parsed = parse_export(demo_kv(4, 10, 4))
  let snapshots = items(field(field(parsed, "paged"), "snapshots"))
  assert_eq(snapshots.length(), 6)
  assert_eq(as_str(field(snapshots[0], "label")), "fill")
  assert_eq(as_num(field(snapshots[1], "used")), 2.0)
  assert_eq(as_num(field(snapshots[2], "used")), 3.0)
  assert_eq(as_str(field(snapshots[2], "label")), "cow")
  assert_eq(as_num(field(snapshots[5], "used")), 0.0)
  let frames = items(field(field(parsed, "ring"), "frames"))
  assert_eq(frames.length(), 14)
  let last = frames[13]
  assert_eq(as_num(field(last, "len")), 4.0)
  let keys = items(field(last, "keys"))
  assert_eq(as_num(keys[0]), 11.0)
  assert_eq(as_num(keys[3]), 14.0)
}

///|
test "browser sampling demo respects greedy and top-k truncation" {
  let greedy = parse_export(demo_sampling(0.0, 8, 1.0, 0.0, 1.0))
  assert_eq(as_num(field(greedy, "distinctSampled")), 1.0)
  assert_eq(as_num(field(greedy, "argmax")), 3.0)

  let parsed = parse_export(demo_sampling(0.8, 4, 0.95, 0.0, 1.0))
  assert_eq(as_num(field(parsed, "samples")), 1024.0)
  assert_eq(as_num(field(parsed, "distinctSampled")) <= 4.0, true)
  let counts = items(field(parsed, "counts"))
  let mut total = 0.0
  for count in counts {
    total = total + as_num(count)
  }
  assert_eq(total, 1024.0)
}

///|
test "browser schema demo finishes with valid constrained json" {
  let parsed = parse_export(demo_schema(12))
  assert_eq(as_bool(field(parsed, "ok")), true)
  let outcome = field(parsed, "final")
  assert_eq(as_bool(field(outcome, "valid")), true)
  assert_eq(as_bool(field(outcome, "complete")), true)
  let text = as_str(field(outcome, "text"))
  assert_eq(text.has_prefix("{") && text.has_suffix("}"), true)
  let steps = items(field(parsed, "steps"))
  assert_eq(steps.length() >= 2, true)
  for step in steps {
    let allowed = items(field(step, "allowedIds"))
    let chosen = as_num(field(step, "chosen"))
    let mut found = false
    for id in allowed {
      if as_num(id) == chosen {
        found = true
      }
    }
    assert_eq(found, true)
  }
  assert_eq(as_bool(field(field(parsed, "unconstrained"), "valid")), false)
}
