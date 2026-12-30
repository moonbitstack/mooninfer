///|
/// Node in a speculative verification `DraftTree`.
#derive(Eq, @debug.Debug)
pub(all) struct DraftNode {
  token : Int32
  parent : Int32
  depth : Int32
}

///|
/// Candidate token tree verified in a single parallel target forward pass.
pub struct DraftTree {
  nodes : Array[DraftNode]
}

///|
/// Create a `DraftTree` rooted at `root_token` (index 0, parent -1, depth 0).
pub fn DraftTree::new(root_token : Int32) -> DraftTree {
  { nodes: [{ token: root_token, parent: -1, depth: 0, }], }
}

///|
/// Add a child draft token under `parent_idx` and return the new node index.
pub fn DraftTree::add_child(
  self : DraftTree,
  parent_idx : Int32,
  token : Int32,
) -> Int32 raise @spec.Refused {
  if parent_idx < 0 || parent_idx >= self.nodes.length() {
    raise @spec.InvalidRequest("DraftTree parent index out of range")
  }
  let idx = self.nodes.length()
  let depth = self.nodes[parent_idx].depth + 1
  self.nodes.push({ token, parent: parent_idx, depth, })
  idx
}

///|
/// Total number of nodes (including root) in the tree.
pub fn DraftTree::len(self : DraftTree) -> Int32 {
  self.nodes.length()
}

///|
/// Return `true` when `ancestor_idx` is on the root-to-`node_idx` path (inclusive).
pub fn DraftTree::is_ancestor(
  self : DraftTree,
  ancestor_idx : Int32,
  node_idx : Int32,
) -> Bool {
  let mut cur = node_idx
  while cur >= 0 {
    if cur == ancestor_idx {
      return true
    }
    cur = self.nodes[cur].parent
  }
  false
}

///|
/// Build the flat `[n * n]` tree causal ancestor attention mask (`0.0` allowed, `-1e9` masked).
pub fn DraftTree::causal_mask(self : DraftTree) -> Array[Float] {
  let n = self.nodes.length()
  let mask = Array::make(n * n, Float::from_double(-1.0e9))
  for q = 0; q < n; q = q + 1 {
    for k = 0; k < n; k = k + 1 {
      if self.is_ancestor(k, q) {
        mask[q * n + k] = 0.0F
      }
    }
  }
  mask
}

///|
/// Extract the root-to-`node_idx` token sequence.
pub fn DraftTree::path_tokens(
  self : DraftTree,
  node_idx : Int32,
) -> Array[Int32] {
  let rev : Array[Int32] = []
  let mut cur = node_idx
  while cur >= 0 && cur < self.nodes.length() {
    rev.push(self.nodes[cur].token)
    cur = self.nodes[cur].parent
  }
  rev.rev_in_place()
  rev
}

///|
/// Verify a greedy `DraftTree` against per-node target argmax tokens, returning
/// the longest accepted token path plus the first corrected bonus token.
pub fn DraftTree::verify_greedy(
  self : DraftTree,
  target_next : ArrayView[Int32],
) -> Array[Int32] raise @spec.Refused {
  if target_next.length() != self.nodes.length() {
    raise @spec.ShapeMismatch("target_next length must match DraftTree.len()")
  }
  let accepted : Array[Int32] = []
  let mut cur = 0
  while true {
    let want = target_next[cur]
    let mut matched_child : Int32 = -1
    for i = 0; i < self.nodes.length(); i = i + 1 {
      if self.nodes[i].parent == cur && self.nodes[i].token == want {
        matched_child = i
        break
      }
    }
    accepted.push(want)
    if matched_child >= 0 {
      cur = matched_child
    } else {
      break
    }
  }
  accepted
}

///|
/// Feature-level autoregressive draft head (`EAGLE` / `EAGLE-2` style).
pub struct EagleDraft {
  top_k : Int32
  depth : Int32
  propose_fn : (Array[Int32], Array[Float]) -> Array[Int32]
}

///|
/// Create an `EagleDraft` tree proposer with branching factor `top_k` and max depth `depth`.
pub fn EagleDraft::new(
  top_k~ : Int32 = 2,
  depth~ : Int32 = 3,
  propose_fn~ : (Array[Int32], Array[Float]) -> Array[Int32],
) -> EagleDraft raise @spec.Refused {
  if top_k <= 0 || depth <= 0 {
    raise @spec.InvalidConfig("EagleDraft top_k and depth must be positive")
  }
  { top_k, depth, propose_fn, }
}

///|
/// Build a `DraftTree` from the root token and last hidden state feature vector.
pub fn EagleDraft::build_tree(
  self : EagleDraft,
  context : Array[Int32],
  hidden : Array[Float],
  root_token : Int32,
) -> DraftTree raise @spec.Refused {
  let tree = DraftTree::new(root_token)
  let mut frontier : Array[Int32] = [0]
  for _d = 0; _d < self.depth; _d = _d + 1 {
    let next_frontier : Array[Int32] = []
    for parent in frontier {
      let path = context.copy()
      for t in tree.path_tokens(parent) {
        path.push(t)
      }
      let cands = (self.propose_fn)(path, hidden)
      let limit = if self.top_k < cands.length() {
        self.top_k
      } else {
        cands.length()
      }
      for i = 0; i < limit; i = i + 1 {
        let cid = tree.add_child(parent, cands[i])
        next_frontier.push(cid)
      }
    }
    frontier = next_frontier
  }
  tree
}

///|
/// Multi-head parallel draft predictor (`Medusa` style).
pub struct MedusaDraft {
  heads : Array[&DraftSource]
}

///|
/// Create a `MedusaDraft` from an ordered array of draft heads (head `i` predicts offset `i + 1`).
pub fn MedusaDraft::new(heads : Array[&DraftSource]) -> MedusaDraft {
  { heads, }
}

///|
/// Return the number of configured Medusa prediction heads.
pub fn MedusaDraft::head_count(self : MedusaDraft) -> Int32 {
  self.heads.length()
}

///|
/// Build a linear-plus-branch `DraftTree` by querying each Medusa head in parallel.
pub fn MedusaDraft::build_tree(
  self : MedusaDraft,
  context : Array[Int32],
  root_token : Int32,
  top_k~ : Int32 = 2,
) -> DraftTree raise @spec.Refused {
  let tree = DraftTree::new(root_token)
  let mut parent : Int32 = 0
  for head in self.heads {
    let cands = DraftSource::propose(head, context, top_k)
    if cands.is_empty() {
      break
    }
    let mut next_parent : Int32 = parent
    for i = 0; i < cands.length(); i = i + 1 {
      let cid = tree.add_child(parent, cands[i])
      if i == 0 {
        next_parent = cid
      }
    }
    parent = next_parent
  }
  tree
}
